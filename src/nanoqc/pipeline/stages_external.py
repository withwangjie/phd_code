"""External validation stage mixin and failure detail helpers."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List
from nanoqc.common.repo_io import module_name, sha256_file as sha256_of
from nanoqc.common.seed_streams import derive_child_seed, derive_streams, save_stream_map
from nanoqc.inference.paired_statistics import paired_denominator_failures
from nanoqc.pipeline.orchestrator_common import (
    REQUIRED_GRAPH_VERSION,
    StageResult,
    atomic_write_json,
    calibration_solver_args,
    quantum_primary,
    resolve_path,
    utc_timestamp,
)


def _independence_failure_detail(manifest_path: Path) -> str:
    """The audit's own reason, so the stage summary names what failed."""
    if not manifest_path.is_file():
        return ""
    try:
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError,ValueError):
        return ""
    if manifest.get("fatal_error"):
        return f": {manifest['fatal_error']}"
    errored=manifest.get("errored_targets") or {}
    failed=manifest.get("failed_targets") or []
    parts=[]
    if failed:
        parts.append(f"{len(failed)}/{manifest.get('target_count')} target(s) not certified")
    if errored:
        first=sorted(errored.items())[:3]
        parts.append(f"{len(errored)} unverifiable, e.g. "+"; ".join(f"{k}: {v}" for k,v in first))
    return (": "+"; ".join(parts)) if parts else ""


def _baseline_failure_detail(summary_path: Path) -> str:
    """Count and first errors of the per-seed baseline failures."""
    if not summary_path.is_file():
        return ""
    try:
        failures=json.loads(summary_path.read_text(encoding="utf-8")).get("failures") or []
    except (OSError,ValueError):
        return ""
    if not failures:
        return ""
    first="; ".join(f"{f.get('target')}/seed_{f.get('seed')}: {str(f.get('error','')).splitlines()[0][:200]}"
                    for f in failures[:3])
    return f": {len(failures)} failed case(s), e.g. {first}"



class ExternalValidationStageMixin:
    """External validation stage implementation."""

    # ================================================================
    # Stage 7: external VHH validation and mature structural baselines
    # ================================================================
    def stage_external_validation(self) -> StageResult:
        started=utc_timestamp()
        cfg=self.config.get("external_validation", {}) or {}
        failures=[];logs=[];argvs=[]
        qc=self.config["qc_benchmark"]
        qprimary=quantum_primary(self.config)
        homology=self.config["queue_freeze"]["homology_isolation"]
        rot=qc.get("rotamer_model", {}) or {}
        ff=qc.get("coarse_force_field", {}) or {}
        calibration=self.run_dir/(qc.get("energy_calibration", {}) or {}).get(
            "calibration_file","calibration/coarse_to_amber.json")
        checkpoint=self.checkpoint_dir()/qc.get("checkpoint","best_egnn_pruning.pt")
        rotamer_library=resolve_path(
            self.config,rot.get("library_path","data/rotamer/ALL.bbdep.rotamers.lib"))

        ext=cfg.get("external_vhh", {}) or {}
        if ext.get("required", False):
            graph_dir,source_dir,from_run=self.external_vhh_dirs()
            run_external_root=self.run_dir/"external_validation"
            run_external_root.mkdir(parents=True,exist_ok=True)
            # Always regenerated for this run (never reused from another run or
            # from an earlier failed attempt), because it certifies this run's
            # frozen training graphs and cluster map.
            independence=run_external_root/"external_vhh_independence_manifest.json"
            if independence.exists():
                independence.unlink()
            ext_failures=[]
            label="antigen-fold holdout" if from_run else "external VHH"
            if not graph_dir.is_dir() or not any(graph_dir.glob("*.pt")):
                ext_failures.append(f"Required {label} graph set missing/empty: {graph_dir}")
            if not source_dir.is_dir():
                ext_failures.append(f"Required {label} raw structures missing: {source_dir}")
            if graph_dir.is_dir() and source_dir.is_dir() and any(graph_dir.glob("*.pt")):
                cluster_path=self.frozen_cluster_map_path()
                if cluster_path is None or not cluster_path.is_file():
                    ext_failures.append(
                        "Cannot generate external independence manifest without frozen cluster map"
                    )
                else:
                    audit_argv=[
                        self.venv_python,"-m", module_name("audit_external_vhh_independence.py"),
                        "--training-dataset",str(self.dataset_dir()),
                        "--external-graph-dir",str(graph_dir),
                        "--external-source-dir",str(source_dir),
                        "--cluster-map",str(cluster_path),
                        "--out",str(independence),
                        "--vhh-threshold",str(homology.get("vhh_full_chain_identity",0.80)),
                        "--cdr-h3-threshold",str(homology.get("cdr_h3_identity",0.50)),
                        "--antigen-threshold",str(homology.get("antigen_identity",0.30)),
                        "--antigen-min-length-coverage",
                            str(homology.get("antigen_min_length_coverage",0.70)),
                        "--workers",str(self.config.get("hardware",{}).get("external_audit_workers",1)),
                    ]
                    if from_run:
                        audit_argv+=["--audit-details",
                                     str(self.run_dir/"audit"/"data_audit_details.jsonl")]
                    audit_rc,audit_log=self._run_subprocess("audit_external_vhh_independence",audit_argv)
                    logs.append(str(audit_log));argvs.append(audit_argv)
                    if audit_rc!=0 or not independence.is_file():
                        ext_failures.append(
                            f"External VHH independence audit failed (exit={audit_rc}; see {audit_log})"
                            +_independence_failure_detail(independence)
                        )
            if not independence.is_file():
                ext_failures.append(f"Required external independence manifest missing: {independence}")
            elif json.loads(independence.read_text(encoding="utf-8")).get("fatal_error"):
                pass  # already reported with the audit failure above; nothing was certified
            else:
                manifest=json.loads(independence.read_text(encoding="utf-8"))
                current_cluster_path=self.frozen_cluster_map_path()
                current_cluster_sha=(
                    sha256_of(current_cluster_path)
                    if current_cluster_path is not None and current_cluster_path.is_file()
                    else None
                )
                if not manifest.get("training_family_overlap_zero",False):
                    ext_failures.append(
                        "External independence manifest does not certify zero training-family overlap"
                    )
                if manifest.get("graph_version")!=REQUIRED_GRAPH_VERSION:
                    ext_failures.append(
                        f"External VHH graph version must be {REQUIRED_GRAPH_VERSION}, got {manifest.get('graph_version')}"
                    )
                if manifest.get("training_cluster_map_sha256") != current_cluster_sha:
                    ext_failures.append(
                        "External independence manifest is not bound to the current training cluster map"
                    )
                training_manifest=self.dataset_dir()/"graph_manifest.json"
                current_training_manifest_sha=(
                    sha256_of(training_manifest) if training_manifest.is_file() else None
                )
                if manifest.get("training_graph_manifest_sha256") != current_training_manifest_sha:
                    ext_failures.append(
                        "External independence manifest is not bound to the current training graph manifest"
                    )
                from nanoqc.data.audit_external_vhh_independence import graph_sequences
                audited_cdrs=None
                if from_run:
                    from nanoqc.data.audit_external_vhh_independence import load_audited_cdrs
                    audited_cdrs=load_audited_cdrs(self.run_dir/"audit"/"data_audit_details.jsonl")
                current_external_records=[
                    graph_sequences(path,source_dir,audited_cdrs) for path in sorted(graph_dir.glob("*.pt"))
                ]
                audit_hashes=sorted(
                    str(row.get("graph_sha256",""))
                    for row in (manifest.get("targets") or [])
                    if row.get("graph_sha256")
                )
                current_external_hashes=sorted(row["sha256"] for row in current_external_records)
                audit_bindings=sorted(
                    (str(row.get("pdb_id","")).lower(),str(row.get("graph_sha256","")),
                     str(row.get("source_structure_sha256","")))
                    for row in (manifest.get("targets") or [])
                )
                current_bindings=sorted(
                    (row["pdb_id"],row["sha256"],row["source_structure_sha256"])
                    for row in current_external_records
                )
                if (audit_hashes != current_external_hashes
                        or audit_bindings != current_bindings
                        or manifest.get("target_count") != len(current_external_hashes)):
                    ext_failures.append(
                        "External graph files do not match the graph hashes certified by independence manifest"
                    )
                expected_homology={
                    "vhh_full_chain_identity":float(homology.get("vhh_full_chain_identity",0.80)),
                    "cdr_h3_identity":float(homology.get("cdr_h3_identity",0.50)),
                    "antigen_identity":float(homology.get("antigen_identity",0.30)),
                    "antigen_min_length_coverage":float(homology.get("antigen_min_length_coverage",0.70)),
                }
                observed_homology=manifest.get("homology_isolation")
                if observed_homology != expected_homology:
                    ext_failures.append(
                        f"External homology protocol mismatch: expected={expected_homology}, "
                        f"observed={observed_homology}"
                    )
                audits=manifest.get("targets")
                if not isinstance(audits,list) or not audits:
                    ext_failures.append("External independence manifest requires nonempty per-target audits")
                else:
                    from nanoqc.data.audit_external_vhh_independence import source_structure_for_pdb
                    for audit in audits:
                        if audit.get("error"):
                            ext_failures.append(f"{audit.get('pdb_id')}: not certified ({audit['error']})")
                            continue
                        try:
                            pdb=str(audit["pdb_id"]).lower()
                            source=source_structure_for_pdb(source_dir,pdb)
                            if (audit.get("source_structure")!=str(source.resolve())
                                    or audit.get("source_structure_sha256")!=sha256_of(source)):
                                ext_failures.append(f"{pdb}: raw structure provenance mismatch")
                            if float(audit["max_vhh_full_chain_identity"]) >= expected_homology["vhh_full_chain_identity"]:
                                ext_failures.append(f"{pdb}: VHH full-chain identity overlap")
                            if float(audit["max_cdr_h3_loop_identity"]) >= expected_homology["cdr_h3_identity"]:
                                ext_failures.append(f"{pdb}: CDR-H3 loop identity overlap")
                            if (
                                float(audit["max_antigen_full_chain_identity"]) >= expected_homology["antigen_identity"]
                                and float(audit.get("antigen_length_coverage",1.0))
                                    >= expected_homology["antigen_min_length_coverage"]
                            ):
                                ext_failures.append(f"{pdb}: antigen full-chain identity overlap")
                            if bool(audit.get("family_cluster_overlap",True)):
                                ext_failures.append(f"{pdb}: family/structure cluster overlap or unverified")
                        except (KeyError,TypeError,ValueError) as exc:
                            ext_failures.append(f"Malformed external target audit: {audit!r} ({exc})")
            failures.extend(ext_failures)
            if not ext_failures:
                out=self.run_dir/"external_validation"/"vhh_coarse"
                external_repeats=[
                    derive_child_seed(
                        derive_streams(self.config["master_seed"])["perturb"],
                        "external_vhh_repeat",str(i)
                    )
                    for i in range(int(ext.get("repeats",10)))
                ]
                argv=[
                    self.venv_python,"-m", module_name("batch_benchmark_hard_set.py"),"--research-ablation",
                    "--input-dir",str(graph_dir),"--checkpoint",str(checkpoint),"--out-dir",str(out),
                    "--pruning",str(self.config.get("statistics",{}).get("primary_pruning","egnn")),
                    "--radii",str(self.config.get("statistics",{}).get("primary_radius",6.0)),
                    "--depths",str(qprimary.get("depth",2)),
                    "--max-evals",str(qprimary.get("max_evals",90)),
                    "--active-sites",str(
                        self.config.get("statistics",{}).get("primary_active_sites",6)),
                    "--vhh-identity-threshold",str(homology.get("vhh_full_chain_identity",0.80)),
                    "--cdr-h3-identity-threshold",str(homology.get("cdr_h3_identity",0.50)),
                    "--antigen-identity-threshold",str(homology.get("antigen_identity",0.30)),
                    "--antigen-min-length-coverage",str(homology.get("antigen_min_length_coverage",0.70)),
                    "--antigen-guidance-weight",str(qc.get("antigen_guidance_weight",0.25)),
                    "--antigen-proximity-scale",str(qc.get("antigen_proximity_scale_angstrom",6.0)),
                    "--contact-ca-cutoff",str(qc.get("contact_ca_cutoff_angstrom",8.0)),
                    "--nonbonded-cutoff",str(ff.get("cutoff_angstrom",8.0)),
                    "--softcore-delta",str(ff.get("softcore_delta_angstrom",0.5)),
                    "--hard-core-fraction",str(ff.get("hard_core_fraction",0.72)),
                    "--hard-sphere-penalty",str(ff.get("hard_sphere_penalty",25.0)),
                    "--lj-repulsion-cap",str(ff.get("lj_repulsion_cap",50.0)),
                    "--lj-attraction-cap",str(ff.get("lj_attraction_cap",5.0)),
                    "--coulomb-cap",str(ff.get("coulomb_cap",20.0)),
                    "--dielectric-base",str(ff.get("dielectric_base",4.0)),
                    "--dielectric-slope",str(ff.get("dielectric_slope",2.0)),
                    "--thermal-energy-kcal",str(ff.get("thermal_energy_kcal",0.593)),
                    "--rotamer-mode",str(rot.get("mode","dunbrack2010")),
                    "--rotamer-library",str(rotamer_library),
                    "--rotamer-probability-floor",str(rot.get("probability_floor",1e-4)),
                    "--rotamer-sigma-offsets",*[str(v) for v in rot.get("sigma_offsets",[-1,0,1])],
                    "--outputs",str(qprimary.get("output_shots",1000)),
                    "--qaoa-objective",str(qprimary.get("objective","cvar")),
                    "--qaoa-restarts",str(qprimary.get("restarts",4)),
                    "--cvar-alpha",str(qprimary.get("cvar_alpha",0.1)),
                    "--eval-shots",str(qprimary.get("eval_shots",500)),
                    "--parameter-scale",str(qprimary.get("parameter_scale","max_coefficient")),
                    "--mixer-type",str(qprimary.get("mixer_type","complete")),
                    "--sa-passes",str(qc.get("sa_passes",100)),
                    "--greedy-passes",str(qc.get("greedy_passes",50)),
                    "--energy-window",str(qc.get("energy_window",2.0)),
                    "--max-targets",str(ext.get("max_targets",0)),
                    "--workers",str(qc.get("workers",1)),
                    "--omp-threads",str(self.config.get("hardware",{}).get("cpu_threads_per_process",2)),
                    "--seeds",*[str(v) for v in external_repeats],
                    "--master-seed",str(self.config["master_seed"]),
                ]
                argv += calibration_solver_args(qc.get("energy_calibration", {}) or {},
                                                calibration, force_required=True)
                rc,log=self._run_subprocess("external_vhh_benchmark",argv)
                logs.append(str(log));argvs.append(argv)
                summary_path=out/"run_summary.json"
                if rc!=0 or not summary_path.is_file():
                    failures.append(f"External VHH benchmark failed (exit={rc}; see {log})")
                else:
                    external_summary=json.loads(summary_path.read_text(encoding="utf-8"))
                    if not external_summary.get("closed",False):
                        failures.append("External VHH benchmark is not closed")
                    if int(external_summary.get("failures_total",0) or 0)!=0:
                        failures.append(
                            f"External VHH benchmark has {external_summary.get('failures_total')} failed cases"
                        )
                    if not failures:
                        cluster_path=self.frozen_cluster_map_path()
                        if cluster_path is None or not cluster_path.is_file():
                            failures.append("External paired statistics require frozen family/structure cluster map")
                        else:
                            stats_argv=[
                                self.venv_python,"-m", module_name("batch_benchmark_hard_set.py"),"--paired-statistics",
                                "--results-dir",str(out),
                                "--resamples",str(self.config.get("statistics",{}).get("resamples",10000)),
                                "--seed",str(derive_child_seed(
                                    derive_streams(self.config["master_seed"])["inference"],
                                    "external_vhh_statistics")),
                                "--cluster-map",str(cluster_path),
                                "--budget-mode","outputs",
                                "--primary-pruning",str(
                                    self.config.get("statistics",{}).get("primary_pruning","egnn")),
                                "--primary-radius",str(
                                    self.config.get("statistics",{}).get("primary_radius",6.0)),
                                "--primary-depth",str(qprimary.get("depth",2)),
                                "--primary-max-evals",str(qprimary.get("max_evals",90)),
                                "--primary-outputs",str(qprimary.get("output_shots",1000)),
                                "--primary-objective",str(qprimary.get("objective","cvar")),
                                "--primary-restarts",str(qprimary.get("restarts",4)),
                                "--primary-active-sites",str(
                                    self.config.get("statistics",{}).get("primary_active_sites",6)),
                            ]
                            stats_rc,stats_log=self._run_subprocess("external_vhh_statistics",stats_argv)
                            logs.append(str(stats_log));argvs.append(stats_argv)
                            stats_json=out/"statistics_outputs.json"
                            if stats_rc!=0 or not stats_json.is_file():
                                failures.append(
                                    f"External VHH paired statistics failed (exit={stats_rc}; see {stats_log})"
                                )
                            else:
                                stats_payload=json.loads(stats_json.read_text(encoding="utf-8"))
                                ext_exclusions=stats_payload.get("exclusions",{}) or {}
                                ext_denominator_failures=paired_denominator_failures(
                                    ext_exclusions,"outputs")
                                if ext_denominator_failures:
                                    failures.append(
                                        "External VHH paired-statistics denominator is incomplete: "
                                        f"{ext_denominator_failures}")
                                primary_metric=str(self.config.get("statistics",{}).get("primary_qc_metric","log10_qts99"))
                                sa_primary=next(
                                    (e for e in stats_payload.get("effects",[])
                                     if e.get("baseline")=="sa" and e.get("metric")==primary_metric),
                                    None,
                                )
                                observed_clusters=0 if sa_primary is None else int(sa_primary.get("n_clusters",0) or 0)
                                required_clusters=int(ext.get("min_clusters",10))
                                if observed_clusters < required_clusters:
                                    failures.append(
                                        f"External VHH QAOA-vs-SA {primary_metric} contrast has {observed_clusters} "
                                        f"independent clusters; requires >= {required_clusters}"
                                    )

        structural=cfg.get("structural_baselines", {}) or {}
        if structural.get("required", False):
            faspr=Path(structural.get("faspr_executable",""))
            phenix=Path(structural.get("phenix_clashscore_executable",""))
            if not faspr.is_file():
                failures.append(f"Required FASPR executable missing: {faspr}")
            if not (faspr.parent/"dun2010bbdep.bin").is_file():
                failures.append(f"Required FASPR rotamer library missing: {faspr.parent/'dun2010bbdep.bin'}")
            if not phenix.is_file():
                failures.append(f"Required Phenix clashscore executable missing: {phenix}")
            if faspr.is_file() and (faspr.parent/"dun2010bbdep.bin").is_file() and phenix.is_file():
                out=self.run_dir/"external_validation"/"structural_baselines"
                argv=[
                    self.venv_python,"-m", module_name("run_external_structure_baselines.py"),
                    "--validation-dir",str(self.run_dir/"validation_queue"),
                    "--faspr",str(faspr),"--phenix-clashscore",str(phenix),
                    "--out-dir",str(out),
                    "--timeout-seconds",str(structural.get("timeout_seconds",1800)),
                    "--relax-iterations", str(self.config["structure_experiment"].get("relax_iterations", 1000)),
                    "--expected-seeds",*[str(v) for v in self.config["structure_experiment"].get("seeds",[42,43,44,45,46])],
                ]
                rc,log=self._run_subprocess("external_structure_baselines",argv)
                logs.append(str(log));argvs.append(argv)
                baseline_summary=out/"run_summary.json"
                if rc!=0 or not (out/"external_baseline_metrics.csv").is_file() or not baseline_summary.is_file():
                    failures.append(f"External structural baselines failed (exit={rc}; see {log})"
                                    +_baseline_failure_detail(baseline_summary))
                else:
                    summary=json.loads(baseline_summary.read_text(encoding="utf-8"))
                    report_path=out/"external_baseline_report.md"
                    metrics_path=out/"external_baseline_metrics.csv"
                    row_count=0; methods=set(); targets=set()
                    if metrics_path.is_file():
                        with metrics_path.open(newline="",encoding="utf-8") as handle:
                            baseline_rows=list(csv.DictReader(handle))
                        row_count=len(baseline_rows)
                        methods={r.get("method","") for r in baseline_rows if r.get("method")}
                        targets={r.get("target","") for r in baseline_rows if r.get("target")}
                    report_path.write_text("\n".join([
                        "# External structural baseline result",
                        "",
                        f"Rows: {row_count}",
                        f"Targets: {len(targets)}",
                        f"Methods: {', '.join(sorted(methods)) if methods else 'n/a'}",
                        f"Failures: {len(summary.get('failures',[]) or [])}",
                        "",
                        "FASPR and PyRosetta are Active-only biological packing baselines (unrelaxed and OpenMM-relaxed); Phenix clashscore/common structural evaluation is applied consistently to external and internal structures.",
                    ])+"\n",encoding="utf-8")
                    if summary.get("failures"):
                        failures.append(
                            f"External structural baselines contain {len(summary['failures'])} failures"
                        )

        status="completed" if not failures else "failed"
        return StageResult(
            "external_validation",status,started,utc_timestamp(),0 if not failures else 1,
            "External validation complete." if not failures else "; ".join(failures),
            argvs[-1] if argvs else [],";".join(logs),not failures,
        )
