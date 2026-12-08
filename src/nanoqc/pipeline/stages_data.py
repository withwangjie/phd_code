"""Orchestrator stages ``env_check``, ``smoke_check``, ``data_audit`` and ``queue_freeze``.

``queue_freeze`` is the preregistration point: it freezes the clustering
universe, the structure cluster map, the graph dataset, the antigen-fold
holdout and the validation queue before any training. This module also owns
the run-local Foldseek pair table and the frozen-holdout verification it uses.
"""
from __future__ import annotations

import json
import math
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, List

from nanoqc.common.seed_streams import derive_streams
from nanoqc.common.repo_io import sha256_file as sha256_of, repo_path, module_name, iter_jsonl
from nanoqc.pipeline.orchestrator_common import (
    ORCHESTRATED_SCRIPTS,
    StageResult,
    atomic_write_json,
    cluster_adequacy,
    git_commit_hash,
    package_versions,
    resolve_path,
    utc_timestamp,
)
from nanoqc.pipeline.run_records import save_derived_child


from nanoqc.pipeline.stages_queue_freeze import QueueFreezeStageMixin  # noqa: E402

class DataStagesMixin(QueueFreezeStageMixin):
    """Data audit and queue freeze, mixed into ``Orchestrator``.

    Relies on the attributes and core helpers ``Orchestrator`` defines
    (``config``, ``run_dir``, ``streams``, ``run_stage`` ...).
    """

    def run_local_foldseek_pairs(self) -> Path:
        return self.run_dir / "independence" / "foldseek_pairs.tsv"

    def foldseek_executable(self) -> str|None:
        configured=(self.config.get("runtime_resolution",{}) or {}).get("foldseek_executable")
        return shutil.which(str(configured or os.environ.get("QP_FOLDSEEK") or "foldseek"))

    def _verify_run_local_foldseek_pairs(self, universe: Path, audit_jsonl: Path,
                                         min_interface_residues: int) -> tuple[bool, str]:
        pairs=self.run_local_foldseek_pairs()
        manifest_path=pairs.with_suffix(".manifest.json")
        if not pairs.is_file() or not manifest_path.is_file():
            return False,"Run-local Foldseek table or manifest is missing"
        try:
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc:
            return False,f"Run-local Foldseek manifest is unreadable: {exc}"
        expected={
            "schema":"foldseek_pairs_v1",
            "score":"mintmscore",
            "pair_table_sha256":sha256_of(pairs),
            "universe_sha256":sha256_of(universe),
            "audit_ledger_sha256":sha256_of(audit_jsonl),
            "min_interface_residues":min_interface_residues,
        }
        for key,value in expected.items():
            if manifest.get(key)!=value:
                return False,f"Run-local Foldseek {key} does not match this run's audited input"
        return True,"run-local Foldseek table and manifest verified"

    def _ensure_run_local_foldseek_pairs(self, universe: Path, audit_jsonl: Path,
                                         min_interface_residues: int) -> tuple[bool, str]:
        """Build once per run; verify the frozen table on every stage retry."""
        pairs=self.run_local_foldseek_pairs()
        manifest_path=pairs.with_suffix(".manifest.json")

        if pairs.is_file() and manifest_path.is_file():
            return self._verify_run_local_foldseek_pairs(universe,audit_jsonl,min_interface_residues)

        foldseek=self.foldseek_executable()
        if not foldseek:
            return False,"Foldseek executable missing; set QP_FOLDSEEK or add foldseek to PATH"
        pairs.parent.mkdir(parents=True,exist_ok=True)
        argv=[
            self.venv_python,"-m",module_name("build_foldseek_pairs.py"),
            "--universe",str(universe),"--audit-dir",str(audit_jsonl.parent),
            "--data-root",str(resolve_path(self.config,self.config["paths"]["data_root"])),
            "--out",str(pairs),"--work-dir",str(pairs.parent/"foldseek_work"),
            "--foldseek",foldseek,
            "--threads",str(max(1,int((self.config.get("data_audit",{}) or {}).get("workers",8)))),
            "--prepare-workers",str(max(1,int((self.config.get("hardware",{}) or {}).get("foldseek_prepare_workers",1)))),
            "--min-interface-residues",str(min_interface_residues),
        ]
        if pairs.exists():
            # An interrupted build can leave the TSV before writing its manifest.
            # Both files are run-local and no completed stage has consumed them.
            argv.append("--force")
        rc,log=self._run_subprocess("queue_freeze_foldseek",argv)
        if rc!=0:
            return False,f"Run-local Foldseek build exited {rc}; see {log}"
        return self._verify_run_local_foldseek_pairs(universe,audit_jsonl,min_interface_residues)

    def _validate_frozen_antigen_holdout(self) -> tuple[bool, str]:
        """Verify an already-carved primary-SNAC holdout before queue recovery."""
        holdout_json=self.run_dir/"independence"/"antigen_fold_holdout.json"
        if not holdout_json.is_file():
            return False,"holdout manifest is absent"
        try:
            payload=json.loads(holdout_json.read_text(encoding="utf-8"))
        except (OSError,json.JSONDecodeError) as exc:
            return False,f"unreadable holdout manifest: {type(exc).__name__}: {exc}"
        if not isinstance(payload,dict) or payload.get("schema")!="antigen_fold_holdout_v2":
            return False,"invalid antigen-fold holdout schema"
        if payload.get("primary_source")!="snac_db" or payload.get("auxiliary_source")!="sabdab_vhh":
            return False,"holdout source-role contract is invalid"

        dataset=self.dataset_dir().resolve()
        expected_graph_dir=(dataset/"graphs"/"holdout").resolve()
        expected_quarantine_dir=(dataset/"graphs"/"holdout_quarantine").resolve()
        expected_source_dir=(dataset/"holdout_source_structures").resolve()
        try:
            graph_dir=Path(str(payload["graph_dir"])).resolve()
            quarantine_dir=Path(str(payload["quarantine_dir"])).resolve()
            source_dir=Path(str(payload["source_structure_dir"])).resolve()
        except (KeyError,TypeError,ValueError) as exc:
            return False,f"holdout manifest lacks resolved directories: {exc}"
        if (graph_dir!=expected_graph_dir or quarantine_dir!=expected_quarantine_dir
                or source_dir!=expected_source_dir):
            return False,"holdout manifest directories do not match this run's dataset"
        if not graph_dir.is_dir() or not source_dir.is_dir():
            return False,"holdout graph/source directory is missing"

        manifest_path=dataset/"graph_manifest.json"
        audit_jsonl=self.run_dir/"audit"/"data_audit_details.jsonl"
        if not manifest_path.is_file() or not audit_jsonl.is_file():
            return False,"dataset graph manifest or audit ledger is missing"
        try:
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
            audit_rows=list(iter_jsonl(audit_jsonl))
        except (OSError,json.JSONDecodeError) as exc:
            return False,f"unreadable holdout provenance input: {type(exc).__name__}: {exc}"
        if not isinstance(manifest,list):
            return False,"graph_manifest.json must be a list"
        by_path={str(row.get("path","")).replace("\\","/"):row
                 for row in manifest if isinstance(row,dict)}
        audit_by_id={}
        for row in audit_rows:
            source_id=str((row or {}).get("id",""))
            if not source_id:
                continue
            if source_id in audit_by_id:
                return False,f"duplicate audit source_id in frozen ledger: {source_id}"
            audit_by_id[source_id]=row

        targets=payload.get("targets")
        quarantined=payload.get("quarantined",[])
        if not isinstance(targets,list) or not targets:
            return False,"holdout manifest has no targets"
        if not isinstance(quarantined,list):
            return False,"holdout quarantine manifest is malformed"

        target_paths=set()
        target_pdbs=set()
        target_by_pdb={}
        for row in targets:
            if not isinstance(row,dict):
                return False,"malformed holdout target record"
            rel=str(row.get("path","")).replace("\\","/")
            expected_sha=str(row.get("sha256",""))
            pdb=str(row.get("pdb_id","")).lower()
            source_id=str(row.get("source_id",""))
            raw_sha=str(row.get("source_structure_sha256",""))
            if (not rel.startswith("graphs/holdout/") or not expected_sha
                    or row.get("subset_source")!="snac_db" or not source_id
                    or len(raw_sha)!=64 or len(pdb)!=4):
                return False,f"invalid primary holdout target binding: {row!r}"
            if pdb in target_pdbs:
                return False,f"primary holdout has duplicate PDB target: {pdb}"
            path=(dataset/rel).resolve()
            if not path.is_relative_to(dataset) or not path.is_file():
                return False,f"holdout graph missing/outside dataset: {rel}"
            manifest_row=by_path.get(rel)
            if (not manifest_row or manifest_row.get("split")!="holdout"
                    or manifest_row.get("subset_source")!="snac_db"
                    or str(manifest_row.get("source_id",""))!=source_id
                    or str(manifest_row.get("source_structure_sha256",""))!=raw_sha):
                return False,f"graph manifest does not bind primary holdout graph: {rel}"
            actual_sha=sha256_of(path)
            if actual_sha!=expected_sha or str(manifest_row.get("sha256",""))!=actual_sha:
                return False,f"holdout graph hash mismatch: {rel}"
            audit_row=audit_by_id.get(source_id)
            if (not audit_row
                    or str(audit_row.get("pdb_id","")).lower()!=pdb
                    or audit_row.get("subset")!="snac_db"
                    or str(audit_row.get("source_structure_sha256",""))!=raw_sha):
                return False,f"holdout target is not bound to its exact audited SNAC source: {source_id}"
            target_paths.add(rel);target_pdbs.add(pdb);target_by_pdb[pdb]=row

        quarantine_paths=set()
        for row in quarantined:
            if not isinstance(row,dict):
                return False,"malformed holdout quarantine record"
            rel=str(row.get("path","")).replace("\\","/")
            expected_sha=str(row.get("sha256",""))
            if not rel.startswith("graphs/holdout_quarantine/") or not expected_sha:
                return False,f"invalid holdout quarantine binding: {row!r}"
            path=(dataset/rel).resolve()
            if not path.is_relative_to(dataset) or not path.is_file():
                return False,f"quarantined graph missing/outside dataset: {rel}"
            manifest_row=by_path.get(rel)
            if not manifest_row or manifest_row.get("split")!="holdout_quarantine":
                return False,f"graph manifest does not bind quarantined graph: {rel}"
            actual_sha=sha256_of(path)
            if actual_sha!=expected_sha or str(manifest_row.get("sha256",""))!=actual_sha:
                return False,f"quarantined graph hash mismatch: {rel}"
            quarantine_paths.add(rel)
        if quarantine_paths and not quarantine_dir.is_dir():
            return False,"holdout quarantine directory is missing"

        manifest_holdout={path for path,row in by_path.items() if row.get("split")=="holdout"}
        manifest_quarantine={path for path,row in by_path.items() if row.get("split")=="holdout_quarantine"}
        if manifest_holdout!=target_paths:
            return False,"graph manifest holdout rows differ from frozen primary target set"
        if manifest_quarantine!=quarantine_paths:
            return False,"graph manifest quarantine rows differ from frozen quarantine set"
        if target_paths & quarantine_paths:
            return False,"holdout target/quarantine path overlap"

        sources=payload.get("source_structures")
        if not isinstance(sources,dict) or set(sources)!=target_pdbs:
            return False,"holdout source-structure bindings differ from primary PDB targets"
        for pdb,binding in sources.items():
            if not isinstance(binding,dict):
                return False,f"malformed source binding for {pdb}"
            path=Path(str(binding.get("path",""))).resolve()
            expected_sha=str(binding.get("sha256",""))
            source_id=str(binding.get("source_id",""))
            audited_sha=str(binding.get("audited_source_sha256",""))
            target=target_by_pdb[pdb]
            if (not path.is_relative_to(source_dir) or not path.is_file() or not expected_sha
                    or source_id!=target["source_id"]
                    or audited_sha!=target["source_structure_sha256"]):
                return False,f"invalid exact holdout source structure for {pdb}"
            if sha256_of(path)!=expected_sha:
                return False,f"holdout source-structure hash mismatch for {pdb}"
        return True,(f"verified {len(targets)} primary SNAC holdout graph(s) and "
                     f"{len(quarantined)} quarantined component member(s)")

    # ================================================================
    # Stage 0: environment check
    # ================================================================
    def stage_env_check(self) -> StageResult:
        started = utc_timestamp()
        cfg = self.config.get("env_check", {})
        required = cfg.get("required_python_packages", [])
        versions = package_versions(required)
        missing_packages = [name for name, version in versions.items() if version is None]
        missing_resources: list[str] = []
        checks: dict[str, Any] = {}

        if "anarci" in required:
            hmmscan = shutil.which("hmmscan")
            checks["anarci_hmmscan"] = hmmscan
            if not hmmscan:
                missing_resources.append("hmmscan (HMMER; required by ANARCI)")

        # Every orchestrated source file is part of the frozen executable protocol.
        for name in ORCHESTRATED_SCRIPTS:
            path=repo_path(name, self.repo_root)
            checks[f"script:{name}"]=path.is_file()
            if not path.is_file():
                missing_resources.append(str(path))

        qc=self.config.get("qc_benchmark", {}) or {}
        rot=qc.get("rotamer_model", {}) or {}
        if rot.get("mode","dunbrack2010")=="dunbrack2010":
            library=resolve_path(self.config,rot.get("library_path","data/rotamer/ALL.bbdep.rotamers.lib"))
            checks["dunbrack_library"]=library.is_file()
            if not library.is_file():
                missing_resources.append(str(library))
        elif rot.get("mode")=="pyrosetta_dun10":
            try:
                from nanoqc.qubo.subgraph_to_qubo import PyRosettaRotamerProvider
                provider=PyRosettaRotamerProvider()
                checks["pyrosetta_dun10_version"]=provider.version
                expected=str(rot.get("version_contains", ""))
                if not expected or expected not in provider.version:
                    raise RuntimeError(f"PyRosetta version does not match frozen protocol: {provider.version!r}")
                provider.load_bins({("LYS",-60,-40)})
                checks["pyrosetta_dun10_sample"]=True
            except Exception as exc:
                checks["pyrosetta_dun10_sample"]=False
                missing_resources.append(f"PyRosetta dun10 unavailable: {type(exc).__name__}: {exc}")

        clustering=((self.config.get("queue_freeze", {}) or {}).get("independence_clustering", {}) or {})
        if clustering.get("required",False):
            build_per_run=bool(clustering.get("build_per_run",False))
            foldseek=self.foldseek_executable() if build_per_run else None
            checks["foldseek_executable"]=foldseek if build_per_run else "prebuilt_table"
            cluster_map=resolve_path(self.config,clustering.get("cluster_map","")) if clustering.get("cluster_map") else None
            pairs=resolve_path(self.config,clustering.get("pair_tsv","")) if clustering.get("pair_tsv") else None
            available=bool(foldseek) if build_per_run else bool((cluster_map and cluster_map.is_file()) or (pairs and pairs.is_file()))
            checks["independence_cluster_input"]=available
            if not available:
                missing_resources.append("foldseek (set QP_FOLDSEEK or add to PATH)" if build_per_run
                                         else f"cluster_map_or_pair_tsv:{cluster_map}|{pairs}")

        external=self.config.get("external_validation", {}) or {}
        if external.get("required",False):
            ext=external.get("external_vhh", {}) or {}
            if ext.get("required",False):
                graph_dir,source_dir,from_run=self.external_vhh_dirs()
                # The antigen-fold holdout is produced by this run's own
                # queue_freeze, so it cannot exist yet at env_check time.
                graph_ok=from_run or (graph_dir.is_dir() and any(graph_dir.glob("*.pt")))
                checks["external_vhh_graphs"]=graph_ok
                checks["external_vhh_source"]=("run_antigen_fold_holdout" if from_run else str(graph_dir))
                checks["external_vhh_raw_structures"]=from_run or source_dir.is_dir()
                # The independence manifest is generated run-locally during
                # external_validation, after queue_freeze has frozen this run's
                # training dataset and cluster map; it is never read from the repo.
                if not graph_ok:
                    missing_resources.append(str(graph_dir))
                if not from_run and not source_dir.is_dir():
                    missing_resources.append(str(source_dir))
            structural=external.get("structural_baselines", {}) or {}
            if structural.get("required",False):
                faspr=Path(structural.get("faspr_executable",""))
                phenix=Path(structural.get("phenix_clashscore_executable",""))
                checks["faspr_executable"]=faspr.is_file()
                rotamer_binary=faspr.parent/"dun2010bbdep.bin"
                checks["faspr_rotamer_binary"]=rotamer_binary.is_file()
                checks["phenix_clashscore_executable"]=phenix.is_file()
                if not faspr.is_file():
                    missing_resources.append(str(faspr))
                if not rotamer_binary.is_file():
                    missing_resources.append(str(rotamer_binary))
                if not phenix.is_file():
                    missing_resources.append(str(phenix))

        # GBN2 is a declared development-only sensitivity dependency.
        gbn2_error=None
        solvent_models=(self.config.get("structure_experiment", {}) or {}).get("solvent_sensitivity",[])
        if "gbn2" in [str(v).lower() for v in solvent_models] and "openmm" not in missing_packages:
            try:
                from openmm import app as _openmm_app
                _openmm_app.ForceField("amber14-all.xml","implicit/gbn2.xml")
                checks["openmm_gbn2_parameters"]=True
            except Exception as exc:
                checks["openmm_gbn2_parameters"]=False
                gbn2_error=f"{type(exc).__name__}: {exc}"
                missing_resources.append("OpenMM implicit/gbn2.xml")

        missing_resources=sorted(set(missing_resources))
        record = dict(
            python=sys.version, platform=platform.platform(),
            git_commit=git_commit_hash(self.repo_root),
            package_versions=versions, missing_packages=missing_packages,
            resource_checks=checks, missing_resources=missing_resources,
            gbn2_error=gbn2_error,
        )
        atomic_write_json(self.run_dir / "env_check.json", record)
        failed=bool(missing_packages or missing_resources)
        status = "failed" if failed else "completed"
        detail = (
            f"Missing packages={missing_packages}; missing resources={missing_resources}"
            if failed else "Python dependencies and all declared formal external resources verified."
        )
        return StageResult(
            "env_check", status, started, utc_timestamp(), 1 if failed else 0,
            detail, artifacts_ok=not failed
        )

    # ================================================================
    # Stage 1: smoke check -- tiny fast pass through each real entrypoint,
    # in its OWN throwaway directory, never mixed into the real run's
    # results ("检查结果与正式实验分开保存").
    # ================================================================
    def stage_smoke_check(self) -> StageResult:
        started = utc_timestamp()
        smoke_cfg = self.config.get("smoke_check", {})
        smoke_dir = self.run_dir / "smoke_check"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        checks: List[tuple[str, List[str]]] = []
        smoke_rotamer_library = resolve_path(
            self.config,
            (self.config.get("qc_benchmark", {}).get("rotamer_model", {}) or {}).get(
                "library_path", "data/rotamer/ALL.bbdep.rotamers.lib"
            ),
        )
        smoke_rotamer_mode=(self.config.get("qc_benchmark",{}).get("rotamer_model",{}) or {}).get("mode","dunbrack2010")
        if smoke_rotamer_mode=="dunbrack2010" and not smoke_rotamer_library.is_file():
            return StageResult(
                "smoke_check", "failed", started, utc_timestamp(), None,
                f"Required Dunbrack library missing: {smoke_rotamer_library}",
            )

        smoke_input_dir = self.dataset_dir() / self.config["qc_benchmark"]["input_dir"]
        if smoke_input_dir.is_dir() and any(smoke_input_dir.glob("*.pt")):
            checks.append(("qc_benchmark_smoke", [
                self.venv_python, "-m", module_name("batch_benchmark_hard_set.py"), "--research-ablation",
                "--input-dir", str(smoke_input_dir),
                "--checkpoint", str(self.checkpoint_dir() / self.config["qc_benchmark"]["checkpoint"]),
                "--out-dir", str(smoke_dir / "qc_benchmark"),
                "--max-targets", str(smoke_cfg.get("ablation_max_targets", 1)),
                "--pruning", "egnn", "contact", "cdr", "random",
                "--seeds", "42",
                "--radii", "6",
                "--depths", "2",
                "--max-evals", "12",
                "--active-sites", "5",
                "--outputs", "20",
                "--sa-passes", "5",
                "--greedy-passes", "5",
                "--rotamer-mode", str(smoke_rotamer_mode),
                "--rotamer-library", str(smoke_rotamer_library),
            ]))
        else:
            print("[smoke_check] qc_benchmark input_dir not yet built; skipping that sub-check "
                  "(expected before queue_freeze has run).")

        # Like the benchmark sub-check above, this one reads THIS run's dataset;
        # without --dataset the pilot falls back to its standalone default path.
        # smoke_check runs before queue_freeze, so on a fresh run there is
        # nothing to read yet and the sub-check is skipped rather than failed.
        smoke_target = smoke_cfg.get("recovery_pilot_pdb_id")
        smoke_manifest = self.dataset_dir() / "graph_manifest.csv"
        smoke_argv = [
            self.venv_python, "-m", module_name("run_real_complex_pilot.py"),
            "--dataset", str(self.dataset_dir()),
            "--data-root", str(resolve_path(self.config, self.config["paths"]["data_root"])),
            "--out-dir", str(smoke_dir / "real_complex"),
            "--targets", str(smoke_cfg.get("recovery_pilot_targets", 1)),
            "--sites", str(smoke_cfg.get("recovery_pilot_sites", 6)),
            "--seeds", *[str(s) for s in smoke_cfg.get("recovery_pilot_seeds", [42])],
            "--max-evals", str(smoke_cfg.get("recovery_pilot_max_evals", 12)),
            "--outputs", str(smoke_cfg.get("recovery_pilot_outputs", 20)),
            "--pruning", "contact",  # avoid requiring a trained checkpoint for the smoke check
            "--rotamer-mode", str(smoke_rotamer_mode),
            "--rotamer-library", str(smoke_rotamer_library),
        ]
        if smoke_target:
            smoke_argv += ["--pdb-id", str(smoke_target)]
        if smoke_manifest.is_file():
            checks.append(("real_complex_smoke", smoke_argv))
        else:
            print("[smoke_check] dataset graph manifest not yet built; skipping the recovery sub-check "
                  "(expected before queue_freeze has run).")

        failures = []
        for name, argv in checks:
            returncode, log_path = self._run_subprocess(f"smoke_{name}", argv)
            if returncode != 0:
                failures.append(f"{name} exited {returncode} (see {log_path})")
        status = "completed" if not failures else "failed"
        detail = ("; ".join(failures) if failures else
                  f"All {len(checks)} smoke check(s) passed." if checks else
                  "No smoke check could run yet: this run has no dataset, which is expected before "
                  "queue_freeze. Re-run with --only smoke_check --resume <run> to exercise them.")
        atomic_write_json(smoke_dir/"smoke_summary.json",{
            "status":status,
            "checks":[{"name":name,"argv":argv} for name,argv in checks],
            "failures":failures,
            "closed":True,
        })
        return StageResult("smoke_check", status, started, utc_timestamp(), 0 if not failures else 1, detail)

    # ================================================================
    # Stage 2: data audit
    # ================================================================
    def stage_data_audit(self) -> StageResult:
        started = utc_timestamp()
        cfg = self.config.get("data_audit", {})
        argv = [
            self.venv_python, "-m", module_name("audit_all_datasets.py"),
            "--data", str(resolve_path(self.config, self.config["paths"]["data_root"])),
            "--workers", str(cfg.get("workers", 4)),
            "--limit", str(cfg.get("limit", 0)),
            "--out", str(self.run_dir / "audit"),
            "--interface-contact-cutoff", str(cfg.get("interface_contact_cutoff_angstrom", 4.5)),
            "--max-resolution", str(cfg.get("max_resolution_angstrom", 3.0)),
            "--min-interresidue-heavy-distance", str(cfg.get(
                "min_interresidue_heavy_distance_angstrom",1.0)),
            "--min-interface-occupancy", str(cfg.get("min_interface_occupancy", 0.90)),
        ]
        if cfg.get("allow_interface_altloc", False):
            argv.append("--allow-interface-altloc")
        if cfg.get("allow_unknown_resolution", False):
            argv.append("--allow-unknown-resolution")
        if cfg.get("allow_incomplete_interface_sidechains", False):
            argv.append("--allow-incomplete-interface-sidechains")
        returncode, log_path = self._run_subprocess("data_audit", argv)
        expected = [self.run_dir / "audit" / name for name in
                    ("data_audit_report.md", "data_audit_details.csv",
                     "data_audit_details.jsonl", "data_audit_inventory.json", "data_audit_db55_pairs.json")]
        ok, artifact_detail = self._artifacts_present(expected)
        if returncode != 0 or not ok:
            return StageResult("data_audit", "failed", started, utc_timestamp(), returncode,
                                f"audit_all_datasets.py exited {returncode}; {artifact_detail} (see {log_path})",
                                argv, str(log_path), ok)
        return StageResult("data_audit", "completed", started, utc_timestamp(), returncode,
                            artifact_detail, argv, str(log_path), ok)

    # ================================================================
    # Stage 3: queue freeze + isolation (no cap) + graph construction,
    # THEN the new frozen, blind validation-target queue.
    # ================================================================
