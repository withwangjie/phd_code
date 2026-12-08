"""Queue-freeze stage mixin for DataStagesMixin."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, List
from nanoqc.common.repo_io import iter_jsonl, module_name, sha256_file as sha256_of
from nanoqc.common.seed_streams import derive_streams
from nanoqc.pipeline.orchestrator_common import (
    StageResult,
    atomic_write_json,
    cluster_adequacy,
    resolve_path,
    utc_timestamp,
)
from nanoqc.pipeline.run_records import save_derived_child


class QueueFreezeStageMixin:
    """Preregistration queue-freeze stage helper."""

    def stage_queue_freeze(self) -> StageResult:
        started = utc_timestamp()
        streams = derive_streams(self.config["master_seed"])
        qf_cfg = self.config["queue_freeze"]
        dataset_dir = self.dataset_dir()

        # 3a. Uncapped, deduplicated, isolated graph construction / split.
        graph_argv = [
            self.venv_python, "-m", module_name("build_final_pyg_dataset.py"),
            "--out", str(dataset_dir),
            "--workers", str(qf_cfg["graph_build"].get("workers", 2)),
            "--audit-dir", str(self.run_dir / "audit"),
            "--data-root", str(resolve_path(self.config, self.config["paths"]["data_root"])),
            "--vhh-identity-threshold", str(qf_cfg["homology_isolation"].get("vhh_full_chain_identity", 0.80)),
            "--cdr-h3-identity-threshold", str(qf_cfg["homology_isolation"].get("cdr_h3_identity", 0.50)),
            "--antigen-identity-threshold", str(qf_cfg["homology_isolation"].get("antigen_identity", 0.30)),
            "--antigen-min-length-coverage", str(qf_cfg["homology_isolation"].get("antigen_min_length_coverage", 0.70)),
            "--interface-label-cutoff", str(qf_cfg["graph_build"].get("interface_label_cutoff_angstrom", 4.5)),
            "--interface-sensitivity-cutoffs", *[
                str(v) for v in qf_cfg["graph_build"].get(
                    "interface_sensitivity_cutoffs_angstrom", [3.5, 5.0])
            ],
            "--intra-chain-ca-cutoff", str(qf_cfg["graph_build"].get("intra_chain_ca_cutoff_angstrom", 8.0)),
            "--cross-partner-knn-k", str(qf_cfg["graph_build"].get("cross_partner_knn_k", 3)),
            "--min-interface-residues", str(qf_cfg["graph_build"].get("min_interface_residues", 15)),
        ]
        clustering_cfg = qf_cfg.get("independence_clustering", {}) or {}
        source_cluster_map_path = (
            resolve_path(self.config, clustering_cfg.get("cluster_map", ""))
            if clustering_cfg.get("cluster_map") else None
        )
        cluster_map_path=self.frozen_cluster_map_path()
        cluster_map_path.parent.mkdir(parents=True,exist_ok=True)
        pair_setting=clustering_cfg.get("pair_tsv")
        pair_path=resolve_path(self.config,pair_setting) if pair_setting else None
        # Preserve singleton structures even when the external pair table omits
        # self hits: derive a frozen PDB universe from this run's audit ledger.
        universe_path=self.run_dir/"audit"/"cluster_universe.txt"
        audit_jsonl=self.run_dir/"audit"/"data_audit_details.jsonl"
        if audit_jsonl.is_file() and not universe_path.is_file():
            from nanoqc.data.audit_all_datasets import formal_clustering_pdb_ids
            # A truncated ledger line is skipped, as before.
            audit_rows=list(iter_jsonl(audit_jsonl,skip_undecodable=True))
            # Match the graph-builder's source precedence and row-level QC
            # before clustering: excluded structures must not bridge otherwise
            # independent antigen-fold components.
            ids=set(formal_clustering_pdb_ids(
                audit_rows,
                qf_cfg["graph_build"].get("min_interface_residues", 15),
            ))
            # External VHH structures are part of the SAME frozen structural
            # similarity universe. They must not be appended as untracked
            # singleton clusters only at external-validation time.
            external_cfg=(self.config.get("external_validation",{}) or {}).get("external_vhh",{}) or {}
            external_graph_dir,external_source_dir,external_from_run=self.external_vhh_dirs()
            # A holdout carved from this run's own audited data is already in
            # the universe; only a genuinely external set adds PDBs to it.
            if external_cfg.get("required",False) and not external_from_run:
                if not external_graph_dir.is_dir():
                    return StageResult(
                        "queue_freeze","failed",started,utc_timestamp(),None,
                        f"External VHH graph directory required for frozen clustering universe: {external_graph_dir}")
                if not external_source_dir.is_dir():
                    return StageResult(
                        "queue_freeze","failed",started,utc_timestamp(),None,
                        f"External VHH raw-structure directory required: {external_source_dir}")
                from nanoqc.data.audit_external_vhh_independence import graph_sequences
                external_ids=set()
                for graph_path in sorted(external_graph_dir.glob("*.pt")):
                    pdb=graph_sequences(graph_path,external_source_dir)["pdb_id"]
                    if not pdb:
                        return StageResult(
                            "queue_freeze","failed",started,utc_timestamp(),None,
                            f"External graph lacks PDB identity: {graph_path}")
                    external_ids.add(pdb)
                if not external_ids:
                    return StageResult(
                        "queue_freeze","failed",started,utc_timestamp(),None,
                        f"No external VHH graphs found for frozen clustering universe: {external_graph_dir}")
                ids.update(external_ids)
            universe_path.write_text("\n".join(sorted(ids))+"\n",encoding="utf-8")

        if clustering_cfg.get("required",False) and clustering_cfg.get("build_per_run",False):
            external_cfg=(self.config.get("external_validation",{}) or {}).get("external_vhh",{}) or {}
            if external_cfg.get("required",False) and external_cfg.get("graph_dir"):
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    "Run-local Foldseek auto-build requires the internal antigen-fold holdout; "
                    "external VHH candidates need their own declared Foldseek preparation")
            pair_path=self.run_local_foldseek_pairs()
            ok,detail=self._ensure_run_local_foldseek_pairs(
                universe_path,audit_jsonl,int(qf_cfg["graph_build"].get("min_interface_residues",15)))
            if not ok:
                return StageResult("queue_freeze","failed",started,utc_timestamp(),None,detail)

        if clustering_cfg.get("required",False) and pair_path is not None and pair_path.is_file():
            universe_ids={
                line.strip().lower() for line in universe_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            query_col=int(clustering_cfg.get("query_column",0))
            target_col=int(clustering_cfg.get("target_column",1))
            covered_ids=set()
            # Streamed: this table has millions of rows, and reading it whole
            # held the entire file plus a list of its lines in memory (A36).
            with pair_path.open(encoding="utf-8-sig") as pair_handle:
                for raw_line in pair_handle:
                    line=raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    fields=line.split("\t")
                    if len(fields)<=max(query_col,target_col):
                        continue
                    for idx in (query_col,target_col):
                        token=Path(fields[idx].strip()).name
                        lower=token.lower()
                        for suffix in (".cif.gz",".pdb.gz",".cif",".pdb",".mmcif"):
                            if lower.endswith(suffix):
                                token=token[:-len(suffix)]
                                break
                        if token:
                            covered_ids.add(token[:4].lower() if len(token)>=4 else token.lower())
            missing_pair_coverage=sorted(universe_ids-covered_ids)
            if missing_pair_coverage:
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    f"Frozen structure-similarity pair table {pair_path} covers "
                    f"{len(universe_ids) - len(missing_pair_coverage)} of this run's {len(universe_ids)} "
                    f"universe PDBs; {len(missing_pair_coverage)} are not demonstrated as searched, e.g. "
                    f"{missing_pair_coverage[:20]}. Rebuild it against THIS run's universe: "
                    f"prepare_external_vhh.sh foldseek --run-dir {self.run_dir} --force"
                )

        if not cluster_map_path.is_file():
            if pair_path is not None and pair_path.is_file():
                cluster_argv=[
                    self.venv_python,"-m", module_name("build_independence_cluster_map.py"),
                    "--pairs",str(pair_path),"--out-json",str(cluster_map_path),
                    "--min-score",str(clustering_cfg.get("min_score",0.50)),
                    "--query-column",str(clustering_cfg.get("query_column",0)),
                    "--target-column",str(clustering_cfg.get("target_column",1)),
                    "--score-column",str(clustering_cfg.get("score_column",2)),
                    "--score-semantics",str(clustering_cfg.get("score_semantics","unspecified")),
                ]
                if universe_path.is_file():
                    cluster_argv += ["--universe",str(universe_path)]
                cluster_rc,cluster_log=self._run_subprocess("build_independence_cluster_map",cluster_argv)
                if cluster_rc!=0 or not cluster_map_path.is_file():
                    return StageResult(
                        "queue_freeze","failed",started,utc_timestamp(),cluster_rc,
                        f"Family/structure cluster-map generation failed; see {cluster_log}",
                        cluster_argv,str(cluster_log),False,
                    )
            elif source_cluster_map_path is not None and source_cluster_map_path.is_file():
                shutil.copy2(source_cluster_map_path,cluster_map_path)
                source_prov=source_cluster_map_path.with_suffix(".provenance.json")
                if source_prov.is_file():
                    shutil.copy2(source_prov,cluster_map_path.with_suffix(".provenance.json"))
            elif clustering_cfg.get("required",False):
                return StageResult(
                    "queue_freeze", "failed", started, utc_timestamp(), None,
                    f"Required cluster map missing and no usable frozen pair TSV/source map is available: "
                    f"source_map={source_cluster_map_path}, pairs={pair_path}",
                )

        # A pre-existing map is accepted only if its provenance binds it to
        # the configured frozen pair table and score threshold.
        if cluster_map_path is not None and cluster_map_path.is_file() and pair_path is not None:
            provenance_path=cluster_map_path.with_suffix(".provenance.json")
            if not provenance_path.is_file():
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    f"Cluster map lacks provenance: {provenance_path}"
                )
            cluster_prov=json.loads(provenance_path.read_text(encoding="utf-8"))
            expected_pair_sha=sha256_of(pair_path) if pair_path.is_file() else None
            if cluster_prov.get("source_pairs_sha256") != expected_pair_sha:
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    "Cluster-map provenance does not match configured pair TSV"
                )
            if not math.isclose(
                float(cluster_prov.get("min_score",float("nan"))),
                float(clustering_cfg.get("min_score",0.50)),
                rel_tol=0.0,abs_tol=1e-12
            ):
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    "Cluster-map provenance min_score does not match frozen config"
                )
            for key in ("query_column","target_column","score_column"):
                if int(cluster_prov.get(key,-1)) != int(clustering_cfg.get(key,{"query_column":0,"target_column":1,"score_column":2}[key])):
                    return StageResult(
                        "queue_freeze","failed",started,utc_timestamp(),None,
                        f"Cluster-map provenance {key} does not match frozen config"
                    )
            if str(cluster_prov.get("score_semantics","")) != str(clustering_cfg.get("score_semantics","unspecified")):
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    "Cluster-map score semantics do not match frozen config"
                )
            if (cluster_prov.get("score_header_validated") is not True
                    or cluster_prov.get("score_field") != str(clustering_cfg.get("score_semantics",""))):
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    "Cluster-map provenance lacks a validated TM-score column header"
                )
            if int(cluster_prov.get("skipped_rows",-1)) != 0:
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    "Cluster-map provenance reports malformed pair rows"
                )
            if universe_path.is_file():
                universe_sha=sha256_of(universe_path)
                if cluster_prov.get("universe_sha256") != universe_sha:
                    return StageResult(
                        "queue_freeze","failed",started,utc_timestamp(),None,
                        "Cluster-map provenance is not bound to this run's audited PDB universe"
                    )
        if cluster_map_path is not None and cluster_map_path.is_file() and universe_path.is_file():
            cluster_map_payload=json.loads(cluster_map_path.read_text(encoding="utf-8"))
            required_universe={
                line.strip().lower() for line in universe_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            missing_universe=sorted(required_universe-set(str(k).lower() for k in cluster_map_payload))
            if missing_universe:
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),None,
                    f"Frozen cluster map does not cover the complete internal+external universe: "
                    f"{missing_universe[:20]}"
                )
        if clustering_cfg.get("required", False) and (
            cluster_map_path is None or not cluster_map_path.is_file()
        ):
            return StageResult(
                "queue_freeze","failed",started,utc_timestamp(),None,
                f"Required family/domain/structure cluster map missing: {cluster_map_path}",
            )
        if cluster_map_path is not None and cluster_map_path.is_file():
            graph_argv += ["--cluster-map", str(cluster_map_path)]
        if qf_cfg["graph_build"].get("include_db55_auxiliary", False):
            graph_argv.append("--include-db55-auxiliary")
        if qf_cfg["graph_build"].get("no_cap", True):
            graph_argv += ["--no-cap", "--partition-seed", str(streams["partition"])]
        else:
            graph_argv += ["--target-hard", str(qf_cfg["graph_build"].get("target_hard_if_capped", 500)),
                            "--partition-seed", str(streams["partition"])]
        holdout_cfg = qf_cfg.get("antigen_fold_holdout", {}) or {}
        holdout_json = self.run_dir / "independence" / "antigen_fold_holdout.json"
        reuse_holdout=False
        if holdout_cfg.get("enabled", False) and holdout_json.is_file():
            reuse_holdout,holdout_detail=self._validate_frozen_antigen_holdout()
            if not reuse_holdout:
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),1,
                    "Existing antigen-fold holdout is inconsistent and cannot be safely rebuilt in-place: "
                    +holdout_detail+". Start a fresh run directory.",
                )

        graph_expected = [dataset_dir / name for name in
                           ("graph_manifest.csv", "graph_manifest.json",
                            "run_summary.json", "graph_dataset_delivery_report.md")]
        if reuse_holdout:
            graph_ok,graph_detail=self._artifacts_present(graph_expected)
            graph_log=self.log_dir/"queue_freeze_graph_build.log"
            returncode=0
            if not graph_ok:
                return StageResult(
                    "queue_freeze","failed",started,utc_timestamp(),1,
                    "Frozen holdout is valid but its parent graph-build artifacts are incomplete: "
                    +graph_detail+". Start a fresh run directory.",
                )
            graph_detail="Reused verified frozen antigen-fold holdout; graph rebuild skipped."
        else:
            if (dataset_dir / "run_summary.json").is_file():
                graph_argv.append("--resume")
            returncode, graph_log = self._run_subprocess("queue_freeze_graph_build", graph_argv)
            graph_ok, graph_detail = self._artifacts_present(graph_expected)
            if returncode != 0 or not graph_ok:
                return StageResult("queue_freeze", "failed", started, utc_timestamp(), returncode,
                                    f"build_final_pyg_dataset.py exited {returncode}; {graph_detail} (see {graph_log})",
                                    graph_argv, str(graph_log), graph_ok)

        # 3a2. Antigen-fold holdout (PROTOCOL_AMENDMENTS.md A10). Carved BEFORE
        # the validation queue is frozen and before any training, so the queue
        # is selected from the data the pipeline will actually train on, and
        # held-out complexes can never reach training or calibration.
        if holdout_cfg.get("enabled", False) and not reuse_holdout:
            holdout_argv = [
                self.venv_python, "-m", module_name("carve_holdout_clusters.py"),
                "--dataset-dir", str(dataset_dir),
                "--audit-dir", str(self.run_dir / "audit"),
                "--fold", str(holdout_cfg.get("fold", 1)),  # "1" or "1,2" (A13)
                "--min-clusters", str(holdout_cfg.get("min_components", 10)),
                "--min-train-components", str(holdout_cfg.get("min_train_components", 20)),
                "--vhh-identity-threshold", str(self.config["queue_freeze"]["homology_isolation"].get("vhh_full_chain_identity", 0.80)),
                "--cdr-h3-identity-threshold", str(self.config["queue_freeze"]["homology_isolation"].get("cdr_h3_identity", 0.50)),
                "--antigen-identity-threshold", str(self.config["queue_freeze"]["homology_isolation"].get("antigen_identity", 0.30)),
                "--antigen-min-length-coverage", str(self.config["queue_freeze"]["homology_isolation"].get("antigen_min_length_coverage", 0.70)),
                "--out-json", str(holdout_json),
            ]
            holdout_rc, holdout_log = self._run_subprocess("carve_holdout_clusters", holdout_argv)
            if holdout_rc != 0 or not holdout_json.is_file():
                return StageResult(
                    "queue_freeze", "failed", started, utc_timestamp(), holdout_rc,
                    f"Antigen-fold holdout could not be carved (exit={holdout_rc}; see {holdout_log})",
                    holdout_argv, str(holdout_log), False)

        # 3b. Frozen, blind validation-target queue (explicitly excludes the
        # historical dev queue; seeded-random, never "smallest first").
        #
        # (requirement #1/#3, corrected) `vq_cfg["pruning"]` ("egnn") is the
        # REAL, final validation protocol -- it is never silently downgraded
        # here. But queue_freeze runs BEFORE egnn_train in STAGE_ORDER, so
        # this bootstrap call cannot use a trained checkpoint yet. Since
        # eligibility (PDB overlap / chain identity / CDR-H3 identity /
        # structural viability such as "enough chemically movable
        # VHH candidate sites") does NOT depend on pruning strategy -- only the
        # final residue ranking within an already-eligible target does --
        # this bootstrap call uses `eligibility_bootstrap_pruning` (a cheap,
        # checkpoint-free strategy, e.g. "contact") ONLY to decide TRUE
        # target membership; it is refused if ever misconfigured to "egnn"
        # (that would reintroduce the not-yet-trained-weights dependency).
        # The exact same frozen set is then reproduced explicitly in
        # stage_structure_experiment via --pdb-allowlist-file (never by
        # re-derivation alone), where REAL site selection happens with the
        # actual `pruning` ("egnn") and the by-then-trained checkpoint.
        vq_cfg = qf_cfg["validation_queue"]
        dev_cfg = qf_cfg["dev_queue"]
        # Target membership is frozen without any residue-ranking strategy.
        # --eligibility-only verifies only that enough chemically movable,
        # Dunbrack/Amber-compatible VHH sites exist. Formal EGNN ranking is
        # deferred until stage_structure_experiment, after training.
        bootstrap_pruning = vq_cfg.get("eligibility_bootstrap_pruning", "contact")
        validation_seed = save_derived_child(streams, "perturb", "validation_queue_selection_order")
        validation_root = self.run_dir / "validation_queue"
        validation_dir = validation_root / "freeze"
        vq_argv = [
            self.venv_python, "-m", module_name("run_real_complex_pilot.py"),
            "--dataset", str(dataset_dir),
            "--data-root", str(resolve_path(self.config, self.config["paths"]["data_root"])),
            "--out-dir", str(validation_dir),
            "--targets", str(vq_cfg.get("target_count", 0)),
            "--sites", str(vq_cfg.get("sites", 6)),
            "--vhh-identity-threshold", str(qf_cfg["homology_isolation"].get("vhh_full_chain_identity", 0.80)),
            "--cdr-h3-identity-threshold", str(qf_cfg["homology_isolation"].get("cdr_h3_identity", 0.50)),
            "--antigen-identity-threshold", str(qf_cfg["homology_isolation"].get("antigen_identity", 0.30)),
            "--antigen-min-length-coverage", str(qf_cfg["homology_isolation"].get("antigen_min_length_coverage", 0.70)),
            "--antigen-proximity-scale", str(self.config.get("structure_experiment", {}).get("antigen_proximity_scale_angstrom", 6.0)),
            "--contact-ca-cutoff", str(self.config.get("structure_experiment", {}).get("contact_ca_cutoff_angstrom", 8.0)),
            "--rotamer-mode", str(self.config.get("structure_experiment", {}).get("rotamer_model", {}).get("mode", "dunbrack2010")),
            "--rotamer-library", str(resolve_path(self.config, self.config.get("structure_experiment", {}).get("rotamer_model", {}).get("library_path", "data/rotamer/ALL.bbdep.rotamers.lib"))),
            "--rotamer-probability-floor", str(self.config.get("structure_experiment", {}).get("rotamer_model", {}).get("probability_floor", 1e-4)),
            "--rotamer-sigma-offsets", *[str(v) for v in self.config.get("structure_experiment", {}).get("rotamer_model", {}).get("sigma_offsets", [-1.0,0.0,1.0])],
            "--seeds", str(streams["perturb"]),
            "--master-seed", str(self.config["master_seed"]),
            "--pruning", bootstrap_pruning,
            "--eligibility-only",
            "--exclude-pdb", *dev_cfg.get("excluded_pdb", []),
            "--dev-exposed-pdb", *dev_cfg.get("excluded_pdb", []),
            "--selection-order", vq_cfg.get("selection_order", "seeded_random"),
            "--selection-seed", str(validation_seed),
            "--queue-role", "validation",
            "--prepare-only",
        ]
        if cluster_map_path is not None and cluster_map_path.is_file():
            vq_argv += ["--cluster-map", str(cluster_map_path)]
        hardware=self.config.get("hardware",{})
        vq_argv += ["--preparation-workers",str(hardware.get("structural_prepare_workers",1)),
                    "--workers-per-gpu",str(hardware.get("structural_prepare_workers_per_gpu",1)),
                    "--gpu-devices",*[str(d) for d in hardware.get("structural_gpu_devices",
                                                                      [hardware.get("openmm_device","0")])]]
        returncode, vq_log = self._run_subprocess("queue_freeze_validation_queue", vq_argv)
        vq_expected = [validation_dir / name for name in ("eligibility.json", "selected_targets.json")]
        vq_ok, vq_detail = self._artifacts_present(vq_expected)
        if returncode != 0 or not vq_ok:
            return StageResult("queue_freeze", "failed", started, utc_timestamp(), returncode,
                                f"run_real_complex_pilot.py (validation queue) exited {returncode}; {vq_detail} (see {vq_log})",
                                vq_argv, str(vq_log), vq_ok)
        selected_path=validation_dir/"selected_targets.json"
        eligibility_path=validation_dir/"eligibility.json"
        freeze_manifest_path=validation_dir/"freeze_manifest.json"
        cluster_provenance_path=cluster_map_path.with_suffix(".provenance.json")
        freeze_manifest=dict(
            schema_version=2,
            selected_targets_sha256=sha256_of(selected_path),
            eligibility_sha256=sha256_of(eligibility_path),
            graph_manifest_sha256=sha256_of(dataset_dir/"graph_manifest.csv"),
            cluster_map_sha256=(sha256_of(cluster_map_path) if cluster_map_path.is_file() else None),
            cluster_map_provenance_sha256=(
                sha256_of(cluster_provenance_path) if cluster_provenance_path.is_file() else None),
            cluster_universe_sha256=(
                sha256_of(universe_path) if universe_path.is_file() else None),
        )
        atomic_write_json(freeze_manifest_path,freeze_manifest)
        if not cluster_map_path.is_file():
            return StageResult("queue_freeze","failed",started,utc_timestamp(),1,
                               f"Cluster adequacy check needs the run-local cluster map: {cluster_map_path}",
                               graph_argv + ["&&"] + vq_argv, f"{graph_log};{vq_log}", False)
        adequacy=cluster_adequacy(self.config,dataset_dir,selected_path,cluster_map_path)
        atomic_write_json(self.run_dir/"independence"/"cluster_adequacy.json",adequacy)
        if not adequacy["adequate"]:
            return StageResult("queue_freeze","failed",started,utc_timestamp(),1,
                               "Insufficient independent clusters for preregistered inference, detected "
                               "before any training or outcome: "+"; ".join(adequacy["shortfalls"]),
                               graph_argv + ["&&"] + vq_argv, f"{graph_log};{vq_log}", False)
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        cap_label = vq_cfg.get("target_count", 0) or "unlimited (all qualifying targets)"
        detail = (f"Graph build: {graph_detail} Validation queue: {len(selected)} targets frozen "
                  f"(cap: {cap_label}; dev queue excluded+exposure-flagged: {dev_cfg.get('excluded_pdb', [])}; "
                  f"selected_targets_sha256={freeze_manifest['selected_targets_sha256']}). {vq_detail}")
        return StageResult("queue_freeze", "completed", started, utc_timestamp(), 0, detail,
                            graph_argv + ["&&"] + vq_argv, f"{graph_log};{vq_log}", True)
