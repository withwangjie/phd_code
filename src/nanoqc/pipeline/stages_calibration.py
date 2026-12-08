"""Energy-calibration stage mixin for TrainingStagesMixin."""
from __future__ import annotations

import concurrent.futures
import json
import math
from pathlib import Path
from typing import List
from nanoqc.common.repo_io import module_name, sha256_file as sha256_of
from nanoqc.common.seed_streams import derive_child_seed, derive_streams
from nanoqc.pipeline.orchestrator_common import (
    StageResult,
    atomic_write_json,
    calibration_solver_args,
    quantum_primary,
    resolve_path,
    utc_timestamp,
)


class CalibrationSensitivityStagesMixin:
    """Energy calibration stage implementation."""

    # ================================================================
    # Stage 5: TRAIN-only coarse-to-Amber energy calibration
    # ================================================================
    def stage_energy_calibration(self) -> StageResult:
        started = utc_timestamp()
        qc_cfg = self.config["qc_benchmark"]
        cal_cfg = qc_cfg.get("energy_calibration", {}) or {}
        diagnostic = cal_cfg.get("mode", "frozen") == "diagnostic"
        rot_cfg = qc_cfg.get("rotamer_model", {}) or {}
        ff = qc_cfg.get("coarse_force_field", {}) or {}
        training_csv = self.run_dir / cal_cfg.get("training_csv", "calibration/coarse_to_amber_train.csv")
        calibration_file = self.run_dir / cal_cfg.get("calibration_file", "calibration/coarse_to_amber.json")
        provenance = training_csv.with_suffix(".provenance.json")
        training_csv.parent.mkdir(parents=True, exist_ok=True)
        calibration_file.parent.mkdir(parents=True, exist_ok=True)
        def diagnostic_failure(detail: str, argv: Optional[List[str]] = None,
                               log_path: Optional[Path] = None,
                               returncode: Optional[int] = None) -> StageResult:
            if not diagnostic:
                return StageResult("energy_calibration", "failed", started, utc_timestamp(),
                                   returncode, detail, argv or [],
                                   str(log_path) if log_path else None, False)
            report=self.run_dir/"calibration"/"calibration_report.md"
            report.write_text("# Amber calibration diagnostic\n\nFit status: failed\n"
                              f"Failure: {detail}\nCoefficients applied to solvers: no\n",
                              encoding="utf-8")
            atomic_write_json(self.run_dir/"calibration"/"diagnostic_assessment.json",{
                "schema":"amber_calibration_diagnostic_v1",
                "fit_status":"failed",
                "accepted":False,
                "applied_to_solver":False,
                "failure_reasons":[detail],
                "training_csv_sha256":sha256_of(training_csv) if training_csv.is_file() else None,
                "provenance_sha256":sha256_of(provenance) if provenance.is_file() else None,
                "calibration_sha256":sha256_of(calibration_file) if calibration_file.is_file() else None,
            })
            return StageResult("energy_calibration", "completed_with_failures", started,
                               utc_timestamp(), returncode, detail, argv or [],
                               str(log_path) if log_path else None, True)
        rotamer_library = resolve_path(
            self.config, rot_cfg.get("library_path", "data/rotamer/ALL.bbdep.rotamers.lib")
        )
        if rot_cfg.get("mode","dunbrack2010")=="dunbrack2010" and not rotamer_library.is_file():
            return diagnostic_failure(f"Required Dunbrack library missing: {rotamer_library}")
        if cal_cfg.get("selection_mode","egnn")=="egnn":
            checkpoint=self.checkpoint_dir()/qc_cfg.get("checkpoint","best_egnn_pruning.pt")
            if not checkpoint.is_file():
                return diagnostic_failure(
                    f"EGNN-selected calibration requires trained checkpoint: {checkpoint}")
        argv = [
            self.venv_python, "-m", module_name("generate_energy_calibration_dataset.py"),
            "--dataset", str(self.dataset_dir()),
            "--data-root", str(resolve_path(self.config, self.config["paths"]["data_root"])),
            "--rotamer-mode", str(rot_cfg.get("mode","dunbrack2010")),
            "--rotamer-library", str(rotamer_library),
            "--selection-mode", str(cal_cfg.get("selection_mode","egnn")),
            "--checkpoint", str(self.checkpoint_dir()/qc_cfg.get("checkpoint","best_egnn_pruning.pt")),
            "--vhh-identity-threshold", str(self.config["queue_freeze"]["homology_isolation"].get("vhh_full_chain_identity",0.80)),
            "--cdr-h3-identity-threshold", str(self.config["queue_freeze"]["homology_isolation"].get("cdr_h3_identity",0.50)),
            "--antigen-identity-threshold", str(self.config["queue_freeze"]["homology_isolation"].get("antigen_identity",0.30)),
            "--antigen-min-length-coverage", str(self.config["queue_freeze"]["homology_isolation"].get("antigen_min_length_coverage",0.70)),
            "--antigen-guidance-weight", str(qc_cfg.get("antigen_guidance_weight",0.25)),
            "--out-csv", str(training_csv),
            "--out-provenance", str(provenance),
            "--assignments-per-complex", str(cal_cfg.get("assignments_per_complex", 64)),
            "--active-sites", str(cal_cfg.get("active_sites", qc_cfg.get("active_sites", 6))),
            "--radius", str(cal_cfg.get("radius_angstrom", qc_cfg.get("radii", [6.0])[0])),
            "--seed", str(derive_child_seed(
                derive_streams(self.config["master_seed"])["partition"], "energy_calibration")),
            "--antigen-proximity-scale", str(qc_cfg.get("antigen_proximity_scale_angstrom", 6.0)),
            "--contact-ca-cutoff", str(qc_cfg.get("contact_ca_cutoff_angstrom", 8.0)),
            "--nonbonded-cutoff", str(ff.get("cutoff_angstrom", 8.0)),
            "--softcore-delta", str(ff.get("softcore_delta_angstrom", 0.5)),
            "--hard-core-fraction", str(ff.get("hard_core_fraction", 0.72)),
            "--hard-sphere-penalty", str(ff.get("hard_sphere_penalty", 25.0)),
            "--lj-repulsion-cap", str(ff.get("lj_repulsion_cap", 50.0)),
            "--lj-attraction-cap", str(ff.get("lj_attraction_cap", 5.0)),
            "--coulomb-cap", str(ff.get("coulomb_cap", 20.0)),
            "--dielectric-base", str(ff.get("dielectric_base", 4.0)),
            "--dielectric-slope", str(ff.get("dielectric_slope", 2.0)),
            "--thermal-energy-kcal", str(ff.get("thermal_energy_kcal", 0.593)),
            "--rotamer-probability-floor", str(rot_cfg.get("probability_floor", 1e-4)),
            "--rotamer-sigma-offsets", *[str(v) for v in rot_cfg.get("sigma_offsets", [-1.0,0.0,1.0])],
            "--solvent-model", str((self.config.get("structure_experiment",{}) or {}).get("solvent_model","vacuum")),
        ]
        calibration_devices=[str(device) for device in self.config.get("hardware",{}).get(
            "structural_gpu_devices",[self.config.get("hardware",{}).get("openmm_device","0")])]
        hardware=self.config.get("hardware",{})
        argv += ["--workers",str(hardware.get("calibration_workers",len(calibration_devices))),
                 "--workers-per-gpu",str(hardware.get("calibration_workers_per_gpu",1)),
                 "--gpu-devices",*calibration_devices]
        cluster_path=self.frozen_cluster_map_path()
        if cluster_path is not None:
            if not cluster_path.is_file():
                return StageResult(
                    "energy_calibration","failed",started,utc_timestamp(),None,
                    f"Calibration requires frozen family/structure cluster map: {cluster_path}",
                )
            argv += ["--cluster-map", str(cluster_path)]
        max_complexes = int(cal_cfg.get("max_complexes", 0))
        if max_complexes:
            argv += ["--max-complexes", str(max_complexes)]
        returncode, log_path = self._run_subprocess("energy_calibration_dataset", argv)
        if returncode != 0 or not training_csv.is_file() or not provenance.is_file():
            # An interrupted computation is not a completed scientific diagnostic.
            return StageResult("energy_calibration", "failed", started, utc_timestamp(),
                returncode, f"Calibration dataset generation incomplete; see {log_path}",
                argv, str(log_path), False)

        generation=json.loads(provenance.read_text(encoding="utf-8"))
        limits=cal_cfg.get("acceptance", {}) or {}
        generation_failure_fraction=float(generation.get("generation_failure_fraction",1.0))
        max_failure_fraction=float(limits.get("max_generation_failure_fraction",1.0))
        attempted_complexes=int(generation.get("complexes_attempted",0))
        quality_exclusion_fraction=float(generation.get("input_quality_exclusion_fraction",1.0))
        quality_limit=limits.get("max_input_quality_exclusion_fraction")
        failed_checks=[]
        if not math.isfinite(quality_exclusion_fraction):
            return StageResult("energy_calibration","failed",started,utc_timestamp(),None,
                               "Calibration input-quality exclusion fraction is nonfinite",
                               argv,str(log_path),False)
        if quality_limit is not None and quality_exclusion_fraction > float(quality_limit):
            detail=(f"Calibration input-quality exclusion fraction {quality_exclusion_fraction:.4f} "
                    f"exceeds configured limit {float(quality_limit):.4f}")
            if not diagnostic:
                return StageResult("energy_calibration","failed",started,utc_timestamp(),None,
                                   detail,argv,str(log_path),False)
            failed_checks.append(detail)
        min_eligible=int(limits.get("min_eligible_complexes",0))
        if attempted_complexes < min_eligible:
            detail=f"Calibration has only {attempted_complexes} eligible complexes; minimum is {min_eligible}"
            if not diagnostic:
                return StageResult("energy_calibration","failed",started,utc_timestamp(),None,
                                   detail,argv,str(log_path),False)
            failed_checks.append(detail)
        if not math.isfinite(generation_failure_fraction):
            return StageResult("energy_calibration","failed",started,utc_timestamp(),None,
                               "Calibration row generation failure fraction is nonfinite",
                               argv,str(log_path),False)
        if generation_failure_fraction > max_failure_fraction:
            detail=(f"Calibration row generation failure fraction {generation_failure_fraction:.4f} "
                    f"exceeds {max_failure_fraction:.4f}")
            if not diagnostic:
                return StageResult("energy_calibration","failed",started,utc_timestamp(),None,
                                   detail,argv,str(log_path),False)
            failed_checks.append(detail)
        if cluster_path is not None:
            expected_cluster_sha=sha256_of(cluster_path)
            if generation.get("cluster_map_sha256") != expected_cluster_sha:
                return StageResult(
                    "energy_calibration","failed",started,utc_timestamp(),None,
                    "Calibration dataset provenance is not bound to the frozen cluster map",
                    argv,str(log_path),False,
                )

        fit_argv = [
            self.venv_python, "-m", module_name("batch_benchmark_hard_set.py"), "--research-ablation",
            "--fit-energy-calibration-csv", str(training_csv),
            "--fit-energy-calibration-out", str(calibration_file),
            "--calibration-ridge-alpha", str(cal_cfg.get("ridge_alpha", 1.0)),
        ]
        fit_returncode, fit_log = self._run_subprocess("energy_calibration_fit", fit_argv)
        fit_artifacts_ok = fit_returncode == 0 and calibration_file.is_file() and calibration_file.stat().st_size > 0
        if diagnostic and not fit_artifacts_ok:
            detail=f"Amber fit failed or its output is missing; see {fit_log}"
            if failed_checks:
                detail="; ".join([*failed_checks,detail])
            return diagnostic_failure(detail,
                                      fit_argv, fit_log, fit_returncode)
        ok = fit_artifacts_ok
        acceptance_detail = ""
        if ok:
            try:
                payload=json.loads(calibration_file.read_text(encoding="utf-8"))
                if not isinstance(payload,dict):
                    raise ValueError("Amber fit JSON must contain an object")
            except (OSError,ValueError) as exc:
                if diagnostic:
                    return diagnostic_failure(
                        f"Amber fit output is unreadable: {type(exc).__name__}: {exc}",
                        fit_argv,fit_log,fit_returncode)
                raise
            limits=cal_cfg.get("acceptance", {}) or {}
            checks=[
                ("cv_rmse_kcal","max_cv_rmse_kcal",lambda value,limit:value<=limit),
                ("cv_mae_kcal","max_cv_mae_kcal",lambda value,limit:value<=limit),
                ("cv_r2","min_cv_r2",lambda value,limit:value>=limit),
                ("cv_spearman","min_cv_spearman",lambda value,limit:value>=limit),
                ("calibration_rmse_improvement_kcal","min_rmse_improvement_kcal",
                    lambda value,limit:value>=limit),
            ]
            min_train_complexes=int(limits.get("min_train_complexes",0))
            min_train_groups=int(limits.get("min_train_groups",0))
            min_cv_folds=int(limits.get("min_cv_folds",0))
            if limits.get("require_family_grouped_cv",False) and payload.get("cv_grouping")!="family_cluster":
                failed_checks.append(
                    f"cv_grouping={payload.get('cv_grouping')} but family_cluster grouping is required"
                )
            observed_complexes=int(payload.get("n_train_complexes",0) or 0)
            observed_groups=int(payload.get("n_train_groups",0) or 0)
            observed_folds=int(payload.get("cv_fold_count",len(payload.get("cv_folds",[]) or [])) or 0)
            if observed_complexes < min_train_complexes:
                failed_checks.append(
                    f"n_train_complexes={observed_complexes} violates min_train_complexes={min_train_complexes}"
                )
            if observed_groups < min_train_groups:
                failed_checks.append(
                    f"n_train_groups={observed_groups} violates min_train_groups={min_train_groups}"
                )
            if observed_folds < min_cv_folds:
                failed_checks.append(
                    f"cv_fold_count={observed_folds} violates min_cv_folds={min_cv_folds}"
                )
            for metric,key,predicate in checks:
                if key not in limits:
                    continue
                value=payload.get(metric)
                limit=float(limits[key])
                if value is None or not math.isfinite(float(value)) or not predicate(float(value),limit):
                    failed_checks.append(f"{metric}={value} violates {key}={limit}")
            if failed_checks:
                ok=False
                acceptance_detail="; ".join(failed_checks)
        calibration_report=self.run_dir/"calibration"/"calibration_report.md"
        calibration_report.parent.mkdir(parents=True,exist_ok=True)
        payload_for_report={}
        if calibration_file.is_file():
            try: payload_for_report=json.loads(calibration_file.read_text(encoding="utf-8"))
            except Exception: payload_for_report={}
        calibration_report.write_text("\n".join([
            "# Energy calibration result",
            "",
            f"Protocol mode: {'diagnostic (not applied to solvers)' if diagnostic else 'frozen calibration'}",
            f"Status: {'accepted' if ok else 'failed'}",
            f"Training CSV: {training_csv}",
            f"Calibration JSON: {calibration_file}",
            f"Discovered training complexes: {generation.get('complexes_discovered','n/a')}",
            f"Input-quality exclusions: {len(generation.get('input_quality_exclusions',[]))} "
            f"({generation.get('input_quality_exclusion_fraction','n/a')})",
            f"Eligible calibration attempts: {generation.get('complexes_attempted','n/a')}",
            f"Generation failures among eligible attempts: {len(generation.get('failures',[]))} "
            f"({generation.get('generation_failure_fraction','n/a')})",
            f"Training complexes: {payload_for_report.get('n_train_complexes','n/a')}",
            f"Training family groups: {payload_for_report.get('n_train_groups','n/a')}",
            f"CV folds: {payload_for_report.get('cv_fold_count','n/a')}",
            f"CV RMSE (kcal/mol): {payload_for_report.get('cv_rmse_kcal','n/a')}",
            f"CV MAE (kcal/mol): {payload_for_report.get('cv_mae_kcal','n/a')}",
            f"CV R2: {payload_for_report.get('cv_r2','n/a')}",
            f"CV Spearman: {payload_for_report.get('cv_spearman','n/a')}",
            f"RMSE improvement (kcal/mol): {payload_for_report.get('calibration_rmse_improvement_kcal','n/a')}",
            "",
            f"Acceptance detail: {acceptance_detail or 'all configured acceptance gates passed'}",
        ])+"\n",encoding="utf-8")
        if diagnostic and fit_artifacts_ok:
            atomic_write_json(self.run_dir/"calibration"/"diagnostic_assessment.json", {
                "schema": "amber_calibration_diagnostic_v1",
                "fit_status": "completed",
                "accepted": bool(ok),
                "applied_to_solver": False,
                "failure_reasons": failed_checks,
                "training_csv_sha256": sha256_of(training_csv),
                "provenance_sha256": sha256_of(provenance),
                "calibration_sha256": sha256_of(calibration_file),
            })
        if diagnostic and fit_artifacts_ok:
            return StageResult(
                "energy_calibration", "completed" if ok else "completed_with_failures",
                started, utc_timestamp(), fit_returncode,
                ("Amber diagnostic passed its historical acceptance checks; coefficients remain unused"
                 if ok else "Amber diagnostic failed acceptance; coefficients remain unused: "
                         + acceptance_detail),
                fit_argv, str(fit_log), True,
            )
        return StageResult(
            "energy_calibration", "completed" if ok else "failed", started, utc_timestamp(),
            fit_returncode,
            (f"Training-only calibration frozen and accepted at {calibration_file}" if ok
             else f"Calibration failed acceptance: {acceptance_detail or 'fit/artifact failure'}; see {fit_log}"),
            fit_argv, str(fit_log), ok,
        )

