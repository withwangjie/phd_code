"""Regression tests for method-upgrade-v2 High/Medium formal-run repairs."""
from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

import nanoqc.experiments.batch_benchmark_hard_set as bbh
import nanoqc.data.build_final_pyg_dataset as dataset_builder
import nanoqc.reporting.generate_final_research_report as report
import nanoqc.experiments.run_real_complex_pilot as pilot
import nanoqc.pipeline.run_full_experiment as full
import nanoqc.pipeline.resolve_server_config as server_resolver
from nanoqc.pipeline.run_full_experiment import Orchestrator, StageResult, apply_runtime_mode_overrides



def _result_contract_source() -> str:
    """The full stage result contract: generic manifest checks plus per-stage table."""
    return (inspect.getsource(full.Orchestrator._validate_completed_stage_artifacts)
            + inspect.getsource(full.Orchestrator._validate_stage_contract))


def test_methods_evidence_register_covers_formal_design() -> None:
    source=(REPO/"docs"/"METHODS_EVIDENCE.md").read_text(encoding="utf-8")
    for token in (
        "E(n)-equivariant",
        "Dunbrack 2010",
        "heavy-atom distance <=4.5",
        "QAOA",
        "CVaR",
        "FASPR",
        "ff14SB",
        "OpenMM",
        "Foldseek",
        "Simulated annealing",
        "Study-specific preregistration",
        "GLINTER",
        "CDR-H3 isolation",
        "identity <0.30 with >=0.70 coverage",
        "alpha=0.1",
    ):
        assert token in source


def test_final_report_embeds_methods_references() -> None:
    report_source=inspect.getsource(report)
    assert "METHODS_EVIDENCE.md" in report_source
    assert "section_literature_basis" in report_source
    assert "alpha=0.1 is literature-supported as an empirical CVaR setting" in report_source
    manifest_source=inspect.getsource(full.build_run_manifest)
    assert "methods_evidence_sha256" in manifest_source



def test_resume_rejects_methods_evidence_changes() -> None:
    source=inspect.getsource(full.main)
    assert 'previous.get("methods_evidence_sha256") != current["methods_evidence_sha256"]' in source
    assert "literature-evidence hash" in source



def test_server_resolver_preserves_target_global_batch() -> None:
    assert server_resolver._choose_ddp_ranks(1,4,4) == 1
    assert server_resolver._choose_ddp_ranks(2,4,4) == 2
    assert server_resolver._choose_ddp_ranks(3,4,4) == 2
    assert server_resolver._choose_ddp_ranks(4,4,4) == 4


def test_server_config_is_infrastructure_only() -> None:
    import yaml
    server=yaml.safe_load((REPO/"configs"/"server_config.yaml").read_text(encoding="utf-8"))
    assert "paths" in server and "resources" in server
    forbidden=("homology_isolation","active_sites","cvar_alpha","qaoa_objective","interface_label_cutoff_angstrom")
    rendered=json.dumps(server,sort_keys=True)
    assert all(key not in rendered for key in forbidden)



def test_unified_run_directory_inventory_and_summary(tmp_path: Path) -> None:
    run=tmp_path/"run"; run.mkdir()
    (run/"logs").mkdir()
    (run/"logs"/"x.log").write_text("ok",encoding="utf-8")
    results={"env_check": full.StageResult("env_check","completed","a","b",0,"ok")}
    # RUN_SUMMARY is "completed" only when the global results audit passed.
    (run/"EXPERIMENT_RESULTS_AUDIT.json").write_text(
        json.dumps({"all_required_results_present":True}),encoding="utf-8")
    full.write_run_inventory(run,results)
    inventory=json.loads((run/"artifact_inventory.json").read_text(encoding="utf-8"))
    summary=json.loads((run/"RUN_SUMMARY.json").read_text(encoding="utf-8"))
    assert any(x["path"]=="logs/x.log" for x in inventory["artifacts"])
    assert summary["status"]=="completed"
    assert summary["artifact_inventory"]=="artifact_inventory.json"


def test_one_click_launcher_uses_precreated_run_directory() -> None:
    source=(REPO/"scripts"/"run_full_experiment.sh").read_text(encoding="utf-8")
    assert '--run-dir "$RUN_DIR"' in source
    assert 'PREFLIGHT_LOG="$RUN_DIR/logs/formal_preflight_' in source
    assert 'LAUNCH_LOG="$RUN_DIR/logs/launch_' in source
    assert 'provenance/resolved_runtime_config.yaml' in source



def test_formal_result_contract_requires_core_experimental_outputs() -> None:
    source=_result_contract_source()
    for token in (
        'root/"metrics.csv"',
        'root/"summary.md"',
        'sensitivity_summary.csv',
        'sensitivity_summary.json',
        'sensitivity_summary.md',
        'real_complex_metrics.csv',
        'real_complex_report.md',
        'external_baseline_metrics.csv',
        'external_baseline_report.md',
        'statistics_outputs.json',
        'structure_statistics.json',
    ):
        assert token in source


def test_stage_results_manifest_is_written_and_required() -> None:
    source=inspect.getsource(full.Orchestrator)+inspect.getsource(full.OrchestratorExecutionMixin)
    assert "results_manifest_dir" in source
    assert "results_manifests" in source
    assert "_write_stage_results_manifest" in source
    assert "Missing stage results manifest" in source


def test_run_summary_requires_global_results_audit(tmp_path: Path) -> None:
    run=tmp_path/"run"; run.mkdir()
    (run/"EXPERIMENT_RESULTS_AUDIT.json").write_text(
        json.dumps({"all_required_results_present":False}),encoding="utf-8")
    results={"env_check":full.StageResult("env_check","completed","a","b",0,"ok")}
    full.write_run_inventory(run,results)
    summary=json.loads((run/"RUN_SUMMARY.json").read_text(encoding="utf-8"))
    assert summary["status"]=="failed"
    assert summary["results_audit_ok"] is False



def test_results_contract_is_frozen_and_archived() -> None:
    manifest_source=inspect.getsource(full.build_run_manifest)
    assert "results_contract_sha256" in manifest_source
    launcher=(REPO/"scripts"/"run_full_experiment.sh").read_text(encoding="utf-8")
    assert "provenance/RESULTS_CONTRACT.md" in launcher
    contract=(REPO/"docs"/"RESULTS_CONTRACT.md").read_text(encoding="utf-8")
    for token in (
        "qc_benchmark/metrics.csv",
        "sensitivity_summary.csv",
        "real_complex_metrics.csv",
        "external_baseline_metrics.csv",
        "structure_statistics.json",
        "EXPERIMENT_RESULTS_AUDIT.json",
    ):
        assert token in contract


def test_structure_contract_requires_per_target_recovery_outputs() -> None:
    source=_result_contract_source()
    assert 'target/"run_manifest.json"' in source
    assert 'target/"recovery_metrics.csv"' in source
    assert 'target/"recovery_report.md"' in source



def test_primary_statistics_freeze_every_case_dimension() -> None:
    source=inspect.getsource(bbh._paired_statistics_main)
    for token in (
        "--primary-pruning",
        "--primary-radius",
        "--primary-depth",
        "--primary-max-evals",
        "--primary-active-sites",
        "--primary-outputs",
        "--primary-objective",
        "--primary-restarts",
        "nonprimary_radius",
        "nonprimary_depth",
        "nonprimary_max_evals",
    ):
        assert token in source


def test_scaling_cases_require_exact_requested_rotamer_site_count() -> None:
    source=inspect.getsource(bbh._ablation_run_case)
    assert "len(qubo.site_to_variables) != active_sites" in source
    selector=inspect.getsource(__import__("nanoqc.model.model_egnn_pruning", fromlist=["_"]).select_ablation_active)
    assert "backbone_phi" in selector and "backbone_psi" in selector
    assert 'aa not in {"A", "G", "P", "C"} and backbone_ok' in selector
    assert "scores[candidates] = (distances < float(contact_ca_cutoff)).sum(1).float()" in selector
    assert "scores[cdr_allowed] += float(scores[candidates].max()) + 1.0" in selector


def test_structural_statistics_use_shared_sign_flip_protocol() -> None:
    import nanoqc.inference.analyze_structure_recovery as structure
    from nanoqc.inference import paired_statistics
    source=inspect.getsource(structure.sign_flip_p)
    assert "sign_flip_pvalue" in source
    assert "200000" not in source
    assert paired_statistics.SIGN_FLIP_EXACT_MAX_CLUSTERS == 16


def test_formal_statistics_require_scaling_outputs() -> None:
    source=_result_contract_source()
    assert "quantum_scaling_statistics.json" in source
    assert "quantum_scaling_statistics.md" in source
    assert "min_scaling_clusters" in inspect.getsource(full._validate_scientific_config)


def test_statistics_reuse_run_local_frozen_cluster_map() -> None:
    source=inspect.getsource(full.Orchestrator.stage_statistics)
    assert "statistics_cluster_path = self.frozen_cluster_map_path()" in source
    assert 'cfg_probe["cluster_map"]' not in source
    assert "resolve_path(self.config" not in source


def test_statistics_cluster_map_override_is_rejected() -> None:
    source=inspect.getsource(full._validate_scientific_config)
    assert "statistics.cluster_map is obsolete" in source


def test_partial_only_run_cannot_pass_global_audit_without_prior_results(tmp_path: Path) -> None:
    class Dummy:
        run_dir=tmp_path
        config={"stages":{stage:True for stage in full.STAGE_ORDER}}

        def _load_stage_status(self,stage):
            return None

        def _validate_completed_stage_artifacts(self,stage):
            return False,"missing"

    results={
        stage:full.StageResult(stage,"skipped","a","b",None,"Skipped (--only targets a different stage; not yet run).")
        for stage in full.STAGE_ORDER
    }
    ok,payload=full.audit_experiment_results(Dummy(),results)
    assert ok is False
    assert any(
        row["status"]=="skipped" and row["results_contract_ok"] is False
        for row in payload["stages"]
    )


def test_pair_table_coverage_is_required_before_frozen_clustering() -> None:
    source=inspect.getsource(full.Orchestrator.stage_queue_freeze)
    assert "missing_pair_coverage" in source
    assert "not demonstrated as searched" in source
    # The failure has to name the run whose universe the table must match.
    assert "foldseek --run-dir" in source


def test_explicit_qp_venv_fails_closed_when_invalid(tmp_path, monkeypatch) -> None:
    bad=tmp_path/"not_a_venv"
    bad.mkdir()
    good=tmp_path/".venv"
    (good/"bin").mkdir(parents=True)
    (good/"bin"/"activate").write_text("# test\n",encoding="utf-8")
    python_path=good/"bin"/"python"
    python_path.write_text("#!/bin/sh\n",encoding="utf-8")
    python_path.chmod(0o755)
    monkeypatch.setenv("QP_VENV",str(bad))
    monkeypatch.setattr(server_resolver,"REPO_ROOT",tmp_path)
    import pytest
    with pytest.raises(SystemExit,match="QP_VENV is invalid"):
        server_resolver._resolve_venv({"venv":"auto"})


def test_auto_venv_resolution_uses_repo_venv_when_env_absent(tmp_path, monkeypatch) -> None:
    good=tmp_path/".venv"
    (good/"bin").mkdir(parents=True)
    (good/"bin"/"activate").write_text("# test\n",encoding="utf-8")
    python_path=good/"bin"/"python"
    python_path.write_text("#!/bin/sh\n",encoding="utf-8")
    python_path.chmod(0o755)
    monkeypatch.delenv("QP_VENV",raising=False)
    monkeypatch.setattr(server_resolver,"REPO_ROOT",tmp_path)
    assert server_resolver._resolve_venv({"venv":"auto"}) == str(good.resolve())


def test_deploy_exports_the_virtual_environment_it_actually_selected() -> None:
    source=(REPO/"scripts"/"deploy_launch.sh").read_text(encoding="utf-8")
    assert 'ACTIVE_VENV=' in source
    assert 'export QP_VENV="${ACTIVE_VENV}"' in source
    assert 'export QP_VENV="$SHARED_VENV"' not in source


def test_preprocessing_qp_venv_precedence_matches_formal_launcher() -> None:
    source=(REPO/"scripts"/"prepare_external_vhh.sh").read_text(encoding="utf-8")
    qp_venv=source.index('if [ -n "${QP_VENV:-}" ]; then')
    server_hint=source.index('elif [ -n "$SERVER_VENV_HINT" ]; then')
    repo_venv=source.index('elif [ -f "${REPO_ROOT}/.venv/bin/activate"')
    assert 'SERVER_CONFIG_FILE="${QP_SERVER_CONFIG:-${REPO_ROOT}/configs/server_config.yaml}"' in source
    assert 'SERVER_VENV_HINT="$(server_venv_hint)"' in source
    assert 'activate_venv "${QP_VENV}" "QP_VENV"' in source
    assert 'activate_venv "$SERVER_VENV_HINT" "server_config.yaml"' in source
    assert qp_venv < server_hint < repo_venv
