#!/usr/bin/env python3
"""run_full_experiment.py -- single unattended entry point for the full
nanobody-interface quantum/classical benchmark research pipeline.

This is an ORCHESTRATOR, not a reimplementation: every stage below shells
out to an existing, already-implemented module in this repository
(audit_all_datasets.py, build_final_pyg_dataset.py,
train_egnn_pruning.py, batch_benchmark_hard_set.py, run_real_complex_pilot.py,
generate_final_research_report.py) via subprocess. This script's only job
is to chain them safely, unattended, with provenance, resumability, and
honest failure reporting -- it contains no scientific logic of its own.

Stage order (each stage checks its own prerequisite stage's completion
marker before running; toggled individually in full_experiment_config.yaml
under `stages:`):

    env_check -> smoke_check -> data_audit -> queue_freeze (dataset split,
    no cap, + validation-queue selection+freeze) -> egnn_train ->
    energy_calibration -> method_sensitivity ->
    qc_benchmark (pruning x budget x objective ablation) ->
    structure_experiment (dev queue + validation queue recovery-benchmark) ->
    external_validation -> statistics (paired + structural analysis) ->
    final_report

Every run gets its own fresh, uniquely timestamped directory under
`paths.run_root` (never reused, never overwritten); raw data, historical
result directories (real_complex_pilot_v1/v2/v3, dataset_clean_500,
checkpoints_500, benchmark_results_*, ...) and existing trained weights are
never written to or deleted by this script. Use --resume <run_dir> to
continue a specific interrupted run (re-derives seeds/hashes and verifies
they match the original launch); a bare re-invocation without --resume
always starts a brand-new run directory, and a concurrent second
invocation anywhere under the same run_root fails fast via a shared lock
file rather than racing.

    python -m nanoqc.pipeline.run_full_experiment --config configs/full_experiment_config.yaml
    python -m nanoqc.pipeline.run_full_experiment --config configs/full_experiment_config.yaml --resume experiments_full_run_20260920_010203
    python -m nanoqc.pipeline.run_full_experiment --config configs/full_experiment_config.yaml --resume <run_dir> --only qc_benchmark
    python -m nanoqc.pipeline.run_full_experiment --config configs/full_experiment_config.yaml --smoke-only

Requires PyYAML and ``filelock`` (both listed in requirements.txt).

Where the orchestrator's code lives (all in ``nanoqc.pipeline``):

    run_full_experiment   this entry point: ``Orchestrator`` core (run_stage,
                          resume/upstream checks, stage status) and ``main``
    orchestrator_common   stage order, prerequisites, code-fingerprint list,
                          ``StageResult``, shared helpers
    config_validation     ``load_config`` and the frozen-protocol validator
    run_records           run manifest, run directories, inventory, results audit
    stages_data           env_check, smoke_check, data_audit, queue_freeze
    stages_training       egnn_train, energy_calibration, method_sensitivity
    stages_quantum        qc_benchmark, quantum_exploration
    stages_structure      structure_experiment, external_validation
    stages_reporting      statistics, final_report
    stage_contracts       per-stage result contracts (docs/RESULTS_CONTRACT.md)

Every name the rest of the repository imports from this module is still
importable from here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import traceback

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.pipeline.run_full_experiment", sys.modules[__name__])

from nanoqc.common.gpu_runtime import GPUStageMonitor
from nanoqc.common.cpu_runtime import CPUStageMonitor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import yaml  # PyYAML
except ImportError as exc:  # pragma: no cover - deferred until config I/O
    yaml = None  # type: ignore[assignment]
    _YAML_IMPORT_ERROR = exc
else:
    _YAML_IMPORT_ERROR = None

try:
    from filelock import FileLock, Timeout as FileLockTimeout
except ImportError as exc:  # pragma: no cover - deferred until main()
    FileLock = None  # type: ignore[assignment,misc]
    FileLockTimeout = TimeoutError  # type: ignore[assignment,misc]
    _FILELOCK_IMPORT_ERROR = exc
else:
    _FILELOCK_IMPORT_ERROR = None

REPO_ROOT = Path(__file__).resolve().parents[3]
# Allow `python src/nanoqc/pipeline/run_full_experiment.py` as well as
# `python -m nanoqc.pipeline.run_full_experiment` with src/ on PYTHONPATH.
sys.path.insert(0, str(REPO_ROOT / "src"))

from nanoqc.common.seed_streams import derive_streams, save_stream_map, verify_stream_map  # noqa: E402
from nanoqc.common.repo_io import sha256_file as sha256_of, CONFIGS_DIR  # noqa: E402,F401
from nanoqc.pipeline.orchestrator_common import (  # noqa: E402,F401
    MAX_QAOA_DEPTH,
    subprocess_environment,
    ORCHESTRATED_SCRIPTS,
    PREREQUISITE_BLOCK_PREFIX,
    REPO_ROOT,
    REQUIRED_GRAPH_VERSION,
    STAGE_ORDER,
    STAGE_PREREQUISITES,
    StageResult,
    apply_runtime_mode_overrides,
    atomic_write_json,
    calibration_solver_args,
    cluster_adequacy,
    primary_qc_effect_name,
    resolve_path,
    rq5_inference_failures,
    utc_timestamp,
)
from nanoqc.pipeline.config_validation import (  # noqa: E402,F401
    _validate_scientific_config,
    load_config,
)
from nanoqc.pipeline.run_records import (  # noqa: E402,F401
    audit_experiment_results,
    build_run_manifest,
    new_run_dir,
    resolve_resume_dir,
    write_run_inventory,
)
from nanoqc.pipeline.orchestrator_execution import OrchestratorExecutionMixin  # noqa: E402
from nanoqc.pipeline.stages_data import DataStagesMixin  # noqa: E402
from nanoqc.pipeline.stages_training import TrainingStagesMixin  # noqa: E402
from nanoqc.pipeline.stages_quantum import QuantumStagesMixin  # noqa: E402
from nanoqc.pipeline.stages_structure import StructureStagesMixin  # noqa: E402
from nanoqc.pipeline.stages_reporting import ReportingStagesMixin  # noqa: E402
from nanoqc.pipeline.stage_contracts import StageContractsMixin  # noqa: E402


class Orchestrator(
    OrchestratorExecutionMixin,
    DataStagesMixin,
    TrainingStagesMixin,
    QuantumStagesMixin,
    StructureStagesMixin,
    ReportingStagesMixin,
    StageContractsMixin,
):
    """Runs the formal stages in order with resume, provenance and result audit.

    Core bookkeeping lives here; each stage group is a mixin in its own module
    (``stages_data``, ``stages_training``, ``stages_quantum``,
    ``stages_structure``, ``stages_reporting``, ``stage_contracts``).
    """
    def __init__(self, config: Dict[str, Any], run_dir: Path, *, only: Optional[str] = None,
                 smoke_only: bool = False, force_restage: Optional[List[str]] = None,
                 stop_after: Optional[str] = None):
        self.config = config
        self.stop_after = stop_after
        self.run_dir = run_dir
        self.only = only
        self.smoke_only = smoke_only
        self.force_restage = set(force_restage or [])
        self.repo_root = Path(config["paths"]["repo_root"]).resolve()
        self.status_dir = run_dir / "stage_status"
        self.log_dir = run_dir / "logs"
        self.results_manifest_dir = run_dir / "results_manifests"
        self.status_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.results_manifest_dir.mkdir(parents=True, exist_ok=True)
        self.progress_path = run_dir / "progress.json"
        self.venv_python = self._venv_python()

    # -- environment -----------------------------------------------------
    def _venv_python(self) -> str:
        """Prefer this project's own .venv interpreter (POSIX or Windows
        layout) over whatever `python` happens to resolve to on PATH, since
        every existing script in this repo assumes it is invoked from that
        venv; fall back to sys.executable if no .venv is present (e.g. this
        script itself was already launched from inside an active venv)."""
        posix = self.repo_root / ".venv" / "bin" / "python"
        windows = self.repo_root / ".venv" / "Scripts" / "python.exe"
        if posix.is_file():
            return str(posix)
        if windows.is_file():
            return str(windows)
        return sys.executable

    # -- run-scoped dataset/checkpoint directories (requirement #4) ---------
    def dataset_dir(self) -> Path:
        """This run's own dataset directory (run_dir/<paths.dataset_dir>).

        NEVER a fixed, repo-root-level path shared across runs: two runs
        launched from the same repo/config never overwrite or silently read
        each other's dataset -- each run gets its own directory under its
        own uniquely timestamped run_dir."""
        return self.run_dir / self.config["paths"].get("dataset_dir", "dataset")

    def checkpoint_dir(self) -> Path:
        """This run's own checkpoint directory (run_dir/<paths.checkpoint_dir>);
        see dataset_dir() -- same run-isolation guarantee."""
        return self.run_dir / self.config["paths"].get("checkpoint_dir", "checkpoints")

    def external_vhh_dirs(self) -> Tuple[Path, Path, bool]:
        """Graph and raw-structure directories of the external VHH set.

        Empty configuration means this run's own antigen-fold holdout (A10),
        which lives inside the run directory and exists only after
        queue_freeze; the third value says which of the two it is.
        """
        ext=(self.config.get("external_validation",{}) or {}).get("external_vhh",{}) or {}
        if ext.get("graph_dir"):
            return (resolve_path(self.config,ext["graph_dir"]),
                    resolve_path(self.config,ext.get("source_structure_dir","")), False)
        dataset=self.dataset_dir()
        return dataset/"graphs"/"holdout", dataset/"holdout_source_structures", True

    def frozen_cluster_map_path(self) -> Path:
        """Run-local family/structure cluster map used by every downstream stage."""
        return self.run_dir/"independence"/"pdb_family_clusters.json"

    # -- status persistence ------------------------------------------------
    def _stage_status_path(self, stage: str) -> Path:
        return self.status_dir / f"{stage}.json"

    def _load_stage_status(self, stage: str) -> Optional[Dict[str, Any]]:
        path = self._stage_status_path(stage)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _save_stage_status(self, result: StageResult) -> None:
        atomic_write_json(self._stage_status_path(result.stage), result.to_json())
        self._update_progress()

    def _update_progress(self) -> None:
        statuses = {}
        for stage in STAGE_ORDER:
            record = self._load_stage_status(stage)
            statuses[stage] = record["status"] if record else "not_started"
        atomic_write_json(self.progress_path, dict(
            updated_utc=utc_timestamp(), run_dir=str(self.run_dir), stages=statuses,
        ))


    def run_all(self) -> Dict[str, StageResult]:
        results: Dict[str, StageResult] = {}
        for stage in STAGE_ORDER:
            results[stage] = self.run_stage(
                stage, STAGE_PREREQUISITES[stage], getattr(self, f"stage_{stage}"))
            if stage == "smoke_check" and self.smoke_only:
                return results
            if self.stop_after is not None and stage == self.stop_after:
                return results
        return results


def write_incomplete_research_report(
    run_dir: Path, results: Dict[str, StageResult]
) -> Path:
    """Leave a readable, explicitly non-confirmatory report after a failed run.

    The formal final_report stage and its prerequisite gates remain failed.
    Scientific failures are never converted to completed stage statuses.
    """
    path = run_dir / "INCOMPLETE_RESEARCH_REPORT.md"
    header = [
        "# Incomplete research run", "",
        "This run did not satisfy every formal acceptance gate. Its recorded "
        "outputs are diagnostic; no failed structural or statistical endpoint "
        "is presented as confirmatory evidence.", "",
    ]
    try:
        from nanoqc.reporting.generate_final_research_report import compile_report
        body = compile_report(run_dir)
    except Exception as exc:
        # Reporting itself must not hide an earlier scientific failure.  Even
        # if the rich renderer cannot read a partial artifact, preserve every
        # stage status and its recorded failure reason.
        header.extend([
            f"Detailed report rendering failed: {type(exc).__name__}: {exc}", "",
            "## Stage status", "",
        ])
        for stage in STAGE_ORDER:
            result = results.get(stage)
            if result is None:
                header.append(f"- **{stage}: not started**")
            else:
                header.append(f"- **{stage}: {result.status}** — {result.detail}")
        body = ""
    content = "\n".join(header) + "\n" + body + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / CONFIGS_DIR / "full_experiment_config.yaml")
    parser.add_argument("--resume", type=str, default=None,
                         help="Continue a specific previous run directory (name or path) instead of "
                              "starting a fresh one.")
    parser.add_argument("--run-dir", type=Path, default=None,
                         help="Use this pre-created directory for a NEW run. Intended for the one-click "
                              "launcher so preflight/orchestrator logs and every artifact share one run directory.")
    parser.add_argument("--only", type=str, default=None, choices=STAGE_ORDER,
                         help="Run only this stage (its prerequisites must already be completed).")
    parser.add_argument("--force-restage", type=str, nargs="+", default=[],
                         choices=STAGE_ORDER,
                         help="Re-run these stage(s) even if already marked completed/failed.")
    parser.add_argument("--stop-after", type=str, default=None, choices=STAGE_ORDER,
                         help="Stop after this stage (e.g. queue_freeze to check independent-cluster "
                              "adequacy before training). The run is resumable with --resume and is "
                              "not a completed formal run.")
    parser.add_argument("--smoke-only", action="store_true",
                         help="Run only env_check + smoke_check, then stop (for a fast preflight pass).")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if yaml is None:
        raise SystemExit(
            "PyYAML is required (`pip install pyyaml`) to parse full_experiment_config.yaml. "
            f"Import failed: {_YAML_IMPORT_ERROR}"
        )
    if FileLock is None:
        raise SystemExit(
            "The `filelock` package is required (listed in requirements.txt). "
            f"Import failed: {_FILELOCK_IMPORT_ERROR}"
        )
    if args.smoke_only and args.resume:
        parser.error("--smoke-only creates a separate disposable preflight run and cannot be combined with --resume")
    if args.resume and args.run_dir is not None:
        parser.error("--resume and --run-dir are mutually exclusive")

    config = apply_runtime_mode_overrides(load_config(args.config), smoke_only=args.smoke_only)
    repo_root = Path(config["paths"]["repo_root"]).resolve()
    lock_root = resolve_path(config, config["paths"]["run_root"])
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / config.get("control", {}).get("lock_file_name", ".run_full_experiment.lock")

    try:
        lock = FileLock(str(lock_path), timeout=0)
        lock.acquire()
    except FileLockTimeout:
        print(f"ERROR: another run_full_experiment.py is already active (lock held: {lock_path}). "
              "Refusing to start a second, concurrent run.", file=sys.stderr)
        return 1

    try:
        if args.resume:
            run_dir = resolve_resume_dir(config, args.resume)
            manifest_path = run_dir / "run_manifest.json"
            if not manifest_path.is_file():
                raise SystemExit(f"--resume target has no run_manifest.json (not a run_full_experiment.py "
                                  f"run directory?): {run_dir}")
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            current = build_run_manifest(config, repo_root)
            if (previous.get("code_sha256") != current["code_sha256"]
                    or previous.get("methods_evidence_sha256") != current["methods_evidence_sha256"]
                    or previous.get("results_contract_sha256") != current["results_contract_sha256"]
                    or previous.get("protocol_amendments_sha256") != current["protocol_amendments_sha256"]
                    or previous.get("config") != current["config"]):
                raise SystemExit(
                    "Refusing to resume: orchestrated code, methods evidence, results contract, protocol amendments, or config differs from the original launch. "
                    "Start a fresh run directory for changed code/evidence/config (this repository's established "
                    "rule: a changed source hash, literature-evidence hash, or configuration always gets a new output directory)."
                )
            seed_map_path = run_dir / "seed_streams.json"
            if seed_map_path.is_file() and not verify_stream_map(seed_map_path):
                raise SystemExit("Refusing to resume: seed_streams.json no longer matches seed_streams.py's "
                                  "derivation (seed_streams.py itself changed?).")
            print(f"Resuming run: {run_dir}")
        else:
            if args.run_dir is not None:
                run_dir=args.run_dir.expanduser().resolve()
                configured_root=resolve_path(config,config["paths"]["run_root"]).resolve()
                try:
                    run_dir.relative_to(configured_root)
                except ValueError:
                    raise SystemExit(
                        f"--run-dir must be inside configured run_root {configured_root}: {run_dir}")
                run_dir.mkdir(parents=True,exist_ok=True)
                if (run_dir/"run_manifest.json").exists():
                    raise SystemExit(
                        f"Refusing fresh launch into an existing formal run with run_manifest.json: {run_dir}")
            else:
                run_dir = new_run_dir(config)
            manifest = build_run_manifest(config, repo_root)
            atomic_write_json(run_dir / "run_manifest.json", manifest)
            frozen_config_path = run_dir / "frozen_config.yaml"
            frozen_config_path.write_text(
                yaml.safe_dump(config,sort_keys=False,allow_unicode=True),
                encoding="utf-8",
            )
            streams = derive_streams(config["master_seed"])
            save_stream_map(run_dir / "seed_streams.json", config["master_seed"], streams)
            print(f"New run: {run_dir}")
            print(f"Derived seed streams: {streams}")

        orchestrator = Orchestrator(config, run_dir, only=args.only, smoke_only=args.smoke_only,
                                     force_restage=args.force_restage, stop_after=args.stop_after)
        results = orchestrator.run_all()
        if args.stop_after is not None:
            stopped_ok = all(r.status != "failed" for r in results.values())
            print(f"\nStopped after {args.stop_after} (not a completed formal run; resume with --resume {run_dir.name}).")
            for stage, result in results.items():
                print(f"  {stage:24s} {result.status}")
            adequacy = run_dir/"independence"/"cluster_adequacy.json"
            if adequacy.is_file():
                print(f"Cluster adequacy: {adequacy}")
            return 0 if stopped_ok else 1

        # A failed scientific gate must still leave a readable account of the
        # full run.  This is deliberately outside the final_report stage: it
        # cannot turn failed structural inference into formal completion.
        if not args.only and not args.smoke_only and any(
            result.status == "failed" for result in results.values()
        ):
            report_path = write_incomplete_research_report(run_dir, results)
            print(f"Incomplete-run report: {report_path}")

        print("\n=== Stage summary ===")
        overall_ok = True
        for stage in STAGE_ORDER:
            result = results.get(stage)
            if result is None:
                continue
            print(f"  {stage:24s} {result.status}")
            if result.status == "failed":
                overall_ok = False
        audit_ok,_=audit_experiment_results(orchestrator,results)
        if not audit_ok:
            overall_ok=False
        write_run_inventory(run_dir,results)
        print(f"\nRun directory: {run_dir}")
        print(f"Results audit: {run_dir/'EXPERIMENT_RESULTS_AUDIT.json'}")
        print(f"Artifact inventory: {run_dir/'artifact_inventory.json'}")
        print(f"Run summary: {run_dir/'RUN_SUMMARY.json'}")
        return 0 if overall_ok else 1
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
