"""Per-target evaluation, worker lifecycle, and CSV persistence for hard_set_evaluation."""
from __future__ import annotations

import argparse
import csv
import gc
import math
import multiprocessing as mp
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
import numpy as np
import pennylane as qml
import torch
from nanoqc.common.device_errors import raise_if_resource_error
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.model.model_egnn_pruning import (
    EGNNInterfaceScorer,
    _clean_error_message,
    extract_top_interface_subgraph,
    load_interface_scorer,
)
from nanoqc.qubo.subgraph_to_qubo import InterfaceQUBOBuilder
from nanoqc.solvers.qaoa_interface_sampler import XYMixerQAOASampler


CSV_FILENAME = "snac_hard_qaoa_vs_sa_metrics.csv"
REPORT_FILENAME = "benchmark_summary_report.md"
FAILED_LOG_FILENAME = "failed_cases.log"
OPTIMIZATION_WARNINGS_FILENAME = "optimization_warnings.log"

_WORKER_SCORER: Optional[EGNNInterfaceScorer] = None
_WORKER_ARGS: Optional[argparse.Namespace] = None

CSV_FIELDS = (
    "status",
    "simulation_mode",
    "target_id",
    "pdb_id",
    "cdr3_len",
    "source_file",
    "num_input_nodes",
    "num_subgraph_nodes",
    "num_frozen_residues",
    "num_selected_sites",
    "num_bits",
    "configuration_count",
    "ground_degeneracy",
    "e_ground",
    "e_qaoa",
    "qaoa_gap",
    "qaoa_hit_ground",
    "qaoa_success_probability",
    "qaoa_legal_rate",
    "qaoa_conformational_entropy",
    "qaoa_low_energy_coverage",
    "qaoa_low_energy_unique_sampled",
    "qaoa_unique_samples",
    "qaoa_expected_energy",
    "optimization_energy_start",
    "optimization_energy_end",
    "optimization_energy_drop",
    "optimization_steps_converged",
    "optimization_warning",
    "qaoa_optimizer_success",
    "qaoa_optimizer_evaluations",
    "qaoa_seconds",
    "qaoa_optimize_seconds",
    "qaoa_sample_seconds",
    "e_sa",
    "sa_gap",
    "sa_hit_ground",
    "sa_success_probability",
    "sa_legal_rate",
    "sa_conformational_entropy",
    "sa_low_energy_coverage",
    "sa_low_energy_unique_sampled",
    "sa_unique_samples",
    "low_energy_state_count",
    "sa_seconds",
    "load_seconds",
    "pruning_seconds",
    "qubo_seconds",
    "ground_truth_seconds",
    "total_seconds",
    "error_stage",
    "error_type",
    "error_message",
)


class TargetEvaluationError(RuntimeError):
    """Exception enriched with the pipeline stage that failed."""

    def __init__(self, stage: str, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.stage = stage
        self.cause = cause


def _scalar(value: Any, default: Any = "") -> Any:
    """Convert common tensor/list scalar attributes into CSV-safe values."""

    if value is None:
        return default
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return str(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return _scalar(value[0], default)
    return value


def _zero_small_gap(value: float, tolerance: float = 1e-9) -> float:
    """Remove harmless floating-point noise from a nonnegative energy gap."""

    return 0.0 if abs(value) <= tolerance else float(value)


def _sample_diversity(
    counts: Mapping[Tuple[int, ...], int],
    low_energy_states: Sequence[Tuple[int, ...]],
) -> Tuple[float, float, int, int]:
    """Return Shannon entropy (nats) and exact low-energy ensemble coverage."""

    total = sum(int(value) for value in counts.values())
    if total <= 0:
        raise ValueError("Sample counts must contain at least one observation")
    probabilities = np.asarray(
        [value / total for value in counts.values() if value > 0], dtype=np.float64
    )
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    low_energy = set(low_energy_states)
    sampled_low = low_energy.intersection(counts)
    coverage = len(sampled_low) / len(low_energy) if low_energy else 0.0
    return entropy, float(coverage), len(sampled_low), len(counts)


def evaluate_single_target(
    graph_path: Path,
    scorer: EGNNInterfaceScorer,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Run pruning, QUBO construction, exact truth, QAOA, and SA for one graph.

    Args:
        graph_path: Path to one serialized PyG ``Data`` object.
        scorer: Loaded or deterministically initialized EGNN interface scorer.
        args: Parsed command-line configuration.

    Returns:
        One flat dictionary conforming to ``CSV_FIELDS``.

    Raises:
        TargetEvaluationError: Wraps any failure with the responsible stage.
    """

    target_start = time.perf_counter()
    row: Dict[str, Any] = {field: "" for field in CSV_FIELDS}
    row.update(
        {
            "status": "success",
            "target_id": graph_path.stem,
            "source_file": str(graph_path.resolve()),
        }
    )
    stage = "load"
    print(f"START {graph_path.name} pid={os.getpid()}", flush=True)
    try:
        start = time.perf_counter()
        data = load_graph(graph_path)
        row["load_seconds"] = time.perf_counter() - start
        row["pdb_id"] = str(_scalar(getattr(data, "pdb_id", graph_path.stem)))
        cdr3_len = _scalar(getattr(data, "cdr3_len", ""))
        row["cdr3_len"] = "" if cdr3_len == "" else int(cdr3_len)
        row["num_input_nodes"] = int(data.num_nodes)

        stage = "egnn_pruning"
        start = time.perf_counter()
        subgraph = extract_top_interface_subgraph(
            data,
            scorer,
            probability_threshold=0.5,
            min_active=5,
            max_active=10,
            environment_radius=6.0,
        )
        row["pruning_seconds"] = time.perf_counter() - start
        row["num_subgraph_nodes"] = int(subgraph.num_nodes)
        selected_mask = getattr(subgraph, "is_active", None)
        row["num_selected_sites"] = (
            int(selected_mask.sum().item()) if selected_mask is not None else ""
        )
        frozen_mask = getattr(subgraph, "is_frozen_environment", None)
        row["num_frozen_residues"] = (
            int(frozen_mask.sum().item()) if frozen_mask is not None else ""
        )

        stage = "qubo_build"
        start = time.perf_counter()
        active_count = int(selected_mask.sum().item())
        builder = InterfaceQUBOBuilder(
            min_variables=min(20, 3 * active_count),
            max_variables=30,
            max_sites=10,
        )
        qubo_res = builder.build(subgraph)
        row["qubo_seconds"] = time.perf_counter() - start
        row["num_bits"] = int(len(qubo_res.physical_self))
        row["num_selected_sites"] = int(len(qubo_res.site_to_variables))

        stage = "sampler_initialization"
        sampler = XYMixerQAOASampler(
            qubo_res.physical_self,
            qubo_res.physical_pair,
            qubo_res.site_to_variables,
            p=2,
            shots=args.shots,
            device_name=args.backend,
            seed=42,
            simulation_mode=args.simulation_mode,
        )
        row["simulation_mode"] = args.simulation_mode
        print(f"QAOA {graph_path.name}: bits={sampler.num_variables}, legal_states={sampler.feasible_configuration_count}, mode={args.simulation_mode}", flush=True)

        stage = "exact_ground_state"
        start = time.perf_counter()
        ground = sampler.enumerate_ground_states()
        row["ground_truth_seconds"] = time.perf_counter() - start
        row["configuration_count"] = int(ground.configuration_count)
        row["ground_degeneracy"] = int(len(ground.states))
        row["e_ground"] = float(ground.energy)
        low_energy_states = sampler.low_energy_states(ground.energy + 2.0)
        row["low_energy_state_count"] = len(low_energy_states)

        stage = "qaoa_optimization"
        qaoa_start = time.perf_counter()
        start = time.perf_counter()
        def progress(evaluation: int, energy: float) -> None:
            if evaluation == 1 or evaluation % 5 == 0:
                print(f"OPT {graph_path.name} eval={evaluation}/{args.qaoa_max_evals} energy={energy:.8g} elapsed={time.perf_counter()-qaoa_start:.1f}s", flush=True)
            if time.perf_counter() - qaoa_start > args.optimization_timeout:
                raise TimeoutError("QAOA optimization exceeded time budget between evaluations")
        opt_res = sampler.optimize(
            method=args.qaoa_optimizer, max_iterations=args.qaoa_max_evals,
            progress_callback=progress,
        )
        row["qaoa_optimize_seconds"] = time.perf_counter() - start
        row["qaoa_expected_energy"] = float(opt_res.energy)
        energy_start = float(opt_res.history[0]) if opt_res.history else float(opt_res.energy)
        energy_end = float(opt_res.energy)
        energy_drop = energy_start - energy_end
        row["optimization_energy_start"] = energy_start
        row["optimization_energy_end"] = energy_end
        row["optimization_energy_drop"] = energy_drop
        row["optimization_steps_converged"] = int(opt_res.evaluations) if opt_res.success else ""
        warning_threshold = max(1e-6, 1e-3 * max(abs(energy_start), 1.0))
        if energy_drop <= warning_threshold:
            row["optimization_warning"] = (
                f"small energy decrease ({energy_drop:.3e} <= {warning_threshold:.3e})"
            )
        row["qaoa_optimizer_success"] = int(bool(opt_res.success))
        if not opt_res.success:
            row["optimization_warning"] = (str(row["optimization_warning"]) + "; optimizer: " + opt_res.message).lstrip("; ")
        row["qaoa_optimizer_evaluations"] = int(opt_res.evaluations)

        stage = "qaoa_sampling"
        start = time.perf_counter()
        qaoa_res = sampler.sample(
            opt_res,
            shots=args.shots,
            ground_state=ground,
        )
        row["qaoa_sample_seconds"] = time.perf_counter() - start
        row["qaoa_seconds"] = time.perf_counter() - qaoa_start
        qaoa_gap = float(qaoa_res.best_energy - ground.energy)
        row["e_qaoa"] = float(qaoa_res.best_energy)
        row["qaoa_gap"] = _zero_small_gap(qaoa_gap)
        row["qaoa_hit_ground"] = int(
            np.isclose(qaoa_res.best_energy, ground.energy, atol=1e-6, rtol=0.0)
        )
        row["qaoa_success_probability"] = float(
            qaoa_res.ground_state_success_probability
        )
        row["qaoa_legal_rate"] = float(qaoa_res.legal_rate)
        (
            row["qaoa_conformational_entropy"],
            row["qaoa_low_energy_coverage"],
            row["qaoa_low_energy_unique_sampled"],
            row["qaoa_unique_samples"],
        ) = _sample_diversity(qaoa_res.counts, low_energy_states)

        stage = "simulated_annealing"
        start = time.perf_counter()
        sa_res = sampler.simulated_annealing(
            num_reads=args.sa_reads,
            sweeps=args.sa_sweeps,
            ground_state=ground,
        )
        row["sa_seconds"] = time.perf_counter() - start
        if not sampler.is_legal(sa_res.best_state):
            raise AssertionError("SA returned an illegal one-hot assignment")
        sa_gap = float(sa_res.best_energy - ground.energy)
        row["e_sa"] = float(sa_res.best_energy)
        row["sa_gap"] = _zero_small_gap(sa_gap)
        row["sa_hit_ground"] = int(
            np.isclose(sa_res.best_energy, ground.energy, atol=1e-6, rtol=0.0)
        )
        row["sa_success_probability"] = float(
            sa_res.ground_state_success_probability
        )
        row["sa_legal_rate"] = 1.0
        (
            row["sa_conformational_entropy"],
            row["sa_low_energy_coverage"],
            row["sa_low_energy_unique_sampled"],
            row["sa_unique_samples"],
        ) = _sample_diversity(sa_res.counts, low_energy_states)
        row["total_seconds"] = time.perf_counter() - target_start
        return row
    except Exception as error:
        raise_if_resource_error(error, stage_hint="QC target")
        raise TargetEvaluationError(stage, error) from error


def _worker_initializer(args: argparse.Namespace) -> None:
    """Configure thread/GPU affinity and load one reusable scorer per process."""

    global _WORKER_ARGS, _WORKER_SCORER
    identity = mp.current_process()._identity  # stable ProcessPool worker ordinal
    worker_index = int(identity[-1] - 1) if identity else max(0, os.getpid() - 1)
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.omp_threads)
    if args.backend == "lightning.gpu":
        gpu_index = worker_index % args.gpu_count
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    torch.set_num_threads(args.omp_threads)
    torch.set_num_interop_threads(1)
    torch_device_name = args.torch_device
    if args.backend == "lightning.gpu" and torch_device_name == "auto":
        torch_device_name = "cuda:0"
    elif torch_device_name == "auto":
        torch_device_name = "cpu"
    torch_device = torch.device(torch_device_name)
    _WORKER_SCORER, _ = load_interface_scorer(
        args.checkpoint, torch_device=torch_device, seed=42 + worker_index
    )
    _WORKER_ARGS = args
    from nanoqc.experiments import hard_set_evaluation as _hse
    _hse._WORKER_SCORER = _WORKER_SCORER
    _hse._WORKER_ARGS = _WORKER_ARGS


def _evaluate_worker(graph_path_text: str) -> Dict[str, Any]:
    """Evaluate one target with complete exception containment inside a worker."""

    from nanoqc.experiments import hard_set_evaluation as _hse
    graph_path = Path(graph_path_text)
    started = time.perf_counter()
    try:
        scorer = _hse._WORKER_SCORER if _hse._WORKER_SCORER is not None else _WORKER_SCORER
        args = _hse._WORKER_ARGS if _hse._WORKER_ARGS is not None else _WORKER_ARGS
        if scorer is None or args is None:
            raise RuntimeError("Worker was not initialized")
        return _hse.evaluate_single_target(graph_path, scorer, args)
    except TargetEvaluationError as error:
        raise_if_resource_error(error, stage_hint="QC worker")
        return _failure_row(graph_path, error, time.perf_counter() - started)
    except Exception as error:
        raise_if_resource_error(error, stage_hint="QC worker")
        wrapped = TargetEvaluationError("worker_wrapper", error)
        return _failure_row(graph_path, wrapped, time.perf_counter() - started)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _failure_row(
    graph_path: Path,
    error: TargetEvaluationError,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    """Create a schema-complete failure row."""

    row: Dict[str, Any] = {field: "" for field in CSV_FIELDS}
    row.update(
        {
            "status": "failed",
            "target_id": graph_path.stem,
            "source_file": str(graph_path.resolve()),
            "total_seconds": elapsed_seconds,
            "error_stage": error.stage,
            "error_type": type(error.cause).__name__,
            "error_message": _clean_error_message(error.cause),
        }
    )
    return row


def _write_csv_atomic(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Atomically persist all rows so interrupted long runs remain recoverable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
    os.replace(temporary, path)


def _append_csv_row(row: Mapping[str, Any], path: Path) -> None:
    """Append one completed target and force it from Python buffers to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())


def _append_failure_row(path: Path, row: Mapping[str, Any]) -> None:
    """Persist a worker-returned failure row from the sole writer process."""

    line = (
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}\t"
        f"{row.get('source_file', '')}\t{row.get('error_stage', '')}\t"
        f"{row.get('error_type', '')}\t{row.get('error_message', '')}\n"
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _append_optimization_warning(path: Path, row: Mapping[str, Any]) -> None:
    """Persist non-fatal flat-landscape warnings from completed targets."""

    warning = str(row.get("optimization_warning", "")).strip()
    if not warning:
        return
    line = (
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}\t"
        f"{row.get('source_file', row.get('target_id', ''))}\t{warning}\n"
    )
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _read_existing_csv(path: Path) -> List[Dict[str, Any]]:
    """Load prior rows for automatic interruption-safe resume."""

    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
