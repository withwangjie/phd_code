"""End-to-end XY-mixer QAOA versus SA benchmark on the SNAC hard set.

The pipeline loads each PyG complex, ranks and prunes its VHH interface with
the EGNN scorer, builds a penalty-free physical rotamer QUBO, enumerates the
exact feasible optimum, and benchmarks XY-mixer QAOA against simulated
annealing.  Per-target failures are recorded in the output CSV and never abort
the remaining batch.

For the 80-vCPU server, CPU simulation defaults to 20 spawned workers with
three native threads each. ``lightning.gpu`` caps concurrency to
``gpu_count * gpu_workers_per_device`` and assigns workers round-robin through
``CUDA_VISIBLE_DEVICES``.
"""
# This docstring is also the default mode's --help text (_build_parser passes
# description=__doc__); keep it identical to what the benchmark always printed.

from __future__ import annotations
from nanoqc.common.device_errors import raise_if_resource_error

import argparse
import csv
import concurrent.futures
import gc
import math
import multiprocessing as mp
import os
import sys
import time
import json
import hashlib
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import pennylane as qml
import torch
from nanoqc.data.safe_graph_load import load_graph
from tqdm.auto import tqdm
from nanoqc.model.model_egnn_pruning import EGNNInterfaceScorer, extract_top_interface_subgraph
from nanoqc.model.model_egnn_pruning import (  # re-exported: historical import location
    ModelLoadInfo, _clean_error_message, load_interface_scorer,
)
from nanoqc.solvers.qaoa_interface_sampler import XYMixerQAOASampler
from nanoqc.qubo.subgraph_to_qubo import InterfaceQUBOBuilder
from nanoqc.common.repo_io import repo_path
from nanoqc.experiments.benchmark_common import SHARED_HELPER_MODULES



from nanoqc.experiments.hard_set_target_eval import (  # noqa: E402,F401
    CSV_FIELDS,
    CSV_FILENAME,
    FAILED_LOG_FILENAME,
    OPTIMIZATION_WARNINGS_FILENAME,
    REPORT_FILENAME,
    TargetEvaluationError,
    _WORKER_ARGS,
    _WORKER_SCORER,
    _append_csv_row,
    _append_failure_row,
    _append_optimization_warning,
    _evaluate_worker,
    _failure_row,
    _read_existing_csv,
    _sample_diversity,
    _scalar,
    _worker_initializer,
    _write_csv_atomic,
    _zero_small_gap,
    evaluate_single_target,
)

def _numeric_values(rows: Iterable[Mapping[str, Any]], key: str) -> List[float]:
    values: List[float] = []
    for row in rows:
        value = row.get(key, "")
        if value not in ("", None):
            number = float(value)
            if math.isfinite(number):
                values.append(number)
    return values


def _mean_sd(rows: Sequence[Mapping[str, Any]], key: str, digits: int = 4) -> str:
    """Format mean ± sample SD, retaining a useful single-sample value."""

    values = _numeric_values(rows, key)
    if not values:
        return "N/A"
    average = mean(values)
    deviation = stdev(values) if len(values) > 1 else 0.0
    return f"{average:.{digits}f} ± {deviation:.{digits}f}"


def _median_iqr(rows: Sequence[Mapping[str, Any]], key: str, digits: int = 4) -> str:
    values = np.asarray(_numeric_values(rows, key), dtype=np.float64)
    if not len(values):
        return "N/A"
    q1, q3 = np.percentile(values, [25.0, 75.0])
    return f"{median(values):.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"


def _wilson_interval(hits: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return a Wilson 95% confidence interval for a binomial proportion."""

    if total <= 0:
        return math.nan, math.nan
    proportion = hits / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return center - half_width, center + half_width


def _percent_summary(rows: Sequence[Mapping[str, Any]], key: str) -> str:
    values = _numeric_values(rows, key)
    if not values:
        return "N/A"
    deviation = stdev(values) if len(values) > 1 else 0.0
    return f"{100.0 * mean(values):.2f}% ± {100.0 * deviation:.2f}%"


def _hit_summary(rows: Sequence[Mapping[str, Any]], key: str) -> str:
    values = [int(round(value)) for value in _numeric_values(rows, key)]
    if not values:
        return "N/A"
    hits = sum(values)
    low, high = _wilson_interval(hits, len(values))
    return (
        f"{100.0 * hits / len(values):.2f}% ({hits}/{len(values)}; "
        f"95% CI {100.0 * low:.2f}–{100.0 * high:.2f}%)"
    )


def write_markdown_report(
    rows: Sequence[Mapping[str, Any]],
    report_path: Path,
    *,
    args: argparse.Namespace,
    available_count: int,
    selected_count: int,
    model_info: ModelLoadInfo,
    wall_seconds: float,
) -> None:
    """Write the paper-oriented aggregate benchmark report."""

    successful = [row for row in rows if row.get("status") == "success"]
    failed = [row for row in rows if row.get("status") != "success"]
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    checkpoint_note = (
        "已加载训练权重。"
        if model_info.status == "checkpoint_loaded"
        else "**警告：未使用训练权重；EGNN 剪枝来自固定种子的默认初始化，仅可用于工程自检。**"
    )

    lines = [
        "# SNAC 高柔性挑战集：XY-Mixer QAOA 与模拟退火基准",
        "",
        f"生成时间：{timestamp}",
        "",
        checkpoint_note,
        "",
        "## 运行配置",
        "",
        "| 参数 | 值 |",
        "|---|---:|",
        f"| 数据目录 | `{Path(args.input_dir).resolve()}` |",
        f"| 可用图文件 | {available_count} |",
        f"| 本次选择目标 | {selected_count} |",
        f"| 成功 / 失败 | {len(successful)} / {len(failed)} |",
        f"| EGNN 权重状态 | `{model_info.status}` |",
        f"| EGNN 权重路径 | `{model_info.checkpoint_path.resolve()}` |",
        f"| 量子设备 | `{args.backend}` |",
        f"| 进程池 / 每进程 CPU 线程 | {args.effective_workers} / {args.omp_threads} |",
        f"| Python / PyTorch / PennyLane | `{sys.version.split()[0]}` / `{torch.__version__}` / `{qml.__version__}` |",
        f"| QAOA 深度 / 优化器 / 最大评估 | 2 / {args.qaoa_optimizer.upper()} / {args.qaoa_max_evals} |",
        f"| QAOA shots | {args.shots} |",
        f"| 模拟实现 | {args.simulation_mode}（经典模拟；subspace 为相同回路的合法子空间精确演化） |",
        f"| SA reads / sweeps | {args.sa_reads} / {args.sa_sweeps} |",
        f"| 总墙钟时间 | {wall_seconds:.2f} s |",
        "",
        "## 核心结果",
        "",
        "所有能量均来自不含独热罚项的同一物理目标。Hit Rate 以样本最优能量与精确基态能量在 `atol=1e-6, rtol=0` 下相等为准；95% CI 为 Wilson 区间。",
        "",
        "| 指标 | XY-Mixer QAOA | Simulated Annealing |",
        "|---|---:|---:|",
        f"| 有效样本数 | {len(successful)} | {len(successful)} |",
        f"| 平均比特数 | {_mean_sd(successful, 'num_bits', 2)} | {_mean_sd(successful, 'num_bits', 2)} |",
        f"| 平均合法构象空间 | {_mean_sd(successful, 'configuration_count', 2)} | {_mean_sd(successful, 'configuration_count', 2)} |",
        f"| 合法率 | {_percent_summary(successful, 'qaoa_legal_rate')} | {_percent_summary(successful, 'sa_legal_rate')} |",
        f"| 基态命中率 (Hit Rate) | {_hit_summary(successful, 'qaoa_hit_ground')} | {_hit_summary(successful, 'sa_hit_ground')} |",
        f"| 平均能隙残差 (Mean Gap) | {_mean_sd(successful, 'qaoa_gap', 6)} | {_mean_sd(successful, 'sa_gap', 6)} |",
        f"| 单次读出成功率 | {_percent_summary(successful, 'qaoa_success_probability')} | {_percent_summary(successful, 'sa_success_probability')} |",
        f"| 优化初态期望能量 | {_mean_sd(successful, 'optimization_energy_start', 6)} | — |",
        f"| 优化终态期望能量 | {_mean_sd(successful, 'optimization_energy_end', 6)} | — |",
        f"| 平均能量下降 | {_mean_sd(successful, 'optimization_energy_drop', 6)} | — |",
        f"| 平均收敛评估步数 | {_mean_sd(successful, 'optimization_steps_converged', 2)} | — |",
        f"| 构象熵（nats） | {_mean_sd(successful, 'qaoa_conformational_entropy', 4)} | {_mean_sd(successful, 'sa_conformational_entropy', 4)} |",
        f"| 低能态覆盖率 | {_percent_summary(successful, 'qaoa_low_energy_coverage')} | {_percent_summary(successful, 'sa_low_energy_coverage')} |",
        f"| 平均运行耗时 | {_mean_sd(successful, 'qaoa_seconds', 2)} s | {_mean_sd(successful, 'sa_seconds', 2)} s |",
        f"| 运行耗时中位数 [IQR] | {_median_iqr(successful, 'qaoa_seconds', 2)} s | {_median_iqr(successful, 'sa_seconds', 2)} s |",
        "",
        "## 评测队列特征",
        "",
        "| 指标 | 统计量（mean ± SD） |",
        "|---|---:|",
        f"| CDR-H3 长度 | {_mean_sd(successful, 'cdr3_len', 2)} aa |",
        f"| 原始复合物节点数 | {_mean_sd(successful, 'num_input_nodes', 2)} |",
        f"| 剪枝子图节点数 | {_mean_sd(successful, 'num_subgraph_nodes', 2)} |",
        f"| QUBO 位点数 | {_mean_sd(successful, 'num_selected_sites', 2)} |",
        f"| Frozen 背景残基数 | {_mean_sd(successful, 'num_frozen_residues', 2)} |",
        f"| 精确低能态数 | {_mean_sd(successful, 'low_energy_state_count', 2)} |",
        "",
        "## 流水线开销",
        "",
        "| 阶段 | 平均耗时（s，mean ± SD） |",
        "|---|---:|",
        f"| 图加载 | {_mean_sd(successful, 'load_seconds', 3)} |",
        f"| EGNN 前向与剪枝 | {_mean_sd(successful, 'pruning_seconds', 3)} |",
        f"| 力场与 QUBO 构建 | {_mean_sd(successful, 'qubo_seconds', 3)} |",
        f"| 精确合法空间枚举 | {_mean_sd(successful, 'ground_truth_seconds', 3)} |",
        f"| 单目标完整流水线 | {_mean_sd(successful, 'total_seconds', 2)} |",
        "",
        "## 指标定义",
        "",
        "- **合法率**：每个残基局部寄存器均满足 Hamming weight = 1 的样本占比。SA 只提出逐残基换态，因此理论及实测合法率均为 100%。",
        "- **能隙残差**：算法采得的最低物理能量减去精确枚举基态能量，越接近 0 越好。",
        "- **单次读出成功率**：QAOA 为 shots 中基态样本占比；SA 为独立 reads 中到达基态的占比。",
        "- **构象熵**：对实测离散构象频率计算 Shannon 熵 `-Σ p ln p`，单位为 nats。",
        "- **低能态覆盖率**：采到的不同低能构象数除以精确枚举中满足 `E ≤ E_ground + 2.0 kcal/mol` 的构象总数。",
            "- **平均耗时**：QAOA 包含经典参数优化和最终有限 shots 采样；SA 包含全部 reads 与 sweeps。",
            "- **优化初态/终态期望能量**：分别为 COBYLA 首次目标评估和最终参数的精确期望物理能量。",
            "- **优化步数**：优化器实际报告的目标函数评估次数（`nfev`）。",
        "",
        "## 异常清单",
        "",
    ]
    if not failed:
        lines.append("本次运行无失败或跳过条目。")
    else:
        lines.extend(
            [
                "| 目标 | 阶段 | 异常类型 | 信息 |",
                "|---|---|---|---|",
            ]
        )
        for row in failed:
            message = str(row.get("error_message", "")).replace("|", "\\|")
            lines.append(
                f"| `{row.get('target_id', '')}` | `{row.get('error_stage', '')}` | "
                f"`{row.get('error_type', '')}` | {message} |"
            )

    lines.extend(
        [
            "",
            "## 可复现性",
            "",
            f"- 明细 CSV：`{(report_path.parent / CSV_FILENAME).resolve()}`",
            "- 每个目标均使用量子/退火随机种子 42。",
            "- 启动时自动读取 CSV 并跳过已有目标；每个新结果立即 `flush()` 并同步到磁盘。",
            f"- 失败日志：`{(report_path.parent / FAILED_LOG_FILENAME).resolve()}`",
            f"- 收敛警示日志：`{(report_path.parent / OPTIMIZATION_WARNINGS_FILENAME).resolve()}`",
            "- QAOA 与 SA 均使用 `physical_self` 和 `physical_pair`，不使用 QUBO 独热罚项。",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("./dataset_clean/graphs/test_snac_hard"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("./checkpoints/best_egnn_pruning.pt"),
    )
    parser.add_argument(
        "--backend",
        choices=("lightning.qubit", "lightning.gpu"),
        default="lightning.qubit",
        help="PennyLane simulator backend.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--torch-device", default="auto")
    parser.add_argument("--simulation-mode", choices=("subspace", "pennylane"), default="subspace", help="Exact legal-subspace classical simulation, or full PennyLane statevector.")
    parser.add_argument("--optimization-timeout", type=float, default=1800, help="Seconds, checked between objective evaluations; cannot interrupt a native gate.")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--omp-threads", type=int, default=3)
    parser.add_argument("--gpu-count", type=int, default=2)
    parser.add_argument(
        "--gpu-workers-per-device",
        type=int,
        default=1,
        help="Concurrent statevector workers allowed per visible T4.",
    )
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument(
        "--qaoa-max-evals",
        type=int,
        default=90,
        help="Maximum COBYLA objective evaluations per target (default: 90).",
    )
    parser.add_argument(
        "--qaoa-optimizer",
        choices=("cobyla", "adam"),
        default="cobyla",
    )
    parser.add_argument("--sa-reads", type=int, default=50)
    parser.add_argument("--sa-sweeps", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("./benchmark_results"))
    parser.add_argument("--max-targets", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Deprecated compatibility flag; resume is automatic.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore an existing CSV and start a new benchmark table.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.max_targets is not None and args.max_targets <= 0:
        raise ValueError("--max-targets must be positive")
    if args.optimization_timeout <= 0:
        raise ValueError("--optimization-timeout must be positive")
    if args.simulation_mode == "subspace" and args.qaoa_optimizer != "cobyla":
        raise ValueError("Subspace simulation requires COBYLA")
    if (
        args.shots <= 0
        or args.sa_reads <= 0
        or args.sa_sweeps <= 0
        or args.qaoa_max_evals <= 0
    ):
        raise ValueError(
            "--shots, --qaoa-max-evals, --sa-reads, and --sa-sweeps must be positive"
        )
    if args.workers <= 0 or args.omp_threads <= 0:
        raise ValueError("--workers and --omp-threads must be positive")
    if args.gpu_count <= 0 or args.gpu_workers_per_device <= 0:
        raise ValueError("GPU counts must be positive")
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Challenge-set directory not found: {args.input_dir}")
    if args.backend == "lightning.gpu" and not torch.cuda.is_available():
        raise RuntimeError("lightning.gpu requires a CUDA-enabled PyTorch environment")
    if args.torch_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {args.torch_device}, but CUDA is unavailable")


def _run(args: argparse.Namespace) -> int:
    """Execute the fault-tolerant batch benchmark and write both deliverables."""

    if args.device is not None:
        if args.device not in {"lightning.qubit", "lightning.gpu"}:
            raise ValueError("--device must be lightning.qubit or lightning.gpu")
        args.backend = args.device
    _validate_args(args)
    all_graphs = sorted(args.input_dir.glob("*.pt"), key=lambda path: path.name.lower())
    if not all_graphs:
        raise FileNotFoundError(f"No .pt graphs found under {args.input_dir}")
    selected_graphs = (
        all_graphs[: args.max_targets]
        if args.max_targets is not None
        else all_graphs
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "run_manifest.json"
    config = {k: str(getattr(args, k)) for k in ('simulation_mode', 'backend', 'shots', 'qaoa_max_evals', 'qaoa_optimizer', 'sa_reads', 'sa_sweeps')}
    config['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint.exists() else 'missing'
    config['input_dir'] = str(args.input_dir.resolve())
    for script in ('qaoa_interface_sampler.py', 'batch_benchmark_hard_set.py', 'model_egnn_pruning.py', 'subgraph_to_qubo.py',
                   *SHARED_HELPER_MODULES):
        config[script] = hashlib.sha256(repo_path(script).read_bytes()).hexdigest()
    if not args.fresh and (args.out_dir / CSV_FILENAME).exists():
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != config:
            raise ValueError('Existing results have different or unknown provenance; use a new --out-dir.')
    manifest_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    csv_path = args.out_dir / CSV_FILENAME
    report_path = args.out_dir / REPORT_FILENAME
    failed_log_path = args.out_dir / FAILED_LOG_FILENAME
    optimization_warnings_path = args.out_dir / OPTIMIZATION_WARNINGS_FILENAME
    selected_sources = {str(path.resolve()) for path in selected_graphs}
    rows = [] if args.fresh else [
        row
        for row in _read_existing_csv(csv_path)
        if str(Path(str(row.get("source_file", ""))).resolve()) in selected_sources and row.get("status") == "success"
    ]
    _write_csv_atomic(rows, csv_path)
    if args.fresh:
        failed_log_path.write_text("", encoding="utf-8")
        optimization_warnings_path.write_text("", encoding="utf-8")
    else:
        if not failed_log_path.exists():
            failed_log_path.touch()
        if not optimization_warnings_path.exists():
            optimization_warnings_path.touch()
    completed_files = {
        str(Path(str(row.get("source_file", ""))).resolve())
        for row in rows
        if row.get("source_file") and row.get("status") == "success"
    }
    pending = [
        path for path in selected_graphs if str(path.resolve()) not in completed_files
    ]
    if args.backend == "lightning.gpu":
        args.effective_workers = min(
            args.workers, args.gpu_count * args.gpu_workers_per_device
        )
    else:
        args.effective_workers = args.workers
    args.effective_workers = max(
        1, min(args.effective_workers, max(1, len(selected_graphs)))
    )
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(args.omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.omp_threads)

    scorer_probe, model_info = load_interface_scorer(
        args.checkpoint, torch_device=torch.device("cpu"), seed=42
    )
    del scorer_probe
    if model_info.warning:
        tqdm.write(f"WARNING: {model_info.warning}", file=sys.stderr)

    batch_start = time.perf_counter()
    success_count = sum(row.get("status") == "success" for row in rows)
    failure_count = len(rows) - success_count
    progress = tqdm(
        total=len(pending),
        desc="SNAC hard-set benchmark",
        unit="target",
        dynamic_ncols=True,
    )
    if pending:
        context = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.effective_workers,
            mp_context=context,
            initializer=_worker_initializer,
            initargs=(args,),
        ) as executor:
            futures = {
                executor.submit(_evaluate_worker, str(path.resolve())): path
                for path in pending
            }
            for future in concurrent.futures.as_completed(futures):
                graph_path = futures[future]
                try:
                    row = future.result()
                except Exception as error:
                    raise_if_resource_error(error, stage_hint="QC process pool",
                                            record_path=args.out_dir/"device_resource_failure.json")
                    wrapped = TargetEvaluationError("process_pool", error)
                    row = _failure_row(graph_path, wrapped, 0.0)
                rows.append(row)
                if row.get("status") == "success":
                    success_count += 1
                else:
                    failure_count += 1
                    _append_failure_row(failed_log_path, row)
                    tqdm.write(
                        f"FAILED {graph_path.name} at {row.get('error_stage', '')}: "
                        f"{row.get('error_type', '')}: {row.get('error_message', '')}",
                        file=sys.stderr,
                    )
                # Only the parent process writes. This is both lock-free and
                # immune to interleaved CSV records from concurrent workers.
                _append_csv_row(row, csv_path)
                _append_optimization_warning(optimization_warnings_path, row)
                progress.update(1)
                progress.set_postfix(
                    ok=success_count,
                    failed=failure_count,
                    pdb=row.get("pdb_id", graph_path.stem),
                )
    progress.close()

    wall_seconds = time.perf_counter() - batch_start
    write_markdown_report(
        rows,
        report_path,
        args=args,
        available_count=len(all_graphs),
        selected_count=len(selected_graphs),
        model_info=model_info,
        wall_seconds=wall_seconds,
    )
    final_success = sum(row.get("status") == "success" for row in rows)
    final_failed = len(rows) - final_success
    print(
        f"Benchmark complete: {final_success} successful, {final_failed} failed; "
        f"CSV={csv_path.resolve()}; report={report_path.resolve()}"
    )
    return 0
