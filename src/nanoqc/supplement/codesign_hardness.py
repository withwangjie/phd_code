#!/usr/bin/env python3
"""NatComm Fig. 3: Instance Hardness Phase Map & Quantum-Classical Co-Design.

Evaluates structural hardness metrics (frustration index, interaction graph
density, treewidth DP bound, spectral gap proxy) across wild-type primary cases
and frustrated CDR-H3 co-design regimes, benchmarking all 6 discrete solvers:
exact Treewidth DP, Greedy, Simulated Annealing, Parallel Tempering, and XY-QAOA
(symmetric complete mixer vs trotter_ordered). Parallelized via spawn pool.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr

from nanoqc.solvers.qaoa_interface_sampler import XYMixerQAOASampler
from nanoqc.supplement.common import output_dir, primary_cases, sampler_from_case, write_csv


def synthesize_frustrated_regime(
    sampler: XYMixerQAOASampler,
    *,
    frustration_scale: float = 4.0,
    coupling_density: float = 1.0,
    seed: int = 20261203,
) -> XYMixerQAOASampler:
    """Create a frustrated co-design variant modeling dense conflicting CDR-H3 clashes.

    Strengthens cross-site antiferromagnetic / alternating-sign couplings and
    flattens unary self-energies so greedy local search and low-temperature
    chain moves trap in competing local minima.
    """
    rng = np.random.default_rng(seed)
    n = int(sampler.num_variables)
    h = np.asarray(sampler.physical_self, dtype=np.float64).copy()
    # Compress unary bias toward degeneracy so pairwise frustration dominates.
    h = 0.25 * (h - np.mean(h)) + 0.05 * rng.normal(size=n)
    pair_base = np.asarray(sampler.physical_pair, dtype=np.float64)
    j_sym = pair_base + pair_base.T
    j_new = np.zeros((n, n), dtype=np.float64)
    group_of = {}
    for site, g in sampler.site_to_variables.items():
        for v in g:
            group_of[v] = site
    scale = max(1.0, float(np.std(j_sym)) or 1.0)
    for u in range(n):
        for v in range(u + 1, n):
            if group_of[u] == group_of[v]:
                continue
            if abs(j_sym[u, v]) > sampler.coefficient_tolerance or rng.random() < coupling_density:
                sign = 1.0 if (u + v) % 2 == 0 else -1.0
                j_new[u, v] = frustration_scale * (0.5 * j_sym[u, v] + sign * 0.5 * scale * (0.5 + abs(rng.normal())))
    return XYMixerQAOASampler(
        h,
        j_new,
        sampler.site_to_variables,
        p=sampler.p,
        shots=sampler.shots,
        initial_state=sampler.initial_state,
        device_name=sampler.device_name,
        seed=seed,
        coefficient_tolerance=sampler.coefficient_tolerance,
        simulation_mode=sampler.simulation_mode,
        mixer_type=sampler.mixer_type,
    )


def _qaoa_metrics(
    sampler: XYMixerQAOASampler,
    *,
    truth,
    ground_indices: np.ndarray,
    uniform: float,
    max_evals: int,
    restarts: int,
    outputs: int,
) -> Dict[str, float]:
    res = sampler.solve_with_measurement_ledger(
        max_evals=max_evals,
        restarts=restarts,
        objective="cvar",
        cvar_alpha=0.10,
        parameter_scale="max_coefficient",
        eval_shots=500,
        output_shots=outputs,
        ground_state=truth,
    )
    params = np.concatenate([np.asarray(res["gammas"], dtype=float), np.asarray(res["betas"], dtype=float)])
    probs = np.abs(sampler.subspace_state(params)) ** 2
    exact_ground = float(probs[ground_indices].sum())
    log10_amp = math.log10(max(1e-15, exact_ground) / uniform)
    qsample = res["quantum_sample"]
    return dict(
        exact_ground=exact_ground,
        log10_amp=float(log10_amp),
        hit=float(qsample.ground_state_success_probability),
        gap=float(qsample.mean_energy - truth.energy),
    )


def benchmark_instance_all_solvers(
    sampler: XYMixerQAOASampler,
    *,
    regime: str,
    case_label: str,
    pdb_id: str,
    active_sites: int,
    outputs: int = 1000,
    max_evals: int = 90,
    restarts: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run hardness characterization + all discrete solvers on one sampler."""
    truth = sampler.enumerate_ground_states()
    ground_set = set(truth.states)
    keys = list(sampler.feasible_energy_map())
    ground_indices = np.asarray([i for i, b in enumerate(keys) if b in ground_set], dtype=np.int64)
    omega = int(truth.configuration_count)
    uniform = max(1e-15, float(len(truth.states)) / float(omega))

    hardness = sampler.compute_instance_hardness()
    dp_res = sampler.treewidth_dp()
    greedy_counts, _, greedy_best, _ = sampler.greedy_search(num_reads=outputs, max_passes=50, seed=seed)
    total_greedy = max(1, sum(greedy_counts.values()))
    greedy_hit = sum(c for b, c in greedy_counts.items() if b in ground_set) / float(total_greedy)
    greedy_mean_e = sum(sampler.physical_energy(np.asarray(b, dtype=np.int8)) * c for b, c in greedy_counts.items()) / float(total_greedy)
    greedy_gap = float(greedy_mean_e - truth.energy)

    sa_res = sampler.simulated_annealing(num_reads=outputs, site_passes=100, seed=seed, ground_state=truth)
    pt_res = sampler.parallel_tempering(
        num_reads=max(2, outputs // 4), num_replicas=4, site_passes=100, seed=seed, ground_state=truth
    )

    sym_sampler = XYMixerQAOASampler(
        sampler.physical_self,
        sampler.physical_pair,
        sampler.site_to_variables,
        p=sampler.p,
        shots=sampler.shots,
        seed=seed,
        simulation_mode=sampler.simulation_mode,
        mixer_type="complete",
    )
    q_complete = _qaoa_metrics(
        sym_sampler, truth=truth, ground_indices=ground_indices, uniform=uniform,
        max_evals=max_evals, restarts=restarts, outputs=outputs,
    )
    trot_sampler = XYMixerQAOASampler(
        sampler.physical_self,
        sampler.physical_pair,
        sampler.site_to_variables,
        p=sampler.p,
        shots=sampler.shots,
        seed=seed,
        simulation_mode=sampler.simulation_mode,
        mixer_type="trotter_ordered",
    )
    q_trotter = _qaoa_metrics(
        trot_sampler, truth=truth, ground_indices=ground_indices, uniform=uniform,
        max_evals=max_evals, restarts=restarts, outputs=outputs,
    )
    sa_hit = float(sa_res.ground_state_success_probability)
    pt_hit = float(pt_res.ground_state_success_probability)
    return dict(
        case=case_label,
        pdb=pdb_id,
        regime=regime,
        active_sites=int(active_sites),
        num_qubits=int(sampler.num_variables),
        omega=omega,
        ground_energy=float(truth.energy),
        frustration_index=float(hardness["cooperative_flip_fraction"]),
        graph_density=float(hardness["edge_density"]),
        treewidth_bound=int(hardness["treewidth"]),
        spectral_gap_proxy=float(hardness["spectral_gap"]),
        coupling_to_field_ratio=float(hardness["coupling_to_field_ratio"]),
        num_local_minima=int(hardness["num_local_minima"]),
        local_minima_density=float(hardness["local_minima_density"]),
        dp_gap=float(dp_res["energy"] - truth.energy),
        dp_seconds=float(dp_res["elapsed_seconds"]),
        greedy_hit=float(greedy_hit),
        greedy_gap=greedy_gap,
        greedy_best_gap=float(greedy_best - truth.energy),
        sa_hit=sa_hit,
        sa_gap=float(np.mean(sa_res.read_energies) - truth.energy),
        sa_best_gap=float(sa_res.best_energy - truth.energy),
        pt_hit=pt_hit,
        pt_gap=float(np.mean(pt_res.read_energies) - truth.energy),
        pt_best_gap=float(pt_res.best_energy - truth.energy),
        qaoa_complete_log10_amp=q_complete["log10_amp"],
        qaoa_complete_exact_ground=q_complete["exact_ground"],
        qaoa_complete_hit=q_complete["hit"],
        qaoa_complete_gap=q_complete["gap"],
        qaoa_trotter_log10_amp=q_trotter["log10_amp"],
        qaoa_vs_sa_hit_delta=float(q_complete["hit"] - sa_hit),
        qaoa_vs_pt_hit_delta=float(q_complete["hit"] - pt_hit),
    )


def _worker_task(task: tuple) -> List[Dict[str, Any]]:
    path_str, outputs, max_evals, restarts, frustration_scales, seed = task
    path = Path(path_str)
    case = json.loads(path.read_text(encoding="utf-8"))
    cfg = case.get("config", {}) or {}
    sampler = sampler_from_case(case)
    sites = int(cfg.get("active_sites", len(sampler.site_to_variables)))
    pdb = str(cfg.get("pdb_id", "")).lower()
    rows = [
        benchmark_instance_all_solvers(
            sampler,
            regime="wild_type",
            case_label=path.name,
            pdb_id=pdb,
            active_sites=sites,
            outputs=outputs,
            max_evals=max_evals,
            restarts=restarts,
            seed=seed,
        )
    ]
    for fscale in frustration_scales:
        frust = synthesize_frustrated_regime(sampler, frustration_scale=float(fscale), seed=seed + int(fscale * 100))
        rows.append(
            benchmark_instance_all_solvers(
                frust,
                regime=f"codesign_frustrated_x{fscale:g}",
                case_label=path.name,
                pdb_id=pdb,
                active_sites=sites,
                outputs=outputs,
                max_evals=max_evals,
                restarts=restarts,
                seed=seed,
            )
        )
    return rows


def summarize_codesign(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_regime: Dict[str, Any] = {}
    for regime in sorted({str(r["regime"]) for r in rows}):
        sub = [r for r in rows if r["regime"] == regime]
        frust = np.asarray([r["frustration_index"] for r in sub], float)
        adv_sa = np.asarray([r["qaoa_vs_sa_hit_delta"] for r in sub], float)
        rho = None
        if len(sub) >= 3 and np.std(frust) > 1e-12 and np.std(adv_sa) > 1e-12:
            val = float(spearmanr(frust, adv_sa).statistic)
            rho = val if math.isfinite(val) else None
        by_regime[regime] = dict(
            instances=len(sub),
            mean_frustration_index=float(np.mean(frust)),
            mean_treewidth_bound=float(np.mean([r["treewidth_bound"] for r in sub])),
            mean_greedy_hit=float(np.mean([r["greedy_hit"] for r in sub])),
            mean_sa_hit=float(np.mean([r["sa_hit"] for r in sub])),
            mean_pt_hit=float(np.mean([r["pt_hit"] for r in sub])),
            mean_qaoa_complete_hit=float(np.mean([r["qaoa_complete_hit"] for r in sub])),
            mean_qaoa_complete_log10_amp=float(np.mean([r["qaoa_complete_log10_amp"] for r in sub])),
            spearman_frustration_vs_qaoa_sa_delta=rho,
        )
    return dict(schema="codesign_hardness_v1", total_rows=len(rows), by_regime=by_regime)


def _write_summary(out: Path, summary: Dict[str, Any]) -> None:
    (out / "codesign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# NatComm Fig. 3: Hardness Phase Map & Co-Design",
        "",
        "| Regime | Instances | Frustration | Treewidth | Greedy hit | SA hit | PT hit | QAOA(complete) hit | QAOA log10(amp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for regime, d in summary["by_regime"].items():
        lines.append(
            f"| {regime} | {d['instances']} | {d['mean_frustration_index']:.3f} | "
            f"{d['mean_treewidth_bound']:.2f} | {d['mean_greedy_hit']:.3f} | "
            f"{d['mean_sa_hit']:.3f} | {d['mean_pt_hit']:.3f} | "
            f"{d['mean_qaoa_complete_hit']:.3f} | {d['mean_qaoa_complete_log10_amp']:.3f} |"
        )
    (out / "codesign_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--outputs", type=int, default=1000)
    parser.add_argument("--max-evals", type=int, default=90)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--frustration-scales", type=float, nargs="+", default=[2.0, 5.0])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, (os.cpu_count() or 8) - 8)),
    )
    args = parser.parse_args(argv)
    out = output_dir(args.run_dir, "plan_b_codesign_hardness")
    started = time.time()
    cases = list(primary_cases(args.run_dir, one_per_pdb=False))
    if args.max_cases > 0:
        cases = cases[: args.max_cases]
    tasks = [
        (str(path), args.outputs, args.max_evals, args.restarts, tuple(args.frustration_scales), args.seed + i)
        for i, (path, _) in enumerate(cases)
    ]
    all_rows: List[Dict[str, Any]] = []
    if args.workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn")
        ) as pool:
            for chunk in pool.map(_worker_task, tasks):
                all_rows.extend(chunk)
    else:
        for task in tasks:
            all_rows.extend(_worker_task(task))
    write_csv(out / "codesign_hardness.csv", all_rows)
    summary = summarize_codesign(all_rows)
    _write_summary(out, summary)
    print(f"[codesign_hardness] {len(all_rows)} rows in {time.time() - started:.1f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
