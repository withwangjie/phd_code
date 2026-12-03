#!/usr/bin/env python3
"""NatComm Fig. 2: Mixer Symmetry Discovery & Re-benchmarking.

Quantifies the interaction between variable-index ordering (energy_sorted,
reverse_sorted, random_permuted) and XY mixer construction across four mixers
(``complete``, ``strang``, ``ring``, ``trotter_ordered``), including zero-cost
(gamma = 0) ablation on every case. Designed for 64-core multiprocessing via
ProcessPoolExecutor(spawn).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nanoqc.solvers.qaoa_interface_sampler import VALID_MIXER_TYPES, XYMixerQAOASampler
from nanoqc.supplement.common import output_dir, primary_cases, sampler_from_case, write_csv


DEFAULT_MIXERS = ("complete", "strang", "ring", "trotter_ordered")


def _sort_sampler_variables(sampler: XYMixerQAOASampler, *, descending: bool = False) -> XYMixerQAOASampler:
    """Return a copy with each site's variables sorted by unary physical_self energy."""
    perm: List[int] = []
    for _, group in sampler.site_to_variables.items():
        ordered = sorted(group, key=lambda idx: float(sampler.physical_self[idx]), reverse=descending)
        perm.extend(ordered)
    new_idx = {old: pos for pos, old in enumerate(perm)}
    h_new = sampler.physical_self[perm]
    n = len(perm)
    pair_full = np.asarray(sampler.physical_pair, dtype=np.float64)
    pair_sym = pair_full + pair_full.T
    j_new = np.zeros((n, n), dtype=np.float64)
    for r in range(n):
        for c in range(r + 1, n):
            j_new[r, c] = pair_sym[perm[r], perm[c]]
    groups_new = {site: [new_idx[v] for v in group] for site, group in sampler.site_to_variables.items()}
    return XYMixerQAOASampler(
        h_new,
        j_new,
        groups_new,
        p=sampler.p,
        shots=sampler.shots,
        initial_state=sampler.initial_state,
        device_name=sampler.device_name,
        seed=sampler.seed,
        coefficient_tolerance=sampler.coefficient_tolerance,
        simulation_mode=sampler.simulation_mode,
        mixer_type=sampler.mixer_type,
        scale_excluded_variables=tuple(new_idx[v] for v in sampler.scale_excluded_variables if v in new_idx),
        scale_excluded_pairs=tuple(
            tuple(sorted((new_idx[a], new_idx[b])))
            for a, b in sampler.scale_excluded_pairs
            if a in new_idx and b in new_idx
        ),
    )


def _rebuild_with_mixer(sampler: XYMixerQAOASampler, mixer_type: str) -> XYMixerQAOASampler:
    return XYMixerQAOASampler(
        sampler.physical_self,
        sampler.physical_pair,
        sampler.site_to_variables,
        p=sampler.p,
        shots=sampler.shots,
        initial_state=sampler.initial_state,
        device_name=sampler.device_name,
        seed=sampler.seed,
        coefficient_tolerance=sampler.coefficient_tolerance,
        simulation_mode=sampler.simulation_mode,
        mixer_type=mixer_type,
        scale_excluded_variables=sampler.scale_excluded_variables,
        scale_excluded_pairs=sampler.scale_excluded_pairs,
    )


def evaluate_sampler_ablation(
    base_sampler: XYMixerQAOASampler,
    *,
    mixers: Sequence[str] = DEFAULT_MIXERS,
    perm_seeds: Sequence[int] = (101, 202, 303),
    max_evals: int = 90,
    restarts: int = 4,
    objective: str = "cvar",
    cvar_alpha: float = 0.10,
    eval_shots: int = 500,
    output_shots: int = 1000,
    case_label: str = "case",
    pdb_id: str = "",
    active_sites: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run mixer x ordering + gamma=0 ablation for a single problem instance."""
    n_sites = int(active_sites if active_sites is not None else len(base_sampler.site_to_variables))
    rows: List[Dict[str, Any]] = []
    for mixer in mixers:
        if mixer not in VALID_MIXER_TYPES:
            raise ValueError(f"Unsupported mixer_type {mixer!r}")
        m_sampler = _rebuild_with_mixer(base_sampler, mixer)
        variants: List[Tuple[str, Optional[int], XYMixerQAOASampler]] = [
            ("energy_sorted", None, _sort_sampler_variables(m_sampler, descending=False)),
            ("reverse_sorted", None, _sort_sampler_variables(m_sampler, descending=True)),
        ]
        for p_seed in perm_seeds:
            variants.append((f"random_permuted", int(p_seed), m_sampler.with_permuted_variables(int(p_seed))))

        sorted_amp: Optional[float] = None
        perm_amps: List[float] = []
        for ordering_kind, p_seed, var_sampler in variants:
            truth = var_sampler.enumerate_ground_states()
            ground_set = set(truth.states)
            keys = list(var_sampler.feasible_energy_map())
            ground_indices = np.asarray([i for i, b in enumerate(keys) if b in ground_set], dtype=np.int64)
            omega = int(truth.configuration_count)
            uniform = max(1e-15, float(len(truth.states)) / float(omega))
            res = var_sampler.solve_with_measurement_ledger(
                max_evals=max_evals,
                restarts=restarts,
                objective=objective,
                cvar_alpha=cvar_alpha,
                parameter_scale="max_coefficient",
                eval_shots=eval_shots,
                output_shots=output_shots,
                ground_state=truth,
            )
            opt_params = np.concatenate([np.asarray(res["gammas"], dtype=float), np.asarray(res["betas"], dtype=float)])
            probs_opt = np.abs(var_sampler.subspace_state(opt_params)) ** 2
            exact_ground_prob = float(probs_opt[ground_indices].sum())
            amp = math.log10(max(1e-15, exact_ground_prob) / uniform)
            # Zero-cost (gamma = 0) ablation using the optimized betas
            zero_gamma_params = np.concatenate([np.zeros(var_sampler.p, dtype=float), np.asarray(res["betas"], dtype=float)])
            probs_g0 = np.abs(var_sampler.subspace_state(zero_gamma_params)) ** 2
            g0_prob = float(probs_g0[ground_indices].sum())
            g0_log10_amp = math.log10(max(1e-15, g0_prob) / uniform)
            qsample = res["quantum_sample"]
            if ordering_kind == "energy_sorted":
                sorted_amp = amp
            elif ordering_kind == "random_permuted":
                perm_amps.append(amp)
            rows.append(
                dict(
                    case=case_label,
                    pdb=pdb_id,
                    active_sites=n_sites,
                    num_qubits=int(var_sampler.num_variables),
                    omega=omega,
                    mixer_type=mixer,
                    ordering=ordering_kind,
                    perm_seed=(-1 if p_seed is None else int(p_seed)),
                    exact_ground_probability=exact_ground_prob,
                    log10_ground_amplification=amp,
                    gamma0_ground_probability=g0_prob,
                    gamma0_log10_amplification=float(g0_log10_amp),
                    gamma0_retained_fraction=(g0_log10_amp / amp if abs(amp) > 1e-12 else 0.0),
                    sampled_gap=float(qsample.best_energy - truth.energy),
                    sampled_mean_gap=float(qsample.mean_energy - truth.energy),
                    sampled_hit=float(qsample.ground_state_success_probability),
                    symmetry_bias_delta=None,
                )
            )
        if sorted_amp is not None and perm_amps:
            bias = sorted_amp - float(np.mean(perm_amps))
            for r in rows[-len(variants) :]:
                r["symmetry_bias_delta"] = float(bias)
    return rows


def _case_worker(task: tuple) -> List[Dict[str, Any]]:
    path_str, mixers, perm_seeds, max_evals, restarts = task
    path = Path(path_str)
    case = json.loads(path.read_text(encoding="utf-8"))
    sampler = sampler_from_case(case)
    cfg = case.get("config", {}) or {}
    return evaluate_sampler_ablation(
        sampler,
        mixers=mixers,
        perm_seeds=perm_seeds,
        max_evals=max_evals,
        restarts=restarts,
        case_label=path.name,
        pdb_id=str(cfg.get("pdb_id", "")).lower(),
        active_sites=int(cfg.get("active_sites", len(sampler.site_to_variables))),
    )


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate mixer x ordering and symmetry-bias summary."""
    by_mixer: Dict[str, Any] = {}
    for mixer in sorted({str(r["mixer_type"]) for r in rows}):
        sub = [r for r in rows if r["mixer_type"] == mixer]
        by_ord: Dict[str, Any] = {}
        for ordering in ("energy_sorted", "reverse_sorted", "random_permuted"):
            orows = [r for r in sub if r["ordering"] == ordering]
            if not orows:
                continue
            by_ord[ordering] = dict(
                rows=len(orows),
                mean_log10_amp=float(np.mean([r["log10_ground_amplification"] for r in orows])),
                mean_gamma0_log10_amp=float(np.mean([r["gamma0_log10_amplification"] for r in orows])),
                mean_gap=float(np.mean([r["sampled_gap"] for r in orows])),
            )
        deltas = [float(r["symmetry_bias_delta"]) for r in sub if r.get("symmetry_bias_delta") is not None]
        by_mixer[mixer] = dict(
            orderings=by_ord,
            mean_symmetry_bias_delta=(None if not deltas else float(np.mean(deltas))),
            max_abs_symmetry_bias_delta=(None if not deltas else float(np.max(np.abs(deltas)))),
        )
    return dict(schema="mixer_symmetry_ablation_v1", total_rows=len(rows), by_mixer=by_mixer)


def _write_summary(out: Path, summary: Dict[str, Any]) -> None:
    (out / "mixer_symmetry_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# NatComm Fig. 2: Mixer Symmetry Discovery & Re-benchmarking",
        "",
        "| Mixer | Ordering | Rows | Mean log10(amp) | Mean gamma=0 log10(amp) | Mean gap (kcal/mol) | Symmetry bias (sorted - permuted) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mixer, mdata in summary["by_mixer"].items():
        bias = mdata.get("mean_symmetry_bias_delta")
        bias_s = "n/a" if bias is None else f"{bias:+.4f}"
        for ordering, odata in mdata["orderings"].items():
            lines.append(
                f"| {mixer} | {ordering} | {odata['rows']} | {odata['mean_log10_amp']:.4f} | "
                f"{odata['mean_gamma0_log10_amp']:.4f} | {odata['mean_gap']:.4f} | {bias_s} |"
            )
    (out / "mixer_symmetry_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mixers", nargs="+", default=list(DEFAULT_MIXERS), choices=VALID_MIXER_TYPES)
    parser.add_argument("--perm-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--max-evals", type=int, default=90)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--max-cases", type=int, default=0, help="0 = all primary cases.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, (os.cpu_count() or 8) - 8)),
    )
    args = parser.parse_args(argv)
    out = output_dir(args.run_dir, "plan_b_mixer_symmetry")
    started = time.time()
    cases = list(primary_cases(args.run_dir, one_per_pdb=False))
    if args.max_cases > 0:
        cases = cases[: args.max_cases]
    tasks = [
        (str(path), tuple(args.mixers), tuple(args.perm_seeds), args.max_evals, args.restarts)
        for path, _ in cases
    ]
    all_rows: List[Dict[str, Any]] = []
    if args.workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn")
        ) as pool:
            for chunk in pool.map(_case_worker, tasks):
                all_rows.extend(chunk)
    else:
        for task in tasks:
            all_rows.extend(_case_worker(task))
    write_csv(out / "mixer_symmetry_ablation.csv", all_rows)
    summary = summarize_rows(all_rows)
    _write_summary(out, summary)
    print(f"[mixer_symmetry_ablation] {len(all_rows)} rows in {time.time() - started:.1f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
