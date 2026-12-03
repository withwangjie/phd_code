#!/usr/bin/env python3
"""Fit transferable QAOA angles on TRAINING graphs only.

Optimal QAOA angles concentrate across typical instances of a problem class
(Brandao et al. 2018) and can be transferred between instances without
re-optimization (Galda et al. 2021; Shaydulin et al. 2024 use fixed angles).
This module reads a benchmark run on the training split, collects each case's
optimized angles in instance-independent units (gamma multiplied by the
optimizer's parameter scale; beta unchanged), and stores their component-wise
median per (depth, active sites). Test/validation graphs are never read.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from nanoqc.common.repo_io import sha256_file as sha256


def canonicalize_qaoa_angles(
    gammas: Sequence[float], betas: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray]:
    """Canonicalize exact QAOA circuit symmetries before angle averaging.

    1. Wrap each ``beta_l`` modulo ``pi`` into ``(-pi/2, pi/2]`` (for one-hot
       XY mixers, shifting ``beta_l -> beta_l + pi`` flips only an irrelevant
       global sign per register).
    2. Canonicalize time-reversal symmetry ``(gamma, beta) <-> (-gamma, -beta)``
       by enforcing the first nonzero ``gamma_l`` to be nonnegative.
    """
    g = np.asarray(gammas, dtype=np.float64).copy()
    b = np.asarray(betas, dtype=np.float64).copy()
    # Wrap beta into (-pi/2, pi/2]
    b = ((b + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    b = np.where(np.isclose(b, -0.5 * math.pi, atol=1e-12), 0.5 * math.pi, b)
    for val in g:
        if abs(float(val)) > 1e-12:
            if val < 0.0:
                g = -g
                b = -b
                b = ((b + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
                b = np.where(np.isclose(b, -0.5 * math.pi, atol=1e-12), 0.5 * math.pi, b)
            break
    return g, b


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Benchmark output directory produced on graphs/train")
    parser.add_argument("--objective", choices=("mean", "cvar"), required=True)
    parser.add_argument("--restarts", type=int, required=True)
    parser.add_argument("--min-instances", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = json.loads((args.results_dir / "run_manifest.json").read_text(encoding="utf-8"))
    input_dir = Path(str(manifest.get("arguments", {}).get("input_dir", "")))
    if input_dir.name != "train":
        raise ValueError(f"Transfer angles must be fitted on the train split, got input_dir={input_dir}")
    parameter_scale_mode = str(manifest["arguments"].get("parameter_scale", "max_coefficient"))

    collected = defaultdict(list)
    key_meta = {}
    shots = defaultdict(int)
    wanted = f"qaoa_obj{args.objective}_restarts{args.restarts}_outputs"
    for path in sorted((args.results_dir / "cases").glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        config = case["config"]
        mixer_type = str(config.get("mixer_type") or manifest.get("arguments", {}).get("mixer_type") or "complete")
        pruning = str(config.get("pruning", "egnn"))
        key = f"m{mixer_type}_p{int(config['depth'])}_sites{int(config['active_sites'])}_{pruning}"
        entries = [v for k, v in (case.get("optimizations") or {}).items() if k.startswith(wanted)]
        if not entries:
            continue
        entry = entries[0]  # reused across the output curve: one optimization per case
        if entry.get("termination_reason") == "all_restarts_failed" or entry.get("best_point_source") == "baseline":
            continue
        g_canon, b_canon = canonicalize_qaoa_angles(entry["internal_gammas"], entry["betas"])
        collected[key].append((g_canon, b_canon))
        key_meta[key] = (mixer_type, int(config["depth"]), int(config["active_sites"]), pruning)
        rows = [r for r in case.get("metrics", []) if r.get("solver") == "qaoa"
                and r.get("qaoa_objective") == args.objective and r.get("qaoa_restarts") == args.restarts]
        if rows:
            shots[key] += int(rows[0].get("total_opt_shots", 0) or 0)

    entries = {}
    for key, values in sorted(collected.items()):
        if len(values) < args.min_instances:
            raise ValueError(f"{key}: only {len(values)} training instances (< {args.min_instances})")
        gammas = np.stack([g for g, _ in values])
        betas = np.stack([b for _, b in values])
        mixer_type, depth, active_sites, pruning = key_meta[key]
        entry_payload = dict(
            mixer_type=mixer_type, depth=depth, active_sites=active_sites, pruning=pruning,
            n_instances=len(values),
            internal_gammas=np.median(gammas, axis=0).tolist(), betas=np.median(betas, axis=0).tolist(),
            internal_gammas_iqr=np.subtract(*np.quantile(gammas, [.75, .25], axis=0)).tolist(),
            betas_iqr=np.subtract(*np.quantile(betas, [.75, .25], axis=0)).tolist(),
            training_shots_total=shots[key],
        )
        entries[key] = entry_payload
        # Also populate legacy depth/sites alias when unique
        legacy_key = f"p{depth}_sites{active_sites}"
        entries.setdefault(legacy_key, entry_payload)
    if not entries:
        raise ValueError("No usable training optimizations found")
    payload = dict(
        schema="qaoa_transfer_parameters_v1", fit_split="train", statistic="component-wise median",
        objective=args.objective, restarts=args.restarts, parameter_scale_mode=parameter_scale_mode,
        references=["Brandao et al. 2018 (arXiv:1812.04170)", "Galda et al. 2021 (arXiv:2106.07531)"],
        source_run_manifest_sha256=sha256(args.results_dir / "run_manifest.json"),
        entries=entries,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
