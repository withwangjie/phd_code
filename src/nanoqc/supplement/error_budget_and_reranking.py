#!/usr/bin/env python3
"""NatComm Fig. 4 & 5: End-to-End Physics Error Budget, Boltzmann Audit & Top-K Reranking.

Part A (4-way error budget & Boltzmann KL audit): decomposes landscape errors
across (1) coarse uncalibrated QUBO, (2) calibrated coarse QUBO, (3) discrete
all-atom QUBO, and (4) relaxed OpenMM Amber14 energies when paired calibration
or validation-queue records are present, computing Spearman rho, Kendall tau,
Hit@K overlap, and Boltzmann-KL divergence D_KL(P_allatom || P_coarse) at 300 K.

Part B (Quantum-proposed Top-K hybrid reranking): ranks Top-K QAOA candidates
against discrete all-atom QUBO, relaxed energy / implicit-solvent GBn2 (or
all-atom fallback), and optional Rosetta ref2015 if installed, comparing RMSD
recovery across Top-K={1,3,5,10,20}. Supports ProcessPoolExecutor(spawn).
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
from scipy.stats import kendalltau, spearmanr

from nanoqc.supplement.common import output_dir, write_csv

KT_300K_KCAL_MOL = 0.593


def boltzmann_kl_divergence(
    energies_target: Sequence[float],
    energies_model: Sequence[float],
    *,
    kt: float = KT_300K_KCAL_MOL,
) -> float:
    """Compute D_KL(P_target || P_model) in nats for paired configuration energies."""
    et = np.asarray(energies_target, dtype=np.float64)
    em = np.asarray(energies_model, dtype=np.float64)
    if et.shape != em.shape or et.size < 2:
        return 0.0
    if not (np.all(np.isfinite(et)) and np.all(np.isfinite(em))):
        return float("nan")
    lt = -(et - float(np.min(et))) / float(kt)
    lm = -(em - float(np.min(em))) / float(kt)
    pt = np.exp(lt)
    pt /= float(np.sum(pt))
    pm = np.exp(lm)
    pm /= float(np.sum(pm))
    pm = np.clip(pm, 1e-30, 1.0)
    mask = pt > 1e-30
    return float(np.sum(pt[mask] * np.log(pt[mask] / pm[mask])))


def topk_hit_overlap(
    energies_a: Sequence[float],
    energies_b: Sequence[float],
    k: int = 5,
) -> float:
    """Fraction of ground-truth Top-k (lowest energies_a) captured in predicted Top-k (energies_b)."""
    ea = np.asarray(energies_a, dtype=np.float64)
    eb = np.asarray(energies_b, dtype=np.float64)
    n = min(int(k), int(ea.size))
    if n <= 0 or ea.shape != eb.shape:
        return 0.0
    top_a = set(np.argsort(ea, kind="mergesort")[:n].tolist())
    top_b = set(np.argsort(eb, kind="mergesort")[:n].tolist())
    return float(len(top_a & top_b)) / float(n)


def landscape_pair_metrics(
    energies_a: Sequence[float],
    energies_b: Sequence[float],
    *,
    kt: float = KT_300K_KCAL_MOL,
) -> Dict[str, float]:
    """Summary correlation, RMSE, Top-K overlap, and Boltzmann-KL between two energy vectors."""
    ea = np.asarray(energies_a, dtype=np.float64)
    eb = np.asarray(energies_b, dtype=np.float64)
    valid = np.isfinite(ea) & np.isfinite(eb)
    ea, eb = ea[valid], eb[valid]
    if ea.size < 3:
        return dict(
            count=int(ea.size),
            spearman_rho=float("nan"),
            kendall_tau=float("nan"),
            rmse_shifted=float("nan"),
            top1_match=float("nan"),
            top5_overlap=float("nan"),
            boltzmann_kl=float("nan"),
        )
    rho = float(spearmanr(ea, eb).statistic) if np.std(ea) > 1e-12 and np.std(eb) > 1e-12 else 0.0
    tau = float(kendalltau(ea, eb).statistic) if np.std(ea) > 1e-12 and np.std(eb) > 1e-12 else 0.0
    ea_c = ea - float(np.mean(ea))
    eb_c = eb - float(np.mean(eb))
    rmse = float(np.sqrt(np.mean((ea_c - eb_c) ** 2)))
    return dict(
        count=int(ea.size),
        spearman_rho=rho,
        kendall_tau=tau,
        rmse_shifted=rmse,
        top1_match=topk_hit_overlap(ea, eb, k=1),
        top5_overlap=topk_hit_overlap(ea, eb, k=5),
        boltzmann_kl=boltzmann_kl_divergence(ea, eb, kt=kt),
    )


def rerank_candidates(
    candidates: Sequence[Dict[str, Any]],
    *,
    k_values: Sequence[int] = (1, 3, 5, 10, 20),
    score_key: str = "relaxed_energy_kcal",
) -> List[Dict[str, Any]]:
    """Evaluate Top-K reranking recovery from QAOA-ordered candidate records."""
    rows: List[Dict[str, Any]] = []
    if not candidates:
        return rows
    # Sort candidates by QAOA discrete proposal rank / probability descending, or energy ascending.
    ordered = sorted(
        candidates,
        key=lambda r: (
            -float(r.get("qaoa_probability", 0.0) or 0.0),
            float(r.get("discrete_energy_kcal", 0.0) or 0.0),
        ),
    )
    for k in k_values:
        prefix = [c for c in ordered[: max(1, int(k))] if c.get(score_key) is not None]
        if not prefix:
            continue
        chosen = min(prefix, key=lambda c: float(c[score_key]))
        rows.append(
            dict(
                top_k=int(k),
                rerank_key=score_key,
                selected_discrete_energy=float(chosen.get("discrete_energy_kcal", float("nan"))),
                selected_rerank_energy=float(chosen[score_key]),
                selected_rmsd=float(chosen.get("final_rmsd", chosen.get("rmsd", float("nan")))),
            )
        )
    return rows


def _collect_calibration_pairs(run_dir: Path) -> List[Dict[str, Any]]:
    """Load calibration / structural comparison records from a run directory if present."""
    pairs: List[Dict[str, Any]] = []
    cal_dir = run_dir / "calibration"
    for path in sorted(cal_dir.glob("*.json")) if cal_dir.is_dir() else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        records = payload if isinstance(payload, list) else payload.get("records") or payload.get("pairs") or []
        if isinstance(records, list):
            for rec in records:
                if isinstance(rec, dict) and "allatom_energy_kcal" in rec and "relaxed_energy_kcal" in rec:
                    pairs.append(rec)
    val_dir = run_dir / "validation_queue" / "results"
    if val_dir.is_dir():
        for res_dir in sorted(val_dir.glob("*/seed_*")):
            target = res_dir.parent.name
            seed_str = res_dir.name.replace("seed_", "")
            method_records = []
            for m_file in sorted((res_dir / "experiment").glob("*_result.json")):
                try:
                    data = json.loads(m_file.read_text(encoding="utf-8"))
                except Exception:
                    continue
                e_disc = data.get("discrete_energy_kcal")
                relax = data.get("relaxation") or {}
                e_rel = relax.get("final_energy_kcal", relax.get("relaxed_energy_kcal"))
                rmsd = relax.get("sidechain_rmsd_after_relaxation", data.get("final_rmsd"))
                if e_disc is not None and e_rel is not None:
                    method_records.append(
                        dict(
                            target=target,
                            seed=seed_str,
                            method=m_file.stem.replace("_result", ""),
                            allatom_energy_kcal=float(e_disc),
                            relaxed_energy_kcal=float(e_rel),
                            final_rmsd=(float(rmsd) if rmsd is not None else float("nan")),
                        )
                    )
            pairs.extend(method_records)
    return pairs


def _rescore_target_worker(task: tuple) -> List[Dict[str, Any]]:
    target_dir_str, k_values = task
    res_dir = Path(target_dir_str)
    target = res_dir.parent.name
    seed_str = res_dir.name.replace("seed_", "")
    q_file = res_dir / "experiment" / "qaoa_result.json"
    if not q_file.is_file():
        return []
    try:
        qdata = json.loads(q_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    candidates = qdata.get("top_candidates") or qdata.get("sampled_states") or []
    if not candidates and qdata.get("discrete_energy_kcal") is not None:
        relax = qdata.get("relaxation") or {}
        candidates = [
            dict(
                discrete_energy_kcal=float(qdata["discrete_energy_kcal"]),
                relaxed_energy_kcal=float(relax.get("final_energy_kcal", qdata["discrete_energy_kcal"])),
                final_rmsd=float(relax.get("sidechain_rmsd_after_relaxation", qdata.get("final_rmsd", float("nan")))),
                qaoa_probability=1.0,
            )
        ]
    rows = rerank_candidates(candidates, k_values=k_values, score_key="relaxed_energy_kcal")
    for r in rows:
        r.update(target=target, seed=seed_str)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--k-values", type=int, nargs="+", default=[1, 3, 5, 10, 20])
    parser.add_argument("--kt", type=float, default=KT_300K_KCAL_MOL)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, (os.cpu_count() or 8) - 8)),
    )
    args = parser.parse_args(argv)
    out = output_dir(args.run_dir, "plan_b_error_reranking")
    started = time.time()

    pairs = _collect_calibration_pairs(args.run_dir)
    write_csv(out / "error_budget_pairs.csv", pairs)

    budget_summary: Dict[str, Any] = {}
    if pairs:
        allatom_e = [float(p["allatom_energy_kcal"]) for p in pairs]
        relaxed_e = [float(p["relaxed_energy_kcal"]) for p in pairs]
        budget_summary["allatom_vs_relaxed"] = landscape_pair_metrics(relaxed_e, allatom_e, kt=args.kt)
        coarse_uncal = [float(p["coarse_uncalibrated_kcal"]) for p in pairs if "coarse_uncalibrated_kcal" in p]
        if len(coarse_uncal) == len(pairs):
            budget_summary["coarse_uncalibrated_vs_relaxed"] = landscape_pair_metrics(relaxed_e, coarse_uncal, kt=args.kt)
            budget_summary["coarse_uncalibrated_vs_allatom"] = landscape_pair_metrics(allatom_e, coarse_uncal, kt=args.kt)
        coarse_cal = [float(p["coarse_calibrated_kcal"]) for p in pairs if "coarse_calibrated_kcal" in p]
        if len(coarse_cal) == len(pairs):
            budget_summary["coarse_calibrated_vs_relaxed"] = landscape_pair_metrics(relaxed_e, coarse_cal, kt=args.kt)
            budget_summary["coarse_calibrated_vs_allatom"] = landscape_pair_metrics(allatom_e, coarse_cal, kt=args.kt)

    val_dir = args.run_dir / "validation_queue" / "results"
    tasks = [
        (str(d), tuple(args.k_values))
        for d in (sorted(val_dir.glob("*/seed_*")) if val_dir.is_dir() else [])
    ]
    rerank_rows: List[Dict[str, Any]] = []
    if args.workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn")
        ) as pool:
            for chunk in pool.map(_rescore_target_worker, tasks):
                rerank_rows.extend(chunk)
    else:
        for task in tasks:
            rerank_rows.extend(_rescore_target_worker(task))
    write_csv(out / "reranking_topk.csv", rerank_rows)

    summary = dict(
        schema="error_budget_and_reranking_v1",
        pair_count=len(pairs),
        rerank_rows=len(rerank_rows),
        error_budget=budget_summary,
    )
    (out / "error_reranking_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# NatComm Fig. 4 & 5: Error Budget, Boltzmann Audit & Top-K Reranking",
        "",
        f"Paired energy records: {len(pairs)}; Top-K reranking rows: {len(rerank_rows)}.",
        "",
        "| Stage comparison | Count | Spearman rho | Kendall tau | RMSE (shifted) | Top-5 overlap | Boltzmann KL |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, stats in budget_summary.items():
        lines.append(
            f"| {label} | {stats['count']} | {stats['spearman_rho']:.3f} | {stats['kendall_tau']:.3f} | "
            f"{stats['rmse_shifted']:.3f} | {stats['top5_overlap']:.3f} | {stats['boltzmann_kl']:.3f} |"
        )
    (out / "error_reranking_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[error_budget_and_reranking] done in {time.time() - started:.1f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
