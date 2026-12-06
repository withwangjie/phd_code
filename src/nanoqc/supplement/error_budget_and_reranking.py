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
import csv
import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        disc_val = chosen.get("discrete_energy_kcal")
        rmsd_val = chosen.get("final_rmsd") if chosen.get("final_rmsd") is not None else chosen.get("rmsd")
        rows.append(
            dict(
                top_k=int(k),
                rerank_key=score_key,
                selected_discrete_energy=(float(disc_val) if disc_val is not None else float("nan")),
                selected_rerank_energy=float(chosen[score_key]),
                selected_rmsd=(float(rmsd_val) if rmsd_val is not None else float("nan")),
            )
        )
    return rows


def _load_calibration_weights(cal_dir: Path) -> Optional[Dict[str, float]]:
    """Load fitted coarse-to-Amber regression weights if present."""
    cal_file = cal_dir / "coarse_to_amber.json"
    if not cal_file.is_file():
        return None
    try:
        payload = json.loads(cal_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    keys = ("intercept", "prior_weight", "vhh_environment_weight", "antigen_weight", "pair_weight")
    if not all(k in payload for k in keys):
        return None
    return {k: float(payload[k]) for k in keys}


def _collect_calibration_pairs(run_dir: Path) -> List[Dict[str, Any]]:
    """Load calibration / structural comparison records from a run directory if present."""
    pairs: List[Dict[str, Any]] = []
    cal_dir = run_dir / "calibration"
    weights = _load_calibration_weights(cal_dir) if cal_dir.is_dir() else None

    train_csv = cal_dir / "coarse_to_amber_train.csv"
    if train_csv.is_file():
        with train_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    prior = float(row["prior_energy"])
                    vhh = float(row["vhh_environment_energy"])
                    antigen = float(row["antigen_energy"])
                    pair = float(row["pair_energy"])
                    amber = float(row["amber_delta_kcal"])
                except (KeyError, TypeError, ValueError):
                    continue
                coarse_uncal = prior + vhh + antigen + pair
                rec: Dict[str, Any] = dict(
                    source="calibration_train",
                    target=str(row.get("pdb_id", "")),
                    seed="",
                    method="calibration",
                    assignment_index=str(row.get("assignment_index", "")),
                    coarse_uncalibrated_kcal=coarse_uncal,
                    allatom_energy_kcal=amber,
                )
                if weights is not None:
                    rec["coarse_calibrated_kcal"] = (
                        weights["intercept"]
                        + weights["prior_weight"] * prior
                        + weights["vhh_environment_weight"] * vhh
                        + weights["antigen_weight"] * antigen
                        + weights["pair_weight"] * pair
                    )
                pairs.append(rec)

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
            exp_dir = res_dir / "experiment"
            if not exp_dir.is_dir():
                continue
            for method in ("qaoa", "sa", "uniform", "greedy"):
                m_file = exp_dir / f"{method}_result.json"
                if not m_file.is_file():
                    continue
                try:
                    data = json.loads(m_file.read_text(encoding="utf-8"))
                except Exception:
                    continue
                relax = data.get("relaxation") or {}
                e_disc = relax.get("discrete_energy_kcal", data.get("discrete_energy_kcal"))
                e_rel = relax.get("stage2_physical_energy_kcal")
                if e_rel is None:
                    e_rel = relax.get("relaxed_energy_kcal", relax.get("final_energy_kcal"))
                e_qubo = relax.get("qubo_energy_kcal")
                after_struct = data.get("structure_after_relaxation") or {}
                before_struct = data.get("structure_before_relaxation") or {}
                rmsd_after = after_struct.get(
                    "sidechain_rmsd_angstrom",
                    relax.get("sidechain_rmsd_after_relaxation", data.get("final_rmsd")),
                )
                rmsd_before = before_struct.get("sidechain_rmsd_angstrom")
                if e_disc is not None and e_rel is not None:
                    pairs.append(
                        dict(
                            source="validation_queue",
                            target=target,
                            seed=seed_str,
                            method=method,
                            allatom_energy_kcal=float(e_disc),
                            relaxed_energy_kcal=float(e_rel),
                            qubo_energy_kcal=(float(e_qubo) if e_qubo is not None else float("nan")),
                            sidechain_rmsd_before=(float(rmsd_before) if rmsd_before is not None else float("nan")),
                            final_rmsd=(float(rmsd_after) if rmsd_after is not None else float("nan")),
                        )
                    )
    return pairs


def _rescore_target_worker(task: tuple) -> List[Dict[str, Any]]:
    target_dir_str, k_values = task
    res_dir = Path(target_dir_str)
    target = res_dir.parent.name
    seed_str = res_dir.name.replace("seed_", "")
    exp_dir = res_dir / "experiment"
    q_file = exp_dir / "qaoa_result.json"
    if not q_file.is_file():
        return []
    try:
        qdata = json.loads(q_file.read_text(encoding="utf-8"))
    except Exception:
        return []

    candidates = qdata.get("top_candidates") or qdata.get("sampled_states") or []
    if candidates:
        rows = rerank_candidates(candidates, k_values=k_values, score_key="relaxed_energy_kcal")
        for r in rows:
            r.update(target=target, seed=seed_str)
        return rows

    counts = qdata.get("counts") or []
    qubo_path = exp_dir / "allatom_qubo.npz"
    map_path = exp_dir / "allatom_mapping.json"
    if counts and qubo_path.is_file() and map_path.is_file():
        try:
            with np.load(qubo_path) as qubo_npz:
                phys_self = np.asarray(qubo_npz["physical_self"], dtype=np.float64)
                phys_pair = np.asarray(qubo_npz["physical_pair"], dtype=np.float64)
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            offset = float((mapping.get("metadata") or {}).get("physical_constant_offset", 0.0))
        except Exception:
            counts = []

    if counts and qubo_path.is_file() and map_path.is_file():
        total_shots = sum(int(entry.get("count", 0)) for entry in counts)
        if total_shots <= 0:
            return []

        relaxed_lookup: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        for method in ("qaoa", "sa", "uniform", "greedy"):
            m_file = exp_dir / f"{method}_result.json"
            if not m_file.is_file():
                continue
            try:
                mdata = json.loads(m_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            bits = mdata.get("selected_bits")
            relax = mdata.get("relaxation") or {}
            e_rel = relax.get("stage2_physical_energy_kcal")
            if e_rel is None:
                e_rel = relax.get("relaxed_energy_kcal", relax.get("final_energy_kcal"))
            e_disc = relax.get("discrete_energy_kcal", mdata.get("discrete_energy_kcal"))
            after_struct = mdata.get("structure_after_relaxation") or {}
            rmsd_after = after_struct.get(
                "sidechain_rmsd_angstrom",
                relax.get("sidechain_rmsd_after_relaxation", mdata.get("final_rmsd")),
            )
            if bits is not None and e_rel is not None:
                bits_key = tuple(int(b) for b in bits)
                if bits_key not in relaxed_lookup:
                    relaxed_lookup[bits_key] = dict(
                        discrete_energy_kcal=(float(e_disc) if e_disc is not None else float("nan")),
                        relaxed_energy_kcal=float(e_rel),
                        final_rmsd=(float(rmsd_after) if rmsd_after is not None else float("nan")),
                    )

        qaoa_candidates: List[Dict[str, Any]] = []
        prob_lookup: Dict[Tuple[int, ...], float] = {}
        for entry in counts:
            bits = entry.get("bits")
            if not bits:
                continue
            bits_key = tuple(int(b) for b in bits)
            x = np.asarray(bits_key, dtype=np.float64)
            e_disc = float(x @ phys_self + x @ phys_pair @ x + offset)
            prob = float(entry.get("count", 0)) / float(total_shots)
            prob_lookup[bits_key] = prob
            rel_info = relaxed_lookup.get(bits_key, {})
            qaoa_candidates.append(
                dict(
                    discrete_energy_kcal=e_disc,
                    qaoa_probability=prob,
                    relaxed_energy_kcal=rel_info.get("relaxed_energy_kcal"),
                    final_rmsd=rel_info.get("final_rmsd"),
                )
            )

        if not qaoa_candidates:
            return []

        best_sampled_disc = min(float(c["discrete_energy_kcal"]) for c in qaoa_candidates)
        rows = rerank_candidates(qaoa_candidates, k_values=k_values, score_key="discrete_energy_kcal")
        for r in rows:
            r.update(
                target=target,
                seed=seed_str,
                best_sampled_discrete_energy=best_sampled_disc,
                gap_to_best_sampled_kcal=float(r["selected_discrete_energy"] - best_sampled_disc),
            )

        relaxed_pool = [
            dict(
                qaoa_probability=prob_lookup.get(bits_key, 0.0),
                discrete_energy_kcal=info["discrete_energy_kcal"],
                relaxed_energy_kcal=info["relaxed_energy_kcal"],
                final_rmsd=info["final_rmsd"],
            )
            for bits_key, info in relaxed_lookup.items()
        ]
        if relaxed_pool:
            rel_ks = [k for k in k_values if k <= len(relaxed_pool)] or [1]
            rel_rows = rerank_candidates(relaxed_pool, k_values=rel_ks, score_key="relaxed_energy_kcal")
            for r in rel_rows:
                r.update(target=target, seed=seed_str)
            rows.extend(rel_rows)
        return rows

    relax = qdata.get("relaxation") or {}
    e_disc = relax.get("discrete_energy_kcal", qdata.get("discrete_energy_kcal"))
    if e_disc is None:
        return []
    e_rel = relax.get("stage2_physical_energy_kcal")
    if e_rel is None:
        e_rel = relax.get("relaxed_energy_kcal", relax.get("final_energy_kcal", e_disc))
    after_struct = qdata.get("structure_after_relaxation") or {}
    rmsd_after = after_struct.get(
        "sidechain_rmsd_angstrom",
        relax.get("sidechain_rmsd_after_relaxation", qdata.get("final_rmsd", float("nan"))),
    )
    fallback_candidates = [
        dict(
            discrete_energy_kcal=float(e_disc),
            relaxed_energy_kcal=float(e_rel),
            final_rmsd=(float(rmsd_after) if rmsd_after is not None else float("nan")),
            qaoa_probability=1.0,
        )
    ]
    rows = rerank_candidates(fallback_candidates, k_values=k_values, score_key="relaxed_energy_kcal")
    for r in rows:
        r.update(target=target, seed=seed_str)
    return rows


def _within_group_metrics(
    rows: Sequence[Dict[str, Any]],
    group_fn,
    key_a: str,
    key_b: str,
    *,
    kt: float = KT_300K_KCAL_MOL,
) -> Optional[Dict[str, Any]]:
    """Compute pooled plus within-group median/mean landscape metrics for paired keys."""
    grouped_a: Dict[Any, List[float]] = defaultdict(list)
    grouped_b: Dict[Any, List[float]] = defaultdict(list)
    pooled_a: List[float] = []
    pooled_b: List[float] = []
    for row in rows:
        va = row.get(key_a)
        vb = row.get(key_b)
        if va is None or vb is None:
            continue
        fa, fb = float(va), float(vb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            continue
        g = group_fn(row)
        grouped_a[g].append(fa)
        grouped_b[g].append(fb)
        pooled_a.append(fa)
        pooled_b.append(fb)
    if len(pooled_a) < 3:
        return None
    pooled = landscape_pair_metrics(pooled_a, pooled_b, kt=kt)
    per_group: List[Dict[str, float]] = []
    for g in sorted(grouped_a):
        if len(grouped_a[g]) >= 3:
            per_group.append(landscape_pair_metrics(grouped_a[g], grouped_b[g], kt=kt))
    stat_keys = ("spearman_rho", "kendall_tau", "rmse_shifted", "top1_match", "top5_overlap", "boltzmann_kl")
    within_median: Dict[str, float] = {}
    within_mean: Dict[str, float] = {}
    for sk in stat_keys:
        vals = [m[sk] for m in per_group if math.isfinite(m[sk])]
        within_median[sk] = float(np.median(vals)) if vals else float("nan")
        within_mean[sk] = float(np.mean(vals)) if vals else float("nan")
    return dict(
        pooled=pooled,
        group_count=len(per_group),
        within_group_median=within_median,
        within_group_mean=within_mean,
    )


def _summarize_reranking(rerank_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate Top-K reranking metrics across targets and seeds."""
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in rerank_rows:
        grouped[(str(row.get("rerank_key", "")), int(row["top_k"]))].append(row)
    summary_rows: List[Dict[str, Any]] = []
    for (rerank_key, top_k) in sorted(grouped):
        bucket = grouped[(rerank_key, top_k)]

        def _nanmean(field: str) -> float:
            vals = [float(r[field]) for r in bucket if r.get(field) is not None and math.isfinite(float(r[field]))]
            return float(np.mean(vals)) if vals else float("nan")

        summary_rows.append(
            dict(
                rerank_key=rerank_key,
                top_k=top_k,
                count=len(bucket),
                mean_selected_discrete_energy=_nanmean("selected_discrete_energy"),
                mean_gap_to_best_sampled_kcal=_nanmean("gap_to_best_sampled_kcal"),
                mean_selected_rerank_energy=_nanmean("selected_rerank_energy"),
                mean_selected_rmsd=_nanmean("selected_rmsd"),
            )
        )
    return summary_rows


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
    cal_rows = [p for p in pairs if p.get("source") == "calibration_train"]
    val_rows = [p for p in pairs if p.get("source") == "validation_queue"]
    legacy_rows = [p for p in pairs if p.get("source") not in ("calibration_train", "validation_queue")]

    if cal_rows:
        m = _within_group_metrics(
            cal_rows, lambda r: r.get("target", ""), "allatom_energy_kcal", "coarse_uncalibrated_kcal", kt=args.kt
        )
        if m is not None:
            budget_summary["calibration_coarse_uncalibrated_vs_amber"] = m
        m_cal = _within_group_metrics(
            cal_rows, lambda r: r.get("target", ""), "allatom_energy_kcal", "coarse_calibrated_kcal", kt=args.kt
        )
        if m_cal is not None:
            budget_summary["calibration_coarse_calibrated_vs_amber"] = m_cal

    if val_rows:
        for label, key_a, key_b in (
            ("validation_allatom_discrete_vs_relaxed", "relaxed_energy_kcal", "allatom_energy_kcal"),
            ("validation_qubo_vs_allatom_discrete", "allatom_energy_kcal", "qubo_energy_kcal"),
            ("validation_relaxed_energy_vs_final_rmsd", "final_rmsd", "relaxed_energy_kcal"),
        ):
            m_val = _within_group_metrics(
                val_rows, lambda r: (r.get("target", ""), r.get("seed", "")), key_a, key_b, kt=args.kt
            )
            if m_val is not None:
                budget_summary[label] = m_val

    if legacy_rows:
        m_leg = _within_group_metrics(
            legacy_rows, lambda r: r.get("target", ""), "relaxed_energy_kcal", "allatom_energy_kcal", kt=args.kt
        )
        if m_leg is not None:
            budget_summary["allatom_vs_relaxed"] = m_leg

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
    rerank_summary = _summarize_reranking(rerank_rows)

    summary = dict(
        schema="error_budget_and_reranking_v1",
        pair_count=len(pairs),
        calibration_pair_count=len(cal_rows),
        validation_pair_count=len(val_rows),
        rerank_rows=len(rerank_rows),
        error_budget=budget_summary,
        reranking_summary=rerank_summary,
    )
    (out / "error_reranking_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# NatComm Fig. 4 & 5: Error Budget, Boltzmann Audit & Top-K Reranking",
        "",
        f"Paired energy records: {len(pairs)} (calibration={len(cal_rows)}, validation={len(val_rows)}); "
        f"Top-K reranking rows: {len(rerank_rows)}.",
        "",
        "## Landscape Error Budget & Boltzmann Audit",
        "",
        "| Stage comparison | Pooled N | Groups | Within-group median rho | Pooled rho | Within-group median tau | RMSE (shifted) | Top-5 overlap | Within-group Boltzmann KL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, entry in budget_summary.items():
        pooled = entry["pooled"]
        wmed = entry["within_group_median"]
        lines.append(
            f"| {label} | {pooled['count']} | {entry['group_count']} | {wmed['spearman_rho']:.3f} | "
            f"{pooled['spearman_rho']:.3f} | {wmed['kendall_tau']:.3f} | {pooled['rmse_shifted']:.3f} | "
            f"{wmed['top5_overlap']:.3f} | {wmed['boltzmann_kl']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Quantum-Proposed Top-K Hybrid Reranking",
            "",
            "| Rerank key | Top-K | Count | Mean discrete E (kcal/mol) | Mean gap to best sampled (kcal/mol) | Mean rerank E (kcal/mol) | Mean final RMSD (A) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rerank_summary:
        lines.append(
            f"| {row['rerank_key']} | {row['top_k']} | {row['count']} | "
            f"{row['mean_selected_discrete_energy']:.3f} | {row['mean_gap_to_best_sampled_kcal']:.3f} | "
            f"{row['mean_selected_rerank_energy']:.3f} | {row['mean_selected_rmsd']:.3f} |"
        )
    (out / "error_reranking_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[error_budget_and_reranking] done in {time.time() - started:.1f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
