"""Boltzmann-KL, landscape ranking, and group summary metrics for error_budget_and_reranking."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import kendalltau, spearmanr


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
