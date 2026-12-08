"""Component-based graph splits, checkpoint serialization, and summary writing for EGNN training."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
import torch
from torch import nn
from nanoqc.common.repo_io import sha256_file as _file_sha256, sha256_file
from nanoqc.data.safe_graph_load import load_checkpoint_safe, load_graph
from nanoqc.data.sequence_identity import (
    length_coverage,
    nw_identity,
    partner_orientations,
    partner_roles_anchored,
)
from nanoqc.model.egnn_graph_data import graph_protocol
from nanoqc.model.egnn_layers import _graph_protocol_signature
from nanoqc.model.egnn_metrics import count_training_labels
from nanoqc.model.egnn_split_records import (
    _family_structure_assignment_digest,
    _paths_digest,
    _sequence_identity,
    _side_identity,
    _split_records,
)
from nanoqc.model.egnn_training_loop import _atomic_torch_save
from nanoqc.model.model_egnn_pruning import EGNNInterfaceScorer


def _tep():
    from nanoqc.model import train_egnn_pruning
    return train_egnn_pruning


def _components_from_records(records: Sequence[Tuple]) -> List[List[Path]]:
    """Union-find over the layered isolation edges between loaded records."""
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    for i in range(len(records)):
        _, vhh_i, antigen_i, cdr_i, family_i, anchored_i = records[i]
        for j in range(i):
            _, vhh_j, antigen_j, cdr_j, family_j, anchored_j = records[j]
            # Unanchored partner roles (e.g. train_rcsb) are also compared with
            # partners swapped, so cross-role homology is not missed.
            same_vhh = same_antigen = False
            for lv, rv, la, ra in partner_orientations(
                    vhh_i, antigen_i, anchored_i, vhh_j, antigen_j, anchored_j):
                same_vhh = same_vhh or _side_identity(lv, rv) >= _tep().VHH_IDENTITY_THRESHOLD
                same_antigen = same_antigen or (
                    _side_identity(la, ra, min_length_coverage=_tep().ANTIGEN_MIN_LENGTH_COVERAGE)
                    >= _tep().ANTIGEN_IDENTITY_THRESHOLD
                )
            same_cdr = (
                bool(cdr_i and cdr_j)
                and _sequence_identity(cdr_i, cdr_j) >= _tep().CDR_H3_IDENTITY_THRESHOLD
            )
            same_family_structure = family_i == family_j
            if same_vhh or same_cdr or same_antigen or same_family_structure:
                union(i, j)

    components: Dict[int, List[int]] = {}
    for index in range(len(records)):
        components.setdefault(find(index), []).append(index)
    if len(components) < 2:
        raise RuntimeError("Layered VHH/CDR-H3/antigen/family clustering produced fewer than two components")
    return [[records[i][0] for i in indices]
            for _, indices in sorted(components.items(),
                                     key=lambda item: min(records[i][0].name for i in item[1]))]


def layered_components(paths: Sequence[Path]) -> List[List[Path]]:
    """Connected components of the layered isolation relation, ordered by first name.

    Two complexes are joined when any criterion fires: VHH full-chain identity,
    CDR-H3 loop identity, antigen full-chain identity with coverage, or a shared
    frozen family/structure cluster. A component may therefore never be split
    across train, internal validation or the antigen-fold holdout.
    """
    return _components_from_records(_split_records(paths))


def component_fold(component: Sequence[Path]) -> int:
    """Deterministic fold of a layered component, from its member file names."""
    signature = "\n".join(sorted(path.name for path in component)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(signature).digest()[:8], "big") % _tep().SPLIT_FOLDS


def pinned_to_training(component: Sequence[Path], pool_size: int) -> bool:
    """True for a component larger than 1/SPLIT_FOLDS of the pool (and >= PIN_MIN_COMPONENT)."""
    return len(component) >= _tep().PIN_MIN_COMPONENT and len(component) * _tep().SPLIT_FOLDS > pool_size


def assigned_fold(component: Sequence[Path], pool_size: int) -> Optional[int]:
    """The component's held-out fold, or None when it is pinned to training."""
    return None if pinned_to_training(component, pool_size) else component_fold(component)


def split_paths(paths: Sequence[Path], seed: int) -> Tuple[List[Path], List[Path]]:
    """Layered sequence + family/structure component split; no random 90/10 partition."""
    del seed
    records = _split_records(paths)
    ordered_components = _components_from_records(records)
    train_paths: List[Path] = []
    validation_paths: List[Path] = []
    for component in ordered_components:
        target = validation_paths if assigned_fold(component, len(paths)) == _tep().VALIDATION_FOLD else train_paths
        target.extend(component)

    train_paths = sorted(train_paths, key=lambda path: path.name.lower())
    validation_paths = sorted(validation_paths, key=lambda path: path.name.lower())
    if not validation_paths:
        chosen = set(ordered_components[0])
        validation_paths = sorted(chosen, key=lambda p: p.name.lower())
        train_paths = sorted([p for p in paths if p not in chosen], key=lambda p: p.name.lower())
    if not train_paths:
        chosen = set(ordered_components[-1])
        train_paths = sorted(chosen, key=lambda p: p.name.lower())
        validation_paths = sorted([p for p in paths if p not in chosen], key=lambda p: p.name.lower())
    if not train_paths or not validation_paths:
        raise RuntimeError("Bilateral component split produced an empty partition")

    train_set, validation_set = set(train_paths), set(validation_paths)
    max_vhh_cross = 0.0
    max_cdr_cross = 0.0
    max_antigen_cross = 0.0
    train_families=set()
    validation_families=set()
    for path, _vhh, _antigen, _cdr, family, _anchored in records:
        if path in train_set:
            train_families.add(family)
        if path in validation_set:
            validation_families.add(family)
    family_overlap=sorted(train_families & validation_families)
    for train_path, train_vhh, train_antigen, train_cdr, _train_family, train_anchored in records:
        if train_path not in train_set:
            continue
        for val_path, val_vhh, val_antigen, val_cdr, _val_family, val_anchored in records:
            if val_path not in validation_set:
                continue
            # Same partner orientations as the component union above, so the
            # post-hoc audit checks exactly the criterion used to build the split.
            for lv, rv, la, ra in partner_orientations(
                    train_vhh, train_antigen, train_anchored,
                    val_vhh, val_antigen, val_anchored):
                max_vhh_cross = max(max_vhh_cross, _side_identity(lv, rv))
                max_antigen_cross = max(
                    max_antigen_cross,
                    _side_identity(la, ra, min_length_coverage=_tep().ANTIGEN_MIN_LENGTH_COVERAGE),
                )
            if train_cdr and val_cdr:
                max_cdr_cross = max(max_cdr_cross, _sequence_identity(train_cdr, val_cdr))
    if (max_vhh_cross >= _tep().VHH_IDENTITY_THRESHOLD
            or max_cdr_cross >= _tep().CDR_H3_IDENTITY_THRESHOLD
            or max_antigen_cross >= _tep().ANTIGEN_IDENTITY_THRESHOLD
            or family_overlap):
        raise AssertionError(
            "Layered sequence/family leakage across train/validation: "
            f"max VHH full-chain={max_vhh_cross:.3f}, max CDR-H3 loop={max_cdr_cross:.3f}, "
            f"max antigen full-chain={max_antigen_cross:.3f}, family_overlap={family_overlap[:10]}"
        )
    return train_paths, validation_paths


def run_split_identity(
    train_paths: Sequence[Path], validation_paths: Sequence[Path]
) -> Dict[str, Any]:
    """Split digests and graph protocol, which are fixed for a whole run (A37).

    Recomputing these inside every epoch's checkpoint payload re-read every
    training and validation graph from disk each epoch, although the file set and
    its frozen family/structure assignment cannot change during a run (a resume
    compares these same digests). Computing them once also surfaces missing
    PDB/family metadata before the first epoch instead of after it.
    """
    return {
        "train_names_sha256": _paths_digest(train_paths),
        "validation_names_sha256": _paths_digest(validation_paths),
        "family_structure_assignment_sha256": _family_structure_assignment_digest(
            [*train_paths, *validation_paths]
        ),
        "graph_protocol": graph_protocol(load_graph(train_paths[0])),
    }


def _checkpoint_payload(
    *,
    model: EGNNInterfaceScorer,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    epoch: int,
    metrics: BinaryMetrics,
    train_loss: float,
    model_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    train_paths: Sequence[Path],
    validation_paths: Sequence[Path],
    history: Sequence[Mapping[str, Any]],
    best_auc: float,
    best_epoch: int,
    epochs_without_improvement: int,
    train_positives: int,
    train_negatives: int,
    split_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    identity = dict(split_identity) if split_identity is not None else run_split_identity(
        train_paths, validation_paths)
    return {
        "format_version": 2,
        "model_class": "EGNNInterfaceScorer",
        "model_config": dict(model_config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_metrics": asdict(metrics),
        "training_config": dict(training_config),
        "split": {
            "partition_method": "layered_vhh_cdrh3_antigen_family_components_sha256_5fold",
            "homology_isolation": {
                "vhh_full_chain_identity": float(_tep().VHH_IDENTITY_THRESHOLD),
                "cdr_h3_identity": float(_tep().CDR_H3_IDENTITY_THRESHOLD),
                "antigen_identity": float(_tep().ANTIGEN_IDENTITY_THRESHOLD),
                "antigen_min_length_coverage": float(_tep().ANTIGEN_MIN_LENGTH_COVERAGE),
            },
            "partition_seed": None,
            "training_seed": _tep().SEED,
            "train_count": len(train_paths),
            "validation_count": len(validation_paths),
            "train_names_sha256": identity["train_names_sha256"],
            "validation_names_sha256": identity["validation_names_sha256"],
            "family_structure_assignment_sha256": identity["family_structure_assignment_sha256"],
        },
        "graph_protocol": identity["graph_protocol"],
        "label_definition": "inter-partner heavy-atom cutoff label stored independently during graph construction",
        "history": list(history),
        "early_stopping": {
            "best_auc": best_auc,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
        },
        "label_counts": {
            "train_positives": train_positives,
            "train_negatives": train_negatives,
        },
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
    }


def restore_training_state(
    checkpoint_path: Path,
    *,
    model: EGNNInterfaceScorer,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    model_config: Mapping[str, Any],
    train_paths: Sequence[Path],
    validation_paths: Sequence[Path],
) -> Tuple[int, List[Dict[str, Any]], float, int, int]:
    """Restore a completed epoch and verify model/split compatibility."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
    payload = load_checkpoint_safe(checkpoint_path, map_location="cpu")
    if dict(payload.get("model_config", {})) != dict(model_config):
        raise RuntimeError(
            "Resume checkpoint model_config does not match current arguments: "
            f"saved={payload.get('model_config')}, current={dict(model_config)}"
        )
    split = payload.get("split", {})
    expected_train_hash = _paths_digest(train_paths)
    expected_validation_hash = _paths_digest(validation_paths)
    if split.get("train_names_sha256") != expected_train_hash or split.get(
        "validation_names_sha256"
    ) != expected_validation_hash:
        raise RuntimeError("Resume checkpoint uses a different graph split")
    current_family_digest=_family_structure_assignment_digest([*train_paths,*validation_paths])
    if split.get("family_structure_assignment_sha256") != current_family_digest:
        raise RuntimeError(
            "Resume checkpoint family/structure assignments differ from the current graphs"
        )
    saved_homology = split.get("homology_isolation")
    current_homology = {
        "vhh_full_chain_identity": float(_tep().VHH_IDENTITY_THRESHOLD),
        "cdr_h3_identity": float(_tep().CDR_H3_IDENTITY_THRESHOLD),
        "antigen_identity": float(_tep().ANTIGEN_IDENTITY_THRESHOLD),
        "antigen_min_length_coverage": float(_tep().ANTIGEN_MIN_LENGTH_COVERAGE),
    }
    if saved_homology != current_homology:
        raise RuntimeError(
            f"Resume checkpoint homology protocol mismatch: saved={saved_homology}, "
            f"current={current_homology}"
        )
    current_protocol = graph_protocol(load_graph(train_paths[0]))
    if payload.get("graph_protocol") != current_protocol:
        raise RuntimeError(
            f"Resume checkpoint graph protocol mismatch: saved={payload.get('graph_protocol')}, "
            f"current={current_protocol}"
        )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if payload.get("grad_scaler_state_dict"):
        scaler.load_state_dict(payload["grad_scaler_state_dict"])
    history = [dict(row) for row in payload.get("history", [])]
    early = payload.get("early_stopping", {})
    if history:
        fallback_auc = max(float(row["roc_auc"]) for row in history)
        fallback_best_epoch = int(
            max(history, key=lambda row: float(row["roc_auc"]))["epoch"]
        )
    else:
        fallback_auc = float(payload["validation_metrics"]["roc_auc"])
        fallback_best_epoch = int(payload["epoch"])
    best_auc = float(early.get("best_auc", fallback_auc))
    best_epoch = int(early.get("best_epoch", fallback_best_epoch))
    epochs_without = int(early.get("epochs_without_improvement", 0))
    rng = payload.get("rng_state", {})
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng.get("cuda"):
            current_device = torch.cuda.current_device()
            saved_cuda_states = rng["cuda"]
            state_index = min(current_device, len(saved_cuda_states) - 1)
            torch.cuda.set_rng_state(saved_cuda_states[state_index], current_device)
    start_epoch = int(payload["epoch"]) + 1
    return start_epoch, history, best_auc, best_epoch, epochs_without


def write_summary_json(
    path: Path,
    *,
    total_epochs: int,
    best_payload: Mapping[str, Any],
    best_checkpoint: Path,
    total_seconds: float,
    train_count: int,
    validation_count: int,
    train_positives: int,
    train_negatives: int,
    resumed_from: Optional[Path],
) -> None:
    """Write the required machine-readable final convergence summary."""

    metrics = dict(best_payload["validation_metrics"])
    payload = {
        "status": "complete",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_epochs": total_epochs,
        "best_epoch": int(best_payload["epoch"]),
        "best_validation": {
            "bce_with_logits_loss": float(metrics["loss"]),
            "roc_auc": float(metrics["roc_auc"]),
            "pr_auc": float(metrics["pr_auc"]),
            "best_threshold": float(metrics["threshold"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1_score": float(metrics["f1"]),
            "threshold_0_5": {
                "precision": float(metrics["default_precision"]),
                "recall": float(metrics["default_recall"]),
                "f1_score": float(metrics["default_f1"]),
            },
        },
        "split": {
            "partition_method": "layered_vhh_cdrh3_antigen_family_components_sha256_5fold",
            "partition_seed": None,
            "training_seed": _tep().SEED,
            "train_graphs": train_count,
            "validation_graphs": validation_count,
        },
        "labels": {
            "definition": best_payload["label_definition"],
            "task_scope": "known-pose heavy-atom interface classification from residue-level geometry",
            "recoverable_from_input_edges": False,
            "unknown_interface_prediction_validated": False,
            "validation_scope": "known-pose, layered VHH/CDR-H3/antigen plus family/structure-isolated components",
            "deterministic_baseline": (
                "cross-edge existence cannot reconstruct labels; fixed-KNN cross edges and "
                "heavy-atom cutoff labels are stored as separate graph-protocol fields"
            ),
            "train_positives": train_positives,
            "train_negatives": train_negatives,
        },
        "runtime_seconds_this_invocation": total_seconds,
        "resumed_from": str(resumed_from.resolve()) if resumed_from else None,
        "model_config": dict(best_payload["model_config"]),
        "training_config": dict(best_payload["training_config"]),
        "checkpoint": {
            "path": str(best_checkpoint.resolve()),
            "bytes": best_checkpoint.stat().st_size,
            "sha256": _file_sha256(best_checkpoint),
            "strict_reload_verified": True,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_summary(
    path: Path,
    *,
    total_epochs: int,
    best_payload: Mapping[str, Any],
    best_checkpoint: Path,
    total_seconds: float,
    train_count: int,
    validation_count: int,
    train_positives: int,
    train_negatives: int,
) -> None:
    metrics = best_payload["validation_metrics"]
    lines = [
        "# EGNN 界面打分网络训练摘要",
        "",
        f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 收敛结果",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 实际训练 Epoch | {total_epochs} |",
        f"| 最佳 Epoch | {best_payload['epoch']} |",
        f"| 最佳验证 BCEWithLogitsLoss | {metrics['loss']:.6f} |",
        f"| 最佳验证 ROC-AUC | {metrics['roc_auc']:.6f} |",
        f"| 最佳验证 PR-AUC | {metrics['pr_auc']:.6f} |",
        f"| 最佳 F1 阈值 | {metrics['threshold']:.6f} |",
        f"| Precision（最佳 F1 阈值） | {metrics['precision']:.6f} |",
        f"| Recall（最佳 F1 阈值） | {metrics['recall']:.6f} |",
        f"| F1-score（最佳 F1 阈值） | {metrics['f1']:.6f} |",
        f"| Precision（阈值 0.5） | {metrics['default_precision']:.6f} |",
        f"| Recall（阈值 0.5） | {metrics['default_recall']:.6f} |",
        f"| F1-score（阈值 0.5） | {metrics['default_f1']:.6f} |",
        f"| 训练耗时 | {total_seconds:.1f} s |",
        "",
        "## 数据与监督定义",
        "",
        f"- 分层同源隔离：训练 {train_count}，验证 {validation_count}；VHH≥{_tep().VHH_IDENTITY_THRESHOLD:.2f}、CDR-H3≥{_tep().CDR_H3_IDENTITY_THRESHOLD:.2f}、或抗原≥{_tep().ANTIGEN_IDENTITY_THRESHOLD:.2f}且长度覆盖≥{_tep().ANTIGEN_MIN_LENGTH_COVERAGE:.2f}时并入同一连通分量。",
        "- 分量按SHA-256确定性映射到5个fold，fold 0用于验证；不使用随机90/10切分。",
        f"- 训练节点标签：正例 {train_positives:,}，负例 {train_negatives:,}。",
        f"- 图协议：{json.dumps(best_payload.get('graph_protocol', {}), ensure_ascii=False, sort_keys=True)}",
        "- 界面标签与图边独立构建；固定KNN跨伙伴边不复用heavy-atom标签阈值。",
        "- 因此跨伙伴edge existence不再能确定性重建界面标签；仍需通过独立验证AUC/PR-AUC评估泛化。",
        "",
        "## 权重完整性",
        "",
        f"- 最佳权重：`{best_checkpoint.resolve()}`",
        f"- 文件大小：{best_checkpoint.stat().st_size:,} bytes",
        "- 已重新加载并以 `strict=True` 验证全部参数键和张量形状。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
