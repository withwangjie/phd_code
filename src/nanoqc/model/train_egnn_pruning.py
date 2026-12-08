"""Supervised training for the EGNN residue-interface pruning scorer.

Labels are stored during graph construction from a versioned inter-partner
heavy-atom cutoff recorded in each graph. Cross-partner graph connectivity is
fixed-KNN rather than contact-threshold connectivity, so edge existence does
not reconstruct the target rule. Training and validation are separated by
joint connected components using the configured bilateral full-chain VHH /
antigen identity threshold.

Linux dual-T4 launch example::

    torchrun --standalone --nproc_per_node=2 train_egnn_pruning.py \
        --device cuda --num-workers 8 --threads 8

Each rank preloads all graphs once into host RAM. Rank-local
``DistributedSampler`` instances partition training batches, while rank 0 owns
validation, early stopping, history, and checkpoint writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.model.train_egnn_pruning", sys.modules[__name__])
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch_geometric.data import Data
from torch.utils.data.distributed import DistributedSampler

from nanoqc.model.model_egnn_pruning import EGNNInterfaceScorer
from nanoqc.common.repo_io import sha256_file as _file_sha256
from nanoqc.data.safe_graph_load import load_checkpoint_safe, load_graph
from nanoqc.data.sequence_identity import partner_orientations

# Names from the split-out modules that this module or its callers use.
from nanoqc.model.egnn_metrics import (  # noqa: E402,F401
    BinaryMetrics,
    fit_geometry_logistic_baseline,
    count_training_labels,
)
from nanoqc.model.egnn_graph_data import (  # noqa: E402,F401
    InterfaceGraphDataset,
    graph_protocol,
    preload_graphs,
    seed_everything,
    _make_loader,
)
from nanoqc.model.egnn_training_loop import (  # noqa: E402,F401
    train_one_epoch,
    validate,
    _initialize_distributed,
    _broadcast_metrics,
    _atomic_torch_save,
    _write_history,
    verify_checkpoint,
)
from nanoqc.model.egnn_split_records import (  # noqa: E402,F401
    _sequence_identity,
    _side_identity,
    _split_records,
    _family_structure_assignment_digest,
    _paths_digest,
)


SEED = 4050350448


VHH_IDENTITY_THRESHOLD = 0.80
CDR_H3_IDENTITY_THRESHOLD = 0.50
ANTIGEN_IDENTITY_THRESHOLD = 0.30
ANTIGEN_MIN_LENGTH_COVERAGE = 0.70


SPLIT_FOLDS = 5
VALIDATION_FOLD = 0
# A component holding more than one fold's share of the pool cannot be held
# out without becoming most of that fold; it always trains (A11). The floor
# keeps small pools on the plain hash.
PIN_MIN_COMPONENT = 50

from nanoqc.model.egnn_checkpoint_io import (  # noqa: E402,F401
    _components_from_records,
    layered_components,
    component_fold,
    pinned_to_training,
    assigned_fold,
    split_paths,
    run_split_identity,
    _checkpoint_payload,
    restore_training_state,
    write_summary_json,
    write_summary,
)

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("./dataset_clean/graphs/train"))
    parser.add_argument(
        "--expected-graphs",
        type=int,
        default=6904,
        help="Fail fast unless this many graph files are present.",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("./checkpoints"))
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--coord-scale", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--geometry-baseline-contact-cutoff", type=float, default=8.0)
    parser.add_argument("--geometry-baseline-proximity-scale", type=float, default=6.0)
    parser.add_argument("--vhh-identity-threshold", type=float, default=VHH_IDENTITY_THRESHOLD)
    parser.add_argument("--cdr-h3-identity-threshold", type=float, default=CDR_H3_IDENTITY_THRESHOLD)
    parser.add_argument("--antigen-identity-threshold", type=float, default=ANTIGEN_IDENTITY_THRESHOLD)
    parser.add_argument("--antigen-min-length-coverage", type=float, default=ANTIGEN_MIN_LENGTH_COVERAGE)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable CUDA float16 autocast and GradScaler (default: disabled; the formal "
             "protocol trains in FP32, PROTOCOL_AMENDMENTS.md A20).",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help="Resume from CHECKPOINT, or from checkpoints/last_egnn_pruning.pt when omitted.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Overrides the module-level SEED constant (default: the project's master seed, "
             "4050350448) for weight init, loader shuffling and DDP-rank seed offsets; pass an "
             "independently-derived train-stream seed here rather than reusing the bare master seed.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    global SEED, VHH_IDENTITY_THRESHOLD, CDR_H3_IDENTITY_THRESHOLD
    global ANTIGEN_IDENTITY_THRESHOLD, ANTIGEN_MIN_LENGTH_COVERAGE
    SEED = args.seed
    thresholds = (
        args.vhh_identity_threshold, args.cdr_h3_identity_threshold,
        args.antigen_identity_threshold, args.antigen_min_length_coverage,
    )
    if any(not 0.0 < value <= 1.0 for value in thresholds):
        raise ValueError("homology thresholds/coverage must lie in (0,1]")
    VHH_IDENTITY_THRESHOLD = float(args.vhh_identity_threshold)
    CDR_H3_IDENTITY_THRESHOLD = float(args.cdr_h3_identity_threshold)
    ANTIGEN_IDENTITY_THRESHOLD = float(args.antigen_identity_threshold)
    ANTIGEN_MIN_LENGTH_COVERAGE = float(args.antigen_min_length_coverage)  # Every existing seed_everything(SEED + rank) / training_summary.json
                       # "seed": SEED usage below transparently picks up the CLI override.
    if args.max_epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        raise ValueError("max-epochs, patience, and batch-size must be positive")
    if args.hidden_dim <= 0 or args.num_layers <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("hidden-dim, num-layers and learning-rate must be positive")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError("dropout must be in [0,1)")
    if not math.isfinite(args.coord_scale) or args.coord_scale <= 0:
        raise ValueError("coord-scale must be positive finite")
    if (not math.isfinite(args.geometry_baseline_contact_cutoff)
            or args.geometry_baseline_contact_cutoff <= 0
            or not math.isfinite(args.geometry_baseline_proximity_scale)
            or args.geometry_baseline_proximity_scale <= 0):
        raise ValueError("Geometry baseline distance parameters must be positive finite")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight-decay must be finite and nonnegative")
    if not math.isfinite(args.gradient_clip) or args.gradient_clip <= 0:
        raise ValueError("gradient-clip must be positive and finite")
    if args.num_workers < 0 or args.threads <= 0:
        raise ValueError("num-workers must be nonnegative and threads must be positive")
    rank, local_rank, world_size, device = _initialize_distributed(args.device)
    is_main_process = rank == 0
    paths = sorted(args.data_dir.glob("*.pt"), key=lambda path: path.name.lower())
    if args.expected_graphs <= 0:
        raise ValueError("--expected-graphs must be positive")
    if len(paths) != args.expected_graphs:
        raise RuntimeError(
            f"Expected {args.expected_graphs} training graphs, found {len(paths)}"
        )
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")
    seed_everything(SEED + rank)
    train_paths, validation_paths = split_paths(paths, SEED)
    if is_main_process:
        print(
            f"Graph split: train={len(train_paths)}, validation={len(validation_paths)}, "
            f"seed={SEED}, world_size={world_size}, device={device}, "
            f"threads/rank={torch.get_num_threads()}, workers/rank={args.num_workers}"
        )

    # Every rank owns a complete RAM-resident list. Linux fork/CoW keeps the
    # immutable graph tensors largely shared; all epochs after this point are
    # free of filesystem reads. A barrier prevents rank 0 from entering
    # validation while a peer is still loading.
    data_list: List[Data] = preload_graphs(paths, show_progress=is_main_process)
    if dist.is_initialized():
        dist.barrier()
    path_to_index = {path: index for index, path in enumerate(paths)}
    train_data = [data_list[path_to_index[path]] for path in train_paths]
    validation_data = [data_list[path_to_index[path]] for path in validation_paths]
    geometry_baseline = None
    if is_main_process:
        geometry_baseline = fit_geometry_logistic_baseline(
            train_data, validation_data,
            contact_cutoff=args.geometry_baseline_contact_cutoff,
            proximity_scale=args.geometry_baseline_proximity_scale,
        )
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (args.checkpoint_dir/"geometry_baseline.json").write_text(
            json.dumps(geometry_baseline,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
        )
    if is_main_process:
        print(f"RAM preload complete: {len(data_list):,} graphs on rank {rank}")

    if is_main_process:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()
    best_path = args.checkpoint_dir / "best_egnn_pruning.pt"
    last_path = args.checkpoint_dir / "last_egnn_pruning.pt"
    history_path = args.checkpoint_dir / "egnn_training_history.csv"
    summary_path = args.checkpoint_dir / "egnn_training_summary.md"
    summary_json_path = args.checkpoint_dir / "training_summary.json"

    label_counts = torch.zeros(2, dtype=torch.long, device=device)
    if is_main_process:
        positive, negative = count_training_labels(train_data)
        label_counts[:] = torch.tensor([positive, negative], device=device)
    if dist.is_initialized():
        dist.broadcast(label_counts, src=0)
    train_positives, train_negatives = (int(value) for value in label_counts.tolist())
    pos_weight_value = train_negatives / train_positives
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    if is_main_process:
        print(
            f"Training labels: positive={train_positives:,}, negative={train_negatives:,}, "
            f"BCE pos_weight={pos_weight_value:.4f}"
        )

    model_config = {
        "input_dim": 21,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "edge_attr_dim": 0,
        "dropout": args.dropout,
        "coord_scale": args.coord_scale,
    }
    training_config = {
        "seed": SEED,
        "split": (
            f"layered VHH/CDR-H3/antigen/family connected components "
            f"(VHH {VHH_IDENTITY_THRESHOLD:.2f}, CDR-H3 {CDR_H3_IDENTITY_THRESHOLD:.2f}, "
            f"antigen {ANTIGEN_IDENTITY_THRESHOLD:.2f} with coverage {ANTIGEN_MIN_LENGTH_COVERAGE:.2f}); "
            "validation fold 0; no random 90/10"
        ),
        "homology_isolation": {
            "vhh_full_chain_identity": float(VHH_IDENTITY_THRESHOLD),
            "cdr_h3_identity": float(CDR_H3_IDENTITY_THRESHOLD),
            "antigen_identity": float(ANTIGEN_IDENTITY_THRESHOLD),
            "antigen_min_length_coverage": float(ANTIGEN_MIN_LENGTH_COVERAGE),
        },
        "graph_protocol": graph_protocol(train_data[0]),
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gradient_clip": args.gradient_clip,
        "device": str(device),
        "distributed": world_size > 1,
        "world_size": world_size,
        "local_rank": local_rank,
        "in_memory": True,
        "threads": args.threads,
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory,
        "amp_requested": args.amp,
        "amp_enabled": bool(args.amp and device.type == "cuda"),
        "pos_weight": pos_weight_value,
        "geometry_baseline_contact_cutoff": args.geometry_baseline_contact_cutoff,
        "geometry_baseline_proximity_scale": args.geometry_baseline_proximity_scale,
    }
    base_model = EGNNInterfaceScorer(**model_config).to(device)
    optimizer = AdamW(
        base_model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    effective_pin_memory = bool(args.pin_memory and device.type == "cuda")
    if is_main_process:
        print(
            f"AMP enabled={amp_enabled}; pin_memory={effective_pin_memory}; "
            f"persistent_workers={args.num_workers > 0}"
        )

    history: List[Dict[str, Any]] = []
    best_auc = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    start_epoch = 1
    resume_path: Optional[Path] = None
    if args.resume is not None:
        resume_path = last_path if args.resume == "auto" else Path(args.resume)
        (
            start_epoch,
            history,
            best_auc,
            best_epoch,
            epochs_without_improvement,
        ) = restore_training_state(
            resume_path,
            model=base_model,
            optimizer=optimizer,
            scaler=scaler,
            model_config=model_config,
            train_paths=train_paths,
            validation_paths=validation_paths,
        )
        if is_main_process:
            print(
                f"Resumed from {resume_path.resolve()}: next_epoch={start_epoch}, "
                f"best_epoch={best_epoch}, best_ROC_AUC={best_auc:.6f}, "
                f"patience={epochs_without_improvement}/{args.patience}"
            )
    model: torch.nn.Module = base_model
    if dist.is_initialized():
        model = DDP(
            base_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
    train_dataset = InterfaceGraphDataset(train_data)
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=SEED,
            drop_last=False,
        )
        if world_size > 1
        else None
    )
    train_loader = _make_loader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        seed=SEED,
        num_workers=args.num_workers,
        pin_memory=effective_pin_memory,
        sampler=train_sampler,
    )
    validation_loader = (
        _make_loader(
            validation_data,
            batch_size=args.batch_size,
            shuffle=False,
            seed=SEED,
            num_workers=args.num_workers,
            pin_memory=effective_pin_memory,
        )
        if is_main_process
        else None
    )
    training_start = time.perf_counter()
    # Fixed for the whole run: computed once instead of re-reading every graph
    # from disk in each epoch's checkpoint payload (A37).
    split_identity = run_split_identity(train_paths, validation_paths) if is_main_process else None

    for epoch in range(start_epoch, args.max_epochs + 1):
        epoch_start = time.perf_counter()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device=device,
            pos_weight=pos_weight,
            gradient_clip=args.gradient_clip,
            epoch=epoch,
            amp_enabled=amp_enabled,
            pin_memory=effective_pin_memory,
            is_main_process=is_main_process,
        )
        metrics: Optional[BinaryMetrics] = None
        if is_main_process:
            if validation_loader is None:
                raise RuntimeError("Rank 0 validation loader is missing")
            metrics = validate(
                base_model,
                validation_loader,
                device=device,
                pos_weight=pos_weight,
                epoch=epoch,
                amp_enabled=amp_enabled,
                pin_memory=effective_pin_memory,
            )
        metrics = _broadcast_metrics(metrics, rank=rank, device=device)
        improved = math.isfinite(metrics.roc_auc) and metrics.roc_auc > best_auc + 1e-6
        if improved:
            best_auc = metrics.roc_auc
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics.loss,
            "roc_auc": metrics.roc_auc,
            "pr_auc": metrics.pr_auc,
            "best_f1_threshold": metrics.threshold,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "default_precision": metrics.default_precision,
            "default_recall": metrics.default_recall,
            "default_f1": metrics.default_f1,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "is_best": int(improved),
        }
        if is_main_process:
            history.append(row)
            payload = _checkpoint_payload(
                model=base_model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                metrics=metrics,
                train_loss=train_loss,
                model_config=model_config,
                training_config=training_config,
                train_paths=train_paths,
                validation_paths=validation_paths,
                history=history,
                best_auc=best_auc,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                train_positives=train_positives,
                train_negatives=train_negatives,
                split_identity=split_identity,
            )
            _atomic_torch_save(payload, last_path)
            if improved:
                _atomic_torch_save(payload, best_path)
            _write_history(history, history_path)
            print(
                f"Epoch {epoch:03d}: train_loss={train_loss:.6f} "
                f"val_loss={metrics.loss:.6f} ROC-AUC={metrics.roc_auc:.6f} "
                f"PR-AUC={metrics.pr_auc:.6f} F1={metrics.f1:.6f} "
                f"threshold={metrics.threshold:.6f} best_epoch={best_epoch} "
                f"patience={epochs_without_improvement}/{args.patience}"
            )
        if epochs_without_improvement >= args.patience:
            if is_main_process:
                print(f"Early stopping after epoch {epoch}; best epoch was {best_epoch}.")
            break

    total_seconds = time.perf_counter() - training_start
    if dist.is_initialized():
        dist.barrier()
    if not is_main_process:
        dist.destroy_process_group()
        return 0
    best_payload = verify_checkpoint(best_path, device)
    write_summary(
        summary_path,
        total_epochs=len(history),
        best_payload=best_payload,
        best_checkpoint=best_path,
        total_seconds=total_seconds,
        train_count=len(train_paths),
        validation_count=len(validation_paths),
        train_positives=train_positives,
        train_negatives=train_negatives,
    )
    write_summary_json(
        summary_json_path,
        total_epochs=len(history),
        best_payload=best_payload,
        best_checkpoint=best_path,
        total_seconds=total_seconds,
        train_count=len(train_paths),
        validation_count=len(validation_paths),
        train_positives=train_positives,
        train_negatives=train_negatives,
        resumed_from=resume_path,
    )
    best_metrics = best_payload["validation_metrics"]
    print("Training complete")
    print(f"Total epochs: {len(history)}")
    print(f"Best epoch: {best_payload['epoch']}")
    print(f"Best validation ROC-AUC: {best_metrics['roc_auc']:.6f}")
    print(f"Best validation PR-AUC: {best_metrics['pr_auc']:.6f}")
    print(
        f"Best-F1 threshold metrics: threshold={best_metrics['threshold']:.6f}, "
        f"precision={best_metrics['precision']:.6f}, "
        f"recall={best_metrics['recall']:.6f}, F1={best_metrics['f1']:.6f}"
    )
    print(
        f"Checkpoint verified: {best_path.resolve()} "
        f"({best_path.stat().st_size:,} bytes)"
    )
    print(f"Summary: {summary_path.resolve()}")
    print(f"JSON summary: {summary_json_path.resolve()}")
    baseline_path=args.checkpoint_dir/"geometry_baseline.json"
    if baseline_path.is_file():
        baseline=json.loads(baseline_path.read_text(encoding="utf-8"))
        print(f"Geometry baseline validation ROC-AUC: {baseline['validation_roc_auc']:.6f}")
        print(f"Geometry baseline validation PR-AUC: {baseline['validation_pr_auc']:.6f}")
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
