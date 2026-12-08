"""Multi-stage trajectory evaluation, JSON/CSV serialization, and CLI for evaluate_complex_metrics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from nanoqc.structure.complex_atoms import PathLike, read_structure_atoms
from nanoqc.structure.side_chain_metrics import compute_bonded_exclusions


# Headline metrics tracked stage-over-stage in evaluate_trajectory's deltas.
_TRAJECTORY_HEADLINE_METRICS: Tuple[str, ...] = (
    "active_sidechain_rmsd_angstrom", "irmsd_angstrom", "fnat", "lrmsd_angstrom",
    "num_severe_clashes", "dockq_receptor_aligned_variant",
)


def _evaluate_complex_metrics_from_atoms(*args, **kwargs):
    from nanoqc.structure.evaluate_complex_metrics import evaluate_complex_metrics_from_atoms
    return evaluate_complex_metrics_from_atoms(*args, **kwargs)


def evaluate_trajectory(
    ref_path: PathLike,
    stage_paths: Mapping[str, PathLike],
    *,
    receptor_chains: Sequence[str],
    ligand_chains: Sequence[str],
    active_residues: Sequence[str] = (),
    fnat_cutoff: float = 5.0,
    interface_cutoff: float = 10.0,
    clash_cutoff: float = 1.5,
    peptide_bond_cutoff: float = 1.9,
    disulfide_cutoff: float = 2.3,
    model_index: int = 0,
) -> Dict[str, Any]:
    """Evaluate every pipeline stage of one complex against the same reference.

    This project's canonical five checkpoints are ``perturbed_input``,
    ``relax_only``, ``discrete_picked``, ``stage1_relaxed`` and
    ``stage2_relaxed`` (see the module docstring), but ``stage_paths`` may
    contain any number of stages under any names; results are reported in
    the order ``stage_paths`` iterates (a plain ``dict`` preserves insertion
    order in Python).

    Args:
        ref_path: Reference structure, shared across every stage.
        stage_paths: Ordered mapping of stage name to that stage's predicted
            structure path.
        receptor_chains, ligand_chains, active_residues, fnat_cutoff,
            interface_cutoff, clash_cutoff, peptide_bond_cutoff,
            disulfide_cutoff, model_index: Forwarded unchanged to
            :func:`evaluate_complex_metrics` for every stage.

    Returns:
        A JSON-serializable dict with:

        * ``"stages"``: a list of per-stage result dicts, each the full
          :func:`evaluate_complex_metrics` output plus ``"stage"`` and
          ``"stage_index"`` (0-based, in iteration order).
        * ``"stage_order"``: the stage names in evaluated order.
        * ``"reference_path"``.

        Every stage dict also carries ``"delta_vs_previous_stage"``: a dict
        of ``{metric_name: current - previous}`` for every metric in
        :data:`_TRAJECTORY_HEADLINE_METRICS` where both this and the
        previous stage have a non-``None`` value (``num_severe_clashes``
        deltas are ``int``, the rest ``float``); a metric missing from
        either stage is simply omitted rather than raising. The first
        stage's ``"delta_vs_previous_stage"`` is always ``{}`` (no previous
        stage to compare against) -- present rather than omitted, so every
        stage dict shares one schema (this matters for
        :func:`append_trajectory_to_csv`, where all stages of one
        trajectory append to the same CSV columns).

    Raises:
        ValueError: If ``stage_paths`` is empty, or (propagated from
            :func:`evaluate_complex_metrics`) on any per-stage evaluation
            failure -- including which stage failed in the exception message.
    """
    if not stage_paths:
        raise ValueError("stage_paths must contain at least one stage")
    stages: List[Dict[str, Any]] = []
    previous: Optional[Dict[str, Any]] = None
    for index, (stage_name, path) in enumerate(stage_paths.items()):
        try:
            from nanoqc.structure.evaluate_complex_metrics import evaluate_complex_metrics
            result = evaluate_complex_metrics(
                ref_path, path,
                receptor_chains=receptor_chains, ligand_chains=ligand_chains,
                active_residues=active_residues, fnat_cutoff=fnat_cutoff,
                interface_cutoff=interface_cutoff, clash_cutoff=clash_cutoff,
                peptide_bond_cutoff=peptide_bond_cutoff, disulfide_cutoff=disulfide_cutoff,
                model_index=model_index,
            )
        except ValueError as exc:
            raise ValueError(f"Trajectory stage {stage_name!r} failed: {exc}") from exc
        result["stage"] = stage_name
        result["stage_index"] = index
        # Always present (empty for the first stage), so every stage dict
        # shares one schema -- e.g. for append_trajectory_to_csv, where all
        # stages of one trajectory must append to the same CSV columns.
        deltas: Dict[str, Any] = {}
        if previous is not None:
            for metric in _TRAJECTORY_HEADLINE_METRICS:
                current_value, previous_value = result.get(metric), previous.get(metric)
                if current_value is None or previous_value is None:
                    continue
                deltas[metric] = current_value - previous_value
        result["delta_vs_previous_stage"] = deltas
        stages.append(result)
        previous = result
    return {
        "stages": stages,
        "stage_order": list(stage_paths.keys()),
        "reference_path": str(ref_path),
    }


# --------------------------------------------------------------------------
# Export: standalone JSON or an appended CSV row
# --------------------------------------------------------------------------

def to_json(result: Mapping[str, Any], path: PathLike, *, indent: int = 2) -> None:
    """Write a result dict (already fully JSON-serializable) to ``path``."""

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=indent, sort_keys=True)
        handle.write("\n")


def flatten_for_csv(result: Mapping[str, Any]) -> Dict[str, Any]:
    """Flatten a result dict into one CSV-ready row.

    Scalar fields (``str``/``int``/``float``/``bool``/``None``) pass through
    unchanged. List/dict-valued fields (``interface_residues``,
    ``severe_clash_pairs``, ``active_sidechain_per_residue``,
    ``alignment_rotation``, ``delta_vs_previous_stage``, ...) are
    JSON-encoded into a single string cell so the row stays one value per
    column; their counts are already available as separate scalar fields
    (``interface_residue_count``, ``num_severe_clashes``, ...) where
    applicable.
    """
    row: Dict[str, Any] = {}
    for key, value in result.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            row[key] = value
        else:
            row[key] = json.dumps(value, sort_keys=True)
    return row


def append_to_csv(result: Mapping[str, Any], path: PathLike) -> None:
    """Append one evaluation's flattened result as a row to ``path``.

    Creates the file with a header on first write. If the file already
    exists, its header's column set is compared against the new row's
    columns; a mismatch raises rather than silently producing a ragged or
    misaligned CSV.

    Raises:
        ValueError: If ``path`` already exists with a different column set.
    """
    row = flatten_for_csv(result)
    csv_path = Path(path)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            existing_header = next(csv.reader(handle), [])
        if existing_header and set(existing_header) != set(row):
            raise ValueError(
                f"CSV schema mismatch appending to {csv_path}: "
                f"existing columns {sorted(existing_header)} != new columns {sorted(row)}"
            )
        fieldnames = existing_header or sorted(row)
    else:
        fieldnames = sorted(row)
    with open(csv_path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def append_trajectory_to_csv(trajectory: Mapping[str, Any], path: PathLike) -> None:
    """Append every stage of one :func:`evaluate_trajectory` result as one CSV row each.

    Each row is that stage's full result dict (including ``"stage"`` and
    ``"stage_index"``), flattened exactly like :func:`flatten_for_csv`; all
    stages of one trajectory share one schema, so a schema mismatch across
    stages -- which should not happen since every stage is produced by the
    same :func:`evaluate_complex_metrics` call shape -- still raises via
    :func:`append_to_csv`.
    """
    for stage_result in trajectory["stages"]:
        append_to_csv(stage_result, path)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _parse_stage_argument(value: str) -> Tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"--stage expects NAME=PATH, got {value!r}")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError(f"--stage expects NAME=PATH, got {value!r}")
    return name, path


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="Reference structure (.cif or .pdb)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pred", help="Single predicted/relaxed structure (.cif or .pdb)")
    mode.add_argument(
        "--stage", action="append", type=_parse_stage_argument, dest="stages",
        metavar="NAME=PATH",
        help="One pipeline stage (repeatable); switches to trajectory mode",
    )
    parser.add_argument("--receptor-chains", required=True, nargs="+", help="Antigen (receptor) chain IDs")
    parser.add_argument("--ligand-chains", required=True, nargs="+", help="Nanobody (ligand) chain IDs")
    parser.add_argument(
        "--active-residues", nargs="*", default=(),
        help='Residue ids ("CHAIN:SEQID[ICODE]") scored for symmetry-corrected '
             "side-chain RMSD and excluded from the alignment fit where on the receptor",
    )
    parser.add_argument("--fnat-cutoff", type=float, default=5.0)
    parser.add_argument("--interface-cutoff", type=float, default=10.0)
    parser.add_argument("--clash-cutoff", type=float, default=1.5)
    parser.add_argument("--peptide-bond-cutoff", type=float, default=1.9)
    parser.add_argument("--disulfide-cutoff", type=float, default=2.3)
    parser.add_argument("--model-index", type=int, default=0)
    parser.add_argument("--json-out", default=None, help="Write the result dict to this JSON path")
    parser.add_argument("--csv-out", default=None, help="Append the flattened result(s) to this CSV path")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Evaluate one complex (or trajectory) from the command line and print/export the result."""

    args = _build_argument_parser().parse_args(argv)
    common = dict(
        receptor_chains=args.receptor_chains,
        ligand_chains=args.ligand_chains,
        active_residues=args.active_residues,
        fnat_cutoff=args.fnat_cutoff,
        interface_cutoff=args.interface_cutoff,
        clash_cutoff=args.clash_cutoff,
        peptide_bond_cutoff=args.peptide_bond_cutoff,
        disulfide_cutoff=args.disulfide_cutoff,
        model_index=args.model_index,
    )
    try:
        if args.stages:
            result: Dict[str, Any] = evaluate_trajectory(args.ref, dict(args.stages), **common)
        else:
            from nanoqc.structure.evaluate_complex_metrics import evaluate_complex_metrics
            result = evaluate_complex_metrics(args.ref, args.pred, **common)
    except (ValueError, OSError) as exc:
        print(f"evaluate_complex_metrics: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.json_out:
        to_json(result, args.json_out)
    if args.csv_out:
        if args.stages:
            append_trajectory_to_csv(result, args.csv_out)
        else:
            append_to_csv(result, args.csv_out)
    return 0
