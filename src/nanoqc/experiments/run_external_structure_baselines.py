#!/usr/bin/env python3
"""External biological baselines for the frozen structural validation queue.

FASPR is treated as a mature side-chain packing baseline, not as a
matched-compute solver baseline. Optional Phenix clashscore supplies a standard
steric-quality metric in addition to the project's internal geometric clash
diagnostic. Missing configured executables fail closed.
"""
from __future__ import annotations
from nanoqc.common.device_errors import raise_if_resource_error

import argparse
import concurrent.futures
import csv
import json
import multiprocessing as mp
import os
import re
import subprocess
from pathlib import Path

import gemmi

from nanoqc.qubo.subgraph_to_qubo import evaluate_atomistic_prediction
from nanoqc.common.repo_io import sha256_file as sha256


FASPR_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})


def _single_model(path: Path) -> gemmi.Structure:
    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError(f"Expected one model: {path}")
    structure.remove_hydrogens()
    return structure


def _residues(structure: gemmi.Structure) -> list[tuple[gemmi.Chain, gemmi.Residue]]:
    return [(chain, residue) for chain in structure[0] for residue in chain]


def write_faspr_input(source: Path, destination: Path) -> list[str]:
    """Write a heavy-atom PDB that FASPR's fixed-column reader cannot misread.

    FASPR reads only ATOM records, a one-character chain ID (column 22), and
    starts a new residue whenever columns 23-27 (number plus insertion code)
    change, without looking at the chain. Author chain names such as ``A-2``
    cannot be written to PDB at all, and IMGT insertion codes or a repeated
    number across a chain boundary could merge residues. The FASPR input
    therefore uses one-character chain IDs in chain order and one global
    consecutive residue number, with every residue an ATOM record. The
    returned list gives the residue order, which is how the output is mapped
    back to the original author identities.
    """
    structure = _single_model(source)
    rows = _residues(structure)
    chains = list(structure[0])
    if len(chains) > len(FASPR_CHAIN_IDS):
        raise ValueError(f"FASPR input supports at most {len(FASPR_CHAIN_IDS)} chains: {source}")
    if len(rows) > 9999:
        raise ValueError(f"FASPR input supports at most 9999 residues: {source}")
    order = []
    number = 0
    for index, chain in enumerate(chains):
        order_chain = chain.name
        chain.name = FASPR_CHAIN_IDS[index]
        for residue in chain:
            if not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                raise ValueError(f"FASPR input contains a non-amino-acid residue "
                                 f"{order_chain}:{residue.seqid} {residue.name}: {source}")
            order.append(f"{order_chain}:{residue.seqid}:{residue.name}")
            number += 1
            residue.seqid = gemmi.SeqId(number, " ")
            residue.het_flag = "A"
    structure.setup_entities()
    text = structure.make_pdb_string(gemmi.PdbWriteOptions(minimal=True))
    destination.write_text("\n".join(line for line in text.splitlines() if line.strip()) + "\n")
    return order


def restrict_sidechain_packing(
    source: Path, packed_pdb: Path, order: list[str], destination: Path,
    active_residues: list[str],
) -> None:
    """Keep FASPR changes only on the declared Active side chains.

    FASPR repacks every eligible residue. The formal comparison optimizes only
    Active side chains, so the prediction is the identical perturbed input
    (heavy atoms, original author chain names and numbering) with only the
    Active side-chain atoms replaced by FASPR's. Backbone atoms, the
    C-terminal OXT that FASPR does not write, and non-Active side chains are
    therefore exactly the input's. A side-chain atom FASPR fails to build for
    an Active residue stays missing and fails the completeness check.
    """
    structure = _single_model(source)
    packed = gemmi.read_structure(str(packed_pdb))
    if len(packed) != 1:
        raise ValueError("FASPR output must have one model")
    rows = _residues(structure)
    packed_rows = [residue for chain in packed[0] for residue in chain]
    if len(rows) != len(order) or len(packed_rows) != len(order):
        raise ValueError(f"FASPR output has {len(packed_rows)} residues; input has {len(order)}")
    active = {str(rid) for rid in active_residues}
    seen = set()
    for (chain, residue), packed_residue, expected in zip(rows, packed_rows, order):
        rid = f"{chain.name}:{residue.seqid}"
        if f"{rid}:{residue.name}" != expected or packed_residue.name != residue.name:
            raise ValueError(f"FASPR output residue order differs from input at {expected}")
        if rid not in active:
            continue
        seen.add(rid)
        for index in reversed(range(len(residue))):
            if residue[index].name.strip() not in BACKBONE_ATOMS:
                del residue[index]
        for atom in packed_residue:
            if atom.name.strip() not in BACKBONE_ATOMS and not atom.element.is_hydrogen:
                residue.add_atom(atom)
    if seen != active:
        raise ValueError(f"Active residues absent from the FASPR input: {sorted(active - seen)}")
    structure.setup_entities()
    structure.make_mmcif_document().write_file(str(destination))


def run_checked(argv: list[str], *, timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    result=subprocess.run(argv,capture_output=True,text=True,timeout=timeout)
    if result.returncode!=0:
        raise RuntimeError(
            f"External command failed ({result.returncode}): {' '.join(argv)}\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


def phenix_clashscore(executable: Path, structure: Path, *, timeout: int = 1800) -> float:
    result=run_checked([str(executable),str(structure)], timeout=timeout)
    text=result.stdout+"\n"+result.stderr
    patterns=[
        r"clashscore\s*=\s*([0-9]+(?:\.[0-9]+)?)",
        r"clashscore\s*:\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    for pattern in patterns:
        match=re.search(pattern,text,re.IGNORECASE)
        if match:
            return float(match.group(1))
    raise ValueError("Could not parse Phenix clashscore output")


def evaluated_row(
    *, target: str, seed: str, method: str, reference: Path, prediction: Path,
    active: list[str], alignment: list[str], partners: list[str],
    phenix_executable: Path | None, timeout_seconds: int = 1800,
) -> dict:
    metrics=evaluate_atomistic_prediction(
        reference,prediction,
        active_residues=active,
        alignment_residues=alignment,
        partner_residues=partners,
    )
    row=dict(
        target=target,seed=seed,method=method,
        final_rmsd=metrics["sidechain_rmsd_angstrom"],
        chi1_recovery=metrics["chi1_recovery_rate"],
        all_chi_recovery=metrics.get("all_chi_recovery_rate"),
        chi_recovery_rates=json.dumps(metrics.get("chi_recovery_rates",{}),sort_keys=True),
        contact_f1=metrics.get("contact_f1"),
        fnat=metrics["fnat"],irmsd=metrics.get("irmsd"),lrmsd=metrics.get("lrmsd"),
        num_severe_clashes=metrics["num_severe_clashes"],
        prediction_sha256=sha256(prediction),
    )
    if phenix_executable is not None:
        row["molprobity_clashscore"]=phenix_clashscore(phenix_executable,prediction,timeout=timeout_seconds)
        row["phenix_executable_sha256"]=sha256(phenix_executable)
    return row


def _relax_active_only_cif(
    source_cif: Path,
    destination_cif: Path,
    active_residues: list[str],
    *,
    relax_iterations: int = 1000,
    force_field: str = "amber14_a50",
    solvent_model: str = "vacuum",
    seed: int = 42,
) -> dict:
    """Relax only ``active_residues`` side-chain atoms using the identical OpenMM L-BFGS protocol."""
    from nanoqc.qubo.allatom_qubo import AllAtomInterfaceQUBOBuilder
    builder = AllAtomInterfaceQUBOBuilder(
        source_cif,
        active_residues,
        seed=seed,
        candidate_relax_iterations=0,
        build_candidates=False,
        solvent_model=solvent_model,
        force_field=force_field,
    )
    return builder.relax_positions(
        builder.base_positions, destination_cif, minimize_iterations=relax_iterations
    )


def _run_pyrosetta_active_only(
    source_cif: Path,
    destination_cif: Path,
    active_residues: list[str],
    *,
    seed: int = 42,
) -> None:
    """Repack ONLY ``active_residues`` using PyRosetta PackRotamersMover (PreventRepacking elsewhere)."""
    import pyrosetta
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import (
        OperateOnResidueSubset,
        PreventRepackingRLT,
        RestrictToRepackingRLT,
    )
    from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
    from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover

    if not pyrosetta.rosetta.basic.was_init_called():
        pyrosetta.init(
            f"-mute all -constant_seed -jran {int(seed)} -ignore_zero_occupancy false"
        )
    else:
        pyrosetta.rosetta.numeric.random.rg().set_seed("mt19937", int(seed))
    # Write clean PDB with consecutive numbering for PyRosetta, mirroring FASPR order mapping
    tmp_pdb = destination_cif.with_suffix(".rosetta_in.pdb")
    packed_pdb = destination_cif.with_suffix(".rosetta_out.pdb")
    try:
        order = write_faspr_input(source_cif, tmp_pdb)
        pose = pyrosetta.pose_from_pdb(str(tmp_pdb))
        active_set = {str(r) for r in active_residues}
        active_pose_idx = [
            str(idx) for idx, label in enumerate(order, start=1)
            if ":".join(label.split(":")[:2]) in active_set
        ]
        if len(active_pose_idx) != len(active_set):
            raise ValueError(f"PyRosetta active mapping mismatch: {len(active_pose_idx)} vs {len(active_set)}")
        selector = ResidueIndexSelector(",".join(active_pose_idx))
        tf = TaskFactory()
        tf.push_back(OperateOnResidueSubset(RestrictToRepackingRLT(), selector, False))
        tf.push_back(OperateOnResidueSubset(PreventRepackingRLT(), selector, True))
        sfxn = pyrosetta.get_fa_scorefxn()
        mover = PackRotamersMover(sfxn)
        mover.task_factory(tf)
        mover.apply(pose)
        pose.dump_pdb(str(packed_pdb))
        restrict_sidechain_packing(source_cif, packed_pdb, order, destination_cif, active_residues)
    finally:
        for tmp in (tmp_pdb, packed_pdb):
            tmp.unlink(missing_ok=True)


def _external_case_worker(task: tuple) -> tuple[list[dict], list[dict]]:
    (
        target, seed, perturbed_str, native_str, active, alignment, partners,
        faspr_str, phenix_str, out_case_str, timeout_seconds,
        relax_faspr, relax_iterations, force_field, include_pyrosetta,
    ) = task
    perturbed = Path(perturbed_str)
    native = Path(native_str)
    faspr = Path(faspr_str)
    phenix = Path(phenix_str) if phenix_str else None
    out_case = Path(out_case_str)
    out_case.mkdir(parents=True, exist_ok=True)
    seed_dir = perturbed.parent
    local_rows: list[dict] = []
    local_failures: list[dict] = []
    active_only_prediction = out_case / "faspr_active_only.cif"
    pyro_cif = out_case / "pyrosetta_active_only.cif"
    try:
        input_pdb = out_case / "faspr_input.pdb"
        prediction_pdb = out_case / "faspr_prediction.pdb"
        order = write_faspr_input(perturbed, input_pdb)
        run_checked(
            [str(faspr), "-i", str(input_pdb), "-o", str(prediction_pdb)],
            timeout=timeout_seconds,
        )
        if not prediction_pdb.is_file() or prediction_pdb.stat().st_size == 0:
            raise RuntimeError("FASPR did not produce a nonempty prediction")
        restrict_sidechain_packing(
            perturbed, prediction_pdb, order, active_only_prediction, active
        )
        row = evaluated_row(
            target=target, seed=seed, method="faspr_active_only",
            reference=native, prediction=active_only_prediction,
            active=active, alignment=alignment, partners=partners,
            phenix_executable=phenix, timeout_seconds=timeout_seconds,
        )
        row["faspr_executable_sha256"] = sha256(faspr)
        row["packing_scope"] = "active_sidechains_only_unrelaxed"
        local_rows.append(row)
    except Exception as exc:
        raise_if_resource_error(exc, stage_hint="faspr_raw",
            record_path=out_case.parent.parent / "device_resource_failure.json")
        local_failures.append(dict(target=target, seed=seed, stage="faspr_raw", error=f"{type(exc).__name__}: {exc}"))

    if relax_faspr:
        try:
            faspr_relaxed = out_case / "faspr_active_only_relaxed.cif"
            _relax_active_only_cif(
                active_only_prediction, faspr_relaxed, active,
                relax_iterations=relax_iterations, force_field=force_field, seed=int(seed),
            )
            rrow = evaluated_row(
                target=target, seed=seed, method="faspr_active_only_relaxed",
                reference=native, prediction=faspr_relaxed,
                active=active, alignment=alignment, partners=partners,
                phenix_executable=phenix, timeout_seconds=timeout_seconds,
            )
            rrow["faspr_executable_sha256"] = sha256(faspr)
            rrow["packing_scope"] = f"active_sidechains_only_relaxed_{force_field}"
            local_rows.append(rrow)
        except Exception as exc:
            raise_if_resource_error(exc, stage_hint="faspr_relaxed",
                record_path=out_case.parent.parent / "device_resource_failure.json")
            local_failures.append(dict(target=target, seed=seed, stage="faspr_relaxed", error=f"{type(exc).__name__}: {exc}"))

    if include_pyrosetta:
        try:
            _run_pyrosetta_active_only(perturbed, pyro_cif, active, seed=int(seed))
            prow = evaluated_row(
                target=target, seed=seed, method="pyrosetta_active_only",
                reference=native, prediction=pyro_cif,
                active=active, alignment=alignment, partners=partners,
                phenix_executable=phenix, timeout_seconds=timeout_seconds,
            )
            prow["packing_scope"] = "active_sidechains_only_pyrosetta_unrelaxed"
            local_rows.append(prow)
        except Exception as exc:
            raise_if_resource_error(exc, stage_hint="pyrosetta_raw",
                record_path=out_case.parent.parent / "device_resource_failure.json")
            local_failures.append(dict(target=target, seed=seed, stage="pyrosetta_raw", error=f"{type(exc).__name__}: {exc}"))
        if relax_faspr:
            try:
                pyro_relaxed = out_case / "pyrosetta_active_only_relaxed.cif"
                _relax_active_only_cif(
                    pyro_cif, pyro_relaxed, active,
                    relax_iterations=relax_iterations, force_field=force_field, seed=int(seed),
                )
                prrow = evaluated_row(
                    target=target, seed=seed, method="pyrosetta_active_only_relaxed",
                    reference=native, prediction=pyro_relaxed,
                    active=active, alignment=alignment, partners=partners,
                    phenix_executable=phenix, timeout_seconds=timeout_seconds,
                )
                prrow["packing_scope"] = f"active_sidechains_only_pyrosetta_relaxed_{force_field}"
                local_rows.append(prrow)
            except Exception as exc:
                raise_if_resource_error(exc, stage_hint="pyrosetta_relaxed",
                    record_path=out_case.parent.parent / "device_resource_failure.json")
                local_failures.append(dict(target=target, seed=seed, stage="pyrosetta_relaxed", error=f"{type(exc).__name__}: {exc}"))

    experiment_dir = seed_dir / "experiment"
    for internal_method in ("qaoa", "sa", "uniform", "greedy"):
        try:
            internal = experiment_dir / f"{internal_method}_relaxed.cif"
            if not internal.is_file():
                raise RuntimeError(
                    f"Missing final relaxed structure for {internal_method}: {internal}"
                )
            local_rows.append(evaluated_row(
                target=target, seed=seed, method=internal_method,
                reference=native, prediction=internal,
                active=active, alignment=alignment, partners=partners,
                phenix_executable=phenix, timeout_seconds=timeout_seconds,
            ))
        except Exception as exc:
            raise_if_resource_error(exc, stage_hint=internal_method,
                record_path=out_case.parent.parent / "device_resource_failure.json")
            local_failures.append(dict(target=target, seed=seed, stage=internal_method, error=f"{type(exc).__name__}: {exc}"))
    return local_rows, local_failures


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir",type=Path,required=True)
    parser.add_argument("--faspr",type=Path,required=True)
    parser.add_argument("--phenix-clashscore",type=Path)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--timeout-seconds",type=int,default=1800)
    parser.add_argument("--expected-seeds",type=int,nargs="+",required=True,
        help="Frozen structural-recovery seeds; every target must have every seed.")
    parser.add_argument("--workers",type=int,default=min(64,max(1,(os.cpu_count() or 8)-8)))
    parser.add_argument("--relax-faspr",dest="relax_faspr",action="store_true",default=None)
    parser.add_argument("--no-relax-faspr",dest="relax_faspr",action="store_false")
    parser.add_argument("--relax-iterations",type=int,default=1000)
    parser.add_argument("--structure-force-field",type=str,default="amber14_a50")
    parser.add_argument("--include-pyrosetta",action="store_true",default=None)
    parser.add_argument("--no-pyrosetta",dest="include_pyrosetta",action="store_false")
    args=parser.parse_args()
    if not args.faspr.is_file():
        parser.error(f"FASPR executable not found: {args.faspr}")
    if not (args.faspr.parent/"dun2010bbdep.bin").is_file():
        parser.error(f"FASPR rotamer library not found beside executable: {args.faspr.parent/'dun2010bbdep.bin'}")
    if args.phenix_clashscore is not None and not args.phenix_clashscore.is_file():
        parser.error(f"Phenix clashscore executable not found: {args.phenix_clashscore}")
    if args.timeout_seconds<=0 or args.workers<1:
        parser.error("--timeout-seconds and --workers must be positive")
    if len(args.expected_seeds)!=len(set(args.expected_seeds)) or any(seed<0 for seed in args.expected_seeds):
        parser.error("--expected-seeds must be unique nonnegative integers")
    if args.relax_faspr is None:
        try:
            __import__("openmm")
            args.relax_faspr = True
        except ImportError:
            args.relax_faspr = False
    if args.include_pyrosetta is None:
        try:
            __import__("pyrosetta")
            args.include_pyrosetta = True
        except ImportError:
            args.include_pyrosetta = False

    prepared=args.validation_dir/"prepared"
    results_root=args.validation_dir/"results"
    manifests=sorted(prepared.glob("*/recovery_manifest.json"))
    if not manifests:
        raise ValueError("No frozen recovery manifests found")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rows=[];failures=[];tasks=[]
    for manifest_path in manifests:
        case=json.loads(manifest_path.read_text(encoding="utf-8"))
        target=str(case.get("target") or manifest_path.parent.name).lower()
        native=Path(case["native_structure"])
        if not native.is_absolute():
            native=(manifest_path.parent/native).resolve()
        active=case["active_residues"]
        alignment=case["alignment_residues"]
        partners=case["partner_residues"]
        expected_seed_names=[str(seed) for seed in args.expected_seeds]
        available={
            path.name.removeprefix("seed_"):path
            for path in (results_root/target).glob("seed_*") if path.is_dir()
        }
        missing_seed_dirs=[seed for seed in expected_seed_names if seed not in available]
        if missing_seed_dirs:
            failures.append(dict(
                target=target,seed=",".join(missing_seed_dirs),
                error=f"Missing structural recovery seed directories: {missing_seed_dirs}",
            ))
        for seed in expected_seed_names:
            if seed not in available:
                continue
            seed_dir=available[seed]
            perturbed=seed_dir/"perturbed_input.cif"
            if not perturbed.is_file():
                failures.append(dict(
                    target=target,seed=seed,error=f"Missing perturbed input: {perturbed}"
                ))
                continue
            out_case=args.out_dir/target/f"seed_{seed}"
            tasks.append((
                target, seed, str(perturbed), str(native), active, alignment, partners,
                str(args.faspr), (None if args.phenix_clashscore is None else str(args.phenix_clashscore)),
                str(out_case), args.timeout_seconds,
                bool(args.relax_faspr), int(args.relax_iterations), args.structure_force_field,
                bool(args.include_pyrosetta),
            ))
    if args.workers > 1 and len(tasks) > 1:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = "1"
        os.environ["QP_OPENMM_PLATFORM"] = "CPU"
        os.environ["OPENMM_CPU_THREADS"] = "1"
        os.environ.pop("QP_OPENMM_DEVICE", None)
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
            for k, (local_rows, local_failures) in enumerate(pool.map(_external_case_worker, tasks), 1):
                rows.extend(local_rows); failures.extend(local_failures)
                if k % 20 == 0 or k == len(tasks):
                    print(f"[external_baselines] {k}/{len(tasks)} rows={len(rows)} failures={len(failures)}", flush=True)
    else:
        for k, task in enumerate(tasks, 1):
            local_rows, local_failures = _external_case_worker(task)
            rows.extend(local_rows); failures.extend(local_failures)
            print(f"[{k}/{len(tasks)}] {task[0]}/seed_{task[1]} rows={len(rows)} failures={len(failures)}", flush=True)

    if not rows:
        raise RuntimeError(f"No external baseline completed; failures={failures[:5]}")
    fields=sorted({key for row in rows for key in row})
    with (args.out_dir/"external_baseline_metrics.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    provenance=dict(
        scope="frozen validation structural-quality benchmark: Active-only FASPR (raw+relaxed), PyRosetta Active-only, plus common evaluation/clashscore for internal methods",
        faspr=str(args.faspr),faspr_sha256=sha256(args.faspr),
        phenix_clashscore=(None if args.phenix_clashscore is None else str(args.phenix_clashscore)),
        relax_faspr=bool(args.relax_faspr),
        include_pyrosetta=bool(args.include_pyrosetta),
        failures=failures,rows=len(rows),targets=len({r["target"] for r in rows}),
        expected_seeds=[int(v) for v in args.expected_seeds],
        closed=(len(failures) == 0),
        packing_scope="active_sidechains_only; backbone and non-Active sidechains restored from perturbed input before scoring",
    )
    (args.out_dir/"run_summary.json").write_text(
        json.dumps(provenance,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return 1 if failures else 0


if __name__=="__main__":
    raise SystemExit(main())
