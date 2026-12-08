"""All-atom modes: ``--structure-evaluation``, ``--allatom-experiment`` and
``--recovery-benchmark`` (retrospective side-chain recovery).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
import traceback
import json
from filelock import FileLock
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
from tqdm.auto import tqdm
from nanoqc.solvers.qaoa_interface_sampler import XYMixerQAOASampler
from nanoqc.common.repo_io import sha256_file as _ablation_digest, atomic_write_json_fsync as _ablation_atomic_json, repo_path
from nanoqc.experiments.benchmark_common import SHARED_HELPER_MODULES
from nanoqc.common.device_errors import raise_if_resource_error
from nanoqc.common.seed_streams import derive_child_seed
from nanoqc.experiments.research_ablation import _ablation_classical_counts, _ablation_summarize
from nanoqc.qubo.allatom_qubo import DEFAULT_STRUCTURE_FORCE_FIELD, STRUCTURE_FORCE_FIELDS
from nanoqc.structure.physical_quality import (
    DEFAULT_MAX_PERTURBATION_ATTEMPTS,
    StructureQualityError,
    generated_input_geometry_audit,
)


def _qualified_perturbation(generator, seed: int, mode: str, minimum: float,
                            maximum: float, max_attempts: int, *, heavy_floor_angstrom: float):
    """Take the first geometry-valid draw without inspecting energy or reference."""
    if max_attempts < 1 or mode not in ("multi_chi", "chi1"):
        raise ValueError("Invalid generated-input perturbation protocol")
    attempts = []
    for index in range(max_attempts):
        draw_seed = seed if index == 0 else derive_child_seed(
            seed, "generated_input_geometry", str(index))
        if mode == "multi_chi":
            positions, angles = generator.perturb_sidechain_chis(draw_seed, minimum, maximum)
        else:
            positions, angles = generator.perturb_chi1(draw_seed, minimum, maximum)
        quality = generated_input_geometry_audit(
            generator.topology, positions, heavy_floor_angstrom=heavy_floor_angstrom)
        if quality["accepted"] and hasattr(generator, "rehydrogenated_geometry"):
            rehyd_topology, rehyd_positions = generator.rehydrogenated_geometry(
                positions, seed=seed)
            rehyd_quality = generated_input_geometry_audit(
                rehyd_topology, rehyd_positions, heavy_floor_angstrom=heavy_floor_angstrom)
            quality = dict(
                quality,
                after_rehydrogenation=rehyd_quality,
                accepted=bool(quality["accepted"] and rehyd_quality["accepted"]),
            )
        attempts.append(dict(attempt=index, draw_seed=draw_seed, angles=angles, quality=quality))
        if quality["accepted"]:
            return positions, angles, attempts
    raise StructureQualityError(
        f"No geometry-qualified generated input in {max_attempts} fixed attempts",
        category="generated_input_geometry", audit=dict(seed=seed, attempts=attempts))



def _structure_quality_assessment(relaxation: dict) -> dict:
    """Assess a saved output, without changing its energy or reference metrics."""
    failures=[]
    geometry=relaxation.get("stage2_physical_quality",relaxation["physical_quality_after"])
    forces=relaxation.get("stage2_force_quality",relaxation)
    if not geometry["topology_passed"]: failures.append("peptide_topology")
    if not geometry["geometry_passed"]: failures.append("extreme_nonbonded_overlap")
    # Skipped minimization is explicit and cannot be described as converged.
    if not forces["relaxation_converged"]: failures.append("relaxation_"+forces["relaxation_status"])
    return dict(evaluation_status="passed" if not failures else "failed",
                evaluation_failure_reasons=failures,
                movable_force_rms_kj_mol_nm=forces["movable_force_rms_kj_mol_nm"],
                movable_force_max_kj_mol_nm=forces["movable_force_max_kj_mol_nm"],
                extreme_nonbonded_pair_count=geometry["extreme_nonbonded_pair_count"])




def _structure_evaluation_main(argv: Optional[Sequence[str]] = None) -> int:
    """Evaluate explicit real-atom predictions; never reconstruct pseudo-atoms as native atoms.

    Manifest is a JSON list. Paths are relative to the manifest, not the CWD.
    Each case declares target, method, reference, prediction, active_residues,
    alignment_residues, partner_residues, selection_origin and protocol.
    """
    from nanoqc.qubo.subgraph_to_qubo import evaluate_atomistic_prediction
    parser = argparse.ArgumentParser(description="Real-atom structural evaluation")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("structure_results"))
    args = parser.parse_args(argv)
    manifest = args.manifest.resolve()
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        parser.error("Manifest must be a nonempty list")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # (Version Discrepancy remediation) evaluate_complex_metrics.py is now a
    # transitive dependency via evaluate_atomistic_prediction's call below,
    # so it is tracked here exactly like every other module this manifest
    # already fingerprints.
    source_hashes = {n:_ablation_digest(repo_path(n)) for n in
                     ("batch_benchmark_hard_set.py", "subgraph_to_qubo.py", "evaluate_complex_metrics.py",
                      "model_egnn_pruning.py", *SHARED_HELPER_MODULES)}
    import gemmi
    provenance = dict(manifest_sha256=_ablation_digest(manifest), code_sha256=source_hashes,
        numpy=np.__version__, gemmi=gemmi.__version__, python=sys.version)
    rows, failures = [], 0
    with FileLock(str(out/".lock"), timeout=0):
        record = out/"run_manifest.json"
        if record.exists() and json.loads(record.read_text()) != provenance:
            raise ValueError("Manifest/code/version changed; use a new output directory")
        _ablation_atomic_json(record, provenance)
        (out/"cases").mkdir(exist_ok=True)
        temp_csv=out/"structure_metrics.csv.tmp"
        with temp_csv.open("w",newline="",encoding="utf-8") as handle:
            writer=None
            for index, case in enumerate(tqdm(cases, desc="Real-atom evaluation")):
                try:
                    required=("target","method","reference","prediction","active_residues",
                              "alignment_residues","partner_residues","selection_origin","protocol")
                    if any(key not in case for key in required):
                        raise ValueError("Missing manifest fields: "+str(set(required)-case.keys()))
                    if case["protocol"] not in ("prediction","validation_control") or not case["selection_origin"]:
                        raise ValueError("Declare prediction/validation_control and selection_origin")
                    for key in ("active_residues","alignment_residues","partner_residues"):
                        if not isinstance(case[key],list) or any(not isinstance(r,str) for r in case[key]):
                            raise ValueError(f"{key} must be a list of author chain:residue IDs")
                    reference=(manifest.parent/str(case["reference"])).resolve()
                    prediction=(manifest.parent/str(case["prediction"])).resolve()
                    hashes=dict(reference=_ablation_digest(reference),prediction=_ablation_digest(prediction))
                    if hashes["reference"]==hashes["prediction"] and case["protocol"]!="validation_control":
                        raise ValueError("Identical reference/prediction must be labelled validation_control")
                    artifact=out/"cases"/f"{index:06d}.json"
                    signature=dict(case=case,structure_sha256=hashes)
                    if artifact.exists():
                        saved=json.loads(artifact.read_text())
                        if saved["signature"]!=signature:
                            raise ValueError("Input structure changed; use a new output directory")
                        result=saved["metrics"]
                    else:
                        result=evaluate_atomistic_prediction(reference,prediction,
                            active_residues=case["active_residues"], alignment_residues=case["alignment_residues"],
                            partner_residues=case["partner_residues"], model_index=int(case.get("model_index",0)),
                            contact_cutoff=float(case.get("contact_cutoff",5.)),
                            proximity_cutoff=float(case.get("proximity_cutoff",2.)),
                            chi1_tolerance=float(case.get("chi1_tolerance",20.)))
                        _ablation_atomic_json(artifact,dict(signature=signature,metrics=result))
                    row=dict(case_index=index,target=case["target"],method=case["method"],
                             protocol=case["protocol"],selection_origin=case["selection_origin"],**hashes)
                    row.update({k:v for k,v in result.items() if not isinstance(v,(list,dict))})
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(row),extrasaction="ignore"); writer.writeheader()
                    writer.writerow(row); handle.flush(); os.fsync(handle.fileno()); rows.append(row)
                except Exception as exc:
                    raise_if_resource_error(exc, stage_hint="structure evaluation",
                                            record_path=out/"device_resource_failure.json")
                    failures+=1
                    with (out/"failed_cases.log").open("a",encoding="utf-8") as log:
                        log.write(json.dumps(dict(case_index=index,case=case))+"\n"+traceback.format_exc()+"\n")
                        log.flush(); os.fsync(log.fileno())
        os.replace(temp_csv,out/"structure_metrics.csv")
        report=["# Real-atom structural validation", "",f"Requested: {len(cases)}; successful: {len(rows)}; failed: {failures}.",
            "Validation controls are implementation checks, not structure prediction results.",
            "Alignment uses declared non-Active N/CA/C/O atoms. Active side chains are not independently fitted.",
            "Symmetry correction covers ASP/GLU/ARG/PHE/TYR; aromatic paired swaps are coupled. Prochiral VAL/LEU methyls are not swapped.",
            "Chi1 is a partial torsion metric, not full rotamer recovery. Gly has no side-chain heavy atoms; Ala/Gly lack chi1.",
            "Contact precision/recall concern declared Active-partner residue pairs; partner selection defines the denominator.",
            "Severe proximity counts are geometric <2 A (unless configured) sidechain/partner pairs, not MolProbity clashscore or force-field energy.",
            "No all-atom candidate generation, minimization, docking or structural-accuracy claim is supplied by this evaluator.",
            "", "| Target | Method | Protocol | Side-chain RMSD (A) | Chi1 recovery | Contact F1 |", "|---|---|---|---:|---:|---:|"]
        for row in rows:
            report.append(f"| {row['target']} | {row['method']} | {row['protocol']} | {row['sidechain_rmsd_angstrom']} | {row['chi1_recovery_rate']} | {row['contact_f1']} |")
        report += ["", "Atom parsing follows Gemmi author IDs: https://gemmi.readthedocs.io/en/stable/mol.html"]
        temporary=out/"structure_report.md.tmp"
        temporary.write_text("\n".join(report),encoding="utf-8")
        os.replace(temporary,out/"structure_report.md")
    print(f"Structure results: {out}; failures: {failures}")
    return 1 if failures else 0



def _allatom_experiment_main(argv: Optional[Sequence[str]] = None) -> int:
    """One explicit all-atom case: QUBO -> matched-output solvers -> CIF -> evaluation."""
    from nanoqc.qubo.subgraph_to_qubo import AllAtomInterfaceQUBOBuilder, evaluate_atomistic_prediction
    from nanoqc.qubo.allatom_qubo import selection_is_geometry_admissible
    import openmm
    parser=argparse.ArgumentParser(description="All-atom fixed-backbone multi-chi side-chain experiment")
    parser.add_argument("--eval-shots",type=int,choices=(200,500,1000))
    parser.add_argument("--loop-relax-iterations",type=int,default=0)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--outputs",type=int,default=1000)
    parser.add_argument("--max-evals",type=int,default=90)
    parser.add_argument("--qaoa-depth",type=int,default=2)
    parser.add_argument("--sa-passes",type=int,default=100)
    parser.add_argument("--robust-qaoa",action="store_true",help="Exact-subspace multistart optimization; total max-evals budget")
    parser.add_argument("--qaoa-restarts",type=int,default=4)
    parser.add_argument("--qaoa-objective",choices=("mean","cvar"),default="cvar")
    parser.add_argument("--cvar-alpha",type=float,default=.1)
    parser.add_argument("--parameter-scale",choices=("max_coefficient","feasible_iqr"),default="max_coefficient")
    parser.add_argument("--mixer-type",choices=("complete","strang","ring","trotter_ordered"),default="complete")
    parser.add_argument("--relax-iterations",type=int,default=200)
    parser.add_argument("--solvent-model",choices=("vacuum","gbn2"),default="vacuum")
    parser.add_argument("--structure-force-field",choices=sorted(STRUCTURE_FORCE_FIELDS),default=DEFAULT_STRUCTURE_FORCE_FIELD)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--optimize-seed",type=int,default=None,
        help="Independent optimizer sub-seed (defaults to --seed when omitted, for standalone-"
             "invocation compatibility). Drives XYMixerQAOASampler search RNG only.")
    parser.add_argument("--sample-seed",type=int,default=None,
        help="Independent final-output-sampling sub-seed (defaults to --seed when omitted). Drives "
             "the finite-shot draw for every solver reported output, never the QAOA search itself.")
    parser.add_argument("--measurement-seed",type=int,default=None,
        help="Independent in-search finite-shot measurement sub-seed (defaults to --seed when omitted). "
             "Drives optimize_robust's CVaR/mean objective-evaluation draws WHILE searching -- distinct "
             "from both --optimize-seed (restart initialization) and --sample-seed (final output draw).")
    args=parser.parse_args(argv)
    if args.loop_relax_iterations != 0:
        parser.error("--loop-relax-iterations must be 0 for fixed-backbone experiments")
    if min(args.outputs,args.max_evals,args.sa_passes,args.qaoa_depth)<=0 or args.relax_iterations<0:
        parser.error("Invalid budgets")
    optimize_seed = args.optimize_seed if args.optimize_seed is not None else args.seed
    measurement_seed = args.measurement_seed if args.measurement_seed is not None else args.seed
    sample_seed = args.sample_seed if args.sample_seed is not None else args.seed
    manifest=args.manifest.resolve(); case=json.loads(manifest.read_text())
    from nanoqc.common.prediction_contract import validate_prediction_contract
    validate_prediction_contract(case, manifest.parent)
    if case.get("protocol") not in ("validation_control","prediction") or not case.get("selection_origin"):
        parser.error("Manifest requires protocol and selection_origin")
    source=(manifest.parent/case["input_structure"]).resolve()
    reference=(manifest.parent/case["reference_structure"]).resolve() if case.get("reference_structure") else None
    if reference and _ablation_digest(source)==_ablation_digest(reference) and case["protocol"]!="validation_control":
        parser.error("Native-input controls must be declared validation_control")
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    provenance=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        resolved_optimize_seed=optimize_seed,resolved_measurement_seed=measurement_seed,resolved_sample_seed=sample_seed,
        manifest_sha256=_ablation_digest(manifest),input_sha256=_ablation_digest(source),
        reference_sha256=_ablation_digest(reference) if reference else None,
        code_sha256={n:_ablation_digest(repo_path(n)) for n in
            # (Version Discrepancy remediation) evaluate_complex_metrics.py
            # added: evaluate_atomistic_prediction (called via evaluate()
            # below) now depends on it as the single source of truth for
            # Fnat/iRMSD/LRMSD/DockQ/severe-clash metrics; structural_quality.py
            # is kept because evaluate_atomistic_prediction still sources the
            # legacy backbone-only DockQ variant from it (see subgraph_to_qubo.py).
            ("batch_benchmark_hard_set.py","subgraph_to_qubo.py","qaoa_interface_sampler.py",
             "prediction_contract.py","structural_quality.py","evaluate_complex_metrics.py",
             "model_egnn_pruning.py",*SHARED_HELPER_MODULES)},openmm=openmm.__version__)
    with FileLock(str(out/".lock"),timeout=0):
        marker=out/"run_manifest.json"
        if marker.exists() and json.loads(marker.read_text())!=provenance:
            raise ValueError("All-atom provenance changed; use a new output directory")
        _ablation_atomic_json(marker,provenance)
        if (out/"completed.json").exists():
            saved=json.loads((out/"completed.json").read_text())
            if all((out/name).exists() and _ablation_digest(out/name)==digest for name,digest in saved["artifacts"].items()):
                print(f"Verified completed experiment: {out}");return 0
            raise ValueError("Completed artifacts changed or missing")
        print(f"Preparing complete atoms and {args.structure_force_field} parameters",flush=True)
        rotamer_cfg=case.get("rotamer_model",{}) or {}
        builder=AllAtomInterfaceQUBOBuilder(
            source,case["active_residues"],seed=args.seed,
            chi1_angles=case.get("chi1_angles"),
            site_scores=case.get("active_site_scores"),
            candidate_relax_iterations=int(case.get("candidate_relax_iterations",0)),
            rotamer_mode=rotamer_cfg.get("mode","dunbrack2010"),
            rotamer_library_path=rotamer_cfg.get("library_path"),
            rotamer_probability_floor=float(rotamer_cfg.get("probability_floor",1e-4)),
            rotamer_sigma_offsets=rotamer_cfg.get("sigma_offsets",[-1.0,0.0,1.0]),
            solvent_model=args.solvent_model,force_field=args.structure_force_field)
        builder.write_structure(builder.base_positions,out/"prepared_input.cif")
        _ablation_atomic_json(out/"structure_preparation_audit.json",dict(
            source=builder.input_quality,after_hydrogen_addition=builder.preparation_quality,
            input_role=case["protocol"],
            generated_input_policy="perturbed recovery inputs are retained, not relabelled as source exclusions"))
        # Candidate coordinates make reconstruction independently auditable.
        np.savez_compressed(out/"candidate_coordinates.npz",base_positions_nm=builder.base_positions,
            **{f"indices_{i}":c["indices"] for i,c in enumerate(builder.candidates)},
            **{f"positions_nm_{i}":c["positions"] for i,c in enumerate(builder.candidates)})
        print("Decomposing full force-field energies and checking equivalence",flush=True)
        try:
            qubo=builder.build()
        except Exception as exc:
            raise_if_resource_error(exc, stage_hint="allatom QUBO build",
                                    record_path=out/"device_resource_failure.json")
            _ablation_atomic_json(out/"allatom_build_failure.json",dict(
                error=str(exc),category="candidate_or_model_construction",
                preparation=builder.preparation_quality,
                decomposition=getattr(builder,"decomposition_quality",None)))
            raise
        _ablation_atomic_json(out/"candidate_geometry_audit.json",builder.decomposition_quality)
        qubo.export(out,"allatom")
        # ONE sampler instance: XYMixerQAOASampler.optimize_robust/.sample/
        # .simulated_annealing already accept explicit optimize_seed/
        # measurement_seed/sample_seed overrides directly.
        quantum_instance=qubo.to_quantum_instance()
        sampler=XYMixerQAOASampler.from_instance(
            quantum_instance,simulation_mode="subspace",p=args.qaoa_depth,
            seed=optimize_seed,shots=args.outputs,initial_state="wstate",
            mixer_type=args.mixer_type)
        truth=sampler.enumerate_ground_states();energies=sampler.feasible_energy_map()
        records=[]
        def evaluate(path):
            return evaluate_atomistic_prediction(reference,path,active_residues=case["active_residues"],
                alignment_residues=case["alignment_residues"],partner_residues=case["partner_residues"])
        if reference:
            _ablation_atomic_json(out/"initial_structure_metrics.json",evaluate(out/"prepared_input.cif"))
        relax_only_path=out/"relax_only.cif"
        relax_only=builder.relax_positions(builder.base_positions,relax_only_path,
                                           minimize_iterations=args.relax_iterations)
        if args.loop_relax_iterations:
            raise ValueError("loop_relax_iterations > 0 is unsupported; fixed-backbone protocol requires 0")
        _ablation_atomic_json(out/"relax_only_result.json",dict(relaxation=relax_only,
            **_structure_quality_assessment(relax_only),
            structure_after_relaxation=evaluate(relax_only_path) if reference else None))
        quality_outcomes={"relax_only":_structure_quality_assessment(relax_only)}
        with (out/"allatom_metrics.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=None
            for method in ("qaoa","sa","uniform","greedy"):
                print(f"Sampling and reconstructing {method}",flush=True)
                start=time.perf_counter()
                if method=="qaoa":
                    # (Version Discrepancy remediation) optimize_robust's
                    # CVaR-quantile keyword is cvar_alpha, not the bare alpha
                    # used in earlier revisions of this call site -- passing
                    # alpha= against the current qaoa_interface_sampler.py
                    # raises TypeError immediately (an unexpected-keyword
                    # error, not a silent misconfiguration), but the fix
                    # keeps this entry point in sync with the single source
                    # of truth rather than leaving it broken.
                    #
                    # --eval-shots has no CLI default (None), and
                    # --robust-qaoa can be passed without it -- this used to
                    # fall back to the now-removed analytic-expectation
                    # mode, which optimize_robust no longer accepts
                    # (eval_shots must be a positive integer). Resolve to
                    # this project's default of 500 whenever --robust-qaoa
                    # is set but --eval-shots wasn't, so this entry point
                    # never passes eval_shots=None into optimize_robust.
                    resolved_eval_shots=args.eval_shots or 500
                    opt=(sampler.optimize_robust(max_evals=args.max_evals,restarts=args.qaoa_restarts,
                        objective=args.qaoa_objective,cvar_alpha=args.cvar_alpha,parameter_scale=args.parameter_scale,eval_shots=resolved_eval_shots,
                        optimize_seed=optimize_seed,measurement_seed=measurement_seed)
                        if args.robust_qaoa or args.eval_shots else sampler.optimize(method="cobyla",max_iterations=args.max_evals))
                    sampled=sampler.sample(opt,shots=args.outputs,ground_state=truth,sample_seed=sample_seed);counts=dict(sampled.counts)
                    # Honest convergence/measurement-accounting fields
                    # (optimizer_success, termination_reason, gamma_best,
                    # beta_best, best_mean_energy) mirrored into the saved
                    # artifact alongside the pre-existing fields, so a saved
                    # optimization.json is fully self-describing without
                    # requiring the reader to re-derive them from history.
                    _ablation_atomic_json(out/"optimization.json",dict(energy=opt.energy,history=list(opt.history),
                        success=opt.success,evaluations=opt.evaluations,gammas=opt.gammas.tolist(),betas=opt.betas.tolist(),
                        objective_name=opt.objective_name,objective_value=opt.objective_value,
                        restart_records=opt.restart_records,history_kind=opt.objective_name,
                        total_opt_shots=opt.total_opt_shots,
                        eval_shots=resolved_eval_shots if (args.robust_qaoa or args.eval_shots) else None,
                        optimizer_success=opt.optimizer_success,termination_reason=opt.termination_reason,
                        gamma_best=opt.gamma_best.tolist() if opt.gamma_best is not None else None,
                        beta_best=opt.beta_best.tolist() if opt.beta_best is not None else None,
                        best_mean_energy=opt.best_mean_energy))
                elif method=="sa":
                    counts=dict(sampler.simulated_annealing(num_reads=args.outputs,site_passes=args.sa_passes,seed=sample_seed,ground_state=truth).counts)
                else:
                    counts,_=_ablation_classical_counts(sampler,args.outputs,sample_seed+101,method=="greedy",50)
                elapsed=time.perf_counter()-start
                selected=min(counts,key=lambda bits:(energies[bits],bits))
                prediction=out/(method+"_relaxed.cif")
                relaxation=builder.reconstruct(selected,prediction,minimize_iterations=args.relax_iterations)
                if sum(counts.values()) != args.outputs:
                    raise AssertionError('Solver output budget mismatch')
                frequencies=np.array(list(counts.values()),dtype=float)/args.outputs
                budget_metrics=dict(total_opt_shots=opt.total_opt_shots if method=='qaoa' else 0,
                    bitstring_entropy=float(-np.sum(frequencies*np.log(frequencies))),
                    bitstring_entropy_upper_bound=float(np.log(args.outputs)),
                    low_energy_fraction=sum(c for b,c in counts.items() if energies[b]<=truth.energy+2.)/args.outputs)
                expected=energies[selected]+qubo.metadata["physical_constant_offset"]
                qubo_energy_discrepancy=float(relaxation["discrete_energy_kcal"]-expected)
                # A47: a selection containing a geometry-forbidden state carries
                # the forbidden penalty, not its Amber energy, so only admissible
                # selections are held to exact QUBO/Amber equality.
                admissible_selection=selection_is_geometry_admissible(qubo.metadata,selected)
                if qubo.metadata.get("pair_decomposition","exact")=="exact" and admissible_selection:
                    if not np.isclose(expected,relaxation["discrete_energy_kcal"],atol=1e-4,rtol=1e-9):
                        raise AssertionError("Selected structure and QUBO energy disagree")
                elif not math.isfinite(qubo_energy_discrepancy):
                    raise FloatingPointError("Non-finite full-energy/QUBO discrepancy")
                # Pairwise-approximate models (GBN2): the full-energy minus QUBO
                # energy of the selected structure is recorded, never hidden.
                relaxation=dict(relaxation,qubo_energy_kcal=float(expected),
                    qubo_energy_discrepancy_kcal=qubo_energy_discrepancy,
                    selected_state_geometry_admissible=admissible_selection,
                    pair_decomposition=qubo.metadata.get("pair_decomposition","exact"))
                before=evaluate(prediction.with_name(prediction.stem+"_discrete.cif")) if reference else None
                after=evaluate(prediction) if reference else None
                result=dict(**budget_metrics,method=method,protocol=case["protocol"],selected_bits=list(selected),
                    **_structure_quality_assessment(relaxation),
                    counts=[dict(bits=list(b),count=c) for b,c in sorted(counts.items())],
                    sampling=_ablation_summarize(counts,energies,truth.energy,2.),relaxation=relaxation,
                    structure_before_relaxation=before,structure_after_relaxation=after,solver_seconds=elapsed)
                _ablation_atomic_json(out/(method+"_result.json"),result)
                quality_keys=('dockq_score','fnat','irmsd','lrmsd','dockq_category','num_severe_clashes','has_severe_clash','dockq_definition','dockq_backbone_score')
                result.update({k:after[k] for k in quality_keys} if after else {})
                _ablation_atomic_json(out/(method+"_result.json"),result)
                row=dict(**budget_metrics,**({k:after[k] for k in quality_keys} if after else {}),method=method,protocol=case["protocol"],outputs=sum(counts.values()),
                    bits=len(selected),ground_gap=energies[selected]-truth.energy,solver_seconds=elapsed,**relaxation,
                    sidechain_rmsd_before=before["sidechain_rmsd_angstrom"] if before else None,
                    sidechain_rmsd_after=after["sidechain_rmsd_angstrom"] if after else None)
                quality_outcomes[method]=_structure_quality_assessment(relaxation)
                row.update(quality_outcomes[method])
                if writer is None:
                    writer=csv.DictWriter(handle,fieldnames=list(row),extrasaction="ignore");writer.writeheader()
                writer.writerow(row);handle.flush();os.fsync(handle.fileno());records.append(row)
        lines=["# All-atom fixed-backbone experiment", "", "Protocol: "+case["protocol"],
            f"Amber14 potential ({qubo.metadata.get('solvent')}); not binding free energy. "
            f"Candidate states: {qubo.metadata.get('model')}; pair decomposition: {qubo.metadata.get('pair_decomposition')}.",
            "Same output count and same relaxation conditions; not equal total computational cost. The native reference never enters candidate selection or energy ranking.",
            "Only the lowest discrete-energy sampled state per method is relaxed; no reference-based selection. Iteration cap does not guarantee convergence.",
            "Sampling uses classical exact-subspace simulation. These results do not establish quantum advantage.",
            "", "| Method | Discrete energy (kcal/mol) | Relaxed energy | SC RMSD before | SC RMSD after | Physical acceptance | RMS force (kJ/mol/nm) |", "|---|---:|---:|---:|---:|---|---:|"]
        for r in records:
            lines.append(f"| {r['method']} | {r['discrete_energy_kcal']:.6g} | {r['relaxed_energy_kcal']:.6g} | {r['sidechain_rmsd_before']} | {r['sidechain_rmsd_after']} | {r['evaluation_status']} | {r['movable_force_rms_kj_mol_nm']:.6g} |")
        (out/"allatom_report.md").write_text("\n".join(lines),encoding="utf-8")
        _ablation_atomic_json(out/"structure_quality_summary.json",dict(
            outputs_requested=5,outputs_evaluated=len(quality_outcomes),
            outputs_failed=sum(x["evaluation_status"]=="failed" for x in quality_outcomes.values()),
            outcomes=quality_outcomes,
            failure_category="method_output; not an input-data exclusion"))
        if any(x["evaluation_status"]=="failed" for x in quality_outcomes.values()):
            print("Structure quality acceptance failed; all evaluated outputs and metrics retained",flush=True)
            return 1
        files=[p for p in out.iterdir() if p.is_file() and p.name not in (".lock","completed.json")]
        _ablation_atomic_json(out/"completed.json",dict(artifacts={p.name:_ablation_digest(p) for p in files}))
        print(out/"allatom_report.md")
    return 0




from nanoqc.experiments.structure_recovery_benchmark import (  # noqa: E402,F401
    _recovery_benchmark_main,
    _recovery_comparison,
)
