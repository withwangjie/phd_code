"""``--recovery-benchmark`` mode: retrospective side-chain recovery benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional, Sequence
from filelock import FileLock
import numpy as np
from tqdm.auto import tqdm
from nanoqc.common.device_errors import raise_if_resource_error
from nanoqc.common.repo_io import atomic_write_json_fsync as _ablation_atomic_json, repo_path, sha256_file as _ablation_digest
from nanoqc.experiments.benchmark_common import SHARED_HELPER_MODULES
from nanoqc.experiments.research_ablation import _ablation_classical_counts, _ablation_summarize
from nanoqc.qubo.allatom_qubo import DEFAULT_STRUCTURE_FORCE_FIELD, STRUCTURE_FORCE_FIELDS
from nanoqc.solvers.qaoa_interface_sampler import XYMixerQAOASampler
from nanoqc.structure.physical_quality import (
    DEFAULT_MAX_PERTURBATION_ATTEMPTS,
    StructureQualityError,
    generated_input_geometry_audit,
)


def _qualified_perturbation(*args, **kwargs):
    from nanoqc.experiments.structure_benchmarks import _qualified_perturbation as _qp
    return _qp(*args, **kwargs)


def _structure_quality_assessment(*args, **kwargs):
    from nanoqc.experiments.structure_benchmarks import _structure_quality_assessment as _sqa
    return _sqa(*args, **kwargs)


def _allatom_experiment_main(*args, **kwargs):
    from nanoqc.experiments.structure_benchmarks import _allatom_experiment_main as _aem
    return _aem(*args, **kwargs)


def _recovery_comparison(initial: float, relax_only: float, final: float) -> dict:
    """Positive gains mean structural improvement; negative values are retained."""
    if not np.isfinite([initial,relax_only,final]).all():
        raise ValueError("Recovery RMSDs must be finite")
    return dict(initial_rmsd=initial,relax_only_rmsd=relax_only,final_rmsd=final,
        improvement_vs_input=initial-final,improvement_vs_relax_only=relax_only-final,
        better_than_input=bool(final<initial-1e-6),better_than_relax_only=bool(final<relax_only-1e-6))


def _recovery_benchmark_main(argv: Optional[Sequence[str]] = None) -> int:
    """Retrospective multi-seed side-chain perturbation/recovery, with relax-only control."""
    from nanoqc.qubo.subgraph_to_qubo import AllAtomInterfaceQUBOBuilder
    import openmm
    parser=argparse.ArgumentParser(description="Fixed-backbone perturbation-recovery control")
    parser.add_argument("--eval-shots",type=int,choices=(200,500,1000))
    parser.add_argument("--loop-relax-iterations",type=int,default=0)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    parser.add_argument("--optimize-seeds",nargs="+",type=int,default=None,
        help="Per-seed independent optimizer sub-seeds, positionally matched to --seeds "
             "(defaults elementwise to --seeds when omitted, for standalone-invocation compatibility). "
             "Never the same values as --seeds or --sample-seeds.")
    parser.add_argument("--sample-seeds",nargs="+",type=int,default=None,
        help="Per-seed independent final-sampling sub-seeds, positionally matched to --seeds "
             "(defaults elementwise to --seeds when omitted).")
    parser.add_argument("--measurement-seeds",nargs="+",type=int,default=None,
        help="Per-seed independent in-search measurement sub-seeds, positionally matched to --seeds "
             "(defaults elementwise to --seeds when omitted). Drives optimize_robust's finite-shot "
             "CVaR/mean draws WHILE searching -- distinct from --optimize-seeds and --sample-seeds.")
    parser.add_argument("--perturbation-mode",choices=("multi_chi","chi1"),default="multi_chi")
    parser.add_argument("--solvent-model",choices=("vacuum","gbn2"),default="vacuum")
    parser.add_argument("--structure-force-field",choices=sorted(STRUCTURE_FORCE_FIELDS),default=DEFAULT_STRUCTURE_FORCE_FIELD,
        help="A64 sensitivity arms only; the perturbation generator always uses the frozen default.")
    parser.add_argument("--min-perturb-degrees",type=float,default=40.)
    parser.add_argument("--max-perturb-degrees",type=float,default=120.)
    parser.add_argument("--perturbation-max-attempts", "--max-perturbation-attempts",
        dest="perturbation_max_attempts", type=int,
        default=DEFAULT_MAX_PERTURBATION_ATTEMPTS,
        help="Fixed upper bound for geometry-only generated-input draws per seed")
    # A45: the configured A24 data-audit floor (the orchestrator passes
    # data_audit.min_interresidue_heavy_distance_angstrom) applied to generated inputs.
    parser.add_argument("--min-input-heavy-distance", type=float, default=1.0)

    parser.add_argument("--outputs",type=int,default=1000)
    parser.add_argument("--max-evals",type=int,default=90)
    parser.add_argument("--qaoa-depth",type=int,default=2)
    parser.add_argument("--sa-passes",type=int,default=100)
    parser.add_argument("--relax-iterations",type=int,default=200)
    parser.add_argument("--robust-qaoa",action="store_true")
    parser.add_argument("--qaoa-restarts",type=int,default=4)
    parser.add_argument("--qaoa-objective",choices=("mean","cvar"),default="cvar")
    parser.add_argument("--cvar-alpha",type=float,default=.1)
    parser.add_argument("--parameter-scale",choices=("max_coefficient","feasible_iqr"),default="max_coefficient")
    parser.add_argument("--mixer-type",choices=("complete","strang","ring","trotter_ordered"),default="complete")
    args=parser.parse_args(argv)
    if args.loop_relax_iterations != 0:
        parser.error("--loop-relax-iterations must be 0 for fixed-backbone experiments")
    if len(args.seeds)!=len(set(args.seeds)) or min(args.seeds)<0:
        parser.error("Use unique nonnegative seeds")
    if args.optimize_seeds is not None and len(args.optimize_seeds)!=len(args.seeds):
        parser.error("--optimize-seeds must match --seeds length")
    if args.sample_seeds is not None and len(args.sample_seeds)!=len(args.seeds):
        parser.error("--sample-seeds must match --seeds length")
    if args.measurement_seeds is not None and len(args.measurement_seeds)!=len(args.seeds):
        parser.error("--measurement-seeds must match --seeds length")
    if not 0 < args.min_perturb_degrees <= args.max_perturb_degrees <= 180:
        parser.error("Invalid perturbation angle range")
    if args.perturbation_max_attempts < 1:
        parser.error("--perturbation-max-attempts must be positive")
    if not 0 < args.min_input_heavy_distance <= 1.0:
        parser.error("Require 0 < --min-input-heavy-distance <= 1.0")

    if min(args.outputs,args.max_evals,args.sa_passes,args.qaoa_depth)<=0 or args.relax_iterations<0:
        parser.error("Invalid solver budgets")
    manifest=args.manifest.resolve();case=json.loads(manifest.read_text())
    native=(manifest.parent/case["native_structure"]).resolve()
    for key in ("active_residues","alignment_residues","partner_residues","selection_origin"):
        if not case.get(key): parser.error("Missing "+key)
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    provenance=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        input_sha256=_ablation_digest(native),manifest_sha256=_ablation_digest(manifest),
        code_sha256={n:_ablation_digest(repo_path(n)) for n in
            ("batch_benchmark_hard_set.py","subgraph_to_qubo.py","qaoa_interface_sampler.py",
             "model_egnn_pruning.py",*SHARED_HELPER_MODULES)},openmm=openmm.__version__)
    rows=[];failures=0;failure_records=[]
    with FileLock(str(out/".lock"),timeout=0):
        record=out/"run_manifest.json"
        if record.exists() and json.loads(record.read_text())!=provenance:
            raise ValueError("Recovery provenance changed; use a new output directory")
        _ablation_atomic_json(record,provenance)
        rotamer_cfg=case.get("rotamer_model",{}) or {}
        generator=None
        with (out/"recovery_metrics.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=None
            for idx, seed in enumerate(args.seeds):
                optimize_seed = args.optimize_seeds[idx] if args.optimize_seeds is not None else seed
                measurement_seed = args.measurement_seeds[idx] if args.measurement_seeds is not None else seed
                sample_seed = args.sample_seeds[idx] if args.sample_seeds is not None else seed
                try:
                    directory=out/f"seed_{seed}";directory.mkdir(exist_ok=True)
                    perturbed=directory/"perturbed_input.cif";metadata=directory/"perturbation.json"
                    attempts_path=directory/"perturbation_attempts.json"
                    if metadata.exists():
                        saved=json.loads(metadata.read_text())
                        if not perturbed.exists() or _ablation_digest(perturbed)!=saved["structure_sha256"]:
                            raise ValueError("Perturbed input changed or missing")
                        if not attempts_path.is_file() or _ablation_digest(attempts_path)!=saved.get("attempts_sha256"):
                            raise ValueError("Generated-input geometry ledger changed or missing")
                    else:
                        if generator is None:
                            generator=AllAtomInterfaceQUBOBuilder(
                                native,case["active_residues"],
                                site_scores=case.get("active_site_scores"),seed=42,
                                rotamer_mode=rotamer_cfg.get("mode","dunbrack2010"),
                                rotamer_library_path=rotamer_cfg.get("library_path"),
                                rotamer_probability_floor=float(rotamer_cfg.get("probability_floor",1e-4)),
                                rotamer_sigma_offsets=rotamer_cfg.get("sigma_offsets",[-1.0,0.0,1.0]),
                                solvent_model=args.solvent_model,
                                force_field=DEFAULT_STRUCTURE_FORCE_FIELD,
                                build_candidates=args.perturbation_mode == "chi1")
                            _ablation_atomic_json(out/"native_preparation_audit.json",dict(
                                source=generator.input_quality,after_hydrogen_addition=generator.preparation_quality))
                        if not generator.input_quality["geometry_passed"]:
                            raise StructureQualityError("Native source has an extreme nonbonded overlap",
                                category="input_geometry",audit=generator.input_quality)
                        try:
                            positions, angles, attempts = _qualified_perturbation(
                                generator, seed, args.perturbation_mode,
                                args.min_perturb_degrees, args.max_perturb_degrees,
                                args.perturbation_max_attempts,
                                heavy_floor_angstrom=args.min_input_heavy_distance)
                        except StructureQualityError as exc:
                            _ablation_atomic_json(attempts_path, exc.audit)
                            raise
                        _ablation_atomic_json(attempts_path, dict(
                            seed=seed,
                            selected_attempt=attempts[-1]["attempt"],
                            max_attempts=args.perturbation_max_attempts,
                            attempts=attempts,
                            min_input_heavy_distance_angstrom=args.min_input_heavy_distance))
                        perturb_protocol = (
                            "retrospective "
                            + ("multi-chi" if args.perturbation_mode == "multi_chi" else "chi1-only")
                            + " recovery; first deterministic perturbation satisfying the existing "
                            "A24/A28 absolute-distance floors and the all-atom near-coincidence floor; "
                            "no energy/reference/solver-based selection")
                        # C2 fix: strip native-placed hydrogens before writing perturbed_input.cif.
                        generator.write_structure(positions, perturbed, strip_hydrogens=True)
                        _ablation_atomic_json(metadata, dict(
                            seed=seed, angles=angles, structure_sha256=_ablation_digest(perturbed),
                            attempts_sha256=_ablation_digest(attempts_path),
                            selected_attempt=attempts[-1]["attempt"],
                            perturbation_mode=args.perturbation_mode,
                            protocol=perturb_protocol,
                            input_validity=dict(
                                min_interresidue_heavy_distance_angstrom=args.min_input_heavy_distance,
                                attempts=attempts,
                            ),
                        ))

                    child_case=dict(input_structure=str(perturbed),reference_structure=str(native),
                        cdr3_residues=case.get('cdr3_residues',[]),pruning=case.get('pruning'),
                        candidate_relax_iterations=int(case.get("candidate_relax_iterations",0)),
                        active_residues=case["active_residues"],
                        active_site_scores=case.get("active_site_scores"),
                        rotamer_model=case.get("rotamer_model"),
                        alignment_residues=case["alignment_residues"],
                        partner_residues=case["partner_residues"],protocol="validation_control",
                        selection_origin=case["selection_origin"]+"; retrospective fixed-backbone perturbation-recovery")
                    child_manifest=directory/"experiment.json"
                    _ablation_atomic_json(child_manifest,child_case)
                    experiment=directory/"experiment"
                    child_status=_allatom_experiment_main(["--manifest",str(child_manifest),"--out-dir",str(experiment),
                        "--outputs",str(args.outputs),"--max-evals",str(args.max_evals),
                        "--qaoa-depth",str(args.qaoa_depth),"--sa-passes",str(args.sa_passes),
                        "--relax-iterations",str(args.relax_iterations),"--seed",str(seed),
                        "--optimize-seed",str(optimize_seed),"--measurement-seed",str(measurement_seed),"--sample-seed",str(sample_seed),
                        "--loop-relax-iterations",str(args.loop_relax_iterations),
                        "--solvent-model",args.solvent_model,"--structure-force-field",args.structure_force_field,
                        "--mixer-type",args.mixer_type,
                        *(["--eval-shots",str(args.eval_shots)] if args.eval_shots else []),
                        *(["--robust-qaoa","--qaoa-restarts",str(args.qaoa_restarts),
                           "--qaoa-objective",args.qaoa_objective,"--cvar-alpha",str(args.cvar_alpha),
                           "--parameter-scale",args.parameter_scale] if args.robust_qaoa else [])])
                    initial=json.loads((experiment/"initial_structure_metrics.json").read_text())
                    control=json.loads((experiment/"relax_only_result.json").read_text())
                    for method in ("qaoa","sa","uniform","greedy"):
                        result=json.loads((experiment/(method+"_result.json")).read_text())
                        final=result["structure_after_relaxation"]
                        recovery=_recovery_comparison(initial["sidechain_rmsd_angstrom"],
                            control["structure_after_relaxation"]["sidechain_rmsd_angstrom"],final["sidechain_rmsd_angstrom"])
                        final_energy=result["relaxation"].get("stage2_physical_energy_kcal",result["relaxation"]["relaxed_energy_kcal"])
                        energy_drop=result["relaxation"]["discrete_energy_kcal"]-final_energy
                        rmsd_before=result["structure_before_relaxation"]["sidechain_rmsd_angstrom"]
                        row=dict(target=case.get("target",native.stem),seed=seed,optimize_seed=optimize_seed,
                            evaluation_status=result["evaluation_status"],
                            evaluation_failure_reasons=json.dumps(result["evaluation_failure_reasons"]),
                            control_evaluation_status=control["evaluation_status"],
                            measurement_seed=measurement_seed,sample_seed=sample_seed,method=method,**recovery,
                            **{k:result[k] for k in ('dockq_score','fnat','irmsd','lrmsd','dockq_category','num_severe_clashes','has_severe_clash','total_opt_shots','bitstring_entropy','low_energy_fraction','dockq_definition','dockq_backbone_score')},
                            chi1_recovery_initial=initial["chi1_recovery_rate"],chi1_recovery_final=final["chi1_recovery_rate"],
                            all_chi_recovery_initial=initial.get("all_chi_recovery_rate"),
                            all_chi_recovery_final=final.get("all_chi_recovery_rate"),
                            chi_recovery_rates_initial=json.dumps(initial.get("chi_recovery_rates",{}),sort_keys=True),
                            chi_recovery_rates_final=json.dumps(final.get("chi_recovery_rates",{}),sort_keys=True),
                            contact_f1_initial=initial["contact_f1"],contact_f1_final=final["contact_f1"],
                            discrete_energy_kcal=result["relaxation"]["discrete_energy_kcal"],
                            final_physical_energy_kcal=final_energy,
                            sidechain_rmsd_before_relaxation=rmsd_before,
                            sidechain_rmsd_after_relaxation=final["sidechain_rmsd_angstrom"],
                            relaxation_energy_drop=energy_drop,
                            relaxation_energy_down_rmsd_up=bool(energy_drop>1e-6 and final["sidechain_rmsd_angstrom"]>rmsd_before+1e-6))
                        if writer is None:
                            writer=csv.DictWriter(handle,fieldnames=list(row),extrasaction="ignore");writer.writeheader()
                        writer.writerow(row);handle.flush();os.fsync(handle.fileno());rows.append(row)
                    if child_status:
                        raise StructureQualityError("Recovery outputs failed physical acceptance",
                            category="method_output",audit=json.loads((experiment/"structure_quality_summary.json").read_text()))
                except Exception as exc:
                    raise_if_resource_error(exc, stage_hint="recovery seed",
                                            record_path=out/"device_resource_failure.json")
                    failures+=1
                    failure_records.append(dict(seed=seed,error=str(exc),
                        category=getattr(exc,"category","execution"),audit=getattr(exc,"audit",None)))
                    with (out/"failed_cases.log").open("a",encoding="utf-8") as f:
                        f.write(f"seed={seed}\n"+traceback.format_exc()+"\n");f.flush()
        lines=["# Retrospective side-chain perturbation-recovery", "",
            f"Perturbation mode: {args.perturbation_mode}.",
            f"One target; requested seeds={len(args.seeds)}, failed seeds={failures}. Repeated seeds are not independent proteins; no inferential p values.",
            "Positive RMSD gains mean improvement. All methods share the perturbed input and relaxation protocol. Relax-only isolates local minimization without discrete search.",
            ("Native backbone remains fixed; formal multi_chi mode perturbs all defined Active side-chain chis before recovery. "
             "The chi1 mode is a controlled ablation. This is neither de novo prediction nor blind docking."),
            "Generated inputs use the first geometry-qualified perturbation within the fixed attempt cap. Rejected draws and exhausted seeds remain in the ledger; selection never uses energy, reference similarity or solver outcomes. Energy decrease alone is not accuracy.",
            "", "| Method | Successful seeds | Mean gain vs input (A) | Mean gain vs relax-only (A) | Energy-down/RMSD-up cases |", "|---|---:|---:|---:|---:|"]
        for method in ("qaoa","sa","uniform","greedy"):
            group=[r for r in rows if r["method"]==method and
                   r["evaluation_status"]=="passed" and r["control_evaluation_status"]=="passed"]
            if group:
                lines.append(f"| {method} | {len(group)} | {np.mean([r['improvement_vs_input'] for r in group]):.6g} | {np.mean([r['improvement_vs_relax_only'] for r in group]):.6g} | {sum(r['relaxation_energy_down_rmsd_up'] for r in group)} |")
        (out/"recovery_report.md").write_text("\n".join(lines),encoding="utf-8")
        _ablation_atomic_json(out/"recovery_quality_summary.json",dict(
            requested_seeds=len(args.seeds),failed_seeds=failures,failures=failure_records,
            requested_method_outputs=4*len(args.seeds),recorded_method_outputs=len(rows),
            invalid_recorded_outputs=sum(r["evaluation_status"]!="passed" for r in rows),
            rows_retained_including_invalid=True))
        print(out/"recovery_report.md")
    return 1 if failures else 0
