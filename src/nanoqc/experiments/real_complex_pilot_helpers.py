"""Worker dispatch, preparation prefetching, and structural execution for run_real_complex_pilot."""
from __future__ import annotations

from collections import Counter
import concurrent.futures
import contextlib
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from nanoqc.common.device_errors import DeviceResourceError, as_resource_error, is_resource_error, raise_if_resource_error
from nanoqc.common.repo_io import atomic_write_json_fsync as _ablation_atomic_json
from nanoqc.common.seed_streams import derive_child_seed
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.data.sequence_identity import length_coverage, nw_identity
from nanoqc.experiments.real_complex_preparation import complete_terminal_oxygen, prepare
from nanoqc.qubo.subgraph_to_qubo import AllAtomInterfaceQUBOBuilder
from nanoqc.reporting.generate_figure1_pymol_script import extract_source
from nanoqc.structure.physical_quality import StructureQualityError


def _run_recovery_on_device(argv: list[str], device: str) -> int:
    """Run one frozen target in an isolated spawned process on one CUDA device."""
    os.environ["QP_OPENMM_DEVICE"] = device
    from nanoqc.experiments.batch_benchmark_hard_set import _recovery_benchmark_main
    return _recovery_benchmark_main(argv)


def _initialize_recovery_worker(device: str) -> None:
    os.environ["QP_OPENMM_DEVICE"]=device
    for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[variable]="1"
    torch.set_num_threads(1)


def _structural_worker_devices(workers: int, devices: list[str], per_gpu: int) -> list[str]:
    if (workers<1 or per_gpu<1 or not devices or len(set(devices))!=len(devices)
            or any(not device.isdecimal() for device in devices)
            or workers>len(devices)*per_gpu):
        raise ValueError("Require distinct numeric GPU indices and workers <= GPUs * workers-per-gpu")
    return [devices[index % len(devices)] for index in range(workers)]


def _submit_structural_jobs(jobs: list, devices: list[str], stack) -> list:
    """Fixed device per spawned process, preserving frozen submission/merge order."""
    # Spawned interpreters must inherit these before importing NumPy/Torch.
    for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[variable]="1"
    pools=[stack.enter_context(concurrent.futures.ProcessPoolExecutor(
        max_workers=1,mp_context=mp.get_context("spawn"),
        initializer=_initialize_recovery_worker,initargs=(device,))) for device in devices]
    return [(pdb,destination,argv,pools[index % len(pools)].submit(
        _run_recovery_on_device,argv,devices[index % len(pools)]))
        for index,(pdb,destination,argv) in enumerate(jobs)]


def _pilot():
    from nanoqc.experiments import run_real_complex_pilot
    return run_real_complex_pilot


def _check_prepared_sites(config: dict, args, native: Path) -> None:
    """Same chemistry checks for serial and parallel preparation."""
    def check_sites(ids,scores):
        check=_pilot().AllAtomInterfaceQUBOBuilder(native,ids,site_scores=scores,
            rotamer_mode=args.rotamer_mode,rotamer_library_path=args.rotamer_library,
            rotamer_probability_floor=args.rotamer_probability_floor,
            rotamer_sigma_offsets=args.rotamer_sigma_offsets,solvent_model=args.solvent_model)
        del check
    if args.eligibility_only:
        compatible=[];failures=[]
        for rid in config.get("eligible_residues",[]):
            try:
                check_sites([rid],[0.0]);compatible.append(rid)
            except Exception as exc:
                raise_if_resource_error(exc, stage_hint="site compatibility")
                failures.append(dict(residue_id=rid,error=f"{type(exc).__name__}: {exc}"))
        if len(compatible)<args.sites:
            raise ValueError(f"Only {len(compatible)} independently Dunbrack/Amber-compatible VHH sites; need {args.sites}")
        config.update(eligibility_compatible_residues=compatible,eligibility_site_failures=failures,
                      active_residues=[],active_site_scores=[])
    else:
        check_sites(config["active_residues"],config.get("active_site_scores"))


def _pilot_populations(rows: list[dict], candidate_split: str, queue_role: str):
    """Training recovery is explicitly developmental, never an independent test."""
    if candidate_split == "train" and queue_role != "dev":
        raise ValueError("Training candidates are permitted only for the development queue")
    training = [] if candidate_split == "train" else [r for r in rows if r["split"] == "train"]
    candidates = sorted([r for r in rows if r["split"] == candidate_split],
                        key=lambda r: (int(r["nodes"]), r["pdb_id"], r["path"]))
    return training, candidates


def _preparation_error(exc: Exception) -> dict:
    return dict(message=str(exc),error_type=type(exc).__name__,
                device=getattr(exc,"device",""),stage_hint=getattr(exc,"stage_hint",""),
                category=getattr(exc,"category","eligibility_or_execution"),audit=getattr(exc,"audit",None))


def _raise_device_resource_error(record: dict | None) -> None:
    """A device limit aborts the stage; it never excludes a complex (A35)."""
    if record and record.get("category")==DeviceResourceError.category:
        raise DeviceResourceError(record["message"],device=record.get("device",""),
                                  stage_hint=record.get("stage_hint",""))


def _raise_preparation_error(record: dict | None) -> None:
    _raise_device_resource_error(record)
    if record:
        raise StructureQualityError(record["message"],category=record["category"],audit=record["audit"])


def _verify_preparation_resources(futures: dict, out: Path) -> None:
    """Check completed speculative work too, even when a target was not admitted."""
    for future in futures.values():
        if future.cancelled():
            continue
        try:
            prepared=future.result()
            for key in ("prepare_error", "physical_error"):
                _raise_device_resource_error(prepared.get(key))
        except Exception as exc:
            raise_if_resource_error(exc, stage_hint="prefetched structure preparation",
                                    record_path=out/"device_resource_failure.json")
            raise


def _prepare_candidate_on_device(row: dict, args, work: Path, homology: dict,
                                 frozen_pool: set | None, device: str) -> dict:
    """Compute independent preparation only; admission stays ordered in the parent."""
    from nanoqc.common.repo_io import sha256_file, atomic_write_json_fsync
    from nanoqc.data.audit_all_datasets import materialize_graph_complex
    os.environ["QP_OPENMM_DEVICE"]=device
    started=time.time();work.mkdir(parents=True,exist_ok=True)
    result=dict(config=None,raw=None,prepare_error=None,physical_error=None)
    try:
        path=_manifest_graph_path(args.dataset,row.get("path"))
        if sha256_file(path)!=row["sha256"]:raise ValueError("Test graph hash mismatch")
        pilot_mod = _pilot()
        graph=pilot_mod.load_graph(path)
        raw=pilot_mod.extract_source(graph.source_id,args.data_root,work/"raw.pdb")
        raw=materialize_graph_complex(raw,graph,work/"graph_complex.cif")
        config=pilot_mod.prepare(graph,raw,work/"native.cif",args.sites,pruning=args.pruning,
            seed=args.seeds[0],checkpoint=args.checkpoint,
            antigen_guidance_weight=args.antigen_guidance_weight,
            antigen_proximity_scale=args.antigen_proximity_scale,contact_ca_cutoff=args.contact_ca_cutoff,
            homology_isolation=homology,eligibility_only=args.eligibility_only,
            rotamer_mode=args.rotamer_mode,allowed_residues=frozen_pool)
        result.update(config=config,raw=str(raw))
    except Exception as exc:
        result["prepare_error"]=_preparation_error(
            as_resource_error(exc,device=device) if is_resource_error(exc) else exc)
    if result["prepare_error"] is None:
        try:
            pilot_mod = _pilot()
            config["preparation_changes"].extend(pilot_mod.complete_terminal_oxygen(work/"native.cif"))
            pilot_mod._check_prepared_sites(config,args,work/"native.cif")
        except Exception as exc:
            result["physical_error"]=_preparation_error(
                as_resource_error(exc,device=device) if is_resource_error(exc) else exc)
    atomic_write_json_fsync(work/"preparation_execution.json",dict(
        pid=os.getpid(),device=device,elapsed_seconds=time.time()-started,
        prepare_error=result["prepare_error"],physical_error=result["physical_error"],
        admission="undecided; only parent eligibility decisions admit targets"))
    return result


def _prefetch_preparations(candidates, args, out, homology, metadata, devices, stack,
                          excluded_pdb, train_pdb, cluster_map, train_clusters):
    """Deduplicate first, submit in frozen order, and never decide independence here."""
    if len(devices)<2:return {}
    for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[variable]="1"
    pools=[stack.enter_context(concurrent.futures.ProcessPoolExecutor(
        max_workers=1,mp_context=mp.get_context("spawn"),
        initializer=_initialize_recovery_worker,initargs=(device,))) for device in devices]
    futures={};seen=set()
    for row in candidates:
        pdb=row["pdb_id"].lower()
        if pdb in seen:continue
        seen.add(pdb)
        if (pdb in excluded_pdb or pdb in train_pdb or
                (cluster_map is not None and (pdb not in cluster_map or cluster_map[pdb] in train_clusters))):
            continue
        pool_index=len(futures)%len(pools)
        frozen_pool=(set(metadata.get(pdb,{}).get("eligibility_compatible_residues",[]))
                     if args.pdb_allowlist_file and not args.prepare_only else None)
        futures[pdb]=pools[pool_index].submit(_prepare_candidate_on_device,row,args,
            out/"prepared"/pdb,homology,frozen_pool,devices[pool_index])
    for future in futures.values():stack.callback(future.cancel)
    return futures


def _manifest_graph_path(root: Path, relative: object) -> Path:
    """Resolve a graph-manifest path without permitting directory escape."""
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Graph manifest path must be relative")
    base = root.resolve()
    path = (base / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError(f"Graph manifest path escapes dataset or is missing: {relative}")
    return path


def identity_detail(a: str, b: str, threshold: float = .4) -> dict:
    """Global identity plus the length-ratio coverage gate, as an auditable record.

    Always returns the actual identity value and coverage, never just a boolean
    pass/fail. Alignment: :func:`sequence_identity.nw_identity`."""
    coverage = length_coverage(a, b)
    if coverage < threshold:
        return dict(identity=0., coverage=coverage, length_gated=True)
    return dict(identity=nw_identity(a, b, saturation_message="Alignment saturation"),
                coverage=coverage, length_gated=False)


def _execute_structural_pilot(
    *,
    selected,
    args,
    out,
    streams,
    worker_devices,
    candidates,
    decisions,
    excluded_pdb,
    formal_frozen_execution,
    frozen_target_ids,
    failed_ids_default=None,
):
    """Run recovery benchmarks for selected targets, write summary & report, and return exit code."""
    results=[];failed=[]
    if not args.prepare_only:
        jobs=[]
        for case in selected:
            pdb=case["target"]
            destination=out/"results"/pdb
            # Seeds are keyed by target and repeat, independent of scheduling.
            optimize_seeds=[derive_child_seed(streams["optimize"],"structure",pdb,str(s)) for s in args.seeds]
            measurement_seeds=[derive_child_seed(streams["measurement"],"structure",pdb,str(s)) for s in args.seeds]
            sample_seeds=[derive_child_seed(streams["sample"],"structure",pdb,str(s)) for s in args.seeds]
            job_argv=["--manifest",str(out/"prepared"/pdb/"recovery_manifest.json"),
                    "--out-dir",str(destination),"--solvent-model",args.solvent_model,
                    "--perturbation-mode",args.perturbation_mode,
                    "--perturbation-max-attempts",str(args.perturbation_max_attempts),
                    "--min-perturb-degrees",str(args.min_perturb_degrees),
                    "--max-perturb-degrees",str(args.max_perturb_degrees),
                    "--min-input-heavy-distance",str(args.min_input_heavy_distance),
                    "--seeds",*[str(s) for s in args.seeds],
                    "--optimize-seeds",*[str(s) for s in optimize_seeds],
                    "--measurement-seeds",*[str(s) for s in measurement_seeds],
                    "--sample-seeds",*[str(s) for s in sample_seeds],
                    "--outputs",str(args.outputs),"--max-evals",str(args.max_evals),
                    "--qaoa-depth",str(args.qaoa_depth),
                    "--mixer-type",str(args.mixer_type),
                    "--relax-iterations",str(args.relax_iterations),
                    "--loop-relax-iterations",str(args.loop_relax_iterations),
                    *(["--eval-shots",str(args.eval_shots)] if args.eval_shots else []),
                    *(["--robust-qaoa","--qaoa-restarts",str(args.qaoa_restarts),
                       "--qaoa-objective",args.qaoa_objective,"--cvar-alpha",str(args.cvar_alpha),
                       "--parameter-scale",args.parameter_scale] if args.robust_qaoa else [])]
            jobs.append((pdb,destination,job_argv))
        with contextlib.ExitStack() as stack:
            active_devices=worker_devices[:min(len(jobs),len(worker_devices))]
            (out/"structure_execution.json").write_text(json.dumps(dict(
                requested_workers=args.target_workers,workers_per_gpu=args.workers_per_gpu,
                worker_gpu_assignment=active_devices,targets_submitted=len(jobs),
                cpu_threads_per_worker=1 if len(active_devices)>1 else None,
                openmm_precision=os.environ.get("QP_OPENMM_PRECISION","double"),
                openmm_platform=os.environ.get("QP_OPENMM_PLATFORM","Reference")),
                indent=2)+"\n",encoding="utf-8")
            futures=(_submit_structural_jobs(jobs,active_devices,stack)
                     if len(active_devices)>1 else [(pdb,dest,argv,None) for pdb,dest,argv in jobs])
            for pdb,destination,job_argv,future in futures:
                try:
                    status=(future.result() if future is not None else
                            _run_recovery_on_device(job_argv,args.gpu_devices[0]))
                    metrics_path=destination/"recovery_metrics.csv"
                    if not metrics_path.is_file():
                        raise FileNotFoundError(metrics_path)
                    with metrics_path.open(encoding="utf-8") as metrics_handle:
                        results.extend(csv.DictReader(metrics_handle))
                    if status: failed.append(pdb)
                except Exception as exc:
                    # A device resource limit is not this target's failure (A35).
                    raise_if_resource_error(exc, stage_hint="structural target recovery",
                                            record_path=out/"device_resource_failure.json")
                    failed.append(pdb)
                    with (out/"failures.log").open("a",encoding="utf-8") as f:
                        f.write(pdb+"\n"+traceback.format_exc())
    if results:
        with (out/"real_complex_metrics.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    # Closure bookkeeping: formal validation closes against the IMMUTABLE
    # frozen denominator, not merely the subset that re-passed eligibility.
    # A frozen graph mismatch, re-preparation/eligibility failure, Active-set
    # construction failure, or solver failure therefore remains a failed
    # confirmatory target and can never silently disappear or be replaced.
    selected_ids={case["target"] for case in selected}
    solver_failed=set(failed)
    if formal_frozen_execution:
        frozen_failed=set(frozen_target_ids)-selected_ids
        frozen_failed.update(solver_failed)
        completed_ids=selected_ids-solver_failed
        failed_ids=frozen_failed
        frozen_set_accounting_ok=(
            completed_ids.isdisjoint(failed_ids)
            and completed_ids|failed_ids==set(frozen_target_ids)
        )
        closed=frozen_set_accounting_ok
    else:
        completed_ids=selected_ids-solver_failed
        failed_ids=solver_failed
        frozen_set_accounting_ok=None
        closed=(len(completed_ids)+len(failed_ids)==len(selected_ids))
    completed_targets=len(completed_ids)
    _ablation_atomic_json(out/"run_summary.json", dict(
        examined_candidates=len(decisions), qualifying_pool_size=len(candidates),
        target_cap=args.targets or None, selected_targets=len(selected),
        frozen_target_ids=(sorted(frozen_target_ids) if formal_frozen_execution else None),
        frozen_target_count=(len(frozen_target_ids) if formal_frozen_execution else None),
        structure_experiment_completed_targets=completed_targets,
        structure_experiment_completed_target_ids=sorted(completed_ids),
        structure_experiment_failed_targets=sorted(failed_ids),
        eligibility_failure_categories=dict(Counter(
            d.get("failure_category","eligibility") for d in decisions if d["status"]=="excluded")),
        physical_output_rows_failed=sum(r.get("evaluation_status")!="passed" for r in results),
        physical_control_rows_failed=sum(r.get("control_evaluation_status")!="passed" for r in results),
        frozen_set_accounting_ok=frozen_set_accounting_ok,
        closed=closed))
    coverage_pct = (len(selected)/len(decisions)*100) if decisions else 0.0
    report=["# Real VHH retrospective side-chain recovery pilot", "",
        f"Queue role: {args.queue_role}. Selection order: {args.selection_order}{' (seed '+str(args.selection_seed)+')' if args.selection_order=='seeded_random' else ''}. "
        f"Excluded PDBs: {sorted(excluded_pdb) or 'none'}.",
        f"Target cap: {args.targets or 'unlimited (all qualifying targets)'}; qualifying candidate pool: {len(candidates)}; "
        f"examined {len(decisions)}; selected {len(selected)} (coverage of examined pool: {coverage_pct:.1f}%); "
        f"structural experiment completed {completed_targets}, failed {sorted(failed)}.",
        f"Input is native backbone/pose plus perturbed Active side chains (mode={args.perturbation_mode}). Formal EGNN Active-site selection ranks all chemically movable VHH residues with the shared antigen-guided composite score (EGNN probability plus nearest-antigen proximity); native heavy-atom <8A is no longer an oracle eligibility gate. Contact/distance/CDR/random remain explicit ablation baselines. This is a retrospective native-backbone-conditioned recovery task, not blind docking or CDR-H3 backbone prediction.",
        f"All-atom energy model: {args.solvent_model}. Formal rotamer model: {args.rotamer_mode}. In Dunbrack mode, complete backbone-dependent rotamer chi1..chiN states are constructed at each residue's phi/psi bin; chi1 is expanded by configured sigma offsets and Amber14 single-candidate energies pre-screen 3-6 retained states/site under <=30 variables. Formal multi_chi recovery perturbs all defined Active side-chain chis; chi1-only remains an explicit ablation. Backbone and background remain frozen.",
        "All methods share input/candidates, read budget and relaxation. CPU cost is not equal. Reference structure evaluates accuracy but never selects solver output.",
        f"Independence uses PDB-disjointness, layered sequence screening (VHH {args.vhh_identity_threshold*100:.0f}%, CDR-H3 {args.cdr_h3_identity_threshold*100:.0f}%, antigen {args.antigen_identity_threshold*100:.0f}% with minimum length coverage {args.antigen_min_length_coverage*100:.0f}%) and the supplied family/structure cluster map when present (details in eligibility.json). Development exposure is recorded separately. This remains a retrospective recovery benchmark.",
        "", "| Method | Targets with results | Mean RMSD gain vs input (A) | Mean gain vs relax-only (A) |", "|---|---:|---:|---:|"]
    for method in ("qaoa","sa","uniform","greedy"):
        group=[r for r in results if r["method"]==method and
               r.get("evaluation_status")=="passed" and r.get("control_evaluation_status")=="passed"]
        targets=sorted({r["target"] for r in group})
        if targets:
            gains=[np.mean([float(r["improvement_vs_input"]) for r in group if r["target"]==t]) for t in targets]
            controls=[np.mean([float(r["improvement_vs_relax_only"]) for r in group if r["target"]==t]) for t in targets]
            report.append(f"| {method} | {len(targets)} | {np.mean(gains):.6g} | {np.mean(controls):.6g} |")
    report += ["", f"Descriptive means above use physically accepted method/control rows only; all {len(results)} recorded rows, including failures, remain in real_complex_metrics.csv. Formal inference rejects failed physical acceptance rather than excluding rows.",
        "Eligibility and every exclusion reason are in eligibility.json; no replacement based on solver results. Failed/incomplete targets remain listed. Target means weight seeds within each target first. No significance or quantum advantage is inferred from a small pilot."]
    if args.solvent_model!="vacuum":
        report += ["", f"Energy-model note: {args.solvent_model} implicit solvent is not exactly "
            "pair-decomposable, so its QUBO is a pairwise approximation of the full energy. "
            "Decomposition errors are recorded per case (all_atom_equivalence_max_error / "
            "all_atom_equivalence_rms_error) and per selected structure (qubo_energy_discrepancy_kcal); "
            "all structures are still relaxed and scored with the full energy model."]
    (out/"real_complex_report.md").write_text("\n".join(report),encoding="utf-8")
    print(out/"real_complex_report.md")
    if formal_frozen_execution:
        return int(bool(failed_ids) or not frozen_set_accounting_ok)
    return int(bool(failed) or len(selected)<args.targets)
