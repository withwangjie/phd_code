"""Per-case runner, export/append persistence, and worker dispatch for research_ablation."""
from __future__ import annotations

import concurrent.futures
import csv
import itertools
import math
import multiprocessing as mp
import os
import time
import traceback
import json
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import torch
from nanoqc.common.device_errors import raise_if_resource_error
from nanoqc.common.repo_io import atomic_write_json_fsync as _ablation_atomic_json
from nanoqc.common.seed_streams import derive_child_seed
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.model.model_egnn_pruning import (
    assert_checkpoint_graph_compatible,
    build_ablation_subgraph,
    load_interface_scorer,
    select_ablation_active,
)
from nanoqc.quantum.resource_estimation import estimate_qaoa_resources
from nanoqc.qubo.subgraph_to_qubo import EnergyCalibration, ForceFieldConfig, InterfaceQUBOBuilder
from nanoqc.solvers.qaoa_interface_sampler import GROUND_ENERGY_TOLERANCE, XYMixerQAOASampler


def _ra():
    from nanoqc.experiments import research_ablation
    return research_ablation


def _ablation_classical_counts(*args, **kwargs):
    return _ra()._ablation_classical_counts(*args, **kwargs)


def _ablation_summarize(*args, **kwargs):
    return _ra()._ablation_summarize(*args, **kwargs)


def _exact_ground_metrics(*args, **kwargs):
    return _ra()._exact_ground_metrics(*args, **kwargs)


def _lookup_transfer_entry(*args, **kwargs):
    return _ra()._lookup_transfer_entry(*args, **kwargs)


def _time_budget_counts(*args, **kwargs):
    return _ra()._time_budget_counts(*args, **kwargs)


def queries_to_solution(*args, **kwargs):
    return _ra().queries_to_solution(*args, **kwargs)


def transfer_key(*args, **kwargs):
    return _ra().transfer_key(*args, **kwargs)


def _ablation_run_case(data: Any, scorer: Any, config: dict, args: Any, artifact: Path) -> list[dict]:
    """One paired instance: same physical objective, candidate set and QUBO for every solver AND every
    outputs/objective/restart combination swept below -- only the output-budget curve and QAOA's own
    objective/restart ablation vary within this one case; pruning/radius/depth/max_evals/seed (the
    shared input and fixed evaluation region) are fixed by ``config`` before any solver runs."""
    begin = time.perf_counter()
    state_policy=("fixed_three_chi1_wells" if args.states_per_site==3
                  else f"fixed_{args.states_per_site}_chi1_coverage")
    config = dict(config, state_policy=state_policy, states_per_site=args.states_per_site)
    active_sites=int(config["active_sites"])
    active = select_ablation_active(
        data, config["pruning"], active_sites, config["seed"], scorer,
        antigen_guidance_weight=args.antigen_guidance_weight,
        antigen_proximity_scale=args.antigen_proximity_scale,
        contact_ca_cutoff=args.contact_ca_cutoff,
    )
    sub = build_ablation_subgraph(data, active, config["radius"])
    force_field = ForceFieldConfig(
        cutoff_angstrom=args.nonbonded_cutoff,
        softcore_delta_angstrom=args.softcore_delta,
        hard_core_fraction=args.hard_core_fraction,
        hard_sphere_penalty=args.hard_sphere_penalty,
        lj_repulsion_cap=args.lj_repulsion_cap,
        lj_attraction_cap=args.lj_attraction_cap,
        coulomb_cap=args.coulomb_cap,
        dielectric_base=args.dielectric_base,
        dielectric_slope=args.dielectric_slope,
        thermal_energy_kcal=args.thermal_energy_kcal,
    )
    calibration = (
        EnergyCalibration.from_json(args.energy_calibration_file)
        if args.energy_calibration_file is not None else EnergyCalibration()
    )
    qubo = InterfaceQUBOBuilder(
        min_variables=args.states_per_site * active_sites,
        max_variables=args.states_per_site * active_sites,
        max_sites=active_sites,
        fixed_chi1_wells=True,
        fixed_states_per_site=args.states_per_site,
        force_field=force_field,
        rotamer_mode=args.rotamer_mode,
        rotamer_library_path=args.rotamer_library,
        rotamer_probability_floor=args.rotamer_probability_floor,
        rotamer_sigma_offsets=args.rotamer_sigma_offsets,
        energy_calibration=calibration,
    ).build(sub)
    if len(qubo.site_to_variables) != active_sites:
        raise ValueError(
            f"Requested {active_sites} active sites but QUBO contains "
            f"{len(qubo.site_to_variables)} rotamer sites; refusing a mislabeled scaling case")
    quantum_instance=qubo.to_quantum_instance()
    # Independent optimize/sample seeds (never the shared perturb/input seed
    # config["seed"] above, and never each other): derived per-case, before
    # this function is ever called, from the master-seed optimize/sample
    # streams keyed by stable case labels (target/pruning/radius/depth/
    # max_evals/seed) -- see _ablation_main. Falls back to config["seed"]
    # only for a config dict built by older/external code that never set
    # these keys, so this stays runnable standalone.
    optimize_seed = config.get("optimize_seed", config["seed"])
    measurement_seed = config.get("measurement_seed", config["seed"])
    sample_seed = config.get("sample_seed", config["seed"])
    mixer_type = str(getattr(args, "mixer_type", "complete") or "complete")
    permute_variables = bool(getattr(args, "permute_variables", False))
    config = dict(config, mixer_type=mixer_type, permute_variables=permute_variables)
    sampler = XYMixerQAOASampler.from_instance(
        quantum_instance, p=config["depth"], seed=optimize_seed,
        shots=args.outputs[0], initial_state="wstate",
        simulation_mode="subspace", device_name="default.qubit",
        mixer_type=mixer_type)
    if permute_variables:
        sampler = sampler.with_permuted_variables(int(optimize_seed))
    built = time.perf_counter()
    truth = sampler.enumerate_ground_states()
    energies = sampler.feasible_energy_map()
    hardness = sampler.compute_instance_hardness()
    oracle_seconds = time.perf_counter()-built
    low_ids = {s for s,e in energies.items() if e <= truth.energy+args.energy_window}
    assert low_ids
    records, raw = [], {}
    last_optimization = {}
    optimizations = {}
    qaoa_cache = {}
    qaoa_exact = {}
    solvers_list = ["qaoa", "sa", "uniform", "greedy"]
    if getattr(args, "include_pt", False):
        solvers_list.append("pt")
    for outputs in args.outputs:
        for solver in solvers_list:
            if solver == "qaoa":
                for qaoa_objective, qaoa_restarts in itertools.product(args.qaoa_objective, args.qaoa_restarts):
                    cache_key=(qaoa_objective,qaoa_restarts)
                    if cache_key not in qaoa_cache:
                        optimize_start=time.perf_counter()
                        opt=sampler.optimize_robust(max_evals=config["max_evals"], restarts=qaoa_restarts,
                            objective=qaoa_objective, cvar_alpha=args.cvar_alpha,
                            parameter_scale=args.parameter_scale, eval_shots=args.eval_shots,
                            optimize_seed=optimize_seed, measurement_seed=measurement_seed)
                        optimization_seconds=time.perf_counter()-optimize_start
                        scale=float(opt.shot_ledger["parameter_scale"])
                        optimization=dict(success=opt.success, message=getattr(opt,"message",None),
                            evaluations=opt.evaluations, history=list(opt.history),
                            gammas=opt.gammas.tolist(), betas=opt.betas.tolist(),
                            # Instance-independent (normalised) angles for parameter transfer.
                            parameter_scale=scale, internal_gammas=(opt.gammas*scale).tolist(),
                            termination_reason=getattr(opt,"termination_reason",None))
                        qaoa_cache[cache_key]=(opt,optimization,optimization_seconds)
                        qaoa_exact[cache_key]=_exact_ground_metrics(
                            sampler, np.concatenate([opt.gammas, opt.betas]), truth)
                    opt,optimization,optimization_seconds=qaoa_cache[cache_key]
                    sample_start=time.perf_counter()
                    sampled=sampler.sample(opt,shots=outputs,ground_state=truth,sample_seed=sample_seed)
                    sampling_seconds=time.perf_counter()-sample_start
                    counts=dict(sampled.counts)
                    last_optimization=optimization
                    elapsed=optimization_seconds+sampling_seconds
                    if sum(counts.values()) != outputs or any(s not in energies for s in counts):
                        raise AssertionError("Sample count or local one-hot constraint violated.")
                    metrics = _ablation_summarize(counts, energies, truth.energy, args.energy_window)
                    metrics.update(queries_to_solution(counts, energies, truth.energy,
                        fixed_units=float(opt.total_opt_shots), units_per_sample=1.0,
                        configuration_count=truth.configuration_count))
                    metrics.update(qaoa_exact[cache_key])
                    # metrics owns outputs: it is the verified measured count.
                    resources=estimate_qaoa_resources(
                        quantum_instance,p=config["depth"],
                        eval_shots=args.eval_shots,max_evals=config["max_evals"],
                        output_shots=outputs,restarts=qaoa_restarts,
                    )
                    records.append(dict(config, solver=solver,
                        method_role="proposed_quantum_method",
                        qaoa_objective=qaoa_objective, qaoa_restarts=qaoa_restarts, eval_shots=args.eval_shots,
                        **metrics, num_bits=quantum_instance.num_qubits,
                        configuration_count=truth.configuration_count,
                        qaoa_parameter_count=resources.parameter_count,
                        qaoa_rz_gates=resources.rz_gates_total,
                        qaoa_zz_gates=resources.zz_gates_total,
                        qaoa_xy_gates=resources.xy_gates_total,
                        # Legacy alias retained for schema compatibility; the
                        # explicit field below is the scientifically correct name.
                        qaoa_two_qubit_gates=resources.two_qubit_gates_total,
                        qaoa_variational_two_qubit_gates=resources.variational_two_qubit_gates_total,
                        qaoa_state_preparation_two_qubit_gates=resources.state_preparation_two_qubit_gates,
                        qaoa_full_circuit_two_qubit_gates=resources.full_circuit_two_qubit_gates,
                        qaoa_gate_accounting_scope=resources.accounting_scope,
                        qaoa_max_measurement_shots=resources.max_measurement_shots,
                        qaoa_total_measurement_shots=opt.total_opt_shots+outputs,
                        solver_seconds=elapsed,
                        optimization_seconds=optimization_seconds,
                        sampling_seconds=sampling_seconds,
                        optimization_reused=(outputs != args.outputs[0]),
                        build_seconds=built-begin, oracle_seconds=oracle_seconds,
                        single_state_energy_queries=None,
                        optimizer_success=optimization.get("success"),
                        optimizer_evaluations=optimization.get("evaluations"),
                        termination_reason=optimization.get("termination_reason"),
                        optimization_energy_start=optimization["history"][0] if optimization.get("history") else None,
                        optimization_energy_end=opt.objective_value,
                        diagnostic_mean_energy_end=opt.energy,
                        total_opt_shots=opt.total_opt_shots))
                    records[-1].update(budget_mode="matched_outputs", budget_seconds=None, budget_overrun_seconds=0.0)
                    key = f"qaoa_obj{qaoa_objective}_restarts{qaoa_restarts}_outputs{outputs}"
                    optimizations[key] = dict(
                        optimization,
                        optimization_seconds=optimization_seconds,
                        reused_across_output_curve=True)
                    raw[key] = [{"bits":"".join(map(str,s)), "count":c} for s,c in sorted(counts.items())]
            else:
                start = time.perf_counter()
                queries = None
                if solver == "sa":
                    # Existing API calls each single-site proposal a sweep. Convert explicitly.
                    proposals = args.sa_passes * len(qubo.site_to_variables)
                    sampled = sampler.simulated_annealing(num_reads=outputs, site_passes=args.sa_passes, seed=sample_seed, ground_state=truth)
                    counts = dict(sampled.counts)
                    queries = outputs*(1+proposals)
                elif solver == "pt":
                    pt_replicas = 8
                    proposals = args.sa_passes * len(qubo.site_to_variables) * pt_replicas
                    sampled = sampler.parallel_tempering(num_reads=outputs, site_passes=args.sa_passes, num_replicas=pt_replicas, seed=sample_seed + 202, ground_state=truth)
                    counts = dict(sampled.counts)
                    queries = outputs * (pt_replicas + proposals)
                else:
                    counts, queries = _ablation_classical_counts(sampler, outputs, sample_seed+101,
                                                        solver=="greedy", args.greedy_passes)
                elapsed = time.perf_counter()-start
                if sum(counts.values()) != outputs or any(s not in energies for s in counts):
                    raise AssertionError("Sample count or local one-hot constraint violated.")
                metrics = _ablation_summarize(counts, energies, truth.energy, args.energy_window)
                metrics.update(queries_to_solution(counts, energies, truth.energy,
                    # >=1 unit/sample: an unevaluated uniform draw cannot be recognised
                    # as a ground state, just as each QAOA output costs one shot.
                    fixed_units=0.0, units_per_sample=max(1.0, float(queries)/float(outputs)),
                    configuration_count=truth.configuration_count))
                # Do not pass outputs twice; _ablation_summarize supplies it.
                records.append(dict(config, solver=solver,
                    method_role="classical_baseline",
                    qaoa_objective=None, qaoa_restarts=None, eval_shots=None,
                    **metrics, num_bits=quantum_instance.num_qubits,
                    configuration_count=truth.configuration_count, solver_seconds=elapsed,
                    optimization_seconds=None, sampling_seconds=None, optimization_reused=None,
                    build_seconds=built-begin, oracle_seconds=oracle_seconds,
                    single_state_energy_queries=queries,
                    optimizer_success=None, optimizer_evaluations=None, termination_reason=None,
                    optimization_energy_start=None, optimization_energy_end=None))
                records[-1].update(budget_mode="matched_outputs", budget_seconds=None, budget_overrun_seconds=0.0)
                raw[f"{solver}_outputs{outputs}"] = [{"bits":"".join(map(str,s)), "count":c} for s,c in sorted(counts.items())]
        transfer = _lookup_transfer_entry(
            getattr(args, "transfer_payload", None),
            depth=config["depth"], active_sites=active_sites,
            mixer_type=mixer_type, pruning=config["pruning"],
        )
        if transfer is not None:
            # Parameter transfer (Brandao et al. 2018; Galda et al. 2021): no
            # per-instance training; angles fitted on training graphs only.
            scale = sampler.parameter_scale(args.parameter_scale)
            parameters = np.concatenate([np.asarray(transfer["internal_gammas"], float) / scale,
                                         np.asarray(transfer["betas"], float)])
            sample_start = time.perf_counter()
            sampled = sampler.sample(parameters, shots=outputs, ground_state=truth, sample_seed=sample_seed+50001)
            counts = dict(sampled.counts)
            if sum(counts.values()) != outputs or any(s not in energies for s in counts):
                raise AssertionError("Sample count or local one-hot constraint violated.")
            metrics = _ablation_summarize(counts, energies, truth.energy, args.energy_window)
            metrics.update(queries_to_solution(counts, energies, truth.energy, fixed_units=0.0,
                units_per_sample=1.0, configuration_count=truth.configuration_count))
            metrics.update(_exact_ground_metrics(sampler, parameters, truth))
            transfer_resources = estimate_qaoa_resources(
                quantum_instance, p=config["depth"],
                eval_shots=None, max_evals=None,
                output_shots=outputs, restarts=None,
            )
            records.append(dict(config, solver="qaoa_transfer", method_role="proposed_quantum_method_transfer",
                qaoa_objective=args.transfer_payload.get("objective"),
                qaoa_restarts=args.transfer_payload.get("restarts"), eval_shots=None,
                **metrics, num_bits=quantum_instance.num_qubits,
                configuration_count=truth.configuration_count,
                qaoa_parameter_count=transfer_resources.parameter_count,
                qaoa_rz_gates=transfer_resources.rz_gates_total,
                qaoa_zz_gates=transfer_resources.zz_gates_total,
                qaoa_xy_gates=transfer_resources.xy_gates_total,
                qaoa_two_qubit_gates=transfer_resources.two_qubit_gates_total,
                qaoa_variational_two_qubit_gates=transfer_resources.variational_two_qubit_gates_total,
                qaoa_state_preparation_two_qubit_gates=transfer_resources.state_preparation_two_qubit_gates,
                qaoa_full_circuit_two_qubit_gates=transfer_resources.full_circuit_two_qubit_gates,
                qaoa_gate_accounting_scope=transfer_resources.accounting_scope,
                qaoa_max_measurement_shots=transfer_resources.max_measurement_shots,
                qaoa_total_measurement_shots=outputs,
                solver_seconds=time.perf_counter()-sample_start,
                optimization_seconds=0.0, sampling_seconds=time.perf_counter()-sample_start,
                optimization_reused=None, build_seconds=built-begin, oracle_seconds=oracle_seconds,
                single_state_energy_queries=None, optimizer_success=None, optimizer_evaluations=0,
                termination_reason="transferred_parameters", total_opt_shots=0,
                transfer_fit_instances=int(transfer.get("n_instances", 0)),
                transfer_fit_training_shots=int(transfer.get("training_shots_total", 0)),
                budget_mode="matched_outputs", budget_seconds=None, budget_overrun_seconds=0.0))
            raw[f"qaoa_transfer_outputs{outputs}"] = [{"bits":"".join(map(str,b)), "count":c} for b,c in sorted(counts.items())]
        if args.time_baselines:
            qaoa_rows_this_output=[
                r for r in records
                if r["solver"]=="qaoa" and r["outputs"]==outputs
                and r.get("qaoa_objective")==args.time_donor_objective
                and r.get("qaoa_restarts")==args.time_donor_restarts
            ]
            if len(qaoa_rows_this_output)!=1:
                raise ValueError(
                    f"Expected exactly one matched-time donor for outputs={outputs}, "
                    f"objective={args.time_donor_objective}, restarts={args.time_donor_restarts}; "
                    f"found {len(qaoa_rows_this_output)}")
            donor_row=qaoa_rows_this_output[0]
            if donor_row.get("termination_reason")!="all_restarts_failed":
                budget=donor_row["solver_seconds"]
                for method in ("sa", "uniform", "greedy"):
                    counts, elapsed, queries = _time_budget_counts(sampler, method, budget,
                        sample_seed+10001, args.sa_passes, args.greedy_passes, ground_state=truth)
                    metrics = _ablation_summarize(counts, energies, truth.energy, args.energy_window)
                    metrics.update(queries_to_solution(counts, energies, truth.energy,
                        fixed_units=0.0, units_per_sample=max(1.0, float(queries)/float(sum(counts.values()))),
                        configuration_count=truth.configuration_count))
                    row = dict(donor_row)
                    row.update(metrics, solver=method+"_time", method_role="classical_baseline",
                        reference_outputs=outputs, solver_seconds=elapsed,
                        qaoa_objective=None, qaoa_restarts=None, eval_shots=None,
                        qaoa_parameter_count=None, qaoa_rz_gates=None, qaoa_zz_gates=None,
                        qaoa_xy_gates=None, qaoa_two_qubit_gates=None,
                        qaoa_variational_two_qubit_gates=None,
                        qaoa_state_preparation_two_qubit_gates=None,
                        qaoa_full_circuit_two_qubit_gates=None,
                        qaoa_gate_accounting_scope=None,
                        qaoa_max_measurement_shots=None, qaoa_total_measurement_shots=None,
                        exact_ground_probability=None, log10_ground_amplification_exact=None,
                        optimization_seconds=None, sampling_seconds=None, optimization_reused=None,
                        single_state_energy_queries=queries, optimizer_success=None,
                        optimizer_evaluations=None, termination_reason=None,
                        optimization_energy_start=None, optimization_energy_end=None,
                        diagnostic_mean_energy_end=None, total_opt_shots=0,
                        budget_mode="matched_time_soft_deadline",
                        budget_seconds=budget, budget_overrun_seconds=max(0., elapsed-budget))
                    records.append(row)
                    raw[f"{method}_time_outputs{outputs}"] = [{"bits":"".join(map(str,b)), "count":c} for b,c in sorted(counts.items())]
    quantum_benchmark_contract={
        "schema":"quantum_classical_benchmark_v1",
        "proposed_method":{
            "name":"xy_qaoa",
            "role":"proposed_quantum_method",
            "mixer_type": mixer_type,
            "permute_variables": permute_variables,
            "simulation_scope":"exact feasible-subspace classical simulation with finite-shot objectives",
        },
        "classical_baselines":["simulated_annealing","greedy","uniform_feasible_sampling"] + (["parallel_tempering"] if getattr(args, "include_pt", False) else []),
        "hardness": hardness,
        "oracle":{
            "name":"exact_feasible_enumeration",
            "role":"retrospective_ground_truth_only",
            "energy":truth.energy,
            "configuration_count":truth.configuration_count,
            "oracle_seconds":oracle_seconds,
        },
    }
    _ablation_atomic_json(artifact, dict(config=config, metrics=records, counts=raw,
        quantum_instance={
            **quantum_instance.manifest(),
            "Q":quantum_instance.Q.tolist(),
            "physical_self":quantum_instance.physical_self.tolist(),
            "physical_pair":quantum_instance.physical_pair.tolist(),
            "site_to_variables":{
                str(site):list(variables)
                for site,variables in quantum_instance.site_to_variables.items()
            },
            "ising_h":quantum_instance.ising_h.tolist(),
            "ising_J":quantum_instance.ising_J.tolist(),
        },
        quantum_benchmark=quantum_benchmark_contract,
        optimization=last_optimization, optimizations=optimizations,
        active_residue_ids=[data.residue_ids[i] for i in active.tolist()],
        frozen_residue_ids=[sub.residue_ids[i] for i in range(sub.num_nodes) if sub.is_frozen_environment[i]],
        physical_self=qubo.physical_self.tolist(), physical_pair=qubo.physical_pair.tolist(),
        site_to_variables=qubo.site_to_variables, variable_map=[vars(r) for r in qubo.variable_map],
        rotamer_state_records=qubo.metadata.get("rotamer_state_records",[]),
        ground_energy=truth.energy, total_seconds=time.perf_counter()-begin,
        scope=("coarse-grained fixed-backbone; classical exact subspace simulation; "
               "matched-output records plus optional matched-time controls; budget_mode disambiguates")))
    return records


def _ablation_export_results(out: Path) -> None:
    """Rebuild CSV from atomic per-case records after interruptions."""
    rows = []
    for path in sorted((out/"cases").glob("*.json")):
        rows.extend(json.loads(path.read_text())["metrics"])
    if not rows:
        return
    temp = out/"metrics.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, out/"metrics.csv")
    report = ["# Exploratory matched-output benchmark", "",
        "Classical simulation of a coarse-grained fixed-backbone model. No structural-accuracy or quantum-speedup claim.",
        "Rows are correlated target × seed × configuration runs, NOT independent proteins.",
        "Compare solvers within an instance. Do not compare raw energies across different prunings/radii.",
        "Exact oracle preprocessing is separately timed. Equal outputs do not mean equal compute budgets.",
        "", f"Completed cases: {len(list((out/'cases').glob('*.json')))}", "",
        "| Solver | Runs | Hit fraction | Mean gap | Low-energy coverage |",
        "|---|---:|---:|---:|---:|"]
    for solver in sorted({r["solver"] for r in rows}):
        group = [r for r in rows if r["solver"]==solver]
        report.append(f"| {solver} | {len(group)} | {np.mean([r['hit'] for r in group]):.4f} | "
                      f"{np.mean([r['gap'] for r in group]):.6g} | {np.mean([r['low_energy_coverage'] for r in group]):.4f} |")
    (out/"summary.md").write_text("\n".join(report), encoding="utf-8")


_ABLATION_SCORER = None
_ABLATION_MODEL_INFO = None


def _ablation_append_results(out: Path, key: str) -> None:
    """Parent-only durable append; atomic case files rebuild CSV after a crash."""
    rows = json.loads((out/"cases"/(key+".json")).read_text(encoding="utf-8"))["metrics"]
    path = out/"metrics.csv"
    new_file = not path.exists()
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if not new_file:
        with path.open(newline="", encoding="utf-8") as handle:
            fields = next(csv.reader(handle))
    # A case may legitimately add a metric column as the pipeline evolves.
    # Rebuild the aggregate with the union schema instead of aborting the run.
    extra = [k for row in rows for k in row if k not in fields]
    if extra:
        existing = list(csv.DictReader(path.open(newline="", encoding="utf-8"))) if path.exists() else []
        fields = list(dict.fromkeys(fields + extra))
        merged = existing + rows
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(merged)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temp, path)
        return
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def _ablation_worker(task: tuple) -> tuple:
    """Own one atomic case file; leave aggregate CSV and failure logs to parent."""
    global _ABLATION_SCORER, _ABLATION_MODEL_INFO
    path, config, args, artifact, key = task
    try:
        torch.set_num_threads(args.omp_threads)
        data = load_graph(path)
        if config["pruning"] == "egnn" and _ABLATION_SCORER is None:
            _ABLATION_SCORER, _ABLATION_MODEL_INFO = load_interface_scorer(
                args.checkpoint, torch_device=torch.device("cpu"), seed=42)
            if _ABLATION_MODEL_INFO.status != "checkpoint_loaded":
                raise ValueError("A trained matching checkpoint is mandatory")
            _ABLATION_SCORER.eval()
        if config["pruning"] == "egnn":
            assert_checkpoint_graph_compatible(
                _ABLATION_MODEL_INFO, data,
                homology_isolation={
                    "vhh_full_chain_identity": args.vhh_identity_threshold,
                    "cdr_h3_identity": args.cdr_h3_identity_threshold,
                    "antigen_identity": args.antigen_identity_threshold,
                    "antigen_min_length_coverage": args.antigen_min_length_coverage,
                },
            )
        config["pdb_id"] = getattr(data, "pdb_id", "")
        _ablation_run_case(data, _ABLATION_SCORER, config, args, artifact)
        return key, config, None
    except Exception as exc:
        raise_if_resource_error(exc, stage_hint="research ablation")
        return key, config, traceback.format_exc()


def _ablation_dispatch(tasks: Iterable[tuple], workers: int) -> Iterable[tuple]:
    """Bound queued work; a crashed process propagates as a systemic failure."""
    if workers == 1:
        for task in tasks:
            yield _ablation_worker(task)
        return
    iterator = iter(tasks)
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = set()
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2 * workers:
                task = next(iterator, None)
                if task is None:
                    exhausted = True
                else:
                    pending.add(pool.submit(_ablation_worker, task))
            if pending:
                done, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    yield future.result()
