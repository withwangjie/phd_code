"""``--research-ablation`` mode: the matched QAOA-vs-classical ablation sweep.

Pruning strategy x radius x size x depth x budget x objective cases, each
sharing one perturbed input and candidate set across solvers, with every
solver's cost recorded so equal output is never read as equal budget. Also
holds time-to-solution accounting and QAOA angle transfer.
"""
from __future__ import annotations
from nanoqc.common.device_errors import raise_if_resource_error

import argparse
import csv
import concurrent.futures
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
import json
import hashlib
from filelock import FileLock
from nanoqc.common.seed_streams import derive_streams, derive_child_seed, save_stream_map, DEFAULT_MASTER_SEED
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence
import numpy as np
import torch
from nanoqc.data.safe_graph_load import load_graph
from tqdm.auto import tqdm
from nanoqc.model.model_egnn_pruning import (  # re-exported: historical import location
    assert_checkpoint_graph_compatible, load_interface_scorer,
)
from nanoqc.solvers.qaoa_interface_sampler import (
    GROUND_ENERGY_TOLERANCE, MAX_QAOA_DEPTH, VALID_MIXER_TYPES, XYMixerQAOASampler,
)
from nanoqc.qubo.subgraph_to_qubo import InterfaceQUBOBuilder, ForceFieldConfig, EnergyCalibration
from nanoqc.quantum.resource_estimation import estimate_qaoa_resources
import itertools
import platform
from collections import Counter, deque
from nanoqc.model.model_egnn_pruning import select_ablation_active, build_ablation_subgraph
from nanoqc.common.repo_io import sha256_file as _ablation_digest, atomic_write_json_fsync as _ablation_atomic_json, repo_path
from nanoqc.experiments.benchmark_common import SHARED_HELPER_MODULES
from nanoqc.experiments.calibration_fit import fit_energy_calibration_csv


def _ablation_classical_counts(sampler: Any, reads: int, seed: int,
                     greedy: bool, max_passes: int) -> tuple[dict, int]:
    """Uniform feasible sampling or fast O(S)-delta multi-start coordinate descent."""
    if greedy:
        counts, evaluations, _, _ = sampler.greedy_search(
            num_reads=reads, max_passes=max_passes, seed=seed
        )
        return counts, evaluations
    rng = np.random.default_rng(seed)
    groups = list(sampler.site_to_variables.values())
    counts: Counter = Counter()
    for _ in range(reads):
        chosen = [int(rng.choice(g)) for g in groups]
        bits = np.zeros(sampler.num_variables, dtype=np.int8)
        bits[chosen] = 1
        counts[tuple(map(int, bits))] += 1
    return dict(counts), 0


QTS_TARGET_CONFIDENCE = 0.99
# A62: read durations used to predict whether one more time-matched read fits.
TIME_BUDGET_READ_WINDOW = 8


def queries_to_solution(counts: dict, energies: dict, ground: float, *,
                        fixed_units: float, units_per_sample: float,
                        configuration_count: Optional[int] = None) -> dict:
    """Abstract time-to-solution under a declared shot/query conversion.

    Following the time-to-solution definition of Ronnow et al. (Science 2014),
    R99 = fixed + c * ln(1-0.99)/ln(1-p), the resources needed to observe a
    ground state at least once with 99% probability. One unit is one
    measurement shot or one single-state energy query by convention, so QAOA
    optimization shots (fixed) and SA per-read energy queries (c) are charged
    alike in this descriptive metric. They are different physical operations;
    this is not hardware-normalized cost or matched total computation.
    p uses the Jeffreys estimate (k+1/2)/(n+1) (Brown, Cai & DasGupta 2001),
    which stays finite for k=0 or k=n; unlike best-of-N gap/hit it does not
    saturate when a baseline always reaches the ground state.
    """
    n = int(sum(counts.values()))
    if n <= 0 or not math.isfinite(fixed_units) or fixed_units < 0 or not math.isfinite(units_per_sample) or units_per_sample <= 0:
        raise ValueError("queries_to_solution needs samples and finite nonnegative resources")
    k = int(sum(c for s, c in counts.items() if abs(energies[s] - ground) <= GROUND_ENERGY_TOLERANCE))
    p = (k + 0.5) / (n + 1.0)
    repetitions = max(1.0, math.log(1.0 - QTS_TARGET_CONFIDENCE) / math.log(1.0 - p))
    total = float(fixed_units) + float(units_per_sample) * repetitions
    execution = float(units_per_sample) * repetitions
    result = dict(ground_hits=k, success_probability_jeffreys=p,
                  resource_fixed_units=float(fixed_units), resource_units_per_sample=float(units_per_sample),
                  queries_to_solution_99=total, log10_qts99=math.log10(total),
                  # Execution-only cost: training/optimization shots excluded
                  # (training vs execution separated as in Shaydulin et al. 2024).
                  queries_to_solution_99_execution=execution,
                  log10_qts99_execution=math.log10(execution))
    if configuration_count is not None:
        if int(configuration_count) <= 0:
            raise ValueError("configuration_count must be positive")
        # Ground-state probability relative to uniform feasible sampling
        # (n_ground/|Omega|); 0 means no concentration beyond random.
        n_ground = sum(1 for e in energies.values() if abs(e - ground) <= GROUND_ENERGY_TOLERANCE)
        result["log10_ground_amplification"] = math.log10(p * int(configuration_count) / max(1, n_ground))
    return result


def load_transfer_parameters(path: Path) -> dict:
    """Read and validate transferred QAOA angles (see fit_qaoa_transfer_parameters)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "qaoa_transfer_parameters_v1" or payload.get("fit_split") != "train":
        raise ValueError("transfer parameters must be qaoa_transfer_parameters_v1 fitted on the train split")
    for key, entry in (payload.get("entries") or {}).items():
        depth = int(entry["depth"])
        if len(entry["internal_gammas"]) != depth or len(entry["betas"]) != depth:
            raise ValueError(f"transfer entry {key} has the wrong number of angles")
        if not all(math.isfinite(float(v)) for v in [*entry["internal_gammas"], *entry["betas"]]):
            raise ValueError(f"transfer entry {key} has non-finite angles")
    return payload


def transfer_key(depth: int, active_sites: int, *, mixer_type: Optional[str] = None,
                 pruning: Optional[str] = None) -> str:
    if mixer_type and pruning:
        return f"m{mixer_type}_p{int(depth)}_sites{int(active_sites)}_{pruning}"
    return f"p{int(depth)}_sites{int(active_sites)}"


def _lookup_transfer_entry(payload: Optional[dict], *, depth: int, active_sites: int,
                           mixer_type: str, pruning: str) -> Optional[dict]:
    if not payload:
        return None
    entries = payload.get("entries") or {}
    for key in (
        transfer_key(depth, active_sites, mixer_type=mixer_type, pruning=pruning),
        transfer_key(depth, active_sites),
    ):
        if key in entries:
            return entries[key]
    return None


def _exact_ground_metrics(sampler: Any, parameters: np.ndarray, truth: Any) -> dict:
    """Noiseless ground-state probability of the QAOA state at given angles.

    Exact subspace amplitudes (a simulator-level algorithm property, not a
    hardware-measurable quantity); amplification is relative to uniform
    feasible sampling, whose ground probability is n_ground/|Omega|.
    """
    amplitudes = sampler.subspace_state(np.asarray(parameters, dtype=float))
    probabilities = np.abs(amplitudes) ** 2
    probabilities = probabilities / probabilities.sum()
    energies = sampler._subspace_energies
    ground = np.abs(energies - energies.min()) <= GROUND_ENERGY_TOLERANCE
    exact = float(probabilities[ground].sum())
    uniform = float(ground.sum()) / float(truth.configuration_count)
    return dict(exact_ground_probability=exact,
                log10_ground_amplification_exact=(math.log10(exact / uniform) if exact > 0 else float("-inf")))


def _ablation_summarize(counts: dict, energies: dict, ground: float, window: float) -> dict:
    """Matched-output metrics; report low-energy mass separately from entropy."""
    n = sum(counts.values())
    low = {s for s, e in energies.items() if e <= ground + window}
    seen_low = low.intersection(counts)
    mass = sum(counts[s] for s in seen_low)
    probs = np.array(list(counts.values()), float) / n
    conditional = np.array([counts[s] / mass for s in seen_low]) if mass else np.array([])
    best = min(energies[s] for s in counts)
    return dict(outputs=n, best_energy=best, gap=max(0., best-ground),
                hit=int(abs(best-ground) <= GROUND_ENERGY_TOLERANCE),
                ground_probability=sum(c for s,c in counts.items() if abs(energies[s]-ground)<=GROUND_ENERGY_TOLERANCE)/n,
                legal_rate=1.0, entropy=float(-sum(probs*np.log(probs))),
                low_energy_mass=mass/n, low_energy_coverage=len(seen_low)/len(low),
                low_energy_conditional_entropy=float(-sum(conditional*np.log(conditional))) if mass else None,
                unique_states=len(counts))


from nanoqc.experiments.ablation_case_runner import (  # noqa: E402,F401
    _ABLATION_MODEL_INFO,
    _ABLATION_SCORER,
    _ablation_append_results,
    _ablation_dispatch,
    _ablation_export_results,
    _ablation_run_case,
    _ablation_worker,
)

def _ablation_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Matched-output research ablations on the existing coarse-grained model.")
    parser.add_argument("--input-dir", type=Path, default=Path("dataset_clean_500/graphs/test_snac_hard"))
    parser.add_argument("--checkpoint", type=Path, default=Path("quantum-protein/checkpoints_500/best_egnn_pruning.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmark_results_ablation"))
    parser.add_argument("--fit-energy-calibration-csv", type=Path)
    parser.add_argument("--fit-energy-calibration-out", type=Path)
    parser.add_argument("--calibration-ridge-alpha", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--master-seed", type=int, default=DEFAULT_MASTER_SEED,
        help="Derives independent, saved, per-case optimize/sample sub-seeds (see seed_streams.py) -- "
             "NEVER the same as --seeds, which are the shared perturb/site-selection repeat identities.")
    parser.add_argument("--pruning", nargs="+", choices=["egnn","contact","distance","cdr","random"], default=["egnn","contact","random"])
    parser.add_argument("--radii", type=float, nargs="+", default=[6.,10.])
    parser.add_argument("--depths", type=int, nargs="+", default=[1,2,3])
    parser.add_argument("--max-evals", type=int, nargs="+", default=[90,300])
    parser.add_argument("--active-sites", type=int, nargs="+", default=[6],
        help="Active-site scaling axis. Each value defines a separate paired QUBO case family.")
    parser.add_argument("--states-per-site", type=int, default=3,
        help="Fixed retained rotamers per site (3..6), covering all three chi1 wells.")
    parser.add_argument("--vhh-identity-threshold", type=float, default=0.80)
    parser.add_argument("--cdr-h3-identity-threshold", type=float, default=0.50)
    parser.add_argument("--antigen-identity-threshold", type=float, default=0.30)
    parser.add_argument("--antigen-min-length-coverage", type=float, default=0.70)
    parser.add_argument("--antigen-guidance-weight", type=float, default=0.25,
        help="Blend weight for label-free nearest-antigen proximity in EGNN site ranking.")
    parser.add_argument("--antigen-proximity-scale", type=float, default=6.0,
        help="Exponential decay length in Angstrom for nearest-antigen proximity.")
    parser.add_argument("--contact-ca-cutoff", type=float, default=8.0,
        help="C-alpha distance cutoff in Angstrom for the contact-count baseline.")
    parser.add_argument("--nonbonded-cutoff", type=float, default=8.0)
    parser.add_argument("--softcore-delta", type=float, default=0.5)
    parser.add_argument("--hard-core-fraction", type=float, default=0.72)
    parser.add_argument("--hard-sphere-penalty", type=float, default=25.0)
    parser.add_argument("--lj-repulsion-cap", type=float, default=50.0)
    parser.add_argument("--lj-attraction-cap", type=float, default=5.0)
    parser.add_argument("--coulomb-cap", type=float, default=20.0)
    parser.add_argument("--dielectric-base", type=float, default=4.0)
    parser.add_argument("--dielectric-slope", type=float, default=2.0)
    parser.add_argument("--thermal-energy-kcal", type=float, default=0.593)
    parser.add_argument("--rotamer-mode", choices=("legacy","dunbrack2010","pyrosetta_dun10"), default="dunbrack2010")
    parser.add_argument("--rotamer-library", type=Path)
    parser.add_argument("--rotamer-probability-floor", type=float, default=1e-4)
    parser.add_argument("--rotamer-sigma-offsets", type=float, nargs="+", default=[-1.0,0.0,1.0])
    parser.add_argument("--energy-calibration-file", type=Path)
    parser.add_argument("--require-calibrated-energy", action="store_true")
    parser.add_argument("--outputs", type=int, nargs="+", default=[1000],
        help="Output-budget curve (e.g. 10 30 100 300 1000): each value is a fully matched-output "
             "comparison across all four solvers, so equal-output at one budget is never conflated "
             "with equal-output at a different budget, and neither is conflated with equal total "
             "compute -- see solver_seconds/oracle_seconds/single_state_energy_queries per row.")
    parser.add_argument("--qaoa-objective", nargs="+", choices=("mean","cvar"), default=["cvar"],
        help="QAOA optimizer objective ablation dimension (mean vs CVaR low-energy tail).")
    parser.add_argument("--qaoa-restarts", type=int, nargs="+", default=[4],
        help="QAOA multistart ablation dimension (1 = single-start, N = N-start COBYLA sharing one "
             "--max-evals budget per case, per optimize_robust's own documented budget sharing).")
    parser.add_argument("--cvar-alpha", type=float, default=.1)
    parser.add_argument("--eval-shots", type=int, default=500,
        help="Finite measurement shots per objective evaluation inside optimize_robust (never the "
             "exact analytic expectation) -- the NISQ-realistic finite-shot CVaR/mean estimate.")
    parser.add_argument("--parameter-scale", choices=("max_coefficient","feasible_iqr"), default="max_coefficient")
    parser.add_argument("--mixer-type", choices=VALID_MIXER_TYPES, default="complete",
        help="XY mixer ansatz: complete (permutation-invariant exact), strang, ring, or trotter_ordered.")
    parser.add_argument("--permute-variables", action="store_true",
        help="Randomly permute intra-site variable indices per case as an invariance control.")
    parser.add_argument("--include-pt", action="store_true",
        help="Include replica-exchange Parallel Tempering ('pt') matched-output baseline rows.")
    parser.add_argument("--transfer-parameters", type=Path, default=None,
                        help="qaoa_transfer_parameters_v1 JSON fitted on TRAINING graphs; adds untrained "
                             "'qaoa_transfer' rows sampled at the transferred angles.")
    parser.add_argument("--time-baselines", action="store_true", help="Add classical restart baselines using QAOA solver wall time; record soft-deadline overrun.")
    parser.add_argument("--time-donor-objective", choices=("mean","cvar"), default="cvar")
    parser.add_argument("--time-donor-restarts", type=int, default=4)
    parser.add_argument("--sa-passes", type=int, default=100)
    parser.add_argument("--greedy-passes", type=int, default=50)
    parser.add_argument("--energy-window", type=float, default=2.)
    parser.add_argument("--max-targets", type=int, default=0)
    parser.add_argument("--target-selection-seed", type=int, default=None,
        help="When --max-targets is positive, deterministically shuffle the sorted input graphs before truncation.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--omp-threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.fit_energy_calibration_csv is not None:
        if args.fit_energy_calibration_out is None:
            parser.error("--fit-energy-calibration-out is required with --fit-energy-calibration-csv")
        payload=fit_energy_calibration_csv(
            args.fit_energy_calibration_csv,args.fit_energy_calibration_out,args.calibration_ridge_alpha
        )
        print(json.dumps(payload,indent=2,sort_keys=True))
        return 0
    if (not args.active_sites or any(site < 4 or site > 10 for site in args.active_sites)
            or len(args.active_sites) != len(set(args.active_sites))
            or args.states_per_site not in (3,4,5,6)
            or any(site * args.states_per_site > 30 for site in args.active_sites)
            or any(not 0.0 < value <= 1.0 for value in (
                args.vhh_identity_threshold, args.cdr_h3_identity_threshold,
                args.antigen_identity_threshold, args.antigen_min_length_coverage))
            or not 0.0 <= args.antigen_guidance_weight <= 1.0
            or min(*args.outputs, args.sa_passes, args.greedy_passes, *args.max_evals) <= 0
            or min(args.qaoa_restarts) <= 0 or args.eval_shots <= 0):
        parser.error("Require unique active-site values in 4..10, antigen-guidance-weight in [0,1], and positive budgets.")
    positive_scientific = (
        args.antigen_proximity_scale, args.contact_ca_cutoff, args.nonbonded_cutoff,
        args.softcore_delta, args.hard_core_fraction, args.hard_sphere_penalty,
        args.lj_repulsion_cap, args.lj_attraction_cap, args.coulomb_cap,
        args.dielectric_base, args.thermal_energy_kcal,
    )
    if any((not math.isfinite(v)) or v <= 0 for v in positive_scientific):
        parser.error("Scientific distance/energy parameters must be positive and finite.")
    if not math.isfinite(args.dielectric_slope) or args.dielectric_slope < 0:
        parser.error("dielectric-slope must be finite and nonnegative.")
    if args.time_baselines:
        if args.time_donor_objective not in args.qaoa_objective:
            parser.error("--time-donor-objective must be included in --qaoa-objective")
        if args.time_donor_restarts not in args.qaoa_restarts:
            parser.error("--time-donor-restarts must be included in --qaoa-restarts")
    if args.rotamer_mode=="dunbrack2010" and (args.rotamer_library is None or not args.rotamer_library.is_file()):
        parser.error("--rotamer-library must point to ALL.bbdep.rotamers.lib in dunbrack2010 mode")
    if not 0.0 < args.rotamer_probability_floor < 1.0 or not args.rotamer_sigma_offsets:
        parser.error("Invalid rotamer probability floor or sigma offsets")
    if args.require_calibrated_energy and (args.energy_calibration_file is None or not args.energy_calibration_file.is_file()):
        parser.error("--require-calibrated-energy requires an existing --energy-calibration-file")
    if any(not math.isfinite(r) or r<=0 for r in args.radii) or any(not 1<=p<=MAX_QAOA_DEPTH for p in args.depths):
        parser.error(f"Require positive finite radii and depths in 1..{MAX_QAOA_DEPTH}.")
    if args.max_targets < 0 or args.energy_window < 0 or not math.isfinite(args.energy_window):
        parser.error("Invalid target limit or energy window.")
    if args.workers < 1 or args.omp_threads < 1:
        parser.error("workers and omp-threads must be positive")
    args.transfer_payload = None
    if args.transfer_parameters is not None:
        args.transfer_payload = load_transfer_parameters(args.transfer_parameters)
        if args.transfer_payload["parameter_scale_mode"] != args.parameter_scale:
            parser.error("--transfer-parameters were fitted with a different --parameter-scale")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(args.omp_threads)
    torch.set_num_threads(args.omp_threads)
    files = sorted(args.input_dir.glob("*.pt"))
    if args.max_targets:
        if args.target_selection_seed is not None:
            rng=np.random.default_rng(args.target_selection_seed)
            order=rng.permutation(len(files))
            files=[files[int(i)] for i in order[:args.max_targets]]
        else:
            files = files[:args.max_targets]
    if not files:
        parser.error("No input graphs.")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out/".lock"), timeout=0):
        provenance = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            input_sha256={str(p.resolve()):_ablation_digest(p) for p in files},
            code_sha256={n:_ablation_digest(repo_path(n)) for n in
                ("model_egnn_pruning.py","subgraph_to_qubo.py","qaoa_interface_sampler.py","batch_benchmark_hard_set.py",
                 *SHARED_HELPER_MODULES)},
            checkpoint_sha256=_ablation_digest(args.checkpoint) if "egnn" in args.pruning and args.checkpoint.exists() else None,
            transfer_parameters_sha256=(_ablation_digest(args.transfer_parameters) if args.transfer_parameters else None),
            python=sys.version, numpy=np.__version__, torch=torch.__version__, platform=platform.platform(),
            pennylane=__import__("pennylane").__version__, scipy=__import__("scipy").__version__)
        manifest = out/"run_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != provenance:
            raise ValueError("Output provenance differs; use a new --out-dir.")
        _ablation_atomic_json(manifest, provenance)
        streams = derive_streams(args.master_seed)
        save_stream_map(out/"seed_streams.json", args.master_seed, streams)
        (out/"cases").mkdir(exist_ok=True)
        scorer = None
        if "egnn" in args.pruning:
            scorer, status = load_interface_scorer(args.checkpoint, torch_device=torch.device("cpu"), seed=42)
            if status.status != "checkpoint_loaded":
                raise ValueError("A trained matching checkpoint is mandatory; no random fallback.")
            assert_checkpoint_graph_compatible(
                status, load_graph(files[0]),
                homology_isolation={
                    "vhh_full_chain_identity": args.vhh_identity_threshold,
                    "cdr_h3_identity": args.cdr_h3_identity_threshold,
                    "antigen_identity": args.antigen_identity_threshold,
                    "antigen_min_length_coverage": args.antigen_min_length_coverage,
                },
            )
            scorer.eval()
        _ablation_export_results(out)
        # Treat repeated CLI values as one grid point.  Artifact keys are
        # intentionally content-addressed, so counting duplicate tuples would
        # otherwise make completion impossible even though every artifact exists.
        settings = list(dict.fromkeys(itertools.product(
            args.pruning,args.radii,args.depths,args.max_evals,args.active_sites,args.seeds)))
        total_planned = len(files)*len(settings)
        failed_keys_path = out/"failed_case_keys.json"
        failed_keys = set(json.loads(failed_keys_path.read_text())) if failed_keys_path.exists() else set()
        failed = 0
        tasks = []
        for path, setting in itertools.product(files, settings):
            config = dict(target=path.stem, pdb_id=path.stem,
                          pruning=setting[0], radius=setting[1],
                          depth=setting[2], max_evals=setting[3],
                          active_sites=setting[4], seed=setting[5])
            labels = ("ablation", config["target"], config["pruning"], str(config["radius"]),
                      str(config["depth"]), str(config["max_evals"]),
                      str(config["active_sites"]), str(config["seed"]))
            for stream in ("optimize", "measurement", "sample"):
                config[stream+"_seed"] = derive_child_seed(streams[stream], *labels)
            key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
            artifact = out/"cases"/(key+".json")
            if artifact.exists():
                failed_keys.discard(key)
                continue
            tasks.append((path, config, args, artifact, key))
        for key, config, error in tqdm(_ablation_dispatch(tasks, args.workers),
                                      total=len(tasks), desc="Pending ablation cases"):
            if error is None:
                failed_keys.discard(key)
                _ablation_append_results(out, key)
            else:
                failed += 1
                failed_keys.add(key)
                with (out/"failed_cases.log").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(config)+"\n"+error+"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            _ablation_atomic_json(failed_keys_path, sorted(failed_keys))
        _ablation_atomic_json(failed_keys_path, sorted(failed_keys))
        _ablation_export_results(out)
        cases_completed_total = len(list((out/"cases").glob("*.json")))
        failures_total = len(failed_keys)
        gap = total_planned - cases_completed_total - failures_total
        # "Closed" per requirement #5: every planned case is accounted for
        # as EITHER a completed artifact OR an entry in the failure list --
        # never inferred from returncode or from any single file's mere
        # existence. A per-instance failure is expected and does not by
        # itself mean the stage failed; an unclosed gap (a case neither
        # completed nor recorded as failed -- e.g. the process was killed
        # mid-case) does.
        summary = dict(total_cases_planned=total_planned, cases_completed_total=cases_completed_total,
            failures_total=failures_total, gap=gap, closed=(gap==0),
            failures_this_invocation=failed)
        _ablation_atomic_json(out/"run_summary.json", summary)
        print(f"Results: {out}; failures this invocation: {failed}; "
              f"planned={total_planned} completed={cases_completed_total} failed_total={failures_total} closed={summary['closed']}")
        return 1 if (failed or not summary["closed"]) else 0



def _time_budget_counts(sampler: Any, method: str, seconds: float, seed: int,
                        sa_passes: int, greedy_passes: int,
                        ground_state: Any = None) -> tuple[dict, float, int]:
    """Independent restarts to a soft wall deadline, checked between complete reads.

    Includes solver call/setup overhead. A further read starts only if, at the
    longest of the last few read durations, it would finish by the deadline,
    so a read is not started that is predictably going to overshoot (A62).
    The first read always runs. Any remaining overrun (a slower read than
    recently observed) is recorded, never silently presented as strict
    equal-time computation; the unused remainder is at most about one read.
    """
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("Time budget must be positive and finite")
    if method not in ("sa", "uniform", "greedy"):
        raise ValueError("Unknown baseline")
    truth = (
        ground_state
        if ground_state is not None
        else (sampler.enumerate_ground_states() if hasattr(sampler, "enumerate_ground_states") else None)
    )
    start = time.perf_counter()
    counts: Counter = Counter()
    queries, restart = 0, 0
    recent: deque = deque(maxlen=TIME_BUDGET_READ_WINDOW)
    while not counts or time.perf_counter()-start+max(recent) <= seconds:
        read_start = time.perf_counter()
        if method == "sa":
            sa_kwargs: Dict[str, Any] = dict(num_reads=1, site_passes=sa_passes, seed=seed+restart)
            if truth is not None:
                sa_kwargs["ground_state"] = truth
            result = sampler.simulated_annealing(**sa_kwargs)
            current = result.counts
            used = 1 + sa_passes*len(sampler.site_to_variables)
        else:
            current, used = _ablation_classical_counts(sampler, 1, seed+restart,
                                                       method == "greedy", greedy_passes)
            # Uniform draws need one objective query each for best-energy search.
            if method == "uniform":
                for bits in current:
                    sampler.physical_energy(bits)
                used = 1
        counts.update(current)
        queries += used
        restart += 1
        recent.append(time.perf_counter()-read_start)
    return dict(counts), time.perf_counter()-start, queries
