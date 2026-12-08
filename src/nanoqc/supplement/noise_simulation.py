#!/usr/bin/env python3
"""A64a: depolarizing-noise sensitivity of the frozen XY-QAOA (exploratory).

The formal benchmark simulates QAOA exactly in the feasible (one-hot) subspace.
Noise leaves that subspace, so here the identical circuit is simulated on the
full 2^n register, gate by gate in the solver's own order:

* product of local W states (prepared noiselessly; its gates are not modelled);
* per layer, RZ(2*gamma*h_i) on every wire, then IsingZZ(2*gamma*J_ij) in
  (i, j) order, then IsingXY(-2*beta) over each register's pairs, reversed on
  odd layers -- exactly XYMixerQAOASampler._ansatz;
* after every two-qubit gate (ZZ and XY), a two-qubit depolarizing channel of
  probability eps: one of the 15 non-identity Paulis, uniformly.

The channel is sampled by quantum trajectories; averaging |psi|^2 over
trajectories is an unbiased estimate of the noisy output distribution.
Single-qubit gate errors, readout error, idling and crosstalk are not modelled,
so the results are optimistic. The angles are the frozen noiselessly fitted
primary angles; they are not re-optimised under noise.

Outputs are reported raw and after discarding non-one-hot outcomes
(post-selection, a classical check of every register's Hamming weight).

The global white-noise model rho = F rho_ideal + (1-F) I/2^n with
F = (1-eps)^N2q is compared against the trajectories and then applied to every
primary case at each size, with logical and heavy-hex compiled gate counts.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.supplement.noise_simulation", sys.modules[__name__])
from pathlib import Path

import numpy as np

from nanoqc.supplement.common import (
    feasible_ground, output_dir, primary_angles, primary_cases, sampler_from_case, write_csv)

from nanoqc.supplement.noise_circuit_model import (  # noqa: E402,F401
    DEFAULT_COMPILED_TWO_QUBIT_GATES,
    DEFAULT_EPSILONS,
    DEFAULT_READOUT_ERRORS,
    MAX_TRAJECTORY_QUBITS,
    FullRegisterCircuit,
    _CLIQUE_XY_EIGEN_CACHE,
    _clique_xy_eigensystem,
    apply_readout_bitflip,
    estimate_compiled_gate_counts,
    readout_leakage_metrics,
)

def trajectory_metrics(circuit: FullRegisterCircuit, ground_indices: list[int], omega: int,
                       eps: float, trajectories: int, rng: np.random.Generator,
                       ideal: np.ndarray, readout_errors: tuple[float, ...] = DEFAULT_READOUT_ERRORS) -> dict:
    """Noisy distribution by trajectories; error-free trajectories reuse ``ideal``."""
    feasible = circuit.feasible
    ground = np.asarray(ground_indices, dtype=np.int64)
    raw_ground, raw_feasible = [], []
    mean_probs = np.zeros(2 ** circuit.n, dtype=np.float64)
    for _ in range(trajectories):
        errors = circuit.draw_errors(rng, eps) if eps > 0 else {}
        # An error-free trajectory is exactly the ideal circuit.
        probabilities = circuit.run(errors) if errors else ideal
        mean_probs += probabilities
        raw_ground.append(float(probabilities[ground].sum()))
        raw_feasible.append(float(probabilities[feasible].sum()))
    mean_probs /= float(trajectories)
    raw_ground = np.asarray(raw_ground); raw_feasible = np.asarray(raw_feasible)
    mean_ground, mean_feasible = float(raw_ground.mean()), float(raw_feasible.mean())
    post = mean_ground / mean_feasible if mean_feasible > 0 else float("nan")
    uniform = len(ground_indices) / omega
    fidelity = (1.0 - eps) ** circuit.two_qubit_gates
    model = white_noise(float(ideal[ground].sum()), len(ground_indices), omega, circuit.n, fidelity)
    ro_1pct = readout_leakage_metrics(mean_probs, circuit, ground_indices, omega, 0.01)
    ro_2pct = readout_leakage_metrics(mean_probs, circuit, ground_indices, omega, 0.02)
    return dict(
        epsilon=eps, trajectories=trajectories, two_qubit_gates=circuit.two_qubit_gates,
        raw_ground_probability=mean_ground,
        raw_ground_probability_se=float(raw_ground.std(ddof=1) / math.sqrt(trajectories)) if trajectories > 1 else 0.0,
        feasible_probability=mean_feasible,
        postselected_ground_probability=post,
        log10_postselected_amplification=(math.log10(post / uniform) if post > 0 else float("-inf")),
        white_noise_fidelity=fidelity,
        white_noise_raw_ground_probability=model["raw_ground"],
        white_noise_feasible_probability=model["feasible"],
        white_noise_log10_postselected_amplification=model["log10_amplification"],
        ro_01_false_feasible_fraction=ro_1pct["false_feasible_leakage_fraction"],
        ro_01_postselected_ground=ro_1pct["postselected_ground_with_readout"],
        ro_01_m3_mitigated_bound=ro_1pct["m3_mitigated_ground_bound"],
        ro_02_false_feasible_fraction=ro_2pct["false_feasible_leakage_fraction"],
        ro_02_postselected_ground=ro_2pct["postselected_ground_with_readout"],
        ro_02_m3_mitigated_bound=ro_2pct["m3_mitigated_ground_bound"],
    )


def _trajectory_case(task: tuple) -> list[dict]:
    path, sites, epsilons, trajectories, seed = task
    path = Path(path)
    case = json.loads(path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    sampler = sampler_from_case(case)
    circuit = FullRegisterCircuit(sampler, primary_angles(case))
    ground, _, omega = feasible_ground(sampler)
    ground_indices = [circuit.index_of(bits) for bits in ground]
    ideal = circuit.run()
    subspace = np.abs(sampler.subspace_state(primary_angles(case))) ** 2
    ground_set = set(ground)
    noiseless_check = abs(float(ideal[ground_indices].sum()) - float(sum(
        subspace[i] for i, bits in enumerate(sampler.feasible_energy_map())
        if tuple(int(b) for b in bits) in ground_set)))
    if noiseless_check > 1e-9:
        raise AssertionError(f"{path.name}: full-register and subspace simulations disagree ({noiseless_check})")
    rows = []
    for eps in epsilons:
        row = trajectory_metrics(circuit, ground_indices, omega, eps,
                                 1 if eps == 0 else trajectories, rng, ideal)
        row.update(case=path.name, pdb=str(case["config"].get("pdb_id", "")).lower(),
                   active_sites=sites, qubits=circuit.n, mixer_type=sampler.mixer_type,
                   noiseless_subspace_agreement=noiseless_check,
                   trajectory_seed=seed)
        rows.append(row)
    return rows


def white_noise(ideal_ground: float, n_ground: int, omega: int, n_qubits: int, fidelity: float) -> dict:
    """Global depolarizing model; post-selection discards non-one-hot outcomes."""
    dimension = 2.0 ** n_qubits
    raw = fidelity * ideal_ground + (1.0 - fidelity) * n_ground / dimension
    feasible = fidelity + (1.0 - fidelity) * omega / dimension
    post = raw / feasible if feasible > 0 else 0.0
    uniform = n_ground / omega if omega > 0 else 1.0
    ratio = post / uniform if (post > 0 and uniform > 0) else 0.0
    return dict(raw_ground=raw, feasible=feasible, postselected=post,
                log10_amplification=(math.log10(ratio) if ratio > 0 else float("-inf")))


def critical_epsilon(ideal_ground: float, n_ground: int, omega: int, n_qubits: int,
                     two_qubit_gates: float, target_log10: float = 0.0) -> float:
    """Largest eps whose post-selected log10 amplification stays >= target (bisection)."""
    if (not math.isfinite(ideal_ground) or ideal_ground <= 0.0
            or n_ground <= 0 or omega <= 0 or n_ground >= omega or two_qubit_gates <= 0):
        return 0.0

    def amp(eps):
        return white_noise(ideal_ground, n_ground, omega, n_qubits,
                           (1.0 - eps) ** two_qubit_gates)["log10_amplification"]

    if amp(0.0) < target_log10:
        return 0.0
    lo, hi = 0.0, 1.0
    if amp(hi) >= target_log10:
        return 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if amp(mid) >= target_log10 else (lo, mid)
    return lo


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epsilons", type=float, nargs="+", default=list(DEFAULT_EPSILONS))
    parser.add_argument("--trajectory-sites", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--trajectory-cases", type=int, default=10,
                        help="Distinct PDBs per size for trajectory validation (sorted, outcome-blind).")
    parser.add_argument("--trajectories", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--workers", type=int, default=1, help="Spawned processes over trajectory cases.")
    parser.add_argument("--compiled-two-qubit-gates", type=str,
                        default=",".join(f"{k}:{v}" for k, v in DEFAULT_COMPILED_TWO_QUBIT_GATES.items()),
                        help="sites:gates pairs for the heavy-hex white-noise column (A63).")
    args = parser.parse_args(argv)
    if any(not 0.0 <= e < 1.0 for e in args.epsilons) or args.trajectories < 2:
        parser.error("epsilons must lie in [0,1) and trajectories >= 2")
    compiled = {int(k): float(v) for k, v in (item.split(":") for item in args.compiled_two_qubit_gates.split(","))}
    out = output_dir(args.run_dir, "noise")
    rng = np.random.default_rng(args.seed)
    started = time.time()

    # 1) Trajectory validation on the smallest sizes; one independent stream per case.
    tasks = []
    for sites in args.trajectory_sites:
        for path, _ in list(primary_cases(args.run_dir, {sites}))[: args.trajectory_cases]:
            tasks.append((str(path), sites, list(args.epsilons), args.trajectories,
                          int(rng.integers(0, 2**63 - 1))))
    trajectory_rows = []
    if args.workers > 1 and len(tasks) > 1:
        import concurrent.futures, multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
            for rows in pool.map(_trajectory_case, tasks):
                trajectory_rows.extend(rows)
                print(f"[trajectories] {rows[0]['case']} done ({time.time()-started:.0f}s)", flush=True)
    else:
        for task in tasks:
            rows = _trajectory_case(task)
            trajectory_rows.extend(rows)
            print(f"[trajectories] {rows[0]['case']} done ({time.time()-started:.0f}s)", flush=True)
    write_csv(out / "noise_trajectories.csv", trajectory_rows)

    # 2) White-noise model on every primary case and size (plus per-instance compiled table).
    model_rows = []
    compiled_rows = []
    for path, case in primary_cases(args.run_dir, one_per_pdb=False):
        metrics = next(m for m in case["metrics"] if m.get("solver") == "qaoa"
                       and m.get("qaoa_objective") == "cvar" and int(m.get("qaoa_restarts", 0)) == 4
                       and int(m.get("outputs", 0)) == 1000)
        sites = int(case["config"]["active_sites"])
        ideal = float(metrics["exact_ground_probability"])
        registers = [len(v) for v in case["quantum_instance"]["site_to_variables"].values()]
        n_qubits = int(sum(registers))
        omega = int(math.prod(registers))
        sampler = sampler_from_case(case)
        log10_amp = float(metrics.get("log10_ground_amplification_exact", float("nan")))
        if ideal > 0.0 and math.isfinite(log10_amp):
            uniform_ground = ideal / (10.0 ** log10_amp)
            n_ground = max(1, round(uniform_ground * omega))
        else:
            n_ground = max(1, len(sampler.enumerate_ground_states().states))
        logical = float(metrics.get("qaoa_two_qubit_gates"))
        comp = estimate_compiled_gate_counts(case, sampler)
        for label, gates in (("logical", logical), ("heavy_hex_compiled", compiled.get(sites))):
            if gates is None or gates <= 0:
                continue
            row = dict(case=path.name, pdb=str(case["config"].get("pdb_id", "")).lower(),
                       active_sites=sites, qubits=n_qubits, gate_count_model=label,
                       two_qubit_gates=gates, ideal_ground_probability=ideal,
                       critical_epsilon_amplification_1x=critical_epsilon(ideal, n_ground, omega, n_qubits, gates, 0.0),
                       critical_epsilon_amplification_2x=critical_epsilon(ideal, n_ground, omega, n_qubits, gates, math.log10(2.0)),
                       critical_epsilon_amplification_10x=critical_epsilon(ideal, n_ground, omega, n_qubits, gates, 1.0))
            for eps in args.epsilons:
                model = white_noise(ideal, n_ground, omega, n_qubits, (1.0 - eps) ** gates)
                row[f"log10_amplification_eps_{eps:g}"] = model["log10_amplification"]
                row[f"feasible_probability_eps_{eps:g}"] = model["feasible"]
            model_rows.append(row)
        for label, gates in (
            ("all_to_all_compiled", float(comp["all_to_all_two_qubit_gates"])),
            ("heavy_hex_instance", float(comp["heavy_hex_two_qubit_gates"])),
        ):
            if gates <= 0:
                continue
            crow = dict(case=path.name, pdb=str(case["config"].get("pdb_id", "")).lower(),
                        active_sites=sites, qubits=n_qubits, gate_count_model=label,
                        compilation_backend=comp["compilation_backend"], two_qubit_gates=gates,
                        ideal_ground_probability=ideal,
                        critical_epsilon_amplification_1x=critical_epsilon(ideal, n_ground, omega, n_qubits, gates, 0.0),
                        critical_epsilon_amplification_2x=critical_epsilon(ideal, n_ground, omega, n_qubits, gates, math.log10(2.0)),
                        critical_epsilon_amplification_10x=critical_epsilon(ideal, n_ground, omega, n_qubits, gates, 1.0))
            for eps in args.epsilons:
                model = white_noise(ideal, n_ground, omega, n_qubits, (1.0 - eps) ** gates)
                crow[f"log10_amplification_eps_{eps:g}"] = model["log10_amplification"]
                crow[f"feasible_probability_eps_{eps:g}"] = model["feasible"]
            compiled_rows.append(crow)
    write_csv(out / "noise_white_model.csv", model_rows)
    write_csv(out / "noise_compiled_hardware.csv", compiled_rows)
    _write_summary(out, trajectory_rows, model_rows + compiled_rows, args)
    print(f"[noise] done in {time.time()-started:.0f}s -> {out}", flush=True)
    return 0


def _write_summary(out: Path, trajectory_rows: list[dict], model_rows: list[dict], args) -> None:
    lines = ["# A64a Noise sensitivity (exploratory)", "",
             "Frozen noiselessly fitted primary angles (CVaR, 4 restarts, p=2) evaluated under two-qubit "
             "depolarizing noise. W-state preparation, single-qubit gates, readout and idling are noiseless; "
             "results are therefore optimistic. Post-selection discards outcomes that are not one-hot.", "",
             "## Trajectory validation of the white-noise model", "",
             "| Sites | eps | Cases | Mean log10 amplification (trajectories) | Mean log10 amplification (white-noise model) | Mean feasible probability |",
             "|---:|---:|---:|---:|---:|---:|"]
    for sites in sorted({r["active_sites"] for r in trajectory_rows}):
        for eps in args.epsilons:
            rows = [r for r in trajectory_rows if r["active_sites"] == sites and r["epsilon"] == eps]
            if rows:
                lines.append(f"| {sites} | {eps:g} | {len(rows)} | "
                             f"{np.mean([r['log10_postselected_amplification'] for r in rows]):.3f} | "
                             f"{np.mean([r['white_noise_log10_postselected_amplification'] for r in rows]):.3f} | "
                             f"{np.mean([r['feasible_probability'] for r in rows]):.3f} |")
    lines += ["", "## White-noise model over all primary cases", "",
              "| Sites | Gate count | Cases | Mean 2q gates | " +
              " | ".join(f"log10 amp. eps={e:g}" for e in args.epsilons) +
              " | Median eps (1x) | Median eps (2x) | Median eps (10x) |",
              "|---:|---|---:|---:|" + "---:|" * (len(args.epsilons) + 3)]
    for sites in sorted({r["active_sites"] for r in model_rows}):
        for label in ("logical", "all_to_all_compiled", "heavy_hex_instance", "heavy_hex_compiled"):
            rows = [r for r in model_rows if r["active_sites"] == sites and r["gate_count_model"] == label]
            if not rows:
                continue
            cells = [f"{np.mean([r[f'log10_amplification_eps_{e:g}'] for r in rows]):.3f}" for e in args.epsilons]
            lines.append(f"| {sites} | {label} | {len(rows)} | {np.mean([r['two_qubit_gates'] for r in rows]):.0f} | "
                         + " | ".join(cells) +
                         f" | {np.median([r['critical_epsilon_amplification_1x'] for r in rows]):.2e}"
                         f" | {np.median([r['critical_epsilon_amplification_2x'] for r in rows]):.2e}"
                         f" | {np.median([r['critical_epsilon_amplification_10x'] for r in rows]):.2e} |")
    lines += ["", "Exploratory (A64); no hypothesis test; does not change any preregistered result. "
              "Noiseless-subspace agreement of the full-register simulator is asserted per case (<= 1e-9)."]
    (out / "noise_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
