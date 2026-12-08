"""XY eigensystem helpers, variable permutation, and CLI runner for qaoa_interface_sampler."""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
try:
    import pennylane as qml
except ModuleNotFoundError:
    qml = None  # type: ignore[assignment]
from nanoqc.qubo.ising import qubo_to_ising
from nanoqc.quantum.instance import QuantumOptimizationInstance


VALID_MIXER_TYPES = ("complete", "strang", "ring", "trotter_ordered")
_FULL_XY_EIGEN_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def _full_xy_eigensystem(width: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cached eigendecomposition of the complete-graph XY generator on ``width`` qubits."""
    cached = _FULL_XY_EIGEN_CACHE.get(width)
    if cached is not None:
        return cached
    dim = 1 << width
    h_full = np.zeros((dim, dim), dtype=np.float64)
    for left in range(width):
        bit_l = 1 << (width - 1 - left)
        for right in range(left + 1, width):
            bit_r = 1 << (width - 1 - right)
            mask = bit_l | bit_r
            for state in range(dim):
                if bool(state & bit_l) != bool(state & bit_r):
                    h_full[state, state ^ mask] += 1.0
    evals, evecs = np.linalg.eigh(h_full)
    _FULL_XY_EIGEN_CACHE[width] = (evals, evecs)
    return evals, evecs


def _ring_pairs(variables: Sequence[int]) -> List[Tuple[int, int]]:
    items = list(variables)
    if len(items) <= 2:
        return [(items[0], items[1])] if len(items) == 2 else []
    return [(items[i], items[(i + 1) % len(items)]) for i in range(len(items))]


def permute_site_variables(
    physical_self: Sequence[float],
    physical_pair: Sequence[Sequence[float]],
    site_to_variables: Mapping[int, Sequence[int]],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, Tuple[int, ...]], np.ndarray]:
    """Randomly permute variable ordering inside every one-hot site register.

    Preserves the exact physical QUBO energy landscape while relabeling variables
    within each register, providing a strict permutation-invariance control.
    """
    self_arr = np.asarray(physical_self, dtype=np.float64)
    pair_arr = np.asarray(physical_pair, dtype=np.float64)
    m = int(self_arr.size)
    sym_pair = np.triu(pair_arr, 1) + np.triu(pair_arr, 1).T
    rng = np.random.default_rng(int(seed))
    old_to_new = np.arange(m, dtype=np.int64)
    new_site_map: Dict[int, Tuple[int, ...]] = {}
    for site, group in sorted(site_to_variables.items()):
        orig = np.asarray(list(group), dtype=np.int64)
        perm = rng.permutation(len(orig))
        for pos_idx, src_var in enumerate(orig):
            old_to_new[int(src_var)] = int(orig[perm[pos_idx]])
        new_site_map[int(site)] = tuple(int(v) for v in orig)
    new_to_old = np.empty(m, dtype=np.int64)
    new_to_old[old_to_new] = np.arange(m, dtype=np.int64)
    new_self = self_arr[new_to_old]
    reindexed = sym_pair[np.ix_(new_to_old, new_to_old)]
    new_pair = np.triu(reindexed, 1)
    return new_self, new_pair, new_site_map, new_to_old


def _format_trace(history: Sequence[float]) -> str:
    """Format a compact convergence trace without hiding the final value."""

    selected = list(enumerate(history, start=1))
    return ", ".join(f"{step}:{energy:.6f}" for step, energy in selected)


def _positive_int(raw: str) -> int:
    """argparse type= callback: a strictly positive integer."""

    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{raw!r} is not an integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{raw!r} must be positive")
    return value


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("robust", "exact"), default="robust",
        help="'robust' (default): budgeted multistart COBYLA over a finite-shot "
             "CVaR objective (optimize_robust / solve_with_measurement_ledger). "
             "'exact': legacy single-start optimizer over the noiseless analytic "
             "expectation value (optimize).",
    )
    parser.add_argument("--iterations", type=_positive_int, default=18,
                         help="max_iterations for --mode exact")
    parser.add_argument("--shots", type=_positive_int, default=1024,
                         help="Shots for the non-robust-mode final sample() call")
    parser.add_argument("--eval-shots", type=_positive_int, default=500,
                         help="Finite measurement shots per COBYLA objective "
                              "evaluation in --mode robust")
    parser.add_argument("--cvar-alpha", type=float, default=0.1,
                         help="CVaR lower-tail quantile in (0, 1] for --mode robust "
                              "(matches this project's --cvar-alpha convention, e.g. "
                              "in batch_benchmark_hard_set.py)")
    parser.add_argument("--restarts", type=_positive_int, default=4,
                         help="COBYLA restarts sharing --max-evals in --mode robust")
    parser.add_argument("--max-evals", type=_positive_int, default=90,
                         help="Total objective-evaluation budget across all restarts "
                              "(including the uniform-state baseline) in --mode robust")
    parser.add_argument("--outputs", type=_positive_int, default=1000,
                         help="Output measurement shots drawn after optimization "
                              "in --mode robust (matches this project's --outputs "
                              "convention)")
    parser.add_argument("--sa-reads", type=_positive_int, default=192)
    parser.add_argument("--sa-sweeps", type=_positive_int, default=600)
    parser.add_argument("--optimizer", choices=("cobyla", "adam"), default="cobyla",
                         help="Optimizer for --mode exact")
    parser.add_argument("--initial-state", choices=("wstate",), default="wstate")
    parser.add_argument("--mixer-type", choices=VALID_MIXER_TYPES, default="complete")
    parser.add_argument("--device", default="lightning.qubit")
    parser.add_argument("--seed", type=int, default=19)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the required two-layer virtual-interface integration test."""
    from nanoqc.qubo.subgraph_to_qubo import InterfaceQUBOBuilder, _virtual_pruned_graph
    from nanoqc.solvers.qaoa_interface_sampler import XYMixerQAOASampler

    args = _build_argument_parser().parse_args(argv)
    if not 0 < args.cvar_alpha <= 1:
        raise SystemExit("--cvar-alpha must lie in (0, 1]")
    graph = _virtual_pruned_graph()
    qubo = InterfaceQUBOBuilder().build(graph)
    sampler = XYMixerQAOASampler(
        qubo.physical_self,
        qubo.physical_pair,
        qubo.site_to_variables,
        p=2,
        shots=args.shots,
        initial_state=args.initial_state,
        device_name=args.device,
        seed=args.seed,
        simulation_mode="subspace" if args.mode == "robust" else "pennylane",
        mixer_type=args.mixer_type,
    )

    # Verify binary and Pauli objectives agree for a deterministic legal state.
    check_state = np.zeros(sampler.num_variables, dtype=np.int8)
    for group in sampler.site_to_variables.values():
        check_state[group[0]] = 1
    spins = 1.0 - 2.0 * check_state
    pauli_energy = float(
        sampler.ising_offset
        + sampler.ising_h @ spins
        + np.einsum("i,ij,j->", spins, sampler.ising_J, spins, optimize=True)
    )
    assert np.isclose(
        sampler.physical_energy(check_state), pauli_energy, atol=1e-8
    ), "Binary-to-Ising conversion changed the physical objective"

    ground = sampler.enumerate_ground_states()

    if args.mode == "robust":
        solved = sampler.solve_with_measurement_ledger(
            max_evals=args.max_evals, restarts=args.restarts,
            cvar_alpha=args.cvar_alpha, eval_shots=args.eval_shots,
            output_shots=args.outputs, ground_state=ground,
        )
        history = solved["history"]
        energy = solved["energy"]
        quantum = solved["quantum_sample"]
        ledger = solved["measurement_ledger"]
        optimizer_success = solved["optimizer_success"]
        termination_reason = solved["termination_reason"]
        optimizer_label = f"COBYLA x{args.restarts} restarts (finite-shot CVaR)"
    else:
        optimized = sampler.optimize(method=args.optimizer, max_iterations=args.iterations)
        history = optimized.history
        energy = optimized.energy
        quantum = sampler.sample(optimized, shots=args.shots, ground_state=ground)
        ledger = None
        optimizer_success = optimized.optimizer_success
        termination_reason = optimized.termination_reason
        optimizer_label = args.optimizer.upper()

    annealing = sampler.simulated_annealing(
        num_reads=args.sa_reads,
        sweeps=args.sa_sweeps,
        ground_state=ground,
    )

    assert quantum.legal_rate == 1.0
    assert sampler.is_legal(annealing.best_state)
    print("XY-Mixer QAOA virtual rotamer benchmark")
    print(f"PennyLane version: {getattr(qml, '__version__', 'unavailable (subspace mode)')}")
    print(
        f"Sites / variables / feasible states: "
        f"{len(sampler.site_to_variables)} / {sampler.num_variables} / "
        f"{ground.configuration_count}"
    )
    print(f"Depth / optimizer: p={sampler.p} / {optimizer_label}")
    print(f"Convergence trace (evaluation:energy): {_format_trace(history)}")
    print(f"Optimized expected physical energy: {energy:.8f}")
    print(f"Exact feasible ground energy:       {ground.energy:.8f}")
    print(f"optimizer_success / termination_reason: {optimizer_success} / {termination_reason}")
    print(f"Measurement legality:              {100.0 * quantum.legal_rate:.2f}%")
    print(
        f"QAOA best / ground success:         {quantum.best_energy:.8f} / "
        f"{100.0 * quantum.ground_state_success_probability:.2f}% "
        f"({quantum.shots} shots)"
    )
    print(
        f"bitstring_entropy (nats) / low_energy_fraction / ground_state_hit: "
        f"{quantum.bitstring_entropy:.4f} / {quantum.low_energy_fraction:.4f} / "
        f"{quantum.ground_state_hit}"
    )
    print(
        f"SA best / ground success:           {annealing.best_energy:.8f} / "
        f"{100.0 * annealing.ground_state_success_probability:.2f}% "
        f"({args.sa_reads} reads)"
    )
    print(f"QAOA best state: {''.join(map(str, quantum.best_states[0]))}")
    print(f"SA best state:   {''.join(map(str, annealing.best_state))}")
    if ledger is not None:
        print(f"Measurement ledger (dict):          {ledger}")
    return 0
