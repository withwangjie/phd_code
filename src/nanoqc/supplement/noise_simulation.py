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
import time
from pathlib import Path

import numpy as np

from nanoqc.supplement.common import (
    feasible_ground, output_dir, primary_angles, primary_cases, sampler_from_case, write_csv)

DEFAULT_EPSILONS = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
DEFAULT_READOUT_ERRORS = (0.0, 0.005, 0.01, 0.02, 0.05)
# A63 heavy-hex fallback (mean two-qubit gates when Qiskit transpilation is unavailable).
DEFAULT_COMPILED_TWO_QUBIT_GATES = {4: 259.0, 6: 802.3, 8: 1235.3, 10: 1641.0}
MAX_TRAJECTORY_QUBITS = 20

_CLIQUE_XY_EIGEN_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _clique_xy_eigensystem(dim_qubits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (eigenvalues, eigenvectors) of sum_{u<v} (X_u X_v + Y_u Y_v)/2 on dim_qubits."""
    cached = _CLIQUE_XY_EIGEN_CACHE.get(dim_qubits)
    if cached is not None:
        return cached
    dim = 1 << dim_qubits
    mat = np.zeros((dim, dim), dtype=np.float64)
    for u in range(dim_qubits):
        for v in range(u + 1, dim_qubits):
            bu = 1 << (dim_qubits - 1 - u)
            bv = 1 << (dim_qubits - 1 - v)
            for idx in range(dim):
                if bool(idx & bu) != bool(idx & bv):
                    mat[idx, idx ^ bu ^ bv] += 1.0
    vals, vecs = np.linalg.eigh(mat)
    _CLIQUE_XY_EIGEN_CACHE[dim_qubits] = (vals, vecs)
    return vals, vecs


class FullRegisterCircuit:
    """The solver's XY-QAOA circuit as an explicit gate list on n qubits."""

    def __init__(self, sampler, parameters: np.ndarray):
        self.n = int(sampler.num_variables)
        if self.n > MAX_TRAJECTORY_QUBITS:
            raise ValueError(f"Trajectory simulation is limited to {MAX_TRAJECTORY_QUBITS} qubits")
        self.p = int(sampler.p)
        self.mixer_type = str(getattr(sampler, "mixer_type", "complete"))
        parameters = np.asarray(parameters, dtype=float)
        if parameters.shape != (2 * self.p,):
            raise ValueError("Expected 2*p parameters")
        tol = sampler.coefficient_tolerance
        h = np.asarray(sampler.ising_h, dtype=float)
        J = np.asarray(sampler.ising_J, dtype=float)
        self.groups = [list(g) for g in sampler.site_to_variables.values()]
        self.gates: list[tuple] = []
        self._gate_two_qubit_slots: list[list[tuple[int, int]]] = []
        for layer in range(self.p):
            gamma, beta = parameters[layer], parameters[self.p + layer]
            for wire in range(self.n):
                if abs(h[wire]) > tol:
                    self.gates.append(("rz", (wire,), 2.0 * gamma * h[wire]))
                    self._gate_two_qubit_slots.append([])
            for left in range(self.n):
                for right in range(left + 1, self.n):
                    if abs(J[left, right]) > tol:
                        self.gates.append(("zz", (left, right), 2.0 * gamma * J[left, right]))
                        self._gate_two_qubit_slots.append([(left, right)])
            for site, group in sampler.site_to_variables.items():
                pairs = [(a, b) for pair_site, a, b in sampler._mixer_pairs if pair_site == site]
                if self.mixer_type == "complete":
                    if len(group) >= 2:
                        slots = [(group[i], group[j]) for i in range(len(group)) for j in range(i + 1, len(group))]
                        self.gates.append(("xy", tuple(group), -2.0 * beta))
                        self._gate_two_qubit_slots.append(slots)
                elif self.mixer_type == "strang":
                    for a, b in pairs:
                        self.gates.append(("xy", (a, b), -1.0 * beta))
                        self._gate_two_qubit_slots.append([(a, b)])
                    for a, b in reversed(pairs):
                        self.gates.append(("xy", (a, b), -1.0 * beta))
                        self._gate_two_qubit_slots.append([(a, b)])
                else:
                    if layer % 2:
                        pairs.reverse()
                    for a, b in pairs:
                        self.gates.append(("xy", (a, b), -2.0 * beta))
                        self._gate_two_qubit_slots.append([(a, b)])
        self.two_qubit_gates = sum(len(slots) for slots in self._gate_two_qubit_slots)
        # z_i = +1 for bit 0, -1 for bit 1; wire 0 is the most significant bit.
        index = np.arange(2 ** self.n, dtype=np.int64)
        self.bits = ((index[:, None] >> (self.n - 1 - np.arange(self.n))) & 1).astype(np.int8)
        self.z = (1 - 2 * self.bits).astype(np.float64)
        self.feasible = np.all(
            [self.bits[:, g].sum(axis=1) == 1 for g in self.groups], axis=0)

    def initial_state(self) -> np.ndarray:
        state = np.zeros(2 ** self.n, dtype=np.complex128)
        state[self.feasible] = 1.0
        return state / math.sqrt(float(self.feasible.sum()))

    def index_of(self, bits) -> int:
        return int("".join(str(int(b)) for b in bits), 2)

    # --- gate kernels on a flat statevector -----------------------------
    def _tensor(self, state):
        return state.reshape((2,) * self.n)

    def apply(self, state: np.ndarray, gate: tuple) -> np.ndarray:
        kind, wires, angle = gate
        if kind == "rz":
            return state * np.exp(-0.5j * angle * self.z[:, wires[0]])
        if kind == "zz":
            a, b = wires
            return state * np.exp(-0.5j * angle * self.z[:, a] * self.z[:, b])
        if len(wires) == 2:
            a, b = wires
            t = self._tensor(state).copy()
            index01 = [slice(None)] * self.n; index01[a] = 0; index01[b] = 1
            index10 = [slice(None)] * self.n; index10[a] = 1; index10[b] = 0
            s01, s10 = t[tuple(index01)].copy(), t[tuple(index10)].copy()
            c, s = math.cos(angle / 2.0), math.sin(angle / 2.0)
            t[tuple(index01)] = c * s01 + 1j * s * s10
            t[tuple(index10)] = c * s10 + 1j * s * s01
            return t.reshape(-1)
        d = len(wires)
        vals, vecs = _clique_xy_eigensystem(d)
        unitary = (vecs * np.exp(0.5j * angle * vals)) @ vecs.T
        t = self._tensor(state)
        other = [ax for ax in range(self.n) if ax not in wires]
        perm = list(wires) + other
        inv_perm = np.argsort(perm)
        t_perm = np.transpose(t, perm).reshape(1 << d, -1)
        out = (unitary @ t_perm).reshape((2,) * self.n)
        return np.transpose(out, inv_perm).reshape(-1)

    def pauli(self, state: np.ndarray, wire: int, label: str) -> np.ndarray:
        if label == "I":
            return state
        out = state
        if label in ("Z", "Y"):
            out = out * self.z[:, wire]
        if label in ("X", "Y"):
            out = np.flip(self._tensor(out), axis=wire).reshape(-1)
        return out  # Y up to a global phase, irrelevant to probabilities

    def draw_errors(self, rng: np.random.Generator, eps: float) -> dict[int, list[tuple[tuple[int, int], int]] | int]:
        """Gate index -> list of ((wire_a, wire_b), pauli_code 1..15) for each 2Q gate slot."""
        out: dict[int, list[tuple[tuple[int, int], int]] | int] = {}
        flat_slots: list[tuple[int, tuple[int, int]]] = [
            (gate_idx, pair)
            for gate_idx, slots in enumerate(self._gate_two_qubit_slots)
            for pair in slots
        ]
        if not flat_slots or eps <= 0.0:
            return out
        hit = np.flatnonzero(rng.random(len(flat_slots)) < eps)
        if hit.size == 0:
            return out
        codes = rng.integers(1, 16, size=int(hit.size))
        for pos, code in zip(hit.tolist(), codes.tolist()):
            gate_idx, pair = flat_slots[pos]
            out.setdefault(gate_idx, []).append((pair, int(code)))  # type: ignore[union-attr]
        return out

    def _apply_gate_errors(self, state: np.ndarray, wires: tuple[int, ...], error_spec) -> np.ndarray:
        labels = ("I", "X", "Y", "Z")
        if isinstance(error_spec, int):
            if error_spec:
                state = self.pauli(state, wires[0], labels[error_spec // 4])
                state = self.pauli(state, wires[1], labels[error_spec % 4])
            return state
        for pair, code in error_spec:
            state = self.pauli(state, pair[0], labels[code // 4])
            state = self.pauli(state, pair[1], labels[code % 4])
        return state

    def _diagonal_term(self, gate: tuple) -> np.ndarray:
        kind, wires, angle = gate
        if kind == "rz":
            return angle * self.z[:, wires[0]]
        return angle * self.z[:, wires[0]] * self.z[:, wires[1]]

    def _segments(self) -> list[tuple[int, int, np.ndarray]]:
        """Maximal runs of diagonal gates with their cached total phase."""
        if not hasattr(self, "_segment_cache"):
            segments, position = [], 0
            while position < len(self.gates):
                if self.gates[position][0] == "xy":
                    position += 1
                    continue
                first = position
                total = np.zeros(2 ** self.n, dtype=np.float64)
                while position < len(self.gates) and self.gates[position][0] != "xy":
                    total += self._diagonal_term(self.gates[position]); position += 1
                segments.append((first, position, total))
            self._segment_cache = segments
        return self._segment_cache

    def run(self, errors: dict[int, int] | None = None) -> np.ndarray:
        """Gate by gate in the solver's order; Pauli errors after two-qubit gates.

        Diagonal gates commute, so each run of them is applied as one phase,
        cached when the run has no error and split at each error otherwise.
        """
        state = self.initial_state()
        labels = ("I", "X", "Y", "Z")
        errors = errors or {}
        starts = {first: (last, total) for first, last, total in self._segments()}
        position = 0
        while position < len(self.gates):
            if position in starts:
                last, total = starts[position]
                inside = sorted(k for k in errors if position <= k < last)
                if not inside:
                    state = state * np.exp(-0.5j * total)
                else:
                    cursor = position
                    for stop in inside + [last]:
                        # Gates cursor..stop (inclusive for an error, exclusive for the end).
                        upper = stop + 1 if stop < last else last
                        if upper > cursor:
                            phase = np.zeros(2 ** self.n, dtype=np.float64)
                            for k in range(cursor, upper):
                                phase += self._diagonal_term(self.gates[k])
                            state = state * np.exp(-0.5j * phase)
                        if stop < last:
                            state = self._apply_gate_errors(state, self.gates[stop][1], errors[stop])
                        cursor = upper
                position = last
                continue
            gate = self.gates[position]
            state = self.apply(state, gate)
            err = errors.get(position)
            if err:
                state = self._apply_gate_errors(state, gate[1], err)
            position += 1
        return np.abs(state) ** 2


def apply_readout_bitflip(probs: np.ndarray, n_qubits: int, p_ro: float) -> np.ndarray:
    """Apply symmetric independent single-qubit bit-flip readout channel in O(n * 2^n)."""
    p = np.asarray(probs, dtype=np.float64)
    if p_ro <= 0.0:
        return p
    if not 0.0 <= p_ro < 0.5:
        raise ValueError("p_ro must lie in [0, 0.5)")
    t = p.reshape((2,) * n_qubits)
    one_minus = 1.0 - p_ro
    for axis in range(n_qubits):
        t = one_minus * t + p_ro * np.flip(t, axis=axis)
    return t.reshape(-1)


def readout_leakage_metrics(
    probs: np.ndarray,
    circuit: FullRegisterCircuit,
    ground_indices: list[int],
    omega: int,
    p_ro: float,
) -> dict:
    """Measure false-feasible bit-flip leakage and M3-style inverse mitigation bound."""
    p = np.asarray(probs, dtype=np.float64)
    if p_ro <= 0.0:
        feasible_mass = float(p[circuit.feasible].sum())
        ground_mass = float(p[ground_indices].sum())
        post = ground_mass / feasible_mass if feasible_mass > 0 else float("nan")
        return dict(
            readout_error=0.0,
            false_feasible_leakage_fraction=0.0,
            postselected_ground_with_readout=post,
            m3_mitigated_ground_bound=post,
        )
    feas_only = np.where(circuit.feasible, p, 0.0)
    infeas_only = np.where(~circuit.feasible, p, 0.0)
    from_feas = apply_readout_bitflip(feas_only, circuit.n, p_ro)
    from_infeas = apply_readout_bitflip(infeas_only, circuit.n, p_ro)
    observed = from_feas + from_infeas
    obs_feas = float(observed[circuit.feasible].sum())
    false_feas = float(from_infeas[circuit.feasible].sum())
    leakage_frac = false_feas / obs_feas if obs_feas > 0 else 0.0
    obs_ground = float(observed[ground_indices].sum())
    post_ro = obs_ground / obs_feas if obs_feas > 0 else float("nan")
    retention = (1.0 - p_ro) ** circuit.n
    uniform = len(ground_indices) / max(1, omega)
    if retention > 0.1 and obs_feas > 0:
        mitigated_ground = max(0.0, min(1.0, (post_ro - leakage_frac * uniform) / max(1e-6, 1.0 - leakage_frac)))
    else:
        mitigated_ground = post_ro
    return dict(
        readout_error=float(p_ro),
        false_feasible_leakage_fraction=float(leakage_frac),
        postselected_ground_with_readout=float(post_ro),
        m3_mitigated_ground_bound=float(mitigated_ground),
    )


def estimate_compiled_gate_counts(case: dict, sampler) -> dict:
    """Estimate per-instance All-to-All and Heavy-Hex two-qubit gate counts.

    Uses Qiskit opt-level-3 transpilation onto a Heavy-Hex coupling map when
    Qiskit is available, and falls back deterministically to analytical graph-
    routing SWAP overhead derived from the instance's nonzero Ising couplings.
    """
    n_qubits = int(sampler.num_variables)
    p_depth = int(sampler.p)
    h = np.asarray(sampler.ising_h, dtype=float)
    j_mat = np.asarray(sampler.ising_J, dtype=float)
    tol = float(getattr(sampler, "coefficient_tolerance", 1e-10))
    cost_edges = [(u, v) for u in range(n_qubits) for v in range(u + 1, n_qubits) if abs(j_mat[u, v]) > tol]
    mixer_edges = [
        (g[i], g[j])
        for g in sampler.site_to_variables.values()
        for i in range(len(g)) for j in range(i + 1, len(g))
    ]
    all_to_all_2q = p_depth * (len(cost_edges) + len(mixer_edges))
    unique_edges = sorted({(min(u, v), max(u, v)) for (u, v) in cost_edges + mixer_edges})
    try:  # Optional Qiskit hardware-aware compilation
        from qiskit import QuantumCircuit, transpile  # type: ignore
        from qiskit.transpiler import CouplingMap  # type: ignore

        qc = QuantumCircuit(n_qubits)
        for _ in range(p_depth):
            for w in range(n_qubits):
                if abs(h[w]) > tol:
                    qc.rz(0.1, w)
            for u, v in cost_edges:
                qc.rzz(0.1, u, v)
            for u, v in mixer_edges:
                qc.rxx(0.1, u, v)
                qc.ryy(0.1, u, v)
        d_hex = max(3, int(math.ceil(math.sqrt(n_qubits / 2.0))) + 1)
        if d_hex % 2 == 0:
            d_hex += 1
        cmap = CouplingMap.from_heavy_hex(d_hex)
        if cmap.size() >= n_qubits:
            tqc = transpile(
                qc,
                coupling_map=cmap,
                basis_gates=["rz", "sx", "x", "ecr", "cx"],
                optimization_level=3,
                seed_transpiler=42,
            )
            ops = tqc.count_ops()
            hh_2q = int(ops.get("cx", 0) + ops.get("ecr", 0))
            return dict(
                all_to_all_two_qubit_gates=int(all_to_all_2q),
                heavy_hex_two_qubit_gates=int(hh_2q),
                nonzero_cost_edges=len(cost_edges),
                mixer_edges=len(mixer_edges),
                unique_interaction_edges=len(unique_edges),
                compilation_backend="qiskit_heavy_hex_opt3",
            )
    except Exception:
        pass
    swap_cxs = 0
    for u, v in cost_edges:
        span = abs(v - u)
        hops = max(1, int(round(1.0 + span / 4.0)))
        swap_cxs += 3 * max(0, hops - 1) + 2
    for u, v in mixer_edges:
        swap_cxs += 2 * (1 + max(0, abs(v - u) - 1))
    hh_analytical = p_depth * swap_cxs
    return dict(
        all_to_all_two_qubit_gates=int(all_to_all_2q),
        heavy_hex_two_qubit_gates=int(hh_analytical),
        nonzero_cost_edges=len(cost_edges),
        mixer_edges=len(mixer_edges),
        unique_interaction_edges=len(unique_edges),
        compilation_backend="analytical_heavy_hex_routing",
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
