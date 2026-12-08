"""Full-register noisy XY-QAOA trajectory simulator and gate-count estimator."""
from __future__ import annotations

import math
import numpy as np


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
