"""Classical baselines and instance-hardness metrics mixin for QAOASamplingMixin."""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from nanoqc.solvers.qaoa_results import AnnealingResult, BitString, GROUND_ENERGY_TOLERANCE


class QAOAClassicalBaselinesMixin:
    """Simulated annealing, greedy search, parallel tempering, treewidth DP, hardness."""

    def simulated_annealing(
        self,
        *,
        num_reads: int = 256,
        sweeps: int = 800,
        site_passes: Optional[int] = None,
        seed: Optional[int] = None,
        initial_temperature: Optional[float] = None,
        final_temperature: Optional[float] = None,
        ground_state: Optional[GroundStateResult] = None,
    ) -> AnnealingResult:
        """Run feasible SA. Legacy sweeps counts single-site proposals.

        site_passes, when supplied, overrides sweeps with passes * site_count.
        Sites are sampled randomly; one pass is expected coverage, not a scan.
        """
        if site_passes is not None:
            if isinstance(site_passes, bool) or int(site_passes) != site_passes or site_passes <= 0:
                raise ValueError("site_passes must be a positive integer")
            sweeps = int(site_passes) * len(self.site_to_variables)

        if num_reads <= 0 or sweeps <= 0:
            raise ValueError("num_reads and sweeps must be positive")
        # A55: geometry-forbidden penalties (A47) do not set the temperature,
        # for the same reason they do not set the QAOA angle scale (A54).
        coefficient_scale = self._coefficient_scale_a55()
        sym_pair = self._sym_pair()
        start_temp = (
            2.5 * coefficient_scale
            if initial_temperature is None
            else float(initial_temperature)
        )
        end_temp = (
            max(1e-4, 0.0025 * coefficient_scale)
            if final_temperature is None
            else float(final_temperature)
        )
        if start_temp <= 0.0 or end_temp <= 0.0 or start_temp <= end_temp:
            raise ValueError("Require initial_temperature > final_temperature > 0")

        rng = np.random.default_rng(self.seed + 2 if seed is None else seed)
        groups = tuple(self.site_to_variables.values())
        read_energies = np.empty(num_reads, dtype=np.float64)
        read_states: List[BitString] = []
        best_energy_trace: List[float] = []
        global_best = math.inf
        global_state: Optional[BitString] = None
        cooling = (end_temp / start_temp) ** (1.0 / max(1, sweeps - 1))

        for read in range(num_reads):
            state = np.zeros(self.num_variables, dtype=np.int8)
            chosen = []
            for group in groups:
                variable = int(rng.choice(group))
                chosen.append(variable)
                state[variable] = 1
            energy = self.physical_energy(state)
            temperature = start_temp

            for _ in range(sweeps):
                site = int(rng.integers(0, len(groups)))
                alternatives = [
                    variable for variable in groups[site] if variable != chosen[site]
                ]
                proposal = int(rng.choice(alternatives))
                previous = chosen[site]
                # The one-hot move changes only one variable.  Evaluate its
                # local QUBO delta instead of rescanning the complete energy
                # table for every proposal (the latter was a measurable cost
                # in matched-time SA runs).
                delta = float(self.physical_self[proposal] - self.physical_self[previous])
                for selected in chosen:
                    if selected == previous:
                        continue
                    delta += float(sym_pair[proposal, selected] - sym_pair[previous, selected])
                state[previous] = 0
                state[proposal] = 1
                proposed_energy = energy + delta
                accept = delta <= 0.0 or rng.random() < math.exp(
                    -delta / max(temperature, 1e-15)
                )
                if accept:
                    chosen[site] = proposal
                    energy = proposed_energy
                else:
                    state[proposal] = 0
                    state[previous] = 1
                temperature *= cooling

            final_state = tuple(int(value) for value in state)
            # Recompute exact energy at end of read to prevent accumulated float64 drift.
            energy = self.physical_energy(state)
            read_states.append(final_state)
            read_energies[read] = energy
            if energy < global_best:
                global_best = float(energy)
                global_state = final_state
            best_energy_trace.append(global_best)

        if global_state is None:
            raise RuntimeError("Simulated annealing produced no states")
        exact = ground_state or self.enumerate_ground_states()
        success_probability = float(
            np.mean(np.isclose(read_energies, exact.energy, atol=GROUND_ENERGY_TOLERANCE, rtol=0.0))
        )
        return AnnealingResult(
            counts=dict(Counter(read_states)),
            best_energy=global_best,
            best_state=global_state,
            ground_state_success_probability=success_probability,
            read_energies=read_energies,
            best_energy_trace=tuple(best_energy_trace),
        )

    def greedy_search(
        self,
        *,
        num_reads: int = 256,
        max_passes: int = 50,
        seed: Optional[int] = None,
    ) -> Tuple[Dict[BitString, int], int, float, BitString]:
        """Run fast O(S)-delta multi-start single-site greedy coordinate descent."""
        if num_reads <= 0 or max_passes <= 0:
            raise ValueError("num_reads and max_passes must be positive")
        rng = np.random.default_rng(self.seed + 3 if seed is None else seed)
        groups = tuple(self.site_to_variables.values())
        sym_pair = self._sym_pair()
        counts: Counter[BitString] = Counter()
        evaluations = 0
        global_best = math.inf
        global_state: Optional[BitString] = None
        n_sites = len(groups)

        for _ in range(num_reads):
            chosen = [int(rng.choice(g)) for g in groups]
            state = np.zeros(self.num_variables, dtype=np.int8)
            state[chosen] = 1
            current = self.physical_energy(state)
            evaluations += 1
            for _ in range(max_passes):
                changed = False
                for site in rng.permutation(n_sites):
                    old = chosen[int(site)]
                    best_var = old
                    best_delta = 0.0
                    for proposal in groups[int(site)]:
                        if proposal == old:
                            continue
                        delta = float(self.physical_self[proposal] - self.physical_self[old])
                        for sel_idx, selected in enumerate(chosen):
                            if sel_idx != site:
                                delta += float(sym_pair[proposal, selected] - sym_pair[old, selected])
                        evaluations += 1
                        if delta < best_delta - 1e-12:
                            best_delta = delta
                            best_var = int(proposal)
                    if best_var != old:
                        state[old] = 0
                        state[best_var] = 1
                        chosen[int(site)] = best_var
                        current += best_delta
                        changed = True
                if not changed:
                    break
            final_energy = self.physical_energy(state)
            bitstring = tuple(int(v) for v in state)
            counts[bitstring] += 1
            if final_energy < global_best:
                global_best = float(final_energy)
                global_state = bitstring
        assert global_state is not None
        return dict(counts), evaluations, global_best, global_state

    def parallel_tempering(
        self,
        *,
        num_reads: int = 256,
        site_passes: int = 100,
        num_replicas: int = 8,
        seed: Optional[int] = None,
        ground_state: Optional[GroundStateResult] = None,
    ) -> AnnealingResult:
        """Replica-exchange Boltzmann MCMC (Parallel Tempering) inside the feasible subspace."""
        if num_reads <= 0 or site_passes <= 0 or num_replicas < 2:
            raise ValueError("num_reads > 0, site_passes > 0, and num_replicas >= 2 required")
        coefficient_scale = self._coefficient_scale_a55()
        t_hot = 2.5 * coefficient_scale
        t_cold = max(1e-4, 0.0025 * coefficient_scale)
        temps = np.geomspace(t_hot, t_cold, num_replicas)
        betas = 1.0 / np.maximum(temps, 1e-15)
        cold_idx = num_replicas - 1

        rng = np.random.default_rng(self.seed + 4 if seed is None else seed)
        groups = tuple(self.site_to_variables.values())
        n_sites = len(groups)
        sym_pair = self._sym_pair()

        read_energies = np.empty(num_reads, dtype=np.float64)
        read_states: List[BitString] = []
        best_energy_trace: List[float] = []
        global_best = math.inf
        global_state: Optional[BitString] = None

        for read in range(num_reads):
            rep_chosen: List[List[int]] = []
            rep_energies = np.empty(num_replicas, dtype=np.float64)
            for r in range(num_replicas):
                ch = [int(rng.choice(g)) for g in groups]
                st = np.zeros(self.num_variables, dtype=np.int8)
                st[ch] = 1
                rep_chosen.append(ch)
                rep_energies[r] = self.physical_energy(st)

            for sweep in range(site_passes):
                # One full site sweep per replica
                for r in range(num_replicas):
                    ch = rep_chosen[r]
                    beta_r = float(betas[r])
                    e_r = float(rep_energies[r])
                    for site in rng.permutation(n_sites):
                        s_idx = int(site)
                        previous = ch[s_idx]
                        alternatives = [v for v in groups[s_idx] if v != previous]
                        proposal = int(rng.choice(alternatives))
                        delta = float(self.physical_self[proposal] - self.physical_self[previous])
                        for sel_idx, selected in enumerate(ch):
                            if sel_idx != s_idx:
                                delta += float(sym_pair[proposal, selected] - sym_pair[previous, selected])
                        if delta <= 0.0 or rng.random() < math.exp(-beta_r * delta):
                            ch[s_idx] = proposal
                            e_r += delta
                    rep_energies[r] = e_r
                # Odd-even adjacent replica exchange step
                start_k = sweep % 2
                for k in range(start_k, num_replicas - 1, 2):
                    log_acc = (betas[k] - betas[k + 1]) * (rep_energies[k] - rep_energies[k + 1])
                    if log_acc >= 0.0 or rng.random() < math.exp(log_acc):
                        rep_chosen[k], rep_chosen[k + 1] = rep_chosen[k + 1], rep_chosen[k]
                        rep_energies[k], rep_energies[k + 1] = rep_energies[k + 1], rep_energies[k]

            cold_state = np.zeros(self.num_variables, dtype=np.int8)
            cold_state[rep_chosen[cold_idx]] = 1
            energy = self.physical_energy(cold_state)
            bitstring = tuple(int(v) for v in cold_state)
            read_states.append(bitstring)
            read_energies[read] = energy
            if energy < global_best:
                global_best = float(energy)
                global_state = bitstring
            best_energy_trace.append(global_best)

        assert global_state is not None
        exact = ground_state or self.enumerate_ground_states()
        success_probability = float(
            np.mean(np.isclose(read_energies, exact.energy, atol=GROUND_ENERGY_TOLERANCE, rtol=0.0))
        )
        return AnnealingResult(
            counts=dict(Counter(read_states)),
            best_energy=global_best,
            best_state=global_state,
            ground_state_success_probability=success_probability,
            read_energies=read_energies,
            best_energy_trace=tuple(best_energy_trace),
        )

    def treewidth_dp(self, *, coupling_tol: float = 1e-12) -> Dict[str, Any]:
        """Exact min-fill variable-elimination dynamic programming on the site graph."""
        started = time.perf_counter()
        groups = [list(g) for g in self.site_to_variables.values()]
        n_sites = len(groups)
        sym_pair = self._sym_pair()

        # Build interaction graph and initial unary/pairwise factor tables
        adj: Dict[int, set[int]] = {s: set() for s in range(n_sites)}
        factors: List[Tuple[Tuple[int, ...], np.ndarray]] = []
        for s, g in enumerate(groups):
            factors.append(((s,), self.physical_self[np.asarray(g, dtype=np.int64)].copy()))
        for s1 in range(n_sites):
            for s2 in range(s1 + 1, n_sites):
                block = sym_pair[np.ix_(groups[s1], groups[s2])]
                if np.any(np.abs(block) > coupling_tol):
                    adj[s1].add(s2)
                    adj[s2].add(s1)
                    factors.append(((s1, s2), block.copy()))

        # Min-fill elimination ordering
        remaining = set(range(n_sites))
        work_adj = {s: set(nbrs) for s, nbrs in adj.items()}
        order: List[int] = []
        max_clique = 1
        while remaining:
            def _fill_score(v: int) -> Tuple[int, int, int]:
                nbrs = list(work_adj[v])
                fill = 0
                for i in range(len(nbrs)):
                    u1 = nbrs[i]
                    for j in range(i + 1, len(nbrs)):
                        if nbrs[j] not in work_adj[u1]:
                            fill += 1
                return (fill, len(nbrs), v)

            v = min(remaining, key=_fill_score)
            nbrs = sorted(work_adj[v])
            max_clique = max(max_clique, len(nbrs) + 1)
            for i in range(len(nbrs)):
                for j in range(i + 1, len(nbrs)):
                    work_adj[nbrs[i]].add(nbrs[j])
                    work_adj[nbrs[j]].add(nbrs[i])
            for u in nbrs:
                work_adj[u].discard(v)
            work_adj[v].clear()
            remaining.remove(v)
            order.append(v)

        treewidth = max(0, max_clique - 1)
        traceback: List[Tuple[int, Tuple[int, ...], np.ndarray]] = []
        const_energy = 0.0

        for v in order:
            with_v = [f for f in factors if v in f[0]]
            factors = [f for f in factors if v not in f[0]]
            scope = tuple(sorted({s for sc, _ in with_v for s in sc}))
            dims = tuple(len(groups[s]) for s in scope)
            joint = np.zeros(dims, dtype=np.float64)
            for sc, tbl in with_v:
                shape = [len(groups[s]) if s in sc else 1 for s in scope]
                joint = joint + tbl.reshape(shape)
            v_axis = scope.index(v)
            best_idx = np.argmin(joint, axis=v_axis)
            reduced = np.take_along_axis(joint, np.expand_dims(best_idx, axis=v_axis), axis=v_axis).squeeze(axis=v_axis)
            sep = tuple(s for s in scope if s != v)
            traceback.append((v, sep, best_idx))
            if not sep:
                const_energy += float(reduced)
            else:
                factors.append((sep, reduced))

        for _, scalar in factors:
            const_energy += float(scalar)

        local_choice: Dict[int, int] = {}
        for v, sep, argmin_tbl in reversed(traceback):
            idx = tuple(local_choice[s] for s in sep)
            local_choice[v] = int(argmin_tbl[idx]) if sep else int(argmin_tbl)

        state = np.zeros(self.num_variables, dtype=np.int8)
        for s in range(n_sites):
            state[groups[s][local_choice[s]]] = 1
        bitstring = tuple(int(b) for b in state)
        exact_energy = self.physical_energy(state)
        return {
            "energy": float(exact_energy),
            "bitstring": bitstring,
            "treewidth": int(treewidth),
            "elapsed_seconds": float(time.perf_counter() - started),
        }

    def compute_instance_hardness(self, *, coupling_tol: float = 1e-12) -> Dict[str, Any]:
        """Compute structural graph (treewidth) and energy-landscape frustration invariants."""
        groups = [np.asarray(g, dtype=np.int64) for g in self.site_to_variables.values()]
        n_sites = len(groups)
        sym_pair = self._sym_pair()

        # Interaction graph edges & norms
        num_edges = 0
        for s1 in range(n_sites):
            for s2 in range(s1 + 1, n_sites):
                if np.any(np.abs(sym_pair[np.ix_(groups[s1], groups[s2])]) > coupling_tol):
                    num_edges += 1
        max_edges = max(1, n_sites * (n_sites - 1) // 2)
        dp = self.treewidth_dp(coupling_tol=coupling_tol)

        h_norm = float(np.linalg.norm(self.physical_self))
        j_norm = float(np.linalg.norm(np.triu(self.physical_pair, 1)))
        coupling_to_field = j_norm / max(h_norm, 1e-12)

        # Landscape metrics from vectorized tensor
        energies_tensor, bits = self._feasible_tensor_and_bits()
        flat = energies_tensor.ravel()
        e_min = float(flat.min())
        above = flat[flat > e_min + GROUND_ENERGY_TOLERANCE]
        spectral_gap = float(above.min() - e_min) if above.size > 0 else 0.0

        # Exact 1-site-flip local minima
        is_local_min = np.ones(energies_tensor.shape, dtype=bool)
        for axis in range(n_sites):
            axis_min = energies_tensor.min(axis=axis, keepdims=True)
            is_local_min &= energies_tensor <= axis_min + 1e-12
        num_local_minima = int(is_local_min.sum())
        omega = int(flat.size)

        # Cooperative flips: fraction of sites where ground state != single-site self minimum
        self_best = [int(g[int(np.argmin(self.physical_self[g]))]) for g in groups]
        gs_idx = np.flatnonzero(np.isclose(flat, e_min, atol=GROUND_ENERGY_TOLERANCE, rtol=0.0))
        min_flips = n_sites
        for idx in gs_idx:
            gs_bits = bits[idx]
            flips = sum(1 for s, best_var in enumerate(self_best) if gs_bits[best_var] != 1)
            if flips < min_flips:
                min_flips = flips

        return {
            "treewidth": int(dp["treewidth"]),
            "num_interaction_edges": int(num_edges),
            "edge_density": float(num_edges / max_edges),
            "coupling_to_field_ratio": float(coupling_to_field),
            "cooperative_flip_count": int(min_flips),
            "cooperative_flip_fraction": float(min_flips / max(1, n_sites)),
            "num_local_minima": num_local_minima,
            "local_minima_density": float(num_local_minima / max(1, omega)),
            "spectral_gap": spectral_gap,
        }
