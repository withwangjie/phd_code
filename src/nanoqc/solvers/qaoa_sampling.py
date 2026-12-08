"""Exact enumeration, measurement sampling and the simulated-annealing baseline of XYMixerQAOASampler.

The methods below are XYMixerQAOASampler's own (it inherits them from this
mixin); they were split out of qaoa_interface_sampler.py unchanged.
"""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
try:
    import pennylane as qml
except ModuleNotFoundError:  # pragma: no cover - optional for subspace-only execution
    qml = None  # type: ignore[assignment]
from nanoqc.solvers.qaoa_results import AnnealingResult, BitString, GROUND_ENERGY_TOLERANCE, GroundStateResult, OptimizationResult, QuantumSampleResult
from nanoqc.solvers.qaoa_classical_baselines import QAOAClassicalBaselinesMixin


class QAOASamplingMixin(QAOAClassicalBaselinesMixin):
    """Enumeration, sampling and annealing methods of :class:`XYMixerQAOASampler` (see qaoa_interface_sampler.py)."""

    def _sym_pair(self) -> np.ndarray:
        """Symmetric pairwise matrix matching upper-triangular ``physical_pair``."""
        if not hasattr(self, "_sym_pair_cache"):
            upper = np.triu(self.physical_pair, 1)
            self._sym_pair_cache = upper + upper.T
        return self._sym_pair_cache

    def _coefficient_scale_a55(self) -> float:
        """A55 coefficient scale excluding geometry-forbidden penalties."""
        scale_self = np.array(self.physical_self, dtype=float, copy=True)
        scale_pair = np.array(self.physical_pair, dtype=float, copy=True)
        for v in getattr(self, "scale_excluded_variables", ()):
            scale_self[v] = 0.0
            scale_pair[v, :] = 0.0
            scale_pair[:, v] = 0.0
        for a, b in getattr(self, "scale_excluded_pairs", ()):
            scale_pair[a, b] = 0.0
            scale_pair[b, a] = 0.0
        return max(
            float(np.max(np.abs(scale_self), initial=0.0)),
            float(np.max(np.abs(scale_pair), initial=0.0)),
            1e-3,
        )

    def _feasible_tensor_and_bits(self) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized physical energy tensor and bitstrings for all feasible assignments."""
        if hasattr(self, "_feasible_tensor_cache") and hasattr(self, "_feasible_bits_array_cache"):
            return self._feasible_tensor_cache, self._feasible_bits_array_cache
        groups = [np.asarray(g, dtype=np.int64) for g in self.site_to_variables.values()]
        dims = tuple(len(g) for g in groups)
        n_sites = len(groups)
        sym_pair = self._sym_pair()
        energies = np.zeros(dims, dtype=np.float64)
        for s, g in enumerate(groups):
            shape = [1] * n_sites
            shape[s] = len(g)
            energies = energies + self.physical_self[g].reshape(shape)
        for s1 in range(n_sites):
            g1 = groups[s1]
            for s2 in range(s1 + 1, n_sites):
                g2 = groups[s2]
                block = sym_pair[np.ix_(g1, g2)]
                shape = [1] * n_sites
                shape[s1] = len(g1)
                shape[s2] = len(g2)
                energies = energies + block.reshape(shape)
        omega = int(math.prod(dims))
        bits = np.zeros((omega, self.num_variables), dtype=np.int8)
        grid = np.meshgrid(*[np.arange(d, dtype=np.int64) for d in dims], indexing="ij")
        row_idx = np.arange(omega, dtype=np.int64)
        for s, g in enumerate(groups):
            chosen_vars = g[grid[s].ravel()]
            bits[row_idx, chosen_vars] = 1
        self._feasible_tensor_cache = energies
        self._feasible_bits_array_cache = bits
        return energies, bits

    def enumerate_ground_states(self, tolerance: float = GROUND_ENERGY_TOLERANCE) -> GroundStateResult:
        """Exactly enumerate the feasible rotamer assignments (cached by tolerance)."""
        tol = float(tolerance)
        cache = getattr(self, "_ground_state_cache", None)
        if cache is None:
            cache = {}
            self._ground_state_cache = cache
        if tol in cache:
            return cache[tol]

        energies_tensor, bits = self._feasible_tensor_and_bits()
        flat = energies_tensor.ravel()
        minimum = float(flat.min())
        gs_idx = np.flatnonzero(np.isclose(flat, minimum, atol=tol, rtol=0.0))
        ground_states = tuple(tuple(int(v) for v in bits[idx]) for idx in gs_idx)
        result = GroundStateResult(
            energy=minimum,
            states=ground_states,
            configuration_count=int(flat.size),
        )
        cache[tol] = result
        return result

    def feasible_energy_map(self) -> Mapping[BitString, float]:
        """Return exact physical energies for every legal product assignment."""

        if self._feasible_energy_cache is None:
            energies_tensor, bits = self._feasible_tensor_and_bits()
            flat = energies_tensor.ravel()
            self._feasible_energy_cache = {
                tuple(row): float(val)
                for row, val in zip(bits.tolist(), flat.tolist())
            }
        return self._feasible_energy_cache

    def low_energy_states(
        self, energy_ceiling: float, *, tolerance: float = GROUND_ENERGY_TOLERANCE
    ) -> Tuple[BitString, ...]:
        """Enumerate legal states whose energy is at most ``energy_ceiling``."""

        return tuple(
            state
            for state, energy in self.feasible_energy_map().items()
            if energy <= energy_ceiling + tolerance
        )

    def sample(
        self,
        optimization: OptimizationResult | Sequence[float],
        *,
        shots: Optional[int] = None,
        ground_state: Optional[GroundStateResult] = None,
        energy_window: float = 2.0,
        sample_seed: Optional[int] = None,
    ) -> QuantumSampleResult:
        """Draw finite-shot bitstrings and report feasibility, success rate and diagnostics.

        Always executes at the parameters actually supplied (typically the
        best-ever point from :meth:`optimize_robust`/:meth:`optimize`,
        ``gamma_best``/``beta_best``), independent of that optimization's
        own convergence flag -- callers should draw this final output
        sample even when ``optimizer_success`` was ``False``.

        Args:
            optimization: An :class:`OptimizationResult` (its
                ``gammas``/``betas`` are used) or a flat ``[2*p]``
                parameter array directly.
            shots: Number of output measurement shots (default
                ``self.shots``). Must be positive.
            sample_seed: Explicit final-readout seed. None preserves the legacy
                self.seed + 1 behavior. Supply distinct seeds for independent repeats.
            ground_state: Optional precomputed :class:`GroundStateResult`
                to avoid re-enumerating the feasible space.
            energy_window: Energy window (same units as the physical
                objective, default 2.0) above the exact ground energy used
                for ``low_energy_fraction``; matches this project's
                existing hand-computed ``low_energy_fraction`` convention
                (``energies <= E_ground + energy_window``). Must be
                finite and non-negative.

        Returns:
            A :class:`QuantumSampleResult`. Its ``bitstring_entropy``,
            ``low_energy_fraction`` and ``ground_state_hit`` are computed
            purely from this finite output sample:

            * ``bitstring_entropy``: empirical Shannon entropy, in nats,
              of the observed bitstring frequency distribution
              (``-sum(p * ln(p))`` over the distinct sampled bitstrings).
            * ``low_energy_fraction``: fraction of the ``shots`` samples
              whose physical energy falls within ``energy_window`` of the
              exact ground energy (``energy <= E_ground + energy_window``).
            * ``ground_state_hit``: whether at least one of the ``shots``
              samples exactly matched a known global-optimal (ground)
              state -- equivalently ``ground_state_success_probability > 0``.

        Raises:
            ValueError: If ``shots``/``energy_window`` are invalid, or the
                parameter array has the wrong shape.
            AssertionError: If particle-number preservation failed (an
                illegal one-hot state was sampled).
        """

        requested_shots = self.shots if shots is None else shots
        if isinstance(requested_shots, bool) or int(requested_shots) != requested_shots:
            raise ValueError("shots must be a positive integer")
        sample_count = int(requested_shots)
        if sample_count <= 0:
            raise ValueError("shots must be positive")
        if not math.isfinite(energy_window) or energy_window < 0:
            raise ValueError("energy_window must be a finite, non-negative number")
        if isinstance(optimization, OptimizationResult):
            parameters = np.concatenate([optimization.gammas, optimization.betas])
        else:
            parameters = np.asarray(optimization, dtype=np.float64)
        if parameters.shape != (2 * self.p,) or not np.isfinite(parameters).all():
            raise ValueError(f"Expected {2 * self.p} optimized parameters")
        readout_seed = self.seed + 1 if sample_seed is None else sample_seed

        if self.simulation_mode == "subspace":
            probabilities = np.abs(self.subspace_state(parameters)) ** 2
            probabilities /= probabilities.sum()
            indices = np.random.default_rng(readout_seed).choice(len(probabilities), size=sample_count, p=probabilities)
            raw_samples = self._subspace_bits[indices]
        else:
            if qml is None:
                raise ModuleNotFoundError("PennyLane is required when simulation_mode='pennylane'")
            device = qml.device(self.device_name, wires=self.num_variables,
                                shots=sample_count, seed=readout_seed)

            @qml.qnode(device, interface=None, diff_method=None)
            def sampling_qnode(flat_parameters: Sequence[float]):
                self._ansatz(flat_parameters)
                return qml.sample(wires=range(self.num_variables))

            raw_samples = np.asarray(sampling_qnode(parameters), dtype=np.int8)
        if raw_samples.ndim == 1:
            raw_samples = raw_samples[None, :]
        bitstrings = [tuple(int(value) for value in row) for row in raw_samples]
        counts: Counter[BitString] = Counter(bitstrings)
        legal = np.fromiter(
            (self.is_legal(bitstring) for bitstring in bitstrings),
            dtype=np.bool_,
            count=len(bitstrings),
        )
        legal_rate = float(np.mean(legal))
        if legal_rate < 1.0 - 1e-12:
            raise AssertionError(
                "Particle-number preservation failed: sampled an illegal one-hot state"
            )

        energies = np.asarray(
            [self.physical_energy(bitstring) for bitstring in bitstrings],
            dtype=np.float64,
        )
        best_energy = float(np.min(energies))
        best_states = tuple(
            sorted(
                {
                    bitstrings[index]
                    for index in np.flatnonzero(
                        np.isclose(energies, best_energy, atol=GROUND_ENERGY_TOLERANCE, rtol=0.0)
                    )
                }
            )
        )
        exact = ground_state or self.enumerate_ground_states()
        success_probability = float(
            np.mean(np.isclose(energies, exact.energy, atol=GROUND_ENERGY_TOLERANCE, rtol=0.0))
        )
        # Empirical Shannon entropy (nats) of the observed bitstring distribution.
        # `counts` holds only observed (nonzero-count) bitstrings, so no 0*ln(0) term arises.
        frequencies = np.array(list(counts.values()), dtype=np.float64) / sample_count
        bitstring_entropy = float(-np.sum(frequencies * np.log(frequencies)))
        low_energy_fraction = float(np.mean(energies <= exact.energy + energy_window))
        ground_state_hit = bool(success_probability > 0.0)
        return QuantumSampleResult(
            counts=dict(counts),
            shots=sample_count,
            legal_rate=legal_rate,
            best_energy=best_energy,
            best_states=best_states,
            ground_state_success_probability=success_probability,
            mean_energy=float(np.mean(energies)),
            bitstring_entropy=bitstring_entropy,
            low_energy_fraction=low_energy_fraction,
            ground_state_hit=ground_state_hit,
        )
