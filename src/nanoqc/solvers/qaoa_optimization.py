"""Variational optimization of XYMixerQAOASampler: single-start, robust multi-start and measurement-ledger solves.

The methods below are XYMixerQAOASampler's own (it inherits them from this
mixin); they were split out of qaoa_interface_sampler.py unchanged.
"""
from __future__ import annotations
from nanoqc.common.device_errors import raise_if_resource_error

from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np
try:
    import pennylane as qml
    from pennylane import numpy as pnp
except ModuleNotFoundError:  # pragma: no cover - optional for pure-subspace execution
    qml = None  # type: ignore[assignment]
    pnp = np  # type: ignore[assignment]
from scipy.optimize import minimize
from nanoqc.solvers.qaoa_results import GroundStateResult, OptimizationCollapseError, OptimizationResult, finite_shot_cvar
from nanoqc.solvers.qaoa_robust_optimization import QAOARobustOptimizationMixin


class QAOAOptimizationMixin(QAOARobustOptimizationMixin):
    """Optimization methods of :class:`XYMixerQAOASampler` (see qaoa_interface_sampler.py)."""

    def optimize(
        self,
        *,
        method: str = "cobyla",
        max_iterations: int = 30,
        learning_rate: float = 0.08,
        initial_parameters: Optional[Sequence[float]] = None,
        progress_callback: Optional[Callable[[int, float], None]] = None,
    ) -> OptimizationResult:
        """Optimize QAOA angles with COBYLA or PennyLane's Adam optimizer."""

        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        rng = np.random.default_rng(self.seed)
        if initial_parameters is None:
            # COBYLA performs substantially better when its coordinates have
            # comparable scales.  Optimize dimensionless gamma coordinates and
            # divide by the largest Ising coefficient before circuit execution.
            internal_initial = np.concatenate(
                [rng.uniform(0.0, 0.6, self.p), rng.uniform(0.1, 0.8, self.p)]
            )
        else:
            initial = np.asarray(initial_parameters, dtype=np.float64)
            if initial.shape != (2 * self.p,):
                raise ValueError(f"Expected {2 * self.p} initial parameters")
            internal_initial = initial.copy()
            internal_initial[: self.p] *= self.gamma_scale

        def physical_parameters(internal: Sequence[float]):
            arr_mod = np if self.simulation_mode == "subspace" else pnp
            values = arr_mod.array(internal)
            return arr_mod.concatenate(
                [values[: self.p] / self.gamma_scale, values[self.p :]]
            )

        method_name = method.lower()
        history: List[float] = []
        if method_name == "cobyla":

            def objective(parameters: np.ndarray) -> float:
                energy = self.expected_energy(physical_parameters(parameters))
                history.append(energy)
                if progress_callback is not None:
                    progress_callback(len(history), energy)
                return energy

            result = minimize(
                objective,
                internal_initial,
                method="COBYLA",
                options={
                    "maxiter": int(max_iterations),
                    "rhobeg": 0.35,
                    "tol": 1e-6,
                },
            )
            optimum = np.asarray(physical_parameters(result.x), dtype=np.float64)
            energy = self.expected_energy(optimum)
            if not history or abs(history[-1] - energy) > 1e-12:
                history.append(energy)
            converged = bool(result.success)
            gamma_best, beta_best = optimum[: self.p].copy(), optimum[self.p :].copy()
            return OptimizationResult(
                gammas=gamma_best,
                betas=beta_best,
                energy=energy,
                history=tuple(history),
                success=converged,
                message=str(result.message),
                evaluations=int(result.nfev),
                nfev=int(result.nfev),
                optimizer_success=converged,
                termination_reason="converged" if converged else "max_evaluations_reached",
                gamma_best=gamma_best,
                beta_best=beta_best,
                best_mean_energy=energy,
            )

        if method_name == "adam":
            if self.simulation_mode == "subspace":
                raise ValueError("subspace simulation currently supports COBYLA only")
            parameters = pnp.array(internal_initial, requires_grad=True)
            optimizer = qml.AdamOptimizer(stepsize=float(learning_rate))

            def differentiable_objective(values):
                return self._energy_qnode(physical_parameters(values)) + self.ising_offset

            for _ in range(max_iterations):
                parameters, energy_before = optimizer.step_and_cost(
                    differentiable_objective, parameters
                )
                history.append(float(energy_before))
            final_energy = float(differentiable_objective(parameters))
            history.append(final_energy)
            optimum = np.asarray(physical_parameters(parameters), dtype=np.float64)
            gamma_best, beta_best = optimum[: self.p].copy(), optimum[self.p :].copy()
            return OptimizationResult(
                gammas=gamma_best,
                betas=beta_best,
                energy=final_energy,
                history=tuple(history),
                success=True,
                message="Adam completed the requested number of iterations",
                evaluations=max_iterations + 1,
                nfev=max_iterations + 1,
                # Adam has no internal convergence test (unlike COBYLA's tol
                # trust-region criterion): it simply runs the fixed iteration
                # budget, so "converged" would be an unsupported claim.
                optimizer_success=True,
                termination_reason="fixed_iteration_budget_completed",
                gamma_best=gamma_best,
                beta_best=beta_best,
                best_mean_energy=final_energy,
            )

        raise ValueError("method must be 'cobyla' or 'adam'")

    def _scale_admissible_states(self):
        """Feasible subspace states free of A47 forbidden states (A54), or None."""
        excluded = getattr(self, "scale_excluded_variables", ())
        pairs = getattr(self, "scale_excluded_pairs", ())
        if not excluded and not pairs:
            return None
        bits = np.asarray(self._subspace_bits, dtype=bool)
        mask = np.ones(len(bits), dtype=bool)
        for v in excluded:
            mask &= ~bits[:, v]
        for a, b in pairs:
            mask &= ~(bits[:, a] & bits[:, b])
        return mask

    def parameter_scale(self, mode: str = "max_coefficient") -> float:
        """Gamma normalisation: physical gamma = internal gamma / scale.

        ``max_coefficient`` uses the largest Ising coefficient; ``feasible_iqr``
        the interquartile range of feasible energies (classical preprocessing).
        Geometry-forbidden states (A47) are excluded from both scales (A54).
        Shared by ``optimize_robust`` and by parameter transfer, so transferred
        internal angles are rescaled exactly as the optimizer scaled them.
        """
        if mode not in ("max_coefficient", "feasible_iqr"):
            raise ValueError("parameter_scale must be 'max_coefficient' or 'feasible_iqr'")
        self._ensure_subspace_cache()
        if mode == "max_coefficient":
            scale = self.gamma_scale
        else:
            energies = np.asarray(self._subspace_energies, dtype=float)
            admissible = self._scale_admissible_states()
            if admissible is not None and admissible.any():
                energies = energies[admissible]
            scale = max(float(np.subtract(*np.quantile(energies, [.75, .25]))), 1.)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Computed parameter scale is not a positive finite number")
        return float(scale)

    def solve_with_measurement_ledger(
        self, *,
        max_evals: int = 90, restarts: int = 4,
        objective: str = "cvar", cvar_alpha: float = 0.1,
        eval_shots: int = 500,
        parameter_scale: str = "max_coefficient",
        output_shots: int = 1000,
        energy_window: float = 2.0,
        ground_state: Optional[GroundStateResult] = None,
    ) -> Dict[str, Any]:
        """Run the budgeted finite-shot CVaR optimizer, then draw the final output sample.

        Composes :meth:`optimize_robust` (parameter search under a finite
        measurement budget) with :meth:`sample` (drawing ``output_shots``
        output measurements at the best parameters found -- ``gamma_best``/
        ``beta_best`` -- regardless of whether ``optimize_robust`` reports
        ``optimizer_success``), and returns everything as a single plain
        ``dict`` so it can be logged, serialized, or inspected without
        importing the dataclasses defined in this module.

        Args:
            max_evals, restarts, objective, cvar_alpha, eval_shots,
                parameter_scale: Forwarded to :meth:`optimize_robust`.
            output_shots: Number of output measurement shots drawn from the
                optimized circuit after optimization completes (default
                1000, matching this project's ``--outputs`` CLI
                convention). Must be a positive integer.
            energy_window: Forwarded to :meth:`sample` as its
                ``energy_window`` -- the energy window (default 2.0, same
                units as the physical objective) above the exact ground
                energy used for ``low_energy_fraction``.
            ground_state: Optional precomputed :class:`GroundStateResult`
                to avoid re-enumerating the feasible space when the caller
                already has one.

        Returns:
            A dict with keys ``"gammas"``/``"gamma_best"``,
            ``"betas"``/``"beta_best"``, ``"energy"``/``"best_mean_energy"``,
            ``"objective_name"``, ``"objective_value"``, ``"history"``,
            ``"optimizer_success"``, ``"termination_reason"``,
            ``"message"``, ``"restart_records"``, ``"quantum_sample"`` (the
            full :class:`QuantumSampleResult` from the final measurement,
            including ``bitstring_entropy``/``low_energy_fraction``/
            ``ground_state_hit``), the same three output-sampling
            diagnostics mirrored as top-level keys for convenience, and
            ``"measurement_ledger"`` -- a nested dict with ``nfev``,
            ``eval_shots``, ``total_opt_shots``, ``output_shots``, and
            ``total_measurement_shots`` (``total_opt_shots +
            output_shots``: every measurement -- optimization and output
            combined -- consumed by this call).

        Raises:
            ValueError: If ``output_shots`` is not a positive integer, or
                propagated from :meth:`optimize_robust` / :meth:`sample`.
        """
        if isinstance(output_shots, bool) or int(output_shots) != output_shots or output_shots <= 0:
            raise ValueError("output_shots must be a positive integer")
        output_shots = int(output_shots)

        optimized = self.optimize_robust(
            max_evals=max_evals, restarts=restarts, objective=objective, cvar_alpha=cvar_alpha,
            eval_shots=eval_shots, parameter_scale=parameter_scale,
        )
        # Always sample at the best parameters found, independent of optimizer_success.
        quantum_sample = self.sample(
            optimized, shots=output_shots, ground_state=ground_state, energy_window=energy_window,
        )

        total_opt_shots = int(optimized.shot_ledger.get("total_opt_shots", optimized.total_opt_shots))
        measurement_ledger: Dict[str, Any] = {
            "nfev": optimized.nfev,
            "eval_shots": optimized.eval_shots,
            "total_opt_shots": total_opt_shots,
            "output_shots": output_shots,
            "total_measurement_shots": total_opt_shots + output_shots,
            "restarts": restarts,
            "max_evals": max_evals,
            "objective": objective,
            "cvar_alpha": cvar_alpha,
        }
        return {
            "gammas": optimized.gammas,
            "betas": optimized.betas,
            "gamma_best": optimized.gamma_best,
            "beta_best": optimized.beta_best,
            "energy": optimized.energy,
            "best_mean_energy": optimized.best_mean_energy,
            "objective_name": optimized.objective_name,
            "objective_value": optimized.objective_value,
            "history": optimized.history,
            "optimizer_success": optimized.optimizer_success,
            "termination_reason": optimized.termination_reason,
            "success": optimized.success,
            "message": optimized.message,
            "restart_records": optimized.restart_records,
            "quantum_sample": quantum_sample,
            "bitstring_entropy": quantum_sample.bitstring_entropy,
            "low_energy_fraction": quantum_sample.low_energy_fraction,
            "ground_state_hit": quantum_sample.ground_state_hit,
            "measurement_ledger": measurement_ledger,
        }
