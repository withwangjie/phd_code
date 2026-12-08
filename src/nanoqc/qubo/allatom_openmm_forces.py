"""OpenMM nonbonded tables, overflow guards, and capped L-BFGS minimization."""
from __future__ import annotations

import math
import os
from typing import Any, Optional, Sequence
import numpy as np
from nanoqc.structure.physical_quality import (
    EXTREME_NONBONDED_FLOOR_ANGSTROM,
    RELAX_FORCE_TOLERANCE_KJ_MOL_NM,
)

# A46: L-BFGS (Liu & Nocedal 1989) with a per-atom step cap. Amber ff14SB
# hydroxyl hydrogens (type protein-HO: Ser HG, Thr HG1, Tyr HH, ASH HD2, GLH
# HE2, HYP HD1) have zero Lennard-Jones repulsion, so their Coulomb attraction
# to an oppositely charged atom is unbounded as the distance goes to zero.
# SciPy's L-BFGS-B takes a first trial step of length 1 in coordinate units
# (stp = min(1/dnorm, stpmx) at iteration 0; 1 nm here) and later full
# quasi-Newton steps, and its line search accepts any energy decrease, so it
# can jump into that basin. Capping every iteration's displacement of each
# atom, as GROMACS steepest descent caps it with emstep, keeps each step
# local; the quasi-Newton history is kept, so total travel is limited only by
# the iteration cap. A step cap alone does not remove the basin (7WKI, A50).
MINIMIZER_MAX_ATOM_STEP_NM = 0.03
MINIMIZER_HISTORY = 10
_ARMIJO = 1e-4
_MAX_BACKTRACKS = 40
# OpenMM's CUDA platform accumulates forces only in a 64-bit fixed-point
# buffer, converting by multiplying by 2**32 (OpenMM developer guide; OpenCL
# uses such a buffer too), so no force component above 2**31 kJ/mol/nm is
# representable in any precision mode. The guide does not define what happens
# beyond that range; on the server, three atoms reported the identical
# magnitude 2**31*sqrt(3) (7NXX seed 43), so such output cannot be trusted.
# A carbon 0.5 A from a hydrogen exceeds the limit. Whether that can happen is
# therefore decided from geometry, never from the GPU's own output: if any interacting pair with a movable
# atom is closer than the distance at which the strongest Lennard-Jones pair
# of the System reaches 1/64 of the limit, energy and forces are recomputed on
# the double-precision Reference platform from the same System. Otherwise the
# GPU result is used unchanged.
FIXED_POINT_FORCE_LIMIT_KJ_MOL_NM = 2.0 ** 31
_PAIR_FORCE_BUDGET = FIXED_POINT_FORCE_LIMIT_KJ_MOL_NM / 64


class _NonbondedTables:
    """Per-particle and per-exception nonbonded parameters of one System (A60).

    Read once per builder and shared by every minimization and audit; masses,
    which differ between the frozen-atom copies, do not enter. Values are the
    raw quantities in OpenMM's internal units (nm, kJ/mol, e), which is what
    ``value_in_unit`` would return, without its per-call conversion cost.
    """

    def __init__(self, force: Any) -> None:
        n = force.getNumParticles()
        params = [force.getParticleParameters(i) for i in range(n)]
        self.charge = np.array([q._value for q, _, _ in params], dtype=float)
        self.sigma = np.array([s._value for _, s, _ in params], dtype=float)
        self.epsilon = np.array([e._value for _, _, e in params], dtype=float)
        self.excluded: set[tuple[int, int]] = set()
        self.exceptions: dict[tuple[int, int], tuple[float, float, float]] = {}
        for k in range(force.getNumExceptions()):
            i, j, qq, s, e = force.getExceptionParameters(k)
            pair = (min(i, j), max(i, j))
            if qq._value == 0.0 and e._value == 0.0:
                self.excluded.add(pair)
            else:
                self.exceptions[pair] = (float(qq._value), float(s._value), float(e._value))
        types = np.unique(np.column_stack([self.sigma, self.epsilon]), axis=0)
        sigma_ij = 0.5 * (types[:, 0][:, None] + types[:, 0][None, :])
        epsilon_ij = np.sqrt(np.outer(types[:, 1], types[:, 1]))
        strength = float(np.max(epsilon_ij * sigma_ij ** 12, initial=0.0))
        for _, s, e in self.exceptions.values():
            strength = max(strength, e * s ** 12)
        self.strength = strength

    @classmethod
    def of(cls, system: Any) -> Optional["_NonbondedTables"]:
        import openmm as mm
        nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
        return cls(nonbonded[0]) if len(nonbonded) == 1 else None


def _nonbonded_exclusions_and_wall(system: Any) -> tuple[set[tuple[int, int]], float] | None:
    """Fully excluded pairs (1-2, 1-3) and the strongest r^-12 wall of a System.

    Returns None when the System has no single NonbondedForce. The wall is
    epsilon*sigma^12 maximized over Lorentz-Berthelot combinations of the
    particle types and over the explicit parameters of every nonzero exception.
    """
    tables = _NonbondedTables.of(system)
    return None if tables is None else (tables.excluded, tables.strength)


class _ClosePairs:
    """Interacting pairs with a movable atom closer than a radius.

    Frozen atoms never move during a minimization, so their tree is built once;
    each query only places the movable atoms.
    """

    def __init__(self, start_nm: np.ndarray, movable: Sequence[int],
                 excluded: set[tuple[int, int]]) -> None:
        from scipy.spatial import cKDTree
        self._tree_type = cKDTree
        self.movable = np.asarray(sorted(movable), dtype=np.int64)
        moving = set(self.movable.tolist())
        self.frozen = np.asarray([i for i in range(len(start_nm)) if i not in moving], dtype=np.int64)
        self.frozen_tree = cKDTree(start_nm[self.frozen]) if len(self.frozen) else None
        self.excluded = excluded

    def __call__(self, positions_nm: np.ndarray, radius_nm: float) -> list[tuple[int, int]]:
        pairs = set()
        moving_xyz = positions_nm[self.movable]
        if self.frozen_tree is not None:
            for i, neighbours in zip(self.movable, self.frozen_tree.query_ball_point(moving_xyz, radius_nm)):
                for k in neighbours:
                    pair = (min(i, int(self.frozen[k])), max(i, int(self.frozen[k])))
                    if pair not in self.excluded:
                        pairs.add(pair)
        for a, b in self._tree_type(moving_xyz).query_pairs(radius_nm):
            pair = (min(self.movable[a], self.movable[b]), max(self.movable[a], self.movable[b]))
            if pair not in self.excluded:
                pairs.add((int(pair[0]), int(pair[1])))
        return sorted(pairs)


class _ExactForces:
    """Energy and forces at given positions, exact even under severe overlaps."""

    def __init__(self, context: Any, movable: set[int],
                 tables: Optional[_NonbondedTables] = None) -> None:
        import openmm as mm
        self._mm = mm
        self.context = context
        self.movable = np.asarray(sorted(movable), dtype=np.int64)
        self.reference = None
        self.reference_evaluations = 0
        # OpenMM's CPU platform accumulates forces/energies in single precision
        # (float32, max ~3.4e38) and CUDA uses a fixed-point buffer; both can
        # overflow on severe steric overlaps, so only Reference (float64) is unguarded.
        self.guarded = context.getPlatform().getName() != "Reference"
        self.safe_distance_nm = None
        self.excluded: set[tuple[int, int]] = set()
        self._pairs = None
        if not self.guarded:
            return
        tables = tables if tables is not None else _NonbondedTables.of(context.getSystem())
        if tables is None:
            self.safe_distance_nm = float("inf")   # unknown pair potential: always exact
            return
        self.excluded = tables.excluded
        # Screening radius: beyond it no pair of the System can exceed the
        # per-pair budget (|F_LJ(r)| <= 48 epsilon sigma^12 / r^13).
        self.safe_distance_nm = float((48.0 * tables.strength / _PAIR_FORCE_BUDGET) ** (1 / 13))
        # A58: inside it, each pair is bounded with its own parameters.
        self._charge, self._sigma, self._epsilon = tables.charge, tables.sigma, tables.epsilon
        self._exceptions = tables.exceptions

    def pair_force_bound(self, i: int, j: int, distance_nm: float) -> float:
        """Upper bound on the nonbonded force magnitude of one pair, kJ/mol/nm."""
        r = max(float(distance_nm), 1e-12)
        if (min(i, j), max(i, j)) in self._exceptions:
            qq, sigma, epsilon = self._exceptions[(min(i, j), max(i, j))]
        else:
            qq = self._charge[i] * self._charge[j]
            sigma = 0.5 * (self._sigma[i] + self._sigma[j])
            epsilon = math.sqrt(self._epsilon[i] * self._epsilon[j])
        return (48.0 * epsilon * sigma ** 12 / r ** 13
                + 138.935456 * abs(qq) / r ** 2)

    def needs_reference(self, positions_nm: np.ndarray) -> bool:
        """Whether any atom's summed pair-force bound may exceed 1/8 of the limit (A58)."""
        if not self.guarded:
            return False
        if not np.isfinite(self.safe_distance_nm):
            return True
        if self._pairs is None:
            # Frozen atoms keep these positions for the life of this object.
            self._pairs = _ClosePairs(positions_nm, self.movable, self.excluded)
        per_atom: dict[int, float] = {}
        for i, j in self._pairs(positions_nm, self.safe_distance_nm):
            bound = self.pair_force_bound(i, j, float(np.linalg.norm(positions_nm[i] - positions_nm[j])))
            for atom in (i, j):
                per_atom[atom] = per_atom.get(atom, 0.0) + bound
                if per_atom[atom] >= FIXED_POINT_FORCE_LIMIT_KJ_MOL_NM / 8:
                    return True
        return False

    def __call__(self, positions_nm: np.ndarray, unit: Any) -> tuple[float, np.ndarray]:
        target = self.context
        if self.needs_reference(positions_nm):
            if self.reference is None:
                mm = self._mm
                self.reference = mm.Context(self.context.getSystem(), mm.VerletIntegrator(0.001),
                                            mm.Platform.getPlatformByName("Reference"))
            target = self.reference
            self.reference_evaluations += 1
        target.setPositions(positions_nm * unit.nanometer)
        state = target.getState(getEnergy=True, getForces=True)
        energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        forces = np.asarray(state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoules_per_mole / unit.nanometer), dtype=np.float64)
        if self.guarded and target is self.context and (not math.isfinite(energy) or not np.isfinite(forces).all()):
            if self.reference is None:
                mm = self._mm
                self.reference = mm.Context(self.context.getSystem(), mm.VerletIntegrator(0.001),
                                            mm.Platform.getPlatformByName("Reference"))
            self.reference_evaluations += 1
            self.reference.setPositions(positions_nm * unit.nanometer)
            ref_state = self.reference.getState(getEnergy=True, getForces=True)
            energy = float(ref_state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
            forces = np.asarray(ref_state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole / unit.nanometer), dtype=np.float64)
        return energy, forces


def _capped_lbfgs(objective, x0: np.ndarray, *, max_iterations: int, max_atom_step: float,
                  force_tolerance: float, history: int = MINIMIZER_HISTORY,
                  callback=None, admissible=None) -> dict[str, Any]:
    """Minimize ``objective`` (energy, gradient) over flattened [atoms, 3] coordinates.

    Every accepted iteration moves each atom by at most ``max_atom_step``.
    Convergence is the exact force criterion only (gradient RMS at most
    ``force_tolerance``); there is no relative-energy stop. A backtracking
    failure with quasi-Newton history retries once along the steepest descent
    before stopping. ``admissible(trial, current)``, if given, can veto a
    trial point; a vetoed step is backtracked like one without sufficient
    decrease.
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    energy, gradient = objective(x)
    evaluations, iterations, resets = 1, 0, 0
    pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
    stop = None
    while True:
        if float(np.sqrt(np.mean(gradient ** 2))) <= force_tolerance:
            stop = "force_tolerance"
            break
        if iterations >= max_iterations:
            stop = "iteration_cap"
            break
        direction = -gradient.copy()
        if pairs:
            alphas = []
            for s, y, rho in reversed(pairs):
                alpha = rho * float(s @ direction)
                alphas.append(alpha)
                direction -= alpha * y
            s, y, _ = pairs[-1]
            direction *= float(s @ y) / float(y @ y)
            for (s, y, rho), alpha in zip(pairs, reversed(alphas)):
                direction += (alpha - rho * float(y @ direction)) * s
            if float(direction @ gradient) >= 0.0:
                pairs.clear()
                resets += 1
                direction = -gradient.copy()
        step = float(np.linalg.norm(direction.reshape(-1, 3), axis=1).max())
        if not pairs or step > max_atom_step:
            direction *= max_atom_step / step
        slope = float(direction @ gradient)
        scale = 1.0
        for _ in range(_MAX_BACKTRACKS):
            trial = x + scale * direction
            if admissible is not None and not admissible(trial, x):
                scale *= 0.5
                continue
            trial_energy, trial_gradient = objective(trial)
            evaluations += 1
            if trial_energy <= energy + _ARMIJO * scale * slope:
                break
            scale *= 0.5
        else:
            if pairs:
                pairs.clear()
                resets += 1
                continue
            stop = "line_search_failed"
            break
        s, y = trial - x, trial_gradient - gradient
        curvature = float(s @ y)
        if curvature > 1e-12 * float(np.linalg.norm(s) * np.linalg.norm(y)):
            pairs.append((s, y, 1.0 / curvature))
            del pairs[:-history]
        x, energy, gradient = trial, trial_energy, trial_gradient
        iterations += 1
        if callback is not None:
            callback(x, s)
    return dict(x=x, energy=energy, gradient=gradient, iterations=iterations,
                evaluations=evaluations, stop=stop, history_resets=resets)


def _minimize_movable_positions(context: Any, positions: np.ndarray,
                                movable: set[int], max_iterations: int,
                                unit: Any, tables: Optional[_NonbondedTables] = None
                                ) -> tuple[np.ndarray, dict[str, Any]]:
    """Minimize the exact OpenMM potential over movable coordinates only.

    OpenMM's LocalEnergyMinimizer can stop with substantial residual force when
    most particles have zero mass to enforce a fixed backbone.  Explicitly
    optimizing only the declared movable coordinates leaves the frozen atoms
    bitwise fixed and permits an independent force-based acceptance audit.
    """
    if max_iterations <= 0 or not movable:
        raise ValueError("Movable minimization needs a positive cap and atom set")
    start = np.asarray(positions, dtype=np.float64)
    if start.ndim != 2 or start.shape[1] != 3 or not np.isfinite(start).all():
        raise ValueError("Movable minimization requires finite [atoms,3] positions")
    indices = np.asarray(sorted(movable), dtype=np.int64)
    if indices[0] < 0 or indices[-1] >= len(start):
        raise ValueError("Movable atom index outside topology")

    if tables is None:
        tables = _NonbondedTables.of(context.getSystem())
    exact = _ExactForces(context, movable, tables)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        current = start.copy()
        current[indices] = flat.reshape(-1, 3)
        energy, forces = exact(current, unit)
        gradient = -forces[indices].ravel()
        if not math.isfinite(energy) or not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite energy or force during movable minimization")
        return energy, gradient

    # Relative objective convergence is unsafe for a severely clashing
    # structure: an enormous potential can change by less than its relative
    # tolerance while the remaining forces are still enormous, so only the
    # force criterion ends the minimization early.
    # Amber polar hydrogens with zero Lennard-Jones (HO) are pulled without
    # bound onto an oppositely charged atom once they overlap it, so no step
    # may bring an interacting pair below the absolute near-coincidence floor
    # closer than it already is. A physical minimum never has such a pair.
    found = None if tables is None else (tables.excluded, tables.strength)
    floor_nm = EXTREME_NONBONDED_FLOOR_ANGSTROM / 10.0
    vetoes = [0]

    close_pairs = _ClosePairs(start, indices, found[0]) if found is not None else None

    def admissible(trial: np.ndarray, current: np.ndarray) -> bool:
        if close_pairs is None:
            return True
        trial_xyz = start.copy()
        trial_xyz[indices] = trial.reshape(-1, 3)
        current_xyz = start.copy()
        current_xyz[indices] = current.reshape(-1, 3)
        for i, j in close_pairs(trial_xyz, floor_nm):
            if (np.linalg.norm(trial_xyz[i] - trial_xyz[j])
                    < np.linalg.norm(current_xyz[i] - current_xyz[j])):
                vetoes[0] += 1
                return False
        return True

    result = _capped_lbfgs(objective, start[indices].ravel(), max_iterations=max_iterations,
                           max_atom_step=MINIMIZER_MAX_ATOM_STEP_NM,
                           force_tolerance=RELAX_FORCE_TOLERANCE_KJ_MOL_NM,
                           admissible=admissible)
    final = start.copy()
    final[indices] = result["x"].reshape(-1, 3)
    if not np.isfinite(final).all():
        raise FloatingPointError("Nonfinite coordinates after movable minimization")
    context.setPositions(final * unit.nanometer)
    converged = result["stop"] == "force_tolerance"
    return final, dict(minimizer="lbfgs_exact_movable_capped_atom_step",
                       minimizer_max_atom_step_nm=MINIMIZER_MAX_ATOM_STEP_NM,
                       minimizer_history=MINIMIZER_HISTORY,
                       minimizer_iterations=result["iterations"],
                       minimizer_evaluations=result["evaluations"],
                       minimizer_stop_reason=result["stop"],
                       minimizer_reported_success=converged,
                       minimizer_force_verified_success=converged,
                       minimizer_restart_count=result["history_resets"],
                       minimizer_reference_platform_evaluations=exact.reference_evaluations,
                       minimizer_reference_distance_nm=exact.safe_distance_nm,
                       minimizer_overlap_floor_vetoes=vetoes[0])


# A50: Amber ff14SB (type inherited from Cornell et al. 1995) gives hydroxyl
# hydrogens (type protein-HO: Ser HG, Thr HG1, Tyr HH, ASH HD2, GLH HE2, HYP
# HD1; the only zero-epsilon protein type) no Lennard-Jones term. Their parent oxygen normally shields them, but
# not from atoms the oxygen is 1-3 excluded from: Tyr HH and its own ring
# carbon CE1/CE2 form a 1-4 pair with an attractive Coulomb term and no
# repulsion, so a relaxation can slide HH onto the ring (7WKI seed 42). These
# hydrogens get CHARMM's polar-hydrogen parameters (type H: epsilon 0.046
# kcal/mol, Rmin/2 0.2245 A; MacKerell et al. 1998, kept in CHARMM36), and
# their 1-4 pairs get the force field's own 1-4 Lennard-Jones scaling (0.5).
# At hydrogen-bond distances the added term is at most ~0.1 kcal/mol; at 1 A
# from a ring carbon it is about +270 kcal/mol. This hybrid is a
# study-specific modification, not a published validated force field.
POLAR_HYDROGEN_SIGMA_NM = 2 * 0.02245 / 2 ** (1 / 6)
POLAR_HYDROGEN_EPSILON_KJ_MOL = 0.046 * 4.184


# A64: the frozen structural model (Amber ff14SB with A50 polar-H shielding)
# and the two declared force-field sensitivity arms.
DEFAULT_STRUCTURE_FORCE_FIELD = "amber14_a50"
STRUCTURE_FORCE_FIELDS = {
    "amber14_a50": ("amber14-all.xml",),
    "amber14_unshielded": ("amber14-all.xml",),
    "charmm36": ("charmm36.xml",),
}


def _openmm_context(mm: Any, system: Any, integrator: Any) -> Any:
    """Use an explicit recorded platform; never silently fall back on failure."""
    name = os.environ.get("QP_OPENMM_PLATFORM", "Reference")
    if name not in ("Reference", "CPU", "CUDA"):
        raise ValueError("QP_OPENMM_PLATFORM must be Reference, CPU or CUDA")
    properties = {}
    if name == "CPU":
        properties["Threads"] = os.environ.get("OPENMM_CPU_THREADS", "8")
    elif name == "CUDA":
        precision = os.environ.get("QP_OPENMM_PRECISION", "double")
        if precision not in ("single", "mixed", "double"):
            raise ValueError("QP_OPENMM_PRECISION must be single, mixed or double")
        properties = {"Precision": precision, "DeviceIndex": os.environ.get("QP_OPENMM_DEVICE", "0")}
    return mm.Context(system, integrator, mm.Platform.getPlatformByName(name), properties)
