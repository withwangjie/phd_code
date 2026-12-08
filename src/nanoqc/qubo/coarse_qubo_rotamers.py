"""Coarse rotamer geometry, nonbonded energy, and site selection helpers."""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Optional, Sequence, Tuple
import numpy as np
from torch_geometric.data import Data
from nanoqc.qubo.qubo_types import AA_ORDER, COULOMB_KCAL_ANGSTROM, ForceFieldConfig, RotamerState, RotamerTemplate
from nanoqc.qubo.rotamer_library import _FLEXIBILITY_RANK, _NET_CHARGE, _SIDECHAIN_CHI_COUNT, _SIDECHAIN_REACH


def _normalize(vector: np.ndarray, *, tolerance: float = 1e-10) -> np.ndarray:
    """Return a unit vector and fail clearly for an unusable direction."""

    norm = float(np.linalg.norm(vector))
    if norm <= tolerance:
        raise ValueError("Cannot normalize a near-zero vector")
    return vector / norm


def _decode_amino_acids(x: np.ndarray) -> list[str]:
    """Decode strict 20-way one-hot residue identities from graph features."""

    if x.ndim != 2 or x.shape[1] < 21:
        raise ValueError(f"Expected x with at least 21 columns, got {x.shape}")
    residue_features = x[:, :20]
    if not np.allclose(residue_features.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("The first 20 node features must be one-hot encoded")
    if not np.all((np.isclose(residue_features, 0.0)) | (np.isclose(residue_features, 1.0))):
        raise ValueError("Amino-acid features contain non-binary values")
    return [AA_ORDER[index] for index in residue_features.argmax(axis=1)]


def _atom_parameters(kind: str) -> Tuple[float, float]:
    """Return coarse LJ sigma (A) and epsilon (kcal/mol) by pseudo-element."""

    parameters = {
        "C": (3.50, 0.12),
        "N": (3.25, 0.17),
        "O": (3.00, 0.20),
        "S": (3.60, 0.25),
    }
    return parameters[kind]


def _terminal_spec(amino_acid: str) -> list[Tuple[str, float]]:
    """Return terminal pseudo-elements and partial charges for one residue."""

    if amino_acid in "DE":
        return [("O", -0.65), ("O", -0.65), ("C", 0.30)]
    if amino_acid == "K":
        return [("N", 0.90), ("C", 0.10)]
    if amino_acid == "R":
        return [("N", 0.45), ("N", 0.45), ("C", 0.10)]
    if amino_acid in "NQ":
        return [("O", -0.30), ("N", 0.30)]
    if amino_acid in "STY":
        return [("O", -0.25), ("C", 0.25)]
    if amino_acid == "H":
        return [("N", 0.10), ("C", 0.00)]
    if amino_acid in "CM":
        return [("S", 0.00)]
    return [("C", _NET_CHARGE.get(amino_acid, 0.0))]


# Lateral spacing between terminal pseudo-atoms (see _generate_rotamer).
_TERMINAL_SPREAD_ANGSTROM = 0.38
# Largest distance of any candidate pseudo-atom from its own CA: the 1.53 A
# CB-like atom, or a terminal atom at ``reach`` along ``direction`` plus an
# orthogonal lateral spread. Used for an exact antigen neighbour pre-filter.
_MAX_PSEUDO_ATOM_OFFSET = max(
    [1.53] + [
        math.hypot(reach, 0.5 * (len(_terminal_spec(aa)) - 1) * _TERMINAL_SPREAD_ANGSTROM)
        for aa, reach in _SIDECHAIN_REACH.items()
    ]
) + 1e-6


def _nonbonded_energy(
    positions_a: np.ndarray,
    sigma_a: np.ndarray,
    epsilon_a: np.ndarray,
    charges_a: np.ndarray,
    positions_b: np.ndarray,
    sigma_b: np.ndarray,
    epsilon_b: np.ndarray,
    charges_b: np.ndarray,
    config: ForceFieldConfig,
) -> float:
    """Compute softened truncated LJ plus distance-dependent Coulomb energy."""

    if not len(positions_a) or not len(positions_b):
        return 0.0
    displacement = positions_a[:, None, :] - positions_b[None, :, :]
    distance = np.linalg.norm(displacement, axis=-1)
    active = distance < config.cutoff_angstrom
    if not np.any(active):
        return 0.0

    sigma = 0.5 * (sigma_a[:, None] + sigma_b[None, :])
    epsilon = np.sqrt(epsilon_a[:, None] * epsilon_b[None, :])
    distance_squared_soft = distance * distance + config.softcore_delta_angstrom**2
    effective_distance = np.sqrt(distance_squared_soft)

    # Exact soft-core form: 4 eps [(sigma^2/(r^2+delta^2))^6 - (...)^3].
    soft_ratio = sigma * sigma / distance_squared_soft
    lj = 4.0 * epsilon * (soft_ratio**6 - soft_ratio**3)
    cutoff_ratio = sigma * sigma / (
        config.cutoff_angstrom**2 + config.softcore_delta_angstrom**2
    )
    lj_shift = 4.0 * epsilon * (cutoff_ratio**6 - cutoff_ratio**3)
    lj = lj - lj_shift
    lj = np.clip(lj, -config.lj_attraction_cap, config.lj_repulsion_cap)

    hard_distance = config.hard_core_fraction * sigma
    overlap = np.maximum(hard_distance - distance, 0.0) / np.maximum(hard_distance, 1e-8)
    hard_penalty = config.hard_sphere_penalty * overlap**2

    charge_product = charges_a[:, None] * charges_b[None, :]
    dielectric = config.dielectric_base + config.dielectric_slope * distance
    coulomb = COULOMB_KCAL_ANGSTROM * charge_product / (
        dielectric * effective_distance
    )
    cutoff_dielectric = (
        config.dielectric_base
        + config.dielectric_slope * config.cutoff_angstrom
    )
    shifted_distance = math.sqrt(
        config.cutoff_angstrom ** 2 + config.softcore_delta_angstrom ** 2
    )
    coulomb_shift = COULOMB_KCAL_ANGSTROM * charge_product / (
        cutoff_dielectric * shifted_distance
    )
    coulomb = np.clip(
        coulomb - coulomb_shift,
        -config.coulomb_cap,
        config.coulomb_cap,
    )
    total = np.where(active, lj + hard_penalty + coulomb, 0.0)
    return float(total.sum())


class CoarseQUBORotamersMixin:
    """Site selection, rotamer budget allocation, and coarse rotamer generation."""

    def _validate_graph(self, data: Data) -> Tuple[np.ndarray, np.ndarray, list[str]]:
        """Move required graph fields to CPU and validate their semantics."""

        if not hasattr(data, "x") or not hasattr(data, "pos"):
            raise ValueError("data must contain x and pos")
        x = data.x.detach().cpu().numpy().astype(np.float64, copy=False)
        pos = data.pos.detach().cpu().numpy().astype(np.float64, copy=False)
        if pos.shape != (x.shape[0], 3) or not np.isfinite(pos).all():
            raise ValueError(f"pos must be finite [N, 3], got {pos.shape}")
        amino_acids = _decode_amino_acids(x)
        groups = x[:, -1]
        if not np.all(np.isclose(groups, 0.0) | np.isclose(groups, 1.0)):
            raise ValueError("x[:, -1] must contain binary partner labels")
        return x, pos, amino_acids

    def _select_sites(self, data: Data, x: np.ndarray) -> np.ndarray:
        """Choose marked VHH sites, ranked by model interface score."""

        vhh = np.isclose(x[:, -1], 0.0)
        if hasattr(data, "is_active"):
            selected = data.is_active.detach().cpu().numpy().astype(bool)
            mask_name = "is_active"
        elif hasattr(data, "selected_vhh_mask"):
            selected = data.selected_vhh_mask.detach().cpu().numpy().astype(bool)
            mask_name = "selected_vhh_mask"
        else:
            selected = vhh
            mask_name = "implicit VHH mask"
        if mask_name != "implicit VHH mask":
            if selected.shape != (len(x),):
                raise ValueError(f"{mask_name} must have shape [N]")
            if np.any(selected & ~vhh):
                raise ValueError(f"{mask_name} marks a non-VHH node")
        indices = np.flatnonzero(selected)
        if self.rotamer_mode in ("dunbrack2010", "pyrosetta_dun10"):
            if not hasattr(data, "backbone_phi") or not hasattr(data, "backbone_psi"):
                raise ValueError("Dunbrack mode requires backbone_phi/backbone_psi")
            phi = data.backbone_phi.detach().cpu().numpy().astype(np.float64)
            psi = data.backbone_psi.detach().cpu().numpy().astype(np.float64)
            if phi.shape != (len(x),) or psi.shape != (len(x),):
                raise ValueError("backbone_phi/backbone_psi must have shape [N]")
            allowed = np.asarray([
                (amino not in {"A","G","P","C"}) and math.isfinite(phi[idx]) and math.isfinite(psi[idx])
                for idx, amino in enumerate(_decode_amino_acids(x))
            ], dtype=bool)
            indices = np.flatnonzero(selected & allowed)
        if not len(indices):
            raise ValueError("No eligible selected VHH residues were found for the requested rotamer model")

        if hasattr(data, "interface_score"):
            scores = data.interface_score.detach().cpu().numpy()
            if scores.shape != (len(x),) or not np.isfinite(scores).all():
                raise ValueError("interface_score must be finite with shape [N]")
        else:
            scores = np.zeros(len(x), dtype=np.float64)
        order = sorted(indices.tolist(), key=lambda i: (-float(scores[i]), i))
        return np.asarray(order[: self.max_sites], dtype=np.int64)

    def _allocate_rotamer_counts(
        self,
        site_indices: np.ndarray,
        amino_acids: Sequence[str],
        site_scores: Optional[Sequence[float]] = None,
    ) -> list[int]:
        """Allocate 3--6 retained states/site under the global variable budget.

        Flexibility supplies the baseline target (3/4/5/6 states for 0--1/2/3/4+
        chi torsions).  Interface importance breaks ties when the global <=30-bit
        budget requires contraction or permits expansion.
        """

        site_count = len(site_indices)
        minimum_possible = 3 * site_count
        maximum_possible = 6 * site_count
        if minimum_possible > self.max_variables:
            raise ValueError(
                f"{site_count} sites require at least {minimum_possible} variables "
                f"at 3 states/site; limit is {self.max_variables}"
            )
        if maximum_possible < self.min_variables:
            raise ValueError(
                f"{site_count} sites can provide at most {maximum_possible} variables; "
                f"need at least {self.min_variables}"
            )

        if site_scores is None:
            importance = np.zeros(site_count, dtype=np.float64)
        else:
            importance = np.asarray(site_scores, dtype=np.float64)
            if importance.shape != (site_count,) or not np.isfinite(importance).all():
                raise ValueError("site_scores must be finite with one value per selected site")

        def preferred_count(node: int) -> int:
            chi = _SIDECHAIN_CHI_COUNT.get(amino_acids[int(node)], 1)
            if chi <= 1:
                return 3
            if chi == 2:
                return 4
            if chi == 3:
                return 5
            return 6

        counts = [preferred_count(int(node)) for node in site_indices]

        # Contract least important / least flexible sites first, never below 3.
        while sum(counts) > self.max_variables:
            candidates = [idx for idx, count in enumerate(counts) if count > 3]
            if not candidates:
                break
            chosen = min(
                candidates,
                key=lambda idx: (
                    float(importance[idx]),
                    _SIDECHAIN_CHI_COUNT.get(amino_acids[int(site_indices[idx])], 1),
                    _FLEXIBILITY_RANK.get(amino_acids[int(site_indices[idx])], 0),
                    int(site_indices[idx]),
                ),
            )
            counts[chosen] -= 1

        # If a caller requests a larger minimum dimension, spend remaining bits
        # on the most important/flexible sites, never above six.
        while sum(counts) < self.min_variables:
            candidates = [idx for idx, count in enumerate(counts) if count < 6]
            if not candidates:
                break
            chosen = max(
                candidates,
                key=lambda idx: (
                    float(importance[idx]),
                    _SIDECHAIN_CHI_COUNT.get(amino_acids[int(site_indices[idx])], 1),
                    _FLEXIBILITY_RANK.get(amino_acids[int(site_indices[idx])], 0),
                    -int(site_indices[idx]),
                ),
            )
            counts[chosen] += 1

        total = sum(counts)
        if not self.min_variables <= total <= self.max_variables:
            raise RuntimeError(f"Internal rotamer allocation error: {total} variables")
        if any(count < 3 or count > 6 for count in counts):
            raise AssertionError(f"Invalid per-site state allocation: {counts}")
        return counts


    def _local_frame(
        self,
        node_index: int,
        pos: np.ndarray,
        x: np.ndarray,
        chain_ids: np.ndarray,
        antigen_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a right-handed local frame from CA and interface directions.

        This is a COARSE geometric approximation (nearest same-chain CA
        neighbors plus nearest ligand atom), not a real N-CA-CB-CG sidechain
        dihedral frame. See the AllAtomInterfaceQUBOBuilder docstring for the
        physically-real chi1 frame used in all-atom validation; the two are
        not interchangeable.
        """

        center = pos[node_index]
        same_chain = np.flatnonzero(
            (chain_ids == chain_ids[node_index])
            & np.isclose(x[:, -1], 0.0)
            & (np.arange(len(pos)) != node_index)
        )
        ligand_pos = (pos[np.isclose(x[:, -1], 1.0)] if antigen_pos is None else antigen_pos)

        if len(same_chain):
            distances = np.linalg.norm(pos[same_chain] - center, axis=1)
            nearest = same_chain[np.argsort(distances)[:2]]
            if len(nearest) == 2:
                tangent_raw = pos[nearest[1]] - pos[nearest[0]]
            else:
                tangent_raw = pos[nearest[0]] - center
        elif len(ligand_pos):
            nearest_ligand = ligand_pos[np.argmin(np.linalg.norm(ligand_pos - center, axis=1))]
            tangent_raw = nearest_ligand - center
        else:
            tangent_raw = np.array([1.0, 0.0, 0.0])
        tangent = _normalize(tangent_raw)

        candidates: list[np.ndarray] = []
        if len(ligand_pos):
            nearest_ligand = ligand_pos[np.argmin(np.linalg.norm(ligand_pos - center, axis=1))]
            candidates.append(nearest_ligand - center)
        if len(same_chain):
            candidates.extend(pos[index] - center for index in same_chain[:3])
        candidates.extend(
            np.eye(3)[index] for index in np.argsort(np.abs(np.eye(3) @ tangent))
        )

        normal: Optional[np.ndarray] = None
        for candidate in candidates:
            perpendicular = candidate - np.dot(candidate, tangent) * tangent
            if np.linalg.norm(perpendicular) > 1e-8:
                normal = _normalize(perpendicular)
                break
        if normal is None:
            raise ValueError("Unable to construct a local residue frame")
        binormal = _normalize(np.cross(tangent, normal))
        return tangent, normal, binormal

    def _generate_rotamer(
        self,
        site_index: int,
        node_index: int,
        amino_acid: str,
        template: RotamerTemplate,
        pos: np.ndarray,
        x: np.ndarray,
        chain_ids: np.ndarray,
        rotamer_index: int,
        antigen_pos: Optional[np.ndarray] = None,
    ) -> RotamerState:
        """Attach residue-specific pseudo-atoms in a local chi1 orientation."""

        tangent, normal, binormal = self._local_frame(
            node_index, pos, x, chain_ids, antigen_pos
        )
        angle = math.radians(template.chi1_degrees)
        radial = math.cos(angle) * normal + math.sin(angle) * binormal
        direction = _normalize(0.25 * tangent + 0.9682458 * radial)
        lateral = _normalize(-math.sin(angle) * normal + math.cos(angle) * binormal)
        center = pos[node_index]
        reach = _SIDECHAIN_REACH[amino_acid]

        positions = [center + 1.53 * direction]
        kinds = ["C"]
        charges = [0.0]
        terminal = _terminal_spec(amino_acid)
        for terminal_index, (kind, charge) in enumerate(terminal):
            spread = (terminal_index - 0.5 * (len(terminal) - 1)) * _TERMINAL_SPREAD_ANGSTROM
            positions.append(center + reach * direction + spread * lateral)
            kinds.append(kind)
            charges.append(charge)
        parameters = [_atom_parameters(kind) for kind in kinds]
        sigma = np.asarray([item[0] for item in parameters], dtype=np.float64)
        epsilon = np.asarray([item[1] for item in parameters], dtype=np.float64)
        return RotamerState(
            site_index=site_index,
            node_index=node_index,
            amino_acid=amino_acid,
            rotamer_index=rotamer_index,
            chi1_degrees=template.chi1_degrees,
            prior_probability=template.prior_probability,
            positions=np.asarray(positions, dtype=np.float64),
            sigma=sigma,
            epsilon=epsilon,
            charges=np.asarray(charges, dtype=np.float64),
            chi_degrees=tuple(float(v) for v in (template.chi_degrees or (template.chi1_degrees,))),
            chi_sigmas=tuple(float(v) for v in template.chi_sigmas),
        )

    def _lambda_lower_bound(
        self,
        self_energy: np.ndarray,
        pair_energy: np.ndarray,
        site_to_variables: Mapping[int, Tuple[int, ...]],
    ) -> float:
        """Bound any single-bit physical gain before adding one-hot penalties.

        For each variable, this uses its absolute self term plus the maximum
        absolute interaction with every *other* site. The maximum incident
        bound dominates the most attractive individual pair and is deliberately
        conservative for both missing-choice and multiple-choice violations.
        """

        variable_site = {
            variable: site
            for site, variables in site_to_variables.items()
            for variable in variables
        }
        incident_bounds = []
        for variable in range(len(self_energy)):
            bound = abs(float(self_energy[variable]))
            for other_site, other_variables in site_to_variables.items():
                if other_site == variable_site[variable]:
                    continue
                values = [
                    pair_energy[min(variable, other), max(variable, other)]
                    for other in other_variables
                ]
                bound += max(abs(float(value)) for value in values)
            incident_bounds.append(bound)
        raw_bound = max(incident_bounds, default=1.0)
        return max(1.0, raw_bound) * (1.0 + self.penalty_margin) + 1e-6


def _combinations(values: Iterable[int]) -> Iterable[Tuple[int, int]]:
    """Yield sorted unique pairs from a small variable-index collection."""

    items = tuple(values)
    for left_index in range(len(items)):
        for right_index in range(left_index + 1, len(items)):
            yield items[left_index], items[right_index]
