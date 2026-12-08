"""All-atom candidate admissibility, polar-H shielding, and virtual graph fixture."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch_geometric.data import Data
from nanoqc.qubo.allatom_openmm_forces import (
    DEFAULT_STRUCTURE_FORCE_FIELD,
    POLAR_HYDROGEN_EPSILON_KJ_MOL,
    POLAR_HYDROGEN_SIGMA_NM,
    STRUCTURE_FORCE_FIELDS,
    _NonbondedTables,
)
from nanoqc.qubo.qubo_types import AA_INDEX
from nanoqc.structure.physical_quality import EXTREME_NONBONDED_FLOOR_ANGSTROM

# A47 (revised): a discrete rotamer state is geometrically impossible if it
# puts an interacting atom pair under either A45 input floor: any two atoms
# closer than the 0.4-A near-coincidence floor, or two heavy atoms closer
# than 1.0 A, against a fixed atom or against a state at another site. Their
# raw r^-12 energies (up to 1e14 kcal/mol) would exhaust the float64
# precision of the QUBO. Hydrogen contacts between 0.4 and 1.0 A are not
# impossible (relaxation removes them) and keep their Amber energies.
DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM = 1.0          # heavy-heavy
DISCRETE_STATE_ALL_ATOM_FLOOR_ANGSTROM = EXTREME_NONBONDED_FLOOR_ANGSTROM   # any elements


def _tabulated_lj_to_nonbonded(system: Any, positions_nm: np.ndarray) -> dict[str, Any]:
    """Move CHARMM36's tabulated LJ into NonbondedForce, exactly or not at all (A64).

    OpenMM's charmm36.xml keeps every Lennard-Jones term in a
    CustomNonbondedForce of per-type tables, acoef/r^12 - bcoef/r^6, so that
    NBFIX pairs can be represented; NonbondedForce carries charges only. The
    site-switched decomposition (A56), the overflow guard (A58), the overlap
    veto and the admissibility screen all read LJ from NonbondedForce. When
    every type pair present follows Lorentz-Berthelot (no NBFIX pair in this
    system), per-type sigma/epsilon from the table diagonal reproduce every
    entry; they are written to NonbondedForce, the custom force is removed, and
    the total energy is required to be unchanged. Otherwise this raises.
    """
    import openmm as mm
    custom = [(i, f) for i, f in enumerate(system.getForces()) if isinstance(f, mm.CustomNonbondedForce)]
    if not custom:
        return dict(converted=False, reason="no CustomNonbondedForce")
    if len(custom) != 1:
        raise ValueError("Expected one tabulated LJ CustomNonbondedForce")
    index, force = custom[0]
    expression = force.getEnergyFunction().replace(" ", "").rstrip(";")
    if expression != "acoef(type1,type2)/r^12-bcoef(type1,type2)/r^6":
        raise ValueError(f"Unsupported CustomNonbondedForce expression: {force.getEnergyFunction()}")
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nonbonded) != 1:
        raise ValueError("Expected exactly one NonbondedForce")
    nb = nonbonded[0]
    tables = {}
    for k in range(force.getNumTabulatedFunctions()):
        nx, ny, values = force.getTabulatedFunction(k).getFunctionParameters()
        tables[force.getTabulatedFunctionName(k)] = np.asarray(values, dtype=float).reshape(ny, nx).T
    A, B = tables["acoef"], tables["bcoef"]
    types = [int(round(force.getParticleParameters(i)[0])) for i in range(force.getNumParticles())]
    used = sorted(set(types))
    sigma, epsilon = {}, {}
    for t in used:
        a, b = A[t, t], B[t, t]
        if a <= 0.0 or b <= 0.0:
            if a != 0.0 or b != 0.0:
                raise ValueError(f"LJ type {t} has inconsistent coefficients")
            sigma[t], epsilon[t] = 0.1, 0.0
        else:
            sigma[t], epsilon[t] = (a / b) ** (1.0 / 6.0), b * b / (4.0 * a)
    worst = 0.0
    for i, ti in enumerate(used):
        for tj in used[i:]:
            s = 0.5 * (sigma[ti] + sigma[tj]); e = math.sqrt(epsilon[ti] * epsilon[tj])
            for table, power in ((A, 12), (B, 6)):
                expected = 4.0 * e * s ** power
                error = abs(table[ti, tj] - expected) / max(abs(table[ti, tj]), 1e-30)
                if table[ti, tj] == 0.0 and expected == 0.0:
                    error = 0.0
                worst = max(worst, error)
                if error > 1e-6:
                    raise ValueError(f"CHARMM36 type pair ({ti},{tj}) is not Lorentz-Berthelot (NBFIX); "
                                     "the tabulated LJ cannot be represented exactly in NonbondedForce")
    exclusions = {tuple(sorted(force.getExclusionParticles(k))) for k in range(force.getNumExclusions())}
    exceptions = {tuple(sorted(nb.getExceptionParameters(k)[:2])) for k in range(nb.getNumExceptions())}
    if exclusions != exceptions:
        raise ValueError("Tabulated LJ exclusions differ from NonbondedForce exceptions")

    def energy(target):
        integrator = mm.VerletIntegrator(0.001)
        context = mm.Context(target, integrator, mm.Platform.getPlatformByName("Reference"))
        context.setPositions(positions_nm)
        return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(mm.unit.kilojoule_per_mole)

    before = energy(mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system)))
    for i, t in enumerate(types):
        charge, _, _ = nb.getParticleParameters(i)
        nb.setParticleParameters(i, charge, sigma[t] * mm.unit.nanometer, epsilon[t] * mm.unit.kilojoule_per_mole)
    system.removeForce(index)
    after = energy(system)
    if abs(after - before) > 1e-7 * max(1.0, abs(before)):
        raise ValueError(f"LJ transfer changed the energy: {before} -> {after} kJ/mol")
    return dict(converted=True, lj_types=len(used), max_relative_table_error=float(worst),
                energy_before_kj_mol=before, energy_after_kj_mol=after)


def _shield_zero_lj_polar_hydrogens(system: Any, topology: Any) -> dict[str, Any]:
    """Give zero-LJ hydroxyl hydrogens a small repulsive core (in place)."""
    import openmm as mm
    nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(nonbonded) != 1:
        raise ValueError("Polar-hydrogen shielding requires exactly one NonbondedForce")
    force = nonbonded[0]
    nm, kj, e2 = mm.unit.nanometer, mm.unit.kilojoule_per_mole, mm.unit.elementary_charge ** 2
    atoms = list(topology.atoms())
    oxygen_bonded = set()
    for a, b in topology.bonds():
        for h, o in ((a, b), (b, a)):
            if (h.element is not None and h.element.symbol.upper() == "H"
                    and o.element is not None and o.element.symbol.upper() == "O"):
                oxygen_bonded.add(h.index)
    shielded = []
    for index in sorted(oxygen_bonded):
        charge, sigma, epsilon = force.getParticleParameters(index)
        if epsilon.value_in_unit(kj) == 0.0 and charge.value_in_unit(mm.unit.elementary_charge) != 0.0:
            force.setParticleParameters(index, charge, POLAR_HYDROGEN_SIGMA_NM * nm,
                                        POLAR_HYDROGEN_EPSILON_KJ_MOL * kj)
            shielded.append(index)
    if not shielded:
        return dict(shielded_hydrogens=0, one_four_pairs_updated=0)
    # The force field's 1-4 Lennard-Jones scale, read from its own exceptions.
    scales = []
    for k in range(force.getNumExceptions()):
        i, j, q, s, e = force.getExceptionParameters(k)
        e_ij = e.value_in_unit(kj)
        if e_ij > 0.0:
            ei = force.getParticleParameters(i)[2].value_in_unit(kj)
            ej = force.getParticleParameters(j)[2].value_in_unit(kj)
            if ei > 0 and ej > 0 and i not in shielded and j not in shielded:
                scales.append(e_ij / math.sqrt(ei * ej))
    if not scales or max(scales) - min(scales) > 1e-6 * max(scales):
        raise ValueError("Inconsistent 1-4 Lennard-Jones scaling in the force field")
    scale = float(np.mean(scales))
    shielded_set = set(shielded)
    updated = 0
    for k in range(force.getNumExceptions()):
        i, j, q, s, e = force.getExceptionParameters(k)
        if (i in shielded_set or j in shielded_set) and q.value_in_unit(e2) != 0.0:
            _, si, ei = force.getParticleParameters(i)
            _, sj, ej = force.getParticleParameters(j)
            force.setExceptionParameters(
                k, i, j, q, 0.5 * (si.value_in_unit(nm) + sj.value_in_unit(nm)) * nm,
                scale * math.sqrt(ei.value_in_unit(kj) * ej.value_in_unit(kj)) * kj)
            updated += 1
    return dict(shielded_hydrogens=len(shielded), one_four_pairs_updated=updated,
                one_four_lj_scale=scale, sigma_nm=POLAR_HYDROGEN_SIGMA_NM,
                epsilon_kj_mol=POLAR_HYDROGEN_EPSILON_KJ_MOL,
                residues=sorted({f"{atoms[i].residue.chain.id}:{atoms[i].residue.id}:"
                                 f"{atoms[i].residue.name}" for i in shielded}))


def selection_is_geometry_admissible(metadata: Mapping[str, Any], bits: Sequence[int]) -> bool:
    """Whether a one-hot bit string avoids every A47 forbidden state and pair.

    For such a selection the QUBO energy equals the Amber energy (vacuum);
    a forbidden selection carries the penalty instead and cannot be compared.
    """
    chosen = {i for i, bit in enumerate(bits) if int(bit)}
    if chosen & set(int(v) for v in metadata.get("forbidden_variables", ())):
        return False
    return not any(int(i) in chosen and int(j) in chosen
                   for i, j in metadata.get("forbidden_variable_pairs", ()))


def _heavy_mask(topology: Any) -> np.ndarray:
    return np.asarray([atom.element is not None and atom.element.symbol.upper() != "H"
                       for atom in topology.atoms()], dtype=bool)


def _impossible_contact(distance_angstrom: float, heavy_pair: bool) -> bool:
    return (distance_angstrom < DISCRETE_STATE_ALL_ATOM_FLOOR_ANGSTROM
            or (heavy_pair and distance_angstrom < DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM))


_ASSIGNMENT_SEARCH_NODE_LIMIT = 1_000_000


def _discrete_state_admissibility(builder: Any) -> dict[str, Any]:
    """Which candidate states and cross-site state pairs are geometrically possible."""
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
    candidates = builder.candidates
    count = len(candidates)
    atoms = list(builder.topology.atoms())
    label = lambda i: (f"{atoms[i].residue.chain.id}:{atoms[i].residue.id}:"
                       f"{atoms[i].residue.name}:{atoms[i].name}")
    tables = getattr(builder, "nonbonded_tables", None) or _NonbondedTables.of(builder.system)
    excluded = tables.excluded if tables is not None else set()
    heavy = _heavy_mask(builder.topology)
    floor_nm = DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM / 10.0
    side_chain = set().union(*(set(int(i) for i in c["indices"]) for c in candidates))
    fixed = np.array(sorted(set(range(len(builder.base_positions))) - side_chain), dtype=np.int64)
    tree = cKDTree(builder.base_positions[fixed])
    single_ok = np.ones(count, dtype=bool)
    forbidden_singles = []
    for v, candidate in enumerate(candidates):
        closest = None
        for atom, xyz in zip(candidate["indices"], candidate["positions"]):
            for k in tree.query_ball_point(xyz, floor_nm):
                other = int(fixed[k])
                if (min(atom, other), max(atom, other)) in excluded:
                    continue
                distance = float(np.linalg.norm(xyz - builder.base_positions[other])) * 10.0
                if not _impossible_contact(distance, bool(heavy[atom] and heavy[other])):
                    continue
                if closest is None or distance < closest[0]:
                    closest = (distance, int(atom), other)
        if closest is not None:
            single_ok[v] = False
            forbidden_singles.append(dict(variable=v, residue_id=candidate["residue_id"],
                                          distance_angstrom=closest[0],
                                          atoms=[label(closest[1]), label(closest[2])]))
    pair_ok = np.ones((count, count), dtype=bool)
    forbidden_pairs = []
    for i in range(count):
        for j in range(i + 1, count):
            left, right = candidates[i], candidates[j]
            if left["site"] == right["site"]:
                continue
            distances = cdist(left["positions"], right["positions"]) * 10.0
            for a, b in zip(*np.nonzero(distances < DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM)):
                x, y = int(left["indices"][a]), int(right["indices"][b])
                if ((min(x, y), max(x, y)) not in excluded
                        and _impossible_contact(float(distances[a, b]), bool(heavy[x] and heavy[y]))):
                    pair_ok[i, j] = pair_ok[j, i] = False
                    forbidden_pairs.append(dict(variables=[i, j],
                                                distance_angstrom=float(distances[a, b]),
                                                atoms=[label(x), label(y)]))
                    break
    return dict(single_ok=single_ok, pair_ok=pair_ok, audit=dict(
        heavy_atom_floor_angstrom=DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM,
        all_atom_floor_angstrom=DISCRETE_STATE_ALL_ATOM_FLOOR_ANGSTROM,
        definition=("interacting atom pairs (1-2 and 1-3 excluded) under 0.4 A, or heavy-atom "
                    "pairs under 1.0 A; unrelaxed discrete states; singles against atoms outside "
                    "every Active side chain"),
        forbidden_single_count=len(forbidden_singles), forbidden_singles=forbidden_singles[:100],
        forbidden_pair_count=len(forbidden_pairs), forbidden_pairs=forbidden_pairs[:100]))


def _forbidden_state_penalty(singles: np.ndarray, pairs: np.ndarray,
                             site_to_variables: Mapping[int, Sequence[int]],
                             single_ok: np.ndarray, pair_ok: np.ndarray) -> float:
    """Smallest simple penalty that puts every forbidden assignment above every admissible one.

    One state is chosen per site, so with per-site/per-site-pair extrema over
    admissible terms an admissible assignment has relative energy at most
    U = sum_s max single + sum_{s<t} max(0, max pair), and an assignment with
    at least one forbidden term at least L + F, where
    L = sum_s min(0, min single) + sum_{s<t} min(0, min pair).
    F = U - L + 1 therefore separates them (A55; formerly 2*sum|terms| + 1).
    """
    sites = list(site_to_variables)
    upper = lower = 0.0
    for s in sites:
        values = [float(singles[v]) for v in site_to_variables[s] if single_ok[v]]
        if values:
            upper += max(values)
            lower += min(0.0, min(values))
    for a, s in enumerate(sites):
        for t in sites[a + 1:]:
            values = [float(pairs[min(i, j), max(i, j)])
                      for i in site_to_variables[s] for j in site_to_variables[t]
                      if single_ok[i] and single_ok[j] and pair_ok[i, j]]
            if values:
                upper += max(0.0, max(values))
                lower += min(0.0, min(values))
    return float(upper - lower + 1.0)


class _SearchLimitExceeded(RuntimeError):
    """The bounded admissible-assignment search gave up before deciding."""


def _admissible_assignment(site_to_variables: Mapping[int, Sequence[int]], single_ok: np.ndarray,
                           pair_ok: np.ndarray, *, order) -> Optional[list[int]]:
    """One state per site with no forbidden single or pair; depth-first in ``order``."""
    from nanoqc.qubo import allatom_qubo as _aq
    node_limit = _aq._ASSIGNMENT_SEARCH_NODE_LIMIT
    sites = list(site_to_variables)
    nodes = [0]

    def extend(chosen: list[int]) -> Optional[list[int]]:
        if len(chosen) == len(sites):
            return chosen
        for v in order(site_to_variables[sites[len(chosen)]]):
            v = int(v)
            nodes[0] += 1
            if nodes[0] > node_limit:
                raise _SearchLimitExceeded("Admissible-assignment search exceeded its node limit")
            if single_ok[v] and all(pair_ok[v, u] for u in chosen):
                found = extend(chosen + [v])
                if found is not None:
                    return found
        return None

    return extend([])


def _internal_candidate_overlaps(positions: np.ndarray, atoms: Mapping[str, int],
                                 bonds: Mapping[int, set[int]]) -> list[dict[str, Any]]:
    """Find topology-excluded near coincidences within one rotamer residue."""
    names = {index: name for name, index in atoms.items()}
    indices = sorted(names)
    overlaps = []
    for offset, left in enumerate(indices):
        excluded = set(bonds[left])
        for neighbor in bonds[left]:
            excluded.update(bonds[neighbor])
        for right in indices[offset + 1:]:
            if right in excluded:
                continue
            distance = float(10 * np.linalg.norm(positions[left] - positions[right]))
            if distance < EXTREME_NONBONDED_FLOOR_ANGSTROM:
                overlaps.append(dict(distance_angstrom=distance,
                                     atoms=[names[left], names[right]]))
    return overlaps



def _virtual_pruned_graph(site_count: int = 6) -> Data:
    """Create a deterministic interface-like PyG graph for executable tests."""

    if site_count < 5:
        raise ValueError("At least five active sites are required by adaptive pruning")
    amino_acids = "DEKRQNSTYFIL"[:site_count]
    ligand_count = 12
    node_count = site_count + ligand_count
    x = torch.zeros((node_count, 21), dtype=torch.float32)
    for index, aa in enumerate(amino_acids):
        x[index, AA_INDEX[aa]] = 1.0
    for index in range(site_count, node_count):
        x[index, AA_INDEX["A"]] = 1.0
        x[index, -1] = 1.0

    vhh_pos = [
        [3.8 * index, 0.45 * math.sin(index), 0.20 * math.cos(index)]
        for index in range(site_count)
    ]
    ligand_pos = [
        [3.0 * index, 4.0 + 0.25 * math.cos(index), 0.35 * math.sin(index)]
        for index in range(ligand_count)
    ]
    pos = torch.tensor(vhh_pos + ligand_pos, dtype=torch.float32)
    distances = torch.cdist(pos, pos)
    edge_index = ((distances < 8.0) & (distances > 0)).nonzero().t().long()
    data = Data(x=x, pos=pos, edge_index=edge_index)
    data.is_active = torch.tensor([True] * site_count + [False] * ligand_count)
    data.is_frozen_environment = torch.tensor(
        [False] * site_count + [True] * ligand_count
    )
    data.selected_vhh_mask = data.is_active.clone()
    data.interface_score = torch.linspace(1.0, 0.1, node_count)
    data.original_node_index = torch.arange(node_count)
    data.node_chain_id = torch.tensor([0] * site_count + [1] * ligand_count)
    data.residue_ids = [
        *(f"H:{index + 1}" for index in range(site_count)),
        *(f"A:{index + 1}" for index in range(ligand_count)),
    ]
    data.pdb_id = "VIRTUAL"
    data.source_id = "subgraph_to_qubo.py::__main__"
    return data



def _retain_adaptive_candidates(
    builder: Any,
    *,
    ids: list[str],
    residues: Mapping[str, Any],
    residue_one_letter: Mapping[int, str],
    raw_pool_sizes: Mapping[int, int],
    raw_candidates_by_site: Mapping[int, list[int]],
    site_atoms: Mapping[int, dict[str, int]],
    site_heavy_mask: Mapping[int, np.ndarray],
    chi1_angle_fn: Any,
) -> None:
    """Site-switched screening, heavy-atom RMSD dedup, and chi1-well retention."""
    from nanoqc.qubo.coarse_qubo import InterfaceQUBOBuilder
    from nanoqc.qubo.qubo_types import chi1_well_index
    from nanoqc.structure.physical_quality import StructureQualityError

    self = builder
    helper=InterfaceQUBOBuilder(
        min_variables=3*len(ids), max_variables=30, max_sites=len(ids)
    )
    pseudo_nodes=np.arange(len(ids),dtype=np.int64)
    pseudo_aas=[residue_one_letter[i] for i in range(len(ids))]
    counts=helper._allocate_rotamer_counts(
        pseudo_nodes,pseudo_aas,self.site_scores
    )
    switched_raw = self._site_switched_energy(raw_candidates_by_site)
    retained_old_indices=[]; retained_groups={}
    for site,count in enumerate(counts):
        valid=[variable for variable in raw_candidates_by_site[site]
               if not self.candidates[variable].get("invalid_internal_geometry",False)]
        if len(valid)<count:
            raise StructureQualityError(
                f"Only {len(valid)} internally valid rotamers at {ids[site]}; need {count}",
                category="candidate_geometry",
                audit=dict(site=site,residue_id=ids[site],needed=count,
                           generated=len(raw_candidates_by_site[site]),
                           excluded=[item for item in self.candidate_quality_exclusions
                                     if item["site"]==site]))
        switched_scores = {v: switched_raw({site: v}) for v in valid}
        ranked=sorted(
            valid,
            key=lambda variable: (
                switched_scores[variable],
                abs(float(self.candidates[variable]["angle"])),
                int(variable),
            ),
        )
        # Deduplicate candidates collapsing into the same local minimum (< 0.25 A heavy RMSD).
        heavy_mask = site_heavy_mask[site]
        deduped: list[int] = []
        for variable in ranked:
            pos_h = self.candidates[variable]["positions"][heavy_mask]
            is_dup = False
            if len(pos_h) > 0:
                for kept in deduped:
                    kept_h = self.candidates[kept]["positions"][heavy_mask]
                    rmsd_ang = float(np.sqrt(np.mean(np.sum((pos_h - kept_h) ** 2, axis=1)))) * 10.0
                    if rmsd_ang < 0.25:
                        is_dup = True
                        break
            if not is_dup:
                deduped.append(variable)
        # Prioritize chi1-well diversity before filling remaining slots by energy.
        res_name = residues[ids[site]].name
        well_reps: dict[int, int] = {}
        if residue_one_letter[site] not in "AG":
            for variable in deduped:
                full_pos = self.positions_for_variables([variable])
                try:
                    obs_chi1 = chi1_angle_fn({n: full_pos[i] for n, i in site_atoms[site].items()}, res_name)
                    well = chi1_well_index(obs_chi1)
                except Exception:
                    well = chi1_well_index(float(self.candidates[variable]["angle"]))
                well_reps.setdefault(well, variable)
        chosen: list[int] = []
        seen_chosen: set[int] = set()
        for v in sorted(well_reps.values(), key=lambda x: switched_scores[x]):
            if len(chosen) < count and v not in seen_chosen:
                chosen.append(v); seen_chosen.add(v)
        for v in deduped:
            if len(chosen) >= count:
                break
            if v not in seen_chosen:
                chosen.append(v); seen_chosen.add(v)
        for v in ranked:
            if len(chosen) >= count:
                break
            if v not in seen_chosen:
                chosen.append(v); seen_chosen.add(v)
        chosen = sorted(chosen, key=lambda variable: (
            switched_scores[variable],
            abs(float(self.candidates[variable]["angle"])),
            int(variable),
        ))
        retained_groups[site]=chosen
        retained_old_indices.extend(chosen)
    del switched_raw
    old_candidates=self.candidates
    old_to_new={old:new for new,old in enumerate(retained_old_indices)}
    self.candidates=[old_candidates[old] for old in retained_old_indices]
    self.site_to_variables={
        site:tuple(old_to_new[old] for old in retained_groups[site])
        for site in range(len(ids))
    }
    self.raw_rotamer_pool_sizes=[raw_pool_sizes[i] for i in range(len(ids))]
    self.retained_rotamers_per_site=[len(self.site_to_variables[i]) for i in range(len(ids))]
