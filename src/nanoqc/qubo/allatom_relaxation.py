"""Relaxation, site-switched energy evaluation, and perturbation mixin for AllAtomInterfaceQUBOBuilder."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import numpy as np
from nanoqc.qubo.allatom_geometry import (
    DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM,
    _heavy_mask,
    _impossible_contact,
)
from nanoqc.qubo.allatom_openmm_forces import (
    _ClosePairs,
    _ExactForces,
    _NonbondedTables,
    _minimize_movable_positions,
    _openmm_context,
)
from nanoqc.qubo.atomistic_structure import (
    _CHI_ATOMS,
    _apply_sidechain_chis,
    _chi1_angle,
    _sidechain_chi_angles,
    _torsion_angle_degrees,
)
from nanoqc.structure.physical_quality import (
    relaxation_force_audit,
    topology_geometry_audit,
)


class AllAtomRelaxationMixin:
    """Energy evaluation, candidate/final relaxation, and chi perturbations."""

    def positions_for_variables(self, variables: Sequence[int]) -> np.ndarray:
        """Apply zero or one candidate per site; partial assignments support decomposition."""
        positions=self.base_positions.copy(); used=set()
        for variable in variables:
            c=self.candidates[int(variable)]
            if c["site"] in used: raise ValueError("Multiple candidates for one site")
            used.add(c["site"]); positions[c["indices"]]=c["positions"]
        return positions

    def _ensure_reference_context(self) -> Any:
        """Return a cached double-precision Reference context for float32/fixed-point overflow."""
        ctx = getattr(self, "_reference_context", None)
        if ctx is None:
            ctx = self.mm.Context(
                self.system,
                self.mm.VerletIntegrator(0.001),
                self.mm.Platform.getPlatformByName("Reference"),
            )
            self._reference_context = ctx
        return ctx

    def energy(self, positions: np.ndarray) -> float:
        """Full Amber14 potential including bonded and exception terms, kcal/mol."""
        self._last_energy_positions = positions
        self._last_energy_used_reference = False
        self.context.setPositions(positions*self.unit.nanometer)
        value=float(self.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(self.unit.kilocalorie_per_mole))
        if not math.isfinite(value) and self.context.getPlatform().getName() != "Reference":
            ref = self._ensure_reference_context()
            ref.setPositions(positions * self.unit.nanometer)
            value = float(ref.getState(getEnergy=True).getPotentialEnergy().value_in_unit(self.unit.kilocalorie_per_mole))
            self._last_energy_used_reference = True
        if not math.isfinite(value): raise FloatingPointError("Nonfinite all-atom energy")
        return value

    def positions_for_chi_assignment(
        self, assignment: Mapping[str, Sequence[float]]
    ) -> np.ndarray:
        """Apply explicit residue->chi1..chiN targets without candidate projection.

        Used by TRAIN-ONLY coarse-to-Amber calibration so the atomistic target
        is evaluated for the exact same multi-chi rotamer represented by the
        coarse candidate metadata.
        """
        positions=self.base_positions.copy()
        residue_lookup={}
        bond_graph={}
        for residue in self.topology.residues():
            rid=f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"
            residue_lookup[rid]=residue
        for bond in self.topology.bonds():
            a,b=bond[0].index,bond[1].index
            bond_graph.setdefault(a,set()).add(b);bond_graph.setdefault(b,set()).add(a)
        for rid,targets in assignment.items():
            if rid not in self.active_residues:
                raise ValueError(f"Calibration assignment contains non-active residue: {rid}")
            residue=residue_lookup[rid]
            atoms={a.name:a.index for a in residue.atoms()}
            target_tuple=tuple(float(v) for v in targets)
            expected=len(_CHI_ATOMS.get(residue.name, ()))
            if expected == 0 or len(target_tuple) != expected:
                raise ValueError(
                    f"{rid} expects {expected} chi angles, received {len(target_tuple)}"
                )
            positions=_apply_sidechain_chis(
                positions, atoms, bond_graph, residue.name, target_tuple
            )
            observed=_sidechain_chi_angles(
                {name:positions[index] for name,index in atoms.items()}, residue.name
            )
            if len(observed)!=len(target_tuple):
                raise AssertionError("Explicit multi-chi assignment dimensionality mismatch")
            for got,want in zip(observed,target_tuple):
                if abs((float(got)-float(want)+180)%360-180)>1e-4:
                    raise AssertionError(
                        f"Explicit multi-chi calibration rotation mismatch for {rid}: "
                        f"observed={observed}, target={target_tuple}"
                    )
        return positions

    def chi_assignment_contact(
        self, assignment: Mapping[str, Sequence[float]]
    ) -> Optional[dict[str, Any]]:
        """Closest interacting contact under the A47 floors for a chi assignment, or None.

        Pairs involve at least one Active side-chain atom; 1-2 and 1-3 pairs are
        excluded. A non-None result is a geometrically impossible state.
        """
        if getattr(self, "_contact_pairs", None) is None:
            tables = getattr(self, "nonbonded_tables", None) or _NonbondedTables.of(self.system)
            self._contact_pairs = _ClosePairs(self.base_positions, sorted(self.movable),
                                              tables.excluded if tables is not None else set())
        positions = self.positions_for_chi_assignment(assignment)
        floor_nm = DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM / 10.0
        heavy = _heavy_mask(self.topology)
        violations = [(float(np.linalg.norm(positions[i] - positions[j])) * 10.0, i, j)
                      for i, j in self._contact_pairs(positions, floor_nm)]
        violations = [v for v in violations if _impossible_contact(v[0], bool(heavy[v[1]] and heavy[v[2]]))]
        if not violations:
            return None
        atoms = list(self.topology.atoms())
        distance, i, j = min(violations)
        label = lambda k: (f"{atoms[k].residue.chain.id}:{atoms[k].residue.id}:"
                           f"{atoms[k].residue.name}:{atoms[k].name}")
        return dict(distance_angstrom=distance, atoms=[label(i), label(j)])

    def energy_for_chi_assignment(
        self, assignment: Mapping[str, Sequence[float]]
    ) -> float:
        """Amber14 potential for an exact residue->chi1..chiN assignment."""
        return self.energy(self.positions_for_chi_assignment(assignment))

    def _create_site_switched_candidate_system(
        self, active_site: int, site_map: Mapping[int, Sequence[int]]
    ):
        """Clone ``self.system`` with all Active sites EXCEPT ``active_site`` switched off (A56/H1)."""
        import openmm as mm
        system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(self.system))
        nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
        if len(nonbonded) != 1:
            return system
        force = nonbonded[0]
        e, kj = mm.unit.elementary_charge, mm.unit.kilojoule_per_mole
        other_atoms = {
            int(atom)
            for site, variables in site_map.items()
            if site != active_site and variables
            for atom in self.candidates[variables[0]]["indices"]
        }
        for atom in other_atoms:
            _, sigma, _ = force.getParticleParameters(atom)
            force.setParticleParameters(atom, 0.0 * e, sigma, 0.0 * kj)
        for k in range(force.getNumExceptions()):
            i, j, _, sigma, _ = force.getExceptionParameters(k)
            if i in other_atoms or j in other_atoms:
                force.setExceptionParameters(k, i, j, 0.0 * e ** 2, sigma, 0.0 * kj)
        return system

    def _site_switched_energy(self, site_map: Optional[Mapping[int, Sequence[int]]] = None):
        """Energy with each Active site's side chain switched in or out (A56).

        A switched-out site keeps its input coordinates and bonded terms, but
        its side-chain atoms carry no charge or Lennard-Jones term, and their
        nonbonded exceptions are zero. Switches are OpenMM per-site global
        parameters with exact 0/1 parameter offsets, so in vacuum the energy
        of any set of present sites is exactly pair-additive over sites.
        """
        import openmm as mm
        resolved_map = self.site_to_variables if site_map is None else site_map
        system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(self.system))
        nonbonded = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
        if len(nonbonded) != 1:
            raise ValueError("Site-switched decomposition requires exactly one NonbondedForce")
        force = nonbonded[0]
        e, kj = mm.unit.elementary_charge, mm.unit.kilojoule_per_mole
        site_of = {}
        for site, variables in resolved_map.items():
            for atom in self.candidates[variables[0]]["indices"]:
                site_of[int(atom)] = site
        names = {site: f"present_site_{site}" for site in resolved_map}
        for name in names.values():
            force.addGlobalParameter(name, 1.0)
        for atom, site in site_of.items():
            charge, sigma, epsilon = force.getParticleParameters(atom)
            force.setParticleParameters(atom, 0.0 * e, sigma, 0.0 * kj)
            force.addParticleParameterOffset(names[site], atom, charge.value_in_unit(e), 0.0,
                                             epsilon.value_in_unit(kj))
        for k in range(force.getNumExceptions()):
            i, j, charge_product, sigma, epsilon = force.getExceptionParameters(k)
            sites = {site_of[a] for a in (i, j) if a in site_of}
            if not sites:
                continue
            if len(sites) > 1:
                raise ValueError("A nonbonded exception couples two Active side chains")
            qq, eps = charge_product.value_in_unit(e ** 2), epsilon.value_in_unit(kj)
            if qq == 0.0 and eps == 0.0:
                continue
            force.setExceptionParameters(k, i, j, 0.0 * e ** 2, sigma, 0.0 * kj)
            force.addExceptionParameterOffset(names[sites.pop()], k, qq, 0.0, eps)
        integrator = self.mm.VerletIntegrator(0.001)
        context = _openmm_context(mm, system, integrator)
        ref_context = None
        ref_integrator = None

        def energy(present: Mapping[int, int]) -> float:
            nonlocal ref_context, ref_integrator
            # Keep the integrator alive with its context.
            _ = integrator
            positions = self.base_positions.copy()
            for site, variable in present.items():
                candidate = self.candidates[int(variable)]
                positions[candidate["indices"]] = candidate["positions"]
            for site, name in names.items():
                context.setParameter(name, 1.0 if site in present else 0.0)
            context.setPositions(positions * self.unit.nanometer)
            value = float(context.getState(getEnergy=True).getPotentialEnergy()
                          .value_in_unit(self.unit.kilocalories_per_mole))
            if context.getPlatform().getName() != "Reference" and not math.isfinite(value):
                if ref_context is None:
                    ref_integrator = self.mm.VerletIntegrator(0.001)
                    ref_context = self.mm.Context(
                        system, ref_integrator, self.mm.Platform.getPlatformByName("Reference"))
                for site, name in names.items():
                    ref_context.setParameter(name, 1.0 if site in present else 0.0)
                ref_context.setPositions(positions * self.unit.nanometer)
                value = float(ref_context.getState(getEnergy=True).getPotentialEnergy()
                              .value_in_unit(self.unit.kilocalories_per_mole))
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite site-switched all-atom energy")
            return value
        return energy

    def write_structure(self, positions: np.ndarray, destination: Path, *,
                        strip_hydrogens: bool = False) -> None:
        """Write author-ID CIF, with occupancy=1 for generated computational atoms."""
        import gemmi
        with Path(destination).open("w") as f:
            self.app.PDBxFile.writeFile(self.topology,positions*self.unit.nanometer,f,keepIds=True)
        structure=gemmi.read_structure(str(destination))
        if strip_hydrogens:
            structure.remove_hydrogens()
        for chain in structure[0]:
            for residue in chain:
                for atom in residue: atom.occ=1.
        structure.make_mmcif_document().write_file(str(destination))

    def rehydrogenated_geometry(self, positions: np.ndarray, *, seed: int) -> tuple[Any, np.ndarray]:
        """Apply the exact disk mmCIF write(strip_hydrogens=True) + PDBxFile + addHydrogens round-trip."""
        import random
        import tempfile

        coords = np.asarray(positions, dtype=float)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_cif = Path(tmp_dir) / "rehyd_roundtrip.cif"
            self.write_structure(coords, tmp_cif, strip_hydrogens=True)
            with tmp_cif.open("rt") as handle:
                parsed = self.app.PDBxFile(handle)
        modeller = self.app.Modeller(parsed.topology, parsed.positions)
        modeller.delete([
            a for a in modeller.topology.atoms()
            if a.element is not None and a.element.symbol.upper() == "H"
        ])
        state = random.getstate()
        try:
            random.seed(seed)
            modeller.addHydrogens(
                self.forcefield,
                platform=self.mm.Platform.getPlatformByName("Reference"),
            )
        finally:
            random.setstate(state)
        return modeller.topology, np.asarray(
            modeller.positions.value_in_unit(self.unit.nanometer), dtype=float
        )

    def reconstruct(self, bits: Sequence[int], destination: Path, *,
                    minimize_iterations: int = 200) -> dict[str, Any]:
        """Write a full-atom CIF before/after identically constrained local relaxation."""
        x=np.asarray(bits)
        if x.shape!=(len(self.candidates),) or not np.all((x==0)|(x==1)):
            raise ValueError("Invalid binary assignment")
        if any(x[list(g)].sum()!=1 for g in self.site_to_variables.values()):
            raise ValueError("Assignment violates site one-hot constraints")
        positions=self.positions_for_variables(np.flatnonzero(x))
        return self.relax_positions(positions,destination,minimize_iterations=minimize_iterations)

    def perturb_sidechain_chis(
        self, seed: int, min_degrees: float = 40., max_degrees: float = 120.
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Perturb every defined side-chain chi angle without reference-based rejection."""
        if not 0 < min_degrees <= max_degrees <= 180:
            raise ValueError("Require 0 < min_degrees <= max_degrees <= 180")
        rng=np.random.default_rng(seed)
        positions=self.base_positions.copy()
        residue_lookup={}
        bond_graph={i:set() for i in range(self.topology.getNumAtoms())}
        for a,b in self.topology.bonds():
            bond_graph[a.index].add(b.index);bond_graph[b.index].add(a.index)
        for residue in self.topology.residues():
            rid=f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"
            residue_lookup[rid]=residue
        records=[]
        for rid in self.active_residues:
            residue=residue_lookup[rid]
            definitions=_CHI_ATOMS.get(residue.name,())
            if not definitions:
                raise ValueError(f"No supported chi definitions for Active residue {rid}")
            atoms={a.name:a.index for a in residue.atoms()}
            before=[]
            targets=[]
            deltas=[]
            # Read current torsions from the progressively unchanged input,
            # then set all target chis in one sequential internal-coordinate pass.
            for definition in definitions:
                a,b,c,d=(atoms[name] for name in definition)
                current=_torsion_angle_degrees(positions[a],positions[b],positions[c],positions[d])
                delta=float(rng.uniform(min_degrees,max_degrees)*rng.choice([-1,1]))
                before.append(current);deltas.append(delta)
                targets.append(((current+delta+180.0)%360.0)-180.0)
            positions=_apply_sidechain_chis(positions,atoms,bond_graph,residue.name,targets)
            after=[]
            for definition in definitions:
                a,b,c,d=(atoms[name] for name in definition)
                after.append(_torsion_angle_degrees(
                    positions[a],positions[b],positions[c],positions[d]))
            records.append(dict(
                residue_id=rid,seed=seed,residue_name=residue.name,
                chi_before=[float(v) for v in before],
                chi_after=[float(v) for v in after],
                delta_degrees=[float(v) for v in deltas],
            ))
        return positions,records

    def perturb_chi1(self, seed: int, min_degrees: float = 40.,
                     max_degrees: float = 120.) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Deterministic signed chi1 perturbations; no energy/reference-based rejection.

        This is a retrospective fixed-backbone recovery control. Other chi angles
        and the backbone remain input-derived, so it is not de novo prediction.
        """
        if not 0 < min_degrees <= max_degrees <= 180:
            raise ValueError("Require 0 < min_degrees <= max_degrees <= 180")
        rng=np.random.default_rng(seed);positions=self.base_positions.copy();record=[]
        residues={}
        for residue in self.topology.residues():
            residues[f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"]=residue
        for site,rid in enumerate(self.active_residues):
            atoms={a.name:a.index for a in residues[rid].atoms()}
            indices=self.candidates[self.site_to_variables[site][0]]["indices"]
            center=self.base_positions[atoms["CA"]]
            axis=self.base_positions[atoms["CB"]]-center;axis/=np.linalg.norm(axis)
            degrees=float(rng.uniform(min_degrees,max_degrees)*rng.choice([-1,1]))
            angle=np.deg2rad(degrees);relative=self.base_positions[indices]-center
            positions[indices]=center+relative*np.cos(angle)+np.cross(axis,relative)*np.sin(angle)+np.outer(relative@axis,axis)*(1-np.cos(angle))
            old=_chi1_angle({n:self.base_positions[i] for n,i in atoms.items()},residues[rid].name)
            new=_chi1_angle({n:positions[i] for n,i in atoms.items()},residues[rid].name)
            if abs((new-old-degrees+180)%360-180)>1e-6:
                raise AssertionError("Perturbed chi1 does not match requested rotation")
            record.append(dict(residue_id=rid,seed=seed,chi1_before=old,chi1_after=new,delta_degrees=degrees))
        return positions,record

    def relax_positions(self, positions: np.ndarray, destination: Path, *,
                        minimize_iterations: int = 200) -> dict[str, Any]:
        """Same constrained relaxation for sampled candidates and unsearched input."""
        if minimize_iterations<0: raise ValueError("minimize_iterations must be nonnegative")
        positions=np.asarray(positions,dtype=float).copy()
        if positions.shape!=self.base_positions.shape or not np.isfinite(positions).all():
            raise ValueError("Invalid full-atom positions")
        frozen=sorted(set(range(len(positions)))-self.movable)
        if not np.allclose(positions[frozen],self.base_positions[frozen],atol=1e-10,rtol=0):
            raise ValueError("Input changed frozen/background atoms")
        input_positions=positions.copy()
        before=self.energy(positions)
        before_components=self.energy_components()
        before_quality=topology_geometry_audit(self.topology,positions)
        destination=Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
        self.write_structure(positions,destination.with_name(destination.stem+"_discrete.cif"))
        if minimize_iterations:
            system=self.mm.XmlSerializer.deserialize(self.mm.XmlSerializer.serialize(self.system))
            for i in range(len(positions)):
                if i not in self.movable: system.setParticleMass(i,0)
            integrator=self.mm.VerletIntegrator(.001)
            context=_openmm_context(self.mm, system, integrator)
            positions,minimization=_minimize_movable_positions(
                context,positions,self.movable,minimize_iterations,self.unit,getattr(self,"nonbonded_tables",None))
            del context,integrator
        else:
            minimization=dict(minimizer="skipped",minimizer_iterations=0,
                              minimizer_evaluations=0,minimizer_stop_reason="iteration cap zero",
                              minimizer_reported_success=False,
                              minimizer_force_verified_success=False,
                              minimizer_restart_count=0)
        frozen=sorted(set(range(len(positions)))-self.movable)
        if not np.allclose(positions[frozen],self.base_positions[frozen],atol=1e-10,rtol=0):
            raise AssertionError("Frozen atoms moved during relaxation")
        after=self.energy(positions)
        after_components=self.energy_components()
        if self.context.getPlatform().getName() != "Reference" and after > before + 1e-4:
            reference = self._ensure_reference_context()
            def reference_energy_and_components(coords):
                reference.setPositions(np.asarray(coords, dtype=np.float64) * self.unit.nanometer)
                energy = float(reference.getState(getEnergy=True).getPotentialEnergy()
                               .value_in_unit(self.unit.kilocalories_per_mole))
                components = {name: float(reference.getState(getEnergy=True, groups={group})
                    .getPotentialEnergy().value_in_unit(self.unit.kilocalories_per_mole))
                    for name, group in self.energy_force_groups.items()}
                if not math.isfinite(energy) or any(not math.isfinite(v) for v in components.values()):
                    raise FloatingPointError("Nonfinite Reference relaxation energy")
                return energy, components
            before, before_components = reference_energy_and_components(input_positions)
            after, after_components = reference_energy_and_components(positions)
        if after>before+1e-4: raise ValueError("Relaxation increased potential energy")
        self.write_structure(positions,destination)
        audit_forces=_ExactForces(self.context,self.movable,getattr(self,"nonbonded_tables",None))
        _,final_forces=audit_forces(positions,self.unit)
        force_quality=relaxation_force_audit(final_forces,self.movable,iterations=minimize_iterations)
        force_quality["force_audit_platform"]=("Reference" if audit_forces.reference_evaluations
                                               else self.context.getPlatform().getName())
        after_quality=topology_geometry_audit(self.topology,positions)
        return dict(discrete_energy_kcal=before,relaxed_energy_kcal=after,
            max_iterations=minimize_iterations,frozen_atoms=len(frozen),movable_atoms=len(self.movable),
            **minimization,
            **force_quality, physical_quality_before=before_quality,
            physical_quality_after=after_quality,
            discrete_energy_components_kcal=before_components,
            relaxed_energy_components_kcal=after_components,
            note="Iteration cap is not a convergence guarantee; fixed-backbone vacuum energy is not binding affinity")

    def energy_components(self) -> dict[str, float]:
        """Force-group energies at the currently set positions; no energy clipping."""
        if (getattr(self, "_last_energy_used_reference", False)
                and getattr(self, "_last_energy_positions", None) is not None):
            target = self._ensure_reference_context()
            target.setPositions(self._last_energy_positions * self.unit.nanometer)
        else:
            target = self.context
        components = {name:float(target.getState(getEnergy=True,groups={group})
            .getPotentialEnergy().value_in_unit(self.unit.kilocalories_per_mole))
            for name,group in self.energy_force_groups.items()}
        if (target is self.context
                and self.context.getPlatform().getName() != "Reference"
                and getattr(self, "_last_energy_positions", None) is not None
                and any(not math.isfinite(val) for val in components.values())):
            ref = self._ensure_reference_context()
            ref.setPositions(self._last_energy_positions * self.unit.nanometer)
            components = {name: float(ref.getState(getEnergy=True, groups={group})
                .getPotentialEnergy().value_in_unit(self.unit.kilocalories_per_mole))
                for name, group in self.energy_force_groups.items()}
        return components
