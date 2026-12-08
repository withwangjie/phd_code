"""All-atom interface QUBO builder (``AllAtomInterfaceQUBOBuilder``).

Complete chi1..chiN rotamer states scored with Amber14 in OpenMM on a fixed
backbone, plus the virtual pruned graph used by the module self-test.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import numpy as np
from torch_geometric.data import Data
from nanoqc.qubo.allatom_geometry import (
    _ASSIGNMENT_SEARCH_NODE_LIMIT,
    DISCRETE_STATE_ALL_ATOM_FLOOR_ANGSTROM,
    DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM,
    _SearchLimitExceeded,
    _admissible_assignment,
    _discrete_state_admissibility,
    _forbidden_state_penalty,
    _heavy_mask,
    _impossible_contact,
    _internal_candidate_overlaps,
    _retain_adaptive_candidates,
    _shield_zero_lj_polar_hydrogens,
    _tabulated_lj_to_nonbonded,
    _virtual_pruned_graph,
    selection_is_geometry_admissible,
)
from nanoqc.qubo.allatom_openmm_forces import (
    DEFAULT_STRUCTURE_FORCE_FIELD,
    FIXED_POINT_FORCE_LIMIT_KJ_MOL_NM,
    MINIMIZER_HISTORY,
    MINIMIZER_MAX_ATOM_STEP_NM,
    POLAR_HYDROGEN_EPSILON_KJ_MOL,
    POLAR_HYDROGEN_SIGMA_NM,
    STRUCTURE_FORCE_FIELDS,
    _ClosePairs,
    _ExactForces,
    _NonbondedTables,
    _PAIR_FORCE_BUDGET,
    _capped_lbfgs,
    _minimize_movable_positions,
    _nonbonded_exclusions_and_wall,
    _openmm_context,
)
from nanoqc.qubo.allatom_relaxation import AllAtomRelaxationMixin
from nanoqc.qubo.atomistic_structure import (
    _CHI_ATOMS,
    _SIDECHAIN_NAMES,
    _apply_sidechain_chis,
    _backbone_phi_psi,
    _chi1_angle,
    _sidechain_chi_angles,
    _torsion_angle_degrees,
    read_atomistic_structure,
)
from nanoqc.qubo.coarse_qubo import InterfaceQUBOBuilder, _combinations
from nanoqc.qubo.ising import ising_roundoff_tolerance, qubo_to_ising, validate_qubo_ising_equivalence
from nanoqc.qubo.qubo_types import AA_INDEX, QUBOResult, RotamerTemplate, VariableRecord
from nanoqc.qubo.rotamer_library import (
    _THREE_LETTER,
    _dunbrack_templates_for_site,
    _expanded_rotamer_templates,
    _load_rotamer_bins,
    _nearest_dunbrack_bin,
    rotamer_source_metadata,
)
from nanoqc.structure.physical_quality import (
    EXTREME_NONBONDED_FLOOR_ANGSTROM,
    RELAX_FORCE_TOLERANCE_KJ_MOL_NM,
    StructureQualityError,
    relaxation_force_audit,
    topology_geometry_audit,
)


class AllAtomInterfaceQUBOBuilder(AllAtomRelaxationMixin):
    """Amber14 fixed-backbone adaptive multi-state side-chain QUBO.

    Formal all-atom validation uses complete Dunbrack 2010 side-chain rotamer
    states (chi1..chiN) at the residue's backbone phi/psi bin. Chi1 is expanded
    by the configured Dunbrack sigma offsets while distal chi values follow the
    rotamer's statistical means. Amber14 single-candidate energies pre-screen
    the pool; 3--6 states/site are retained under a global <=30-variable budget.
    An explicit chi1_angles sequence remains available only as a legacy
    controlled-ablation override, fed only from an explicit
    ``case["chi1_angles"]`` JSON manifest field -- never auto-populated from
    a coarse ``InterfaceQUBOBuilder`` solve. The coarse builder's rotamer
    angles come from an approximate local frame (nearest same-chain CA
    neighbors plus nearest ligand atom, see ``_local_frame``), not a real
    N-CA-CB-CG dihedral, so they are not physically meaningful chi1 values
    here and must never be passed as this override.

    No native/reference structure is accepted by this builder. Missing heavy atoms and unsupported templates
    fail rather than inventing atoms. The primary protocol uses vacuum NoCutoff; optional GBN2 is a
    pre-declared sensitivity model. These energies are packing/reconstruction proxies, NOT binding free energy.
    """

    def __init__(self, structure_path: Path, active_residues: Sequence[str], *,
                 chi1_angles: Optional[Sequence[float]] = None,  # legacy ablation override only;
                 # real N-CA-CB-CG dihedral degrees -- never a coarse InterfaceQUBOBuilder solve
                 site_scores: Optional[Sequence[float]] = None, seed: int = 42,
                 candidate_relax_iterations: int = 0,
                 build_candidates: bool = True,  # False prepares constrained relaxation only.
                 rotamer_mode: str = "legacy",
                 rotamer_library_path: Optional[Path] = None,
                 rotamer_probability_floor: float = 1e-4,
                 rotamer_sigma_offsets: Sequence[float] = (-1.0,0.0,1.0),
                 solvent_model: str = "vacuum",
                 force_field: str = DEFAULT_STRUCTURE_FORCE_FIELD):
        import openmm as mm
        from openmm import app, unit
        import random
        import gemmi
        self.mm, self.app, self.unit = mm, app, unit
        if candidate_relax_iterations < 0:
            raise ValueError("Candidate relaxation iterations must be nonnegative")
        self.candidate_relax_iterations = candidate_relax_iterations
        self.rotamer_mode=str(rotamer_mode)
        if self.rotamer_mode not in ("legacy","dunbrack2010","pyrosetta_dun10"):
            raise ValueError("rotamer_mode must be legacy, dunbrack2010 or pyrosetta_dun10")
        self.rotamer_library_path=None if rotamer_library_path is None else Path(rotamer_library_path)
        self.rotamer_probability_floor=float(rotamer_probability_floor)
        self.rotamer_sigma_offsets=tuple(float(v) for v in rotamer_sigma_offsets)
        self.solvent_model=str(solvent_model).lower()
        if self.solvent_model not in ("vacuum","gbn2"):
            raise ValueError("solvent_model must be vacuum or gbn2")
        self.force_field=str(force_field).lower()
        if self.force_field not in STRUCTURE_FORCE_FIELDS:
            raise ValueError(f"force_field must be one of {sorted(STRUCTURE_FORCE_FIELDS)}")
        if self.force_field=="charmm36" and self.solvent_model!="vacuum":
            raise ValueError("The CHARMM36 sensitivity arm is defined in vacuum only")
        # Only the vacuum model is exactly pair-decomposable; see build().
        self.pair_decomposition_exact=self.solvent_model=="vacuum"
        if build_candidates and chi1_angles is not None:
            chi1_angles=tuple(float(a) for a in chi1_angles)
            if not 2 <= len(chi1_angles) <= 6 or not np.isfinite(chi1_angles).all():
                raise ValueError("Legacy chi1_angles override requires 2--6 finite angles")
            if len({round(float(a)%360,8) for a in chi1_angles})!=len(chi1_angles):
                raise ValueError("Duplicate chi1 angles modulo 360")
        self.chi1_angles_override=chi1_angles
        ids=list(active_residues)
        if not ids or len(set(ids))!=len(ids):
            raise ValueError("Active residues must be unique and nonempty")
        if site_scores is None:
            self.site_scores=np.zeros(len(ids),dtype=np.float64)
        else:
            self.site_scores=np.asarray(site_scores,dtype=np.float64)
            if self.site_scores.shape!=(len(ids),) or not np.isfinite(self.site_scores).all():
                raise ValueError("site_scores must be finite and aligned with active_residues")
        if build_candidates and chi1_angles is None and len(ids)*3>30:
            raise ValueError("Adaptive all-atom mode requires at most 10 Active residues under the 30-variable budget")
        if build_candidates and chi1_angles is not None and len(ids)*len(chi1_angles)>30:
            raise ValueError("Legacy chi1 angle override exceeds the 30-variable budget")
        structure_path=Path(structure_path)
        structure=gemmi.read_structure(str(structure_path))
        if len(structure)!=1:
            raise ValueError("Prepare a single-model structure before all-atom construction")
        if any(a.altloc not in ("\x00"," ","") for c in structure[0] for r in c for a in r):
            raise ValueError("Resolve alternate conformers before force-field preparation")
        self.source_structure=structure_path
        # Explicitly validate selected canonical heavy atoms before hydrogen addition.
        protein=read_atomistic_structure(structure_path)
        allatom_dunbrack_bins={}
        allatom_backbone_angles={}
        if build_candidates and self.rotamer_mode in ("dunbrack2010","pyrosetta_dun10") and chi1_angles is None:
            requested=set()
            for rid in ids:
                residue_name=protein[rid]["name"]
                aa=gemmi.find_tabulated_residue(residue_name).one_letter_code
                if aa in "AG": continue
                phi,psi=_backbone_phi_psi(protein,rid)
                allatom_backbone_angles[rid]=(phi,psi)
                requested.add((_THREE_LETTER[aa],_nearest_dunbrack_bin(phi),_nearest_dunbrack_bin(psi)))
            allatom_dunbrack_bins=_load_rotamer_bins(self.rotamer_mode,self.rotamer_library_path,requested) if requested else {}
        for rid in ids:
            if rid not in protein or protein[rid]["name"] in ("ALA","GLY","PRO","CYS"):
                raise ValueError(f"Active site has no supported safe acyclic side-chain search: {rid}")
            needed=set(("N","CA","C","O"))|set(_SIDECHAIN_NAMES[protein[rid]["name"]].split())
            if needed-set(protein[rid]["atoms"]):
                raise ValueError(f"Incomplete Active heavy atoms: {rid}")
        suffix=structure_path.name.lower()
        import gzip
        opener=gzip.open if suffix.endswith(".gz") else open
        with opener(structure_path,"rt") as handle:
            parsed=(app.PDBxFile(handle) if suffix.endswith((".cif",".cif.gz")) else app.PDBFile(handle))
        self.input_quality = topology_geometry_audit(parsed.topology,
            np.asarray(parsed.positions.value_in_unit(unit.nanometer)))
        if not self.input_quality["topology_passed"]:
            raise StructureQualityError("Prepared protein contains a peptide-chain break",
                category="input_topology", audit=self.input_quality)
        if self.solvent_model=="vacuum":
            self.forcefield=app.ForceField(*STRUCTURE_FORCE_FIELDS[self.force_field])
        else:
            # OpenMM's Amber implicit-solvent GBN2 parameters; no explicit
            # solvent particles are added. This is a sensitivity model, not
            # the frozen primary structural protocol.
            self.forcefield=app.ForceField("amber14-all.xml","implicit/gbn2.xml")
        modeller=app.Modeller(parsed.topology,parsed.positions)
        # C2 fix: always strip existing hydrogens so no native-placed hydrogens or
        # HIS tautomers leak into any force-field arm (amber14_a50, amber14_unshielded, charmm36).
        modeller.delete([a for a in modeller.topology.atoms()
                         if a.element is not None and a.element.symbol.upper()=="H"])
        state=random.getstate()
        try:
            random.seed(seed)
            modeller.addHydrogens(self.forcefield, platform=mm.Platform.getPlatformByName("Reference"))
        finally:
            random.setstate(state)
        self.topology=modeller.topology
        self.base_positions=np.asarray(modeller.positions.value_in_unit(unit.nanometer),dtype=float)
        self.preparation_quality=topology_geometry_audit(self.topology,self.base_positions)
        self.system=self.forcefield.createSystem(
            self.topology,nonbondedMethod=app.NoCutoff,
            constraints=None,rigidWater=False,removeCMMotion=False
        )
        # A50 shielding belongs to the frozen amber14_a50 model only; the A64
        # sensitivity arms run their force field as published.
        self.tabulated_lj_transfer=(
            _tabulated_lj_to_nonbonded(self.system,self.base_positions)
            if self.force_field=="charmm36" else dict(converted=False,reason="force field has no tabulated LJ"))
        self.polar_hydrogen_shielding=(
            _shield_zero_lj_polar_hydrogens(self.system,self.topology)
            if self.force_field=="amber14_a50"
            else dict(shielded_hydrogens=0,one_four_pairs_updated=0,
                      not_applied=f"force_field={self.force_field}"))
        # A60: one parameter table per System, shared by every minimization.
        self.nonbonded_tables=_NonbondedTables.of(self.system)
        self.energy_force_groups={}
        for i, force in enumerate(self.system.getForces()):
            if i>=32: raise ValueError("Energy audit supports at most 32 force groups")
            force.setForceGroup(i)
            self.energy_force_groups[f"{i}:{type(force).__name__}"]=i
        self.integrator=mm.VerletIntegrator(.001)
        self.context=_openmm_context(mm, self.system, self.integrator)
        residues={}
        for residue in self.topology.residues():
            key=f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"
            if key in residues:
                raise ValueError(f"Duplicate topology residue ID: {key}")
            residues[key]=residue
        bonds={i:set() for i in range(self.topology.getNumAtoms())}
        for a,b in self.topology.bonds():
            bonds[a.index].add(b.index); bonds[b.index].add(a.index)
        self.active_residues=ids; self.candidates=[]; self.site_to_variables={}; self.movable=set()
        self.rotamer_tables = None
        self.candidate_quality_exclusions = []
        self.raw_rotamer_pool_sizes = []
        self.retained_rotamers_per_site = []
        raw_candidates_by_site: dict[int, list[int]] = {}
        residue_one_letter: dict[int, str] = {}
        raw_pool_sizes: dict[int, int] = {}
        site_atoms: dict[int, dict[str, int]] = {}
        site_heavy_mask: dict[int, np.ndarray] = {}
        atom_elements = {a.index: (a.element.symbol.upper() if a.element is not None else "")
                         for a in self.topology.atoms()}
        for site,rid in enumerate(ids):
            residue=residues[rid]; atoms={a.name:a.index for a in residue.atoms()}
            site_atoms[site] = atoms
            one_letter=gemmi.find_tabulated_residue(residue.name).one_letter_code
            residue_one_letter[site]=one_letter
            ca,cb=atoms["CA"],atoms["CB"]
            if cb not in bonds[ca]:
                raise ValueError(f"Missing CA-CB bond: {rid}")
            moving={cb}; frontier=[cb]
            while frontier:
                i=frontier.pop()
                for j in bonds[i]:
                    if {i,j}=={ca,cb}: continue
                    if j not in moving: moving.add(j); frontier.append(j)
            if ca in moving or not moving.issubset(set(atoms.values())):
                raise ValueError(f"Cyclic/crosslinked Active side chain unsupported: {rid}")
            indices=np.array(sorted(moving),dtype=int)
            site_heavy_mask[site] = np.array([atom_elements.get(int(idx), "") != "H" for idx in indices], dtype=bool)
            self.movable.update(moving)
            if not build_candidates:
                continue
            if self.chi1_angles_override is None:
                if self.rotamer_mode in ("dunbrack2010","pyrosetta_dun10") and one_letter not in "AG":
                    phi,psi=allatom_backbone_angles[rid]
                    templates=_dunbrack_templates_for_site(
                        allatom_dunbrack_bins,one_letter,phi,psi,
                        probability_floor=self.rotamer_probability_floor,
                        sigma_offsets=self.rotamer_sigma_offsets,
                        ensure_chi1_wells=(self.rotamer_mode=="pyrosetta_dun10"),
                    )
                else:
                    templates=_expanded_rotamer_templates(one_letter)
            else:
                templates=tuple(RotamerTemplate(float(angle),1.0/len(self.chi1_angles_override),(float(angle),),(),"legacy_override")
                                for angle in self.chi1_angles_override)
            raw_pool_sizes[site]=len(templates)
            variables=[]
            for template in templates:
                targets=(template.chi_degrees if (self.rotamer_mode in ("dunbrack2010","pyrosetta_dun10") and self.chi1_angles_override is None)
                         else (template.chi1_degrees,))
                full=_apply_sidechain_chis(self.base_positions,atoms,bonds,residue.name,targets)
                coordinates=full[indices].copy()
                variables.append(len(self.candidates))
                self.candidates.append(dict(
                    site=site,residue_id=rid,residue_name=residue.name,
                    angle=float(template.chi1_degrees),chi_degrees=tuple(float(v) for v in targets),
                    prior_probability=float(template.prior_probability),
                    indices=indices,positions=coordinates))
            raw_candidates_by_site[site]=variables
        if not build_candidates:
            return
        if candidate_relax_iterations:
            for site, group in raw_candidates_by_site.items():
                moving = set(self.candidates[group[0]]["indices"])
                system = self._create_site_switched_candidate_system(site, raw_candidates_by_site)
                for i in range(len(self.base_positions)):
                    if i not in moving:
                        system.setParticleMass(i, 0)
                integrator = mm.VerletIntegrator(.001)
                context = _openmm_context(mm, system, integrator)
                switched_tables = _NonbondedTables.of(system)
                for variable in group:
                    positions, minimization = _minimize_movable_positions(
                        context, self.positions_for_variables([variable]), moving,
                        candidate_relax_iterations, unit, switched_tables)
                    fixed = sorted(set(range(len(positions)))-moving)
                    if not np.allclose(positions[fixed], self.base_positions[fixed], atol=1e-10, rtol=0):
                        raise AssertionError("Candidate preparation moved fixed atoms")
                    candidate = self.candidates[variable]
                    candidate["positions"] = positions[candidate["indices"]].copy()
                    candidate["minimization"] = minimization
                del context, integrator

        self.candidate_quality_exclusions=[]
        for site,variables in raw_candidates_by_site.items():
            for variable in variables:
                overlap=_internal_candidate_overlaps(
                    self.positions_for_variables([variable]),site_atoms[site],bonds)
                if overlap:
                    self.candidate_quality_exclusions.append(dict(
                        site=site,residue_id=ids[site],raw_variable=variable,
                        chi_degrees=self.candidates[variable]["chi_degrees"],
                        overlaps=overlap))
                    self.candidates[variable]["invalid_internal_geometry"]=True

        # Adaptive retention after optional raw-candidate relaxation (H1 fix:
        # site-switched scoring, heavy-atom RMSD dedup, and chi1-well coverage).
        if self.chi1_angles_override is None:
            _retain_adaptive_candidates(
                self, ids=ids, residues=residues, residue_one_letter=residue_one_letter,
                raw_pool_sizes=raw_pool_sizes, raw_candidates_by_site=raw_candidates_by_site,
                site_atoms=site_atoms, site_heavy_mask=site_heavy_mask, chi1_angle_fn=_chi1_angle,
            )
        else:
            if self.candidate_quality_exclusions:
                raise StructureQualityError(
                    "Legacy fixed-angle candidates contain internal atomic overlaps",
                    category="candidate_geometry",
                    audit=dict(excluded=self.candidate_quality_exclusions))
            self.site_to_variables={}
            cursor=0
            for site in range(len(ids)):
                width=len(raw_candidates_by_site[site])
                self.site_to_variables[site]=tuple(range(cursor,cursor+width))
                cursor+=width
            self.raw_rotamer_pool_sizes=[len(self.chi1_angles_override)]*len(ids)
            self.retained_rotamers_per_site=[len(self.chi1_angles_override)]*len(ids)


    def build(self) -> QUBOResult:
        """Site-switched physical terms; validate full-assignment energy equivalence.

        A56: singles are each candidate's interaction with the fixed
        environment alone (other Active side chains switched out), and pairs
        the direct interaction of two candidates. No term ever contains a
        contact with a third site's reference state, so a geometry-forbidden
        contact can only appear in its own forbidden single or pair, which is
        never evaluated (A47).
        """
        count=len(self.candidates)
        admissibility=_discrete_state_admissibility(self)
        env_ok,pair_ok=admissibility["single_ok"],admissibility["pair_ok"]
        self.decomposition_quality=dict(
            reference=topology_geometry_audit(self.topology,self.base_positions),
            single_site_candidates=[dict(variable=v,residue_id=c["residue_id"],
                audit=topology_geometry_audit(self.topology,self.positions_for_variables([v])))
                for v,c in enumerate(self.candidates)],
            background=("reference: every Active side chain switched out at its input coordinates; "
                        "singles = candidate vs fixed environment, pairs = candidate vs candidate (A56)"),
            candidate_filtering=dict(policy="exclude sub-0.4-A topology-excluded intramolecular overlaps before retention",
                                     exclusions=self.candidate_quality_exclusions),
            discrete_state_admissibility=admissibility["audit"])
        switched=self._site_switched_energy()
        site_of={v:c["site"] for v,c in enumerate(self.candidates)}
        baseline=switched({})
        # Energies of geometrically impossible states are never evaluated: an
        # r^-12 wall at atom-on-atom contact exceeds 1e11 kcal/mol and would
        # consume the float64 precision of every other coefficient.
        singles=np.zeros(count)
        for v in range(count):
            if env_ok[v]:
                singles[v]=switched({site_of[v]:v})-baseline
        pairs=np.zeros((count,count))
        for i in range(count):
            for j in range(i+1,count):
                if (site_of[i]!=site_of[j] and env_ok[i] and env_ok[j] and pair_ok[i,j]):
                    pairs[i,j]=switched({site_of[i]:i,site_of[j]:j})-baseline-singles[i]-singles[j]
        try:
            anchors=_admissible_assignment(self.site_to_variables,env_ok,pair_ok,
                                           order=lambda group:sorted(group,key=lambda v:singles[v]))
        except _SearchLimitExceeded:
            anchors=None
        no_admissible=anchors is None
        forbidden_penalty=_forbidden_state_penalty(singles,pairs,self.site_to_variables,env_ok,pair_ok)
        for v in range(count):
            if not env_ok[v]:
                singles[v]=forbidden_penalty
        for i in range(count):
            for j in range(i+1,count):
                if (self.candidates[i]["site"]!=self.candidates[j]["site"]
                        and env_ok[i] and env_ok[j] and not pair_ok[i,j]):
                    pairs[i,j]=forbidden_penalty
        helper=InterfaceQUBOBuilder(min_variables=2,max_variables=30)
        penalty=helper._lambda_lower_bound(singles,pairs,self.site_to_variables)
        q=pairs.copy(); np.fill_diagonal(q,singles-penalty)
        for group in self.site_to_variables.values():
            for a,b in _combinations(group): q[a,b]+=2*penalty
        # All-atom candidates come from an mmCIF, not a PyG graph: there is no
        # graph node, so node_index/original_node_index are -1 (residue_id is
        # the identity). prior_probability is the candidate's own Dunbrack
        # (or legacy-override) prior, not a uniform placeholder.
        records=tuple(VariableRecord(v,c["site"],-1,-1,c["residue_id"],
            __import__("gemmi").find_tabulated_residue(c["residue_name"]).one_letter_code,
            list(self.site_to_variables[c["site"]]).index(v),c["angle"],float(c["prior_probability"]),float(singles[v]))
            for v,c in enumerate(self.candidates))
        # Vacuum/NoCutoff Amber14 is exactly pair-decomposable over side-chain
        # choices, so the QUBO must reproduce the full energy (1e-4 kcal/mol)
        # on every admissible assignment; forbidden states carry the penalty.
        # Implicit-solvent GBN2 is not: Born radii depend on every atom, so the
        # same inclusion-exclusion expansion is a pairwise approximation. Its
        # error is measured on the same sampled assignments and recorded, and
        # every structure is still relaxed/scored with the full GBN2 energy.
        exact=self.pair_decomposition_exact
        rng=np.random.default_rng(918); max_error=0.; squared_errors=[]
        def check(actual,predicted):
            nonlocal max_error
            if not (math.isfinite(actual) and math.isfinite(predicted)):
                raise FloatingPointError("Non-finite all-atom energy during decomposition check")
            max_error=max(max_error,abs(actual-predicted))
            squared_errors.append((actual-predicted)**2)
            if exact and not np.isclose(actual,predicted,atol=1e-4,rtol=1e-9):
                raise ValueError("Force field is not pair-decomposable at required precision")
        full_checks=0
        for _ in range(12):
            if no_admissible:
                break
            try:
                selected=_admissible_assignment(self.site_to_variables,env_ok,pair_ok,
                                                order=lambda group:list(rng.permutation(group)))
            except _SearchLimitExceeded:
                selected=None
            if selected is None:
                selected=list(anchors)
            x=np.zeros(count); x[selected]=1
            # The real all-present energy, not the switched model.
            check(self.energy(self.positions_for_variables(selected)),baseline+singles@x+x@pairs@x)
            full_checks+=1
        # Partial admissible selections check pair additivity directly, and are
        # the only check available when no admissible full assignment exists.
        sites=list(self.site_to_variables)
        for _ in range(12-full_checks):
            present={}
            for site in rng.permutation(sites):
                options=[int(v) for v in rng.permutation(self.site_to_variables[int(site)])
                         if env_ok[v] and all(pair_ok[v,u] for u in present.values())]
                if options and rng.random()<0.6:
                    present[int(site)]=options[0]
            x=np.zeros(count); x[list(present.values())]=1
            check(switched(present),baseline+singles@x+x@pairs@x)
        del switched
        rms_error=float(math.sqrt(sum(squared_errors)/len(squared_errors)))
        offset=baseline+penalty*len(self.site_to_variables)
        h,j,ising_offset=qubo_to_ising(q,offset)
        # A55: the 0.001 kcal/mol budget applies to the objective every
        # structural solver evaluates: the penalty-free physical terms (XY-QAOA,
        # feasible SA, uniform and greedy all stay one-hot and read only
        # physical_self/physical_pair). The one-hot-penalised Q is exported and
        # checked against its Ising form at its own float64 roundoff bound.
        # A57: an admissible assignment's energy never touches a forbidden
        # coefficient (it is multiplied by an exact zero), so the budget is
        # the rounding bound of the admissible terms; F only orders forbidden
        # assignments above admissible ones.
        physical_q=pairs.copy(); np.fill_diagonal(physical_q,singles)
        for v in range(count):
            if not env_ok[v]:
                physical_q[v,:]=0.0; physical_q[:,v]=0.0
        for left in range(count):
            for right in range(left+1,count):
                if not pair_ok[left,right]:
                    physical_q[left,right]=0.0
        physical_roundoff=ising_roundoff_tolerance(physical_q,baseline)
        if physical_roundoff>1e-3:
            raise FloatingPointError("All-atom physical coefficient dynamic range exceeds 0.001 kcal/mol "
                                     f"precision budget: {physical_roundoff}")
        roundoff_bound=ising_roundoff_tolerance(q,offset)
        ising_error=validate_qubo_ising_equivalence(q,offset,h,j,ising_offset,tolerance=roundoff_bound)
        return QUBOResult(q,records,self.site_to_variables,penalty,penalty,offset,singles,pairs,
            dict(model=("Amber14 all-atom fixed-backbone Dunbrack full chi1..chiN rotamer states"
                   if self.rotamer_mode in ("dunbrack2010","pyrosetta_dun10") and self.chi1_angles_override is None
                   else "Amber14 all-atom fixed-backbone chi1 grid"),energy_unit="kcal/mol",
                physical_constant_offset=baseline,all_atom_equivalence_max_error=max_error,
                all_atom_equivalence_rms_error=rms_error,all_atom_equivalence_samples=12,
                pair_decomposition=("exact" if exact else "pairwise_approximation"),
                candidate_relax_iterations=self.candidate_relax_iterations,
                physical_quality_schema=self.preparation_quality["schema"],
                decomposition_reference="all Active side chains switched out at input coordinates (A56)",
                admissible_reference_assignment=anchors,ising_equivalence_max_error=ising_error,
                all_atom_equivalence_full_assignment_checks=full_checks,
                discrete_state_contact_floor_angstrom=DISCRETE_STATE_CONTACT_FLOOR_ANGSTROM,
                forbidden_state_penalty_kcal=forbidden_penalty,
                forbidden_single_states=admissibility["audit"]["forbidden_single_count"],
                forbidden_pair_states=admissibility["audit"]["forbidden_pair_count"],
                equivalence_scope="exact on every geometry-admissible assignment; forbidden states carry the penalty",
                no_admissible_assignment=no_admissible,
                forbidden_variables=[int(v) for v in range(count) if not env_ok[v]],
                forbidden_variable_pairs=[[int(i),int(j)] for i in range(count) for j in range(i+1,count)
                                          if env_ok[i] and env_ok[j] and not pair_ok[i,j]],
                ising_roundoff_tolerance=roundoff_bound,
                physical_roundoff_bound=physical_roundoff,
                atom_count=len(self.base_positions),
                polar_hydrogen_shielding=self.polar_hydrogen_shielding,
                forcefield=(list(STRUCTURE_FORCE_FIELDS[getattr(self,"force_field",DEFAULT_STRUCTURE_FORCE_FIELD)])
                            if self.solvent_model=="vacuum" else ["amber14-all.xml","implicit/gbn2.xml"]),
                structure_force_field=getattr(self,"force_field",DEFAULT_STRUCTURE_FORCE_FIELD),
                tabulated_lj_transfer=getattr(self,"tabulated_lj_transfer",None),
                solvent=("vacuum; NoCutoff" if self.solvent_model=="vacuum" else "implicit GBN2; NoCutoff"),
                solvent_model=self.solvent_model,
                raw_rotamer_pool_sizes=self.raw_rotamer_pool_sizes,
                candidate_quality_exclusions=self.candidate_quality_exclusions,
                rotamers_per_site=self.retained_rotamers_per_site,
                site_scores=self.site_scores.tolist(),
                candidate_chi_degrees=[list(candidate.get("chi_degrees",(candidate["angle"],))) for candidate in self.candidates],
                candidate_minimization=[candidate.get("minimization") for candidate in self.candidates],
                rotamer_state_policy=(f"{self.rotamer_mode} full side-chain rotamer states (chi1..chiN) -> 3--6 retained under <=30 variables" if self.rotamer_mode in ("dunbrack2010","pyrosetta_dun10") and self.chi1_angles_override is None else "explicit legacy chi1 angle override"),
                **rotamer_source_metadata(self.rotamer_mode, self.rotamer_library_path),
                candidate_scope=("Dunbrack full side-chain chi state; Amber14 single-candidate prescreen, no affinity claim"
                    if self.rotamer_mode in ("dunbrack2010","pyrosetta_dun10") and self.chi1_angles_override is None
                    else "legacy chi1-only candidate; no affinity claim")))
