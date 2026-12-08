#!/usr/bin/env python3
"""Generate TRAIN-ONLY paired coarse/Amber calibration rows.

The exact same full Dunbrack residue->chi1..chiN assignment represented by a
coarse QUBO bit is reconstructed atomistically and evaluated by Amber14. The
coarse pseudo-atom geometry remains chi1-oriented, so this calibration measures
how well its component scores rank the corresponding full side-chain states.
Rows are within-complex deltas relative to a fixed deterministic anchor, which
removes arbitrary per-complex absolute energy offsets before cross-complex fit.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.experiments.generate_energy_calibration_dataset", sys.modules[__name__])

import numpy as np
import torch

from nanoqc.reporting.generate_figure1_pymol_script import extract_source
from nanoqc.model.model_egnn_pruning import select_ablation_active, build_ablation_subgraph
from nanoqc.experiments.real_complex_preparation import complete_terminal_oxygen, strip_to_protein_conformer
from nanoqc.qubo.subgraph_to_qubo import (
    AllAtomInterfaceQUBOBuilder,
    read_atomistic_structure,
    EnergyCalibration,
    ForceFieldConfig,
    InterfaceQUBOBuilder,
)
from nanoqc.common.repo_io import sha256_file as sha256
from nanoqc.common.seed_streams import DEFAULT_MASTER_SEED
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.common.device_errors import raise_if_resource_error


from nanoqc.experiments.energy_calibration_workers import (  # noqa: E402,F401
    _calibration_shard,
    _manifest_graph_path,
    _run_parallel_shards,
    assignment_components,
    calibration_assignments,
    chi_assignment,
    coarse_physical_energy,
    is_input_quality_exclusion,
    legal_assignment,
)

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,required=True,
        help="Graph dataset directory containing graph_manifest.json and graphs/train.")
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--rotamer-mode",choices=("dunbrack2010","pyrosetta_dun10"),default="dunbrack2010")
    parser.add_argument("--rotamer-library",type=Path)
    parser.add_argument("--selection-mode",choices=("egnn","distance"),default="egnn")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--vhh-identity-threshold",type=float,default=0.80)
    parser.add_argument("--cdr-h3-identity-threshold",type=float,default=0.50)
    parser.add_argument("--antigen-identity-threshold",type=float,default=0.30)
    parser.add_argument("--antigen-min-length-coverage",type=float,default=0.70)
    parser.add_argument("--antigen-guidance-weight",type=float,default=0.25)
    parser.add_argument("--out-csv",type=Path,required=True)
    parser.add_argument("--out-provenance",type=Path)
    parser.add_argument("--cluster-map",type=Path,
        help="Frozen PDB->family/structure cluster map used for grouped calibration CV.")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--workers-per-gpu",type=int,default=1,
        help="Explicit maximum processes per GPU; shared devices require opting in")
    parser.add_argument("--gpu-devices",nargs="+",default=["0"])
    parser.add_argument("--shard-index",type=int,default=0,help=argparse.SUPPRESS)
    parser.add_argument("--shard-count",type=int,default=1,help=argparse.SUPPRESS)
    parser.add_argument("--max-complexes",type=int,default=0)
    parser.add_argument("--assignments-per-complex",type=int,default=64)
    parser.add_argument("--dual-energy-diagnostic",action="store_true",
        help="Record every sampled training state and raw/relaxed physics; never fit coefficients")
    parser.add_argument("--diagnostic-iterations",type=int,default=200)
    parser.add_argument("--diagnostic-artifacts",type=Path)
    parser.add_argument("--active-sites",type=int,default=6)
    parser.add_argument("--radius",type=float,default=6.0)
    parser.add_argument("--seed",type=int,default=DEFAULT_MASTER_SEED)
    parser.add_argument("--antigen-proximity-scale",type=float,default=6.0)
    parser.add_argument("--contact-ca-cutoff",type=float,default=8.0)
    parser.add_argument("--nonbonded-cutoff",type=float,default=8.0)
    parser.add_argument("--softcore-delta",type=float,default=0.5)
    parser.add_argument("--hard-core-fraction",type=float,default=0.72)
    parser.add_argument("--hard-sphere-penalty",type=float,default=25.0)
    parser.add_argument("--lj-repulsion-cap",type=float,default=50.0)
    parser.add_argument("--lj-attraction-cap",type=float,default=5.0)
    parser.add_argument("--coulomb-cap",type=float,default=20.0)
    parser.add_argument("--dielectric-base",type=float,default=4.0)
    parser.add_argument("--dielectric-slope",type=float,default=2.0)
    parser.add_argument("--thermal-energy-kcal",type=float,default=0.593)
    parser.add_argument("--rotamer-probability-floor",type=float,default=1e-4)
    parser.add_argument("--rotamer-sigma-offsets",type=float,nargs="+",default=[-1.0,0.0,1.0])
    parser.add_argument("--solvent-model",choices=("vacuum","gbn2"),default="vacuum",
        help="Must match the frozen primary structural energy model.")
    args=parser.parse_args()
    if args.dual_energy_diagnostic:
        if args.max_complexes!=0:parser.error("Full training diagnostics require --max-complexes 0")
        if args.diagnostic_iterations<1 or args.diagnostic_artifacts is None:
            parser.error("Diagnostic mode requires positive iterations and --diagnostic-artifacts")

    if not 5 <= args.active_sites <= 8:
        parser.error("--active-sites must be in 5..8")
    if args.assignments_per_complex < 8:
        parser.error("--assignments-per-complex must be >=8")
    if args.max_complexes < 0:
        parser.error("--max-complexes must be >=0")
    if args.workers < 1 or args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid calibration worker or shard count")
    if (args.workers_per_gpu<1 or args.workers>len(args.gpu_devices)*args.workers_per_gpu
            or len(set(args.gpu_devices))!=len(args.gpu_devices)):
        parser.error("Distinct GPU indices and workers <= GPUs * workers-per-gpu required")
    if any(not device.isdecimal() for device in args.gpu_devices):
        parser.error("gpu-devices must be nonnegative CUDA device indices")
    if args.rotamer_mode=="dunbrack2010" and (args.rotamer_library is None or not args.rotamer_library.is_file()):
        parser.error("Dunbrack rotamer library not found")
    if args.workers>1:
        if args.shard_count!=1:
            parser.error("Only the parent calibration process can create shards")
        return _run_parallel_shards(args)
    homology_isolation=dict(
        vhh_full_chain_identity=float(args.vhh_identity_threshold),
        cdr_h3_identity=float(args.cdr_h3_identity_threshold),
        antigen_identity=float(args.antigen_identity_threshold),
        antigen_min_length_coverage=float(args.antigen_min_length_coverage),
    )
    if any(not 0.0 < value <= 1.0 for value in homology_isolation.values()):
        parser.error("homology thresholds/coverage must lie in (0,1]")
    if not 0.0 <= args.antigen_guidance_weight <= 1.0:
        parser.error("--antigen-guidance-weight must be in [0,1]")
    scorer=None; model_info=None
    if args.selection_mode=="egnn":
        if args.checkpoint is None or not args.checkpoint.is_file():
            parser.error("--selection-mode egnn requires --checkpoint")
        from nanoqc.model.model_egnn_pruning import load_interface_scorer
        scorer,model_info=load_interface_scorer(
            args.checkpoint,torch_device=torch.device("cpu"),seed=args.seed
        )
        if model_info.status!="checkpoint_loaded":
            raise ValueError("Calibration requires a valid trained EGNN checkpoint")
        scorer.eval()

    cluster_map=None
    cluster_map_sha256=None
    if args.cluster_map is not None:
        if not args.cluster_map.is_file():
            parser.error("--cluster-map not found")
        raw=json.loads(args.cluster_map.read_text(encoding="utf-8"))
        cluster_map={str(k).lower():str(v) for k,v in raw.items()}
        if not cluster_map or any(not k or not v for k,v in cluster_map.items()):
            raise ValueError("Invalid/empty calibration cluster map")
        cluster_map_sha256=sha256(args.cluster_map)

    manifest_path=args.dataset/"graph_manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    train=[row for row in manifest if row.get("split")=="train"]
    train=sorted(train,key=lambda row:(str(row.get("pdb_id","")).lower(),row["path"]))
    if args.max_complexes:
        train=train[:args.max_complexes]
    train_total=len(train)
    train=[(index,row) for index,row in enumerate(train)
           if index % args.shard_count == args.shard_index]
    if not train:
        raise ValueError("No training graphs found")

    force_field=ForceFieldConfig(
        cutoff_angstrom=args.nonbonded_cutoff,
        softcore_delta_angstrom=args.softcore_delta,
        hard_core_fraction=args.hard_core_fraction,
        hard_sphere_penalty=args.hard_sphere_penalty,
        lj_repulsion_cap=args.lj_repulsion_cap,
        lj_attraction_cap=args.lj_attraction_cap,
        coulomb_cap=args.coulomb_cap,
        dielectric_base=args.dielectric_base,
        dielectric_slope=args.dielectric_slope,
        thermal_energy_kcal=args.thermal_energy_kcal,
    )

    args.out_csv.parent.mkdir(parents=True,exist_ok=True)
    fieldnames=[
        "pdb_id","family_cluster","split","training_row_index","assignment_index",
        "prior_energy","vhh_environment_energy","antigen_energy","pair_energy",
        "amber_delta_kcal","anchor_amber_kcal","active_residues","chi_assignment",
        "graph_sha256","source_id","geometry_rejected_states","geometry_states_checked",
    ]
    if args.dual_energy_diagnostic:
        from nanoqc.experiments.training_energy_diagnostic import DIAGNOSTIC_FIELDS
        fieldnames.extend(DIAGNOSTIC_FIELDS)
    written=0
    failures=[]
    input_quality_exclusions=[]
    with args.out_csv.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=fieldnames)
        writer.writeheader()
        for training_row_index,row in train:
            if args.dual_energy_diagnostic:
                print(f"[dual-energy] training row {training_row_index+1}/{train_total}: {row.get('pdb_id')}",flush=True)
            # Buffer one complex at a time. A failed complex must contribute
            # zero rows; otherwise low-energy assignments written before the
            # exception would bias the calibration fit.
            complex_rows=[]
            pdb=str(row.get("pdb_id","")).lower()
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,training_row_index]))
            try:
                graph_path=_manifest_graph_path(args.dataset, row.get("path"))
                if cluster_map is not None and pdb not in cluster_map:
                    raise ValueError(f"Calibration cluster map missing training PDB {pdb}")
                family_cluster=(cluster_map[pdb] if cluster_map is not None else pdb)
                if sha256(graph_path)!=row["sha256"]:
                    raise ValueError("Training graph SHA256 mismatch")
                data=load_graph(graph_path)
                if args.selection_mode=="egnn":
                    from nanoqc.model.model_egnn_pruning import assert_checkpoint_graph_compatible
                    assert_checkpoint_graph_compatible(
                        model_info,data,homology_isolation=homology_isolation
                    )
                active=select_ablation_active(
                    data,args.selection_mode,args.active_sites,args.seed,scorer,
                    antigen_guidance_weight=args.antigen_guidance_weight,
                    antigen_proximity_scale=args.antigen_proximity_scale,
                    contact_ca_cutoff=args.contact_ca_cutoff,
                )
                sub=build_ablation_subgraph(data,active,args.radius)
                def build_coarse():
                    return InterfaceQUBOBuilder(
                    min_variables=3*args.active_sites,max_variables=3*args.active_sites,max_sites=args.active_sites,
                    force_field=force_field,rotamer_mode=args.rotamer_mode,
                    rotamer_library_path=args.rotamer_library,
                    rotamer_probability_floor=args.rotamer_probability_floor,
                    rotamer_sigma_offsets=args.rotamer_sigma_offsets,
                    fixed_chi1_wells=True,fixed_states_per_site=3,
                    energy_calibration=EnergyCalibration(),
                    ).build(sub)
                coarse=None if args.dual_energy_diagnostic else build_coarse()
                if coarse is None:
                    active_residues=[data.residue_ids[i] for i in active.tolist()]
                else:
                    active_residues=[]
                    for site in sorted(coarse.site_to_variables):
                        first=coarse.variable_map[coarse.site_to_variables[site][0]]
                        active_residues.append(first.residue_id)

                with tempfile.TemporaryDirectory(prefix=f"cal_{pdb}_") as temp:
                    temp=Path(temp)
                    extracted=extract_source(data.source_id,args.data_root,temp/"raw_structure")
                    from nanoqc.data.audit_all_datasets import materialize_graph_complex
                    extracted=materialize_graph_complex(extracted,data,temp/"graph_complex.cif")
                    import gemmi
                    structure=gemmi.read_structure(str(extracted))
                    if not len(structure):
                        raise ValueError("Source structure has no coordinate model")
                    while len(structure)>1:
                        del structure[1]
                    model_one=temp/"model1.cif"
                    structure.make_mmcif_document().write_file(str(model_one))
                    # Same force-field preparation as validation targets
                    # (run_real_complex_pilot.prepare): drop waters/H/zero-occupancy
                    # atoms, keep one alternate conformer, and bind the raw
                    # protein residues and CA coordinates to the training graph.
                    residues=read_atomistic_structure(model_one)
                    if set(residues)!=set(data.residue_ids):
                        raise ValueError("Raw/graph protein residue identities differ")
                    for node,rid in enumerate(data.residue_ids):
                        if not np.allclose(residues[rid]["atoms"]["CA"],data.pos[node].numpy(),atol=.002):
                            raise ValueError(f"Raw/graph coordinates differ at {rid}")
                    strip_to_protein_conformer(structure,residues)
                    local=temp/"native.cif"
                    structure.make_mmcif_document().write_file(str(local))
                    complete_terminal_oxygen(local)
                    atomistic=AllAtomInterfaceQUBOBuilder(
                        local,active_residues,site_scores=[1.0]*len(active_residues),
                        rotamer_mode=args.rotamer_mode,rotamer_library_path=args.rotamer_library,
                        rotamer_probability_floor=args.rotamer_probability_floor,
                        rotamer_sigma_offsets=args.rotamer_sigma_offsets,
                        solvent_model=args.solvent_model,
                    )
                    if args.dual_energy_diagnostic:
                        from nanoqc.common.repo_io import atomic_write_json_fsync
                        diagnostic_dir=args.diagnostic_artifacts/f"train_{training_row_index:06d}_{pdb}"
                        diagnostic_dir.mkdir(parents=True,exist_ok=True)
                        atomistic.write_structure(atomistic.base_positions,diagnostic_dir/"prepared_native.cif")
                        atomic_write_json_fsync(diagnostic_dir/"preparation.json",dict(
                            graph_sha256=row["sha256"],source_id=data.source_id,active_residues=active_residues,
                            source=atomistic.input_quality,hydrogenated=atomistic.preparation_quality,
                            cdr3_uniquely_observed=bool(getattr(data,"cdr3_seq","") and
                                any(str(sequence).count(data.cdr3_seq)==1 for sequence in getattr(data,"chain_sequences",[])))))
                        coarse=build_coarse()
                        coarse.export(diagnostic_dir,"coarse")
                        if {v.residue_id for v in coarse.variable_map}!=set(active_residues):
                            raise ValueError("Diagnostic coarse and atomistic Active residue identities differ")

                    # A48: geometrically impossible states (an interacting contact under
                    # the A47 1.0-A floor) have r^-12 Amber energies up to 1e17
                    # kcal/mol, which are artifacts, not a calibration target.
                    contacts={}
                    def admissible(selected,coarse=coarse,atomistic=atomistic,contacts=contacts):
                        key=tuple(selected)
                        if key not in contacts:
                            contacts[key]=atomistic.chi_assignment_contact(chi_assignment(coarse,selected))
                        return contacts[key] is None
                    try:
                        assignments=calibration_assignments(
                            coarse,args.assignments_per_complex,rng,admissible=admissible
                        )
                    except ValueError as exc:
                        if str(exc)!="No feasible calibration assignments":
                            raise
                        from nanoqc.structure.physical_quality import StructureQualityError
                        raise StructureQualityError(
                            "No geometry-admissible calibration assignment",
                            category="calibration_geometry",
                            audit=dict(examples=[v for v in contacts.values() if v][:20],
                                       states_checked=len(contacts))) from exc
                    geometry_rejections=sum(v is not None for v in contacts.values())
                    anchor=assignments[0]
                    anchor_components=np.asarray(assignment_components(coarse,anchor),dtype=float)
                    anchor_angles=chi_assignment(coarse,anchor)
                    if args.dual_energy_diagnostic:
                        from nanoqc.experiments.training_energy_diagnostic import diagnostic_assignment
                        evaluations=[]
                        for index,state in enumerate(assignments):
                            evaluations.append(diagnostic_assignment(atomistic,chi_assignment(coarse,state),
                                diagnostic_dir/f"assignment_{index:04d}.cif",args.diagnostic_iterations))
                            if (index+1)%8==0 or index+1==len(assignments):
                                print(f"[dual-energy] {pdb}: {index+1}/{len(assignments)} states assessed",flush=True)
                        anchor_amber=evaluations[0]["raw_amber_kcal"]
                        anchor_relaxed=evaluations[0]["relaxed_amber_kcal"]
                    else:
                        anchor_amber=atomistic.energy_for_chi_assignment(anchor_angles)

                    for index,selected in enumerate(assignments):
                        components=np.asarray(assignment_components(coarse,selected),dtype=float)-anchor_components
                        angles=chi_assignment(coarse,selected)
                        if args.dual_energy_diagnostic:
                            evaluated=evaluations[index]
                            raw=evaluated["raw_amber_kcal"];relaxed=evaluated["relaxed_amber_kcal"]
                            amber=None if raw is None or anchor_amber is None else raw-anchor_amber
                            evaluated["coarse_delta"]=coarse_physical_energy(coarse,selected)-coarse_physical_energy(coarse,anchor)
                            evaluated["relaxed_amber_delta_kcal"]=(None if relaxed is None or anchor_relaxed is None else relaxed-anchor_relaxed)
                        else:
                            amber=atomistic.energy_for_chi_assignment(angles)-anchor_amber
                        complex_rows.append(dict(
                            pdb_id=pdb,family_cluster=family_cluster,split="train",
                            training_row_index=training_row_index,assignment_index=index,
                            prior_energy=components[0],
                            vhh_environment_energy=components[1],
                            antigen_energy=components[2],
                            pair_energy=components[3],
                            amber_delta_kcal=amber,
                            anchor_amber_kcal=anchor_amber,
                            active_residues=json.dumps(active_residues,separators=(",",":")),
                            chi_assignment=json.dumps(angles,separators=(",",":"),sort_keys=True),
                            graph_sha256=row["sha256"],source_id=data.source_id,
                            geometry_rejected_states=geometry_rejections,
                            geometry_states_checked=len(contacts),
                        ))
                        if args.dual_energy_diagnostic:
                            complex_rows[-1].update(evaluated)
                            artifact=Path(evaluated["diagnostic_artifact"])
                            payload=json.loads(artifact.read_text(encoding="utf-8"))
                            payload.update(result=evaluated,anchor_assignment_index=0,
                                coarse_components_delta=components.tolist(),
                                graph_sha256=row["sha256"],family_cluster=family_cluster)
                            atomic_write_json_fsync(artifact,payload)
                    for output_row in complex_rows:
                        writer.writerow(output_row)
                        written+=1
                    del atomistic
            except Exception as exc:
                raise_if_resource_error(exc, device=os.environ.get("QP_OPENMM_DEVICE",""),
                    stage_hint="calibration complex",
                    record_path=args.out_csv.parent/"device_resource_failure.json")
                record=dict(pdb_id=pdb,source_id=row.get("source_id"),
                            training_row_index=training_row_index,
                            error=f"{type(exc).__name__}: {exc}")
                if args.dual_energy_diagnostic:
                    from nanoqc.common.repo_io import atomic_write_json_fsync
                    record.update(category=getattr(exc,"category","preparation_or_generation"),
                                  audit=getattr(exc,"audit",None),graph_sha256=row["sha256"])
                    failure_path=args.diagnostic_artifacts/f"train_{training_row_index:06d}_{pdb}"/"failure.json"
                    failure_path.parent.mkdir(parents=True,exist_ok=True)
                    atomic_write_json_fsync(failure_path,record)
                if is_input_quality_exclusion(exc):
                    input_quality_exclusions.append(record)
                else:
                    failures.append(record)
            handle.flush()

    attempted_complexes=len(train)-len(input_quality_exclusions)
    succeeded_complexes=attempted_complexes-len(failures)
    from nanoqc.qubo.subgraph_to_qubo import rotamer_source_metadata
    provenance=dict(
        scope="training complexes only",
        source_manifest=str(manifest_path),
        source_manifest_sha256=sha256(manifest_path),
        rotamer_mode=args.rotamer_mode,
        rotamer_library=(str(args.rotamer_library) if args.rotamer_mode=="dunbrack2010" else None),
        rotamer_library_sha256=(sha256(args.rotamer_library) if args.rotamer_mode=="dunbrack2010" else None),
        rotamer_source_metadata=rotamer_source_metadata(args.rotamer_mode,args.rotamer_library),
        active_site_selection=(
            "formal EGNN + antigen-proximity selector on training complexes only"
            if args.selection_mode=="egnn"
            else "distance baseline on training complexes only"
        ),
        selection_mode=args.selection_mode,
        checkpoint=(None if args.checkpoint is None else str(args.checkpoint)),
        checkpoint_sha256=(None if args.checkpoint is None else sha256(args.checkpoint)),
        homology_isolation=homology_isolation,
        antigen_guidance_weight=float(args.antigen_guidance_weight),
        assignment_sampling=(
            "A48: geometry-admissible states only (no interacting contact under 1.0 A); "
            "exact admissible-space ranking; lowest-energy half plus unique uniform admissible samples; "
            "anchor is the lowest-energy admissible coarse state"
        ),
        rotamer_state_policy="fixed_three_chi1_wells; exactly three retained states per site, one real Dunbrack sample per chi1 well including top positive-probability sample below the global floor when required",
        active_sites=args.active_sites,radius=args.radius,
        solvent_model=args.solvent_model,
        assignments_per_complex=args.assignments_per_complex,
        rows_written=written,complexes_discovered=len(train),
        complexes_attempted=attempted_complexes,
        complexes_succeeded=succeeded_complexes,
        input_quality_exclusions=input_quality_exclusions,
        input_quality_exclusion_fraction=(0.0 if not train else len(input_quality_exclusions)/len(train)),
        generation_failure_fraction=(1.0 if not attempted_complexes else len(failures)/attempted_complexes),
        cluster_map=(None if args.cluster_map is None else str(args.cluster_map)),
        cluster_map_sha256=cluster_map_sha256,
        failures=failures,seed=args.seed,
        parallel_workers=args.workers,gpu_devices=args.gpu_devices,
        shard_count=args.shard_count,seed_policy="per_training_manifest_row_seedsequence",
        force_field=force_field.__dict__,
        csv_sha256=sha256(args.out_csv),
        diagnostic_mode=("raw_relaxed_training_only_v1" if args.dual_energy_diagnostic else None),
        diagnostic_iterations=(args.diagnostic_iterations if args.dual_energy_diagnostic else None),
    )
    provenance_path=args.out_provenance or args.out_csv.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    if written==0 and args.shard_count==1 and not args.dual_energy_diagnostic:
        raise RuntimeError("No calibration rows generated")
    print(args.out_csv)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
