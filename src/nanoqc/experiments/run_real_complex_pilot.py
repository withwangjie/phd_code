"""Real VHH multi-chi side-chain recovery with explicit data separation and exclusions.

This is retrospective, native-backbone-conditioned recovery, not blind docking.
The original benchmark driver remains the solver/evaluation implementation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import contextlib
import csv
import json
import os
import random
import sys
import multiprocessing as mp
from pathlib import Path
import traceback
import time

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.experiments.run_real_complex_pilot", sys.modules[__name__])

import numpy as np
import torch
from tqdm import tqdm

from nanoqc.reporting.generate_figure1_pymol_script import extract_source
from nanoqc.qubo.subgraph_to_qubo import AllAtomInterfaceQUBOBuilder, rotamer_source_metadata
from nanoqc.common.seed_streams import derive_streams, derive_child_seed, save_stream_map, DEFAULT_MASTER_SEED
from nanoqc.data.sequence_identity import nw_identity, length_coverage, partner_roles_anchored
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.structure.physical_quality import StructureQualityError
from nanoqc.common.device_errors import DeviceResourceError, as_resource_error, is_resource_error, raise_if_resource_error
from nanoqc.experiments.real_complex_preparation import complete_terminal_oxygen, prepare

from nanoqc.experiments.real_complex_pilot_helpers import (  # noqa: E402,F401
    _check_prepared_sites,
    _execute_structural_pilot,
    _initialize_recovery_worker,
    _manifest_graph_path,
    _pilot_populations,
    _prefetch_preparations,
    _prepare_candidate_on_device,
    _preparation_error,
    _raise_device_resource_error,
    _raise_preparation_error,
    _run_recovery_on_device,
    _structural_worker_devices,
    _submit_structural_jobs,
    _verify_preparation_resources,
    identity_detail,
)

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset_clean_500"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("real_complex_pilot"))
    parser.add_argument("--targets", type=int, default=0,
        help="Maximum number of eligible targets to select. 0 (default) = process every qualifying "
             "target with no hidden cap; a positive value freezes an EXPLICIT subset and must be set "
             "before the run starts (never adjusted after inspecting results). The actual coverage "
             "(selected vs. examined qualifying pool) is always stated in real_complex_report.md.")
    parser.add_argument("--sites", type=int, default=6)
    parser.add_argument("--target-workers", type=int, default=1,
        help="Independent structural targets to evaluate concurrently after sequential eligibility.")
    parser.add_argument("--workers-per-gpu", type=int, default=1,
        help="Maximum structural processes per CUDA device; sharing requires opting in.")
    parser.add_argument("--preparation-workers",type=int,default=1,
        help="Independent candidate preparation workers; admission remains sequential.")
    parser.add_argument("--gpu-devices", nargs="+", default=["0"],
        help="Distinct OpenMM CUDA device indices; workers are assigned round-robin.")
    parser.add_argument("--vhh-identity-threshold", type=float, default=0.80)
    parser.add_argument("--cdr-h3-identity-threshold", type=float, default=0.50)
    parser.add_argument("--antigen-identity-threshold", type=float, default=0.30)
    parser.add_argument("--antigen-min-length-coverage", type=float, default=0.70)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--perturbation-mode",choices=("multi_chi","chi1"),default="multi_chi")
    parser.add_argument("--perturbation-max-attempts",type=int,default=256)
    parser.add_argument("--solvent-model",choices=("vacuum","gbn2"),default="vacuum")
    parser.add_argument("--min-perturb-degrees",type=float,default=40.0)
    parser.add_argument("--max-perturb-degrees",type=float,default=120.0)
    parser.add_argument("--min-input-heavy-distance",type=float,default=1.0,
        help="A45: generated recovery inputs must meet this A24 inter-residue heavy-atom floor")
    parser.add_argument("--outputs", type=int, default=1000)
    parser.add_argument("--max-evals", type=int, default=90)
    parser.add_argument("--qaoa-depth", type=int, default=2)
    parser.add_argument("--relax-iterations", type=int, default=200)
    parser.add_argument("--candidate-relax-iterations", type=int, default=100)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--eligibility-only", action="store_true",
        help="With --prepare-only, freeze target membership without selecting Active residues. "
             "Requires only that at least --sites VHH residues are independently Dunbrack/Amber-compatible.")
    parser.add_argument("--eval-shots",type=int,choices=(200,500,1000))
    parser.add_argument("--loop-relax-iterations",type=int,default=0)
    parser.add_argument("--pruning",choices=('egnn','contact','distance','cdr','random'),default='egnn')
    parser.add_argument("--pdb-id",type=str)
    parser.add_argument("--pdb-allowlist-file",type=Path,default=None,
        help="Optional JSON file (a plain list of PDB IDs, or a list of dicts each with a "
             "target/pdb_id key -- e.g. an earlier run's own selected_targets.json) restricting "
             "candidates to EXACTLY this set before the eligibility loop runs. Used to make a later "
             "invocation (e.g. with --pruning egnn once a checkpoint exists) reproduce the identical "
             "frozen target set an earlier --prepare-only freeze already decided, rather than relying "
             "on re-derivation determinism alone. Identity/exclusion screening still runs against this "
             "restricted set as a safety check -- a target can still end up excluded here, but no target "
             "outside the allowlist can ever be added.")
    parser.add_argument("--checkpoint",type=Path,default=Path('quantum-protein/checkpoints_500/best_egnn_pruning.pt'))
    parser.add_argument("--cluster-map",type=Path,default=None,
        help="Frozen PDB->family/structure cluster map used for eligibility and independence checks.")
    parser.add_argument("--antigen-guidance-weight",type=float,default=0.25)
    parser.add_argument("--antigen-proximity-scale",type=float,default=6.0)
    parser.add_argument("--contact-ca-cutoff",type=float,default=8.0)
    parser.add_argument("--rotamer-mode",choices=("legacy","dunbrack2010","pyrosetta_dun10"),default="dunbrack2010")
    parser.add_argument("--rotamer-library",type=Path)
    parser.add_argument("--rotamer-probability-floor",type=float,default=1e-4)
    parser.add_argument("--rotamer-sigma-offsets",type=float,nargs="+",default=[-1.0,0.0,1.0])
    parser.add_argument("--robust-qaoa", action="store_true")
    parser.add_argument("--qaoa-restarts",type=int,default=4)
    parser.add_argument("--qaoa-objective",choices=("mean","cvar"),default="cvar")
    parser.add_argument("--cvar-alpha",type=float,default=.1)
    parser.add_argument("--parameter-scale",choices=("max_coefficient","feasible_iqr"),default="max_coefficient")
    parser.add_argument("--mixer-type",choices=("complete","strang","ring","trotter_ordered"),default="complete")
    parser.add_argument("--exclude-pdb",nargs="+",default=[],metavar="PDB_ID",
        help="PDB IDs (case-insensitive) never eligible for selection by this invocation -- used to keep a "
             "frozen validation queue disjoint from the historical development queue (e.g. 4s10 8yvo 9gcn).")
    parser.add_argument("--exclude-pdb-file",type=Path,default=None,
        help="Optional file with one PDB ID per line, merged with --exclude-pdb.")
    parser.add_argument("--dev-exposed-pdb",nargs="+",default=[],metavar="PDB_ID",
        help="PDB IDs (case-insensitive) known to have been used/inspected during development "
             "(e.g. the historical dev queue). Recorded on every candidate's independence audit as "
             "development_exposed, DISTINCT from --exclude-pdb: exposure is tracked even for "
             "candidates that are not excluded -- exposure and the configured identity-threshold screening are different, "
             "both-necessary checks, and neither implies the other.")
    parser.add_argument("--dev-exposed-pdb-file",type=Path,default=None,
        help="Optional file with one PDB ID per line, merged with --dev-exposed-pdb.")
    parser.add_argument("--master-seed",type=int,default=DEFAULT_MASTER_SEED,
        help="Derives independent, saved optimize/sample sub-seeds (see seed_streams.py) for the "
             "structural recovery experiment of every selected target -- NEVER the same as --seeds, "
             "which are the shared chi1-perturbation repeat identities.")
    parser.add_argument("--selection-order",choices=("ascending_size","seeded_random"),default="ascending_size",
        help="'ascending_size' (default; original behaviour, smallest structure first) or 'seeded_random' "
             "(shuffled by --selection-seed) -- use seeded_random for a NEW validation queue so it does not "
             "inherit the ascending-size bias of the original development pilot.")
    parser.add_argument("--selection-seed",type=int,default=42,
        help="Shuffle seed used only when --selection-order seeded_random.")
    parser.add_argument("--queue-role",choices=("dev","validation"),default="dev",
        help="Purely descriptive tag recorded in provenance/eligibility.json/the report, so a validation-queue "
             "output directory can never be silently confused with a development pilot's.")
    parser.add_argument("--candidate-split",choices=("train","test_snac_hard"),default="test_snac_hard",
        help="Training candidates are development-only recovery controls, not independent validation.")
    args = parser.parse_args(argv)
    if args.candidate_split == "train" and (args.queue_role != "dev" or
                                           not (args.pdb_id or args.pdb_allowlist_file)):
        parser.error("Training development recovery requires queue-role dev and explicit target IDs")
    if not 1 <= args.sites <= 10 or args.targets < 0 or args.qaoa_depth <= 0:
        parser.error("Require 1..10 sites, positive qaoa-depth, and a nonnegative target count (0 = unlimited)")
    try:
        worker_devices=_structural_worker_devices(args.target_workers,args.gpu_devices,args.workers_per_gpu)
        preparation_devices=_structural_worker_devices(args.preparation_workers,args.gpu_devices,args.workers_per_gpu)
    except ValueError as exc:
        parser.error(str(exc))
    if args.eligibility_only and not args.prepare_only:
        parser.error("--eligibility-only is valid only together with --prepare-only")
    if not 0.0 < args.min_perturb_degrees <= args.max_perturb_degrees <= 180.0:
        parser.error("Require 0 < min-perturb-degrees <= max-perturb-degrees <= 180")
    if args.perturbation_max_attempts < 1:
        parser.error("--perturbation-max-attempts must be positive")
    homology = {
        "vhh_full_chain_identity": float(args.vhh_identity_threshold),
        "cdr_h3_identity": float(args.cdr_h3_identity_threshold),
        "antigen_identity": float(args.antigen_identity_threshold),
        "antigen_min_length_coverage": float(args.antigen_min_length_coverage),
    }
    if any(not 0.0 < value <= 1.0 for value in homology.values()):
        parser.error("homology thresholds/coverage must lie in (0,1]")
    from nanoqc.common.repo_io import atomic_write_json_fsync as _ablation_atomic_json, sha256_file as _ablation_digest, repo_path
    from filelock import FileLock
    out = args.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    manifest = args.dataset / "graph_manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8-sig")))
    training, candidates = _pilot_populations(rows,args.candidate_split,args.queue_role)
    frozen_target_metadata={}
    frozen_target_ids=set()
    frozen_identity_missing=[]
    formal_frozen_execution=bool(
        args.pdb_allowlist_file and args.queue_role=="validation" and not args.prepare_only
    )
    if args.pdb_allowlist_file:
        raw_allowlist = json.loads(args.pdb_allowlist_file.read_text(encoding="utf-8"))
        if not isinstance(raw_allowlist,list) or not raw_allowlist:
            raise ValueError("Frozen target allowlist must be a nonempty JSON list")
        for index,entry in enumerate(raw_allowlist):
            if isinstance(entry,str):
                pdb=entry.strip().lower()
                metadata={}
            elif isinstance(entry,dict):
                pdb=str(entry.get("target") or entry.get("pdb_id") or "").strip().lower()
                metadata=dict(entry)
            else:
                raise ValueError("Allowlist entries must be PDB strings or dicts")
            if not pdb:
                raise ValueError(f"Allowlist entry {index} lacks target/pdb_id")
            if pdb in frozen_target_ids:
                raise ValueError(f"Duplicate frozen target PDB ID: {pdb}")
            frozen_target_ids.add(pdb)
            frozen_target_metadata[pdb]=metadata

        if formal_frozen_execution:
            required_identity=("source_id","graph_path","graph_sha256")
            malformed=[]
            for pdb in sorted(frozen_target_ids):
                metadata=frozen_target_metadata[pdb]
                missing=[
                    key for key in required_identity
                    if not isinstance(metadata.get(key),str) or not metadata.get(key).strip()
                ]
                if not metadata.get("eligibility_compatible_residues"):
                    missing.append("eligibility_compatible_residues")
                if missing:
                    malformed.append((pdb,missing))
            if malformed:
                raise ValueError(
                    "Formal validation freeze lacks exact graph identity/compatible-residue fields: "
                    + "; ".join(f"{pdb}:{','.join(fields)}" for pdb,fields in malformed[:10])
                )

            matched=[]
            matched_ids=set()
            for row in candidates:
                pdb=row["pdb_id"].lower()
                frozen=frozen_target_metadata.get(pdb)
                if frozen is None:
                    continue
                row_path=row["path"].replace("\\","/")
                if (
                    row.get("source_id")==frozen["source_id"]
                    and row_path==str(frozen["graph_path"]).replace("\\","/")
                    and row.get("sha256","").lower()==str(frozen["graph_sha256"]).lower()
                ):
                    matched.append(row)
                    matched_ids.add(pdb)
            frozen_identity_missing=sorted(frozen_target_ids-matched_ids)
            candidates=matched
        else:
            candidates=[r for r in candidates if r["pdb_id"].lower() in frozen_target_ids]
    excluded_pdb = {x.lower() for x in args.exclude_pdb}
    if args.exclude_pdb_file:
        excluded_pdb |= {line.strip().lower() for line in args.exclude_pdb_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    dev_exposed_pdb = {x.lower() for x in args.dev_exposed_pdb}
    if args.dev_exposed_pdb_file:
        dev_exposed_pdb |= {line.strip().lower() for line in args.dev_exposed_pdb_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    if args.selection_order == "seeded_random":
        random.Random(args.selection_seed).shuffle(candidates)
    cluster_map=None
    if args.cluster_map is not None:
        raw_clusters=json.loads(args.cluster_map.read_text(encoding="utf-8"))
        if not isinstance(raw_clusters,dict) or not raw_clusters:
            raise ValueError("--cluster-map must contain a nonempty JSON object")
        cluster_map={str(k).lower():str(v) for k,v in raw_clusters.items()}
    streams = derive_streams(args.master_seed)
    # Target filtering is explicit only. A one-target run must never
    # silently become the historical 4S10 smoke case merely because eval_shots is set.
    requested_pdb=args.pdb_id
    if requested_pdb:
        candidates=[r for r in candidates if r['pdb_id'].lower()==requested_pdb.lower()]
        if not candidates: raise ValueError(f'Target {requested_pdb} absent from manifest')
        print(f'Explicit target filter: {requested_pdb}',flush=True)
    # (Version Discrepancy remediation) evaluate_complex_metrics.py is now a
    # transitive dependency of subgraph_to_qubo.py's evaluate_atomistic_prediction
    # (the single source of truth for Fnat/iRMSD/LRMSD/DockQ/severe-clash
    # metrics), so this root-directory pilot's own provenance manifest tracks
    # it exactly like every other module already fingerprinted here.
    provenance = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        graph_manifest_sha256=_ablation_digest(manifest), code_sha256={n:_ablation_digest(repo_path(n)) for n in
        ("run_real_complex_pilot.py","real_complex_pilot_helpers.py","real_complex_preparation.py","batch_benchmark_hard_set.py","subgraph_to_qubo.py","qaoa_interface_sampler.py",
         "structural_quality.py","prediction_contract.py","evaluate_complex_metrics.py",
         "model_egnn_pruning.py","egnn_layers.py","sequence_identity.py","repo_io.py","paired_statistics.py","residue_tables.py",
         # subgraph_to_qubo.py re-exports these; the QUBO builders themselves live here.
         "atomistic_structure.py","qubo_types.py","rotamer_library.py","coarse_qubo.py","coarse_qubo_rotamers.py","ising.py",
         "allatom_openmm_forces.py","allatom_geometry.py","allatom_relaxation.py","allatom_qubo.py",
         "physical_quality.py","device_errors.py",
         # batch_benchmark_hard_set.py dispatches; _recovery_benchmark_main lives in these.
         "benchmark_common.py","hard_set_evaluation.py","hard_set_target_eval.py","research_ablation.py","ablation_case_runner.py","calibration_fit.py",
         "benchmark_statistics.py","structure_benchmarks.py","structure_recovery_benchmark.py",
         # qaoa_interface_sampler.py / evaluate_complex_metrics.py re-export these.
         "qaoa_cli.py","qaoa_results.py","qaoa_robust_optimization.py","qaoa_optimization.py","qaoa_classical_baselines.py","qaoa_sampling.py","complex_atoms.py","complex_trajectory_metrics.py","side_chain_metrics.py")},
        checkpoint_sha256=_ablation_digest(args.checkpoint) if args.pruning=='egnn' else None,
        pdb_allowlist_sha256=(
            _ablation_digest(args.pdb_allowlist_file) if args.pdb_allowlist_file else None),
        resolved_target_filter=requested_pdb)
    with FileLock(str(out/".lock"),timeout=0), contextlib.ExitStack() as preparation_stack:
        stamp=out/"run_manifest.json"
        if stamp.exists() and json.loads(stamp.read_text()) != provenance:
            raise ValueError("Protocol changed; use a new output directory")
        _ablation_atomic_json(stamp,provenance)
        save_stream_map(out/"seed_streams.json", args.master_seed, streams)
        cache=out/"training_sequences.json"
        cached=json.loads(cache.read_text()) if cache.exists() else None
        if cached is not None and cached.get("schema")==2:
            sequence_inventory=cached
        else:
            # schema 2: training complexes whose partner roles are not
            # annotation-anchored (e.g. train_rcsb) contribute every chain to
            # BOTH role pools, so a target nanobody is compared with a training
            # nanobody stored in the "antigen" slot under the VHH threshold.
            sequence_inventory={"schema": 2, "vhh": {}, "antigen": {}}
            for row in tqdm(training,desc="Training sequence inventory"):
                path=_manifest_graph_path(args.dataset, row.get("path"))
                if _ablation_digest(path)!=row["sha256"]:
                    raise ValueError(f"Training graph hash mismatch {path}")
                data=load_graph(path)
                vhh_side=list(getattr(data,"vhh_sequences",[]))
                antigen_side=list(getattr(data,"antigen_sequences",[]))
                if not partner_roles_anchored(getattr(data,"subset_source","")):
                    vhh_side=antigen_side=vhh_side+antigen_side
                for seq in vhh_side:
                    sequence_inventory["vhh"].setdefault(seq,[]).append(row["pdb_id"])
                for seq in antigen_side:
                    sequence_inventory["antigen"].setdefault(seq,[]).append(row["pdb_id"])
            _ablation_atomic_json(cache,sequence_inventory)
        train_pdb={r["pdb_id"].lower() for r in training}
        train_cdr=sorted({r["cdr3_seq"] for r in training if r["cdr3_seq"]})
        train_clusters=set()
        if cluster_map is not None:
            missing=[p for p in sorted(train_pdb) if p not in cluster_map]
            if missing:
                raise ValueError(f"Cluster map missing training PDBs, e.g. {missing[:10]}")
            train_clusters={cluster_map[p] for p in train_pdb}
        selected=[]; decisions=[]; selected_vhh=[]; selected_antigen=[]; selected_cdr=[]; selected_clusters=set(); seen=set()
        preparation_futures=_prefetch_preparations(candidates,args,out,homology,
            frozen_target_metadata,preparation_devices,preparation_stack,
            excluded_pdb,train_pdb,cluster_map,train_clusters)
        _ablation_atomic_json(out/"preparation_execution.json",dict(
            requested_workers=args.preparation_workers,worker_gpu_assignment=preparation_devices,
            submitted_targets=list(preparation_futures),selection_order="original frozen candidate order",
            scientific_device="EGNN ranking remains on CPU; Amber checks use declared OpenMM platform"))
        for pdb in frozen_identity_missing:
            decisions.append(dict(
                pdb_id=pdb,status="excluded",
                reason="Frozen graph identity absent or mismatched in current test_snac_hard manifest",
                development_exposed=pdb in dev_exposed_pdb,
                independence_status="frozen_graph_identity_mismatch",
            ))
        for row in tqdm(candidates,desc="Real complex eligibility"):
            if args.targets and len(selected)>=args.targets: break
            pdb=row["pdb_id"].lower()
            if pdb in seen: continue
            seen.add(pdb)
            if pdb in excluded_pdb:
                decisions.append(dict(pdb_id=pdb,status="excluded",
                    reason=f"explicitly excluded from the {args.queue_role} queue (--exclude-pdb/--exclude-pdb-file)",
                    development_exposed=pdb in dev_exposed_pdb,independence_status="excluded_pdb_overlap_explicit"))
                _ablation_atomic_json(out/"eligibility.json",decisions)
                continue
            work=out/"prepared"/pdb;work.mkdir(parents=True,exist_ok=True)
            chain_identity_audit=[];max_cdr_h3_loop_identity=None
            independence_status=("development_training_only" if args.candidate_split == "train" else
                                 "sequence_and_family_structure_isolated" if cluster_map is not None
                                 else "sequence_isolated_family_structure_unconfirmed")
            development_exposed=args.candidate_split == "train" or pdb in dev_exposed_pdb
            try:
                if pdb in train_pdb: raise ValueError("Training PDB overlap")
                family_cluster=None
                if cluster_map is not None:
                    if pdb not in cluster_map:
                        independence_status="excluded_missing_family_cluster"
                        raise ValueError(f"Cluster map missing candidate PDB {pdb}")
                    family_cluster=cluster_map[pdb]
                    if family_cluster in train_clusters or family_cluster in selected_clusters:
                        independence_status="excluded_family_cluster_overlap"
                        raise ValueError(f"Family/structure cluster overlap: {family_cluster}")
                path=_manifest_graph_path(args.dataset, row.get("path"))
                if _ablation_digest(path)!=row["sha256"]: raise ValueError("Test graph hash mismatch")
                graph=load_graph(path)
                frozen_pool=(
                    set(frozen_target_metadata.get(pdb,{}).get("eligibility_compatible_residues",[]))
                    if args.pdb_allowlist_file and not args.prepare_only else None
                )
                prepared=(preparation_futures[pdb].result() if pdb in preparation_futures else
                    _prepare_candidate_on_device(row,args,work,homology,frozen_pool,args.gpu_devices[0]))
                _raise_preparation_error(prepared["prepare_error"])
                config=prepared["config"];raw=Path(prepared["raw"])
                chain_identity_audit=[]
                max_vhh_full_chain_identity=0.0
                max_antigen_full_chain_identity=0.0
                for chain_id,seq in zip(graph.chain_ids,graph.chain_sequences):
                    role="vhh" if dict(zip(graph.chain_ids,graph.chain_groups)).get(chain_id)==0 else "antigen"
                    if role=="vhh":
                        pool=list(sequence_inventory["vhh"])+selected_vhh
                        threshold=args.vhh_identity_threshold
                        coverage_gate=0.0
                    else:
                        pool=list(sequence_inventory["antigen"])+selected_antigen
                        threshold=args.antigen_identity_threshold
                        coverage_gate=args.antigen_min_length_coverage
                    best=dict(identity=0.,coverage=0.,length_gated=False)
                    for other in pool:
                        detail=identity_detail(seq,other,coverage_gate)
                        if detail["identity"]>best["identity"]:
                            best=detail
                    chain_identity_audit.append(dict(
                        chain_id=chain_id,role=role,length=len(seq),
                        identity_region="full_chain",best_full_chain_identity=best["identity"],best_coverage=best["coverage"],
                        threshold=float(threshold),min_length_coverage=float(coverage_gate)))
                    if role=="vhh":
                        max_vhh_full_chain_identity=max(max_vhh_full_chain_identity,best["identity"])
                    else:
                        max_antigen_full_chain_identity=max(max_antigen_full_chain_identity,best["identity"])

                max_cdr_h3_loop_identity=max(
                    (identity_detail(graph.cdr3_seq,c,0.0)["identity"] for c in (train_cdr+selected_cdr)),
                    default=0.0,
                )
                if max_vhh_full_chain_identity>=args.vhh_identity_threshold:
                    independence_status="excluded_high_vhh_full_chain_identity"
                    raise ValueError(
                        f"VHH full-chain identity {max_vhh_full_chain_identity:.3f} >= {args.vhh_identity_threshold:.2f}"
                    )
                if max_cdr_h3_loop_identity>=args.cdr_h3_identity_threshold:
                    independence_status="excluded_high_cdr_h3_loop_identity"
                    raise ValueError(
                        f"CDR-H3 loop identity {max_cdr_h3_loop_identity:.3f} >= {args.cdr_h3_identity_threshold:.2f}"
                    )
                if max_antigen_full_chain_identity>=args.antigen_identity_threshold:
                    independence_status="excluded_high_antigen_full_chain_identity"
                    raise ValueError(
                        f"Antigen full-chain identity {max_antigen_full_chain_identity:.3f} >= {args.antigen_identity_threshold:.2f} "
                        f"with minimum length coverage {args.antigen_min_length_coverage:.2f}"
                    )
                _raise_preparation_error(prepared["physical_error"])
                config.update(target=pdb,native_structure=str(work/"native.cif"),
                    candidate_relax_iterations=args.candidate_relax_iterations,
                    protocol="validation_control",graph_sha256=row["sha256"],
                    graph_path=row["path"].replace("\\","/"),source_id=graph.source_id,
                    raw_sha256=_ablation_digest(raw),native_sha256=_ablation_digest(work/"native.cif"),
                    development_exposed=development_exposed,chain_identity_audit=chain_identity_audit,
                    max_cdr_h3_loop_identity=max_cdr_h3_loop_identity,max_vhh_full_chain_identity=max_vhh_full_chain_identity,
                    max_antigen_full_chain_identity=max_antigen_full_chain_identity,homology_isolation=homology,
                    family_structure_cluster=family_cluster,
                    frozen_compatible_residue_pool=(
                        sorted(frozen_pool) if frozen_pool is not None else None
                    ),
                    cluster_map_sha256=(_ablation_digest(args.cluster_map) if args.cluster_map else None),
                    solvent_model=args.solvent_model,
                    rotamer_model=dict(
                        mode=args.rotamer_mode,
                        library_path=(str(args.rotamer_library) if args.rotamer_mode=="dunbrack2010" and args.rotamer_library is not None else None),
                        **rotamer_source_metadata(args.rotamer_mode,args.rotamer_library),
                        probability_floor=float(args.rotamer_probability_floor),
                        sigma_offsets=[float(v) for v in args.rotamer_sigma_offsets],
                    ),
                    independence_status=independence_status,
                    independence=(
                        ("Training-set developmental recovery; expected training overlap; no independent validation claim. "
                         if args.candidate_split == "train" else "PDB-disjoint and below layered homology thresholds. ") +
                        f"{independence_status}: "
                        f"VHH full-chain<{args.vhh_identity_threshold:.2f}, CDR-H3 loop<{args.cdr_h3_identity_threshold:.2f}, "
                        f"antigen full-chain<{args.antigen_identity_threshold:.2f} with coverage>={args.antigen_min_length_coverage:.2f}; "
                        f"observed max VHH full-chain={max_vhh_full_chain_identity:.4f}, CDR-H3 loop={max_cdr_h3_loop_identity:.4f}, "
                        f"antigen full-chain={max_antigen_full_chain_identity:.4f}; "
                        f"family/structure cluster={family_cluster}; cluster-map checked={cluster_map is not None}; "
                        f"development_exposed={development_exposed}.") )
                _ablation_atomic_json(work/"recovery_manifest.json",config)
                selected.append(config)
                if family_cluster is not None:
                    selected_clusters.add(family_cluster)
                selected_vhh.extend(getattr(graph,"vhh_sequences",[]))
                selected_antigen.extend(getattr(graph,"antigen_sequences",[]))
                if getattr(graph,"cdr3_seq",""):
                    selected_cdr.append(graph.cdr3_seq)
                decisions.append(dict(pdb_id=pdb,status="selected",reason="",
                    development_exposed=development_exposed,independence_status=independence_status,
                    max_vhh_full_chain_identity=max_vhh_full_chain_identity,max_antigen_full_chain_identity=max_antigen_full_chain_identity,
                    max_cdr_h3_loop_identity=max_cdr_h3_loop_identity,homology_isolation=homology,
                    chain_identity_audit=chain_identity_audit))
            except Exception as exc:
                raise_if_resource_error(exc, stage_hint="structural eligibility",
                                        record_path=out/"device_resource_failure.json")
                decisions.append(dict(pdb_id=pdb,status="excluded",reason=str(exc),
                    failure_category=getattr(exc,"category","eligibility_or_execution"),
                    physical_quality_audit=getattr(exc,"audit",None),
                    development_exposed=development_exposed,independence_status=independence_status,
                    chain_identity_audit=chain_identity_audit,max_cdr_h3_loop_identity=max_cdr_h3_loop_identity))
            _ablation_atomic_json(out/"eligibility.json",decisions)
        # Finish/cancel preparation before starting recovery: the two phases
        # share the same GPU concurrency budget and must not overlap pools.
        preparation_stack.close()
        _verify_preparation_resources(preparation_futures,out)
        _ablation_atomic_json(out/"selected_targets.json",selected)
        if not selected:
            raise ValueError('No eligible targets; inspect eligibility.json')
        # Final independent-set audit: selection-time pools cover sequence and
        # family thresholds, but this catches duplicate source structures that
        # carry different PDB labels or manifests.
        duplicate_keys = {}
        for case in selected:
            for key_name in ("source_id", "native_sha256", "graph_sha256"):
                value = case.get(key_name)
                if value:
                    duplicate_keys.setdefault((key_name, value), []).append(case["target"])
        duplicate_groups = [targets for targets in duplicate_keys.values() if len(targets) > 1]
        if duplicate_groups:
            raise ValueError(f"External validation set contains duplicate structures: {duplicate_groups}")
        _ablation_atomic_json(out/"selection_audit.json", {
            "selected_targets": [case["target"] for case in selected],
            "internal_deduplication": "pdb_id, source_id, graph_sha256, native_sha256, layered sequence/family thresholds",
            "duplicate_groups": [],
        })
        return _execute_structural_pilot(
            selected=selected, args=args, out=out, streams=streams,
            worker_devices=worker_devices, candidates=candidates,
            decisions=decisions, excluded_pdb=excluded_pdb,
            formal_frozen_execution=formal_frozen_execution,
            frozen_target_ids=frozen_target_ids,
        )


if __name__=="__main__":
    raise SystemExit(main())
