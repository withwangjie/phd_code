"""Build audited PyG residue graphs and a deterministic CDR-H3-disjoint split.

Run with the project's .venv Python. All processing is CPU-only.
Dependencies: see requirements.txt.
"""
from __future__ import annotations
from nanoqc.common.device_errors import raise_if_resource_error
import argparse
import collections
import csv
import functools
import hashlib
import itertools
import json
import math
import pathlib
import random
import re
import sys
import threading
import time
import traceback

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.data.build_final_pyg_dataset", sys.modules[__name__])

import gemmi
import numpy as np
import parasail
import psutil
import torch
import torch_geometric
from scipy.spatial import cKDTree
from torch_geometric.data import Data, Batch
import nanoqc.data.audit_all_datasets as audit
from nanoqc.data import graph_build_parallel
from nanoqc.common.repo_io import sha256_file as sha256, REPO_ROOT
from nanoqc.data.safe_graph_load import load_graph
from nanoqc.data.sequence_identity import (
    SUBDOMAIN_CONTAINMENT_THRESHOLD,
    length_coverage,
    nw_identity,
    partner_orientations,
    partner_roles_anchored,
    subdomain_containment_identity,
)

# Names from the split-out modules that this module or its callers use.
from nanoqc.data.complex_extraction import (  # noqa: E402,F401
    AA,
    AA_INDEX,
    ANTIGEN_CHAIN_CONTACT_ANGSTROM,
    cdr,
    _peptide_bonded,
    build_atoms,
    verify_audited_source,
    extract,
    _ca_cb_coordinates,
    select_contacting_partner_chains,
)

BASE = REPO_ROOT  # standalone-run defaults (data/, outputs) are relative to the checkout root
SEED = 4050350448
VHH_IDENTITY_THRESHOLD = 0.80
CDR_H3_IDENTITY_THRESHOLD = 0.50
ANTIGEN_IDENTITY_THRESHOLD = 0.30
ANTIGEN_MIN_LENGTH_COVERAGE = 0.70
INTERFACE_LABEL_CUTOFF_ANGSTROM = 4.5
INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM = (3.5, 5.0)
INTRA_CHAIN_CA_CUTOFF_ANGSTROM = 8.0
CROSS_PARTNER_KNN_K = 3
MIN_INTERFACE_RESIDUES = 15
# Deterministic admission budget.  Do not derive graph eligibility from the
# machine's momentary free RAM: that made the dataset depend on build host
# load.  Override explicitly in code/config when a different contract is
# intended, and record the value in each graph's provenance.
GRAPH_MEMORY_BUDGET_BYTES = 4 * 1024**3
# 1.7: phi/psi are defined only across real peptide bonds (NaN at chain breaks).
# 1.8: raw assembly sources keep only partner chains in contact with the VHH paratope.
# 1.9: formal sources are source-verified VHH complexes (SNAC primary, SAbDab
#      auxiliary), with deterministic cross-source PDB precedence.
# 1.10: every graph-consumed raw structure is SHA-256-bound at audit time and
#       reverified immediately before graph construction.
# 1.11: primary interface labels/admission use 4.5 A heavy-atom contacts;
#       3.5/5.0 A sensitivity labels are materialized without changing edges.
VERSION = '1.11'
FORMAL_SOURCE_PRIORITY = audit.FORMAL_SOURCE_PRIORITY
FORMAL_TRAIN_SOURCES = tuple(source for source in FORMAL_SOURCE_PRIORITY
                             if source in audit.FORMAL_VHH_SUBSETS)
SOURCE_ROLE = {'snac_db': 'primary', 'sabdab_vhh': 'auxiliary', 'train_rcsb': 'audit_only'}
PROCESS = psutil.Process()
PEAK_RSS = 0
MEMORY_LOCK = threading.Lock()
RESUME = False

def memory_sample():
    global PEAK_RSS
    with MEMORY_LOCK:
        PEAK_RSS=max(PEAK_RSS, PROCESS.memory_info().rss)


from nanoqc.data.pyg_graph_construction import (  # noqa: E402,F401
    write_csv,
    cdr_h3_loop_identity,
    cdr_h3_loop_seqsim,
    max_pair_cdr_h3_loop_identity,
    _global_identity_cached,
    global_identity,
    side_identity,
    audit_reasons,
    deduplicate_cross_source_pdb,
    load_inputs,
    cluster_long,
    make_graph,
    _require,
    validate_graph,
    exclusion,
    db55_reserved_pdb_ids,
    layered_graph_homology,
    homology_violated,
    delivery_report,
)

def save_graph(row, split, output, pair=None, cluster_id='', family_structure_cluster=''):
    try:
        if pair is None:
            verify_audited_source(row)
        else:
            verify_audited_source(pair['receptor_row'])
            verify_audited_source(pair['ligand_row'])
        name=f'{row["subset"]}__{row["pdb_id"].upper()}__{hashlib.sha256(row["id"].encode()).hexdigest()[:16]}.pt'
        path=output/'graphs'/split/name
        existing=path.exists()
        if RESUME and existing:
            g=load_graph(path);validate_graph(g)
            if g.source_id!=row['id'] or g.split!=split or g.graph_version!=VERSION:
                raise ValueError('Resume metadata mismatch')
            if getattr(g,'family_structure_cluster','') != str(family_structure_cluster or ''):
                raise ValueError('Resume family/structure cluster metadata mismatch')
            if not hasattr(g,'residue_identity_resolutions'):
                g.residue_identity_resolutions='[]'
                torch.save(g,path)
        else:
            g=make_graph(row,split,pair,family_structure_cluster=family_structure_cluster)
            torch.save(g,path)
        # Read-back validation ensures these are actual loadable PyG Data objects.
        loaded=load_graph(path);validate_graph(loaded)
        if not torch.equal(loaded.pos,g.pos) or not torch.equal(loaded.edge_index,g.edge_index):raise ValueError('serialization mismatch')
        record=dict(split=split,path=str(path.relative_to(output)),source_id=row['id'],pdb_id=g.pdb_id,subset_source=row['subset'],nodes=g.num_nodes,
            directed_edges=g.num_edges,undirected_edges=g.num_edges//2,density=g.num_edges/(g.num_nodes*(g.num_nodes-1)),bytes=path.stat().st_size,
            cdr3_seq=g.cdr3_seq,cdr3_len=g.cdr3_len,num_interface_residues=g.num_interface_residues,
            cluster_id=cluster_id,family_structure_cluster=getattr(g,'family_structure_cluster',''),
            source_structure_sha256=getattr(g,'source_structure_sha256',''),
            sha256=sha256(path),identity_resolution_notes=getattr(g,'residue_identity_resolutions','[]'))
        return record,None
    except Exception as exc:
        # Only remove an incomplete file created by this call, inside the output tree.
        if 'path' in locals() and not locals().get('existing',False) and path.exists() and output.resolve() in path.resolve().parents:path.unlink()
        raise_if_resource_error(exc, stage_hint="graph building",
                                record_path=output/"device_resource_failure.json")
        return None,dict(split=split,source_id=row['id'],pdb_id=row.get('pdb_id',''),reason=type(exc).__name__,detail=str(exc))

def main():
    global RESUME, PEAK_RSS, VHH_IDENTITY_THRESHOLD, CDR_H3_IDENTITY_THRESHOLD
    global ANTIGEN_IDENTITY_THRESHOLD, ANTIGEN_MIN_LENGTH_COVERAGE
    global INTERFACE_LABEL_CUTOFF_ANGSTROM, INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM, INTRA_CHAIN_CA_CUTOFF_ANGSTROM
    global CROSS_PARTNER_KNN_K, MIN_INTERFACE_RESIDUES
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=pathlib.Path,default=BASE/'dataset_clean_500');parser.add_argument('--workers',type=int,default=2);parser.add_argument('--target-hard',type=int,default=500);parser.add_argument('--no-cap',action='store_true',help='Process every qualifying, deduplicated, isolated CDR-H3 cluster instead of capping at --target-hard.');parser.add_argument('--partition-seed',type=int,default=None,help='Override the module SEED for cluster shuffle order (e.g. an independently-derived partition stream); defaults to SEED when omitted.');parser.add_argument('--audit-dir',type=pathlib.Path,default=BASE);parser.add_argument('--data-root',type=pathlib.Path,default=BASE/'data');parser.add_argument('--vhh-identity-threshold',type=float,default=VHH_IDENTITY_THRESHOLD);parser.add_argument('--cdr-h3-identity-threshold',type=float,default=CDR_H3_IDENTITY_THRESHOLD);parser.add_argument('--antigen-identity-threshold',type=float,default=ANTIGEN_IDENTITY_THRESHOLD);parser.add_argument('--antigen-min-length-coverage',type=float,default=ANTIGEN_MIN_LENGTH_COVERAGE);parser.add_argument('--interface-label-cutoff',type=float,default=INTERFACE_LABEL_CUTOFF_ANGSTROM);parser.add_argument('--interface-sensitivity-cutoffs',type=float,nargs='+',default=list(INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM));parser.add_argument('--intra-chain-ca-cutoff',type=float,default=INTRA_CHAIN_CA_CUTOFF_ANGSTROM);parser.add_argument('--cross-partner-knn-k',type=int,default=CROSS_PARTNER_KNN_K);parser.add_argument('--min-interface-residues',type=int,default=MIN_INTERFACE_RESIDUES);parser.add_argument('--cluster-map',type=pathlib.Path,default=None,help='PDB->family/structure cluster JSON. Formal runs require it; standalone/debug runs may omit it only if they accept non-formal output.');parser.add_argument('--include-db55-auxiliary',action='store_true',help='Build the optional DB5.5 auxiliary graph set; when enabled the exact 248-pair contract remains mandatory.');parser.add_argument('--resume',action='store_true');args=parser.parse_args();RESUME=args.resume
    if any(not 0.0 < value <= 1.0 for value in (
        args.vhh_identity_threshold,args.cdr_h3_identity_threshold,
        args.antigen_identity_threshold,args.antigen_min_length_coverage)):
        parser.error('homology thresholds/coverage must lie in (0,1]')

    if not (math.isfinite(args.interface_label_cutoff) and args.interface_label_cutoff > 0): parser.error('--interface-label-cutoff must be positive finite')
    if (not args.interface_sensitivity_cutoffs
            or any((not math.isfinite(v)) or v<=0 for v in args.interface_sensitivity_cutoffs)
            or list(args.interface_sensitivity_cutoffs)!=sorted(set(args.interface_sensitivity_cutoffs))):
        parser.error('--interface-sensitivity-cutoffs must be unique positive finite values in ascending order')
    if not (min(args.interface_sensitivity_cutoffs) < args.interface_label_cutoff < max(args.interface_sensitivity_cutoffs)):
        parser.error('primary --interface-label-cutoff must lie inside the sensitivity cutoff range')
    if not (math.isfinite(args.intra_chain_ca_cutoff) and args.intra_chain_ca_cutoff > 0): parser.error('--intra-chain-ca-cutoff must be positive finite')
    if args.cross_partner_knn_k < 1: parser.error('--cross-partner-knn-k must be >=1')
    if args.min_interface_residues < 1: parser.error('--min-interface-residues must be >=1')
    VHH_IDENTITY_THRESHOLD=float(args.vhh_identity_threshold)
    CDR_H3_IDENTITY_THRESHOLD=float(args.cdr_h3_identity_threshold)
    ANTIGEN_IDENTITY_THRESHOLD=float(args.antigen_identity_threshold)
    ANTIGEN_MIN_LENGTH_COVERAGE=float(args.antigen_min_length_coverage)
    INTERFACE_LABEL_CUTOFF_ANGSTROM=float(args.interface_label_cutoff)
    INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM=tuple(float(v) for v in args.interface_sensitivity_cutoffs)
    INTRA_CHAIN_CA_CUTOFF_ANGSTROM=float(args.intra_chain_ca_cutoff)
    CROSS_PARTNER_KNN_K=int(args.cross_partner_knn_k)
    MIN_INTERFACE_RESIDUES=int(args.min_interface_residues)
    if not args.no_cap and not 300<=args.target_hard<=500:parser.error('--target-hard must be between 300 and 500 (or pass --no-cap to remove the cap entirely)')
    output=args.out.resolve();output.mkdir(parents=True,exist_ok=True)
    cluster_map=None
    cluster_map_sha256=None
    if args.cluster_map is not None:
        cluster_map_sha256=sha256(args.cluster_map)
        raw_clusters=json.loads(args.cluster_map.read_text(encoding='utf-8'))
        if not isinstance(raw_clusters,dict) or not raw_clusters:
            raise ValueError('--cluster-map must contain a nonempty JSON object')
        cluster_map={str(k).lower():str(v) for k,v in raw_clusters.items()}
        if any(not key or not value for key,value in cluster_map.items()):
            raise ValueError('--cluster-map contains empty PDB or cluster identifiers')
    expected_protocol=dict(vhh_identity_threshold=VHH_IDENTITY_THRESHOLD,
        cdr_h3_identity_threshold=CDR_H3_IDENTITY_THRESHOLD,
        antigen_identity_threshold=ANTIGEN_IDENTITY_THRESHOLD,
        antigen_min_length_coverage=ANTIGEN_MIN_LENGTH_COVERAGE,
        interface_label_cutoff_angstrom=INTERFACE_LABEL_CUTOFF_ANGSTROM,
        interface_sensitivity_cutoffs_angstrom=list(INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM),
        intra_chain_ca_cutoff_angstrom=INTRA_CHAIN_CA_CUTOFF_ANGSTROM,
        cross_partner_knn_k=CROSS_PARTNER_KNN_K,
        min_interface_residues=MIN_INTERFACE_RESIDUES,graph_version=VERSION)
    # Everything a resumed build must share with the interrupted/failed one.
    # Written to run_summary.json up front (see below), so a build that failed
    # part-way can still be resumed instead of always looking "different".
    resume_identity=dict(no_cap=bool(args.no_cap),target_hard=(None if args.no_cap else args.target_hard),
        include_db55_auxiliary=bool(args.include_db55_auxiliary),
        graph_protocol=expected_protocol,family_cluster_map_sha256=cluster_map_sha256,
        partition_seed=(args.partition_seed if args.partition_seed is not None else SEED))
    if RESUME:
        prior=json.loads((output/'run_summary.json').read_text(encoding='utf-8'))
        prior_identity=prior.get('resume_identity')
        if prior_identity is not None:
            if prior_identity!=json.loads(json.dumps(resume_identity)):
                raise ValueError(
                    f'Resume identity differs (target/protocol/cluster map): prior={prior_identity}, '
                    f'current={resume_identity}; choose a fresh output directory')
        else:
            # Legacy summaries (written only by completed builds).
            if prior.get('no_cap',False)!=args.no_cap or (not args.no_cap and prior.get('target_hard')!=args.target_hard):
                raise ValueError('Resume target differs or is unknown; choose a fresh output directory')
            if prior.get('graph_protocol')!=expected_protocol:
                raise ValueError('Resume graph protocol differs; choose a fresh output directory')
            prior_cluster_sha=(prior.get('validation',{}) or {}).get('family_cluster_map_sha256')
            if prior_cluster_sha != cluster_map_sha256:
                raise ValueError(
                    f'Resume family/structure cluster map differs: prior={prior_cluster_sha}, '
                    f'current={cluster_map_sha256}; choose a fresh output directory'
                )
    if any((output/'graphs').rglob('*.pt')) and not RESUME:raise FileExistsError('Output already contains graphs; choose a fresh --out directory or explicit --resume')
    for split in ['train','test_db55','test_snac_hard']:(output/'graphs'/split).mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);start=time.time();manifest=[];exclusions=[];failures=[];summary={};complete=False;previous_elapsed=0
    summary['resume_identity']=resume_identity
    try:
        rows,pairs,input_hashes=load_inputs(args.audit_dir);audit.load_annotations(args.data_root)
        if RESUME:
            previous=json.loads((output/'run_summary.json').read_text(encoding='utf-8'))
            if 'input_sha256' in previous:
                if previous['input_sha256']!=input_hashes:raise ValueError('Resume audit input hashes differ')
            elif any((output/'graphs').rglob('*.pt')):
                # A build that failed before recording its inputs cannot have
                # produced graphs; if graphs exist their provenance is unknown.
                raise ValueError('Resume summary lacks audit input hashes but graphs exist; choose a fresh output directory')
            previous_elapsed=previous.get('elapsed_seconds',0)
            PEAK_RSS=max(PEAK_RSS,previous.get('sampled_peak_rss_bytes',0))
        partition_seed=args.partition_seed if args.partition_seed is not None else SEED
        summary.update(seed=partition_seed,no_cap=args.no_cap,target_hard=(None if args.no_cap else args.target_hard),
            include_db55_auxiliary=bool(args.include_db55_auxiliary),
            homology_isolation=dict(vhh_full_chain_identity=VHH_IDENTITY_THRESHOLD,
                cdr_h3_identity=CDR_H3_IDENTITY_THRESHOLD,antigen_identity=ANTIGEN_IDENTITY_THRESHOLD,
                antigen_min_length_coverage=ANTIGEN_MIN_LENGTH_COVERAGE),
            identity_scope='SNAC primary + SAbDab auxiliary formal VHH data use layered VHH/CDR-H3/antigen plus frozen family/structure-cluster isolation',
            data_source_policy=dict(primary='snac_db',auxiliary=['sabdab_vhh'],audit_only=['train_rcsb'],
                cross_source_priority=list(FORMAL_SOURCE_PRIORITY)),
            graph_protocol=dict(vhh_identity_threshold=VHH_IDENTITY_THRESHOLD,
                cdr_h3_identity_threshold=CDR_H3_IDENTITY_THRESHOLD,
                antigen_identity_threshold=ANTIGEN_IDENTITY_THRESHOLD,
                antigen_min_length_coverage=ANTIGEN_MIN_LENGTH_COVERAGE,interface_label_cutoff_angstrom=INTERFACE_LABEL_CUTOFF_ANGSTROM,interface_sensitivity_cutoffs_angstrom=list(INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM),intra_chain_ca_cutoff_angstrom=INTRA_CHAIN_CA_CUTOFF_ANGSTROM,cross_partner_knn_k=CROSS_PARTNER_KNN_K,min_interface_residues=MIN_INTERFACE_RESIDUES,graph_version=VERSION),input_sha256=input_hashes,script_sha256=sha256(pathlib.Path(__file__)),admission={})
        formal_rows,cross_source_dropped=deduplicate_cross_source_pdb(rows)
        for row,preferred in cross_source_dropped:
            exclusions.append(exclusion(row,[f'cross_source_duplicate_prefer_{preferred}']))
        lookup={r['path']:r for r in rows if r['subset']=='test_db55'};eligible=[]
        for source in FORMAL_SOURCE_PRIORITY:
            original=[r for r in rows if r['subset']==source]
            subset=[r for r in formal_rows if r['subset']==source]
            good=[]
            if source not in FORMAL_TRAIN_SOURCES:
                for row in subset:
                    exclusions.append(exclusion(row,['formal_source_disabled_unverified_vhh']))
            else:
                for row in subset:
                    reasons=audit_reasons(row)
                    if reasons:exclusions.append(exclusion(row,reasons))
                    else:good.append(row)
                eligible.extend(good)
            summary['admission'][source]=dict(
                input=len(original),after_cross_source_dedup=len(subset),eligible=len(good),
                role=SOURCE_ROLE[source])
        bound=[]
        dbids=set()
        if args.include_db55_auxiliary:
            for p in pairs:
                source=dict(id='DB55_BOUND::'+p['id'],pdb_id=p['id'].upper(),subset='test_db55',max_contact_residues=p.get('contact_residues',0))
                if not p['valid'] or p.get('interface_status')!='pass' or any(not lookup[p[k]]['valid'] or lookup[p[k]]['missing_residues'] for k in ['receptor','ligand']):
                    exclusions.append(exclusion(source,['db55_bound_quality']));continue
                q=dict(p,receptor_row=lookup[p['receptor']],ligand_row=lookup[p['ligand']]);bound.append((source,q))
            if len(bound)!=248:
                raise ValueError(f'Expected 248 eligible DB5.5 pairs when auxiliary benchmark is enabled, found {len(bound)}')
            print('Building optional 248-pair DB5.5 auxiliary graph set',flush=True)
            for row,p in bound:
                record,error=save_graph(row,'test_db55',output,pair=p)
                if record:manifest.append(record)
                if error:failures.append(error)
            dbids=db55_reserved_pdb_ids(pairs)
        pool=[]
        for r in eligible:
            if r['pdb_id'].upper() in dbids:exclusions.append(exclusion(r,['pdb_overlap_db55']))
            else:pool.append(r)
        long=[r for r in pool if r['subset']=='snac_db' and len(cdr(r))>=16]
        clusters=cluster_long(long);order=list(range(len(clusters)));random.Random(partition_seed).shuffle(order)
        summary.update(long_eligible=len(long),unique_long_cdr=len({cdr(r) for r in long}),clusters=len(clusters))
        print(f'Hard pool: {len(long)} structures / {len(clusters)} CDR-H3 loop identity clusters',flush=True)
        chosen=[];used_ids=set()
        # Without a cap every cluster is scanned, so clusters build in parallel:
        # candidate k is submitted only after candidates 0..k-1 of that cluster
        # failed, and results are replayed in cluster order (A35).
        attempts={index:[] for index in order} if args.no_cap else None
        if args.no_cap:
            pending={index:0 for index in order if clusters[index]['candidates']}
            with graph_build_parallel.pool(args.workers,annotations=True) as executor:
                while pending:
                    submitted=[]
                    for index in [i for i in order if i in pending]:
                        cl=clusters[index];row=cl['candidates'][pending[index]]
                        pdb_key=str(row['pdb_id']).lower()
                        if cluster_map is None or pdb_key not in cluster_map:
                            raise ValueError(f'Formal hard-test graph requires family/structure cluster for {pdb_key}')
                        submitted.append((index,row,executor.submit(graph_build_parallel.save_graph_task,
                            (row,'test_snac_hard',output),
                            dict(cluster_id=cl['cluster_id'],family_structure_cluster=cluster_map[pdb_key]))))
                    for index,row,future in submitted:
                        record,error,worker_peak=future.result();PEAK_RSS=max(PEAK_RSS,worker_peak)
                        attempts[index].append((row,record,error))
                        if record or pending[index]+1>=len(clusters[index]['candidates']):del pending[index]
                        else:pending[index]+=1
        for index in (order if not args.no_cap else []):
            cl=clusters[index]
            for row in cl['candidates']:
                pdb_key=str(row['pdb_id']).lower()
                if cluster_map is None or pdb_key not in cluster_map:
                    raise ValueError(f'Formal hard-test graph requires family/structure cluster for {pdb_key}')
                record,error=save_graph(
                    row,'test_snac_hard',output,cluster_id=cl['cluster_id'],
                    family_structure_cluster=cluster_map[pdb_key]
                )
                if error:failures.append(error)
                if record:
                    manifest.append(record);chosen.append(row);used_ids.add(row['id']);break
            if not args.no_cap and len(chosen)>=args.target_hard:break
        for index in (order if args.no_cap else []):
            for row,record,error in attempts[index]:
                if error:failures.append(error)
                if record:
                    manifest.append(record);chosen.append(row);used_ids.add(row['id'])
        if args.no_cap:
            if not chosen:raise ValueError('No valid independent challenge graphs found in the qualifying pool (--no-cap)')
        elif len(chosen)!=args.target_hard:raise ValueError(f'Only {len(chosen)} valid independent challenge graphs; requested {args.target_hard}')

        # Final graph-level hard-set de-redundancy under the SAME layered
        # VHH/CDR-H3/antigen protocol later used for train/test isolation.
        hard_records=[r for r in manifest if r['split']=='test_snac_hard']
        kept_hard_records=[]; kept_hard_indices=[]; removed_hard_ids=set(); kept_hard_clusters=set()
        hard_pair_max=dict(vhh_full_chain_identity=0.0,cdr_h3_loop_identity=0.0,antigen_full_chain_identity=0.0)
        # All pairwise details (row i: hard[i] against each earlier hard[j]) are
        # computed in parallel; the greedy scan below reads the same pairs in
        # the same order as before (A35).
        hard_sequences=[graph_build_parallel.sequences(load_graph(output/r['path']))
                        for r in hard_records]
        with graph_build_parallel.pool(args.workers,reference=hard_sequences) as executor:
            hard_table=list(executor.map(graph_build_parallel.reference_row,range(len(hard_sequences)),chunksize=4))
        for hard_index,record in enumerate(hard_records):
            violation=None
            pdb_key=str(record['pdb_id']).lower()
            family_cluster=None
            if cluster_map is not None:
                if pdb_key not in cluster_map:
                    raise ValueError(f'Cluster map missing hard-test PDB {pdb_key}')
                family_cluster=cluster_map[pdb_key]
                if family_cluster in kept_hard_clusters:
                    violation=('family_cluster',dict(
                        violates_vhh=False,violates_cdr_h3=False,violates_antigen=False,
                        vhh_full_chain_identity=0.0,cdr_h3_loop_identity=0.0,antigen_full_chain_identity=0.0))
            if violation is None:
                for other_record,other_index in zip(kept_hard_records,kept_hard_indices):
                    detail=hard_table[hard_index][other_index]
                    homologous=homology_violated(detail)
                    for key in hard_pair_max:
                        hard_pair_max[key]=max(hard_pair_max[key],float(detail[key]))
                    if homologous:
                        violation=(other_record,detail)
                        break
            if violation is None:
                kept_hard_records.append(record);kept_hard_indices.append(hard_index)
                if family_cluster is not None:
                    kept_hard_clusters.add(family_cluster)
            else:
                other_record,detail=violation
                (output/record['path']).unlink(missing_ok=True)
                removed_hard_ids.add(record['source_id'])
                source=next((row for row in chosen if row['id']==record['source_id']),
                            dict(id=record['source_id'],pdb_id=record['pdb_id'],subset=record['subset_source']))
                reasons=[]
                if other_record=='family_cluster': reasons.append('family_cluster_overlap_snac_hard')
                if detail['violates_vhh']: reasons.append('vhh_full_chain_overlap_snac_hard')
                if detail['violates_cdr_h3']: reasons.append('cdr3_overlap_snac_hard_threshold')
                if detail['violates_antigen']: reasons.append('antigen_full_chain_overlap_snac_hard')
                exclusions.append(exclusion(source,reasons))
        if removed_hard_ids:
            manifest[:]=[r for r in manifest if not (r['split']=='test_snac_hard' and r['source_id'] in removed_hard_ids)]
            chosen=[row for row in chosen if row['id'] not in removed_hard_ids]
            used_ids.difference_update(removed_hard_ids)
        if not chosen:
            raise ValueError('Layered homology filtering removed every SNAC hard target')
        if not args.no_cap and len(chosen)!=args.target_hard:
            raise ValueError(
                f'Layered VHH/CDR-H3/antigen filtering retained {len(chosen)} hard targets, '
                f'below requested {args.target_hard}; use --no-cap or rebuild with a new pre-frozen target count'
            )
        hardseqs=[cdr(r) for r in chosen];hardids={r['pdb_id'].upper() for r in chosen}
        train=[];known_train_cdr={}
        for r in pool:
            if r['id'] in used_ids:continue
            reasons=[]
            if r['pdb_id'].upper() in hardids:reasons.append('pdb_overlap_snac_hard')
            seqs={cdr(r)} if cdr(r) else set()
            if any(cdr_h3_loop_seqsim(s,t)>=CDR_H3_IDENTITY_THRESHOLD for s in seqs for t in hardseqs):reasons.append('cdr3_overlap_snac_hard_threshold')
            if reasons:exclusions.append(exclusion(r,reasons))
            else:train.append(r);known_train_cdr[r['id']]=sorted(seqs)
        print(f'Building {len(train)} train graphs; hard test {len(chosen)}',flush=True)
        for row in train:
            pdb_key=str(row['pdb_id']).lower()
            if cluster_map is None or pdb_key not in cluster_map:
                raise ValueError(f'Formal training graph requires family/structure cluster for {pdb_key}')
        # Spawned processes (not threads) so graph construction is not serialized by the GIL (A35).
        with graph_build_parallel.pool(args.workers,annotations=True) as executor:
            futures=[executor.submit(graph_build_parallel.save_graph_task,(row,'train',output),
                                     dict(family_structure_cluster=cluster_map[str(row['pdb_id']).lower()]))
                     for row in train]
            for i,future in enumerate(futures,1):
                record,error,worker_peak=future.result();PEAK_RSS=max(PEAK_RSS,worker_peak)
                if record:manifest.append(record)
                if error:failures.append(error)
                if i%200==0:print(f'Train {i}/{len(train)}, elapsed {time.time()-start:.0f}s',flush=True)
        hard_records=[r for r in manifest if r['split']=='test_snac_hard']
        hard_sequences=[graph_build_parallel.sequences(load_graph(output/r['path']))
                        for r in hard_records]
        hard_clusters=set()
        if cluster_map is not None:
            for record in hard_records:
                key=str(record['pdb_id']).lower()
                if key not in cluster_map:
                    raise ValueError(f'Cluster map missing hard-test PDB {key}')
                hard_clusters.add(cluster_map[key])
        train_records=[r for r in manifest if r['split']=='train']
        retained_train=[]; removed_train=set()
        # cross_max: every training graph before isolation removal (diagnostic);
        # retained_cross_max: the training graphs actually kept.
        cross_max=dict(vhh_full_chain_identity=0.0,cdr_h3_loop_identity=0.0,antigen_full_chain_identity=0.0)
        retained_cross_max=dict(cross_max)
        # Each training graph against every hard graph, in parallel, details in hard order (A35).
        train_sequences=[graph_build_parallel.sequences(load_graph(output/r['path']))
                         for r in train_records]
        with graph_build_parallel.pool(args.workers,reference=hard_sequences) as executor:
            train_details=list(executor.map(graph_build_parallel.homology_row,train_sequences,chunksize=4))
        for record,details in zip(train_records,train_details):
            violation_details=[]
            pdb_key=str(record['pdb_id']).lower()
            if cluster_map is not None:
                if pdb_key not in cluster_map:
                    raise ValueError(f'Cluster map missing training PDB {pdb_key}')
                if cluster_map[pdb_key] in hard_clusters:
                    violation_details.append(('family_cluster',dict(
                        violates_vhh=False,violates_cdr_h3=False,violates_antigen=False,
                        vhh_full_chain_identity=0.0,cdr_h3_loop_identity=0.0,antigen_full_chain_identity=0.0)))
            for hard_record,detail in zip(hard_records,details):
                homologous=homology_violated(detail)
                for key in cross_max:
                    cross_max[key]=max(cross_max[key],float(detail[key]))
                if homologous:
                    violation_details.append((hard_record,detail))
            if not violation_details:
                for detail in details:
                    for key in retained_cross_max:
                        retained_cross_max[key]=max(retained_cross_max[key],float(detail[key]))
            if violation_details:
                reasons=set()
                for source,detail in violation_details:
                    if source=='family_cluster': reasons.add('family_cluster_overlap_snac_hard')
                    if detail['violates_vhh']: reasons.add('vhh_full_chain_overlap_snac_hard')
                    if detail['violates_cdr_h3']: reasons.add('cdr3_overlap_snac_hard_threshold')
                    if detail['violates_antigen']: reasons.add('antigen_full_chain_overlap_snac_hard')
                source=next((row for row in train if row['id']==record['source_id']),
                            dict(id=record['source_id'],pdb_id=record['pdb_id'],subset=record['subset_source']))
                exclusions.append(exclusion(source,sorted(reasons)))
                (output/record['path']).unlink(missing_ok=True)
                removed_train.add(record['source_id'])
            else:
                retained_train.append(record)
        if removed_train:
            manifest[:]=[r for r in manifest if not (r['split']=='train' and r['source_id'] in removed_train)]
            for source_id in removed_train:
                known_train_cdr.pop(source_id,None)
        train_records=retained_train
        if not train_records:
            raise ValueError('Layered train/test homology isolation removed every training graph')
        _require(not ({r['pdb_id'] for r in train_records}&(dbids|hardids)), "validation failed: not ({r['pdb_id'] for r in train_records}&(dbids|hardids))")
        _require(not (dbids&hardids), 'validation failed: not (dbids&hardids)')
        maxhard=max_pair_cdr_h3_loop_identity(hardseqs)
        _require(maxhard<CDR_H3_IDENTITY_THRESHOLD, 'validation failed: maxhard<CDR_H3_IDENTITY_THRESHOLD')
        maxtrain=max((cdr_h3_loop_seqsim(s,t) for r in train_records for s in known_train_cdr[r['source_id']] for t in hardseqs),default=0)
        _require(maxtrain<CDR_H3_IDENTITY_THRESHOLD, 'validation failed: maxtrain<CDR_H3_IDENTITY_THRESHOLD')
        _require(len(list((output/'graphs').rglob('*.pt')))==len(manifest), "validation failed: len(list((output/'graphs').rglob('*.pt')))==len(manifest)")
        expected_db55_count=248 if args.include_db55_auxiliary else 0
        _require(sum(r['split']=='test_db55' for r in manifest)==expected_db55_count,
                 f'validation failed: expected {expected_db55_count} DB5.5 auxiliary graphs')
        for split in ['train','test_db55','test_snac_hard']:
            sample_rows=[r for r in manifest if r['split']==split][:2]
            if not sample_rows:
                continue
            sample=[load_graph(output/r['path']) for r in sample_rows]
            batched=Batch.from_data_list(sample);_require(batched.num_nodes==sum(g.num_nodes for g in sample),f'PyG batch read-back failed for split {split}')
        summary.update(validation=dict(all_graphs_read_back=True,
            db55_auxiliary_enabled=bool(args.include_db55_auxiliary),
            db55_expected_count=expected_db55_count,pdb_split_overlap=0,
            hard_max_pair_cdr_h3_loop_identity=maxhard,known_train_hard_max_cdr_h3_loop_identity=maxtrain,
            hard_layered_pair_max=hard_pair_max,train_hard_layered_cross_max=cross_max,
            retained_train_hard_layered_cross_max=retained_cross_max,
            layered_train_hard_isolation=True,
            family_cluster_map_used=cluster_map is not None,
            family_cluster_map_sha256=cluster_map_sha256,
            family_cluster_train_hard_overlap=0 if cluster_map is not None else None,
            pyg_batch=True),known_train_cdr=known_train_cdr)
        cluster_output=[dict(cluster_id=cl['cluster_id'],representative=cl['representative'],sequences=cl['sequences'],source_ids=[r['id'] for r in cl['members']],selected=any(r['cluster_id']==cl['cluster_id'] for r in manifest)) for cl in clusters]
        (output/'cdr3_clusters.json').write_text(json.dumps(cluster_output,ensure_ascii=False,indent=2),encoding='utf-8')
        complete=True
    except Exception as exc:
        failures.append(dict(split='pipeline',source_id='',pdb_id='',reason=type(exc).__name__,detail=str(exc)));traceback.print_exc()
    finally:
        summary.update(elapsed_seconds=previous_elapsed+time.time()-start,complete=complete,graphs=len(manifest),sampled_peak_rss_bytes=PEAK_RSS)
        fields=['split','path','source_id','pdb_id','subset_source','nodes','directed_edges','undirected_edges','density','bytes','cdr3_seq','cdr3_len','num_interface_residues','cluster_id','source_structure_sha256','sha256','identity_resolution_notes']
        write_csv(output/'graph_manifest.csv',manifest,fields)
        (output/'graph_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        write_csv(output/'excluded_samples.csv',exclusions,['source_id','pdb_id','subset_source','reasons'])
        write_csv(output/'processing_failures.csv',failures,['split','source_id','pdb_id','reason','detail'])
        (output/'run_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        delivery_report(output,manifest,exclusions,failures,summary,complete)
        print(f'Delivery report: {output / "graph_dataset_delivery_report.md"}; complete={complete}',flush=True)
    return 0 if complete else 1

if __name__=='__main__':
    raise SystemExit(main())
