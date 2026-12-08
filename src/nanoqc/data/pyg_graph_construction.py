"""Graph construction, homology isolation, and validation helpers for build_final_pyg_dataset."""
from __future__ import annotations

import collections
import csv
import functools
import itertools
import json
import math
import pathlib
import re
import time
import gemmi
import numpy as np
import parasail
import torch
import torch_geometric
from scipy.spatial import cKDTree
from torch_geometric.data import Data
import nanoqc.data.audit_all_datasets as audit
from nanoqc.common.repo_io import sha256_file as sha256
from nanoqc.data.complex_extraction import AA, AA_INDEX
from nanoqc.data.sequence_identity import (
    SUBDOMAIN_CONTAINMENT_THRESHOLD,
    length_coverage,
    nw_identity,
    partner_orientations,
    partner_roles_anchored,
    subdomain_containment_identity,
)


def _cfg():
    from nanoqc.data import build_final_pyg_dataset
    return build_final_pyg_dataset


def write_csv(path, records, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(records)

@functools.lru_cache(maxsize=300000)
def cdr_h3_loop_identity(a,b):
    """CDR-H3 LOOP identity (never full-chain): exact matches / alignment length incl. gaps."""
    if a==b:return 1.0
    if not a or not b or length_coverage(a,b) < _cfg().CDR_H3_IDENTITY_THRESHOLD:return 0.0
    return nw_identity(a,b,saturation_message='alignment score saturation')

def cdr_h3_loop_seqsim(a,b):
    """Order-independent CDR-H3 loop identity."""
    return cdr_h3_loop_identity(*sorted((a,b)))


def max_pair_cdr_h3_loop_identity(sequences):
    """Maximum pairwise CDR-H3 loop identity; empty/singleton sets have no pair."""
    return max((cdr_h3_loop_seqsim(s,t) for s,t in itertools.combinations(sequences,2)), default=0.0)


@functools.lru_cache(maxsize=500000)
def _global_identity_cached(a: str, b: str) -> float:
    """Symmetric Needleman-Wunsch identity over alignment length (full-chain or loop, as passed)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return nw_identity(a,b,saturation_message='alignment score saturation')


def global_identity(a: str, b: str, *, min_length_coverage: float = 0.0) -> float:
    """Global identity with an explicit pre-alignment length-coverage gate."""
    a,b=str(a or ''),str(b or '')
    if not a or not b:
        return 0.0
    coverage=length_coverage(a,b)
    if coverage < min_length_coverage:
        return 0.0
    return _global_identity_cached(*sorted((a,b)))


def side_identity(left, right, *, min_length_coverage: float = 0.0) -> float:
    best = 0.0
    for a in left:
        for b in right:
            if not a or not b:
                continue
            score = global_identity(a, b, min_length_coverage=min_length_coverage)
            if score == 0.0 and min_length_coverage > 0.0 and length_coverage(a, b) < min_length_coverage:
                containment = subdomain_containment_identity(a, b)
                if containment >= SUBDOMAIN_CONTAINMENT_THRESHOLD:
                    score = containment
            if score > best:
                best = score
    return best

def audit_reasons(row):
    reasons=[]
    if not row['valid']:reasons.append('audit_invalid')
    if row['missing_residues']>0:reasons.append('missing_backbone')
    if row['interface_status']=='weak' or (row.get('max_contact_residues') is not None and row['max_contact_residues']<_cfg().MIN_INTERFACE_RESIDUES):reasons.append('weak_interface')
    if row['interface_status']!='pass' and 'weak_interface' not in reasons:reasons.append('no_eligible_interface')
    formal_vhh_subset = (
        row['subset'] in ('sabdab_vhh','snac_db')
        or str(row['subset']).startswith('extra_snac_')
    )
    if formal_vhh_subset and row['vhh_status']!='pass':
        reasons.append('not_strict_vhh')
    quality_status=str(row.get('structure_quality_status') or '')
    if formal_vhh_subset and quality_status!='pass':
        if quality_status in ('','not_evaluated'):
            reasons.append('structure_quality_not_evaluated')
        else:
            quality_reasons=row.get('structure_quality_reasons',[]) or [quality_status]
            reasons.extend(['structure_quality_'+str(reason) for reason in quality_reasons])
    elif quality_status not in ('','not_evaluated','pass'):
        reasons.extend(['structure_quality_'+str(reason) for reason in row.get('structure_quality_reasons',[])])
    return reasons


def deduplicate_cross_source_pdb(rows):
    """Resolve duplicate PDBs by source before any quality/outcome is inspected."""
    rank={source:index for index,source in enumerate(_cfg().FORMAL_SOURCE_PRIORITY)}
    sources=collections.defaultdict(set)
    for row in rows:
        subset=str(row.get('subset',''))
        pdb=str(row.get('pdb_id','')).upper()
        if subset in rank and pdb:
            sources[pdb].add(subset)
    winner={pdb:min(found,key=lambda source:rank[source]) for pdb,found in sources.items()}
    kept=[];dropped=[]
    for row in rows:
        subset=str(row.get('subset',''))
        pdb=str(row.get('pdb_id','')).upper()
        preferred=winner.get(pdb)
        if subset in rank and preferred is not None and subset!=preferred:
            dropped.append((row,preferred))
        else:
            kept.append(row)
    return kept,dropped

def load_inputs(root):
    paths=[root/n for n in ['data_audit_report.md','data_audit_details.csv','data_audit_details.jsonl','data_audit_db55_pairs.json','data_audit_inventory.json']]
    report=paths[0].read_text(encoding='utf-8')
    if '核心子集' not in report:raise ValueError('Unexpected audit report')
    table={r['id']:r for r in csv.DictReader(paths[1].open(encoding='utf-8-sig',newline=''))}
    rows=[json.loads(line) for line in paths[2].open(encoding='utf-8')]
    for r in rows:
        q=table[r['id']]
        for key in ['subset','valid','missing_residues','interface_status','vhh_status',
                    'structure_quality_status','interresidue_heavy_overlap_count']:
            if str(r[key]) != q[key]:raise ValueError(f'CSV/JSONL audit mismatch: {r["id"]} {key}')
    if len(table)!=len(rows):raise ValueError('Audit row count mismatch')
    pairs=json.loads(paths[3].read_text(encoding='utf-8'))
    inventory=json.loads(paths[4].read_text(encoding='utf-8'))
    audit_cutoff=float((inventory.get('structure_quality_protocol') or {}).get(
        'interface_contact_cutoff_angstrom',float('nan')))
    if not math.isclose(audit_cutoff,_cfg().INTERFACE_LABEL_CUTOFF_ANGSTROM,rel_tol=0.0,abs_tol=1e-12):
        raise ValueError(
            f'Audit/graph primary interface cutoff mismatch: audit={audit_cutoff}, '
            f'graph={_cfg().INTERFACE_LABEL_CUTOFF_ANGSTROM}')
    return rows,pairs,{p.name:sha256(p) for p in paths}

def cluster_long(rows):
    """Cluster long CDR-H3 sequences by the configured identity threshold."""
    byseq=collections.defaultdict(list)
    for r in rows:
        if len(_cfg().cdr(r))>=16:
            byseq[_cfg().cdr(r)].append(r)

    sequences=sorted(byseq,key=lambda s:(-len(s),s))
    parent=list(range(len(sequences)))

    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    def union(i,j):
        ri,rj=find(i),find(j)
        if ri!=rj:
            parent[rj]=ri

    for i,seq_i in enumerate(sequences):
        for j in range(i):
            seq_j=sequences[j]
            if min(len(seq_i),len(seq_j))/max(len(seq_i),len(seq_j)) < _cfg().CDR_H3_IDENTITY_THRESHOLD:
                continue
            if cdr_h3_loop_seqsim(seq_i,seq_j)>=_cfg().CDR_H3_IDENTITY_THRESHOLD:
                union(i,j)

    components=collections.defaultdict(list)
    for i,seq in enumerate(sequences):
        components[find(i)].append(seq)

    clusters=[]
    ordered_components=sorted(
        components.values(),
        key=lambda seqs:(-max(len(s) for s in seqs),min(seqs)),
    )
    for i,seqs in enumerate(ordered_components):
        representative=sorted(seqs,key=lambda s:(-len(s),s))[0]
        members=[row for seq in seqs for row in byseq[seq]]
        cl=dict(
            representative=representative,
            members=members,
            sequences=sorted(seqs),
            cluster_id=f'cdr{int(round(_cfg().CDR_H3_IDENTITY_THRESHOLD*100)):02d}_{i:04d}',
        )
        cl['candidates']=sorted(
            [r for r in members if _cfg().cdr(r)==representative],
            key=lambda r:(-r['max_contact_residues'],r['id']),
        )
        clusters.append(cl)
    return clusters

def make_graph(row, split, pair=None, family_structure_cluster='', chains=None):
    # ``chains`` lets callers with their own complex definition (external VHH
    # graphs) reuse the identical labelling, edge and validation code.
    chains=_cfg().extract(row,pair) if chains is None else chains;_cfg().memory_sample()
    complex_meta=chains[0].get('complex_meta',dict(
        structure_source='db55_bound_receptor_ligand_files',
        antigen_chain_rule='DB5.5 bound receptor/ligand files as paired by the benchmark',
        antigen_contact_basis='not_applicable',dropped_chains=[]))
    nodes=[];groups=[];chainidx=[];heavy={0:[],1:[]};owners={0:[],1:[]}
    for i,c in enumerate(chains):
        offset=len(nodes);nodes.extend(c['nodes']);groups.extend([c['group']]*len(c['nodes']));chainidx.extend([i]*len(c['nodes']))
        heavy[c['group']].append(c['xyz']);owners[c['group']].append(c['owners']+offset)
    n=len(nodes)
    if n>200000:raise MemoryError(f'node safety cap exceeded: {n}')
    arrays={g:np.concatenate(heavy[g]) for g in [0,1]};rid={g:np.concatenate(owners[g]) for g in [0,1]}
    trees={g:cKDTree(arrays[g]) for g in [0,1]}
    def interface_nodes_at(cutoff, partner_trees, atom_arrays, atom_owners):
        counts=[]; interface_nodes=set()
        for g in [0,1]:
            query_bound=np.nextafter(cutoff,np.inf)
            distances=partner_trees[1-g].query(atom_arrays[g],distance_upper_bound=query_bound)[0]
            contacted=atom_owners[g][distances<=cutoff]
            unique_contacted=np.unique(contacted)
            counts.append(len(unique_contacted))
            interface_nodes.update(int(index) for index in unique_contacted.tolist())
        return sum(counts),interface_nodes

    interface,interface_nodes=interface_nodes_at(
        _cfg().INTERFACE_LABEL_CUTOFF_ANGSTROM,trees,arrays,rid)
    if interface<_cfg().MIN_INTERFACE_RESIDUES:raise ValueError(f'weak actual partner interface: {interface}')
    heavy_atom_interface_label=np.zeros(n,dtype=np.float32)
    if interface_nodes:
        heavy_atom_interface_label[np.fromiter(sorted(interface_nodes),dtype=np.int64)]=1.0
    sensitivity_labels=[]
    for cutoff in _cfg().INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM:
        _,nodes_at_cutoff=interface_nodes_at(cutoff,trees,arrays,rid)
        labels=np.zeros(n,dtype=np.float32)
        if nodes_at_cutoff:
            labels[np.fromiter(sorted(nodes_at_cutoff),dtype=np.int64)]=1.0
        sensitivity_labels.append(labels)
    interface_label_sensitivity=np.stack(sensitivity_labels,axis=1)
    del arrays,rid,trees,heavy,owners
    # Leakage control: target labels are defined from cross-partner heavy-atom
    # contacts (configured heavy-atom cutoff), so cross-partner edge EXISTENCE must not be defined by a
    # similar distance threshold.  Keep local same-chain CA-radius edges, then
    # connect every residue to a fixed number of nearest residues on the other
    # partner.  This preserves antigen context without making "has a cross edge"
    # an almost-direct proxy for the interface label.
    pos=np.array([r['pos'] for r in nodes],dtype=np.float32)
    group_array=np.asarray(groups,dtype=np.int64);chain_array=np.asarray(chainidx,dtype=np.int64)
    pair_set=set()
    for chain_index in sorted(set(chainidx)):
        global_indices=np.flatnonzero(chain_array==chain_index)
        if len(global_indices)<2:continue
        local_pos=pos[global_indices]
        local_pairs=cKDTree(local_pos).query_pairs(_cfg().INTRA_CHAIN_CA_CUTOFF_ANGSTROM,output_type='ndarray')
        if len(local_pairs):
            candidate=global_indices[local_pairs]
            delta=pos[candidate[:,0]].astype(np.float64)-pos[candidate[:,1]].astype(np.float64)
            candidate=candidate[np.einsum('ij,ij->i',delta,delta)<_cfg().INTRA_CHAIN_CA_CUTOFF_ANGSTROM**2]
            pair_set.update(tuple(sorted(map(int,p))) for p in candidate)
    cross_partner_knn_k=_cfg().CROSS_PARTNER_KNN_K
    for g in [0,1]:
        source=np.flatnonzero(group_array==g);partner=np.flatnonzero(group_array==1-g)
        if not len(source) or not len(partner):raise ValueError('both partner groups required for cross-partner KNN')
        k=min(cross_partner_knn_k,len(partner))
        _,nearest=cKDTree(pos[partner]).query(pos[source],k=k)
        nearest=np.asarray(nearest)
        if nearest.ndim==1:nearest=nearest[:,None]
        for row_index,node in enumerate(source):
            for partner_local in nearest[row_index]:
                pair_set.add(tuple(sorted((int(node),int(partner[int(partner_local)])))))
    pairs=np.asarray(sorted(pair_set),dtype=np.int64)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or not len(pairs):raise ValueError('edge construction produced no pairs')
    budget=_cfg().GRAPH_MEMORY_BUDGET_BYTES
    if len(pairs)>10000000 or len(pairs)*128+n*512>budget:raise MemoryError(f'edge allocation budget exceeded: {len(pairs)} undirected edges')
    edge=np.concatenate([pairs.T,pairs[:,::-1].T],axis=1).astype(np.int64,copy=False)
    x=np.zeros((n,21),dtype=np.float32);x[np.arange(n),[AA_INDEX[r['aa']] for r in nodes]]=1;x[:,20]=groups
    seq=_cfg().cdr(row)
    chain_sequences=[''.join(r['aa'] for r in c['nodes']) for c in chains]
    vhh_sequences=[s for s,c in zip(chain_sequences,chains) if c['group']==0]
    antigen_sequences=[s for s,c in zip(chain_sequences,chains) if c['group']==1]
    backbone_phi=np.asarray([r['phi'] for r in nodes],dtype=np.float32)
    backbone_psi=np.asarray([r['psi'] for r in nodes],dtype=np.float32)
    graph=Data(pos=torch.from_numpy(pos),x=torch.from_numpy(x),edge_index=torch.from_numpy(edge),
        interface_label=torch.from_numpy(heavy_atom_interface_label),
        interface_label_sensitivity=torch.from_numpy(interface_label_sensitivity),
        interface_sensitivity_cutoffs_angstrom=list(_cfg().INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM),
        backbone_phi=torch.from_numpy(backbone_phi),backbone_psi=torch.from_numpy(backbone_psi),
        pdb_id=row['pdb_id'].upper(),subset_source=row['subset'],cdr3_seq=seq,cdr3_len=len(seq),num_interface_residues=interface,
        split=split,source_id=row['id'],node_chain_id=torch.tensor(chainidx,dtype=torch.long),chain_ids=[c['name'] for c in chains],
        chain_groups=[c['group'] for c in chains],residue_ids=[r['residue_id'] for r in nodes],
        chain_sequences=chain_sequences,vhh_sequences=vhh_sequences,antigen_sequences=antigen_sequences,
        structure_source=complex_meta['structure_source'],antigen_chain_rule=complex_meta['antigen_chain_rule'],
        antigen_contact_basis=complex_meta['antigen_contact_basis'],
        dropped_partner_chains=json.dumps(complex_meta['dropped_chains'],sort_keys=True),
        edge_policy='intra_chain_ca_radius_plus_cross_partner_knn',
        intra_chain_ca_cutoff_angstrom=float(_cfg().INTRA_CHAIN_CA_CUTOFF_ANGSTROM),
        cross_partner_knn_k=cross_partner_knn_k,
        label_policy='cross_partner_heavy_atom_cutoff',
        interface_label_cutoff_angstrom=float(_cfg().INTERFACE_LABEL_CUTOFF_ANGSTROM),
        min_interface_residues=int(_cfg().MIN_INTERFACE_RESIDUES),
        homology_vhh_identity_threshold=float(_cfg().VHH_IDENTITY_THRESHOLD),
        homology_cdr_h3_identity_threshold=float(_cfg().CDR_H3_IDENTITY_THRESHOLD),
        homology_antigen_identity_threshold=float(_cfg().ANTIGEN_IDENTITY_THRESHOLD),
        homology_antigen_min_length_coverage=float(_cfg().ANTIGEN_MIN_LENGTH_COVERAGE),
        audit_interface_residues=row.get('max_contact_residues',pair['contact_residues'] if pair else 0),
        audit_vhh_status=row.get('vhh_status','not_applicable'),
        source_structure_sha256=str(row.get('source_structure_sha256','')),
        cdr_annotation_method=str(row.get('cdr_annotation_method','')),
        source_role=_cfg().SOURCE_ROLE.get(row.get('subset'),'auxiliary_benchmark'),
        graph_version=_cfg().VERSION, graph_memory_budget_bytes=int(_cfg().GRAPH_MEMORY_BUDGET_BYTES))
    gnotes={json.dumps(note,sort_keys=True) for chain in chains for note in chain.get('identity_resolutions',[])}
    graph.residue_identity_resolutions=json.dumps([json.loads(s) for s in sorted(gnotes)])
    graph.num_nodes=n
    # Formal train/hard graphs must carry their frozen family/structure cluster
    # before validation; validate_graph() requires it for those splits.
    graph.family_structure_cluster=str(family_structure_cluster or '')
    validate_graph(graph)
    _cfg().memory_sample()
    return graph

def _require(condition, message):
    """Explicit validation that, unlike ``assert``, still runs under ``python -O``."""
    if not condition:
        raise AssertionError(message)

def validate_graph(g):
    n=g.num_nodes;e=g.edge_index
    _require(isinstance(g,Data) and g.pos.shape==(n,3) and g.pos.dtype==torch.float32, 'validation failed: isinstance(g,Data) and g.pos.shape==(n,3) and g.pos.dtype==torch.float32')
    _require(g.x.shape==(n,21) and g.x.dtype==torch.float32 and e.dtype==torch.long and e.shape[0]==2, 'validation failed: g.x.shape==(n,21) and g.x.dtype==torch.float32 and e.dtype==torch.long and e.shape[0]==2')
    _require(g.backbone_phi.shape==(n,) and g.backbone_psi.shape==(n,), 'validation failed: g.backbone_phi.shape==(n,) and g.backbone_psi.shape==(n,)')
    sensitivity=getattr(g,'interface_label_sensitivity',None)
    sensitivity_cutoffs=[float(v) for v in getattr(g,'interface_sensitivity_cutoffs_angstrom',[])]
    _require(isinstance(sensitivity,torch.Tensor) and sensitivity.shape==(n,len(sensitivity_cutoffs)),
             'formal graph lacks node-aligned interface sensitivity labels')
    _require(sensitivity_cutoffs==list(_cfg().INTERFACE_SENSITIVITY_CUTOFFS_ANGSTROM),
             'interface sensitivity cutoffs do not match graph protocol')
    _require(torch.all(sensitivity[:,0] <= g.interface_label)
             and torch.all(g.interface_label <= sensitivity[:,-1]),
             'interface labels are not monotone across 3.5/4.5/5.0 A cutoffs')
    _require(torch.all(torch.isfinite(g.backbone_phi)|torch.isnan(g.backbone_phi)), 'validation failed: torch.all(torch.isfinite(g.backbone_phi)|torch.isnan(g.backbone_phi))')
    _require(torch.all(torch.isfinite(g.backbone_psi)|torch.isnan(g.backbone_psi)), 'validation failed: torch.all(torch.isfinite(g.backbone_psi)|torch.isnan(g.backbone_psi))')
    _require(torch.isfinite(g.pos).all() and torch.isfinite(g.x).all(), 'validation failed: torch.isfinite(g.pos).all() and torch.isfinite(g.x).all()')
    _require(torch.all(g.x[:,:20].sum(1)==1) and torch.all((g.x==0)|(g.x==1)), 'validation failed: torch.all(g.x[:,:20].sum(1)==1) and torch.all((g.x==0)|(g.x==1))')
    _require(set(g.x[:,20].tolist())=={0.0,1.0}, 'validation failed: set(g.x[:,20].tolist())=={0.0,1.0}')
    _require(e.shape[1]%2==0 and e.shape[1]>0 and e.min()>=0 and e.max()<n, 'validation failed: e.shape[1]%2==0 and e.shape[1]>0 and e.min()>=0 and e.max()<n')
    m=e.shape[1]//2
    _require(torch.equal(e[:,:m].flip(0),e[:,m:]) and torch.all(e[0]!=e[1]), 'validation failed: torch.equal(e[:,:m].flip(0),e[:,m:]) and torch.all(e[0]!=e[1])')
    first=e[:,:m].numpy();codes=first[0]*n+first[1]
    _require(len(np.unique(codes))==m, 'validation failed: len(np.unique(codes))==m')
    pos=g.pos.numpy().astype(np.float64);d=pos[first[0]]-pos[first[1]];d2=np.einsum('ij,ij->i',d,d)
    chain=g.node_chain_id.numpy();group=g.x[:,-1].numpy()
    same_chain=chain[first[0]]==chain[first[1]]
    cross_partner=group[first[0]]!=group[first[1]]
    _require(np.all(same_chain|cross_partner), 'validation failed: np.all(same_chain|cross_partner)')
    ca_cutoff=float(getattr(g,'intra_chain_ca_cutoff_angstrom',0.0))
    label_cutoff=float(getattr(g,'interface_label_cutoff_angstrom',0.0))
    min_interface=int(getattr(g,'min_interface_residues',0))
    _require(ca_cutoff>0 and label_cutoff>0 and min_interface>0, 'validation failed: ca_cutoff>0 and label_cutoff>0 and min_interface>0')
    _require(np.all(d2[same_chain]<ca_cutoff**2), 'validation failed: np.all(d2[same_chain]<ca_cutoff**2)')
    _require(getattr(g,'edge_policy','')=='intra_chain_ca_radius_plus_cross_partner_knn', "validation failed: getattr(g,'edge_policy','')=='intra_chain_ca_radius_plus_cross_partner_knn'")
    _require(getattr(g,'label_policy','')=='cross_partner_heavy_atom_cutoff', "validation failed: getattr(g,'label_policy','')=='cross_partner_heavy_atom_cutoff'")
    _require(int(getattr(g,'cross_partner_knn_k',0))>0, "validation failed: int(getattr(g,'cross_partner_knn_k',0))>0")
    for node in range(n):
        mask=(first[0]==node)|(first[1]==node)
        _require(np.any(mask & cross_partner), f'node {node} lacks threshold-independent cross-partner context')
    _require(len(getattr(g,'vhh_sequences',[]))>=1 and len(getattr(g,'antigen_sequences',[]))>=1, "validation failed: len(getattr(g,'vhh_sequences',[]))>=1 and len(getattr(g,'antigen_sequences',[]))>=1")
    _require(g.num_interface_residues>=min_interface and len(g.cdr3_seq)==g.cdr3_len, 'validation failed: g.num_interface_residues>=min_interface and len(g.cdr3_seq)==g.cdr3_len')
    if getattr(g,'split','') in ('train','test_snac_hard'):
        _require(str(getattr(g,'family_structure_cluster','')), 'formal VHH graph lacks family/structure cluster ID')
        raw_sha=str(getattr(g,'source_structure_sha256',''))
        _require(bool(re.fullmatch(r'[0-9a-f]{64}',raw_sha)),
                 'formal VHH graph lacks audited raw-structure SHA-256')
    _require(g.validate(raise_on_error=True), 'validation failed: g.validate(raise_on_error=True)')

def exclusion(row,reasons):
    return dict(source_id=row['id'],pdb_id=row.get('pdb_id',''),subset_source=row['subset'],reasons=';'.join(reasons))

def db55_reserved_pdb_ids(pairs):
    """Reserve every audited DB5.5 PDB, even if its graph cannot be built."""
    return {str(p['id']).upper() for p in pairs}


def layered_graph_homology(left: Data, right: Data) -> dict:
    """Return cross-complex similarities under the formal layered protocol."""

    left_vhh=tuple(str(s) for s in getattr(left,'vhh_sequences',[]) if str(s))
    right_vhh=tuple(str(s) for s in getattr(right,'vhh_sequences',[]) if str(s))
    left_ag=tuple(str(s) for s in getattr(left,'antigen_sequences',[]) if str(s))
    right_ag=tuple(str(s) for s in getattr(right,'antigen_sequences',[]) if str(s))
    left_cdr=str(getattr(left,'cdr3_seq','') or '')
    right_cdr=str(getattr(right,'cdr3_seq','') or '')
    # Complexes without annotation-anchored partner roles (e.g. train_rcsb)
    # are also compared with their partners swapped; see partner_orientations.
    vhh=0.0;antigen=0.0
    for lv,rv,la,ra in partner_orientations(
            left_vhh,left_ag,partner_roles_anchored(getattr(left,'subset_source','')),
            right_vhh,right_ag,partner_roles_anchored(getattr(right,'subset_source',''))):
        vhh=max(vhh,side_identity(lv,rv))
        antigen=max(antigen,side_identity(la,ra,min_length_coverage=_cfg().ANTIGEN_MIN_LENGTH_COVERAGE))
    cdr_id=global_identity(left_cdr,right_cdr) if left_cdr and right_cdr else 0.0
    return dict(
        # Measured values; region is explicit in every key: VHH and antigen are
        # full-chain global identities, CDR-H3 is the loop sequence only.
        vhh_full_chain_identity=float(vhh),
        cdr_h3_loop_identity=float(cdr_id),
        antigen_full_chain_identity=float(antigen),
        violates_vhh=bool(vhh>=_cfg().VHH_IDENTITY_THRESHOLD),
        violates_cdr_h3=bool(cdr_id>=_cfg().CDR_H3_IDENTITY_THRESHOLD),
        violates_antigen=bool(antigen>=_cfg().ANTIGEN_IDENTITY_THRESHOLD),
    )


def homology_violated(detail: dict) -> bool:
    """Whether a layered_graph_homology detail breaks any VHH/CDR-H3/antigen floor."""
    return bool(detail['violates_vhh'] or detail['violates_cdr_h3'] or detail['violates_antigen'])


def delivery_report(output,manifest,exclusions,failures,summary,complete):
    totalbytes=sum(r['bytes'] for r in manifest)
    lines=['# PyG 图数据集交付报告','',f'生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}；状态：'+('完成并通过交付检查。' if complete else '未完成；请查看异常与运行摘要。'),'',
    '## 1. 流水分流统计','', '| 分流 | 有效 .pt | 总节点 | 无向边（唯一） | edge_index列数（双向） |','|---|---:|---:|---:|---:|']
    for split in ['train','test_db55','test_snac_hard']:
        rr=[r for r in manifest if r['split']==split]
        lines.append(f'| {split} | {len(rr)} | {sum(r["nodes"] for r in rr):,} | {sum(r["undirected_edges"] for r in rr):,} | {sum(r["directed_edges"] for r in rr):,} |')
    lines += ['', '### 按来源拆分','', '| 分流 / 原始来源 | 图数 |','|---|---:|']
    for (sp,src),count in sorted(collections.Counter((r['split'],r['subset_source']) for r in manifest).items()):lines.append(f'| {sp} / {src} | {count} |')
    lines += ['', '## 2. 拓扑与尺度分布','', '| 分流 | 平均节点 | 节点中位数 / P95 / 最大 | 平均无向边 | 平均双向边列数 | 平均图密度 |','|---|---:|---:|---:|---:|---:|']
    for split in ['train','test_db55','test_snac_hard']:
        rr=[r for r in manifest if r['split']==split]
        if not rr:continue
        n=np.array([r['nodes'] for r in rr]);lines.append(f'| {split} | {n.mean():.2f} | {np.median(n):.0f} / {np.percentile(n,95):.0f} / {n.max()} | {np.mean([r["undirected_edges"] for r in rr]):.2f} | {np.mean([r["directed_edges"] for r in rr]):.2f} | {np.mean([r["density"] for r in rr]):.6f} |')
    lines += ['', '图密度按每图 `2E/[N(N−1)]` 计算后取算术平均；E为无向唯一边数。edge_index同时存储(i,j)和(j,i)，不含自环。','',
    '## 3. CDR-H3 实际落位','', '| 分流 / 来源 | <12 aa | 12–15 aa | ≥16 aa | 未标注/不适用 |','|---|---:|---:|---:|---:|']
    for sp,src in sorted({(r['split'],r['subset_source']) for r in manifest}):
        rr=[r for r in manifest if r['split']==sp and r['subset_source']==src];lengths=[r['cdr3_len'] for r in rr]
        lines.append(f'| {sp} / {src} | {sum(0<x<12 for x in lengths)} | {sum(12<=x<16 for x in lengths)} | {sum(x>=16 for x in lengths)} | {sum(x==0 for x in lengths)} |')
    lines += ['', '## 4. 清洗、切分与去冗余','', '| 来源 | 审计候选 | 同时通过硬过滤 |','|---|---:|---:|']
    for src,counts in summary.get('admission',{}).items():lines.append(f'| {src} | {counts["input"]} | {counts["eligible"]} |')
    db55_enabled=bool(summary.get('include_db55_auxiliary',False))
    lines += ['',f'- DB5.5辅助benchmark：'+('启用；严格要求248个合格bound受体–配体对。' if db55_enabled else '关闭；不构图、不作为主流水线依赖。')+f' 实际交付 {sum(r["split"]=="test_db55" for r in manifest)}。',
        '- `test_db55` 仅为可选通用PPI辅助图集，不进入VHH-QAOA训练或正式主评价；启用时保持原有exact-248 fail-closed合同。',
        '- 仅在DB5.5辅助benchmark启用时，其全部配对PDB ID才从训练候选保守排除；关闭时DB5.5不会改变VHH主数据组成。',
        f'- SNAC长CDR-H3：{summary.get("long_eligible",0)}条非DB5.5重叠候选，{summary.get("unique_long_cdr",0)}条唯一序列，{_cfg().CDR_H3_IDENTITY_THRESHOLD*100:.0f}%代表簇 {summary.get("clusters",0)} 个；固定随机种子 {_cfg().SEED} 选取目标400个，实际 {sum(r["split"]=="test_snac_hard" for r in manifest)}。',
        '- SNAC候选首先按CDR-H3做代表簇选择；最终图级隔离进一步统一检查VHH全链、CDR-H3和抗原序列。',
        f'- 分层阈值：VHH全链<{_cfg().VHH_IDENTITY_THRESHOLD:.2f}、CDR-H3 loop<{_cfg().CDR_H3_IDENTITY_THRESHOLD:.2f}、抗原全链<{_cfg().ANTIGEN_IDENTITY_THRESHOLD:.2f}（抗原最小长度覆盖{_cfg().ANTIGEN_MIN_LENGTH_COVERAGE:.2f}）。任一阈值触发即判为同源并隔离。',
        '- 同源计算使用全局Needleman–Wunsch、BLOSUM62、gap-open=10、gap-extend=1；训练与SNAC hard test在最终图级再次审计。',
        '- 硬过滤和隔离的数量可能重叠；逐样本多原因记录见 `excluded_samples.csv`。',
        '- Formal协议除分层序列阈值外还要求冻结PDB→family/structure cluster map，并在train↔hard及EGNN train↔validation中保持cluster不跨split。独立性声明仅限该cluster输入及其相似性定义，不外推为对所有可能远缘同源关系的绝对排除。',
        '', '| 排除原因（可重叠） | 条目数 |','|---|---:|']
    for reason,count in sorted(collections.Counter(x for r in exclusions for x in r['reasons'].split(';')).items()):lines.append(f'| {reason} | {count} |')
    lines += ['', '## 5. 张量规范与链定义','',
        f'- `pos`: CA坐标float32[N,3]；`x`: float32[N,21]，氨基酸列顺序 `{AA}`，末列为相互作用组0/1。',
        '- Formal训练仅接收来源验证的SNAC/SAbDab VHH：VHH为0、经来源/接触规则保留的抗原为1；train_rcsb仅审计、不进入formal训练。DB5.5受体链集合为0、配体链集合为1。0/1是伙伴组，不冒充多条物理链的唯一编号。',
        '- `chain_ids`、`node_chain_id`、`residue_ids`、`chain_sequences`保留真实链/残基信息；node_chain_id为图内局部链序号，DB5.5用R:/L:前缀防止链ID冲突。',
        f'- `edge_index`: int64[2,2E]；同链边使用CA距离<{_cfg().INTRA_CHAIN_CA_CUTOFF_ANGSTROM:.2f}Å，跨伙伴边固定采用每节点{_cfg().CROSS_PARTNER_KNN_K}个最近邻（不设接触距离阈值）。界面标签独立由跨伙伴重原子<{_cfg().INTERFACE_LABEL_CUTOFF_ANGSTROM:.2f}Å定义，因此跨链边的“存在/不存在”不复用标签阈值。',
        f'- `num_interface_residues`重新计算两个伙伴组之间重原子距离<{_cfg().INTERFACE_LABEL_CUTOFF_ANGSTROM:.2f}Å的两侧接触残基并集大小；准入下限为{_cfg().MIN_INTERFACE_RESIDUES}。原审计值保存在audit_interface_residues。',
        '- 属性包括pdb_id、subset_source、cdr3_seq、cdr3_len及num_interface_residues。未标注CDR时使用空字符串与长度0，便于批处理。',
        '- 首模型、正占有率原子、同名原子取最高占有率；完整重读并复查N/CA/C/O，不修补缺失结构。Gemmi可映射到标准字母的修饰残基按标准氨基酸编码；不能映射到20字母的残基导致整条样本跳过，不使用全零伪one-hot。',
        '- DB5.5唯一允许的歧义标注核对：利用官方配套apo文件，要求相同残基编号覆盖≥80%、所有明确残基无冲突，GLX仅可解析为E/Q、ASX仅可解析为D/N且结论唯一。只补充节点类别，不替换坐标/原子。逐图证据见identity_resolution_notes和Data.residue_identity_resolutions。',
        '- 严格VHH沿用审计通过口径（来源域标注+序列核验，非独立ANARCI分类）。其他SNAC类别、CAPRI和审计未覆盖的压缩数据不参与本流水线。','',
        '## 6. 存储与硬件开销','',f'- 图文件实际总大小：{totalbytes/1e6:.2f} MB / {totalbytes/1e9:.3f} GB（十进制）；{totalbytes/1024**3:.3f} GiB。',
        f'- 进程采样峰值RSS：{_cfg().PEAK_RSS/1024**3:.3f} GiB；全部CPU构建，未使用CUDA，构建显存占用为0。RSS为采样值，不是操作系统保证的绝对峰值。',
        '- 单图保护上限：200,000节点、20,000,000条双向边；分配估算超过min(4GiB,当时可用内存25%)则记录跳过。该保护不裁剪图。',
        f'- 总执行时间：{summary.get("elapsed_seconds",0):.1f}秒；torch {torch.__version__}、PyG {torch_geometric.__version__}、Gemmi {gemmi.__version__}、parasail {parasail.__version__}。','',
        '## 7. 验证与异常清单','',
        f'- 每个.pt保存后重新加载并校验Data类型、张量形状/类型、one-hot、坐标有限性、边索引范围、双向对称、无自环/重复边、同链严格{_cfg().INTRA_CHAIN_CA_CUTOFF_ANGSTROM:.2f}Å阈值、跨伙伴固定KNN策略及≥{_cfg().MIN_INTERFACE_RESIDUES}界面准入。',
        f'- 最终检查测试CDR代表两两<{_cfg().CDR_H3_IDENTITY_THRESHOLD*100:.0f}%、训练/测试PDB互斥、已知训练CDR与挑战CDR<{_cfg().CDR_H3_IDENTITY_THRESHOLD*100:.0f}%、图文件数量与清单一致，并实测PyG Batch批处理。',
        f'- 解析、编码或内存异常跳过共 {len(failures)} 条；不含正常的审计过滤及泄漏隔离。',
        '', '| 分流 | PDB | 条目 | 类型 | 说明 |','|---|---|---|---|---|']
    for r in failures:lines.append(f'| {r.get("split", "运行")} | {r.get("pdb_id", "")} | {r.get("source_id", "")} | {r["reason"]} | {r["detail"].replace(chr(124),"/").replace(chr(10)," ")} |')
    if not failures:lines.append('| — | — | — | — | 无 |')
    lines += ['', '## 8. 交付文件与使用','',
        '- `graphs/train/`、`graphs/test_db55/`、`graphs/test_snac_hard/`：PyG Data文件。',
        '- `graph_manifest.csv` / `.json`：逐图节点、边、密度、大小、来源、CDR与SHA256；`excluded_samples.csv`：正常过滤/隔离；`processing_failures.csv`：异常；`cdr3_clusters.json`：全部簇及代表；`run_summary.json`：参数、输入摘要与检查结果。',
        '- 源数据不修改；已有.pt默认拒绝混入旧结果。`--resume`仅在审计输入哈希一致时重用当前输出，并逐图重新验证；改变输入应使用新的`--out`路径。',
        '', '```python','import torch','from torch_geometric.loader import DataLoader','from pathlib import Path',
        '# 仅对自己生成、可信的本地文件使用 weights_only=False',
        'paths = sorted(Path("dataset_clean/graphs/train").glob("*.pt"))',
        'graph = torch.load(paths[0], map_location="cpu", weights_only=False)',
        'print(graph.pos.shape, graph.x.shape, graph.edge_index.shape)',
        '```','',
        '方法接口参考：[PyG Data与无向边示例](https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html)、[parasail全局比对](https://github.com/jeffdaily/parasail-python)。']
    (output/'graph_dataset_delivery_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
