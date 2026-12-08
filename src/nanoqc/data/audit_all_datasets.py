r"""Fast, reproducible coordinate audit. Requires gemmi, numpy and scipy.

Run (from the repository root, with src/ on PYTHONPATH): python -m nanoqc.data.audit_all_datasets
No source structures are modified. Multi-model files use model 1 only.
"""
from __future__ import annotations
import argparse
import ast
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import re
import sys
import time
import zipfile

if __name__ in ("__main__", "__mp_main__"):
    sys.modules.setdefault("nanoqc.data.audit_all_datasets", sys.modules[__name__])
import gemmi
import numpy as np
from scipy.spatial import cKDTree
from nanoqc.common.repo_io import REPO_ROOT, sha256_file, iter_jsonl
from nanoqc.common.device_errors import raise_if_resource_error

# Names from the split-out modules that this module or its callers use.
from nanoqc.data.audit_structures import (  # noqa: E402,F401
    ZIP_LOCAL,
    BACKBONE,
    SIDECHAIN_HEAVY,
    ASSEMBLY_SUBSETS,
    STRUCTURE_SOURCE_KEY,
    prebuilt_assembly,
    biological_assembly_structure,
    materialize_graph_complex,
    read_structure,
    _read_raw_structure,
    chain_data,
)

BASE = REPO_ROOT  # standalone-run defaults (data/, outputs) are relative to the checkout root
ANNOTATIONS = {}
PDB_ANNOTATIONS = collections.defaultdict(list)
CHAIN_ANNOTATIONS = {}
# SAbDab metadata is kept independently from SNAC annotations so a formal
# sabdab_vhh entry never passes merely because the same PDB is also present in
# SNAC. This is the source-of-truth for SAbDab H/L/antigen chain identities.
SABDAB_ANNOTATIONS = collections.defaultdict(list)
# Entry-level resolution by PDB ID from curation metadata (SNAC curation
# summaries, SAbDab summary tables). SNAC's curated complex files carry no
# REMARK 2, so the structure file alone reports no resolution for any of them.
RESOLUTION_BY_PDB = {}
# Metadata files the resolution fallback read, with their hashes: the gate's
# outcome depends on them, so a run must be able to name them afterwards.
RESOLUTION_SOURCE_FILES = []
# Pipeline staging under the data root, never study input: the external-VHH
# preparation writes thousands of antigen-only structures (Foldseek input),
# downloaded candidates and its own copies of summary tables there. They would
# otherwise enter the audit as 'extra_external_vhh' rows and, worse, decide the
# resolution gate from a file no study step declares.
PIPELINE_WORK_DIRS = frozenset({'external_vhh'})
# Only curated VHH-antigen sources participate in the formal structural
# similarity universe. Generic RCSB complexes remain auditable but are not
# formal VHH training data.
FORMAL_SOURCE_PRIORITY = ('snac_db', 'sabdab_vhh', 'train_rcsb')
FORMAL_VHH_SUBSETS = frozenset({'snac_db', 'sabdab_vhh'})
INTERFACE_CONTACT_CUTOFF_ANGSTROM = 4.5
MAX_RESOLUTION_ANGSTROM = 3.0
# Conservative absolute floor for distinct-residue protein heavy atoms;
# this is a coordinate-overlap screen, not a MolProbity clashscore.
MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM = 1.0
MIN_INTERFACE_OCCUPANCY = 0.90
ALLOW_INTERFACE_ALTLOC = False
REQUIRE_RESOLUTION = True
REQUIRE_COMPLETE_INTERFACE_SIDECHAINS = True


from nanoqc.data.audit_dataset_features import (  # noqa: E402,F401
    literal,
    structural,
    discover,
    interresidue_heavy_overlap,
    contact_residue_ids,
    contact,
    interfaces,
    is_subsequence,
    _metadata_present,
    _split_chain_ids,
    _author_chain,
    sabdab_chain_metadata,
    _annotate_sabdab_cdrs,
    _ig_variable_domain,
    sabdab_features,
    nano_features,
    formal_source_by_pdb,
    formal_row_eligible,
    formal_clustering_pdb_ids,
    pct,
    report,
)

def parse_resolution(value):
    """Worst (largest) positive number in a metadata field; None when it states none.

    A SAbDab row may list one value per deposited entry ('2.5, 2.7') [R33]. The
    gate is an upper bound, so the worst value is the conservative reading;
    taking the first would let a field order decide admission. Fields that
    state no resolution ('Resolution is Missing', 'NOT', 'NA') give None.
    """
    values = [float(m) for m in re.findall(r'\d+(?:\.\d+)?', str(value or ''))]
    values = [v for v in values if math.isfinite(v) and v > 0]
    return max(values) if values else None


def _record_resolution(pdb, value, source):
    resolution = parse_resolution(value)
    pdb = str(pdb or '').strip().upper()
    if resolution is not None and re.fullmatch(r'[0-9A-Z]{4}', pdb):
        RESOLUTION_BY_PDB.setdefault(pdb, (resolution, source))


def _staging(root, path):
    """True for a file under a pipeline working directory (never study input)."""
    return path.relative_to(root).parts[0] in PIPELINE_WORK_DIRS


def _record_source_file(root, path, kind):
    RESOLUTION_SOURCE_FILES.append(dict(path=str(path.relative_to(root)), kind=kind,
                                        sha256=sha256_file(path)))


def load_annotations(root):
    ANNOTATIONS.clear()
    PDB_ANNOTATIONS.clear()
    CHAIN_ANNOTATIONS.clear()
    SABDAB_ANNOTATIONS.clear()
    RESOLUTION_BY_PDB.clear()
    RESOLUTION_SOURCE_FILES.clear()
    for path in sorted(root.rglob('*_curation_summary.csv')):
        if path.parent.name not in ('curated_structures', 'benchmark_dataset') or _staging(root, path):
            continue
        _record_source_file(root, path, 'snac_curation_summary')
        for row in csv.DictReader(path.open(encoding='utf-8-sig', newline='')):
            ANNOTATIONS[(str(path.parent), row['Name'])] = row
            _record_resolution(row.get('PDB_ID'), row.get('Resolution'), 'snac_curation_summary')
            for field, old_id, typ in [('VH', 'Chain_VH_old_id', 'VHH' if path.name.startswith('nb_') else 'VH'), ('VL', 'Chain_VL_old_id', 'VL')]:
                seq = row.get('Sequence_' + field, '')
                if not seq or seq.lower() == 'nan':
                    continue
                if row.get('TCR_Chain', '').lower() == 'true':
                    typ = 'TCR'
                regions = literal(row.get('Region_Split_' + field), {})
                rec = dict(kind=typ, sequence=seq, cdr3=regions.get('cdr3', ''), cdr1=regions.get('cdr1', ''),
                           cdr2=regions.get('cdr2', ''), chain=row.get(old_id, ''), source=row['Name'])
                if rec not in PDB_ANNOTATIONS[row['PDB_ID'].upper()]:
                    PDB_ANNOTATIONS[row['PDB_ID'].upper()].append(rec)
    # SAbDab is a formal auxiliary VHH source, not only a resolution fallback.
    # Keep its chain-level metadata so formal ingestion can verify the VHH,
    # light-chain absence and antigen identity without borrowing SNAC labels.
    for path in sorted(root.rglob('*sabdab*summary*.tsv')):
        if _staging(root, path):
            continue
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            fields = set(reader.fieldnames or [])
            if not {'pdb', 'resolution'} <= fields:
                continue
            _record_source_file(root, path, 'sabdab_summary')
            for row in reader:
                pdb = str(row.get('pdb') or '').strip().upper()
                _record_resolution(pdb, row.get('resolution'), 'sabdab_summary')
                if re.fullmatch(r'[0-9A-Z]{4}', pdb) and {'Hchain', 'Lchain', 'antigen_chain'} <= fields:
                    if row not in SABDAB_ANNOTATIONS[pdb]:
                        SABDAB_ANNOTATIONS[pdb].append(row)
    for path in sorted(root.rglob('*entry_resolution.tsv')):
        if _staging(root, path):
            continue
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, delimiter='\t')
            if not reader.fieldnames or not {'pdb', 'resolution'} <= set(reader.fieldnames):
                continue
            _record_source_file(root, path, 'rcsb_entry_resolution')
            for row in reader:
                _record_resolution(row.get('pdb'), row.get('resolution'), 'rcsb_entry_resolution')
    for path in root.rglob('all_input_PDB_files_parsed_file_chains.csv'):
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                pid=row['PDB_ID'].upper()
                if row['Bioassembly']=='0' and pid in PDB_ANNOTATIONS:
                    CHAIN_ANNOTATIONS[pid]={k:literal(row.get(k),[]) for k in ('Chain_VH','Chain_VL','Chain_VHH')}

def task_source_sha256(task):
    """SHA-256 of the exact raw structure file or ZIP member audited."""
    cached = str(task.get('_source_structure_sha256') or '')
    if cached:
        return cached
    if task.get('member'):
        if not hasattr(ZIP_LOCAL, 'archives'):
            ZIP_LOCAL.archives = {}
        if task['path'] not in ZIP_LOCAL.archives:
            ZIP_LOCAL.archives[task['path']] = zipfile.ZipFile(task['path'])
        raw = ZIP_LOCAL.archives[task['path']].read(task['member'])
        digest = hashlib.sha256(raw).hexdigest()
    else:
        digest = sha256_file(pathlib.Path(task['path']))
    task['_source_structure_sha256'] = digest
    return digest


def audit(task):
    out = dict(task, valid=False, error='', residues=0, missing_residues=0, missing_examples=[], chains=0,
        interface_status='not_applicable', max_contact_residues=None, weak_pairs=0, pairs=[],
        models_first_only=False, vhh_status='not_applicable', cdr3_lengths=[],
        source_structure_sha256='',
        resolution_angstrom=None, resolution_source=None, structure_quality_status='not_evaluated',
        structure_quality_reasons=[], interface_missing_sidechain_residues=0,
        interface_altloc_residues=0, interface_min_occupancy=None,
        interface_mean_bfactor=None, interresidue_heavy_overlap_count=0,
        interresidue_heavy_min_distance_angstrom=None,
        interresidue_heavy_closest_pair=None)
    try:
        st, multi = read_structure(task)
        if task.get('subset') in FORMAL_VHH_SUBSETS or task.get('subset') == 'test_db55':
            out['source_structure_sha256'] = task_source_sha256(task)
        if not len(st):
            raise ValueError('no coordinate model')
        chains, missing, total, details = chain_data(st[0])
        if not chains or not total:
            raise ValueError('no usable amino-acid heavy atoms')
        name = pathlib.Path(task['member'] or task['path']).name
        pdbid = re.search(r'pdb_0000([a-zA-Z0-9]{4})', name)
        pdbid = pdbid.group(1).upper() if pdbid else name[:4].upper()
        resolution=float(getattr(st,'resolution',0.0) or 0.0)
        resolution_source='structure_file'
        if not math.isfinite(resolution) or resolution<=0:
            resolution,resolution_source=RESOLUTION_BY_PDB.get(pdbid,(None,None))
        out.update(valid=True, pdb_id=pdbid, chains=len(chains), residues=total,
            missing_residues=missing, missing_examples=details[:20],
            models_first_only=multi or len(st)>1,
            legacy_pdb_tail=task.get('_legacy_pdb_tail',False),
            resolution_angstrom=resolution, resolution_source=resolution_source)
        allowed = None
        if task['subset'] in ('sabdab_vhh', 'snac_db') or task['subset'].startswith('extra_snac_'):
            features, allowed = nano_features(task, chains, pdbid)
            out.update(features)
        # DB5.5 component files are not independently docking complexes.
        if task['subset'] == 'test_db55':
            return out
        pairs = interfaces(chains, allowed)
        out['pairs'] = pairs
        if pairs:
            maximum = max(p[2]+p[3] for p in pairs)
            out.update(max_contact_residues=maximum, weak_pairs=sum(p[2]+p[3]<15 for p in pairs), interface_status='weak' if maximum < 15 else 'pass')
            best=max(pairs,key=lambda p:p[2]+p[3])
            cmap={chain['name']:chain for chain in chains}
            left,right=cmap[best[0]],cmap[best[1]]
            overlap=interresidue_heavy_overlap([left,right])
            out.update(interresidue_heavy_overlap_count=overlap['count'],
                       interresidue_heavy_min_distance_angstrom=overlap['minimum_distance_angstrom'],
                       interresidue_heavy_closest_pair=overlap['closest_pair'])
            left_ids,right_ids=contact_residue_ids(left,right)
            interface_records=[]
            for chain,ids in ((left,left_ids),(right,right_ids)):
                for rid in ids:
                    interface_records.append(dict(
                        chain=chain['name'],rid=int(rid),name=chain['residue_names'][rid],
                        missing_sidechain=chain['residue_missing_sidechain'][rid],
                        altloc=bool(chain['residue_altloc'][rid]),
                        min_occupancy=float(chain['residue_min_occ'][rid]),
                        mean_bfactor=float(chain['residue_mean_b'][rid]),
                    ))
            missing_sc=sum(bool(r['missing_sidechain']) for r in interface_records)
            altloc_sc=sum(bool(r['altloc']) for r in interface_records)
            min_occ=min((r['min_occupancy'] for r in interface_records),default=None)
            bvals=[r['mean_bfactor'] for r in interface_records if math.isfinite(r['mean_bfactor'])]
            reasons=[]
            if REQUIRE_RESOLUTION and resolution is None:
                reasons.append('unknown_resolution')
            if resolution is not None and resolution>MAX_RESOLUTION_ANGSTROM:
                reasons.append('resolution_above_limit')
            if REQUIRE_COMPLETE_INTERFACE_SIDECHAINS and missing_sc:
                reasons.append('incomplete_interface_sidechain')
            if not ALLOW_INTERFACE_ALTLOC and altloc_sc:
                reasons.append('interface_altloc')
            if min_occ is not None and min_occ<MIN_INTERFACE_OCCUPANCY:
                reasons.append('low_interface_occupancy')
            if overlap['count']:
                reasons.append('nonphysical_interresidue_heavy_overlap')
            out.update(
                interface_missing_sidechain_residues=missing_sc,
                interface_altloc_residues=altloc_sc,
                interface_min_occupancy=min_occ,
                interface_mean_bfactor=(float(np.mean(bvals)) if bvals else None),
                interface_quality_records=interface_records,
                structure_quality_status=('pass' if not reasons else 'fail'),
                structure_quality_reasons=reasons,
            )
        return out
    except Exception as exc:
        raise_if_resource_error(exc, stage_hint="data audit")
        out.update(valid=False, error=f'{type(exc).__name__}: {exc}')
        return out

def db55_pairs(tasks, pool=None):
    """Pair rows in discovery order; ``pool`` computes the contacts concurrently (A36)."""
    bypath = {t['path']: t for t in tasks if t['subset']=='test_db55'}
    results = []
    pending = []
    for path, task in bypath.items():
        if not path.endswith('_r_b.pdb'):
            continue
        partner = path[:-8] + '_l_b.pdb'
        out = dict(id=pathlib.Path(path).name[:4], receptor=path, ligand=partner, valid=False, error='missing bound ligand')
        results.append(out)
        if partner in bypath:
            pending.append((out, (task, bypath[partner])))
    contacts = (list(pool.map(_db55_pair_contacts, [pair for _, pair in pending]))
                if pool is not None and pending
                else [_db55_pair_contacts(pair) for _, pair in pending])
    for (out, _pair), (nr, nl, error) in zip(pending, contacts):
        if error:
            out['error']=error
            continue
        out.update(valid=True,error='', receptor_contacts=nr,ligand_contacts=nl,contact_residues=nr+nl,interface_status='weak' if nr+nl<15 else 'pass')
    return results

# The annotation tables every worker needs, in the order annotation_snapshot
# and _initialize_audit_process pass them.
ANNOTATION_TABLES = ('ANNOTATIONS', 'PDB_ANNOTATIONS', 'CHAIN_ANNOTATIONS',
                     'SABDAB_ANNOTATIONS', 'RESOLUTION_BY_PDB', 'RESOLUTION_SOURCE_FILES')


def annotation_snapshot():
    """The parent's loaded annotation tables, to hand to workers (A36).

    Re-reading them per worker meant one recursive walk of the data root and one
    parse of every summary file per process. Passing the loaded tables gives
    every worker the same snapshot by construction.
    """
    return tuple(globals()[name] for name in ANNOTATION_TABLES)


def install_annotations(annotations):
    """Install an :func:`annotation_snapshot` in this process (A36).

    Any worker pool whose tasks read the annotation tables uses this as its
    initializer instead of ``load_annotations``, which would walk the whole data
    root and re-parse every summary file once per process.
    """
    for name, table in zip(ANNOTATION_TABLES, annotations):
        target = globals()[name]
        if target is table:
            continue  # already installed; clearing first would empty the source
        # Copy before clearing: a snapshot taken in this same process can alias
        # a nested container of the target.
        source = list(table) if isinstance(target, list) else dict(table)
        target.clear()
        if isinstance(target, list):
            target.extend(source)
        else:
            target.update(source)


def _initialize_audit_process(annotations, thresholds):
    """Install the parent's immutable annotation and threshold snapshot."""
    global INTERFACE_CONTACT_CUTOFF_ANGSTROM, MAX_RESOLUTION_ANGSTROM
    global MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM, MIN_INTERFACE_OCCUPANCY
    global ALLOW_INTERFACE_ALTLOC, REQUIRE_RESOLUTION, REQUIRE_COMPLETE_INTERFACE_SIDECHAINS
    install_annotations(annotations)
    (INTERFACE_CONTACT_CUTOFF_ANGSTROM, MAX_RESOLUTION_ANGSTROM,
     MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM, MIN_INTERFACE_OCCUPANCY,
     ALLOW_INTERFACE_ALTLOC, REQUIRE_RESOLUTION,
     REQUIRE_COMPLETE_INTERFACE_SIDECHAINS) = thresholds


def _db55_pair_contacts(pair):
    """``(receptor_contacts, ligand_contacts, error)`` for one DB5.5 pair.

    Failures are returned, not raised, so one bad pair cannot discard the other
    pairs' results when this runs in a worker pool (A36); the recorded error text
    is the same one the serial code stored.
    """
    try:
        return (*_db55_contact_counts(pair), '')
    except Exception as exc:
        raise_if_resource_error(exc, stage_hint="DB5.5 contacts")
        return None, None, str(exc)


def _db55_contact_counts(pair):
    task, partner_task = pair
    a, _, _, _ = chain_data(read_structure(task)[0][0])
    b, _, _, _ = chain_data(read_structure(partner_task)[0][0])
    if not a or not b:
        raise ValueError('empty receptor/ligand')
    # Union per residue over all receptor-ligand chain pairs.
    ac = dict(xyz=np.concatenate([c['xyz'] for c in a]), owners=np.concatenate([c['owners']+sum(len(x['sequence']) for x in a[:i]) for i,c in enumerate(a)]))
    bc = dict(xyz=np.concatenate([c['xyz'] for c in b]), owners=np.concatenate([c['owners']+sum(len(x['sequence']) for x in b[:i]) for i,c in enumerate(b)]))
    ac['tree'], bc['tree'] = cKDTree(ac['xyz']), cKDTree(bc['xyz'])
    # DB5.5/CAPRI auxiliary semantics remain the benchmark's conventional 5 A
    # atom-contact definition, independent of the VHH primary 4.5 A label.
    left_ids, right_ids = contact_residue_ids(ac, bc, cutoff=5.0)
    return len(left_ids), len(right_ids)


def main():
    global INTERFACE_CONTACT_CUTOFF_ANGSTROM, MAX_RESOLUTION_ANGSTROM, MIN_INTERFACE_OCCUPANCY
    global MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM
    global ALLOW_INTERFACE_ALTLOC, REQUIRE_RESOLUTION, REQUIRE_COMPLETE_INTERFACE_SIDECHAINS
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=pathlib.Path,default=BASE/'data');parser.add_argument('--workers',type=int,default=4);parser.add_argument('--limit',type=int,default=0);parser.add_argument('--out',type=pathlib.Path,default=BASE);parser.add_argument('--interface-contact-cutoff',type=float,default=INTERFACE_CONTACT_CUTOFF_ANGSTROM);parser.add_argument('--max-resolution',type=float,default=MAX_RESOLUTION_ANGSTROM);parser.add_argument('--min-interresidue-heavy-distance',type=float,default=MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM);parser.add_argument('--min-interface-occupancy',type=float,default=MIN_INTERFACE_OCCUPANCY);parser.add_argument('--allow-interface-altloc',action='store_true');parser.add_argument('--allow-unknown-resolution',action='store_true');parser.add_argument('--allow-incomplete-interface-sidechains',action='store_true');parser.add_argument('--reuse-non-nano',action='store_true',help='Explicitly reuse valid non-nano geometry from this output directory; assumes unchanged files and geometry rules. Nano annotations and failed entries are recomputed.');args=parser.parse_args()
    if not math.isfinite(args.interface_contact_cutoff) or args.interface_contact_cutoff<=0: parser.error('--interface-contact-cutoff must be positive finite')
    if not math.isfinite(args.max_resolution) or args.max_resolution<=0: parser.error('--max-resolution must be positive finite')
    if not math.isfinite(args.min_interresidue_heavy_distance) or not 0<args.min_interresidue_heavy_distance<=1.0: parser.error('--min-interresidue-heavy-distance must be in (0,1.0] A')
    if not 0 < args.min_interface_occupancy <= 1: parser.error('--min-interface-occupancy must be in (0,1]')
    INTERFACE_CONTACT_CUTOFF_ANGSTROM=float(args.interface_contact_cutoff)
    MAX_RESOLUTION_ANGSTROM=float(args.max_resolution)
    MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM=float(args.min_interresidue_heavy_distance)
    MIN_INTERFACE_OCCUPANCY=float(args.min_interface_occupancy)
    ALLOW_INTERFACE_ALTLOC=bool(args.allow_interface_altloc)
    REQUIRE_RESOLUTION=not bool(args.allow_unknown_resolution)
    REQUIRE_COMPLETE_INTERFACE_SIDECHAINS=not bool(args.allow_incomplete_interface_sidechains)
    start=time.time();root=args.data.resolve();args.out.mkdir(parents=True,exist_ok=True);load_annotations(root);tasks,ignored,archives=discover(root)
    if args.limit:tasks=tasks[:args.limit]
    print(f'Found {len(tasks)} structures; ignored {len(ignored)} resource files',flush=True)
    cached={}
    previous=args.out/'data_audit_details.jsonl'
    if args.reuse_non_nano and previous.exists():
        stamp=previous.stat().st_mtime
        for r in iter_jsonl(previous,skip_undecodable=True):
            if r['valid'] and r['subset'] not in ('sabdab_vhh','snac_db') and not r['subset'].startswith('extra_snac_') and pathlib.Path(r['path']).exists() and pathlib.Path(r['path']).stat().st_mtime<=stamp:
                cached[r['id']]=r
        print(f'Reusing {len(cached)} valid non-nano geometry records; rechecking all nano annotations and failures',flush=True)
    rows=[]
    thresholds=(INTERFACE_CONTACT_CUTOFF_ANGSTROM,MAX_RESOLUTION_ANGSTROM,
                MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM,MIN_INTERFACE_OCCUPANCY,
                ALLOW_INTERFACE_ALTLOC,REQUIRE_RESOLUTION,REQUIRE_COMPLETE_INTERFACE_SIDECHAINS)
    if args.workers < 1: parser.error('--workers must be positive')
    # Cached rows are merged here, not sent to a worker and back, and the
    # DB5.5 pair contacts reuse this pool instead of running serially (A36).
    fresh=[task for task in tasks if task['id'] not in cached]
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(args.workers,max(1,len(fresh)+1)),mp_context=mp.get_context('spawn'),
            initializer=_initialize_audit_process,
            initargs=(annotation_snapshot(),thresholds)) as pool, \
            (args.out/'data_audit_details.jsonl').open('w',encoding='utf-8') as handle:
        audited=iter(pool.map(audit,fresh))
        for task in tasks:
            r=cached.get(task['id']) or next(audited)
            rows.append(r);handle.write(json.dumps(r,ensure_ascii=False)+'\n')
            if len(rows)%250==0:handle.flush();print(f'{len(rows)}/{len(tasks)} audited, {time.time()-start:.0f}s',flush=True)
        pairs=db55_pairs(tasks,pool)
    fields=['subset','id','pdb_id','valid','error','chains','residues','missing_residues','interface_status','max_contact_residues','weak_pairs','vhh_status','vhh_reason','vhh_chain','cdr_annotation_method','cdr3_lengths','sabdab_antigen_chains','other_antibody_chains','source_structure_sha256','models_first_only','legacy_pdb_tail','resolution_angstrom','resolution_source','structure_quality_status','structure_quality_reasons','interface_missing_sidechain_residues','interface_altloc_residues','interface_min_occupancy','interface_mean_bfactor','interresidue_heavy_overlap_count','interresidue_heavy_min_distance_angstrom','interresidue_heavy_closest_pair']
    with (args.out/'data_audit_details.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    (args.out/'data_audit_db55_pairs.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.out/'data_audit_inventory.json').write_text(json.dumps(dict(
        ignored=ignored,archives=archives,tasks=len(tasks),partial_run=bool(args.limit),
        execution=dict(mode='spawned_processes',workers=args.workers,ordered_output=True),
        source_hash_contract=dict(
            algorithm='sha256',
            bound_subsets=sorted(FORMAL_VHH_SUBSETS | {'test_db55'}),
            hashed_valid_rows=sum(bool(r.get('source_structure_sha256')) for r in rows),
        ),
        structure_quality_protocol=dict(interface_contact_cutoff_angstrom=INTERFACE_CONTACT_CUTOFF_ANGSTROM,
            max_resolution_angstrom=MAX_RESOLUTION_ANGSTROM,
            min_interresidue_heavy_distance_angstrom=MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM,
            min_interface_occupancy=MIN_INTERFACE_OCCUPANCY,
            allow_interface_altloc=ALLOW_INTERFACE_ALTLOC,
            require_resolution=REQUIRE_RESOLUTION,
            require_complete_interface_sidechains=REQUIRE_COMPLETE_INTERFACE_SIDECHAINS),
        interresidue_heavy_overlap_audit=dict(
            scope='strongest_allowed_protein_chain_pair_in_first_model',
            evaluated_rows=sum(bool(r.get('valid') and r.get('pairs')) for r in rows),
            excluded_rows=sum(bool(r.get('valid') and r.get('interresidue_heavy_overlap_count',0)>0)
                              for r in rows),
            overlap_atom_pairs=sum(int(r.get('interresidue_heavy_overlap_count') or 0) for r in rows))
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    report(root,rows,ignored,archives,pairs,time.time()-start,args.out/'data_audit_report.md')
    print(f'Done: {args.out / "data_audit_report.md"}',flush=True)

if __name__=='__main__':
    main()
