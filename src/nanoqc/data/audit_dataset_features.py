"""Dataset discovery, VHH/SAbDab/SNAC feature extraction, and audit report helpers."""
from __future__ import annotations

import ast
import collections
import math
import pathlib
import re
import time
import zipfile
import gemmi
import numpy as np
from scipy.spatial import cKDTree


def _aad():
    from nanoqc.data import audit_all_datasets
    return audit_all_datasets


def literal(s, default):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError, TypeError):
        return default


def structural(name):
    return name.lower().endswith(('.pdb', '.cif', '.cif.gz'))

def discover(root):
    tasks, ignored = [], []
    mapping = {'rcsb_non_redundant_dataset': 'train_rcsb', 'sabdab_all_sd_h_structures': 'sabdab_vhh', 'sabdab_all_single_domain_structures': 'sabdab_vhh', 'benchmark5.5': 'test_db55'}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or not structural(path.name):
            continue
        if path.name.startswith('._'):
            ignored.append(str(path.relative_to(root)))
            continue
        parts = path.relative_to(root).parts
        if parts[0] in _aad().PIPELINE_WORK_DIRS:
            continue
        subset = mapping.get(parts[0], parts[0] if parts[0] in ('train_rcsb', 'sabdab_vhh', 'snac_db', 'test_db55') else 'extra_' + parts[0])
        if parts[0] == 'SNAC-DataBase':
            subset = 'snac_db' if 'curated_structures' in parts and 'nb_complexes' in parts else 'extra_SNAC_loose'
        tasks.append(dict(path=str(path), member='', subset=subset, id=str(path.relative_to(root))))
    archives = []
    for path in sorted(root.rglob('*.zip')):
        with zipfile.ZipFile(path) as z:
            members = [n for n in z.namelist() if structural(n) and not pathlib.PurePosixPath(n).name.startswith('._')]
        selected = path.stem in ('nb_complexes', 'nb_unbound') and path.parent.name in ('curated_structures', 'benchmark_dataset')
        archives.append({'path': str(path.relative_to(root)), 'structures': len(members), 'audited': selected})
        if not selected:
            continue
        for member in members:
            # If already extracted, audit the physical file once, not twice.
            if (path.parent / member).exists():
                continue
            subset = 'snac_db' if path.parent.name == 'curated_structures' and path.stem == 'nb_complexes' else 'extra_snac_' + path.parent.name + '_' + path.stem
            tasks.append(dict(path=str(path), member=member, subset=subset, id=str(path.relative_to(root)) + '::' + member))
    return tasks, ignored, archives


def interresidue_heavy_overlap(chains, minimum_distance=None):
    """Count protein heavy-atom pairs on distinct residues below a hard floor."""
    floor=float(_aad().MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM if minimum_distance is None
                else minimum_distance)
    if not math.isfinite(floor) or not 0 < floor <= 1.0:
        raise ValueError('interresidue heavy-atom floor must be in (0, 1.0] A')
    xyz=[]; owners=[]; labels=[]
    for chain_index, chain in enumerate(chains):
        for atom_index, point in enumerate(chain['xyz']):
            residue_index=int(chain['owners'][atom_index])
            xyz.append(point)
            owners.append((chain_index,residue_index))
            labels.append(f"{chain['name']}:{chain['residue_seqids'][residue_index]}:"
                          f"{chain['residue_names'][residue_index]}:"
                          f"{chain['atom_names'][atom_index]}")
    if len(xyz)<2:
        return dict(count=0,minimum_distance_angstrom=None,closest_pair=None)
    coordinates=np.asarray(xyz,dtype=np.float64)
    pairs=cKDTree(coordinates).query_pairs(floor,output_type='ndarray')
    count=0; nearest=None; closest=None
    for i,j in pairs:
        if owners[i]==owners[j]:
            continue
        distance=float(np.linalg.norm(coordinates[i]-coordinates[j]))
        if distance>=floor:
            continue
        count+=1
        if nearest is None or distance<nearest:
            nearest=distance
            closest=[labels[i],labels[j]]
    return dict(count=count,minimum_distance_angstrom=nearest,closest_pair=closest)

def contact_residue_ids(a, b, cutoff=None):
    # Nearest-neighbour queries avoid enumerating every atom-atom pair.
    cutoff = float(_aad().INTERFACE_CONTACT_CUTOFF_ANGSTROM if cutoff is None else cutoff)
    query_bound=np.nextafter(cutoff,np.inf)
    da = b['tree'].query(a['xyz'], distance_upper_bound=query_bound)[0]
    db = a['tree'].query(b['xyz'], distance_upper_bound=query_bound)[0]
    return set(map(int,np.unique(a['owners'][da <= cutoff]))), set(map(int,np.unique(b['owners'][db <= cutoff])))

def contact(a, b):
    left,right=contact_residue_ids(a,b)
    return len(left),len(right)

def interfaces(chains, allowed=None):
    pairs = []
    for i, a in enumerate(chains):
        for b in chains[i+1:]:
            if allowed is not None and not allowed(a['name'], b['name']):
                continue
            if np.any(np.maximum(a['low']-b['high'], b['low']-a['high']) > _aad().INTERFACE_CONTACT_CUTOFF_ANGSTROM):
                na, nb = 0, 0
            else:
                na, nb = contact(a, b)
            pairs.append((a['name'], b['name'], na, nb))
    return pairs

def is_subsequence(short, long):
    it = iter(long)
    return all(c in it for c in short)

def _metadata_present(value):
    return str(value or '').strip().lower() not in ('', 'na', 'nan', 'none')


def _split_chain_ids(value):
    return {token.strip() for token in re.split(r'[|,]', str(value or ''))
            if _metadata_present(token)}


def _author_chain(name):
    """Author-chain identifier for a biological-assembly symmetry copy."""
    return str(name).split('-', 1)[0]


def sabdab_chain_metadata(pdbid):
    """Annotated antibody and antigen author-chain IDs for one SAbDab entry."""
    rows = _aad().SABDAB_ANNOTATIONS.get(str(pdbid).upper(), [])
    antibody = set()
    antigen = set()
    for row in rows:
        antibody.update(_split_chain_ids(row.get('Hchain')))
        antibody.update(_split_chain_ids(row.get('Lchain')))
        antigen.update(_split_chain_ids(row.get('antigen_chain')))
    return sorted(antibody), sorted(antigen)


def _annotate_sabdab_cdrs(sequence):
    from nanoqc.data.build_external_vhh_graphs import annotate_cdrs
    return annotate_cdrs(sequence, require_anarci=True)


def _ig_variable_domain(sequence):
    from nanoqc.data.build_foldseek_pairs import ig_variable_domain
    return ig_variable_domain(sequence)


def sabdab_features(chains, pdbid):
    """Strict SAbDab VHH identity from SAbDab metadata plus the structure."""
    result = dict(
        vhh_status='unknown', vhh_reason='缺少SAbDab链级标注',
        vhh_chain='', cdr1_sequences=[], cdr2_sequences=[], cdr3_lengths=[],
        cdr3_sequences=[], cdr_annotation_method='', sabdab_antigen_chains=[],
        other_antibody_chains=[],
    )
    rows = _aad().SABDAB_ANNOTATIONS.get(str(pdbid).upper(), [])
    if not rows:
        return result, None
    if any(_metadata_present(row.get('Lchain')) for row in rows):
        result.update(vhh_status='fail', vhh_reason='SAbDab标注含轻链/VH-VL')
        return result, None
    if any(str(row.get('scfv', '')).strip().lower() == 'true' for row in rows):
        result.update(vhh_status='fail', vhh_reason='SAbDab标注为scFv')
        return result, None
    vhh_ids = sorted({chain for row in rows for chain in _split_chain_ids(row.get('Hchain'))})
    if len(vhh_ids) != 1:
        result.update(vhh_status='fail',
                      vhh_reason=f'SAbDab VHH链不唯一（{len(vhh_ids)}条）')
        return result, None
    antigen_rows = [row for row in rows if _metadata_present(row.get('antigen_chain'))]
    antigen_ids = sorted({chain for row in antigen_rows
                          for chain in _split_chain_ids(row.get('antigen_chain'))})
    if not antigen_ids:
        result.update(vhh_status='fail', vhh_reason='SAbDab未标注抗原链')
        return result, None
    antigen_types = {token.strip().lower() for row in antigen_rows
                     for token in str(row.get('antigen_type', '')).split('|') if token.strip()}
    if not antigen_types.intersection({'protein', 'peptide'}):
        result.update(vhh_status='fail', vhh_reason='SAbDab无protein/peptide抗原')
        return result, None

    author_vhh = vhh_ids[0]
    heavy = [chain for chain in chains if chain['name'] == author_vhh]
    if not heavy:
        author_matches = [chain for chain in chains if _author_chain(chain['name']) == author_vhh]
        if len(author_matches) == 1:
            heavy = author_matches
    if len(heavy) != 1:
        result.update(vhh_status='fail', vhh_reason='SAbDab VHH链在生物学装配中缺失或不唯一')
        return result, None
    anchor = heavy[0]
    observed = anchor['sequence']
    if len(observed) < 70:
        result.update(vhh_status='fail', vhh_reason='SAbDab VHH坐标序列过短（<70 aa）')
        return result, None
    try:
        cdrs = _aad()._annotate_sabdab_cdrs(observed)
    except (ValueError, RuntimeError) as exc:
        result.update(vhh_status='unknown', vhh_reason=f'SAbDab CDR-H3无法确定：{exc}')
        return result, None

    extra_ig = []
    antigen_set = set(antigen_ids)
    for chain in chains:
        author = _author_chain(chain['name'])
        if chain['name'] == anchor['name'] or author in antigen_set or chain['sequence'] == observed:
            continue
        is_ig, method = _aad()._ig_variable_domain(chain['sequence'])
        if is_ig:
            extra_ig.append(dict(chain=chain['name'], method=method))
    if extra_ig:
        result.update(
            vhh_status='fail',
            vhh_reason='SAbDab结构含未标注的额外Ig可变域',
            other_antibody_chains=[entry['chain'] for entry in extra_ig],
        )
        return result, None

    result.update(
        vhh_status='pass',
        vhh_reason='SAbDab单VHH链级标注 + 生物学装配核对 + CDR-H3定位',
        vhh_chain=anchor['name'],
        cdr1_sequences=([cdrs['cdr1']] if cdrs.get('cdr1') else []),
        cdr2_sequences=([cdrs['cdr2']] if cdrs.get('cdr2') else []),
        cdr3_lengths=[len(cdrs['cdr3'])],
        cdr3_sequences=[cdrs['cdr3']],
        cdr_annotation_method=cdrs.get('method', ''),
        sabdab_antigen_chains=antigen_ids,
    )
    anchor_name = anchor['name']
    return result, lambda a, b: (
        (a == anchor_name and _author_chain(b) in antigen_set)
        or (b == anchor_name and _author_chain(a) in antigen_set)
    )


def nano_features(task, chains, pdbid):
    result = dict(
        vhh_status='unknown', vhh_reason='缺少可验证链标注',
        vhh_chain='', cdr1_sequences=[], cdr2_sequences=[], cdr3_lengths=[],
        cdr3_sequences=[], cdr_annotation_method='', sabdab_antigen_chains=[],
        other_antibody_chains=[],
    )
    if task.get('subset') == 'sabdab_vhh':
        return sabdab_features(chains, pdbid)

    name = pathlib.PurePosixPath(task['member'] or task['path']).stem
    parent = str(pathlib.Path(task['path']).parent)
    row = _aad().ANNOTATIONS.get((parent, name))
    if row is None and not task['member']:
        row = _aad().ANNOTATIONS.get((str(pathlib.Path(task['path']).parent.parent), name))
    if row is not None:
        if row.get('TCR_Chain', '').lower() == 'true':
            result.update(vhh_status='fail', vhh_reason='SNAC 标记 TCR')
            return result, None
        heavy = [c for c in chains if c['name'] == row.get('Chain_VH')]
        if row.get('Chain_VL', '').strip() not in ('', 'nan', 'None') or any(c['name'] == 'L' for c in chains):
            result.update(vhh_status='fail', vhh_reason='含轻链/VH-VL')
            return result, None
        if len(heavy) != 1:
            result.update(vhh_status='fail', vhh_reason='H 链缺失或不唯一')
            return result, None
        seq = row.get('Sequence_VH', '')
        obs = heavy[0]['sequence']
        if not seq or not is_subsequence(obs, seq) or len(obs) < .7 * len(seq):
            result.update(vhh_reason='H 链与标注序列不匹配或覆盖不足')
            return result, None
        regions = literal(row.get('Region_Split_VH'), {})
        cdr1, cdr2, cdr3 = regions.get('cdr1', ''), regions.get('cdr2', ''), regions.get('cdr3', '')
        if cdr3:
            result.update(
                cdr1_sequences=([cdr1] if cdr1 else []),
                cdr2_sequences=([cdr2] if cdr2 else []),
                cdr3_lengths=[len(cdr3)], cdr3_sequences=[cdr3],
                cdr_annotation_method='snac_imgt_region_split',
            )
        extensions=len(regions.get('c_st',''))+len(regions.get('c_e',''))
        if extensions>20:
            result.update(vhh_status='unknown', vhh_reason=f'可变域外端部扩展{extensions}aa，需复核是否融合域')
        else:
            result.update(vhh_status='pass', vhh_reason='SNAC 非TCR单VHH标注 + H链序列核对；端部扩展不超过20aa',
                          vhh_chain=heavy[0]['name'])
        antigen = set(literal(row.get('Chain_Ag'), []))
        return result, lambda a, b: (a == heavy[0]['name'] and b in antigen) or (b == heavy[0]['name'] and a in antigen)

    records = _aad().PDB_ANNOTATIONS.get(pdbid, [])
    matches = []
    for chain in chains:
        obs = chain['sequence']
        found = [r for r in records if len(obs) >= 70 and len(obs) >= .7 * len(r['sequence']) and is_subsequence(obs, r['sequence'])]
        kinds = {r['kind'] for r in found}
        if len(kinds) == 1:
            matches.append((chain['name'], found[0]['kind'], {r['cdr3'] for r in found if r['cdr3']}))
        elif kinds:
            result['vhh_reason'] = '跨标注链类型冲突'
            return result, None
    vhh = [m for m in matches if m[1] == 'VHH']
    other = [m for m in matches if m[1] != 'VHH']
    if other:
        result.update(vhh_status='fail', vhh_reason='检出VH/VL/TCR标注序列')
    elif len(vhh) > 1:
        result.update(vhh_status='fail', vhh_reason='含多个VHH链副本（非单VHH条目）')
    elif len(vhh) == 1:
        result.update(vhh_status='candidate', vhh_reason='一条VHH匹配；其他链未独立排除免疫球蛋白域',
                      vhh_chain=vhh[0][0])
        source=_aad().CHAIN_ANNOTATIONS.get(pdbid)
        if source:
            names={c['name'] for c in chains}
            domains=lambda key:[x for x in source[key] if x.rsplit('_',1)[0] in names]
            hh,hl,hv=domains('Chain_VHH'),domains('Chain_VL'),domains('Chain_VH')
            if len(hh)==1 and not hl and set(hv)==set(hh) and hh[0].rsplit('_',1)[0]==vhh[0][0]:
                result.update(vhh_status='pass',vhh_reason='ASU0全链标注仅单VHH域 + 非TCR序列匹配')
            elif hl or len(hv)>1 or len(hh)>1:
                result.update(vhh_status='fail',vhh_reason='ASU0标注含额外VH/VL域')
    if vhh:
        unique = {next(iter(m[2])) for m in vhh if len(m[2]) == 1}
        if len(unique) == 1 and all(len(m[2]) == 1 for m in vhh):
            cdr = next(iter(unique))
            result.update(cdr3_lengths=[len(cdr)], cdr3_sequences=[cdr],
                          cdr_annotation_method='snac_transferred_annotation')
        elif len(unique) > 1:
            result['vhh_reason'] += '；多种CDR-H3，文件级长度未判定'
        vhhnames = {m[0] for m in vhh}
        return result, lambda a, b: (a in vhhnames) != (b in vhhnames)
    return result, None


def formal_source_by_pdb(rows):
    """Highest-priority source represented for each PDB, before QC/outcomes."""
    rank = {source: index for index, source in enumerate(_aad().FORMAL_SOURCE_PRIORITY)}
    represented = collections.defaultdict(set)
    for row in rows:
        pdb = str(row.get('pdb_id') or '').strip().upper()
        subset = str(row.get('subset') or '')
        if pdb and subset in rank:
            represented[pdb].add(subset)
    return {
        pdb: min(sources, key=lambda source: rank[source])
        for pdb, sources in represented.items()
    }


def formal_row_eligible(row, min_interface_residues=15):
    """The row-level QC gate used before formal graph construction/clustering."""
    if row.get('subset') not in _aad().FORMAL_VHH_SUBSETS:
        return False
    if row.get('valid') is not True:
        return False
    if int(row.get('missing_residues') or 0) > 0:
        return False
    if row.get('interface_status') != 'pass':
        return False
    maximum = row.get('max_contact_residues')
    if maximum is None or int(maximum) < int(min_interface_residues):
        return False
    if row.get('vhh_status') != 'pass':
        return False
    if row.get('structure_quality_status') != 'pass':
        return False
    return True


def formal_clustering_pdb_ids(rows, min_interface_residues=15):
    """PDB universe matching source precedence and formal row-level admission.

    Lower-priority representations never rescue a preferred source that fails
    QC. Excluded structures therefore cannot bridge otherwise independent
    Foldseek components.
    """
    preferred = formal_source_by_pdb(rows)
    out = set()
    for pdb, source in preferred.items():
        if source not in _aad().FORMAL_VHH_SUBSETS:
            continue
        if any(str(row.get('pdb_id') or '').strip().upper() == pdb
               and row.get('subset') == source
               and formal_row_eligible(row, min_interface_residues)
               for row in rows):
            out.add(pdb.lower())
    return sorted(out)

def pct(n,d,digits=1):
    return f'{n/d:.{digits}%}' if d else 'N/A'

def report(root, rows, ignored, archives, pairs, elapsed, destination):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['subset']].append(r)
    lines=['# 全数据集结构快速审计报告','',f'生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}。',f'数据目录：`{root}`。Gemmi {gemmi.__version__}；NumPy {np.__version__}。','', '## 统计口径与范围','',
    '- 有效文件：格式可解析，首模型含至少一个具有正占有率、有限坐标的氨基酸重原子残基；不等于完整结构或独立样本。忽略 `._` AppleDouble 资源文件。',
    '- 主链缺失：已观测氨基酸残基缺少 N、CA、C、O 任一原子；同名原子选最高占有率构象。完全未建模的残基不在分母内，本次不根据 SEQRES 补计。非蛋白链、水和游离配体不参与。',
    f'- VHH主界面：跨伙伴重原子严格距离 <{_aad().INTERFACE_CONTACT_CUTOFF_ANGSTROM:.1f} Å；统计两侧接触残基数之和。多链结构默认取最强链对；有VHH标注时仅比较VHH–已标注抗原链。DB5.5辅助配对继续使用CAPRI式5.0 Å接触定义。',
    '- 合格率是严格基础筛查率：有效、观测残基主链无缺失、可评估界面且接触≥15；分母为有效文件。纳米专区的“VHH严格通过率”另列，不混同基础物理合格率。',
    '- DB5.5 的单独 receptor/ligand 文件只做格式与主链检查；界面按 `_r_b`+`_l_b` 结合态坐标配对统计，不对未结合态强行叠合。',
    '- 快速模式只计算每个文件首模型。CAPRI 多模型 PDB 仅读至首个 ENDMDL，后续模型既未解析也未做完整性验证；本报告不是全部 decoy 的质量分布。',
    '- SNAC 主表 snac_db = curated_structures/nb_complexes（ZIP 内直接读）；nb_unbound 和 benchmark/nb_complexes 单列。其他 SNAC ZIP 只登记、不解析内部结构；所有松散 .pdb/.cif/.cif.gz 均已纳入。',
    '- CDR-H3：SNAC 使用自身 IMGT Region_Split_VH.cdr3；SAbDab 使用自身 Hchain 元数据定位VHH后进行 IMGT/保守锚点 CDR-H3 定位，并逐条记录 cdr_annotation_method。分箱为 <12、12–15、≥16，避免16 aa重复计数。',
    '- 分辨率：优先取结构文件自带值；文件未记录时按 PDB ID 回落到整理元数据（SNAC curation summary 的 Resolution 列、SAbDab 汇总表的 resolution 列），逐行记录 resolution_source。一个字段列出多个值时取最差（最大）值。流水线工作目录（external_vhh）下的文件不参与，本报告列出实际使用的元数据文件及其哈希。仍然查不到分辨率的条目按 unknown_resolution 排除，阈值不变。',
    '- VHH通过 = SNAC非TCR单VHH来源标注、唯一H链、无L链、H链序列覆盖≥70%且与标注一致；或SAbDab链级summary明确唯一Hchain、无Lchain/scFv、具有protein/peptide抗原，并在生物学装配中核对VHH链、CDR-H3和额外Ig可变域。SNAC与SAbDab标注独立读取，SAbDab不得借用同PDB的SNAC标签。未知/候选不得当作合格。','',
    '## 核心子集规模与基础质量','', '| 子集 | 结构文件 | 有效 | 解析/坐标失败 | 有主链缺失文件（占有效） | 缺原子残基/观测残基 | 可评估界面 | 弱界面 | 基础合格/有效 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    order=['train_rcsb','sabdab_vhh','snac_db','test_db55']
    def summary(g):
        rr=groups[g];v=[r for r in rr if r['valid']];m=sum(r['missing_residues']>0 for r in v);nr=sum(r['residues'] for r in v);nm=sum(r['missing_residues'] for r in v); ev=sum(r['interface_status']!='not_applicable' for r in v);w=sum(r['interface_status']=='weak' for r in v);good=sum(r['missing_residues']==0 and r['interface_status']=='pass' for r in v)
        quality=f'{good}/{len(v)} ({pct(good,len(v))})' if g!='test_db55' else '见配对统计'
        if g.endswith('nb_unbound'):quality='N/A（未结合单链）'
        return f'| {g} | {len(rr)} | {len(v)} | {len(rr)-len(v)} | {m} ({pct(m,len(v))}) | {nm}/{nr} ({pct(nm,nr,3)}) | {ev} | {w} | {quality} |'
    lines += [summary(g) for g in order]
    lines += ['', '## 非物理重原子重叠筛查', '',
              f'- 门槛：首模型最强许可蛋白链对的不同残基重原子中心距 <{_aad().MIN_INTERRESIDUE_HEAVY_DISTANCE_ANGSTROM:g} Å；同残基原子对不计。该绝对下限只筛明显坐标重叠，不是 MolProbity clashscore，也不筛生成的氢或候选 rotamer。',
              '| 子集 | 有效且可评估界面 | 距离门槛排除 | 重叠原子对 |',
              '|---|---:|---:|---:|']
    for g in ['snac_db','sabdab_vhh']:
        eligible=[r for r in groups[g] if r['valid'] and r.get('pairs')]
        excluded=[r for r in eligible if int(r.get('interresidue_heavy_overlap_count') or 0)>0]
        lines.append(f'| {g} | {len(eligible)} | {len(excluded)} | '
                     f'{sum(int(r.get("interresidue_heavy_overlap_count") or 0) for r in eligible)} |')
    lines += ['', '逐结构最近原子对、距离和计数见 `data_audit_details.csv` / `data_audit_details.jsonl`。', '']
    validpairs=[p for p in pairs if p['valid']];weakpairs=[p for p in validpairs if p['interface_status']=='weak']
    lookup={r['path']:r for r in rows if r['subset']=='test_db55'}
    paired_good=sum(p['interface_status']=='pass' and all(lookup.get(p[k],{}).get('valid') and lookup[p[k]]['missing_residues']==0 for k in ('receptor','ligand')) for p in validpairs)
    lines += ['',f'DB5.5：发现 {len(pairs)} 个结合态配对，{len(validpairs)} 个成功评估，{len(weakpairs)} 个界面接触残基<15；界面通过率 {pct(len(validpairs)-len(weakpairs),len(validpairs))}。同时满足两侧观测残基主链完整、界面通过的配对为 {paired_good}/{len(validpairs)}（基础合格率 {pct(paired_good,len(validpairs))}）。', '']
    # After the core table, never between its header and its rows.
    if _aad().RESOLUTION_SOURCE_FILES:
        lines += ['## 分辨率元数据来源','', '| 文件 | 类型 | SHA-256 |','|---|---|---|']
        lines += [f'| `{f["path"]}` | {f["kind"]} | `{f["sha256"]}` |' for f in _aad().RESOLUTION_SOURCE_FILES]
        lines += ['']
    lines += ['## 纳米抗体身份与 CDR-H3','', '| 子集 | 有效 | VHH严格通过 | 单VHH候选 | 不满足单VHH条件 | 未判定 | 严格通过率 |','|---|---:|---:|---:|---:|---:|---:|']
    for g in ['sabdab_vhh','snac_db']:
        v=[r for r in groups[g] if r['valid']];c=collections.Counter(r['vhh_status'] for r in v)
        lines.append(f'| {g} | {len(v)} | {c["pass"]} | {c["candidate"]} | {c["fail"]} | {c["unknown"]} | {pct(c["pass"],len(v))} |')
    lines += ['', '| 子集/口径 | 可判定长度文件 | <12 aa | 12–15 aa | ≥16 aa | 长度未判定 |','|---|---:|---:|---:|---:|---:|']
    for g in ['sabdab_vhh','snac_db']:
        for strict in [False,True]:
            v=[r for r in groups[g] if r['valid'] and (not strict or r['vhh_status']=='pass')];lens=[r['cdr3_lengths'][0] for r in v if len(r['cdr3_lengths'])==1];bins=[sum(x<12 for x in lens),sum(12<=x<16 for x in lens),sum(x>=16 for x in lens)]
            lines.append(f'| {g}/'+('严格VHH' if strict else '全部可注释文件')+f' | {len(lens)} | '+' | '.join(f'{n} ({pct(n,len(lens))})' for n in bins)+f' | {len(v)-len(lens)} |')
    lines += ['', '百分比分母为该行可判定长度的文件数；相同CDR的多链副本在文件级只计一次，不同CDR并存则不强行赋予单一长度。','', '## 其余松散结构与补充子集','', '| 子集 | 结构文件 | 有效 | 解析/坐标失败 | 有主链缺失文件（占有效） | 缺原子残基/观测残基 | 可评估界面 | 弱界面 | 基础合格/有效 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines += [summary(g) for g in sorted(groups) if g not in order]
    lines += ['', f'忽略 AppleDouble 资源文件 {len(ignored)} 个；首模型审计且检测到 MODEL 标记/多个模型的文件 {sum(r["models_first_only"] for r in rows)} 个。',f'兼容读取旧版PDB尾部字段的文件 {sum(r.get("legacy_pdb_tail",False) for r in rows)} 个：仅在电荷字段解析失败时忽略第67列及之后的旧编号，保留坐标/占有率/B因子，由原子名推断元素；不修改源文件。','', '## 压缩包覆盖范围','', '| 压缩包 | 内部结构文件 | 本次解析 |','|---|---:|---|']
    lines += [f'| {a["path"]} | {a["structures"]} | {"是（或已解压文件去重）" if a["audited"] else "否，仅登记"} |' for a in archives]
    lines += ['', '## 格式破损、无有效蛋白坐标或疑似弱界面清单','', '完整清单如下；主链缺失和VHH不符合条件的逐条记录另见 `data_audit_details.csv` / `data_audit_details.jsonl`。','', '| 子集 | PDB/条目 | 异常 | 文件/ZIP成员 |','|---|---|---|---|']
    anomalies=0
    for r in rows:
        if not r['valid'] or r['interface_status']=='weak':
            msg=r['error'] if not r['valid'] else f'最强界面仅{r["max_contact_residues"]}个接触残基'
            lines.append(f'| {r["subset"]} | {r.get("pdb_id", "未知")} | {msg.replace(chr(124),"/")} | `{r["id"]}` |');anomalies+=1
    for p in pairs:
        if not p['valid'] or p.get('interface_status')=='weak':
            lines.append(f'| test_db55 配对 | {p["id"]} | {p["error"] or str(p["contact_residues"])+"个接触残基"} | `{p["receptor"]}` + `{p["ligand"]}` |');anomalies+=1
    if not anomalies:lines.append('| — | — | 无 | — |')
    lines += ['', '## 可复现性与限制','', '- 逐文件结果：`data_audit_details.csv`、`data_audit_details.jsonl`；DB5.5配对：`data_audit_db55_pairs.json`；范围清单：`data_audit_inventory.json`。', '- 本次不去重、不划分训练集/测试集、不判断跨库泄漏、不生成生物学装配、不做能量松弛；目录名train/test仅为用户指定用途映射。', '- 原子缺失和小界面阈值属于初筛，不等同实验结构质量、亲和力或生物学真实性。单链/无合适抗原链为界面不适用，不标成伪复合物。', '- 解析实现参考：[Gemmi 官方接口](https://project-gemmi.github.io/python-api/gemmi.html)；SNAC链命名、TCR标识、IMGT分区依据本地README和CSV标注。']
    destination.write_text('\n'.join(lines)+'\n',encoding='utf-8')
