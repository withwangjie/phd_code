#!/usr/bin/env python3
"""Build the frozen Foldseek pair table from antigen chains only.

Structure clusters describe antigen families. Every VHH, VH/VL and TCR
variable domain has the same immunoglobulin fold, so antibody chains would
link almost every complex into one single-linkage component. This module
therefore keeps, for each PDB of the clustering universe, only its
non-antibody protein chains, runs an all-versus-all Foldseek search and writes
``query<TAB>target<TAB>mintmscore`` with the header ``build_independence_cluster_map.py``
requires.

Scores are symmetric (PROTOCOL_AMENDMENTS.md A11). Foldseek's ``qtmscore`` is
normalized by the query chain alone, so a short chain (a ~57-residue helix
such as a G-protein gamma subunit) scores high against any protein holding a
similar helix; under single linkage such chains joined 80% of the study into
one component. A chain pair therefore counts only through
``min(qtmscore(q->t), qtmscore(t->q))``, the TM-score normalized by the longer
chain, which requires the alignment to cover both chains: the structural
counterpart of the antigen sequence rule's length coverage. A PDB pair takes
the maximum of that symmetric score over its chain pairs.

A chain annotated as antigen (SNAC ``Chain_Ag``, SAbDab antigen chains of
external entries) is always kept. Otherwise antibody chains are recognised
by, in order:
  1. SNAC/SAbDab annotation: the chain sequence matches an annotated VH, VL,
     VHH or TCR sequence of that PDB (the audit's rule: observed >= 70
     residues, >= 70% of the annotated length, subsequence);
  2. SAbDab chain IDs for external candidates;
  3. an immunoglobulin variable-domain detector: ANARCI when installed,
     otherwise the conserved V-domain anchors (Cys ~IMGT 23, Trp ~41,
     Cys ~104 and the J-region [WF]-G-x-G of FR4).
The method is recorded per chain.

Chains shorter than ``--min-chain-length`` residues are not searched, because
peptides have no structure family. A PDB with no remaining antigen chain gets
one explicit self row (TM-score 1.0). Its structure has no antigen-family
relation, so it can only be a singleton, and it is listed under ``self_only``
in the manifest. A PDB whose antigen chains Foldseek returns no hit for makes
the build fail unless ``--allow-missing-hits`` is given. Sequence-level
isolation still applies to all PDBs.
"""
from __future__ import annotations
from nanoqc.common.device_errors import raise_if_resource_error
import concurrent.futures
import multiprocessing as mp

import argparse
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import gemmi

import nanoqc.data.audit_all_datasets as audit
from nanoqc.common.repo_io import sha256_file as sha256
from nanoqc.data.build_independence_cluster_map import norm_id

MIN_CHAIN_LENGTH = 20
# Exhaustive all-versus-all; E <= 10 bounds the output (-e inf would write
# every pair, N^2 rows). Pairs with TM-score >= 0.5 are expected to have
# E <= 10; override with --foldseek-arg when needed.
FOLDSEEK_ARGS = ("--exhaustive-search", "1", "-e", "10")
# Symmetric chain-pair TM-score, normalized by the longer chain (A11).
SCORE_FIELD = "mintmscore"
_FR4 = re.compile(r"[WF]G.G")


def chain_sequences(structure) -> list[tuple[str, str]]:
    """(chain name, one-letter sequence) of every protein chain in model 1."""
    out = []
    for chain in structure[0]:
        sequence = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper()
                           for r in chain if gemmi.find_tabulated_residue(r.name).is_amino_acid())
        if sequence:
            out.append((chain.name, sequence))
    return out


def ig_variable_domain_by_motif(sequence: str) -> bool:
    """Conserved V-domain anchors: C(23) .. W(41) .. C(104) .. [WF]G.G (FR4)."""
    for first in (i for i, aa in enumerate(sequence) if aa == "C"):
        if "W" not in sequence[first + 10:first + 21]:
            continue
        for second in (j for j in range(first + 60, min(first + 86, len(sequence))) if sequence[j] == "C"):
            if _FR4.search(sequence[second + 4:second + 44]):
                return True
    return False


def ig_variable_domain(sequence: str) -> tuple[bool, str]:
    try:
        from anarci import anarci  # optional dependency
    except ImportError:
        return ig_variable_domain_by_motif(sequence), "v_domain_motif"
    numbering, _, _ = anarci([("chain", sequence)], scheme="imgt", output=False)
    return bool(numbering and numbering[0]), "anarci"


def annotated_antibody(pdb: str, sequence: str) -> bool:
    """The audit's annotation match (nano_features): observed chain within an annotated Ig sequence."""
    return any(len(sequence) >= 70 and len(sequence) >= .7 * len(record["sequence"])
               and audit.is_subsequence(sequence, record["sequence"])
               for record in audit.PDB_ANNOTATIONS.get(pdb.upper(), []))


def annotated_antigen_chains(source: dict) -> set[str]:
    """SNAC ``Chain_Ag`` of a curated complex file, found the way the audit finds it."""
    name = Path(source.get("member") or source["path"]).stem
    parent = Path(source["path"]).parent
    row = audit.ANNOTATIONS.get((str(parent), name))
    if row is None and not source.get("member"):
        row = audit.ANNOTATIONS.get((str(parent.parent), name))
    return set(audit.literal(row.get("Chain_Ag"), [])) if row else set()


def audit_sources(audit_jsonl: Path, *, formal_only: bool = False,
                  min_interface_residues: int = 15) -> dict[str, list[dict]]:
    """Readable audited structure files per four-character PDB ID (DB5.5: bound files only).

    IDs whose every file failed the audit's parse map to an empty list.
    """
    sources: dict[str, list[dict]] = defaultdict(list)
    for line in _iter_lines(audit_jsonl):
        if not line.strip():
            continue
        row = json.loads(line)
        pdb = str(row.get("pdb_id", "")).strip().lower()
        if not re.fullmatch(r"[a-z0-9]{4}", pdb):
            continue
        name = Path(row.get("member") or row["path"]).name.lower()
        if row.get("subset") == "test_db55" and "_b." not in name:
            continue
        sources.setdefault(pdb, [])
        if formal_only and not audit.formal_row_eligible(row, min_interface_residues):
            continue
        if not row.get("valid", True):
            continue
        sources[pdb].append(dict(
            path=row["path"], member=row.get("member", ""), subset=row.get("subset", ""),
            id=row.get("id", ""), source_structure_sha256=row.get("source_structure_sha256", ""),
        ))
    return sources


def antigen_structure(pdb: str, sources: Iterable[dict], sabdab_antibody_chains: Iterable[str],
                      min_length: int, sabdab_antigen_chains: Iterable[str] = ()) -> tuple[Optional[gemmi.Structure], dict]:
    """One structure holding the PDB's non-antibody chains, and the per-chain record."""
    sources = list(sources)
    sabdab = set(sabdab_antibody_chains)
    uses_internal_sabdab = any(source.get("subset") == "sabdab_vhh" for source in sources)
    internal_sabdab_antibody, internal_sabdab_antigen = (
        audit.sabdab_chain_metadata(pdb) if uses_internal_sabdab else ([], [])
    )
    sabdab.update(internal_sabdab_antibody)
    internal_sabdab_antigen = set(internal_sabdab_antigen)
    model = gemmi.Model("1")
    kept_sequences: dict[str, str] = {}
    chains = []
    unreadable = []
    for source in sources:
        if source.get("subset") in audit.FORMAL_VHH_SUBSETS:
            expected = str(source.get("source_structure_sha256") or "")
            if not expected:
                raise ValueError(f"{source.get('id') or source['path']}: audited raw-structure SHA-256 missing")
            actual = audit.task_source_sha256(dict(source))
            if actual != expected:
                raise ValueError(
                    f"{source.get('id') or source['path']}: raw structure changed since data audit "
                    f"(expected {expected}, observed {actual})"
                )
        try:
            structure, _ = audit._read_raw_structure(dict(source))
        except Exception as exc:
            raise_if_resource_error(exc, stage_hint="Foldseek structure preparation")
            unreadable.append(dict(source=source.get("id") or source["path"], error=f"{type(exc).__name__}: {exc}"))
            continue
        antigen_annotated = (annotated_antigen_chains(source)
                             | internal_sabdab_antigen
                             | set(sabdab_antigen_chains))
        while len(structure) > 1:
            del structure[1]
        structure.setup_entities()
        sequences = dict(chain_sequences(structure))
        for chain in structure[0]:
            sequence = sequences.get(chain.name, "")
            if not sequence:
                continue
            record = dict(source=source.get("id") or source["path"], chain=chain.name, length=len(sequence))
            if chain.name in antigen_annotated:
                record.update(role="antigen", method="antigen_annotation")
            elif source.get("subset") == "snac_db" and annotated_antibody(pdb, sequence):
                record.update(role="antibody", method="annotation")
            elif chain.name in sabdab:
                record.update(role="antibody", method="sabdab_chain_id")
            else:
                is_ig, method = ig_variable_domain(sequence)
                record.update(role="antibody" if is_ig else "antigen", method=method)
            if record["role"] == "antigen" and len(sequence) < min_length:
                record.update(role="skipped", method=f"shorter_than_{min_length}")
            if record["role"] == "antigen":
                if kept_sequences.get(chain.name) == sequence:
                    record.update(role="duplicate", method="same_chain_other_file")
                else:
                    # Foldseek appends the chain name to the entry; keep it parseable (<=4 alnum).
                    base = chain.name if re.fullmatch(r"[A-Za-z0-9]{1,3}", chain.name) else "X"
                    name, suffix = base, 2
                    while name in kept_sequences or not re.fullmatch(r"[A-Za-z0-9]{1,4}", name):
                        if len(f"{base}{suffix}") <= 4:
                            name = f"{base}{suffix}"
                        else:
                            name = f"C{suffix}"
                        if suffix > 999:
                            raise RuntimeError(f"Exhausted Foldseek 4-char chain aliases for {pdb}:{chain.name}")
                        suffix += 1
                    copy = chain.clone()
                    copy.name = name
                    model.add_chain(copy)
                    kept_sequences[name] = sequence
                    record["written_as"] = name
            chains.append(record)
    if not len(model):
        return None, dict(chains=chains, unreadable=unreadable)
    out = gemmi.Structure()
    out.add_model(model)
    out.setup_entities()
    return out, dict(chains=chains, unreadable=unreadable)


def _iter_lines(path: Path):
    """Stream a text file's lines; these ledgers hold one row per structure (A38)."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            yield line


def _parse_foldseek_directed(raw: Path) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    directed: dict[tuple[str, str], float] = {}
    reverse_from_row: dict[tuple[str, str], float] = {}
    with Path(raw).open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.split("\t")
            if len(fields) < 3 or not line.strip():
                continue
            q, t = fields[0].strip(), fields[1].strip()
            qtm = float(fields[2])
            directed[(q, t)] = max(qtm, directed.get((q, t), 0.0))
            if len(fields) >= 4 and fields[3].strip():
                ttm = float(fields[3])
                reverse_from_row[(t, q)] = max(ttm, reverse_from_row.get((t, q), 0.0))
    for k, v in reverse_from_row.items():
        if k not in directed:
            directed[k] = v
    return directed, reverse_from_row


def symmetric_pdb_scores(raw: Path) -> tuple[dict[tuple[str, str], float], set[str]]:
    """PDB-pair scores from chain-level Foldseek rows, and every PDB with any hit.

    Uses both ``qtmscore`` and ``ttmscore`` when available so asymmetric E-value
    drops do not zero out valid structural links.
    """
    directed, _ = _parse_foldseek_directed(raw)
    best: dict[tuple[str, str], float] = {}
    seen: set[str] = set()
    for (query, target), score in directed.items():
        pair = (norm_id(query), norm_id(target))
        seen.update(pair)
        reverse = directed.get((target, query))
        if reverse is None:
            continue
        best[pair] = max(min(score, reverse), best.get(pair, 0.0))
    return best, seen


def symmetric_and_domain_pdb_scores(
    raw: Path,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], set[str]]:
    """Return ``(best_mintm, best_maxtm, seen)`` across chain pairs per PDB pair (H4 fix)."""
    directed, _ = _parse_foldseek_directed(raw)
    best_min: dict[tuple[str, str], float] = {}
    best_max: dict[tuple[str, str], float] = {}
    seen: set[str] = set()
    for (query, target), score in directed.items():
        pair = (norm_id(query), norm_id(target))
        seen.update(pair)
        best_max[pair] = max(score, best_max.get(pair, 0.0))
        reverse = directed.get((target, query))
        if reverse is not None:
            best_min[pair] = max(min(score, reverse), best_min.get(pair, 0.0))
            best_max[pair] = max(reverse, best_max.get(pair, 0.0))
    return best_min, best_max, seen


def resolve_foldseek(value: str) -> str:
    """The Foldseek executable, or a message naming what was found instead."""
    path = Path(value)
    if os.name == "nt" and path.is_file() and path.suffix.lower() not in (".exe", ".cmd", ".bat", ".com"):
        raise SystemExit(f"--foldseek {value} is not a Windows executable")
    located = shutil.which(value)
    if located:
        return located
    if path.is_dir():
        for candidate in (path / "bin" / "foldseek", path / "foldseek"):
            variants = ([candidate.with_suffix(ext) for ext in (".exe", ".cmd", ".bat", ".com")]
                        if os.name == "nt" else [candidate])
            for executable in variants:
                if executable.is_file() and os.access(executable, os.X_OK):
                    return str(executable.resolve())
        raise SystemExit(f"--foldseek {value} is a directory; pass the executable, e.g. {path / 'bin' / 'foldseek'}")
    if not path.exists():
        raise SystemExit(f"--foldseek {value} not found; pass the executable's path or put it on PATH")
    if not os.access(path, os.X_OK):
        raise SystemExit(f"--foldseek {value} is not executable; chmod +x it")
    return str(path.resolve())


def run_foldseek(foldseek: str, input_dir: Path, work: Path, entries: int, threads: int,
                 extra: Sequence[str]) -> Path:
    raw = work / "foldseek_raw.m8"
    tmp = work / "foldseek_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    command = [foldseek, "easy-search", str(input_dir), str(input_dir), str(raw), str(tmp),
               *extra, "--max-seqs", str(max(entries, 1)), "--threads", str(threads),
               "--format-output", "query,target,qtmscore,ttmscore"]
    print("[build_foldseek_pairs] " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return raw


def search_inputs(input_dir: Path) -> dict[str, str]:
    """Bind a Foldseek search to the exact antigen structure files it searched."""
    return {path.name: sha256(path) for path in sorted(input_dir.glob("*.cif"))}


def raw_binding_path(raw: Path) -> Path:
    return raw.with_suffix(".inputs.json")


def verify_reused_raw(raw: Path, inputs: dict[str, str], options: Sequence[str]) -> dict:
    binding_path = raw_binding_path(raw)
    if not binding_path.is_file():
        raise SystemExit(f"Cannot reuse {raw}: search input binding is missing ({binding_path}); rerun Foldseek")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    if (binding.get("schema") != "foldseek_search_inputs_v1"
            or binding.get("antigen_structure_sha256") != inputs
            or binding.get("search_options") != list(options)
            or binding.get("raw_output_sha256") != sha256(raw)):
        raise SystemExit("Cannot reuse Foldseek output: antigen inputs, search options or raw output changed; "
                         "rerun Foldseek without --reuse-raw")
    return binding


def _prepare_antigen_worker(task: tuple) -> tuple[str, dict, bool, int]:
    pdb,pdb_sources,antibody_chains,antigen_chains,min_chain_length,input_dir=task
    structure,record=antigen_structure(
        pdb,pdb_sources,antibody_chains,min_chain_length,antigen_chains)
    if structure is None:
        record["self_only_reason"]=("no_readable_structure" if not record["chains"]
                                    else "no_antigen_chain_for_structure_search")
        return pdb,record,True,0
    structure.make_mmcif_document().write_file(str(input_dir/f"{pdb}.cif"))
    return pdb,record,False,len(structure[0])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", type=Path, required=True, help="One PDB ID per line (foldseek_universe.txt)")
    parser.add_argument("--audit-dir", type=Path, required=True, help="Directory with data_audit_details.jsonl")
    parser.add_argument("--data-root", type=Path, required=True, help="Raw data root (SNAC/SAbDab annotations)")
    parser.add_argument("--external-candidates", type=Path, default=None,
                        help="candidates.json from select_external_vhh_candidates.py")
    parser.add_argument("--external-structures", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True, help="Pair table to write (pair_tsv)")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--foldseek", default="foldseek")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prepare-workers", type=int, default=1,
                        help="Spawned CPU processes for independent antigen input structures.")
    parser.add_argument("--foldseek-arg", action="append", default=None,
                        help=f"Replaces the default search options {' '.join(FOLDSEEK_ARGS)} (repeatable)")
    parser.add_argument("--min-chain-length", type=int, default=MIN_CHAIN_LENGTH)
    parser.add_argument("--min-interface-residues", type=int, default=15,
                        help="Must match queue_freeze.graph_build.min_interface_residues")
    parser.add_argument("--domain-tm-threshold", type=float, default=0.70,
                        help="H4 sub-domain gate: promote one-way/domain hits with max(qtm,ttm) >= threshold to 0.50")
    parser.add_argument("--allow-missing-hits", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing pair table")
    parser.add_argument("--reuse-raw", type=Path, default=None,
                        help="Score an existing foldseek_raw.m8 of the same antigen chains instead of searching")
    args = parser.parse_args(argv)
    if args.prepare_workers < 1:
        parser.error("--prepare-workers must be positive")
    # Fail before building thousands of antigen structures, not after.
    args.foldseek = resolve_foldseek(args.foldseek)
    if args.reuse_raw is not None and not args.reuse_raw.is_file():
        raise SystemExit(f"--reuse-raw {args.reuse_raw} not found")

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; the pair table is frozen once used (pass --force to rebuild)")
    universe = sorted({line.strip().lower() for line in args.universe.read_text(encoding="utf-8").splitlines()
                       if line.strip()})
    if not universe:
        raise SystemExit("Foldseek universe is empty")
    audit.load_annotations(args.data_root.resolve())
    audit_jsonl = args.audit_dir / "data_audit_details.jsonl"
    ledger_rows = [json.loads(line) for line in _iter_lines(audit_jsonl)
                   if line.strip()]
    preferred_source = audit.formal_source_by_pdb(ledger_rows)
    sources = audit_sources(
        audit_jsonl, formal_only=True, min_interface_residues=args.min_interface_residues)
    external: dict[str, dict] = {}
    if args.external_candidates is not None:
        payload = json.loads(args.external_candidates.read_text(encoding="utf-8"))
        external = {c["pdb_id"]: c for c in payload["candidates"] if c.get("selected")}
    if external and args.external_structures is None:
        raise SystemExit("--external-structures is required with --external-candidates")

    from nanoqc.data.audit_external_vhh_independence import source_structure_for_pdb
    input_dir = args.work_dir / "antigen_structures"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True)
    records, self_only, entries = {}, [], 0
    preparation_tasks=[]
    for pdb in universe:
        pdb_sources = list(sources.get(pdb, []))
        antibody_chains: list[str] = []
        antigen_chains: list[str] = []
        if pdb not in external:
            preferred = preferred_source.get(pdb.upper())
            if preferred not in audit.FORMAL_VHH_SUBSETS:
                raise SystemExit(f"Universe PDB {pdb} has no preferred formal VHH source")
            pdb_sources = [source for source in pdb_sources if source.get("subset") == preferred]
            if not pdb_sources:
                raise SystemExit(
                    f"Universe PDB {pdb} has no QC-eligible structure from preferred source {preferred}")
        if pdb in external:
            path = source_structure_for_pdb(args.external_structures, pdb)
            pdb_sources = [dict(path=str(path), member="", subset="external_vhh", id=str(path))]
            antibody_chains = list(external[pdb].get("vhh_chains") or [external[pdb]["vhh_chain"]])
            antigen_chains = list(external[pdb].get("sabdab_antigen_chains") or [])
        if pdb not in sources and pdb not in external:
            raise SystemExit(f"No audited or external structure for universe PDB {pdb}")
        preparation_tasks.append((pdb,pdb_sources,antibody_chains,antigen_chains,
                                  args.min_chain_length,input_dir))
    if args.prepare_workers==1:
        prepared=map(_prepare_antigen_worker,preparation_tasks)
        prepared=list(prepared)
    else:
        # The parent already loaded the annotations; re-reading them per worker
        # would walk the whole data root once per process (A36).
        with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(args.prepare_workers,len(preparation_tasks)),
                mp_context=mp.get_context("spawn"),initializer=audit.install_annotations,
                initargs=(audit.annotation_snapshot(),)) as pool:
            prepared=list(pool.map(_prepare_antigen_worker,preparation_tasks))
    for pdb,record,is_self_only,chain_count in prepared:
        if is_self_only:
            self_only.append(pdb)
        entries += chain_count
        records[pdb] = record
    if entries == 0:
        raise SystemExit("No antigen chains to search")

    inputs = search_inputs(input_dir)
    options = list(args.foldseek_arg or FOLDSEEK_ARGS)
    if args.reuse_raw is not None:
        raw = args.reuse_raw
        binding = verify_reused_raw(raw, inputs, options)
        print(f"[build_foldseek_pairs] reusing the Foldseek search {raw} (no new search)", flush=True)
    else:
        raw = run_foldseek(args.foldseek, input_dir, args.work_dir, entries, args.threads, options)
        version = subprocess.run([args.foldseek, "version"], capture_output=True, text=True, check=False).stdout.strip()
        binding = dict(schema="foldseek_search_inputs_v1", antigen_structure_sha256=inputs,
                       search_options=options, raw_output_sha256=sha256(raw), foldseek_version=version or None)
        raw_binding_path(raw).write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    best_min, best_max, seen = symmetric_and_domain_pdb_scores(raw)
    best = dict(best_min)
    domain_promoted = 0
    for pair, max_tm in best_max.items():
        if max_tm >= args.domain_tm_threshold and best.get(pair, 0.0) < 0.50:
            best[pair] = 0.50
            domain_promoted += 1
    unknown = sorted(seen - set(universe))
    if unknown:
        raise SystemExit(f"Foldseek returned entries outside the universe: {unknown[:10]}")
    searched = [pdb for pdb in universe if pdb not in self_only]
    stray = sorted(seen - set(searched))
    if stray:
        raise SystemExit(f"Foldseek output has hits for PDBs with no searched antigen chain: {stray[:10]} "
                         "(a --reuse-raw file from different inputs?)")
    missing = sorted(set(searched) - seen)
    if missing and not args.allow_missing_hits:
        raise SystemExit(f"Foldseek returned no hit (not even self) for {len(missing)} PDB(s): {missing[:20]}; "
                         "inspect them or pass --allow-missing-hits")
    for pdb in missing:
        records[pdb]["self_only_reason"] = "no_foldseek_hit"
    for pdb in self_only + missing:
        best[(pdb, pdb)] = 1.0
        best_max[(pdb, pdb)] = 1.0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write(f"query\ttarget\t{SCORE_FIELD}\tmaxtmscore\traw_mintmscore\n")
        for (query, target), score in sorted(best.items()):
            raw_min = best_min.get((query, target), 0.0)
            max_tm = best_max.get((query, target), score)
            handle.write(f"{query}\t{target}\t{score:.4f}\t{max_tm:.4f}\t{raw_min:.4f}\n")
    version = binding["foldseek_version"]
    manifest = dict(
        schema="foldseek_pairs_v1", pair_table=str(args.out.resolve()), pair_table_sha256=sha256(args.out),
        audit_ledger_sha256=sha256(audit_jsonl),
        raw_output_sha256=sha256(raw), foldseek_version=version,
        foldseek_options=options, score=SCORE_FIELD,
        domain_tm_threshold=args.domain_tm_threshold,
        domain_promoted_pairs=domain_promoted,
        score_rule=(
            "PDB pair: max over chain pairs of min(qtmscore, ttmscore), promoted to 0.50 when "
            f"max(qtmscore, ttmscore) >= {args.domain_tm_threshold:.2f} (H4 sub-domain guard)"
        ),
        raw_output=str(Path(raw).resolve()), reused_raw_output=args.reuse_raw is not None,
        raw_input_binding_sha256=sha256(raw_binding_path(raw)),
        min_chain_length=args.min_chain_length,
        min_interface_residues=args.min_interface_residues,
        universe_size=len(universe),
        universe_sha256=sha256(args.universe), searched_pdbs=len(searched), chains_searched=entries,
        self_only=sorted(self_only + missing), allow_missing_hits=bool(args.allow_missing_hits),
        external_candidates_sha256=(sha256(args.external_candidates) if args.external_candidates else None),
        per_pdb=records,
    )
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[build_foldseek_pairs] {len(best)} pair rows over {len(universe)} PDBs "
          f"({len(self_only)} without antigen chain, {len(missing)} without hit) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
