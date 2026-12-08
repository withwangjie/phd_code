"""External VHH candidate selection and graph construction."""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_vhh_fixtures import (  # noqa: E402,F401
    FAKE_FOLDSEEK,
    OTHER_VHH,
    THREE,
    VHH,
    VHH_TAIL,
    _atoms,
    _complex_pdb,
    _install_fake_anarci,
    _sabdab,
    _write_fake_anarci_module,
)
from nanoqc.data import build_external_vhh_graphs as ext  # noqa: E402
from nanoqc.data import prepare_external_vhh as prep  # noqa: E402
from nanoqc.data import select_external_vhh_candidates as sel  # noqa: E402

def test_cdr3_is_located_between_imgt_anchor_motifs():
    assert ext.cdr3_by_motif(VHH_TAIL) == "AAGRYGSSWYPDSYDY"
    with pytest.raises(ValueError, match="FR4"):
        ext.cdr3_by_motif("QVQLVESGGGLVQAGGSLRLSCAAS")


def test_optional_anarci_numbering_is_used_when_installed(monkeypatch):
    import sys
    import types

    numbered = [((n, " "), aa) for n, aa in zip(range(1, 129), VHH_TAIL)]
    fake = types.ModuleType("anarci")
    fake.anarci = lambda seqs, scheme, output: ([[(numbered, 0, 0)]], None, None)
    monkeypatch.setitem(sys.modules, "anarci", fake)
    cdrs = ext.annotate_cdrs(VHH_TAIL)
    assert cdrs["method"] == "anarci_imgt"
    assert cdrs["cdr3"] == VHH_TAIL[104:117] and cdrs["cdr1"] == VHH_TAIL[26:38]


def test_formal_anarci_numbering_fails_closed_when_dependency_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "anarci", None)
    with pytest.raises(RuntimeError, match="ANARCI is required"):
        ext.annotate_cdrs(VHH_TAIL, require_anarci=True)

def test_external_complex_builds_a_verified_v18_graph(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "anarci", None)  # force the motif fallback
    from nanoqc.data.audit_external_vhh_independence import graph_sequences
    structures = tmp_path / "structures"
    structures.mkdir()
    source = structures / "9zzz.pdb"
    source.write_text(_complex_pdb(antigen_raw_z=104.5, antigen_shift=100.0))

    prepared = ext.prepare_external_complex(source, "H")
    assert prepared["antigen_chains"] == ["A-2"]  # symmetry-generated antigen is kept
    assert {d["chain"] for d in prepared["meta"]["dropped_chains"]} == {"C"}
    assert prepared["meta"]["antigen_contact_basis"] == "whole_vhh_chain_cdr_unmapped"
    assert prepared["cdrs"] == dict(cdr1="", cdr2="", cdr3="AAGRYGSSWYPDSYDY", method="imgt_anchor_motif")
    quality = prepared["quality"]
    assert quality["structure_quality_status"] == "pass", quality
    assert quality["interface_residues"] >= 15

    graph = ext.build_graph(prepared, "9zzz", source)
    assert graph.graph_version == "1.11" and graph.subset_source == "external_vhh"
    assert graph.structure_source == "biological_assembly:author_determined:1"
    import torch
    out = tmp_path / "graphs"
    out.mkdir()
    torch.save(graph, out / "external_vhh__9ZZZ.pt")
    # The formal audit's raw-structure check must rebuild the same assembly.
    record = graph_sequences(out / "external_vhh__9ZZZ.pt", structures)
    assert record["pdb_id"] == "9zzz" and record["cdr_h3"] == "AAGRYGSSWYPDSYDY"
    assert record["vhh"] == [VHH]


def test_quality_gate_rejects_poor_resolution(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "anarci", None)
    source = tmp_path / "9zzy.pdb"
    source.write_text(_complex_pdb(104.5, 100.0).replace("2.00 ANGSTROMS", "3.50 ANGSTROMS"))
    prepared = ext.prepare_external_complex(source, "H")
    assert prepared["quality"]["structure_quality_reasons"] == ["resolution_above_limit"]
    with pytest.raises(ValueError, match="structure quality failed"):
        ext.build_graph(prepared, "9zzy", source)

def test_metadata_gate_mirrors_training_vhh_rules():
    cutoff = dt.date(2026, 1, 1)
    ok = sel.metadata_gate("9abc", [_sabdab()], released_after=cutoff, excluded=set(), max_resolution=3.0)
    assert ok["reasons"] == [] and ok["vhh_chains"] == ["B"] and ok["release_date"] == "2026-07-29"
    two_vhh = sel.metadata_gate("9abc", [_sabdab(), _sabdab(Hchain="C")], released_after=cutoff,
                                excluded=set(), max_resolution=3.0)
    assert two_vhh["reasons"] == [] and two_vhh["vhh_chains"] == ["B", "C"]
    fab = sel.metadata_gate("9abc", [_sabdab(), _sabdab(Hchain="H", Lchain="L")], released_after=cutoff,
                            excluded=set(), max_resolution=3.0)
    assert "contains_vh_vl_antibody" in fab["reasons"]
    old = sel.metadata_gate("9abc", [_sabdab(date="2025-06-01", resolution="NA", antigen_type="carbohydrate")],
                            released_after=cutoff, excluded={"9abc"}, max_resolution=3.0)
    assert {"released_before_cutoff", "unknown_resolution", "no_polypeptide_antigen",
            "in_study_universe"} <= set(old["reasons"])
    # SAbDab lists the deduplicated SET of antigen-chain types: a glycoprotein or
    # metalloprotein antigen still has a polypeptide chain and is kept.
    for combination in ("protein | sugar", "ion | protein", "hapten | protein", "peptide | ion"):
        kept = sel.metadata_gate("9abc", [_sabdab(antigen_type=combination)], released_after=cutoff,
                                 excluded=set(), max_resolution=3.0)
        assert kept["reasons"] == [], combination
    for combination in ("ion", "hapten | ion", "carbohydrate", "NA | hapten"):
        dropped = sel.metadata_gate("9abc", [_sabdab(antigen_type=combination)], released_after=cutoff,
                                    excluded=set(), max_resolution=3.0)
        assert dropped["reasons"] == ["no_polypeptide_antigen"], combination


def test_independent_groups_use_the_layered_rule_and_structure_clusters():
    base = dict(vhh_sequence=VHH, cdr3="AAGRYGSSWYPDSYDY", antigen_sequences=["MKTAYIAKQRQISFVKSHFSRQ" * 5])
    rows = [dict(base, pdb_id="1aaa"),
            dict(base, pdb_id="2bbb"),  # same complex: one group
            dict(pdb_id="3ccc", vhh_sequence="EVQLVESGGGSVQPGGSLKLSCVAS" * 4, cdr3="NVKDYGTRW",
                 antigen_sequences=["GSHMLEDPVDAFQSWLDNEEAKKALEDKAKSDGRLL" * 3]),
            dict(pdb_id="4ddd", vhh_sequence="DVQLQASGGGLAQPGESLRLSCKTS" * 4, cdr3="RRDSPLGQW",
                 antigen_sequences=["PPKKQIVEVLERFLKEHPAYKEDVIEL" * 4])]
    thresholds = dict(vhh=0.8, cdr=0.5, antigen=0.3, coverage=0.7)
    groups = sel.independent_groups(rows, {}, **thresholds)
    assert groups["1aaa"] == groups["2bbb"] and len(set(groups.values())) == 3
    merged = sel.independent_groups(rows, {"3ccc": "c1", "4ddd": "c1"}, **thresholds)
    assert len(set(merged.values())) == 2


def test_selection_cli_reports_cluster_adequacy(tmp_path, monkeypatch):
    _install_fake_anarci(monkeypatch)
    structures = tmp_path / "structures"
    structures.mkdir()
    (structures / "9zzz.pdb").write_text(_complex_pdb(104.5, 100.0))
    summary = tmp_path / "sabdab.tsv"
    rows = [_sabdab(pdb="9zzz", Hchain="H"), _sabdab(pdb="9yyy", Hchain="H", date="01/02/20")]
    keys = list(rows[0])
    summary.write_text("\t".join(keys) + "\n" + "".join("\t".join(r[k] for k in keys) + "\n" for r in rows))
    out = tmp_path / "selection"
    sel.main(["--sabdab-summary", str(summary), "--released-after", "2026-01-01",
              "--structures-dir", str(structures), "--min-clusters", "2", "--out-dir", str(out)])
    payload = json.loads((out / "candidates.json").read_text())
    assert payload["selected"] == 1 and payload["independent_groups"] == 1 and payload["adequate"] is False
    chosen = {c["pdb_id"]: c for c in payload["candidates"]}
    assert chosen["9zzz"]["selected"] and chosen["9zzz"]["antigen_chains"] == ["A-2"]
    assert chosen["9yyy"]["reasons"] == ["released_before_cutoff"]

    graphs = tmp_path / "graphs"
    _install_fake_anarci(monkeypatch)
    assert ext.main(["--candidates", str(out / "candidates.json"), "--structures-dir", str(structures),
                     "--out-dir", str(graphs)]) == 0
    manifest = json.loads((graphs / "external_graph_manifest.json").read_text())
    assert [g["pdb_id"] for g in manifest["graphs"]] == ["9zzz"] and manifest["failures"] == []


def test_other_nanobodies_are_never_antigen_and_one_vhh_is_chosen(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "anarci", None)
    source = tmp_path / "9zzx.pdb"
    source.write_text(_complex_pdb(104.5, 100.0, c_z=-4.5))  # chain C now touches the VHH
    plain = ext.prepare_external_complex(source, "H")
    assert sorted(plain["antigen_chains"]) == ["A-2", "C"]
    _install_fake_anarci(monkeypatch)
    prepared, attempts = sel.choose_vhh(source, ["C", "H"])
    assert prepared["vhh_chain"] == "H" and prepared["antigen_chains"] == ["A-2"]
    assert {"chain": "C", "reason": "other_antibody_chain"} in prepared["meta"]["dropped_chains"]
    assert [a["vhh_chain"] for a in attempts] == ["C", "H"] and attempts[0]["reasons"]


def test_cdr3_agreement_is_measured_on_snac_training_annotations(monkeypatch):
    _install_fake_anarci(monkeypatch)
    train = [dict(subset_source="snac_db", vhh=[VHH_TAIL], cdr_h3="AAGRYGSSWYPDSYDY"),
             dict(subset_source="snac_db", vhh=[VHH_TAIL], cdr_h3="GRYGSSWYPDSYDY"),
             dict(subset_source="train_rcsb", vhh=[VHH_TAIL], cdr_h3="AAGRYGSSWYPDSYDY")]
    assert sel.cdr3_method_agreement(train) == dict(compared=2, agreed=1, fraction=0.5,
                                                    methods=["anarci_imgt"])

def test_two_pass_preparation_keeps_the_universe_and_pair_table_fixed(tmp_path, monkeypatch):
    import os
    import sys
    import torch
    import yaml
    from pathlib import Path as P
    from nanoqc.common.repo_io import sha256_file
    from nanoqc.data import prepare_external_vhh as prep

    monkeypatch.setitem(sys.modules, "anarci", None)
    fake_modules = tmp_path / "fake_modules"
    _write_fake_anarci_module(fake_modules)
    src_path = P(__file__).resolve().parents[1] / "src"
    monkeypatch.setenv("PYTHONPATH", str(fake_modules) + os.pathsep + str(src_path))
    monkeypatch.delenv("QP_EXTERNAL_VHH_SOURCE_DIR", raising=False)
    structures = tmp_path / "structures"
    structures.mkdir()
    (structures / "9zzz.pdb").write_text(_complex_pdb(104.5, 100.0))
    pairs = tmp_path / "pairs.tsv"
    pairs.write_text("query\ttarget\tqtmscore\n1abc\t1abc\t1.0\n9zzz\t9zzz\t1.0\n")
    config = dict(paths=dict(data_root=str(tmp_path / "data"), dataset_dir="dataset"),
                  data_audit=dict(max_resolution_angstrom=3.0),
                  queue_freeze=dict(homology_isolation=dict(vhh_full_chain_identity=0.8, cdr_h3_identity=0.5,
                                                            antigen_identity=0.3, antigen_min_length_coverage=0.7),
                                    independence_clustering=dict(pair_tsv=str(pairs))),
                  external_validation=dict(external_vhh=dict(graph_dir=str(tmp_path / "graphs"),
                                                             source_structure_dir=str(structures), min_clusters=1)))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    (prep_dir / "study_pdb_ids.txt").write_text("1abc\n")
    summary = tmp_path / "sabdab.tsv"
    row = _sabdab(pdb="9zzz", Hchain="H")
    summary.write_text("\t".join(row) + "\n" + "\t".join(row.values()) + "\n")
    common = ["--config", str(config_path), "--prep-dir", str(prep_dir)]
    select = ["--sabdab-summary", str(summary), "--released-after", "2026-01-01"]

    assert prep.main(common + ["pass1", *select]) == 0
    assert (prep_dir / "foldseek_universe.txt").read_text().split() == ["1abc", "9zzz"]
    assert json.loads((prep_dir / "pass1_record.json").read_text())["external_pdb_ids"] == ["9zzz"]

    # A queue_freeze run: non-overlapping training graph + cluster map built from the same pair table.
    run = tmp_path / "run"
    train_dir = run / "dataset" / "graphs" / "train"
    train_dir.mkdir(parents=True)
    train_src = tmp_path / "1abc.pdb"
    train_src.write_text(_complex_pdb(104.5, 100.0, vhh=OTHER_VHH, antigen="G" * 18))
    graph = ext.build_graph(ext.prepare_external_complex(train_src, "H"), "1abc", train_src)
    torch.save(graph, train_dir / "t.pt")
    (run / "dataset" / "graph_manifest.json").write_text(json.dumps([dict(
        split="train", path="graphs/train/t.pt", sha256=sha256_file(train_dir / "t.pt"), pdb_id="1ABC")]))
    (run / "independence").mkdir()
    (run / "independence" / "pdb_family_clusters.json").write_text(json.dumps({"1abc": "c1", "9zzz": "c2"}))
    (run / "independence" / "pdb_family_clusters.provenance.json").write_text(
        json.dumps(dict(source_pairs_sha256=sha256_file(pairs))))

    assert prep.main(common + ["pass2", *select, "--run-dir", str(run)]) == 0
    record = json.loads((prep_dir / "pass2_record.json").read_text())
    assert record["external_pdb_ids"] == ["9zzz"] and record["dropped_after_training_check_or_redundancy"] == []
    assert list((tmp_path / "graphs").glob("*.pt")) and list(prep_dir.glob("graphs_backup_*"))

    pairs.write_text(pairs.read_text() + "1abc\t9zzz\t0.1\n")  # the table must not change between passes
    with pytest.raises(SystemExit, match="pair table differs"):
        prep.main(common + ["pass2", *select, "--run-dir", str(run)])
