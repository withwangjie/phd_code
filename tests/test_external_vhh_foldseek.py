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

def test_foldseek_pairs_use_antigen_chains_only(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path as P
    from nanoqc.data import build_foldseek_pairs as fp

    monkeypatch.setitem(sys.modules, "anarci", None)
    raw = tmp_path / "raw"
    raw.mkdir()

    def write(name, chains):
        lines, serial = [], 0
        for chain, sequence, z in chains:
            more, serial = _atoms(chain, sequence, 0.0, z, serial)
            lines += more + ["TER"]
        (raw / name).write_text("\n".join(lines + ["END"]) + "\n")
        return str(raw / name)

    antigen = "MKTAYIAKQRQISFVKSHFSRQ"
    short_antigen = "MKTAYIAKQR"
    p1 = write("1abc.pdb", [("H", VHH_TAIL, 0.0), ("A", antigen, 6.0)])
    p2 = write("2def.pdb", [("H", VHH_TAIL, 0.0), ("P", short_antigen, 6.0)])
    p3 = write("3ghi.pdb", [("H", VHH_TAIL, 0.0), ("R", antigen, 6.0)])
    from nanoqc.common.repo_io import sha256_file
    qc = dict(valid=True, missing_residues=0, interface_status="pass",
              max_contact_residues=20, vhh_status="pass", structure_quality_status="pass")
    rows = [
        dict(pdb_id="1ABC", path=p1, subset="snac_db", source_structure_sha256=sha256_file(P(p1)), **qc),
        dict(pdb_id="2DEF", path=p2, subset="sabdab_vhh", source_structure_sha256=sha256_file(P(p2)), **qc),
        dict(pdb_id="3GHI", path=p3, subset="snac_db", source_structure_sha256=sha256_file(P(p3)), **qc),
    ]
    audit_dir = tmp_path / "audit"
    audit_dir.mkdir()
    (audit_dir / "data_audit_details.jsonl").write_text(
        "".join(json.dumps(dict(r, member="", id=P(r["path"]).name)) + "\n" for r in rows))
    structures = tmp_path / "structures"
    structures.mkdir()
    (structures / "9zzz.pdb").write_text(_complex_pdb(104.5, 100.0))
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(dict(candidates=[dict(pdb_id="9zzz", selected=True, vhh_chain="H",
                                                            vhh_chains=["H"])])))
    universe = tmp_path / "universe.txt"
    universe.write_text("1abc\n2def\n3ghi\n9zzz\n")
    fake = tmp_path / "foldseek"
    fake.write_text(FAKE_FOLDSEEK.replace("{python}", sys.executable))
    fake.chmod(0o755)
    if os.name == "nt":
        wrapper = tmp_path / "foldseek.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{fake}" %*\n')
        fake = wrapper
    out = tmp_path / "pairs.tsv"
    argv = ["--universe", str(universe), "--audit-dir", str(audit_dir), "--data-root", str(tmp_path / "none"),
            "--external-candidates", str(candidates), "--external-structures", str(structures),
            "--out", str(out), "--work-dir", str(tmp_path / "work"), "--foldseek", str(fake)]
    assert fp.main(argv) == 0

    lines = out.read_text().splitlines()
    assert lines[0] == "query\ttarget\tmintmscore"
    pairs = {tuple(line.split("\t")[:2]): float(line.split("\t")[2]) for line in lines[1:]}
    assert pairs[("2def", "2def")] == 1.0 and not any("2def" in p and p != ("2def", "2def") for p in pairs)
    assert pairs[("1abc", "3ghi")] == 0.2
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest["self_only"] == ["2def", "9zzz"] and manifest["foldseek_version"] == "fake-foldseek 1"
    roles = {(pdb, c["chain"]): (c["role"], c["method"]) for pdb, r in manifest["per_pdb"].items() for c in r["chains"]}
    assert roles[("1abc", "H")] == ("antibody", "v_domain_motif")
    assert roles[("1abc", "A")] == ("antigen", "v_domain_motif")
    assert roles[("9zzz", "H")] == ("antibody", "sabdab_chain_id")
    assert roles[("9zzz", "A")] == ("skipped", "shorter_than_20")
    assert roles[("3ghi", "H")] == ("antibody", "v_domain_motif")
    assert roles[("3ghi", "R")] == ("antigen", "v_domain_motif")

    env = dict(os.environ, PYTHONPATH=str(P(__file__).resolve().parents[1] / "src"))
    cluster = tmp_path / "clusters.json"
    subprocess.run([sys.executable, "-m", "nanoqc.data.build_independence_cluster_map", "--pairs", str(out),
                    "--out-json", str(cluster), "--min-score", "0.5", "--score-semantics", "mintmscore",
                    "--universe", str(universe)], check=True, env=env)
    clusters = json.loads(cluster.read_text())
    assert len(set(clusters.values())) == 4  # 0.2 < 0.5: no edges between different PDBs
    assert manifest["per_pdb"]["9zzz"]["self_only_reason"] == "no_antigen_chain_for_structure_search"

    with pytest.raises(SystemExit, match="frozen"):
        fp.main(argv)


def test_v_domain_motif_separates_antibodies_from_ig_superfamily_antigens():
    from nanoqc.data.build_foldseek_pairs import ig_variable_domain_by_motif as detect
    vl = ("DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYT"
          "TPPTFGQGTKVEIK")
    pd1 = ("PGWFLDSPDRPWNPPTFSPALLVVTEGDNATFTCSFSNTSESFVLNWYRMSPSNQTDKLAAFPEDRSQPGQDCRFRVTQLPNGRDFHMSVVRA"
           "RRNDSGTYLCGAISLAPKAQIKESLRAELRVTERRAE")
    assert detect(VHH_TAIL) and detect(vl) and not detect(pd1)


def test_cdr3_motif_handles_internal_wgxg_and_tandem_domains():
    internal = VHH_TAIL.replace("AAGRYGSSWYPDSYDY", "AAWGSGRYDY")
    assert ext.cdr3_by_motif(internal) == "AAWGSGRYDY"
    tandem = VHH_TAIL + "GGGGSGGGGS" + OTHER_VHH[20:]
    assert ext.cdr3_by_motif(tandem) == "AAGRYGSSWYPDSYDY"  # first domain, as ANARCI reports


def test_one_representative_per_group_is_built(tmp_path, monkeypatch):
    _install_fake_anarci(monkeypatch)
    structures = tmp_path / "structures"
    structures.mkdir()
    for pdb in ("9zzz", "9zzw"):  # same VHH and antigen: one layered group
        (structures / f"{pdb}.pdb").write_text(_complex_pdb(104.5, 100.0))
    summary = tmp_path / "sabdab.tsv"
    rows = [_sabdab(pdb="9zzz", Hchain="H"), _sabdab(pdb="9zzw", Hchain="H")]
    keys = list(rows[0])
    summary.write_text("\t".join(keys) + "\n" + "".join("\t".join(r[k] for k in keys) + "\n" for r in rows))
    out = tmp_path / "selection"
    sel.main(["--sabdab-summary", str(summary), "--released-after", "2026-01-01",
              "--structures-dir", str(structures), "--out-dir", str(out)])
    payload = json.loads((out / "candidates.json").read_text())
    assert payload["selected"] == 2 and payload["independent_groups"] == 1
    assert [c["pdb_id"] for c in payload["candidates"] if c["representative"]] == ["9zzw"]  # tie: PDB order
    graphs = tmp_path / "graphs"
    _install_fake_anarci(monkeypatch)
    ext.main(["--candidates", str(out / "candidates.json"), "--structures-dir", str(structures),
              "--out-dir", str(graphs), "--representatives-only"])
    assert [p.name for p in graphs.glob("*.pt")] == ["external_vhh__9ZZW.pt"]


def test_foldseek_inputs_keep_annotated_antigens_and_skip_unreadable_files(tmp_path, monkeypatch):
    import sys
    from nanoqc.data import build_foldseek_pairs as fp
    monkeypatch.setitem(sys.modules, "anarci", None)
    lines, serial = [], 0
    for chain, sequence in (("H", VHH_TAIL), ("K", OTHER_VHH)):  # K: an Ig antigen (anti-idiotype)
        more, serial = _atoms(chain, sequence, 0.0, 6.0 * len(lines and [1]), serial)
        lines += more + ["TER"]
    path = tmp_path / "9aaa.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")
    source = dict(path=str(path), member="", subset="external_vhh", id="9aaa")
    structure, record = fp.antigen_structure("9aaa", [source], ["H"], 20, sabdab_antigen_chains=["K"])
    roles = {c["chain"]: (c["role"], c["method"]) for c in record["chains"]}
    assert roles == {"H": ("antibody", "sabdab_chain_id"), "K": ("antigen", "antigen_annotation")}
    assert [c.name for c in structure[0]] == ["K"]

    audit_jsonl = tmp_path / "audit.jsonl"
    audit_jsonl.write_text(json.dumps(dict(pdb_id="7BAD", path=str(tmp_path / "missing.pdb"), member="",
                                           subset="train_rcsb", id="missing.pdb", valid=False)) + "\n")
    sources = fp.audit_sources(audit_jsonl)
    assert sources == {"7bad": []}
    none, rec = fp.antigen_structure("7bad", sources["7bad"], [], 20)
    assert none is None and rec["chains"] == []


def test_an_unannotated_fab_in_the_entry_rejects_it(tmp_path, monkeypatch):
    """A single-domain SAbDab export cannot show a Fab; the structure must."""
    import sys
    monkeypatch.setitem(sys.modules, "anarci", None)
    antigen = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    lines, serial = [], 0
    for chain, sequence, z in (("H", VHH, 0.0), ("A", antigen, 4.5), ("B", OTHER_VHH, 30.0)):
        more, serial = _atoms(chain, sequence, 0.0, z, serial)
        lines += more + ["TER"]
    head = ["REMARK   2 RESOLUTION.    2.00 ANGSTROMS.",
            "REMARK 350 BIOMOLECULE: 1",
            "REMARK 350 AUTHOR DETERMINED BIOLOGICAL UNIT: TRIMERIC",
            "REMARK 350 APPLY THE FOLLOWING TO CHAINS: H, A, B",
            "REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000",
            "REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000",
            "REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000"]
    source = tmp_path / "9fab.pdb"
    source.write_text("\n".join(head + lines + ["END"]) + "\n")

    # Chain B is an Ig V-domain that SAbDab annotates neither as VHH nor as antigen.
    prepared = ext.prepare_external_complex(source, "H", (), ["A"])
    assert [c["chain"] for c in prepared["unannotated_antibody_chains"]] == ["B"]
    assert "B" not in prepared["antigen_chains"]
    _install_fake_anarci(monkeypatch)
    _, attempts = sel.choose_vhh(source, ["H"], ["A"])
    assert "contains_unannotated_antibody_chain" in attempts[0]["reasons"]

    # Annotated as the antigen (anti-idiotype): kept, and the entry is not rejected.
    import sys
    monkeypatch.setitem(sys.modules, "anarci", None)
    as_antigen = ext.prepare_external_complex(source, "H", (), ["A", "B"])
    assert as_antigen["unannotated_antibody_chains"] == []
    _install_fake_anarci(monkeypatch)
    _, attempts = sel.choose_vhh(source, ["H"], ["A", "B"])
    assert "contains_unannotated_antibody_chain" not in attempts[0]["reasons"]


def test_the_release_date_cutoff_is_optional(tmp_path, monkeypatch):
    """No PDB release postdates a recent training snapshot, so the holdout is homology-only."""
    import sys
    import datetime as dt
    monkeypatch.setitem(sys.modules, "anarci", None)
    rows = [_sabdab(pdb="9zzz", Hchain="H", date="01/02/99")]
    entry = sel.metadata_gate("9zzz", rows, released_after=None, excluded=set(), max_resolution=3.0)
    assert entry["reasons"] == [] and entry["release_date"] == "1999-01-02"
    dated = sel.metadata_gate("9zzz", rows, released_after=dt.date(2026, 1, 1), excluded=set(), max_resolution=3.0)
    assert dated["reasons"] == ["released_before_cutoff"]
    # Study PDBs stay excluded either way: that, not the date, is the leakage gate.
    assert "in_study_universe" in sel.metadata_gate(
        "9zzz", rows, released_after=None, excluded={"9zzz"}, max_resolution=3.0)["reasons"]

    structures = tmp_path / "structures"
    structures.mkdir()
    (structures / "9zzz.pdb").write_text(_complex_pdb(104.5, 100.0))
    summary = tmp_path / "sabdab.tsv"
    keys = list(rows[0])
    summary.write_text("\t".join(keys) + "\n" + "\t".join(rows[0][k] for k in keys) + "\n")
    out = tmp_path / "selection"
    _install_fake_anarci(monkeypatch)
    sel.main(["--sabdab-summary", str(summary), "--structures-dir", str(structures), "--out-dir", str(out)])
    payload = json.loads((out / "candidates.json").read_text())
    assert payload["released_after"] is None and payload["holdout"] == "homology" and payload["selected"] == 1
    assert "no release-date cutoff" in (out / "selection_report.md").read_text()


def test_an_empty_candidate_set_reports_why(tmp_path):
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(dict(
        entries=3, selected=0,
        rejection_counts={"raw_structure_missing": 3, "in_study_universe": 1},
        candidates=[dict(pdb_id="9zzz", selected=False, reasons=["raw_structure_missing"])])))
    argv = ["--candidates", str(candidates), "--structures-dir", str(tmp_path), "--out-dir", str(tmp_path / "g")]
    with pytest.raises(SystemExit, match=r"none of the 3 candidate\(s\) passed.*raw_structure_missing=3"):
        ext.main(argv)

    # Everything passed, but no group representative was requested to be built.
    candidates.write_text(json.dumps(dict(
        entries=1, selected=1, rejection_counts={},
        candidates=[dict(pdb_id="9zzz", selected=True, representative=False)])))
    with pytest.raises(SystemExit, match="none is its group's representative"):
        ext.main(argv + ["--representatives-only"])


def test_the_foldseek_executable_is_resolved_before_any_work(tmp_path):
    import os
    from nanoqc.data.build_foldseek_pairs import resolve_foldseek

    # The usual mistake: pass the extracted directory, whose exec fails with EACCES.
    bundle = tmp_path / "foldseek"
    (bundle / "bin").mkdir(parents=True)
    with pytest.raises(SystemExit, match=r"is a directory; pass the executable"):
        resolve_foldseek(str(bundle))
    if os.name == "nt":
        binary = bundle / "bin" / "foldseek.cmd"
        binary.write_text("@echo off\n")
        assert resolve_foldseek(str(bundle)) == str(binary.resolve())
        plain = tmp_path / "fs"
        plain.write_text("#!/bin/sh\n")
        with pytest.raises(SystemExit, match="not a Windows executable"):
            resolve_foldseek(str(plain))
        with pytest.raises(SystemExit, match="not found; pass the executable"):
            resolve_foldseek(str(tmp_path / "missing"))
        return
    binary = bundle / "bin" / "foldseek"
    binary.write_text("#!/bin/sh\n")
    with pytest.raises(SystemExit, match="is a directory"):  # present but not executable
        resolve_foldseek(str(bundle))
    binary.chmod(0o755)
    assert resolve_foldseek(str(bundle)) == str(binary.resolve())

    plain = tmp_path / "fs"
    plain.write_text("#!/bin/sh\n")
    with pytest.raises(SystemExit, match="is not executable; chmod"):
        resolve_foldseek(str(plain))
    plain.chmod(0o755)
    assert resolve_foldseek(str(plain)) == str(plain.resolve())
    with pytest.raises(SystemExit, match="not found; pass the executable"):
        resolve_foldseek(str(tmp_path / "missing"))


def test_reused_foldseek_search_is_bound_to_antigen_inputs(tmp_path):
    from nanoqc.data import build_foldseek_pairs as fp

    structures = tmp_path / "antigens"
    structures.mkdir()
    antigen = structures / "1abc.cif"
    antigen.write_text("first antigen")
    raw = tmp_path / "foldseek_raw.m8"
    raw.write_text("1abc.cif_A\t1abc.cif_A\t1\n")
    options = list(fp.FOLDSEEK_ARGS)
    inputs = fp.search_inputs(structures)
    binding = dict(schema="foldseek_search_inputs_v1", antigen_structure_sha256=inputs,
                   search_options=options, raw_output_sha256=fp.sha256(raw), foldseek_version="test")
    fp.raw_binding_path(raw).write_text(json.dumps(binding))
    assert fp.verify_reused_raw(raw, inputs, options) == binding

    antigen.write_text("changed antigen, same PDB")
    with pytest.raises(SystemExit, match="antigen inputs"):
        fp.verify_reused_raw(raw, fp.search_inputs(structures), options)
    with pytest.raises(SystemExit, match="search options"):
        fp.verify_reused_raw(raw, inputs, ["-e", "1"])
    raw.write_text("different search output")
    with pytest.raises(SystemExit, match="raw output"):
        fp.verify_reused_raw(raw, inputs, options)


def test_a_short_chain_cannot_link_complexes_by_a_one_sided_tm_score(tmp_path):
    """A11: a PDB pair scores min(q->t, t->q) per chain pair, max over chain pairs."""
    from nanoqc.data.build_foldseek_pairs import symmetric_pdb_scores

    raw = tmp_path / "foldseek_raw.m8"
    raw.write_text("".join(f"{q}\t{t}\t{s}\n" for q, t, s in [
        ("1abc.cif_G", "2def.cif_A", 0.92),  # 57-aa helix normalized by itself
        ("2def.cif_A", "1abc.cif_G", 0.18),  # the same alignment normalized by the 400-aa chain
        ("1abc.cif_R", "3ghi.cif_R", 0.81),
        ("3ghi.cif_R", "1abc.cif_R", 0.74),
        ("1abc.cif_R", "3ghi.cif_B", 0.66),  # one direction only: below the search E-value back
        ("1abc.cif_R", "1abc.cif_R", 1.0),
    ]))
    best, seen = symmetric_pdb_scores(raw)
    assert best[("1abc", "2def")] == best[("2def", "1abc")] == 0.18
    assert best[("1abc", "3ghi")] == best[("3ghi", "1abc")] == 0.74
    assert best[("1abc", "1abc")] == 1.0
    assert seen == {"1abc", "2def", "3ghi"}


def test_preprocessing_default_config_never_reuses_stale_runtime(tmp_path, monkeypatch):
    repo = tmp_path
    (repo / "configs").mkdir()
    (repo / ".runtime").mkdir()
    (repo / "configs" / "full_experiment_config.yaml").write_text(
        "marker: current\n", encoding="utf-8"
    )
    (repo / ".runtime" / "resolved_runtime_config.yaml").write_text(
        "marker: stale\n", encoding="utf-8"
    )
    monkeypatch.setattr(prep, "REPO_ROOT", repo)
    loaded = prep.load_config(None)
    assert loaded["marker"] == "current"
    assert loaded["_source"] == str((repo / "configs" / "full_experiment_config.yaml").resolve())


def test_external_only_preprocessing_refuses_holdout_mode(tmp_path, monkeypatch):
    config=tmp_path/"config.yaml"
    config.write_text(
        "\n".join([
            "paths:",
            "  data_root: /tmp/data",
            "queue_freeze:",
            "  homology_isolation:",
            "    vhh_full_chain_identity: 0.8",
            "    cdr_h3_identity: 0.5",
            "    antigen_identity: 0.3",
            "    antigen_min_length_coverage: 0.7",
            "  independence_clustering:",
            "    pair_tsv: data/independence/foldseek_pairs.tsv",
            "external_validation:",
            "  external_vhh:",
            "    graph_dir: ''",
            "    source_structure_dir: ''",
            "    min_clusters: 10",
            "data_audit:",
            "  max_resolution_angstrom: 3.0",
        ])+"\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("QP_EXTERNAL_VHH_SOURCE_DIR",raising=False)
    with pytest.raises(SystemExit,match="only valid for a genuinely external VHH set"):
        prep.main(["--config",str(config),"pass1","--sabdab-summary",str(tmp_path/"dummy.tsv")])


def test_preprocessing_data_root_matches_current_server_config(tmp_path, monkeypatch):
    (tmp_path/"configs").mkdir()
    server_data=tmp_path/"server_data"
    (tmp_path/"configs"/"server_config.yaml").write_text(
        "paths:\n  data_root: "+str(server_data)+"\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(prep,"REPO_ROOT",tmp_path)
    monkeypatch.delenv("QP_DATA_ROOT",raising=False)
    resolved=prep.preprocessing_data_root(
        {"paths":{"data_root":str(tmp_path/"wrong_fallback")}},
        None,
    )
    assert resolved == server_data.resolve()


def test_preprocessing_data_root_explicit_cli_wins(tmp_path, monkeypatch):
    (tmp_path/"configs").mkdir()
    (tmp_path/"configs"/"server_config.yaml").write_text(
        "paths:\n  data_root: "+str(tmp_path/"server_data")+"\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(prep,"REPO_ROOT",tmp_path)
    explicit=tmp_path/"explicit_data"
    assert prep.preprocessing_data_root(
        {"paths":{"data_root":str(tmp_path/"fallback")}},
        explicit,
    ) == explicit.resolve()


def test_preprocessing_external_source_matches_server_config(tmp_path, monkeypatch):
    (tmp_path/"configs").mkdir()
    external=tmp_path/"external_structures"
    (tmp_path/"configs"/"server_config.yaml").write_text(
        "paths:\n  external_vhh_source_dir: "+str(external)+"\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(prep,"REPO_ROOT",tmp_path)
    monkeypatch.delenv("QP_EXTERNAL_VHH_SOURCE_DIR",raising=False)
    config={"external_validation":{"external_vhh":{"source_structure_dir":""}}}
    assert prep.preprocessing_external_source(config) == external.resolve()


def test_preprocessing_data_root_honors_qp_server_config(tmp_path, monkeypatch):
    custom=tmp_path/"custom_server.yaml"
    custom_data=tmp_path/"custom_data"
    custom.write_text("paths:\n  data_root: "+str(custom_data)+"\n",encoding="utf-8")
    monkeypatch.setattr(prep,"REPO_ROOT",tmp_path)
    monkeypatch.setenv("QP_SERVER_CONFIG",str(custom))
    monkeypatch.delenv("QP_DATA_ROOT",raising=False)
    resolved=prep.preprocessing_data_root({"paths":{"data_root":str(tmp_path/"fallback")}},None)
    assert resolved == custom_data.resolve()


def test_preprocessing_data_root_rejects_missing_explicit_server_config(tmp_path, monkeypatch):
    monkeypatch.setattr(prep,"REPO_ROOT",tmp_path)
    missing=tmp_path/"missing_server.yaml"
    monkeypatch.setenv("QP_SERVER_CONFIG",str(missing))
    with pytest.raises(SystemExit,match="QP_SERVER_CONFIG does not exist"):
        prep.preprocessing_data_root({"paths":{"data_root":str(tmp_path/"fallback")}},None)
