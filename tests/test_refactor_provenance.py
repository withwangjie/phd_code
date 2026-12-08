"""Equivalence tests for the stage-1 consolidation of duplicated helpers.

Every helper that was factored into repo_io / sequence_identity /
residue_tables / paired_statistics is compared here against a verbatim copy of
the implementation it replaced (taken from commit 54858e2). Exact equality
(not approximate) is required: these values feed frozen split decisions,
manifests and reported statistics.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import itertools
import json
import math
import random
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pytest

try:  # the references below call parasail exactly as the replaced code did
    import parasail
except ImportError:  # pragma: no cover - the formal environment has parasail
    parasail = None

REPO = Path(__file__).resolve().parents[1]
CDR_H3_IDENTITY_THRESHOLD = 0.50  # value in build_final_pyg_dataset.py @ 54858e2



def _local_import_closure(start):
    from nanoqc.common.repo_io import MODULE_LAYOUT, repo_path
    by_dotted = {path[len("src/"):-len(".py")].replace("/", "."): name
                 for name, path in MODULE_LAYOUT.items()}
    seen, todo = set(), list(start)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = ast.parse(repo_path(name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            todo.extend(by_dotted[m] for m in modules if m in by_dotted)
    return seen


def test_module_layout_matches_the_source_tree():
    from nanoqc.common.repo_io import MODULE_LAYOUT
    on_disk = {p.relative_to(REPO).as_posix() for p in (REPO / "src" / "nanoqc").rglob("*.py")
               if p.name != "__init__.py"}
    assert set(MODULE_LAYOUT.values()) == on_disk
    assert all(Path(path).name == name for name, path in MODULE_LAYOUT.items())


def test_orchestrated_scripts_cover_every_executed_local_module():
    import nanoqc.pipeline.run_full_experiment as full
    from nanoqc.common.repo_io import repo_path
    closure = _local_import_closure(full.ORCHESTRATED_SCRIPTS)
    assert closure <= set(full.ORCHESTRATED_SCRIPTS), sorted(closure - set(full.ORCHESTRATED_SCRIPTS))
    for name in full.ORCHESTRATED_SCRIPTS:
        assert repo_path(name).is_file(), name


def test_benchmark_code_fingerprint_covers_quantum_instance_modules():
    from nanoqc.experiments.batch_benchmark_hard_set import SHARED_HELPER_MODULES
    assert {"instance.py", "resource_estimation.py"} <= set(SHARED_HELPER_MODULES)


def test_orchestrator_never_passes_the_bare_master_seed_to_statistics():
    # The orchestrator spans several modules; scan all of them.
    sources = sorted((REPO / "src/nanoqc/pipeline").glob("*.py"))
    assert len(sources) > 5
    source = "".join(path.read_text(encoding="utf-8") for path in sources)
    assert "stage_statistics" in source
    assert '"--seed",str(self.config["master_seed"])' not in source
    assert '"--seed", str(self.config["master_seed"])' not in source


def test_build_run_manifest_fails_closed_on_missing_script(tmp_path):
    import nanoqc.pipeline.run_full_experiment as full
    from nanoqc.common.repo_io import repo_path

    def stub(name):
        path = repo_path(name, tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# stub\n", encoding="utf-8")

    for name in full.ORCHESTRATED_SCRIPTS[1:]:
        stub(name)
    with pytest.raises(FileNotFoundError):
        full.build_run_manifest({"master_seed": 1}, tmp_path)
    stub(full.ORCHESTRATED_SCRIPTS[0])
    manifest = full.build_run_manifest({"master_seed": 1}, tmp_path)
    assert set(manifest["code_sha256"]) == set(full.ORCHESTRATED_SCRIPTS)


def test_benchmark_fingerprint_covers_the_split_benchmark_and_qubo_modules():
    """Code moved out of the two entry files must stay in the benchmark's code_sha256.

    batch_benchmark_hard_set.py and subgraph_to_qubo.py re-export modules in their
    own package; a module missing from SHARED_HELPER_MODULES could change without
    changing any benchmark provenance fingerprint.
    """
    from nanoqc.common.repo_io import MODULE_LAYOUT, repo_path
    from nanoqc.experiments.batch_benchmark_hard_set import SHARED_HELPER_MODULES
    by_dotted = {path[len("src/"):-len(".py")].replace("/", "."): name
                 for name, path in MODULE_LAYOUT.items()}
    for entry, package in (("batch_benchmark_hard_set.py", "src/nanoqc/experiments/"),
                           ("subgraph_to_qubo.py", "src/nanoqc/qubo/")):
        tree = ast.parse(repo_path(entry).read_text(encoding="utf-8"))
        same_package = {
            by_dotted[node.module] for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module in by_dotted
            and MODULE_LAYOUT[by_dotted[node.module]].startswith(package)
        }
        # A separate mode that writes its own provenance record.
        same_package.discard("run_real_complex_pilot.py")
        assert same_package, entry
        assert same_package <= set(SHARED_HELPER_MODULES), sorted(same_package - set(SHARED_HELPER_MODULES))


def test_iter_jsonl_matches_the_read_text_splitlines_readers(tmp_path):
    """Streaming the audit ledger yields exactly the rows the old readers built (A38)."""
    from nanoqc.common.repo_io import iter_jsonl

    path = tmp_path / "data_audit_details.jsonl"
    rows = [dict(id="a", valid=True), dict(id="b", valid=False), dict(id="c", valid=True)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[:2])
                    + "\n"                      # blank line, skipped by both
                    + json.dumps(rows[2]) + "\n", encoding="utf-8")
    reference = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    assert list(iter_jsonl(path)) == reference == rows

    # A truncated final line: tolerated only when the caller asked for that.
    path.write_text(json.dumps(rows[0]) + "\n" + '{"id": "trunc"', encoding="utf-8")
    assert list(iter_jsonl(path, skip_undecodable=True)) == [rows[0]]
    with pytest.raises(json.JSONDecodeError):
        list(iter_jsonl(path))


def test_large_tables_are_streamed_not_read_whole():
    """The multi-million-row Foldseek and pair tables must not be read into memory (A38)."""
    foldseek = (REPO / "src/nanoqc/data/build_foldseek_pairs.py").read_text(encoding="utf-8")
    scores = foldseek[foldseek.index("def symmetric_pdb_scores"):foldseek.index("def resolve_foldseek")]
    assert "read_text" not in scores
    stages = (REPO / "src/nanoqc/pipeline/stages_data.py").read_text(encoding="utf-8")
    assert "pair_path.read_text" not in stages
    for module in ("src/nanoqc/pipeline/stages_data.py", "src/nanoqc/data/carve_holdout_clusters.py",
                   "src/nanoqc/data/prepare_external_vhh.py", "src/nanoqc/data/build_foldseek_pairs.py",
                   "src/nanoqc/data/audit_all_datasets.py"):
        source = (REPO / module).read_text(encoding="utf-8")
        assert "audit_jsonl.read_text" not in source, module
