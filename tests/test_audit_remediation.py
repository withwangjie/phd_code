"""End-to-end pytest regression suite for audit-remediation patches."""
from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_remediation_fixtures import (  # noqa: E402,F401
    _SPACING,
    _TEMPLATE,
    _backbone_chain,
    _make_complex,
    _minimal_scientific_config,
    _vec,
)
import nanoqc.structure.evaluate_complex_metrics as ecm  # noqa: E402
import nanoqc.solvers.qaoa_interface_sampler as qis  # noqa: E402
import nanoqc.qubo.subgraph_to_qubo as stq  # noqa: E402
import nanoqc.pipeline.run_full_experiment as rfe  # noqa: E402
import nanoqc.experiments.batch_benchmark_hard_set as bbh  # noqa: E402
import nanoqc.inference.analyze_structure_recovery as asr  # noqa: E402
import nanoqc.data.build_independence_cluster_map as bicm  # noqa: E402
import nanoqc.model.train_egnn_pruning as tep  # noqa: E402

def test_atom_completeness_rejection() -> None:
    """Deleting a non-interface, non-Active heavy atom (receptor A:20/CB)
    from the predicted structure must raise -- not be silently ignored
    because A:20 is neither an Active residue nor near the interface.

    This is exactly the "off-interface heavy-atom bypass" the audit
    identified: prior to Patch 1, only backbone/interface/Active atoms were
    checked, so this deletion would previously have been scored past
    silently.
    """
    ref = _make_complex(receptor_count=20, ligand_count=4, ligand_offset=(0.0, 5.0, 0.0))
    pred = copy.deepcopy(ref)
    del pred["A:20"]["atoms"]["CB"]

    with patch("nanoqc.structure.evaluate_complex_metrics.read_structure_atoms", side_effect=[ref, pred]):
        with pytest.raises(ecm.AtomCompletenessError) as excinfo:
            ecm.evaluate_complex_metrics(
                "ref.cif", "pred.cif", receptor_chains=["A"], ligand_chains=["H"],
            )

    message = str(excinfo.value)
    assert "A:20" in message
    assert "CB" in message
    # AtomCompletenessError subclasses ValueError, so existing
    # `except ValueError` call sites elsewhere in the pipeline keep working
    # unchanged (backward compatibility), while a caller that wants to
    # distinguish this specific failure mode can catch it directly.
    assert isinstance(excinfo.value, ValueError)


def test_atom_completeness_accepts_a_complete_structure() -> None:
    """Sanity check: an unmodified predicted structure passes the same
    check -- proves the rejection above is caused by the deletion, not a
    fixture defect."""
    ref = _make_complex(receptor_count=20, ligand_count=4, ligand_offset=(0.0, 5.0, 0.0))
    pred = copy.deepcopy(ref)

    with patch("nanoqc.structure.evaluate_complex_metrics.read_structure_atoms", side_effect=[ref, pred]):
        result = ecm.evaluate_complex_metrics(
            "ref.cif", "pred.cif", receptor_chains=["A"], ligand_chains=["H"],
        )

    assert result["dockq_receptor_aligned_variant"] is not None
    assert result["lrmsd_angstrom"] < 1e-8



# ---------------------------------------------------------------------------
# Antigen-energy accounting regressions
# ---------------------------------------------------------------------------

def test_rotamer_self_energy_counts_antigen_exactly_once() -> None:
    """Unary physical energy must include the separately-computed antigen term."""
    state = stq.RotamerState(
        site_index=0, node_index=0, amino_acid="K", rotamer_index=0,
        chi1_degrees=-60.0, prior_probability=0.5,
        positions=np.zeros((1, 3)), sigma=np.ones(1), epsilon=np.ones(1),
        charges=np.zeros(1), prior_energy=1.25, environment_energy=2.5,
        antigen_guidance_energy=-0.75,
    )
    assert state.self_energy == pytest.approx(3.0)


def test_rigid_environment_excludes_antigen_nodes() -> None:
    """Antigen must not also leak into the VHH fixed-background energy."""
    builder = stq.InterfaceQUBOBuilder(min_variables=2, max_variables=6, max_sites=2)
    pos = np.array([[0.,0.,0.],[2.,0.,0.],[4.,0.,0.]], dtype=float)
    amino = ["K", "E", "R"]
    # node0 active VHH, node1 frozen VHH, node2 frozen antigen
    frozen = np.array([False, True, True])
    active = np.array([True, False, False])
    vhh = np.array([True, True, False])
    env_pos, _, _, _ = builder._rigid_environment(
        pos, amino, frozen, active, vhh, excluded_node=0
    )
    assert env_pos.shape == (1, 3)
    np.testing.assert_allclose(env_pos[0], pos[1])


# ---------------------------------------------------------------------------

def test_scientific_config_accepts_consistent_protocol() -> None:
    rfe._validate_scientific_config(_minimal_scientific_config())


def test_scientific_config_rejects_cross_stage_drift() -> None:
    config = _minimal_scientific_config()
    config["structure_experiment"]["contact_ca_cutoff_angstrom"] = 9.0
    with pytest.raises(ValueError, match="Shared site-selection parameter mismatch"):
        rfe._validate_scientific_config(config)

    config = _minimal_scientific_config()
    config["queue_freeze"]["homology_isolation"]["antigen_identity"] = 0.0
    with pytest.raises(ValueError, match="homology_isolation values"):
        rfe._validate_scientific_config(config)


def test_adaptive_coarse_builder_rejects_more_than_ten_sites() -> None:
    with pytest.raises(ValueError, match="between 1 and 10"):
        stq.InterfaceQUBOBuilder(min_variables=20, max_variables=30, max_sites=11)


def test_scientific_config_rejects_invalid_solvent_and_primary_contrast() -> None:
    config=_minimal_scientific_config()
    config["structure_experiment"]["solvent_model"]="explicit_magic"
    with pytest.raises(ValueError,match="solvent_model"):
        rfe._validate_scientific_config(config)

    config=_minimal_scientific_config()
    config["statistics"]={"primary_structural_contrast":"qaoa_vs_unknown"}
    with pytest.raises(ValueError,match="primary_structural_contrast"):
        rfe._validate_scientific_config(config)


def test_primary_structural_contrast_is_configurable() -> None:
    rows=[
        {"target":"1aaa","seed":"42","method":"qaoa","final_rmsd":"1.0"},
        {"target":"1aaa","seed":"42","method":"greedy","final_rmsd":"2.0"},
        {"target":"2bbb","seed":"42","method":"qaoa","final_rmsd":"3.0"},
        {"target":"2bbb","seed":"42","method":"greedy","final_rmsd":"2.5"},
    ]
    result=asr.grouped_primary(
        rows,{"1aaa":"c1","2bbb":"c2"},"final_rmsd","qaoa_vs_greedy",1000,7
    )
    assert result["contrast"].startswith("QAOA-greedy")
    assert result["n_clusters"]==2


def test_cluster_union_find_keeps_singletons_and_components() -> None:
    dsu=bicm.DSU()
    for pdb in ("1aaa","2bbb","3ccc"):
        dsu.add(pdb)
    dsu.union("1aaa","2bbb")
    assert dsu.find("1aaa")==dsu.find("2bbb")
    assert dsu.find("3ccc")!=dsu.find("1aaa")
    assert bicm.norm_id("1AAA.cif")=="1aaa"




def test_checkpoint_graph_protocol_gate_rejects_semantic_mismatch() -> None:
    protocol = {
        "graph_version": "1.6",
        "edge_policy": "intra_chain_ca_radius_plus_cross_partner_knn",
        "label_policy": "cross_partner_heavy_atom_cutoff",
        "intra_chain_ca_cutoff_angstrom": 8.0,
        "cross_partner_knn_k": 3,
        "interface_label_cutoff_angstrom": 4.5,
                "interface_sensitivity_cutoffs_angstrom": [3.5, 5.0],
        "min_interface_residues": 15,
    }
    homology = {
        "vhh_full_chain_identity": 0.80,
        "cdr_h3_identity": 0.50,
        "antigen_identity": 0.30,
        "antigen_min_length_coverage": 0.70,
    }
    info = bbh.ModelLoadInfo(
        "checkpoint_loaded", Path("checkpoint.pt"),
        graph_protocol=protocol, homology_isolation=homology,
    )

    class Graph:
        pass

    graph = Graph()
    for key, value in protocol.items():
        setattr(graph, key, value)

    bbh.assert_checkpoint_graph_compatible(info, graph, homology_isolation=homology)

    graph.cross_partner_knn_k = 4
    with pytest.raises(ValueError, match="Checkpoint/graph protocol mismatch"):
        bbh.assert_checkpoint_graph_compatible(info, graph, homology_isolation=homology)

    graph.cross_partner_knn_k = 3
    altered = dict(homology); altered["cdr_h3_identity"] = 0.60
    with pytest.raises(ValueError, match="homology protocol mismatch"):
        bbh.assert_checkpoint_graph_compatible(info, graph, homology_isolation=altered)
