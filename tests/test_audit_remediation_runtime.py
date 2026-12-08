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

def test_dunbrack_parser_and_sigma_expansion(tmp_path: Path) -> None:
    library = tmp_path / "ALL.bbdep.rotamers.lib"
    library.write_text(
        "# T Phi Psi Count r1 r2 r3 r4 Probabil chi1Val chi2Val chi3Val chi4Val chi1Sig chi2Sig chi3Sig chi4Sig\n"
        "LYS -60 -40 100 1 1 1 1 0.75 -60.0 180.0 180.0 180.0 10.0 12.0 12.0 12.0\n"
        "LYS -60 -40 100 2 1 1 1 0.25 180.0 60.0 180.0 180.0 8.0 10.0 12.0 12.0\n",
        encoding="utf-8",
    )
    bins = stq._load_dunbrack_bins(library, {("LYS", -60, -40)})
    templates = stq._dunbrack_templates_for_site(
        bins, "K", -61.0, -39.0,
        probability_floor=1e-4, sigma_offsets=(-1.0, 0.0, 1.0),
    )
    assert len(templates) == 6
    assert sum(t.prior_probability for t in templates) == pytest.approx(1.0)
    assert all(t.source == "dunbrack2010" for t in templates)
    assert any(t.chi1_degrees == pytest.approx(-60.0) for t in templates)


def test_training_only_energy_calibration_fit(tmp_path: Path) -> None:
    csv_path = tmp_path / "calibration.csv"
    # y = 1 + 2*prior + 3*vhh + 4*antigen + 5*pair.
    rows = [
        ("1aaa","c1","train",0,0,0,0,1),
        ("1aaa","c1","train",1,0,0,0,3),
        ("2bbb","c2","train",0,1,0,0,4),
        ("2bbb","c2","train",0,0,1,0,5),
        ("3ccc","c3","train",0,0,0,1,6),
        ("3ccc","c3","train",1,1,1,1,15),
        ("4ddd","c4","train",2,1,0,0,8),
        ("4ddd","c4","train",1,0,2,0,11),
        ("5eee","c5","train",0,2,1,1,16),
        ("5eee","c5","train",2,0,1,1,14),
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "pdb_id","family_cluster","split","prior_energy","vhh_environment_energy",
            "antigen_energy","pair_energy","amber_delta_kcal"
        ])
        writer.writerows(rows)
    out = tmp_path / "calibration.json"
    result = bbh.fit_energy_calibration_csv(csv_path, out, 0.0)
    assert result["intercept"] == pytest.approx(1.0, abs=1e-8)
    assert result["prior_weight"] == pytest.approx(2.0, abs=1e-8)
    assert result["vhh_environment_weight"] == pytest.approx(3.0, abs=1e-8)
    assert result["antigen_weight"] == pytest.approx(4.0, abs=1e-8)
    assert result["pair_weight"] == pytest.approx(5.0, abs=1e-8)
    assert result["train_rmse_kcal"] == pytest.approx(0.0, abs=1e-8)
    assert result["n_train_complexes"] == 5
    assert result["n_train_groups"] == 5
    assert result["cv_grouping"] == "family_cluster"
    assert result["cv_fold_count"] == 5
    assert result["coefficient_constraint"].startswith("nonnegative")
    assert "cv_rmse_kcal" in result

    loaded = stq.EnergyCalibration.from_json(out)
    assert loaded.prior_weight == pytest.approx(2.0, abs=1e-8)

    bad = tmp_path / "bad.csv"
    text = csv_path.read_text(encoding="utf-8").replace(
        "1aaa,c1,train,1,0,0,0,3", "1aaa,c1,validation,1,0,0,0,3"
    )
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="training rows only"):
        bbh.fit_energy_calibration_csv(bad, tmp_path / "bad.json", 0.0)


def test_primary_structural_statistics_require_same_seed_pairing() -> None:
    rows=[
        {"target":"1aaa","seed":"42","method":"qaoa","final_rmsd":"1.0"},
        {"target":"1aaa","seed":"43","method":"qaoa","final_rmsd":"0.8"},
        {"target":"1aaa","seed":"42","method":"sa","final_rmsd":"1.5"},
        # SA seed 43 intentionally missing: it must not be compared to QAOA seed 43.
        {"target":"2bbb","seed":"42","method":"qaoa","final_rmsd":"2.0"},
        {"target":"2bbb","seed":"42","method":"sa","final_rmsd":"1.5"},
    ]
    result=asr.grouped_primary(
        rows,{"1aaa":"c1","2bbb":"c2"},"final_rmsd","qaoa_vs_sa",1000,11
    )
    assert result["paired_seed_count"] == 2
    assert result["incomplete_seed_count"] == 1
    assert result["n_clusters"] == 2


def test_multi_chi_rotation_sets_all_lys_torsions() -> None:
    names=("N","CA","CB","CG","CD","CE","NZ")
    atoms={name:index for index,name in enumerate(names)}
    positions=np.asarray([
        [-1.0, 0.0, 0.2],
        [ 0.0, 0.0, 0.0],
        [ 1.0, 0.4, 0.1],
        [ 1.8, 1.2, 0.6],
        [ 2.8, 1.0, 1.3],
        [ 3.5, 1.9, 1.9],
        [ 4.6, 1.6, 2.3],
    ],dtype=float)
    bonds={i:set() for i in range(len(names))}
    for left,right in ((0,1),(1,2),(2,3),(3,4),(4,5),(5,6)):
        bonds[left].add(right);bonds[right].add(left)
    targets=(-60.0, 180.0, 60.0, -90.0)
    rotated=stq._apply_sidechain_chis(positions,atoms,bonds,"LYS",targets)
    observed=stq._sidechain_chi_angles(
        {name:rotated[index] for name,index in atoms.items()},"LYS")
    assert len(observed)==4
    for got,want in zip(observed,targets):
        assert abs(((got-want+180.0)%360.0)-180.0) < 1e-5


def test_geometry_logistic_baseline_reports_validation_metrics() -> None:
    from torch_geometric.data import Data
    import torch
    def graph(offset: float) -> Data:
        # Two VHH and two antigen residues; geometry alone is informative but
        # labels remain explicitly stored, never used as an input feature.
        x=torch.zeros((4,21),dtype=torch.float32)
        x[:,0]=1.0
        x[2:,-1]=1.0
        pos=torch.tensor([
            [0.0,0.0,0.0],[10.0,0.0,0.0],
            [2.0+offset,0.0,0.0],[20.0,0.0,0.0],
        ],dtype=torch.float32)
        edge=torch.tensor([[0,1,2,3],[1,0,3,2]],dtype=torch.long)
        y=torch.tensor([1.,0.,1.,0.],dtype=torch.float32)
        return Data(x=x,pos=pos,edge_index=edge,y=y)
    train=[graph(0.0),graph(0.3),graph(-0.2)]
    val=[graph(0.1),graph(-0.1)]
    result=tep.fit_geometry_logistic_baseline(
        train,val,contact_cutoff=8.0,proximity_scale=6.0,l2=1e-3)
    assert 0.0 <= result["validation_roc_auc"] <= 1.0
    assert 0.0 <= result["validation_pr_auc"] <= 1.0
    assert result["scope"].startswith("fit on EGNN training split only")


def test_calibration_reports_grouped_cv_statistics(tmp_path: Path) -> None:
    csv_path=tmp_path/"calibration_cv.csv"
    with csv_path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.writer(handle)
        writer.writerow([
            "pdb_id","split","prior_energy","vhh_environment_energy",
            "antigen_energy","pair_energy","amber_delta_kcal"])
        for pdb,shift in (("1aaa",0.0),("2bbb",0.2),("3ccc",-0.1),("4ddd",0.1),("5eee",-0.2)):
            for value in (0.,1.,2.):
                writer.writerow([pdb,"train",value,0.5*value,0.25*value,0.1*value,
                                 1.0+2.0*value+shift])
    result=bbh.fit_energy_calibration_csv(csv_path,tmp_path/"fit.json",0.1)
    # No family_cluster column: the folds are grouped by PDB ID.
    assert result["cv_grouping"]=="pdb_id"
    assert result["cv_scheme"].startswith("deterministic pdb_id-grouped")
    assert "cv_r2" in result and "cv_spearman" in result
    assert result["n_train_complexes"]==5
    assert "uncalibrated_rmse_kcal" in result
    assert "calibration_rmse_improvement_kcal" in result


def test_disabled_stage_skip_is_valid_prerequisite(tmp_path: Path) -> None:
    # Regression is intentionally limited to the status predicate semantics:
    # a stage explicitly disabled in YAML may be skipped without deadlocking
    # every downstream stage.
    config=_minimal_scientific_config()
    config.update(dict(
        paths={"repo_root":str(tmp_path),"dataset_dir":"dataset","checkpoint_dir":"checkpoints"},
        stages={"external_validation":False},
        hardware={},
    ))
    orchestrator=rfe.Orchestrator(config,tmp_path/"run")
    skipped=rfe.StageResult(
        "external_validation","skipped","a","b",None,"disabled")
    orchestrator._save_stage_status(skipped)
    record=orchestrator._load_stage_status("external_validation")
    assert record and record["status"]=="skipped"
    assert not config["stages"]["external_validation"]


# ---------------------------------------------------------------------------
# Patch 2: honest all-restarts-failed handling (qaoa_interface_sampler.py)
# ---------------------------------------------------------------------------

def test_all_restarts_failed_handling() -> None:
    """Stub the classical optimizer to raise on every restart; optimize_robust
    must not silently fall back to the uniform baseline as if the run
    succeeded -- it must report total algorithmic collapse honestly via
    optimizer_success=False and termination_reason=="all_restarts_failed",
    distinct from ordinary "max_evaluations_reached" budget exhaustion.
    """
    sampler = qis.XYMixerQAOASampler(
        [0.0, 2.0, 0.0, 5.0], np.zeros((4, 4)), {0: [0, 1], 1: [2, 3]},
        p=2, simulation_mode="subspace", seed=42,
    )

    with patch("nanoqc.solvers.qaoa_optimization.minimize", side_effect=RuntimeError("stubbed restart failure")):
        result = sampler.optimize_robust(max_evals=25, restarts=4, eval_shots=50)

    assert result.optimizer_success is False
    assert result.termination_reason == "all_restarts_failed"
    assert result.success is False  # legacy alias must agree with optimizer_success
    assert result.raw_result is not None
    assert result.raw_result["restart_count"] == 4
    assert len(result.raw_result["restart_exception_messages"]) == 4
    assert all("stubbed restart failure" in msg for msg in result.raw_result["restart_exception_messages"])

    # Every restart record individually reflects the same failure mode.
    assert len(result.restart_records) == 4
    assert all(r["termination_reason"] == "restart_raised_exception" for r in result.restart_records)

    # A well-formed (if degenerate -- the cost-free uniform-state baseline)
    # result is still returned, never a crash, so a caller can inspect it.
    assert result.gammas.shape == (2,)
    assert result.betas.shape == (2,)
    assert np.isfinite(result.energy)
    np.testing.assert_array_equal(result.gamma_best, result.gammas)
    np.testing.assert_array_equal(result.beta_best, result.betas)


def test_all_restarts_failed_is_distinct_from_budget_exhaustion() -> None:
    """termination_reason=="all_restarts_failed" must never be confused with
    ordinary budget exhaustion (unstubbed optimize_robust under a tight
    budget still runs real restarts and reports max_evaluations_reached)."""
    sampler = qis.XYMixerQAOASampler(
        [0.0, 2.0, 0.0, 5.0], np.zeros((4, 4)), {0: [0, 1], 1: [2, 3]},
        p=2, simulation_mode="subspace", seed=17,
    )
    result = sampler.optimize_robust(max_evals=25, restarts=4, eval_shots=30)
    assert result.termination_reason != "all_restarts_failed"
    assert result.raw_result is None


# ---------------------------------------------------------------------------
# Patch 3: pipeline integration -- multi-stage trajectory evaluation
# ---------------------------------------------------------------------------

def test_trajectory_integration() -> None:
    """A five-stage pipeline sequence (this project's canonical checkpoints:
    perturbed_input, relax_only, discrete_picked, stage1_relaxed,
    stage2_relaxed) must populate dockq_receptor_aligned_variant and
    delta_vs_previous_stage at every stage, with a schema-consistent
    (present, never omitted) delta dict even for the first stage.
    """
    ref = _make_complex(receptor_count=10, ligand_count=4, ligand_offset=(0.0, 5.0, 0.0))

    def _nudge(structure: Dict[str, Dict[str, Any]], magnitude: float) -> Dict[str, Dict[str, Any]]:
        out = copy.deepcopy(structure)
        out["H:2"]["atoms"]["CA"] = _vec(*(out["H:2"]["atoms"]["CA"] + np.array([magnitude, 0.0, 0.0])))
        return out

    stage_names = ["perturbed_input", "relax_only", "discrete_picked", "stage1_relaxed", "stage2_relaxed"]
    magnitudes = [4.0, 3.0, 2.0, 1.0, 0.0]  # monotonically improving toward the exact reference
    stage_paths = {name: f"{name}.cif" for name in stage_names}
    stage_structures = [_nudge(ref, m) for m in magnitudes]

    # evaluate_complex_metrics reads (reference, prediction) once per stage.
    read_sequence = []
    for structure in stage_structures:
        read_sequence.extend([ref, structure])

    with patch("nanoqc.structure.evaluate_complex_metrics.read_structure_atoms", side_effect=read_sequence):
        trajectory = ecm.evaluate_trajectory(
            "ref.cif", stage_paths, receptor_chains=["A"], ligand_chains=["H"],
        )

    assert trajectory["stage_order"] == stage_names
    assert [s["stage"] for s in trajectory["stages"]] == stage_names
    assert [s["stage_index"] for s in trajectory["stages"]] == list(range(5))
    assert len(trajectory["stages"]) == 5

    for stage in trajectory["stages"]:
        assert "dockq_receptor_aligned_variant" in stage
        assert "delta_vs_previous_stage" in stage
        assert isinstance(stage["delta_vs_previous_stage"], dict)  # present at every stage, never omitted

    # Schema-consistent: the first stage has no previous stage to compare
    # against, so its delta dict is empty (present, not missing/None) --
    # this matters for append_trajectory_to_csv, where every stage of one
    # trajectory must append to the same CSV columns.
    assert trajectory["stages"][0]["delta_vs_previous_stage"] == {}

    # The last stage exactly matches the reference: dockq must reach a
    # well-defined, non-None value there (Fnat/iRMSD/LRMSD all defined).
    assert trajectory["stages"][-1]["dockq_receptor_aligned_variant"] is not None
    assert trajectory["stages"][-1]["lrmsd_angstrom"] < 1e-8

    # LRMSD strictly improves (decreases) across the monotonically-nudged
    # sequence, and delta_vs_previous_stage must reflect that sign.
    lrmsds = [s["lrmsd_angstrom"] for s in trajectory["stages"]]
    for later, earlier in zip(lrmsds[1:], lrmsds[:-1]):
        assert later <= earlier + 1e-9
    for stage in trajectory["stages"][1:]:
        if "lrmsd_angstrom" in stage["delta_vs_previous_stage"]:
            assert stage["delta_vs_previous_stage"]["lrmsd_angstrom"] <= 1e-9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
