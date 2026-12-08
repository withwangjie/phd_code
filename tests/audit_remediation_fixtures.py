from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import nanoqc.structure.evaluate_complex_metrics as ecm
import nanoqc.solvers.qaoa_interface_sampler as qis
import nanoqc.qubo.subgraph_to_qubo as stq
import nanoqc.pipeline.run_full_experiment as rfe
import nanoqc.experiments.batch_benchmark_hard_set as bbh
import nanoqc.inference.analyze_structure_recovery as asr
import nanoqc.data.build_independence_cluster_map as bicm
import nanoqc.model.train_egnn_pruning as tep


# ---------------------------------------------------------------------------
# Shared synthetic-structure fixtures
# ---------------------------------------------------------------------------

def _vec(*xyz: float) -> np.ndarray:
    array = np.array(xyz, dtype=np.float64)
    array.setflags(write=False)
    return array


# Backbone+CB template with an exact 1.33 A peptide-bond spacing when
# consecutive residues are offset by _SPACING along x -- matches this
# project's existing offline-test geometry convention (see
# test_evaluate_complex_metrics.py's _TEMPLATE/_backbone_chain).
_TEMPLATE: Dict[str, Tuple[float, float, float]] = dict(
    N=(0.0, 0.0, 0.0), CA=(1.46, 0.4, 0.0), C=(2.0, -0.6, 0.0), O=(2.0, -0.6, 1.8), CB=(1.46, 1.9, 0.3),
)
_SPACING = 3.33


def _backbone_chain(
    chain: str, start_seqid: int, count: int, *, name: str = "ALA", base: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Dict[str, Dict[str, Any]]:
    """``count`` ALA residues in a straight peptide-bonded chain starting at ``base``."""
    residues: Dict[str, Dict[str, Any]] = {}
    for i in range(count):
        offset = np.array(base) + np.array([i * _SPACING, 0.0, 0.0])
        atoms = {n: _vec(*(np.array(p) + offset)) for n, p in _TEMPLATE.items() if n != "CB" or name != "GLY"}
        residues[f"{chain}:{start_seqid + i}"] = dict(
            chain=chain, seqid=start_seqid + i, icode="", name=name, altloc="", atoms=atoms,
        )
    return residues


def _make_complex(
    receptor_count: int = 20, ligand_count: int = 4,
    ligand_offset: Tuple[float, float, float] = (0.0, 5.0, 0.0),
) -> Dict[str, Dict[str, Any]]:
    """A two-chain (receptor 'A', ligand 'H') all-ALA synthetic complex."""
    receptor = _backbone_chain("A", 1, receptor_count)
    ligand = _backbone_chain("H", 1, ligand_count, base=ligand_offset)
    return {**receptor, **ligand}


def _minimal_scientific_config() -> Dict[str, Any]:
    return {
        "quantum_protocol": {
            "algorithm": "xy_qaoa",
            "encoding": "one_hot_rotamer_registers",
            "mixer": "local_xy",
            "initial_state": "wstate",
            "simulation_scope": "exact_feasible_subspace_classical_simulation",
            "primary": {
                "depth": 2,
                "max_evals": 90,
                "objective": "cvar",
                "restarts": 4,
                "cvar_alpha": 0.10,
                "eval_shots": 500,
                "output_shots": 1000,
                "parameter_scale": "max_coefficient",
            },
            "benchmark_ablation": {
                "objectives": ["mean", "cvar"],
                "restarts": [1, 4],
            },
            "development_sensitivity": {
                "depths": [1, 2, 3],
                "max_evals": [90, 180, 300],
                "eval_shots": [200, 500, 1000],
                "cvar_alpha": [0.05, 0.10, 0.25, 0.50, 1.0],
            },
        },
        "queue_freeze": {
            "homology_isolation": {
                "vhh_full_chain_identity": 0.80,
                "cdr_h3_identity": 0.50,
                "antigen_identity": 0.30,
                "antigen_min_length_coverage": 0.70,
            },
            "graph_build": {
                "interface_label_cutoff_angstrom": 4.5,
                "interface_sensitivity_cutoffs_angstrom": [3.5, 5.0],
                "intra_chain_ca_cutoff_angstrom": 8.0,
                "cross_partner_knn_k": 3,
                "min_interface_residues": 15,
                "include_db55_auxiliary": False,
            },
            "validation_queue": {"sites": 6},
        },
        "egnn_train": {"amp": False},  # A20: formal EGNN training is FP32
        "qc_benchmark": {
            "active_sites": [6],
            "antigen_guidance_weight": 0.25,
            "antigen_proximity_scale_angstrom": 6.0,
            "contact_ca_cutoff_angstrom": 8.0,
            "coarse_force_field": {
                "cutoff_angstrom": 8.0,
                "softcore_delta_angstrom": 0.5,
                "hard_core_fraction": 0.72,
                "hard_sphere_penalty": 25.0,
                "lj_repulsion_cap": 50.0,
                "lj_attraction_cap": 5.0,
                "coulomb_cap": 20.0,
                "dielectric_base": 4.0,
                "dielectric_slope": 2.0,
                "thermal_energy_kcal": 0.593,
            },
        },
        "structure_experiment": {
            "antigen_guidance_weight": 0.25,
            "antigen_proximity_scale_angstrom": 6.0,
            "contact_ca_cutoff_angstrom": 8.0,
        },
    }
