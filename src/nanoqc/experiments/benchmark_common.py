"""Code-fingerprint list shared by every benchmark mode's provenance record.
"""
from __future__ import annotations


# Shared helper modules (factored-out helpers plus the formal quantum instance/resource modules) imported by the modules
# fingerprinted below; they are hashed alongside them in every code_sha256.
SHARED_HELPER_MODULES = ("repo_io.py", "paired_statistics.py", "residue_tables.py", "safe_graph_load.py",
                         "device_errors.py",
                         "instance.py", "resource_estimation.py",
                         "egnn_layers.py",
                         # subgraph_to_qubo.py re-exports these; the QUBO code itself lives here.
                         "atomistic_structure.py",
                         "qubo_types.py",
                         "rotamer_library.py",
                         "coarse_qubo.py",
                         "coarse_qubo_rotamers.py",
                         "ising.py",
                         "allatom_openmm_forces.py",
                         "allatom_geometry.py",
                         "allatom_relaxation.py",
                         "allatom_qubo.py",
                         "physical_quality.py",
                         "training_energy_diagnostic.py",
                         # batch_benchmark_hard_set.py dispatches; the modes themselves live here.
                         "benchmark_common.py",
                         "hard_set_evaluation.py",
                         "hard_set_target_eval.py",
                         "research_ablation.py",
                         "ablation_case_runner.py",
                         "calibration_fit.py",
                         "benchmark_statistics.py",
                         "structure_benchmarks.py",
                         "structure_recovery_benchmark.py",
                         # qaoa_interface_sampler.py / evaluate_complex_metrics.py re-export these.
                         "qaoa_cli.py",
                         "qaoa_results.py",
                         "qaoa_robust_optimization.py",
                         "qaoa_optimization.py",
                         "qaoa_classical_baselines.py",
                         "qaoa_sampling.py",
                         "complex_atoms.py",
                         "complex_trajectory_metrics.py",
                         "side_chain_metrics.py",
                         )
