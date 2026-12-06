"""Pure NumPy/SciPy verification tests for NatComm Plan B modules and audit fixes."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nanoqc.common import seed_streams
from nanoqc.data.sequence_identity import SUBDOMAIN_CONTAINMENT_THRESHOLD, subdomain_containment_identity
from nanoqc.experiments.fit_qaoa_transfer_parameters import canonicalize_qaoa_angles
from nanoqc.pipeline.orchestrator_common import STAGE_PREREQUISITES
from nanoqc.reporting.report_common import STAGE_ORDER
from nanoqc.solvers.qaoa_interface_sampler import VALID_MIXER_TYPES, XYMixerQAOASampler
from nanoqc.supplement import codesign_hardness, error_budget_and_reranking, mixer_symmetry_ablation
from nanoqc.supplement import noise_simulation as noise
from nanoqc.supplement.common import PRIMARY_OPTIMIZATION_KEY, feasible_ground


def _synthetic_instance(sites: int = 3, states: int = 3, seed: int = 11):
    rng = np.random.default_rng(seed)
    m = sites * states
    pair = np.triu(rng.normal(scale=0.8, size=(m, m)), 1)
    groups = {s: list(range(s * states, (s + 1) * states)) for s in range(sites)}
    for g in groups.values():
        for a in g:
            for b in g:
                if a != b:
                    pair[min(a, b), max(a, b)] = 0.0
    self_e = rng.normal(scale=1.2, size=m)
    return self_e, pair, groups


def _write_synthetic_case(run_dir: Path, name: str, sampler: XYMixerQAOASampler, sites: int, pdb: str) -> None:
    params = np.array([0.31, -0.17, 0.42, 0.23], dtype=float)
    ground, energy, omega = feasible_ground(sampler)
    probs = np.abs(sampler.subspace_state(params)) ** 2
    keys = list(sampler.feasible_energy_map())
    ground_set = set(ground)
    exact = float(sum(probs[i] for i, b in enumerate(keys) if b in ground_set))
    circuit = noise.FullRegisterCircuit(sampler, params)
    metrics = [
        dict(
            solver="qaoa",
            qaoa_objective="cvar",
            qaoa_restarts=4,
            outputs=1000,
            exact_ground_probability=exact,
            log10_ground_amplification_exact=math.log10(max(1e-15, exact) / (len(ground) / omega)),
            qaoa_two_qubit_gates=circuit.two_qubit_gates,
        )
    ]
    case = dict(
        config=dict(
            pdb_id=pdb,
            pruning="egnn",
            radius=6.0,
            depth=sampler.p,
            max_evals=90,
            active_sites=sites,
            mixer_type=sampler.mixer_type,
        ),
        metrics=metrics,
        ground_energy=energy,
        optimizations={
            PRIMARY_OPTIMIZATION_KEY: dict(
                gammas=params[: sampler.p].tolist(),
                betas=params[sampler.p :].tolist(),
                total_opt_shots=45000,
            )
        },
        quantum_instance=dict(
            physical_self=sampler.physical_self.tolist(),
            physical_pair=sampler.physical_pair.tolist(),
            site_to_variables={str(k): v for k, v in sampler.site_to_variables.items()},
        ),
    )
    folder = run_dir / "qc_benchmark" / "cases"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(case), encoding="utf-8")


class TestNatCommUpgrades(unittest.TestCase):
    def test_mixer_zero_gamma_uniformity_and_permutation_invariance(self) -> None:
        h, j, groups = _synthetic_instance(sites=3, states=3, seed=7)
        # Exact complete-graph mixer stabilizes uniform W-state strictly at gamma=0.
        complete_sampler = XYMixerQAOASampler(h, j, groups, p=2, mixer_type="complete", simulation_mode="subspace")
        probs = np.abs(complete_sampler.subspace_state(np.array([0.0, 0.0, 0.43, 0.27]))) ** 2
        self.assertLess(float(np.max(np.abs(probs - 1.0 / len(probs)))), 1e-12)
        # By contrast, sequential Trotter mixer exhibits non-uniform zero-gamma drift.
        trot_sampler = XYMixerQAOASampler(h, j, groups, p=2, mixer_type="trotter_ordered", simulation_mode="subspace")
        trot_probs = np.abs(trot_sampler.subspace_state(np.array([0.0, 0.0, 0.43, 0.27]))) ** 2
        self.assertGreater(float(np.max(np.abs(trot_probs - 1.0 / len(trot_probs)))), 1e-4)

        # Complete mixer is strictly invariant under intra-site variable permutations.
        base = XYMixerQAOASampler(h, j, groups, p=2, mixer_type="complete", simulation_mode="subspace")
        perm = base.with_permuted_variables(perm_seed=99)
        params = np.array([0.25, -0.15, 0.4, 0.3])
        base_map = base.feasible_energy_map()
        perm_map = perm.feasible_energy_map()
        self.assertTrue(np.allclose(sorted(base_map.values()), sorted(perm_map.values()), atol=1e-12))
        base_gs = base.enumerate_ground_states()
        perm_gs = perm.enumerate_ground_states()
        self.assertAlmostEqual(base_gs.energy, perm_gs.energy, places=12)

        p_base = np.abs(base.subspace_state(params)) ** 2
        p_perm = np.abs(perm.subspace_state(params)) ** 2
        g_base = sum(p_base[i] for i, b in enumerate(base_map) if b in set(base_gs.states))
        g_perm = sum(p_perm[i] for i, b in enumerate(perm_map) if b in set(perm_gs.states))
        self.assertAlmostEqual(g_base, g_perm, places=12)

    def test_sampling_solvers_dp_and_hardness(self) -> None:
        h, j, groups = _synthetic_instance(sites=4, states=3, seed=19)
        sampler = XYMixerQAOASampler(h, j, groups, p=2, mixer_type="complete", simulation_mode="subspace")
        truth = sampler.enumerate_ground_states()
        fmap = sampler.feasible_energy_map()
        self.assertEqual(len(fmap), truth.configuration_count)
        for bits, e in list(fmap.items())[:15]:
            self.assertAlmostEqual(e, sampler.physical_energy(np.asarray(bits, dtype=np.int8)), places=12)

        dp = sampler.treewidth_dp()
        self.assertAlmostEqual(dp["energy"], truth.energy, places=12)

        g_counts, g_evals, g_best, _ = sampler.greedy_search(num_reads=32, max_passes=20, seed=5)
        self.assertGreater(g_evals, 0)
        self.assertEqual(sum(g_counts.values()), 32)
        self.assertGreaterEqual(g_best, truth.energy - 1e-12)

        sa = sampler.simulated_annealing(num_reads=20, site_passes=25, seed=6, ground_state=truth)
        for idx, (bits, _) in enumerate(sa.counts.items()):
            exact_e = sampler.physical_energy(np.asarray(bits, dtype=np.int8))
            self.assertIn(round(exact_e, 9), {round(float(x), 9) for x in sa.read_energies})

        pt = sampler.parallel_tempering(num_reads=16, site_passes=25, num_replicas=4, seed=7, ground_state=truth)
        self.assertEqual(len(pt.read_energies), 16)
        self.assertGreaterEqual(pt.best_energy, truth.energy - 1e-12)

        hard = sampler.compute_instance_hardness()
        self.assertGreaterEqual(hard["treewidth"], 0)
        self.assertGreaterEqual(hard["num_local_minima"], 1)
        self.assertGreaterEqual(hard["spectral_gap"], 0.0)

    def test_full_register_all_mixers_readout_compilation_and_h3_guards(self) -> None:
        h, j, groups = _synthetic_instance(sites=3, states=3, seed=29)
        params = np.array([0.33, -0.21, 0.41, 0.19])
        for mixer in VALID_MIXER_TYPES:
            sampler = XYMixerQAOASampler(h, j, groups, p=2, mixer_type=mixer, simulation_mode="subspace")
            circuit = noise.FullRegisterCircuit(sampler, params)
            full = circuit.run()
            self.assertAlmostEqual(float(full.sum()), 1.0, places=12)
            self.assertLess(float(full[~circuit.feasible].sum()), 1e-12)
            sub = np.abs(sampler.subspace_state(params)) ** 2
            for idx, bits in enumerate(sampler.feasible_energy_map()):
                self.assertAlmostEqual(float(full[circuit.index_of(bits)]), float(sub[idx]), places=12)

        # Pauli X leakage and readout bit-flip channel
        sampler = XYMixerQAOASampler(h, j, groups, p=2, mixer_type="complete", simulation_mode="subspace")
        circuit = noise.FullRegisterCircuit(sampler, params)
        first_xy = next(i for i, g in enumerate(circuit.gates) if g[0] == "xy")
        leaked = circuit.run({first_xy: 4})
        self.assertAlmostEqual(float(leaked.sum()), 1.0, places=12)
        self.assertGreater(float(leaked[~circuit.feasible].sum()), 0.5)

        ro_probs = noise.apply_readout_bitflip(leaked, circuit.n, 0.02)
        self.assertAlmostEqual(float(ro_probs.sum()), 1.0, places=12)
        ground, _, omega = feasible_ground(sampler)
        g_idx = [circuit.index_of(b) for b in ground]
        ro_stats = noise.readout_leakage_metrics(leaked, circuit, g_idx, omega, 0.02)
        self.assertGreater(ro_stats["false_feasible_leakage_fraction"], 0.0)

        comp = noise.estimate_compiled_gate_counts({}, sampler)
        self.assertGreaterEqual(comp["heavy_hex_two_qubit_gates"], comp["all_to_all_two_qubit_gates"])

        # H3 critical_epsilon guards + 2x / 10x targets
        self.assertEqual(noise.critical_epsilon(0.0, 1, 27, 9, 100, 0.0), 0.0)
        self.assertEqual(noise.critical_epsilon(float("nan"), 1, 27, 9, 100, 0.0), 0.0)
        self.assertEqual(noise.critical_epsilon(1.0, 27, 27, 9, 100, 0.0), 0.0)
        e1 = noise.critical_epsilon(0.5, 1, 27, 9, 100, 0.0)
        e2 = noise.critical_epsilon(0.5, 1, 27, 9, 100, math.log10(2.0))
        e10 = noise.critical_epsilon(0.5, 1, 27, 9, 100, 1.0)
        self.assertTrue(0.0 < e10 <= e2 <= e1 <= 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            _write_synthetic_case(run, "a.json", sampler, 3, "1abc")
            _write_synthetic_case(
                run, "b.json",
                XYMixerQAOASampler(h, j, groups, p=2, seed=8, mixer_type="complete", simulation_mode="subspace"),
                3, "2xyz",
            )
            rc = noise.main(
                ["--run-dir", str(run), "--trajectory-sites", "3", "--trajectories", "4",
                 "--epsilons", "0", "0.001", "--compiled-two-qubit-gates", "3:60"]
            )
            self.assertEqual(rc, 0)
            out = run / "analysis" / "a64" / "noise"
            self.assertTrue((out / "noise_trajectories.csv").is_file())
            self.assertTrue((out / "noise_white_model.csv").is_file())
            self.assertTrue((out / "noise_summary.md").is_file())
            self.assertIn("ro_01_false_feasible_fraction", (out / "noise_trajectories.csv").read_text(encoding="utf-8"))
            self.assertIn("critical_epsilon_amplification_2x", (out / "noise_white_model.csv").read_text(encoding="utf-8"))

    def test_canonicalization_containment_seeds_and_stages(self) -> None:
        g, b = canonicalize_qaoa_angles([-0.2, 0.3], [math.pi + 0.4, -0.1])
        self.assertGreater(g[0], 0.0)
        self.assertTrue(all(0.0 <= float(x) < math.pi for x in b))

        domain = "MKWVTFISLLLLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAK"
        full = "ZZZZZ" + domain + "YYYYY" * 30
        score = subdomain_containment_identity(domain, full)
        self.assertGreaterEqual(score, SUBDOMAIN_CONTAINMENT_THRESHOLD)
        self.assertEqual(subdomain_containment_identity("ACDEFG", full), 0.0)

        with self.assertRaises(ValueError):
            seed_streams.derive_streams(True)  # type: ignore[arg-type]
        streams = seed_streams.derive_streams(42)
        self.assertEqual(len(streams), 7)

        self.assertIn("quantum_exploration", STAGE_PREREQUISITES["final_report"])
        self.assertIn("quantum_exploration", STAGE_ORDER)

    def test_plan_b_modules_end_to_end_synthetic(self) -> None:
        h, j, groups = _synthetic_instance(sites=3, states=3, seed=41)
        sampler = XYMixerQAOASampler(h, j, groups, p=1, mixer_type="complete", simulation_mode="subspace")

        ablation_rows = mixer_symmetry_ablation.evaluate_sampler_ablation(
            sampler,
            mixers=("complete", "trotter_ordered"),
            perm_seeds=(11, 22),
            max_evals=15,
            restarts=1,
            eval_shots=100,
            output_shots=200,
            case_label="syn.json",
            pdb_id="1syn",
        )
        summary_mix = mixer_symmetry_ablation.summarize_rows(ablation_rows)
        self.assertIn("complete", summary_mix["by_mixer"])
        complete_summary = summary_mix["by_mixer"]["complete"]
        self.assertLess(abs(complete_summary["orderings"]["energy_sorted"]["mean_gamma0_log10_amp"]), 1e-10)
        self.assertLess(abs(complete_summary["orderings"]["random_permuted"]["mean_gamma0_log10_amp"]), 1e-10)
        self.assertTrue(math.isfinite(complete_summary["mean_symmetry_bias_delta"]))

        wt_row = codesign_hardness.benchmark_instance_all_solvers(
            sampler, regime="wild_type", case_label="syn.json", pdb_id="1syn",
            active_sites=3, outputs=100, max_evals=15, restarts=1, seed=42,
        )
        frust_sampler = codesign_hardness.synthesize_frustrated_regime(sampler, frustration_scale=4.0, seed=43)
        frust_row = codesign_hardness.benchmark_instance_all_solvers(
            frust_sampler, regime="codesign_frustrated_x4", case_label="syn.json", pdb_id="1syn",
            active_sites=3, outputs=100, max_evals=15, restarts=1, seed=42,
        )
        self.assertAlmostEqual(wt_row["dp_gap"], 0.0, places=10)
        self.assertAlmostEqual(frust_row["dp_gap"], 0.0, places=10)
        summary_cd = codesign_hardness.summarize_codesign([wt_row, frust_row])
        self.assertEqual(summary_cd["total_rows"], 2)

        e_true = np.array([-5.0, -3.5, -2.0, 0.5, 2.0, 4.0])
        e_good = np.array([-4.8, -3.2, -1.9, 0.6, 2.1, 4.2])
        e_bad = np.array([2.0, -1.0, 3.0, -5.0, 0.0, 1.5])
        self.assertAlmostEqual(error_budget_and_reranking.boltzmann_kl_divergence(e_true, e_true), 0.0, places=12)
        m_good = error_budget_and_reranking.landscape_pair_metrics(e_true, e_good)
        m_bad = error_budget_and_reranking.landscape_pair_metrics(e_true, e_bad)
        self.assertGreater(m_good["spearman_rho"], 0.9)
        self.assertLess(m_good["boltzmann_kl"], m_bad["boltzmann_kl"])

        cands = [
            dict(qaoa_probability=0.40, discrete_energy_kcal=-4.0, relaxed_energy_kcal=-1.0, final_rmsd=2.5),
            dict(qaoa_probability=0.30, discrete_energy_kcal=-3.8, relaxed_energy_kcal=-6.5, final_rmsd=0.8),
            dict(qaoa_probability=0.20, discrete_energy_kcal=-3.5, relaxed_energy_kcal=-3.0, final_rmsd=1.4),
        ]
        rk = error_budget_and_reranking.rerank_candidates(cands, k_values=(1, 3))
        self.assertEqual(len(rk), 2)
        self.assertLess(rk[1]["selected_rmsd"], rk[0]["selected_rmsd"])

    def test_error_budget_and_reranking_real_run_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cal_dir = run / "calibration"
            cal_dir.mkdir(parents=True)
            (cal_dir / "coarse_to_amber.json").write_text(
                json.dumps(
                    dict(
                        intercept=1.0,
                        prior_weight=0.5,
                        vhh_environment_weight=0.5,
                        antigen_weight=0.5,
                        pair_weight=0.5,
                    )
                ),
                encoding="utf-8",
            )
            (cal_dir / "coarse_to_amber_train.csv").write_text(
                "pdb_id,prior_energy,vhh_environment_energy,antigen_energy,pair_energy,amber_delta_kcal\n"
                "1syn,-1.0,0.2,0.1,-0.3,-10.0\n"
                "1syn,-0.5,0.4,0.2,-0.1,-5.0\n"
                "1syn,0.5,0.8,0.6,0.2,4.0\n"
                "1syn,1.2,1.0,0.9,0.5,12.0\n",
                encoding="utf-8",
            )

            exp_dir = run / "validation_queue" / "results" / "1syn" / "seed_42" / "experiment"
            exp_dir.mkdir(parents=True)
            np.savez(
                exp_dir / "allatom_qubo.npz",
                physical_self=np.array([-2.0, 0.5, -1.0, 1.0], dtype=np.float64),
                physical_pair=np.zeros((4, 4), dtype=np.float64),
            )
            (exp_dir / "allatom_mapping.json").write_text(
                json.dumps(dict(metadata=dict(physical_constant_offset=-100.0))),
                encoding="utf-8",
            )
            for method, bits, rel_e, rmsd in (
                ("qaoa", [1, 0, 0, 1], -102.0, 1.2),
                ("sa", [1, 0, 1, 0], -104.5, 0.7),
                ("uniform", [0, 1, 1, 0], -100.2, 1.8),
                ("greedy", [0, 1, 0, 1], -99.5, 2.1),
            ):
                payload = dict(
                    selected_bits=bits,
                    relaxation=dict(
                        discrete_energy_kcal=-101.0,
                        relaxed_energy_kcal=rel_e,
                        qubo_energy_kcal=-101.0,
                    ),
                    structure_after_relaxation=dict(sidechain_rmsd_angstrom=rmsd),
                )
                if method == "qaoa":
                    payload["counts"] = [
                        dict(bits=[1, 0, 0, 1], count=60),
                        dict(bits=[1, 0, 1, 0], count=30),
                        dict(bits=[0, 1, 1, 0], count=10),
                    ]
                (exp_dir / f"{method}_result.json").write_text(json.dumps(payload), encoding="utf-8")

            rc = error_budget_and_reranking.main(
                ["--run-dir", str(run), "--k-values", "1", "3", "--workers", "1"]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(
                (run / "analysis" / "a64" / "plan_b_error_reranking" / "error_reranking_summary.json")
                .read_text(encoding="utf-8")
            )
            self.assertGreater(summary["pair_count"], 0)
            self.assertEqual(summary["calibration_pair_count"], 4)
            self.assertEqual(summary["validation_pair_count"], 4)
            self.assertGreater(summary["rerank_rows"], 0)
            self.assertIn("calibration_coarse_uncalibrated_vs_amber", summary["error_budget"])
            self.assertIn("validation_allatom_discrete_vs_relaxed", summary["error_budget"])


if __name__ == "__main__":
    unittest.main()
