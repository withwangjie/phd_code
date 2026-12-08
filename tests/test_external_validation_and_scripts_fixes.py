"""Dependency-independent regressions for external validation and launch scripts."""
import ast
import importlib.util
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from typing import Any, Optional
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def tree(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def function(path, name, namespace):
    node = next(n for n in ast.walk(tree(path))
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


_CLEAN_GLY_LYS_GLY_PDB = """\
ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  GLY A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   GLY A   1       2.009  -0.711  -1.231  1.00  0.00           C
ATOM      4  O   GLY A   1       1.745  -1.893  -1.448  1.00  0.00           O
ATOM      5  N   LYS A   2       2.778   0.018  -2.035  1.00  0.00           N
ATOM      6  CA  LYS A   2       3.368  -0.541  -3.245  1.00  0.00           C
ATOM      7  C   LYS A   2       4.890  -0.467  -3.202  1.00  0.00           C
ATOM      8  O   LYS A   2       5.465   0.617  -3.103  1.00  0.00           O
ATOM      9  CB  LYS A   2       2.941   0.267  -4.472  1.00  0.00           C
ATOM     10  CG  LYS A   2       3.512  -0.247  -5.783  1.00  0.00           C
ATOM     11  CD  LYS A   2       3.049   0.601  -6.957  1.00  0.00           C
ATOM     12  CE  LYS A   2       3.620   0.086  -8.269  1.00  0.00           C
ATOM     13  NZ  LYS A   2       3.166   0.917  -9.419  1.00  0.00           N
ATOM     14  N   GLY A   3       5.537  -1.625  -3.277  1.00  0.00           N
ATOM     15  CA  GLY A   3       6.993  -1.694  -3.246  1.00  0.00           C
ATOM     16  C   GLY A   3       7.542  -2.331  -4.518  1.00  0.00           C
ATOM     17  O   GLY A   3       6.784  -2.713  -5.409  1.00  0.00           O
ATOM     18  OXT GLY A   3       8.781  -2.453  -4.625  1.00  0.00           O
TER
END
"""


class ExternalValidationFixes(unittest.TestCase):
    def test_builder_signature_and_candidate_bypass(self):
        source = tree("src/nanoqc/qubo/allatom_qubo.py")
        cls = next(n for n in source.body if isinstance(n, ast.ClassDef)
                   and n.name == "AllAtomInterfaceQUBOBuilder")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        defaults = dict(zip((a.arg for a in init.args.kwonlyargs), init.args.kw_defaults))
        self.assertIs(defaults["build_candidates"].value, True)
        # Execute the actual branch that bypasses candidate generation.
        bypass = next(n for n in ast.walk(init) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "not build_candidates" and isinstance(n.body[0], ast.Continue))
        self.assertIsInstance(bypass.body[0], ast.Continue)
        loop = ast.For(target=ast.Name(id="site", ctx=ast.Store()),
                       iter=ast.List(elts=[ast.Constant(0)], ctx=ast.Load()),
                       body=[bypass, ast.Raise(exc=ast.Call(func=ast.Name(id="AssertionError", ctx=ast.Load()),
                                                          args=[], keywords=[]), cause=None)], orelse=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])),
                     "<candidate bypass>", "exec"), {"build_candidates": False})
        for node in init.body:
            if isinstance(node, ast.If) and any(isinstance(x, ast.Raise) and
                    "chi1" in ast.unparse(x) for x in node.body):
                self.assertFalse(eval(compile(ast.Expression(node.test), "<guard>", "eval"),
                                      {"build_candidates": False, "chi1_angles": [0.0]}))

    def test_relax_helper_wiring(self):
        builder = Mock()
        instance = builder.return_value
        module = types.ModuleType("nanoqc.qubo.allatom_qubo")
        module.AllAtomInterfaceQUBOBuilder = builder
        helper = function("src/nanoqc/experiments/run_external_structure_baselines.py",
                          "_relax_active_only_cif", {"Path": Path})
        with patch.dict(sys.modules, {module.__name__: module}):
            result = helper(Path("in.cif"), Path("out.cif"), ["H:1"], relax_iterations=123)
        self.assertIs(result, instance.relax_positions.return_value)
        self.assertIs(builder.call_args.kwargs["build_candidates"], False)
        self.assertNotIn("chi1_angles", builder.call_args.kwargs)
        instance.relax_positions.assert_called_once_with(instance.base_positions, Path("out.cif"), minimize_iterations=123)

    def test_multiworker_environment_before_pool(self):
        source = tree("src/nanoqc/experiments/run_external_structure_baselines.py")
        branch = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "args.workers > 1 and len(tasks) > 1")
        prefix = branch.body[:next(i for i, n in enumerate(branch.body) if isinstance(n, ast.With))]
        with patch.dict(os.environ, {"QP_OPENMM_PLATFORM": "CUDA", "QP_OPENMM_DEVICE": "0"}):
            for workers, count, expected in ((1, 2, "CUDA"), (64, 1, "CUDA"), (64, 2, "CPU")):
                ns = {"os": os, "args": types.SimpleNamespace(workers=workers), "tasks": [None] * count}
                block = ast.If(test=branch.test, body=prefix, orelse=[])
                exec(compile(ast.fix_missing_locations(ast.Module(body=[block], type_ignores=[])), "<pool setup>", "exec"), ns)
                self.assertEqual(os.environ["QP_OPENMM_PLATFORM"], expected)
            self.assertEqual(os.environ["OPENMM_CPU_THREADS"], "1")
            self.assertNotIn("QP_OPENMM_DEVICE", os.environ)

    def test_mixer_forwarding(self):
        for path, variable, target in (
            ("src/nanoqc/supplement/forcefield_sensitivity.py", "q", "argv"),
            ("src/nanoqc/pipeline/stages_structure.py", "qprimary", "sensitivity_argv"),
        ):
            assignment = next(n for n in ast.walk(tree(path)) if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == target for t in n.targets))
            elements = assignment.value.elts
            index = next(i for i, e in enumerate(elements) if isinstance(e, ast.Constant) and e.value == "--mixer-type")
            for config, expected in (({"mixer_type": "strang"}, "strang"), ({}, "complete")):
                value = eval(compile(ast.Expression(elements[index + 1]), path, "eval"), {variable: config})
                self.assertEqual(value, expected)

    def test_scripts_venv_priority_and_lf(self):
        full = (ROOT / "scripts/run_full_experiment.sh").read_text()
        plan = (ROOT / "scripts/run_natcomm_plan_b.sh").read_text()
        # Exact activation chain preserves explicit/configured invalid-venv failures.
        chain = full[full.index('if [ -n "${QP_VENV:-}" ]; then'):full.index('log "Activated virtual environment:')]
        self.assertIn(chain, plan)
        self.assertIn('SERVER_VENV_HINT="$(server_venv_hint)"', plan)
        self.assertIn('configs/server_config.yaml', plan)
        self.assertIn('>&2; exit 1;', plan)
        for name in ("run_natcomm_plan_b.sh", "formal_preflight.sh"):
            data = (ROOT / "scripts" / name).read_bytes()
            self.assertNotIn(b"\r", data)
            self.assertIn(b"/data/phd_code/.venv", data)
            self.assertNotIn(b"/data/quantum-protein/.venv", data)

    @unittest.skipUnless(importlib.util.find_spec("openmm") is not None,
                         "OpenMM is not installed")
    def test_real_relax_only_builder(self):
        from nanoqc.qubo.allatom_qubo import AllAtomInterfaceQUBOBuilder
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"QP_OPENMM_PLATFORM": "Reference"}):
            source = Path(tmp) / "protein.pdb"
            source.write_text(_CLEAN_GLY_LYS_GLY_PDB, encoding="utf-8")
            with patch("nanoqc.qubo.allatom_qubo._apply_sidechain_chis", side_effect=AssertionError("candidate generated")):
                builder = AllAtomInterfaceQUBOBuilder(source, ["A:2"], build_candidates=False, chi1_angles=[0.0])
            self.assertEqual(builder.candidates, [])
            self.assertIsNone(builder.rotamer_tables)
            self.assertTrue(builder.movable)
            result = builder.relax_positions(builder.base_positions, Path(tmp) / "relaxed.cif", minimize_iterations=0)
            self.assertEqual(result["movable_atoms"], len(builder.movable))

    def test_pyrosetta_selector_import_path(self):
        source = tree("src/nanoqc/experiments/run_external_structure_baselines.py")
        fn = next(n for n in source.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_run_pyrosetta_active_only")
        imports = [n for n in ast.walk(fn) if isinstance(n, ast.ImportFrom)
                   and any(alias.name == "ResidueIndexSelector" for alias in n.names)]
        self.assertEqual([n.module for n in imports],
                         ["pyrosetta.rosetta.core.select.residue_selector"])

    @unittest.skipUnless(
        importlib.util.find_spec("pyrosetta") is not None and importlib.util.find_spec("gemmi") is not None,
        "PyRosetta/gemmi not installed",
    )
    def test_real_pyrosetta_active_only(self):
        import gemmi
        from nanoqc.experiments.run_external_structure_baselines import _run_pyrosetta_active_only
        with tempfile.TemporaryDirectory() as tmp:
            pdb_path = Path(tmp) / "protein.pdb"
            pdb_path.write_text(_CLEAN_GLY_LYS_GLY_PDB, encoding="utf-8")
            st = gemmi.read_structure(str(pdb_path))
            st.setup_entities()
            source_cif = Path(tmp) / "input.cif"
            st.make_mmcif_document().write_file(str(source_cif))
            dest_cif = Path(tmp) / "pyrosetta_active_only.cif"
            _run_pyrosetta_active_only(source_cif, dest_cif, ["A:2"], seed=42)
            self.assertTrue(dest_cif.is_file() and dest_cif.stat().st_size > 0)
            out = gemmi.read_structure(str(dest_cif))
            self.assertEqual(len(out), 1)

    def test_exact_forces_guards_cpu_platform(self):
        src_ast = tree("src/nanoqc/qubo/allatom_openmm_forces.py")
        cls_node = next(n for n in src_ast.body if isinstance(n, ast.ClassDef)
                        and n.name == "_ExactForces")
        class _StubTables:
            @staticmethod
            def of(_sys):
                return None

        ns = {
            "Any": Any, "Optional": Optional, "math": math, "np": np,
            "_PAIR_FORCE_BUDGET": 1.0, "FIXED_POINT_FORCE_LIMIT_KJ_MOL_NM": 1e9,
            "_NonbondedTables": _StubTables,
            "_ClosePairs": None,
        }
        exec(compile(ast.Module(body=[cls_node], type_ignores=[]), "allatom_qubo.py", "exec"), ns)
        ExactForces = ns["_ExactForces"]

        class FakeQty:
            def __init__(self, val):
                self._val = val

            def value_in_unit(self, _u):
                return self._val

        class FakeCtx:
            def __init__(self, name, e_val=1.0):
                self._name = name
                self._e_val = e_val

            def getPlatform(self):
                return types.SimpleNamespace(getName=lambda: self._name)

            def getSystem(self):
                return object()

            def setPositions(self, _pos):
                pass

            def getState(self, **_kw):
                return types.SimpleNamespace(
                    getPotentialEnergy=lambda: FakeQty(self._e_val),
                    getForces=lambda asNumpy=True: FakeQty(np.array([[self._e_val, 0.0, 0.0]])),
                )

        ref_ctx = FakeCtx("Reference", e_val=12.5)
        fake_mm = types.SimpleNamespace(
            VerletIntegrator=lambda dt: object(),
            Platform=types.SimpleNamespace(getPlatformByName=lambda name: name),
            Context=lambda sys_, integ, plat: ref_ctx,
        )
        fake_unit = types.SimpleNamespace(
            nanometer=1.0, kilojoules_per_mole=1.0,
        )
        with patch.dict(sys.modules, {"openmm": fake_mm}):
            self.assertFalse(ExactForces(FakeCtx("Reference"), {0}).guarded)
            self.assertTrue(ExactForces(FakeCtx("CUDA"), {0}).guarded)
            cpu_ef = ExactForces(FakeCtx("CPU", e_val=float("inf")), {0})
            self.assertTrue(cpu_ef.guarded)
            cpu_ef.needs_reference = lambda _pos: False
            energy, forces = cpu_ef(np.zeros((1, 3)), fake_unit)
            self.assertEqual(energy, 12.5)
            self.assertTrue(np.isfinite(forces).all())
            self.assertEqual(cpu_ef.reference_evaluations, 1)

    def test_energy_falls_back_to_reference_on_float32_overflow(self):
        src_ast = tree("src/nanoqc/qubo/allatom_relaxation.py")
        cls_node = next(n for n in src_ast.body if isinstance(n, ast.ClassDef)
                        and n.name == "AllAtomRelaxationMixin")
        methods = [n for n in cls_node.body if isinstance(n, ast.FunctionDef)
                   and n.name in ("_ensure_reference_context", "energy", "energy_components")]
        stub_cls = ast.fix_missing_locations(ast.ClassDef(
            name="_BuilderSlice", bases=[], keywords=[], body=methods, decorator_list=[],
        ))
        ns = {"Any": Any, "Optional": Optional, "math": math, "np": np}
        exec(compile(ast.Module(body=[stub_cls], type_ignores=[]), "allatom_qubo.py", "exec"), ns)
        BuilderSlice = ns["_BuilderSlice"]

        class FakeQty:
            def __init__(self, val):
                self._val = val

            def value_in_unit(self, _u):
                return self._val

        class FakeCtx:
            def __init__(self, name, e_val):
                self._name = name
                self._e_val = e_val

            def getPlatform(self):
                return types.SimpleNamespace(getName=lambda: self._name)

            def setPositions(self, _pos):
                pass

            def getState(self, **_kw):
                return types.SimpleNamespace(getPotentialEnergy=lambda: FakeQty(self._e_val))

        b = BuilderSlice()
        ref_ctx = FakeCtx("Reference", -42.5)
        b.context = FakeCtx("CPU", float("inf"))
        b.system = object()
        b.energy_force_groups = {"0:NonbondedForce": 0}
        b.unit = types.SimpleNamespace(nanometer=1.0, kilocalorie_per_mole=1.0, kilocalories_per_mole=1.0)
        b.mm = types.SimpleNamespace(
            VerletIntegrator=lambda dt: object(),
            Platform=types.SimpleNamespace(getPlatformByName=lambda name: name),
            Context=lambda sys_, integ, plat: ref_ctx,
        )
        val = b.energy(np.zeros((2, 3)))
        self.assertEqual(val, -42.5)
        comps = b.energy_components()
        self.assertEqual(comps, {"0:NonbondedForce": -42.5})

    def test_rehydrogenated_geometry_uses_disk_cif_roundtrip(self):
        src_ast = tree("src/nanoqc/qubo/allatom_relaxation.py")
        cls_node = next(n for n in src_ast.body if isinstance(n, ast.ClassDef)
                        and n.name == "AllAtomRelaxationMixin")
        fn = next(n for n in cls_node.body if isinstance(n, ast.FunctionDef)
                  and n.name == "rehydrogenated_geometry")
        body_src = ast.unparse(fn)
        self.assertIn("write_structure", body_src)
        self.assertIn("strip_hydrogens=True", body_src)
        self.assertIn("PDBxFile", body_src)

        sb_ast = tree("src/nanoqc/experiments/structure_recovery_benchmark.py")
        rec_fn = next(n for n in sb_ast.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_recovery_benchmark_main")
        generator = next(n for n in ast.walk(rec_fn) if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "generator" for t in n.targets)
                         and isinstance(n.value, ast.Call))
        kw = {k.arg: ast.unparse(k.value) for k in generator.value.keywords}
        self.assertEqual(kw["force_field"], "DEFAULT_STRUCTURE_FORCE_FIELD")
        self.assertEqual(kw["build_candidates"], "args.perturbation_mode == 'chi1'")

        if importlib.util.find_spec("openmm") is not None:
            from nanoqc.qubo.allatom_qubo import AllAtomInterfaceQUBOBuilder
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"QP_OPENMM_PLATFORM": "Reference"}):
                source = Path(tmp) / "protein.pdb"
                source.write_text(_CLEAN_GLY_LYS_GLY_PDB, encoding="utf-8")
                gen = AllAtomInterfaceQUBOBuilder(source, ["A:2"], build_candidates=False, seed=42)
                _, rehyd_pos = gen.rehydrogenated_geometry(gen.base_positions, seed=42)
                written = Path(tmp) / "written.cif"
                gen.write_structure(gen.base_positions, written, strip_hydrogens=True)
                reloaded = AllAtomInterfaceQUBOBuilder(written, ["A:2"], build_candidates=False, seed=42)
                self.assertTrue(np.allclose(rehyd_pos, reloaded.base_positions, atol=1e-12, rtol=0))


    def test_switched_reference_fallback(self):
        node = next(n for n in ast.walk(tree("src/nanoqc/qubo/allatom_relaxation.py"))
                    if isinstance(n, ast.FunctionDef) and n.name == "_site_switched_energy")
        start = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "integrator" for t in n.targets))
        # Execute the actual context/closure code with a switched system stub.
        node.body = node.body[start:]
        class Context:
            def __init__(self, platform, value):
                self.platform, self.value = platform, value
                self.parameters = {}
            def getPlatform(self):
                return types.SimpleNamespace(getName=lambda: self.platform)
            def setParameter(self, name, value):
                self.parameters[name] = value
            def setPositions(self, positions):
                self.positions = positions.copy()
            def getState(self, **kw):
                return types.SimpleNamespace(getPotentialEnergy=lambda:
                    types.SimpleNamespace(value_in_unit=lambda unit: self.value))
        cpu, ref = Context("CPU", float("nan")), Context("Reference", 7.5)
        make_ref = Mock(return_value=ref)
        mm = types.SimpleNamespace(VerletIntegrator=lambda dt: object(), Context=make_ref,
            Platform=types.SimpleNamespace(getPlatformByName=lambda name: name))
        ns = {"Mapping": dict, "Optional": Optional, "Sequence": list, "self": None, "mm": mm, "system": object(),
              "names": {0: "site_on_0", 1: "site_on_1"}, "math": math,
              "_openmm_context": lambda *a: cpu}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<switched>", "exec"), ns)
        b = types.SimpleNamespace(mm=mm, base_positions=np.zeros((2, 3)),
            candidates=[dict(indices=[0], positions=np.ones((1, 3)))],
            unit=types.SimpleNamespace(nanometer=1., kilocalories_per_mole=1.))
        energy = ns[node.name](b)
        self.assertEqual(energy({0: 0}), 7.5)
        self.assertEqual(ref.parameters, {"site_on_0": 1., "site_on_1": 0.})
        self.assertTrue(np.array_equal(ref.positions, cpu.positions))
        energy({})
        self.assertEqual(make_ref.call_count, 1)
        self.assertEqual(ref.parameters["site_on_0"], 0.)
        ref.value = float("inf")
        with self.assertRaises(FloatingPointError):
            energy({})

    def test_relax_float32_disagreement(self):
        path = "src/nanoqc/qubo/allatom_relaxation.py"
        ns = {"np": np, "Path": Path, "Any": Any, "math": math,
              "topology_geometry_audit": lambda *a: {},
              "relaxation_force_audit": lambda *a, **k: {},
              "_ExactForces": lambda *a: types.SimpleNamespace(
                  reference_evaluations=0)}
        # Stop after the energy acceptance check to avoid unrelated force/file auditing.
        node = next(n for n in ast.walk(tree(path)) if isinstance(n, ast.FunctionDef)
                    and n.name == "relax_positions")
        stop = next(i for i, n in enumerate(node.body) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "audit_forces" for t in n.targets))
        node.body = node.body[:stop] + [ast.Return(value=ast.Tuple(elts=[
            ast.Name(id=n, ctx=ast.Load()) for n in ("before", "after", "before_components", "after_components")], ctx=ast.Load()))]
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), path, "exec"), ns)
        ref = Mock()
        ref.getState.return_value.getPotentialEnergy.return_value.value_in_unit.return_value = 2.
        b = types.SimpleNamespace(base_positions=np.zeros((1, 3)), movable={0}, topology=None,
            context=types.SimpleNamespace(getPlatform=lambda: types.SimpleNamespace(getName=lambda: "CPU")),
            energy=Mock(side_effect=[1., 1.01]), energy_components=lambda: {"group": 1.},
            energy_force_groups={"group": 0}, _ensure_reference_context=Mock(return_value=ref),
            write_structure=Mock(), unit=types.SimpleNamespace(nanometer=1., kilocalories_per_mole=1.))
        with tempfile.TemporaryDirectory() as tmp:
            result = ns["relax_positions"](b, b.base_positions, Path(tmp)/"out.cif", minimize_iterations=0)
        self.assertEqual(result, (2., 2., {"group": 2.}, {"group": 2.}))
        self.assertEqual(ref.setPositions.call_count, 2)
        self.assertEqual(ref.setPositions.call_args.args[0].dtype, np.float64)
        b.energy = Mock(side_effect=[1., 1.01])
        ref.getState.return_value.getPotentialEnergy.return_value.value_in_unit.side_effect = [2., 2., 3., 3.]
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "Relaxation increased"):
            ns["relax_positions"](b, b.base_positions, Path(tmp)/"out.cif", minimize_iterations=0)

    def test_resource_and_cli_wiring(self):
        ff = ast.unparse(tree("src/nanoqc/supplement/forcefield_sensitivity.py"))
        self.assertIn("raise_if_resource_error(exc, stage_hint='forcefield sensitivity'", ff)
        self.assertIn("failures=failures", ff)
        pilot = tree("src/nanoqc/experiments/run_real_complex_pilot.py")
        arg = next(n for n in ast.walk(pilot) if isinstance(n, ast.Call) and n.args
                   and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--loop-relax-iterations")
        self.assertEqual(next(k.value.value for k in arg.keywords if k.arg == "default"), 0)
        for mod_path, name in (
            ("src/nanoqc/experiments/structure_benchmarks.py", "_allatom_experiment_main"),
            ("src/nanoqc/experiments/structure_recovery_benchmark.py", "_recovery_benchmark_main"),
        ):
            fn = next(n for n in tree(mod_path).body if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertIn("if args.loop_relax_iterations != 0:", ast.unparse(fn))
        for path, name, flag in (("stages_training.py", "stage_method_sensitivity", "--mixer-type"),
                                 ("stages_external.py", "stage_external_validation", "--relax-iterations")):
            fn = next(n for n in ast.walk(tree("src/nanoqc/pipeline/"+path))
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertIn(repr(flag), ast.unparse(fn))

    def test_env_overrides_server_config(self):
        ns = {"os": os, "Path": Path, "Any": Any}
        for name in ("_resolve_data_root", "_resolve_run_root", "_resolve_tool"):
            function("src/nanoqc/pipeline/resolve_server_config.py", name, ns)
        resolver = types.SimpleNamespace(**ns)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,
                {"QP_DATA_ROOT": tmp, "QP_RUN_ROOT": tmp, "QP_TEST_TOOL": "override"}):
            server = {"paths": {"data_root": "configured", "run_root": "configured"},
                      "tools": {"tool": "configured"}}
            self.assertEqual(resolver._resolve_data_root(server), str(Path(tmp).resolve()))
            self.assertEqual(resolver._resolve_run_root(server, tmp), str(Path(tmp).resolve()))
            with patch.dict(ns, {"_find_existing": Mock(return_value="override")}):
                find = ns["_find_existing"]
                self.assertEqual(resolver._resolve_tool(server, "tool", "QP_TEST_TOOL", []), "override")
                find.assert_called_once_with(["override"], executable=True)

    def test_heavy_hex_distance_and_shell_guards(self):
        source = tree("src/nanoqc/supplement/noise_circuit_model.py")
        for n_qubits in (12, 18):
            assignment = next(n for n in ast.walk(source) if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == "d_hex" for t in n.targets))
            guard = next(n for n in ast.walk(source) if isinstance(n, ast.If)
                         and ast.unparse(n.test) == "d_hex % 2 == 0")
            ns = {"math": math, "n_qubits": n_qubits}
            exec(compile(ast.Module(body=[assignment, guard], type_ignores=[]), "<hex>", "exec"), ns)
            self.assertGreaterEqual(ns["d_hex"], 3)
            self.assertEqual(ns["d_hex"] % 2, 1)
        plan = (ROOT/"scripts/run_natcomm_plan_b.sh").read_text()
        for text in ('.run_full_experiment.lock', 'kill -0 "$PID"', 'sleep 2',
                     '[ "$STATUS" = "completed" ]', '${RUN_DIR}/logs/',
                     'ls -td "${RUN_ROOT}"/experiments_full_run_*', 'RUN_DIR="${RUN_ROOT}/$RUN_DIR"'):
            self.assertIn(text, plan)
        for path in (ROOT/"scripts").rglob("*.sh"):
            self.assertNotIn(b"\r", path.read_bytes(), str(path))

    def test_external_failures_do_not_drop_internal_methods(self):
        ns = {"Path": Path, "raise_if_resource_error": Mock(),
              "write_faspr_input": Mock(side_effect=RuntimeError("FASPR failed")),
              "_run_pyrosetta_active_only": Mock(side_effect=RuntimeError("PyRosetta failed")),
              "_relax_active_only_cif": Mock(side_effect=RuntimeError("relax failed")),
              "evaluated_row": Mock(side_effect=lambda **kw: {"method": kw["method"]})}
        worker = function("src/nanoqc/experiments/run_external_structure_baselines.py", "_external_case_worker", ns)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); seed_dir = root/"seed_42"; (seed_dir/"experiment").mkdir(parents=True)
            for method in ("qaoa", "sa", "uniform", "greedy"):
                (seed_dir/"experiment"/(method+"_relaxed.cif")).touch()
            rows, failures = worker(("target", "42", str(seed_dir/"perturbed.cif"), "native.cif",
                [], [], [], "faspr", None, str(root/"out"), 123, True, 1000, "amber14_a50", True))
        self.assertEqual([r["method"] for r in rows], ["qaoa", "sa", "uniform", "greedy"])
        self.assertEqual(len(failures), 4)
        self.assertTrue(all(c.kwargs["timeout_seconds"] == 123 for c in ns["evaluated_row"].call_args_list))


    def test_phenix_timeout_propagation(self):
        path = "src/nanoqc/experiments/run_external_structure_baselines.py"
        import re
        ns = {"Path": Path, "re": re, "run_checked": Mock(return_value=
              types.SimpleNamespace(stdout="clashscore = 1.5", stderr=""))}
        fn = function(path, "phenix_clashscore", ns)
        self.assertEqual(fn(Path("phenix"), Path("input.cif"), timeout=17), 1.5)
        ns["run_checked"].assert_called_once_with(["phenix", "input.cif"], timeout=17)
        ns = {"Path": Path, "evaluate_atomistic_prediction": Mock(return_value={
            "sidechain_rmsd_angstrom": 0., "chi1_recovery_rate": 1., "fnat": 1., "num_severe_clashes": 0}),
            "sha256": lambda p: "digest", "json": __import__("json"),
            "phenix_clashscore": Mock(return_value=1.5)}
        row = function(path, "evaluated_row", ns)
        row(target="a", seed="42", method="qaoa", reference=Path("native.cif"),
            prediction=Path("input.cif"), active=[], alignment=[], partners=[],
            phenix_executable=Path("phenix"), timeout_seconds=17)
        ns["phenix_clashscore"].assert_called_once_with(Path("phenix"), Path("input.cif"), timeout=17)

    def test_cli_facades_register_main_module_singleton(self):
        for rel, canonical in (
            ("src/nanoqc/data/audit_all_datasets.py", "nanoqc.data.audit_all_datasets"),
            ("src/nanoqc/data/build_final_pyg_dataset.py", "nanoqc.data.build_final_pyg_dataset"),
            ("src/nanoqc/model/train_egnn_pruning.py", "nanoqc.model.train_egnn_pruning"),
            ("src/nanoqc/experiments/run_real_complex_pilot.py", "nanoqc.experiments.run_real_complex_pilot"),
            ("src/nanoqc/experiments/generate_energy_calibration_dataset.py", "nanoqc.experiments.generate_energy_calibration_dataset"),
            ("src/nanoqc/solvers/qaoa_interface_sampler.py", "nanoqc.solvers.qaoa_interface_sampler"),
            ("src/nanoqc/structure/evaluate_complex_metrics.py", "nanoqc.structure.evaluate_complex_metrics"),
            ("src/nanoqc/pipeline/run_full_experiment.py", "nanoqc.pipeline.run_full_experiment"),
            ("src/nanoqc/model/model_egnn_pruning.py", "nanoqc.model.model_egnn_pruning"),
            ("src/nanoqc/supplement/error_budget_and_reranking.py", "nanoqc.supplement.error_budget_and_reranking"),
            ("src/nanoqc/supplement/noise_simulation.py", "nanoqc.supplement.noise_simulation"),
        ):
            src_text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn('if __name__ in ("__main__", "__mp_main__"):', src_text, rel)
            self.assertIn(f'sys.modules.setdefault("{canonical}", sys.modules[__name__])', src_text, rel)


if __name__ == "__main__":
    unittest.main()
