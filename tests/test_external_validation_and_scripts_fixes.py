"""Dependency-independent regressions for external validation and launch scripts."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def tree(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def function(path, name, namespace):
    node = next(n for n in ast.walk(tree(path))
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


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
        from openmm import app
        from nanoqc.qubo.allatom_qubo import AllAtomInterfaceQUBOBuilder
        # OpenMM ships this complete protein/water fixture with its app package.
        fixture = Path(app.__file__).parent / "data" / "test.pdb"
        pdb = app.PDBFile(str(fixture))
        model = app.Modeller(pdb.topology, pdb.positions)
        model.deleteWater()
        for chain in model.topology.chains():
            chain.id = chain.id.strip() or "A"
        residue = next(r for r in model.topology.residues() if r.name == "LYS")
        rid = f"{residue.chain.id}:{residue.id}{residue.insertionCode.strip()}"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"QP_OPENMM_PLATFORM": "Reference"}):
            source = Path(tmp) / "protein.pdb"
            with source.open("w") as handle:
                app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
            with patch("nanoqc.qubo.allatom_qubo._apply_sidechain_chis", side_effect=AssertionError("candidate generated")):
                builder = AllAtomInterfaceQUBOBuilder(source, [rid], build_candidates=False, chi1_angles=[0.0])
            self.assertEqual(builder.candidates, [])
            self.assertIsNone(builder.rotamer_tables)
            self.assertTrue(builder.movable)
            result = builder.relax_positions(builder.base_positions, Path(tmp) / "relaxed.cif", minimize_iterations=0)
            self.assertEqual(result["movable_atoms"], len(builder.movable))


if __name__ == "__main__":
    unittest.main()
