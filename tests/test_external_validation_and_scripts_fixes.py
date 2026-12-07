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


if __name__ == "__main__":
    unittest.main()
