# SPDX-License-Identifier: Apache-2.0
"""The solver modules of a T2 run are imported after Kit has started, and each file they load is the file the pre-Kit record names.

Why: an import of a solver module before Kit binds the pip 'warp' (1.18.0), and Kit's own warp is then shadowed. The slot 1 run (4656d5e) ended
in the Isaac Sim extensions for that reason. The stub dry run stops at the first simulator call, so what comes after it is checked here: the order
of the import and the confirmation in the copy's syntax tree (comments and strings are not code). The confirmation itself
(t2_start_guard.confirm_after_kit) is unit-tested with stand-in modules in test_elrobot_t2_start_guard.py. The start guard's own record, made
in a fresh process, must bind no solver file and no warp.
"""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
COPY = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))
import t2_start_guard as G  # noqa: E402

#: The names that must not be bound before Kit has started: warp itself, the solver files, and the module that imports them.
FORBIDDEN_BEFORE_KIT = ("warp", "t2_mpm_tofu", "simfoundry.cutting.mpm", "simfoundry.cutting.press_plate",
                        "simfoundry.cutting.two_tool_cosim", "simfoundry.cutting.og_two_tool_cosim")


def _tree():
    return ast.parse(COPY.read_text(encoding="utf-8"))


def _main(tree):
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(mains) == 1, "the copy has one main()"
    return mains[0]


def _make_env_stmt(main):
    stmts = [s for s in main.body if isinstance(s, ast.Assign) and "make_env" in ast.unparse(s.value)]
    assert len(stmts) == 1, "main() makes the environment in one assignment"
    return stmts[0]


def _bound_names(node):
    """The module names an import statement names: each module, and each name imported from a module, dotted."""
    if isinstance(node, ast.Import):
        return {a.name for a in node.names}
    names = {node.module} if node.module else set()
    names |= {f"{node.module}.{a.name}" for a in node.names} if node.module else set()
    return names


def _forbidden(names):
    return {n for n in names for f in FORBIDDEN_BEFORE_KIT if n == f or n.startswith(f + ".")}


def test_no_solver_or_warp_is_imported_outside_main_or_before_the_environment_is_made():
    tree = _tree()
    main = _main(tree)
    make_env = _make_env_stmt(main)
    found = [(node, hit) for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
             for hit in [_forbidden(_bound_names(node))] if hit]
    for node, hit in found:
        inside_main = main.lineno <= node.lineno <= main.end_lineno
        assert inside_main and node.lineno > make_env.lineno, (
            f"episode_t2.py:{node.lineno} imports {sorted(hit)} outside main() or before make_env (line {make_env.lineno}): "
            "the import binds the pip warp before Kit")
    assert [sorted(hit) for _node, hit in found] == [["t2_mpm_tofu"]], "the one solver import is the one after Kit"


def test_the_solver_import_comes_after_the_environment_and_the_confirmation_follows_it_at_once():
    main = _main(_tree())
    make_env = _make_env_stmt(main)
    imports = [i for i, s in enumerate(main.body) if isinstance(s, ast.Import) and [a.name for a in s.names] == ["t2_mpm_tofu"]]
    assert len(imports) == 1, "the copy imports t2_mpm_tofu once, in main()"
    i = imports[0]
    assert main.body.index(make_env) < i, "the solver import comes after make_env has returned"
    nxt = main.body[i + 1]
    assert isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Call), "the statement after the import is a call"
    assert ast.unparse(nxt.value.func) == "t2_start_guard.confirm_after_kit"
    assert [ast.unparse(a) for a in nxt.value.args] == ["PROVENANCE"]


def test_the_solver_module_name_is_used_only_after_its_import():
    main = _main(_tree())
    imp = [s for s in main.body if isinstance(s, ast.Import) and [a.name for a in s.names] == ["t2_mpm_tofu"]][0]
    uses = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Name) and n.id == "t2_mpm_tofu"]
    assert uses and all(line > imp.lineno for line in uses), uses


def test_the_start_guard_record_binds_no_solver_module_and_no_warp():
    """A fresh process: the record is made, and afterwards no warp and no solver module is in sys.modules."""
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(TWOARM)!r})\n"
        "import t2_start_guard as G\n"
        f"prov = G.provenance({str(ROOT)!r})\n"
        "names = ('warp', 'simfoundry.cutting.mpm', 'simfoundry.cutting.press_plate', 'simfoundry.cutting.two_tool_cosim', "
        "'simfoundry.cutting.og_two_tool_cosim')\n"
        "print(json.dumps({'bound': [m for m in names if m in sys.modules],\n"
        "                  'files': {k: v.get('file') for k, v in prov['solver'].items()},\n"
        "                  'errors': {k: v.get('error') for k, v in prov['solver'].items()}}))\n"
    )
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{TWOARM}", "CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["bound"] == [], out
    assert all(err is None for err in out["errors"].values()), out["errors"]
    for rel, path in out["files"].items():
        assert Path(path).resolve().is_relative_to(ROOT.resolve()), (rel, path)
