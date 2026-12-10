# SPDX-License-Identifier: Apache-2.0
"""The receiving-side table (scripts/elrobot/twoarm/T2_RECEIVERS.md) is checked against the code it describes (AST and text; no simulator).

Each row with a position (`file:line`) and a check text (a backticked string) must find the text on that line. Every parameter of the
functions the draft calls (make_ports, run_episode_loop, make_step_readings, make_physics_step) and every field of FinishInputs must have
a row. The dead-code candidates and the closures the loop is given are checked by AST, against the draft.
"""

import ast
import re
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
TABLE = TWOARM / "T2_RECEIVERS.md"
DRAFT = TWOARM / "episode_t2.py"
ROW_POS = re.compile(r"`([A-Za-z_0-9]+\.py):(\d+)` \| `([^`]+)`")


def _rows():
    """(file, line, text, row) for every row that carries a position and a check text."""
    out = []
    for row in TABLE.read_text(encoding="utf-8").splitlines():
        for m in ROW_POS.finditer(row):
            out.append((m.group(1), int(m.group(2)), m.group(3), row))
    return out


def _function(path, name):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)


def _params(fn):
    a = fn.args
    return [x.arg for x in list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)]


def _finish_fields():
    tree = ast.parse((TWOARM / "t2_finish.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FinishInputs")
    return [n.target.id for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]


def test_every_check_text_is_on_the_line_it_cites():
    rows = _rows()
    assert len(rows) >= 60, f"the table has only {len(rows)} checked positions"
    missing = []
    for fname, line, text, row in rows:
        src = (TWOARM / fname).read_text(encoding="utf-8").splitlines()
        if not (1 <= line <= len(src)) or text not in src[line - 1]:
            missing.append((fname, line, text, src[line - 1].strip()[:80] if 1 <= line <= len(src) else "(no such line)"))
    assert not missing, missing


def test_every_parameter_of_the_receiving_functions_has_a_row():
    table = TABLE.read_text(encoding="utf-8")
    wanted = {
        "make_ports": _params(_function(TWOARM / "t2_episode_loop.py", "make_ports")),
        "run_episode_loop": _params(_function(TWOARM / "t2_episode_loop.py", "run_episode_loop")),
        "make_step_readings": _params(_function(TWOARM / "t2_run_readings.py", "make_step_readings")),
        "make_physics_step": _params(_function(TWOARM / "t2_physics_step.py", "make_physics_step")),
        "FinishInputs": _finish_fields(),
    }
    assert wanted["make_ports"] and wanted["run_episode_loop"] and wanted["make_step_readings"] and wanted["FinishInputs"]
    missing = {f: [p for p in params if f"| {f} | {p} |" not in table] for f, params in wanted.items()}
    missing = {f: m for f, m in missing.items() if m}
    assert not missing, missing


def test_the_dead_code_candidates_have_no_reference_in_the_draft():
    """Nine definitions in main that nothing names: no load of their name and no attribute of that name (the definition line aside)."""
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    dead = ["pose_matrix", "ik_left", "ik_right", "lerp_q", "exec_with_offset", "all_link_boxes", "knife_edge_world", "knife_blade_low_mm",
            "pose7"]
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in dead}
    assert defined == set(dead)
    refs = {name: [n.lineno for n in ast.walk(tree) if (isinstance(n, ast.Name) and n.id == name)
                   or (isinstance(n, ast.Attribute) and n.attr == name)] for name in dead}
    assert all(not r for r in refs.values()), {k: v for k, v in refs.items() if v}


def test_the_loop_closures_are_not_called_directly_in_main():
    """capture, probe, step_readings and apply_targets_model reach the loop only as ports: main never calls them by name."""
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    names = {"capture", "probe", "step_readings", "apply_targets_model"}
    calls = [(c.lineno, ast.unparse(c.func)) for c in ast.walk(main) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and c.func.id in names]
    assert calls == [], calls


def test_the_knife_pose_calls_before_the_loop_are_all_in_dead_definitions():
    """The sender table counted two knife_pose calls before the loop; both sit in definitions nothing names (the dead code)."""
    tree = ast.parse(DRAFT.read_text(encoding="utf-8"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    loop_line = next(c.lineno for c in ast.walk(main) if isinstance(c, ast.Call) and ast.unparse(c.func).endswith("run_episode_loop"))
    before = [c.lineno for c in ast.walk(main) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "knife_pose"
              and c.lineno < loop_line]
    dead_defs = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(main) if isinstance(n, ast.FunctionDef)
                 and n.name in ("knife_edge_world", "knife_blade_low_mm")}
    assert len(before) == 2, before  # the two calls the sender table counted (their lines move with the draft; the check is where they are)
    for line in before:
        assert any(lo <= line <= hi for lo, hi in dead_defs.values()), (line, dead_defs)
