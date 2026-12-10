# SPDX-License-Identifier: Apache-2.0
"""The kept-prop checks in the draft sit where the run needs them (scripts/elrobot/twoarm/episode_t2.py), read from its syntax tree.

Why: the three live pose checks (t2_scene_apply.check_kept_poses) are the run's guard against a prop that falls or is not fixed. A draft that
drops one of them, reorders them, moves one behind the surface read or the solver build, or wraps one in a try (which would swallow the refusal)
must fail here. The violations are computed by a function of the source text, so the same function checks a mutated copy in the tests below.

Scope: these are checks of the call sites, not of the poses. The fixed flags are checked on CPU (test_elrobot_t2_props_fixed.py: the edited
scene dict); the poses are checked live in the simulator, and that part is the GPU run's.
"""

import ast
import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
COPY = TWOARM / "episode_t2.py"

CHECK = "t2_scene_apply.check_kept_poses"
PLAN = "t2_scene_apply.fixed_bodies"
LABELS = ["after the first physics step", "before the camera guard", "after the start settle"]  # the order the run reaches them


def _main(tree):
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(mains) == 1, "the copy has one main()"
    return mains[0]


def _ancestors_include_try(node, parents):
    cur = parents.get(id(node))
    while cur is not None:
        if isinstance(cur, ast.Try):
            return True
        cur = parents.get(id(cur))
    return False


def violations(src):
    """The ways the draft's kept-prop checks fail their placement rules; an empty list passes. Pure: the source text is read, not run."""
    out = []
    tree = ast.parse(src)
    main = _main(tree)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    checks = sorted((n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == CHECK), key=lambda c: c.lineno)
    # (2) exactly the three checks, with their labels, in the order the run reaches them
    if len(checks) != len(LABELS):
        out.append(f"expected {len(LABELS)} kept-pose checks in main(), found {len(checks)}")
    else:
        labels = [c.args[2].value if isinstance(c.args[2], ast.Constant) else None for c in checks]
        if labels != LABELS:
            out.append(f"kept-pose check labels are {labels}, expected {LABELS}")
    # (1) the plan is read before the first check
    plans = sorted((n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == PLAN), key=lambda c: c.lineno)
    if not plans:
        out.append("the plan (t2_scene_apply.fixed_bodies) is not read in main()")
    elif checks and plans[0].lineno > checks[0].lineno:
        out.append("the plan is read after the first kept-pose check")
    # (3) the second check is before the surface read; the third is before the board's top read and the solver build
    if len(checks) == len(LABELS):
        reads = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "scene_surfaces.read_surfaces"]
        if not reads or not checks[1].lineno < min(reads):
            out.append("the 'before the camera guard' check is not before scene_surfaces.read_surfaces")
        tops = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "board_top_start_mm" for t in n.targets)]
        builds = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("build_run_solver")]
        if not tops or not checks[2].lineno < min(tops):
            out.append("the 'after the start settle' check is not before the board's top read (board_top_start_mm)")
        if not builds or not checks[2].lineno < min(builds):
            out.append("the 'after the start settle' check is not before the solver build (build_run_solver)")
    # (5) no check sits inside a try (a try would swallow the refusal)
    for c in checks:
        if _ancestors_include_try(c, parents):
            out.append(f"a kept-pose check at line {c.lineno} is inside a try (the refusal would be swallowed)")
    # (4) the record reaches the guard JSON and the run notes under the two keys
    json_keys = set()
    for n in ast.walk(main):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "camera_guard_out"
                        and isinstance(t.slice, ast.Constant)):
                    json_keys.add(t.slice.value)
    for key in ("fixed_bodies", "kept_poses"):
        if key not in json_keys:
            out.append(f"the guard JSON does not take camera_guard_out[{key!r}]")
    note_keys = set()
    for n in ast.walk(main):
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "notes" for t in n.targets) and isinstance(n.value, ast.Dict):
            note_keys |= {k.value for k in n.value.keys if isinstance(k, ast.Constant)}
    for key in ("fixed_bodies", "kept_poses"):
        if key not in note_keys:
            out.append(f"the run notes do not carry the key {key!r}")
    return out


def test_the_draft_places_the_kept_prop_checks_where_the_run_needs_them():
    assert violations(COPY.read_text(encoding="utf-8")) == []


def _mutant(old, new):
    src = COPY.read_text(encoding="utf-8")
    assert src.count(old) == 1, (src.count(old), old[:70])
    return src.replace(old, new)


def test_a_draft_without_the_first_check_fails():
    mutated = _mutant('t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "after the first physics step")', "None")
    assert any("expected 3 kept-pose checks" in v for v in violations(mutated))


def test_a_draft_without_the_camera_guard_check_fails():
    mutated = _mutant('KEPT_POSE_RECORD["before the camera guard"] = t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "before the camera guard")', "pass")
    assert any("expected 3 kept-pose checks" in v for v in violations(mutated))


def test_a_check_moved_after_the_surface_read_fails():
    src = COPY.read_text(encoding="utf-8")
    check_line = 'KEPT_POSE_RECORD["before the camera guard"] = t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "before the camera guard")'
    read_end = "        guard_static = camera_clearance.StaticSurfaces(guard_soups)\n"
    assert src.count(check_line) == 1 and src.count(read_end) == 1
    moved = src.replace(check_line, "").replace(read_end, read_end + "        " + check_line + "\n")
    assert any("before scene_surfaces.read_surfaces" in v for v in violations(moved))


def test_a_check_wrapped_in_a_try_fails():
    src = COPY.read_text(encoding="utf-8")
    line = '    KEPT_POSE_RECORD["after the start settle"] = t2_scene_apply.check_kept_poses(scene, FIXED_PLAN, "after the start settle")\n'
    assert src.count(line) == 1
    wrapped = src.replace(line, "    try:\n        " + line.strip() + "\n    except SystemExit:\n        pass\n")
    assert any("inside a try" in v for v in violations(wrapped))


def test_the_notes_without_the_kept_pose_keys_fail():
    mutated = _mutant('"fixed_bodies": FIXED_PLAN, "kept_poses": KEPT_POSE_RECORD,', '"unused": 1,')
    assert any("run notes do not carry" in v for v in violations(mutated))


def test_the_guard_json_without_the_kept_pose_key_fails():
    mutated = _mutant('camera_guard_out["kept_poses"] = KEPT_POSE_RECORD', 'camera_guard_out["unused"] = 1')
    assert any("does not take camera_guard_out['kept_poses']" in v for v in violations(mutated))


def test_a_plan_read_after_the_first_check_fails():
    lines = COPY.read_text(encoding="utf-8").split("\n")
    plan_idx = next(i for i, ln in enumerate(lines) if ln.startswith("    FIXED_PLAN = t2_scene_apply.fixed_bodies("))
    first_idx = next(i for i, ln in enumerate(lines) if ln.startswith("    KEPT_POSE_RECORD = {\"after the first physics step\""))
    assert plan_idx < first_idx
    plan = lines.pop(plan_idx)
    lines.insert(first_idx, plan)  # the plan now follows the first check's line... one line after it
    lines.insert(first_idx + 1, lines.pop(first_idx))  # keep the check first, the plan right after it
    assert any("after the first kept-pose check" in v for v in violations("\n".join(lines)))
