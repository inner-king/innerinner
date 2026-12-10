# SPDX-License-Identifier: Apache-2.0
"""The call sites of the T2 draft take the kinds of value their callees read (scripts/elrobot/twoarm/episode_t2.py, main()).

Why: the slot 2 run stopped at the background names (episode_t2.py 1521 before the fix): the draft passed the live OmniGibson Scene (env.scene) where
t2_run_readings.background_names_of reads the scene file's JSON dict, and no test saw it, because the unit test calls the helper with the dict
and the copy test reads the text. The call must take its value from the fixed scene file and the plan (t2_scene_apply.edited_scene), never from a
simulator object; this file checks that by reading the draft's syntax tree, and checks the helper on the real scene file.
"""

import ast
import json
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DRAFT = TWOARM / "episode_t2.py"
sys.path.insert(0, str(TWOARM))


def _main(tree):
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(mains) == 1, "the draft has one main()"
    return mains[0]


def background_argument_violations(src):
    """The ways the draft's background_names_of argument fails its rule; an empty list passes. The rule: one argument, not a bare name (a name
    could be the live scene), built from the fixed scene file and the plan: a call to t2_scene_apply.edited_scene, and no name `scene` or `env`
    inside it. Pure: the source text is read, not run."""
    out = []
    tree = ast.parse(src)
    calls = [n for n in ast.walk(_main(tree)) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("background_names_of")]
    if len(calls) != 1:
        return [f"expected one background_names_of call in main(), found {len(calls)}"]
    args = calls[0].args
    if len(args) != 1 or calls[0].keywords:
        return ["background_names_of takes one positional argument (the scene JSON dict)"]
    arg = args[0]
    if isinstance(arg, ast.Name):
        out.append(f"background_names_of is given the name {arg.id!r} (the live scene is not the scene file's dict)")
    if "t2_scene_apply.edited_scene(" not in ast.unparse(arg):
        out.append("background_names_of's argument is not built by t2_scene_apply.edited_scene (the fixed file and the plan)")
    names = {n.id for n in ast.walk(arg) if isinstance(n, ast.Name)}
    for bad in ("scene", "env"):
        if bad in names:
            out.append(f"background_names_of's argument reads the name {bad!r} (a simulator object in this run)")
    return out


def test_the_draft_gives_the_background_names_a_dict_built_from_the_fixed_file_and_the_plan():
    assert background_argument_violations(DRAFT.read_text(encoding="utf-8")) == []


def test_a_call_with_the_live_scene_name_fails():
    src = DRAFT.read_text(encoding="utf-8")
    old = "background_names_of(t2_scene_apply.edited_scene(layout_pinned[0])[0])"
    assert src.count(old) == 1
    mutated = src.replace(old, "background_names_of(scene)")
    assert any("the name 'scene'" in v for v in background_argument_violations(mutated))


def test_a_call_with_an_env_attribute_fails():
    src = DRAFT.read_text(encoding="utf-8")
    old = "background_names_of(t2_scene_apply.edited_scene(layout_pinned[0])[0])"
    mutated = src.replace(old, "background_names_of(env.scene)")
    assert any("not built by t2_scene_apply.edited_scene" in v for v in background_argument_violations(mutated))


def test_a_call_built_from_the_scene_name_inside_edited_scene_fails():
    src = DRAFT.read_text(encoding="utf-8")
    old = "background_names_of(t2_scene_apply.edited_scene(layout_pinned[0])[0])"
    mutated = src.replace(old, "background_names_of(t2_scene_apply.edited_scene(scene)[0])")
    assert any("reads the name 'scene'" in v for v in background_argument_violations(mutated))


def test_the_helper_on_the_real_fixed_scene_gives_the_kitchen_background():
    """The helper on the scene the run builds (the fixed file, edited by the plan): the one background, visual only, under its own name."""
    import t2_layout
    import t2_run_readings as R
    import t2_scene_apply
    try:
        layout = t2_layout.load_pinned_layout()[0]
        scene_json = t2_scene_apply.edited_scene(layout)[0]
    except (FileNotFoundError, OSError) as e:
        pytest.skip(f"the kitchen scene or the pinned layout is not on this machine: {e}")
    assert R.background_names_of(scene_json) == {"mesh_background_0": True}
    assert isinstance(scene_json, dict) and "objects_info" in scene_json
    json.dumps(scene_json)  # a plain JSON document, so the helper's subscripts are the file's


def step_readings_board_top_violations(src):
    """The draft's make_step_readings call passes board_top_z as the kitchen's board top (t2_runtime.BOARD_TOP_P3_KITCHEN_M), the frame of the
    knife pose the readings compare with; the rig value (t2_run_readings.BOARD_TOP_Z) is the wrong frame here. Pure: the source is read."""
    main = _main(ast.parse(src))
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("make_step_readings")]
    if len(calls) != 1:
        return [f"expected one make_step_readings call in main(), found {len(calls)}"]
    kw = {k.arg: k.value for k in calls[0].keywords}
    if "board_top_z" not in kw:
        return ["make_step_readings is called without board_top_z (the module's default would be the rig value)"]
    if ast.unparse(kw["board_top_z"]) != "t2_runtime.BOARD_TOP_P3_KITCHEN_M":
        return [f"board_top_z is {ast.unparse(kw['board_top_z'])!r}, not the kitchen's board top (t2_runtime.BOARD_TOP_P3_KITCHEN_M)"]
    return []


def test_the_draft_passes_the_kitchen_board_top_to_the_step_readings():
    assert step_readings_board_top_violations(DRAFT.read_text(encoding="utf-8")) == []


def test_a_rig_board_top_in_the_step_readings_call_fails():
    src = DRAFT.read_text(encoding="utf-8")
    old = "board_top_z=t2_runtime.BOARD_TOP_P3_KITCHEN_M"
    assert src.count(old) == 1
    assert step_readings_board_top_violations(src.replace(old, "board_top_z=t2_run_readings.BOARD_TOP_Z")) != []


def test_a_step_readings_call_without_the_board_top_fails():
    import re
    src = DRAFT.read_text(encoding="utf-8")
    mutated, n = re.subn(r",\s*board_top_z=t2_runtime\.BOARD_TOP_P3_KITCHEN_M\)", ")", src)
    assert n == 1
    assert step_readings_board_top_violations(mutated) != []
