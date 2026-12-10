# SPDX-License-Identifier: Apache-2.0
"""The draft's call of the finish, and the finish's rig shift, checked where two mutants got through.

Why: deleting `rig_kitchen=rig` from the draft's FinishInputs call passed every test, and reading the rig's shift as t[1] instead of t[2] in the
finish (the board plane's rig z) passed too: the inputs there had no real rig. These checks pin both. Every field of FinishInputs must reach the
finish by keyword from the draft's call, with one allowed exception and its reason; and with the real rig (the pinned cart) and the board top
at -0.06 m the record's board_plane_rig_vs_p3_um is -4.0 um, the value the rig's z shift makes.
"""

import ast
import dataclasses
import json
import sys
import types
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
TESTS = Path(__file__).resolve().parent
DRAFT = TWOARM / "episode_t2.py"
FINISH = TWOARM / "t2_finish.py"
sys.path[:0] = [str(TWOARM), str(TESTS)]

import t2_finish as FT  # noqa: E402
import test_elrobot_t2_finish as T  # noqa: E402  (the finish's fake inputs and loop)
import test_elrobot_t2_reachability as RE  # noqa: E402  (the pinned cart's rig, skipped when the file is not here)

#: FinishInputs fields the draft's call may leave out, with the reason (T2_RECEIVERS.md: "보내지 않음", the default is used).
NOT_PASSED_OK = {
    "bracket_plan_mm": "T2_RECEIVERS: not sent, the default None; the record then leaves the plan's bracket clearance out, by design",
}


def _finish_keywords(tree):
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "FinishInputs"]
    assert len(calls) == 1, f"the draft has {len(calls)} FinishInputs calls, expected one"
    return {kw.arg for kw in calls[0].keywords if kw.arg}


def missing_finish_fields(src):
    """The FinishInputs fields the draft's call does not pass by keyword, minus the allowed ones. Pure in src."""
    fields = {f.name for f in dataclasses.fields(FT.FinishInputs)}
    return sorted(fields - _finish_keywords(ast.parse(src)) - set(NOT_PASSED_OK))


def test_the_draft_passes_every_finish_field_by_keyword_but_the_allowed_ones():
    assert missing_finish_fields(DRAFT.read_text(encoding="utf-8")) == []


def test_a_draft_that_drops_rig_kitchen_from_the_finish_call_is_caught():
    src = DRAFT.read_text(encoding="utf-8")
    assert src.count(", rig_kitchen=rig") == 1, src.count(", rig_kitchen=rig")
    assert missing_finish_fields(src.replace(", rig_kitchen=rig", "")) == ["rig_kitchen"]


def _finish_module_with(old, new):
    """t2_finish.py with one expression changed (a mutant), loaded as its own module with the same imports."""
    src = FINISH.read_text(encoding="utf-8")
    assert src.count(old) == 1, src.count(old)
    name = "t2_finish_mutant"
    mod = types.ModuleType(name)
    mod.__file__ = str(FINISH)
    sys.modules[name] = mod  # dataclasses looks the module up by name
    exec(compile(src.replace(old, new), str(FINISH), "exec"), mod.__dict__)
    return mod


def _board_plane_um(finish_mod, rig, out_dir, board_top_rig_m=-0.06):
    """The record's board_plane_rig_vs_p3_um from the finish's module, with the real rig and the board top in the rig frame."""
    inp = T.inputs(T.run_loop(), rig_kitchen=rig, board_top_rig_m=board_top_rig_m)
    paths = finish_mod.finish(inp, out_dir)
    ep = json.loads(Path(paths["episode_json"]).read_text(encoding="utf-8"))
    return ep["board_plane_rig_vs_p3_um"]


RIG_Z = "float(inp.rig_kitchen.t[2])"


def test_the_board_plane_from_the_real_rig_and_the_board_top_is_minus_four_micrometres(tmp_path):
    rig = RE._rig()
    um = _board_plane_um(FT, rig, tmp_path / "ok")
    assert um == pytest.approx(-4.0, abs=0.05), um


def test_a_finish_that_reads_the_rig_shift_from_t1_is_caught(tmp_path):
    rig = RE._rig()
    um = _board_plane_um(_finish_module_with(RIG_Z, "float(inp.rig_kitchen.t[1])"), rig, tmp_path / "t1")
    with pytest.raises(AssertionError):  # the -4 um check above, applied to the mutant, is red
        assert um == pytest.approx(-4.0, abs=0.05), um
    assert um < -1e5  # the mutant's value: the rig's y shift (-0.2516 m) in place of its z


def test_a_finish_that_flips_the_sign_of_the_rig_shift_is_caught(tmp_path):
    rig = RE._rig()
    um = _board_plane_um(_finish_module_with(RIG_Z, "float(-inp.rig_kitchen.t[2])"), rig, tmp_path / "flip")
    with pytest.raises(AssertionError):
        assert um == pytest.approx(-4.0, abs=0.05), um
    assert um < -1e5
