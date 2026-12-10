# SPDX-License-Identifier: Apache-2.0
"""The kept props are fixed bodies in memory, and the checks that hold them at their planned poses (scripts/elrobot/twoarm: t2_scene_apply,
t2_scene_calls), on CPU.

Why: the props fell 1.0–1.8 m at the camera guard of 2708ea2 (review_codelead_1114/PROPS_FELL_T2_ko.md): they were dynamic, with no collision
body under them. The run now fixes them in memory (fixed_base True in the edited scene dict; the scene file and every USD stay as they are), and
checks their live poses against the plan at three points. The gate below is a pure check of the edited dict; mutants of the dict (one prop not
fixed; the background's fixed flag changed) must fail it. The live check is a pure function of an object registry, tested with stand-in objects.

Two different checks, named apart: the CPU fixed-flag gate (props_fixed_gate, on the edited dict) is the check that the props are fixed; the
live pose checks (check_kept_poses, in the simulator) are checks of where the props stand. The scene JSON stores every prop asleep at rest
(is_asleep True, zero velocity), so a live pose check alone passes a prop that is not fixed and has not moved yet. The six kept props are the
plan's kept names minus the background: iter_1, iter_2, iter_3, iter_5, iter_6, iter_7.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_kitchen as K  # noqa: E402
import t2_layout as L  # noqa: E402
import t2_scene_apply as A  # noqa: E402
import t2_scene_calls as SC  # noqa: E402


def _need(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"not on this machine: {missing}")


needs_files = _need(K.CART_FILE, K.BOARD_RECORD, K.SCENE_FILE, L.LAYOUT)


@pytest.fixture(scope="module")
def layout():
    return L.load_pinned_layout()[0]


@pytest.fixture(scope="module")
def edited(layout):
    scene, plan = A.edited_scene(layout)
    return scene, plan


def _kept_props(plan):
    return [n for n in plan["kept"] if n != SC.BACKGROUND]


SIX_KEPT_PROPS = ["iter_1", "iter_2", "iter_3", "iter_5", "iter_6", "iter_7"]  # the plan's kept names minus the background (iter_0, iter_4 are removed)


@needs_files
def test_the_kept_props_are_the_six_the_plan_keeps_besides_the_background(edited, layout):
    _scene, plan = edited
    assert sorted(_kept_props(plan)) == SIX_KEPT_PROPS
    assert sorted(f["name"] for f in A.fixed_bodies(layout)) == SIX_KEPT_PROPS


@needs_files
def test_the_edited_scene_passes_the_fixed_gate(edited):
    scene, plan = edited
    assert A.props_fixed_gate(scene, plan["kept"], raw_doc=_raw_scene()) == []


@needs_files
def test_a_mutant_with_one_prop_not_fixed_fails_the_gate(edited):
    scene, plan = edited
    bad = copy.deepcopy(scene)
    bad["objects_info"]["init_info"][_kept_props(plan)[0]]["args"]["fixed_base"] = False
    problems = A.props_fixed_gate(bad, plan["kept"])
    assert problems and _kept_props(plan)[0] in problems[0], problems


@needs_files
def test_a_mutant_that_changes_the_background_fixed_flag_fails_the_gate(edited):
    """The scene file gives the background fixed_base True; the edit must not change it (a mutant that clears it must fail)."""
    scene, plan = edited
    bad = copy.deepcopy(scene)
    bad["objects_info"]["init_info"][SC.BACKGROUND]["args"]["fixed_base"] = False
    problems = A.props_fixed_gate(bad, plan["kept"], raw_doc=_raw_scene())
    assert problems and "background's fixed flag was changed" in problems[0], problems


@needs_files
def test_a_mutant_with_the_background_not_visual_only_fails_the_gate(edited):
    scene, plan = edited
    bad = copy.deepcopy(scene)
    bad["objects_info"]["init_info"][SC.BACKGROUND]["args"]["visual_only"] = False
    assert any("not visual-only" in p for p in A.props_fixed_gate(bad, plan["kept"]))


@needs_files
def test_the_json_fixed_base_call_sets_the_flag_on_a_copy_and_leaves_the_scene_as_it_was(edited, layout):
    scene, plan = edited
    raw = SC.scene_calls(plan, _raw_scene(), SC.load_board_shape())
    before = copy.deepcopy(_raw_scene())
    out = A.apply_json_calls(_raw_scene(), raw)
    for name in _kept_props(plan):
        assert out["objects_info"]["init_info"][name]["args"]["fixed_base"] is True
    assert out["objects_info"]["init_info"][SC.BACKGROUND]["args"].get("fixed_base") == before["objects_info"]["init_info"][SC.BACKGROUND]["args"].get("fixed_base")
    assert _raw_scene() == before  # the input dict is not changed


def _raw_scene():
    from simfoundry.utils.scene_utils import load_json_with_absolute_usd_paths
    return load_json_with_absolute_usd_paths(str(K.SCENE_FILE))


@needs_files
def test_the_fixed_bodies_record_names_the_props_and_their_plan_poses(layout):
    fixed = A.fixed_bodies(layout)
    _scene, plan = A.edited_scene(layout)
    assert [f["name"] for f in fixed] == _kept_props(plan)
    for f in fixed:
        assert len(f["pos"]) == 3 and len(f["ori"]) == 4


# --- the pure pose functions (no simulator) ---


def test_a_pose_at_the_plan_has_no_error():
    assert A.pose_error([0.1, 0.2, 0.3], [0, 0, 0, 1], [0.1, 0.2, 0.3], [0, 0, 0, 1]) == pytest.approx((0.0, 0.0), abs=1e-12)


def test_a_position_error_is_reported_in_mm():
    dist, ang = A.pose_error([0.0, 0.0, 0.0], [0, 0, 0, 1], [0.002, 0.0, 0.0], [0, 0, 0, 1])
    assert dist == pytest.approx(2.0, abs=1e-9) and ang == pytest.approx(0.0, abs=1e-9)


def test_a_turn_is_reported_in_degrees_and_a_quaternion_sign_flip_is_the_same_turn():
    half = np.radians(0.2) / 2.0
    q = [0.0, 0.0, np.sin(half), np.cos(half)]
    dist, ang = A.pose_error([0, 0, 0], [0, 0, 0, 1], [0, 0, 0], q)
    assert ang == pytest.approx(0.2, abs=1e-9)
    dist2, ang2 = A.pose_error([0, 0, 0], [0, 0, 0, 1], [0, 0, 0], [-x for x in q])
    assert ang2 == pytest.approx(0.2, abs=1e-9)


class _Obj:
    def __init__(self, pos, quat):
        self._p, self._q = pos, quat

    def get_position_orientation(self):
        import torch as th
        return th.tensor(self._p, dtype=th.float), th.tensor(self._q, dtype=th.float)


class _Scene:
    def __init__(self, objects):
        self._objects = objects

    def object_registry(self, key, name):
        return self._objects.get(name)


PLANNED = [{"name": "iter_2", "pos": [0.1, 0.0, 0.0], "ori": [0.0, 0.0, 0.0, 1.0]}]


def test_a_prop_at_its_plan_passes_and_the_record_says_so():
    rec = A.check_kept_poses(_Scene({"iter_2": _Obj([0.1, 0.0, 0.0], [0, 0, 0, 1])}), PLANNED, "at the test")
    assert rec["ok"] is True and rec["objects"]["iter_2"]["ok"] is True and rec["label"] == "at the test"


def test_a_prop_one_mm_out_passes_and_two_mm_out_refuses_with_its_name_and_errors():
    A.check_kept_poses(_Scene({"iter_2": _Obj([0.1, 0.0009, 0.0], [0, 0, 0, 1])}), PLANNED, "ok")  # 0.9 mm: inside the 1 mm tolerance
    with pytest.raises(SystemExit) as exc:
        A.check_kept_poses(_Scene({"iter_2": _Obj([0.1, 0.002, 0.0], [0, 0, 0, 1])}), PLANNED, "fell")
    msg = str(exc.value.code)
    assert "iter_2" in msg and "2.00 mm" in msg and "fell" in msg


def test_a_prop_turned_past_the_tolerance_refuses():
    half = np.radians(0.5) / 2.0
    with pytest.raises(SystemExit, match="iter_2"):
        A.check_kept_poses(_Scene({"iter_2": _Obj([0.1, 0.0, 0.0], [0.0, 0.0, np.sin(half), np.cos(half)])}), PLANNED, "turned")


def test_a_missing_prop_refuses_with_its_name():
    with pytest.raises(SystemExit, match="iter_2: not in the scene"):
        A.check_kept_poses(_Scene({}), PLANNED, "missing")
