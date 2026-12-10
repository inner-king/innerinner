# SPDX-License-Identifier: Apache-2.0
"""The G1 record, the knife's park point, and the camera guard's variants (scripts/elrobot/twoarm: t2_run_readings, episode_t2.py).

The pure pieces are tested by value: the park distance (a lower bound on the distance to a body in a box) and the G1 record (a raised item is
absorbed, named and counted; a guard error still stops the run). The copy is an OmniGibson script that cannot run here, so its wiring is read from
its syntax tree: the camera guard's variant list (a normal run checks top at its own cut speed and nothing else; a guard-only run checks top at
each allowed speed and bound), the rows that variant is built from (the speed rows, not the default rows), the guard-only record's speed, the
simulator's shutdown before the guard-only return, and the G1 keys written into run_notes.json.
"""

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_run_readings as R  # noqa: E402

COPY = TWOARM / "episode_t2.py"
SCENE_APPLY = TWOARM / "t2_scene_apply.py"
G1_KEYS = ("knife_start_minus_plan_mm", "tool_check_mm", "base_offset_right_mm", "base_offset_left_mm",
           "board_top_start_minus_11040_mm", "board_top_start_minus_11044_mm", "robots_in_scene", "park_clearance_m",
           "park_checked_objects", "background_collision_prims", "knife_start_joint_error_deg", "knife_start_fk_residual_mm",
           "gpu_wall_s", "gpu_wall_steps")  # the two record-only items read at the knife's start (t2_knife_start.py) follow the start group
PARK = np.array([2.7711, 2.7484, 3.07104])  # the park point in the kitchen (the rig's (3, 3, 3))


def _obj(name, lo=None, hi=None, visual_only=False):
    """A stand-in scene object: a name, the visual-only flag, and an AABB (a box at lo..hi)."""
    from types import SimpleNamespace as NS
    return NS(name=name, visual_only=visual_only, aabb=(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)))


def _box_at_distance(d):
    """A box whose nearest face is ``d`` metres from PARK along +x (the other axes overlap the park point)."""
    return dict(lo=[PARK[0] + d, PARK[1] - 0.2, PARK[2] - 0.2], hi=[PARK[0] + d + 0.5, PARK[1] + 0.2, PARK[2] + 0.2])


# --- the park distance ---

def test_a_point_inside_a_box_is_at_distance_zero():
    assert R.nearest_aabb_distance_m([0.5, 0.5, 0.5], [([0, 0, 0], [1, 1, 1])]) == 0.0


def test_the_distance_to_a_face_corner_and_edge_of_a_box():
    box = [([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])]
    assert R.nearest_aabb_distance_m([2.0, 0.5, 0.5], box) == pytest.approx(1.0)  # a face
    assert R.nearest_aabb_distance_m([2.0, 2.0, 0.5], box) == pytest.approx(math.sqrt(2.0))  # an edge
    assert R.nearest_aabb_distance_m([-1.0, -1.0, -1.0], box) == pytest.approx(math.sqrt(3.0))  # a corner


def test_the_nearest_of_several_boxes_decides_and_no_box_is_infinitely_far():
    boxes = [([5.0, 5.0, 5.0], [6.0, 6.0, 6.0]), ([0.0, 0.0, 2.0], [1.0, 1.0, 3.0])]
    assert R.nearest_aabb_distance_m([0.5, 0.5, 0.0], boxes) == pytest.approx(2.0)
    assert R.nearest_aabb_distance_m([0.5, 0.5, 0.0], []) == math.inf


def test_the_park_point_is_far_from_a_box_it_is_clear_of_and_near_one_it_is_not(tmp_path):
    park = np.array([2.7711, 2.7484, 3.07104])
    far = [([0.0, 0.0, 0.0], [0.5, 0.5, 0.5])]
    near = [([2.6, 2.6, 2.9], [2.8, 2.8, 3.2])]
    assert R.nearest_aabb_distance_m(park, far) > 0.2
    assert R.nearest_aabb_distance_m(park, near) == 0.0


# --- the G1 record ---

def test_the_g1_record_keeps_each_value_under_its_name_in_order():
    errors = {}
    out = R.g1_record(errors, (("tool_check_mm", lambda: 0.25), ("robots_in_scene", lambda: 2)))
    assert list(out) == ["tool_check_mm", "robots_in_scene"]
    assert out == {"tool_check_mm": 0.25, "robots_in_scene": 2} and isinstance(out["robots_in_scene"], int)
    assert errors == {}


def test_a_raised_g1_item_is_none_is_counted_named_and_the_rest_are_kept(capsys):
    errors = {}

    def boom():
        raise ValueError("no live base")

    out = R.g1_record(errors, (("base_offset_left_mm", boom), ("park_clearance_m", lambda: 0.41)))
    assert out == {"base_offset_left_mm": None, "park_clearance_m": 0.41}
    assert errors["g1 base_offset_left_mm"] == {"first_error": "ValueError: no live base", "count": 1}
    assert "g1 item not read: base_offset_left_mm" in capsys.readouterr().out


def test_a_guard_error_inside_a_g1_item_still_stops_the_run():
    def guard():
        raise R.GuardError("the park point is inside a body")

    with pytest.raises(R.GuardError):
        R.g1_record({}, (("park_clearance_m", guard),))


# --- the copy's wiring (read from its syntax tree) ---

def _copy_tree():
    return ast.parse(COPY.read_text(encoding="utf-8"))


def _assigned_value(tree, name):
    """The value expression of the one assignment to ``name`` in the copy (its guard case list, for instance)."""
    found = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    assert len(found) == 1, f"{name}: {len(found)} assignments"
    return found[0]


def _guard_cases(guard_only, v_cut):
    expr = ast.Expression(body=_assigned_value(_copy_tree(), "guard_cases"))
    env = {"CAMERA_GUARD_ONLY": guard_only, "V_CUT_M_S": v_cut,
           "t2_cut_speed": SimpleNamespace(ALLOWED_M_S=(0.075, 0.030))}
    return eval(compile(expr, "guard_cases", "eval"), env)  # the expression of the copy, on fixed inputs


def test_a_normal_run_checks_only_its_own_top_variant_at_its_cut_speed():
    # the refusal basis is the run's variant; a bound failure cannot refuse a normal run, because bound is never checked in one
    assert _guard_cases("", 0.030) == [("top", 0.030)]
    assert _guard_cases("", 0.075) == [("top", 0.075)]


def test_a_guard_only_run_checks_top_at_both_allowed_speeds_and_bound_for_information():
    assert _guard_cases("1", 0.075) == [("top", 0.075), ("top", 0.030), ("bound", None)]


def test_the_guard_builds_each_top_variant_from_the_speed_rows_of_its_speed():
    tree = _copy_tree()
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and getattr(n.value.func, "attr", "") == "plan_rows_for_speed" and any(
                 isinstance(t, ast.Tuple) and [e.id for e in t.elts if isinstance(e, ast.Name)] == ["guard_rows", "guard_names"] for t in n.targets)]
    assert len(calls) == 1
    args = calls[0].value.args
    assert [a.id for a in args[:3] if isinstance(a, ast.Name)] == ["press_rows_top", "press_names_top", "guard_speed"]


def test_the_guard_only_record_carries_the_run_speed_and_the_simulator_shuts_down_before_its_return():
    tree = _copy_tree()
    blocks = [n for n in ast.walk(tree) if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "CAMERA_GUARD_ONLY"
              and any(isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "guard_json" for t in s.targets) for s in n.body)]
    assert len(blocks) == 1
    body = blocks[0].body
    shutdown = [i for i, s in enumerate(body) if isinstance(s, ast.Expr) and ast.unparse(s.value) == "og.shutdown()"]
    returns = [i for i, s in enumerate(body) if isinstance(s, ast.Return)]
    assert shutdown and returns and shutdown[0] < returns[0]
    # the error path raises (SystemExit) before its return, and the simulator must close on that path too: the shutdown comes before that branch
    error_branch = [i for i, s in enumerate(body) if isinstance(s, ast.If) and ast.unparse(s.test) == "guard_error is not None"]
    assert len(error_branch) == 1 and shutdown[0] < error_branch[0]
    assert 'camera_guard_out["v_cut_m_s"] = float(V_CUT_M_S)' in COPY.read_text(encoding="utf-8")


def test_the_park_refusal_boundary_is_closed_at_the_minimum_and_open_below_it():
    """Refused only strictly under the minimum: a body at exactly the minimum passes, one just under it is refused (the mutant < -> <= fails here)."""
    origin = np.zeros(3)
    far = ([0.25, -1.0, -1.0], [1.0, 1.0, 1.0])  # 0.25 m from the origin along +x
    assert R.park_refusal(["far"], [far], origin, 0.2) is None
    edge = ([0.2, -1.0, -1.0], [1.0, 1.0, 1.0])  # 0.2 m from the origin
    d = R.nearest_aabb_distance_m(origin, [edge])
    assert d == pytest.approx(0.2, abs=1e-12)
    assert R.park_refusal(["edge"], [edge], origin, d) is None  # exactly at the minimum: not refused, whatever the rounding of d
    just_under = ([0.1999, -1.0, -1.0], [1.0, 1.0, 1.0])  # 0.1999 m: strictly under the minimum 0.2
    assert R.park_refusal(["near"], [just_under], origin, 0.2) is not None


def test_the_g1_record_has_exactly_the_twelve_items_in_order():
    tree = _copy_tree()
    # the items are read in two groups (the start's, before the tick loop; the two after it), in source order
    calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "g1_record"), key=lambda c: c.lineno)
    assert len(calls) == 2
    keys = [elt.elts[0].value for call in calls for elt in call.args[1].elts]
    assert tuple(keys) == G1_KEYS
    assert '"g1": g1' in COPY.read_text(encoding="utf-8")  # the run notes carry the record


def test_the_park_point_is_the_rig_point_and_the_guard_checks_every_collision_body_of_the_scene():
    text = COPY.read_text(encoding="utf-8")
    assert "PARK_POS = rig.point(np.array([3.0, 3.0, 3.0]))" in text
    assert "t2_run_readings.park_check_bodies(list(scene.objects) + [left, right], str(knife.name))" in text
    assert "park_refusal = t2_run_readings.park_refusal(park_names, park_boxes, PARK_POS, PARK_CLEARANCE_MIN_M)" in text
    assert "if park_refusal is not None:" in text
    assert "(*scene_boxes, board, left, right)" not in text  # the old list: the mutant that misses a body off that tuple


def test_a_body_0_1_m_from_the_park_point_is_refused_among_many_objects_and_named():
    scene = [_obj("background", [-5, -5, -5], [5, 5, 5], visual_only=True),  # visual-only: not a body (it encloses the point)
             _obj("boxA", **_box_at_distance(1.0)), _obj("boxB", **_box_at_distance(2.0)),
             _obj("counter_3", **_box_at_distance(0.1)), _obj("board", **_box_at_distance(0.8))]
    names, boxes = R.park_check_bodies(scene, knife_name="knife")
    assert "background" not in names and "counter_3" in names
    refusal = R.park_refusal(names, boxes, PARK, 0.2)
    assert refusal is not None and "counter_3" in refusal and "0.100 m" in refusal


def test_the_same_scene_with_the_near_body_at_0_3_m_is_not_refused_and_every_body_is_listed():
    scene = [_obj("boxA", **_box_at_distance(1.0)), _obj("counter_3", **_box_at_distance(0.3))]
    names, boxes = R.park_check_bodies(scene, knife_name="knife")
    assert names == ["boxA", "counter_3"]  # the list g1 records (park_checked_objects)
    assert R.park_refusal(names, boxes, PARK, 0.2) is None


def test_the_knife_is_excluded_by_name_even_when_it_sits_on_the_park_point_and_robots_are_listed_once():
    right = _obj("right", **_box_at_distance(0.5))
    scene = [_obj("knife", lo=PARK - 0.01, hi=PARK + 0.01), right, _obj("boxA", **_box_at_distance(1.0))]
    names, boxes = R.park_check_bodies(scene + [_obj("right", **_box_at_distance(0.5))], knife_name="knife")
    assert names == ["right", "boxA"]  # the knife is out; the robot is listed once (scene.objects and [left, right] both hold it)
    assert R.park_refusal(names, boxes, PARK, 0.2) is None


def test_reverting_the_list_to_the_old_tuple_would_miss_a_body_that_the_scene_holds():
    """The mutant of this change: the old tuple (scene_boxes, board, left, right) misses a scene object that is not one of those."""
    scene = [_obj("boxA", **_box_at_distance(1.0)), _obj("counter_3", **_box_at_distance(0.1))]
    old_tuple_names = ["boxA"]  # the old list held the planned boxes, the board and the robots, not counter_3
    names, boxes = R.park_check_bodies([o for o in scene if o.name in old_tuple_names], knife_name="knife")
    assert R.park_refusal(names, boxes, PARK, 0.2) is None  # the mutant lets the point through
    names, boxes = R.park_check_bodies(scene, knife_name="knife")
    assert R.park_refusal(names, boxes, PARK, 0.2) is not None  # the wider list refuses it


def test_the_park_refusal_is_none_for_an_empty_scene():
    assert R.park_refusal([], [], PARK, 0.2) is None


def test_place_robots_returns_the_base_offsets_that_the_g1_record_reads():
    text = SCENE_APPLY.read_text(encoding="utf-8")
    assert 'offsets = K.check_robot_bases(live, plan)' in text
    assert '"base_offsets": offsets' in text
