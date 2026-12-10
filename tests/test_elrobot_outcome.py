# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the episode's outcome (scripts/elrobot/twoarm/tofu_outcome.py; OUTCOME spec section 6): the structure (every kind in one
place, the order of failures, the stop name first, garbage and JSON), the stop mapping of spec 3 and the real stops of crash checks 1 to 3,
one trigger and one boundary per kind on the clean run of crash check 4, basic_success, unchecked and not_reached, the record names, and the
old names kept (spec 6.7). The clean facts are the spec's crash check 4 (tests/data, md5 pinned below); the four synthetic fields are the
spec's ``synthetic_clean`` list, and the tests say so where they use them.
"""

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_outcome as to  # noqa: E402
import tofu_record  # noqa: E402
import tofu_thresholds  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
FACTS_MD5 = "4e0d0e94a4c531f2060e74c2c5bfb857"  # outcome_facts_crashcheck4.json, regenerated 2026-11-14 09:41:31 (the code lead's)
STOPS_MD5 = "ed1686ee24fd57d92b462918d36bc0c6"  # outcome_stops_crashchecks_1_3.json
BASE = json.loads((DATA / "outcome_facts_crashcheck4.json").read_text(encoding="utf-8"))
# the fixture predates the camera record: crash check 4's own frames through camera_frame_stats (tests/data/outcome_camera_crashcheck4.json)
CAMERA_CLEAN = json.loads((DATA / "outcome_camera_crashcheck4.json").read_text(encoding="utf-8"))["camera_frames"]
BASE["camera_frames"] = copy.deepcopy(CAMERA_CLEAN)
STOPS = json.loads((DATA / "outcome_stops_crashchecks_1_3.json").read_text(encoding="utf-8"))
SYNTHETIC = ("board", "visual_penetration", "knife_mount_drift", "bolster")  # the crash check 4 facts that were not recorded: synthetic_clean
ACCEPTED = copy.deepcopy(BASE["cut_log"][0])
L_MM = BASE["tofu_size_m"][0] * 1000.0
HG_MM = BASE["cut_log"][0]["half_gap_m"] * 1000.0
T0 = BASE["slice_thickness_mm"]


def _facts(**changes):
    f = copy.deepcopy(BASE)
    f.update(changes)
    return f


def _stopped(f, name, source, stage, gate=None):
    f.update(stopped=name, stop_source=source, press_stage_reached=stage, gate=gate, cut_log=[], pieces_in_scene_at_end=[],
             knife_not_down=None, after_gate=None, blade_edge_min_mm=None, bolster=None, phases_run=["S0", "P1", "P2a"])
    return f


def _gate(failed=()):
    names = ("1_force", "2_move_yaw", "3_normal", "4_face_spot", "5_other_link", "6_two_arm")
    return {"passed": not failed, "failure": None,
            "conditions": {n: {"passed": n not in failed} for n in names}}


def _judge(facts, thresholds=None):
    return to.evaluate_outcome(facts, thresholds) if thresholds is not None else to.evaluate_outcome(facts)


def _assert_partition(out):
    # an unmapped stop name (spec 3) sits in failures but is not one of the 22 kinds, so it is left out of the partition
    places = [set(out["failures"]) & set(to.KINDS), set(out["judged"]), set(out["not_reached"]), set(out["unchecked"]) & set(to.KINDS)]
    assert sum(len(p) for p in places) == len(set().union(*places)) == len(to.KINDS)
    assert set().union(*places) == set(to.KINDS)
    assert len(out["failures"]) == len(set(out["failures"]))


# ------------------------------------------------------------------------------------------------------------------------ the data
def test_the_fixtures_are_the_ones_the_spec_names():
    assert hashlib.md5((DATA / "outcome_facts_crashcheck4.json").read_bytes()).hexdigest() == FACTS_MD5
    assert hashlib.md5((DATA / "outcome_stops_crashchecks_1_3.json").read_bytes()).hexdigest() == STOPS_MD5
    assert BASE["synthetic_clean"] == list(SYNTHETIC)


# ---------------------------------------------------------------------------------------------------------------- the structure (6.1–6.6)
def test_the_clean_crash_check_4_passes_and_every_kind_is_judged():
    out = _judge(BASE)
    assert out["failure"] is None and out["failures"] == [] and out["success"] is True
    assert out["basic_success"] is True and out["unchecked"] == {} and out["not_reached"] == {} and out["outcome_incomplete"] is False
    assert out["judged"] == list(to.KINDS) and len(out["judged"]) == 22
    assert out["press_slip_stage"] is None and out["kinds"] == list(to.KINDS)


def test_the_kinds_are_the_twenty_two_names_in_the_judging_order():
    assert to.KINDS == ("press_early_contact", "press_no_contact", "press_force_out_of_range", "press_off_face", "ik_residual",
                        "time_out", "arm_collision", "visual_penetration", "knife_mount_drift", "bolster_risk", "torque_saturation",
                        "joint_limit", "press_slip", "force_below_threshold", "knife_not_down", "extra_cut", "wrong_piece_count",
                        "thickness_out_of_range", "piece_fraction_low", "board_dig", "board_moved", "camera_invalid")


def test_without_the_synthetic_fields_the_four_kinds_are_unchecked_and_the_run_is_incomplete():
    f = copy.deepcopy(BASE)
    for key in SYNTHETIC:
        f.pop(key)
    out = _judge(f)
    assert set(out["unchecked"]) == {"board_moved", "visual_penetration", "knife_mount_drift", "bolster_risk"}
    assert len(out["judged"]) == 18 and out["failures"] == []  # 22 kinds less the four synthetic ones, the camera record judged
    assert out["success"] is False and out["outcome_incomplete"] is True
    _assert_partition(out)


def test_the_kinds_sit_in_exactly_one_place_in_every_case_tried():
    cases = [BASE, _stopped(_facts(), "press_early_contact", "controller", "P2a"),
             _facts(cut_log=[ACCEPTED, copy.deepcopy(ACCEPTED)]), {}, {"stopped": None}]
    for f in cases:
        _assert_partition(_judge(f))


def test_several_kinds_fire_in_the_judging_order_and_a_stop_name_comes_first():
    f = _facts(arm_collision=True, blade_edge_min_mm=-2.0)
    f["knife_mount_drift"]["max_mm"] = 1.0
    f["board"]["max_move_mm"] = 3.0
    f["joint_limit"]["left"]["failed"] = True
    f["torque_at_cap"].update(max_run_steps=20, arm="left", joint=3, start_stage="R3b", end_stage="R4")
    out = _judge(f)
    assert out["failures"] == ["arm_collision", "knife_mount_drift", "torque_saturation", "joint_limit", "board_dig", "board_moved"]
    assert out["failure"] == "arm_collision"
    s = _stopped(_facts(arm_collision=True), "press_early_contact", "controller", "P2a")
    assert _judge(s)["failures"][0] == "press_early_contact"


def test_garbage_facts_never_raise_and_never_succeed():
    junk = [{}, {"cut_log": "x", "gate": 5, "joint_limit": "no", "board": [1]},
            {"blade_edge_min_mm": math.nan, "visual_penetration": {"min_mm": math.nan, "steps": 3}, "board": {"max_move_mm": math.inf}},
            {"stopped": 7, "stop_source": ["x"], "press_stage_reached": {}}, None, "facts", [1, 2]]
    for f in junk:
        out = to.evaluate_outcome(f)
        assert out["success"] is False
        assert not any(str(r).startswith("evaluator error") for r in out["unchecked"].values()), out["unchecked"]
        _assert_partition(out)


def test_a_failed_episode_is_never_marked_successful():
    cases = [_facts(arm_collision=True), _facts(blade_edge_min_mm=-2.0), _facts(cut_log=[ACCEPTED, copy.deepcopy(ACCEPTED)]),
             _stopped(_facts(), "press_slip", "gate", "GATE", _gate(("2_move_yaw",)))]
    for f in cases:
        out = _judge(f)
        assert out["failures"], out["judged"]  # each case fails something
        assert out["success"] is False  # and a failure is never a success (basic_success is about the five cut kinds only)


def test_the_bolster_kind_sits_between_the_arm_collision_and_the_extra_cut():
    order = to.KINDS
    assert order.index("arm_collision") < order.index("bolster_risk") < order.index("extra_cut")


def test_the_output_is_plain_json():
    for f in (BASE, _stopped(_facts(), "time_out", "controller", "P2b"), {}):
        json.dumps(_judge(f), allow_nan=False)


# ------------------------------------------------------------------------------------------------------------- the stop mapping (spec 3)
STOP_TABLE = [
    ("press_early_contact", "controller", "P2a", "press_early_contact", "P2a"),
    ("press_early_contact", "controller", "P2s", "press_early_contact", "P2s"),
    ("press_no_contact", "controller", "P2b", "press_no_contact", "P2b_limit"),
    ("press_force_out_of_range", "controller", "P2b", "press_force_out_of_range", "P2b_limit"),
    ("press_force_out_of_range", "controller", "P3", "press_force_out_of_range", "P3_cap"),
    ("ik_residual", "controller", "P2a", "ik_residual", "P2a_lateral"),
    ("ik_residual", "runner_ik", "P2b", "ik_residual", "press_tick"),
    ("time_out", "controller", "P2b", "time_out", "P2b_cap"),
    ("press_tick_cap", "guard", "P2b", "time_out", "press_guard"),
]


@pytest.mark.parametrize("stopped, source, stage, kind, where", STOP_TABLE)
def test_each_stop_of_the_spec_table_fires_its_kind_with_its_where(stopped, source, stage, kind, where):
    out = _judge(_stopped(_facts(), stopped, source, stage))
    assert out["failures"] == [kind] and out["failure"] == kind
    assert out["failure_where"][kind] == where


def test_an_unmapped_stop_name_is_kept_first_and_flagged():
    out = _judge(_stopped(_facts(), "wat", "controller", "P2a"))
    assert out["failures"][0] == "wat" and out["failure"] == "wat"
    assert out["unchecked"]["stop_name"] == "unmapped stop name: wat"
    assert out["outcome_incomplete"] is True and out["success"] is False and out["basic_success"] is False


@pytest.mark.parametrize("failed, kind, where", [
    (("1_force",), "press_force_out_of_range", "gate1"),
    (("3_normal",), "press_off_face", "gate3"),
    (("4_face_spot",), "press_off_face", "gate4"),
    (("5_other_link",), "press_off_face", "gate5"),
    (("6_two_arm",), "arm_collision", "gate6"),
])
def test_each_gate_condition_names_its_kind_and_where(failed, kind, where):
    out = _judge(_stopped(_facts(), kind, "gate", "GATE", _gate(failed)))
    assert out["failures"] == [kind] and out["failure_where"][kind] == where


def test_gate_conditions_one_and_four_fail_together_and_the_first_names_the_stop():
    out = _judge(_stopped(_facts(), "press_force_out_of_range", "gate", "GATE", _gate(("1_force", "4_face_spot"))))
    assert out["failures"] == ["press_force_out_of_range", "press_off_face"]
    assert out["failure"] == "press_force_out_of_range"
    assert out["failure_where"] == {"press_force_out_of_range": "gate1", "press_off_face": "gate4"}


def test_gate_condition_two_is_press_slip_at_the_gate_stage():
    out = _judge(_stopped(_facts(), "press_slip", "gate", "GATE", _gate(("2_move_yaw",))))
    assert out["failures"] == ["press_slip"] and out["failure_where"]["press_slip"] == "gate2"
    assert out["press_slip_stage"] == "gate"


# ---------------------------------------------------------------------------------------------------------------- the real stops (spec 7)
def test_crash_check_1_is_an_early_contact_at_p2a_and_the_cut_kinds_are_not_reached():
    c1 = STOPS["_crashcheck_1"]
    out = _judge(_stopped(_facts(), c1["stopped"], "controller", c1["press_stage_reached"]))
    assert out["failures"] == ["press_early_contact"] and out["failure_where"]["press_early_contact"] == "P2a"
    for kind in ("bolster_risk", "force_below_threshold", "knife_not_down", "extra_cut", "wrong_piece_count",
                 "thickness_out_of_range", "piece_fraction_low", "board_dig"):
        assert kind in out["not_reached"]
    assert all(k in out["not_reached"] for k in ("press_no_contact", "press_force_out_of_range", "press_off_face", "ik_residual",
                                                  "time_out", "press_slip"))


def test_crash_check_2_is_force_out_of_range_at_the_p3_cap():
    c2 = STOPS["_crashcheck_2"]
    out = _judge(_stopped(_facts(), c2["stopped"], "controller", c2["press_stage_reached"]))
    assert out["failures"] == ["press_force_out_of_range"] and out["failure_where"]["press_force_out_of_range"] == "P3_cap"


def test_crash_check_3_is_gate_condition_four_and_press_slip_is_judged_at_the_gate():
    c3 = STOPS["_crashcheck_3"]
    gate = {"passed": c3["gate"]["passed"], "failure": c3["gate"]["failure"], "conditions": c3["gate"]["conditions"]}
    out = _judge(_stopped(_facts(), c3["stopped"], "gate", c3["press_stage_reached"], gate))
    assert out["failures"] == ["press_off_face"] and out["failure_where"]["press_off_face"] == "gate4"
    assert "press_slip" in out["judged"]  # the gate's condition two passed; the push after the gate was not reached
    assert out["details"]["press_slip"]["after_gate"] == "after_gate not reached"


# -------------------------------------------------------------------------------------------- one trigger and one boundary per kind
@pytest.mark.parametrize("change, kind, where", [
    (lambda f: f.update(arm_collision=True), "arm_collision", "run"),
    (lambda f: f["visual_penetration"].update(min_mm=0.0), "visual_penetration", None),
    (lambda f: f["visual_penetration"].update(min_mm=-0.001), "visual_penetration", None),
    (lambda f: f["knife_mount_drift"].update(max_mm=0.5001), "knife_mount_drift", None),
    (lambda f: f["knife_mount_drift"].update(max_deg=0.5001), "knife_mount_drift", None),
    (lambda f: f["bolster"].update(clearance_mm=-0.001), "bolster_risk", "clearance"),
    (lambda f: f["bolster"].update(other_shape_touch=True, touch_names=["bolster"]), "bolster_risk", "other_shape_touch"),
    (lambda f: f["torque_at_cap"].update(max_run_steps=13, arm="left", joint=3, start_stage="R3b", end_stage="R4"),
     "torque_saturation", "left3 R3b->R4"),
    (lambda f: f["joint_limit"]["left"].update(failed=True), "joint_limit", "left"),
    (lambda f: f["joint_limit"]["right"].update(failed=True), "joint_limit", "right"),
    (lambda f: f["after_gate"].update(max_push_mm=1.0001), "press_slip", "after_gate"),
    (lambda f: f["after_gate"].update(max_push_deg=1.0001), "press_slip", "after_gate"),
    (lambda f: f["knife_not_down"].update(min_mm=2.0001), "knife_not_down", "R3b"),
    (lambda f: f.update(cut_log=[ACCEPTED, copy.deepcopy(ACCEPTED)]), "extra_cut", "cuts"),
    (lambda f: f.update(pieces_in_scene_at_end=["a", "b", "c"]), "wrong_piece_count", "pieces"),
    (lambda f: f.update(pieces_in_scene_at_end=["a"]), "wrong_piece_count", "pieces"),
    (lambda f: f.update(slice_thickness_mm=30.0), "thickness_out_of_range", "cut"),
    (lambda f: f.update(blade_edge_min_mm=-1.0001), "board_dig", "run"),
    (lambda f: f["board"].update(max_move_mm=2.0001), "board_moved", "run"),
])
def test_a_trigger_fires_exactly_its_kind(change, kind, where):
    f = _facts()
    change(f)
    out = _judge(f)
    assert out["failures"] == [kind], out["failures"]
    assert out["success"] is False
    if where is not None:
        assert out["failure_where"][kind] == where


@pytest.mark.parametrize("change", [
    lambda f: f["visual_penetration"].update(min_mm=0.001),
    lambda f: f["knife_mount_drift"].update(max_mm=0.5, max_deg=0.5),
    lambda f: f["bolster"].update(clearance_mm=0.0),
    lambda f: f["bolster"].update(axis_offset_mm=10.0),
    lambda f: f["torque_at_cap"].update(max_run_steps=12),
    lambda f: f["after_gate"].update(max_push_mm=1.0, max_push_deg=1.0),
    lambda f: f["knife_not_down"].update(min_mm=2.0),
    lambda f: f.update(cut_log=[ACCEPTED, {"refused": "rearm"}]),
    lambda f: f["board"].update(max_move_mm=2.0),
    lambda f: f.update(blade_edge_min_mm=-1.0),
])
def test_a_boundary_value_passes(change):
    f = _facts()
    change(f)
    assert _judge(f)["failures"] == []


def test_the_visual_penetration_with_no_physics_step_is_not_reached():
    f = _facts()
    f["visual_penetration"]["steps"] = 0
    out = _judge(f)
    assert out["not_reached"]["visual_penetration"] == "no physics step from P2b on"


# -------------------------------------------- the end event: a second accepted cut (spec 2; structural test 10)
def _end_visual(drop=(), **changes):
    """The visual record of a window that ended at a second accepted cut (spec 2): the minimum over the measured steps, where the window
    ended, and the steps it left. drop removes keys; changes replace values."""
    vp = {"min_mm": 0.204, "steps": 1200, "tick": 0, "part": "Gripper_Jaw_01_v1_1", "phase": "P2b", "planned_min_mm": -1.211,
          "window_ended_by": {"event": "second_cut", "step": 1900, "tick": 40}, "steps_not_reached": 300, "unmeasured_steps": 0,
          "failed_steps": 0}
    vp.update(changes)
    for key in drop:
        vp.pop(key, None)
    return vp


def _second_cut(vp):
    """The clean facts with a second accepted cut (two accepted cuts, three pieces at the end) and the given visual record."""
    pieces = ["half_tofu_box_0", "half_tofu_box_1", "half_tofu_box_2"]
    return _facts(cut_log=[ACCEPTED, copy.deepcopy(ACCEPTED)], pieces_in_scene_at_end=pieces, visual_penetration=vp)


def test_structural_test_10a_a_second_cut_is_extra_cut_and_visual_penetration_is_judged_before_its_end():
    out = _judge(_second_cut(_end_visual()))
    assert out["failures"] == ["extra_cut"], out["failures"]
    assert out["unchecked"] == {}
    assert "visual_penetration" in out["judged"]
    assert out["details"]["visual_penetration"]["window_ended_by"] == {"event": "second_cut", "step": 1900, "tick": 40}
    assert out["details"]["visual_penetration"]["steps_not_reached"] == 300
    _assert_partition(out)


def test_structural_test_10b_without_an_end_event_an_unmeasured_window_is_still_a_defect():
    out = _judge(_second_cut(_end_visual(drop=("window_ended_by", "steps_not_reached"), min_mm=None, unmeasured_steps=3)))
    assert set(out["unchecked"]) == {"visual_penetration"}
    assert "3 steps of the window not measured" in out["unchecked"]["visual_penetration"]
    assert "visual_penetration" not in out["details"]
    _assert_partition(out)


def test_structural_test_10c_an_unmeasured_step_before_the_end_event_is_unchecked_even_with_a_minimum():
    out = _judge(_second_cut(_end_visual(unmeasured_steps=3)))  # min_mm is set: a minimum over the rest is not the episode's minimum
    assert set(out["unchecked"]) == {"visual_penetration"}
    assert "3 steps before the end event (second_cut, step 1900) not measured" in out["unchecked"]["visual_penetration"]
    _assert_partition(out)


def test_a_fired_visual_penetration_before_the_end_event_echoes_where_the_window_ended():
    out = _judge(_second_cut(_end_visual(min_mm=-0.001)))
    assert out["failures"] == ["visual_penetration", "extra_cut"]
    assert out["details"]["visual_penetration"]["window_ended_by"] == {"event": "second_cut", "step": 1900, "tick": 40}
    assert out["details"]["visual_penetration"]["steps_not_reached"] == 300
    _assert_partition(out)


def test_an_end_event_record_without_its_unmeasured_count_is_unchecked():
    out = _judge(_second_cut(_end_visual(drop=("unmeasured_steps",))))
    assert set(out["unchecked"]) == {"visual_penetration"}
    assert "visual_penetration.unmeasured_steps missing" in out["unchecked"]["visual_penetration"]


def test_an_unmeasured_window_quotes_its_record_error_first_line():
    f = _second_cut(_end_visual(min_mm=None, unmeasured_steps=2))
    f["record_errors"] = {"visual_penetration": {"first_error": "RuntimeError: contact query failed\nsecond line", "count": 2}}
    reason = _judge(f)["unchecked"]["visual_penetration"]
    assert "RuntimeError: contact query failed" in reason and "second line" not in reason


def test_the_bolster_touch_without_a_clearance_is_unchecked_and_no_touch_at_all_is_judged():
    f = _facts()
    f["bolster"].update(clearance_mm=None)  # first_touch_tick is 125 in the record: the bolster was touched
    assert _judge(f)["unchecked"]["bolster_risk"].startswith("bolster.clearance_mm")
    g = _facts()
    g["bolster"].update(clearance_mm=None, first_touch_tick=None, other_shape_touch=False)
    assert "bolster_risk" in _judge(g)["judged"]


def test_the_bolster_other_shape_touch_missing_is_unchecked():
    f = _facts()
    f["bolster"]["other_shape_touch"] = None
    assert "bolster_risk" in _judge(f)["unchecked"]


def test_a_torque_run_of_seven_then_six_steps_across_a_stage_border_fires():
    # the run is counted across stages (design 5.26): 7 steps of R3b and 6 of R4 are one run of 13
    f = _facts(torque_at_cap={"max_run_steps": 13, "arm": "right", "joint": 2, "start_stage": "R3b", "end_stage": "R4",
                              "first_step": 900, "total_steps_at_cap": 13, "cap_Nm": 2.94})
    out = _judge(f)
    assert out["failures"] == ["torque_saturation"] and out["failure_where"]["torque_saturation"] == "right2 R3b->R4"


def test_a_cut_no_piece_fraction_below_the_limit_is_judged_and_the_small_piece_is_the_minimum():
    out = _judge(BASE)
    assert out["details"]["piece_fraction_low"]["small_fraction"] == pytest.approx(min(BASE["cut_log"][0]["fractions"]))


def _with_fraction(f, small, t_mm):
    f["cut_log"][0]["fractions"] = [1.0 - small - 2 * HG_MM / L_MM, small]
    f["slice_thickness_mm"] = t_mm


def test_the_thickness_rule_has_its_boundary_and_the_slice_is_not_the_box_height():
    f = _facts()
    _with_fraction(f, (T0 - HG_MM + 2.0001) / L_MM, T0)
    assert _judge(f)["failure_where"]["thickness_out_of_range"] == "cut"
    g = _facts()
    _with_fraction(g, (T0 - HG_MM + 1.9999) / L_MM, T0)
    assert _judge(g)["failures"] == []
    base_error = _judge(BASE)["details"]["thickness_out_of_range"]["thickness_error_mm"]
    assert base_error == pytest.approx(0.1972, abs=1e-4)  # the spec's crash check 4 value
    h = _facts(slice_thickness_mm=30.0)
    assert _judge(h)["details"]["thickness_out_of_range"]["thickness_error_mm"] == pytest.approx(5.03, abs=5e-3)


def test_the_small_piece_boundary_is_at_twenty_per_cent():
    f = _facts()
    _with_fraction(f, 0.1999, 0.1999 * L_MM + HG_MM)
    assert _judge(f)["failure_where"]["piece_fraction_low"] == "cut"
    g = _facts()
    _with_fraction(g, 0.2, 0.2 * L_MM + HG_MM)
    assert _judge(g)["failures"] == []


# -------------------------------------------------------------------------------------------------- the cut kinds and the order (none)
def test_no_accepted_cut_is_force_below_threshold_with_where_no_cut():
    out = _judge(_facts(cut_log=[], pieces_in_scene_at_end=[]))
    assert out["failure"] == "force_below_threshold" and out["failure_where"]["force_below_threshold"] == "no_cut"


def test_only_a_refused_cut_is_no_accepted_cut():
    out = _judge(_facts(cut_log=[{"refused": "x"}], pieces_in_scene_at_end=[]))
    assert "force_below_threshold" in out["failures"]


def test_r3b_that_never_ran_without_a_stop_leaves_knife_not_down_unchecked():
    f = _facts(knife_not_down=None)
    f["phases_run"] = [p for p in f["phases_run"] if p != "R3b"]
    out = _judge(f)
    assert "knife_not_down" in out["unchecked"]


# ---------------------------------------------------------------------------------------------------- basic_success (spec 1, three values)
def test_basic_success_is_false_for_a_stopped_episode():
    out = _judge(_stopped(_facts(), "press_early_contact", "controller", "P2a"))
    assert out["basic_success"] is False


def test_basic_success_is_false_when_one_of_the_five_fires_whatever_the_rest_says():
    f = _facts(cut_log=[ACCEPTED, copy.deepcopy(ACCEPTED)])
    f["phases_run"] = [p for p in f["phases_run"] if p != "R3b"]
    f["knife_not_down"] = None  # unchecked
    out = _judge(f)
    assert out["failures"] == ["extra_cut"] and "knife_not_down" in out["unchecked"]
    assert out["basic_success"] is False


def test_basic_success_is_none_when_nothing_fails_and_one_of_the_five_is_unchecked():
    f = _facts()
    f["phases_run"] = [p for p in f["phases_run"] if p != "R3b"]
    f["knife_not_down"] = None
    out = _judge(f)
    assert out["failures"] == [] and out["basic_success"] is None


def test_basic_success_ignores_the_kinds_outside_the_five():
    out = _judge(_facts(blade_edge_min_mm=-2.0))
    assert out["failures"] == ["board_dig"] and out["basic_success"] is True


# ------------------------------------------------------------------------------------------------------------- the unchecked reasons
def test_a_missing_stop_key_leaves_all_twenty_two_unchecked_for_stopped_missing():
    f = copy.deepcopy(BASE)
    f.pop("stopped")
    out = _judge(f)
    assert set(out["unchecked"]) == set(to.KINDS) and set(out["unchecked"].values()) == {"stopped missing"}
    assert out["success"] is False


def test_a_stop_with_no_source_is_not_guessed():
    f = _stopped(_facts(), "press_early_contact", None, "P2a")
    out = _judge(f)
    assert out["failures"] == ["press_early_contact"] and out["failure_where"]["press_early_contact"] is None
    assert out["unchecked"]["time_out"] == "stop_source missing"


def test_the_record_name_of_a_missing_fact_says_what_failed():
    f = _facts()
    f.pop("board")
    f["record_errors"] = {"board_pose": {"first_error": "AttributeError: nope", "count": 3}}
    assert "nope" in _judge(f)["unchecked"]["board_moved"]


def test_a_bolster_record_error_under_its_listed_name_is_quoted():
    f = _facts()
    f["bolster"] = None
    f["record_errors"] = {"knife_touch": {"first_error": "KeyError: 'knife_touch_body'", "count": 1}}
    reason = _judge(f)["unchecked"]["bolster_risk"]
    assert reason.startswith("bolster missing") and "KeyError" in reason


def test_a_torque_record_error_is_quoted_under_its_name():
    f = _facts()
    f.pop("torque_at_cap")
    f["record_errors"] = {"torque_at_cap": {"first_error": "ValueError: shape", "count": 2}}
    assert "ValueError" in _judge(f)["unchecked"]["torque_saturation"]


# --------------------------------------------------------------------------------------------- the thresholds (spec 5, echoed and used)
def test_the_thresholds_are_echoed_and_a_given_threshold_replaces_its_default():
    out = _judge(BASE)
    assert out["thresholds"] == tofu_thresholds.as_dict()
    th = tofu_thresholds.as_dict()
    th["board_moved_mm"] = 0.1
    f = _facts()
    f["board"]["max_move_mm"] = 0.5
    assert _judge(f, th)["failures"] == ["board_moved"]
    assert _judge(f)["failures"] == []  # the default 2 mm does not fire on 0.5 mm


# ---------------------------------------------------------------------------------------------------- press_slip_stage and details
def test_press_slip_stage_is_after_gate_for_a_push_and_gate_when_both():
    f = _facts(after_gate={"max_push_mm": 2.0, "max_push_deg": 0.0, "first_tick": 100, "last_tick": 128, "ticks": 29})
    assert _judge(f)["press_slip_stage"] == "after_gate"
    g = _stopped(_facts(), "press_slip", "gate", "GATE", _gate(("2_move_yaw",)))
    assert _judge(g)["press_slip_stage"] == "gate"


def test_the_details_carry_the_numbers_of_the_judged_and_failed_kinds():
    out = _judge(BASE)
    assert out["details"]["board_moved"]["max_move_mm"] == 0.0
    assert out["details"]["knife_not_down"]["min_mm"] == pytest.approx(0.013107, abs=1e-6)
    assert "press_early_contact" not in out["details"] or out["details"]["press_early_contact"] == {}


# ------------------------------------------------------------------------------------------- the old names kept (6.7, spec 6.7)
@pytest.mark.parametrize("stopped, arm_collision, joint_limit_failed, cut_occurred, old_failure, old_failures", [
    ("time_out", True, True, False, "time_out", ["time_out", "arm_collision", "joint_limit"]),
    (None, False, True, True, "joint_limit", ["joint_limit"]),
    (None, False, False, False, "force_below_threshold", ["force_below_threshold"]),
    (None, False, False, True, None, []),
])
def test_the_old_episode_outcome_names_fire_on_the_same_inputs(stopped, arm_collision, joint_limit_failed, cut_occurred, old_failure,
                                                               old_failures):
    old_name, old_list = tofu_record.episode_outcome(stopped, arm_collision, joint_limit_failed, cut_occurred)
    assert (old_name, old_list) == (old_failure, old_failures)  # the old function is unchanged (the runner still calls it)
    f = _facts(arm_collision=arm_collision, joint_limit={"left": {"failed": joint_limit_failed}, "right": {"failed": False}},
               cut_log=[ACCEPTED] if cut_occurred else [], pieces_in_scene_at_end=["a", "b"] if cut_occurred else [])
    if stopped is not None:
        _stopped(f, stopped, "controller", "P2b")
        f["arm_collision"] = arm_collision
        f["joint_limit"] = {"left": {"failed": joint_limit_failed}, "right": {"failed": False}}
        f["cut_log"] = [ACCEPTED] if cut_occurred else []
    out = _judge(f)
    for name in old_list:
        assert name in out["failures"], (name, out["failures"])


# ------------------------------------------------------------------------- the camera record: kind 22, camera_invalid (coordinator, 11-14)
def _camera(**bad):
    """The clean camera record with the given bad-frame counts (keyword = camera name). A camera with a count gets that tick as its first and
    last bad tick, so the record reads as the runner writes it."""
    cams = copy.deepcopy(CAMERA_CLEAN)
    for name, n in bad.items():
        cams[name]["bad_frames"] = n
        cams[name]["first_bad_tick"] = 17 if n else None
        cams[name]["last_bad_tick"] = 17 if n else None
    return cams


def test_the_twenty_second_kind_is_camera_invalid_and_it_is_last_in_the_judging_order():
    assert len(to.KINDS) == 22 and to.KINDS[-1] == "camera_invalid"
    assert "camera_invalid" in to.RECORDED_STEP_KINDS and "camera_frames" in to.RECORD_ERROR_NAMES


def test_the_clean_camera_record_is_judged_and_each_camera_keeps_its_numbers():
    out = _judge(_facts())
    assert "camera_invalid" in out["judged"] and "camera_invalid" not in out["failures"]
    assert set(out["details"]["camera_invalid"]) == set(to.CAMERAS)
    assert set(out["details"]["camera_invalid"]["wrist_left"]) == set(to.CAMERA_DETAIL_KEYS)
    _assert_partition(out)


def test_one_bad_frame_on_the_left_wrist_fails_the_kind_and_names_that_camera():
    out = _judge(_facts(camera_frames=_camera(wrist_left=1)))
    assert out["failures"] == ["camera_invalid"] and out["failure_where"]["camera_invalid"] == "wrist_left"
    assert out["details"]["camera_invalid"]["wrist_left"]["bad_frames"] == 1
    assert out["success"] is False
    _assert_partition(out)


def test_two_failing_cameras_are_named_in_the_camera_order():
    out = _judge(_facts(camera_frames=_camera(wrist_right=2, wrist_left=1)))
    assert out["failure_where"]["camera_invalid"] == "wrist_left,wrist_right"


def test_a_camera_failure_alone_makes_success_false_and_leaves_basic_success_true():
    out = _judge(_facts(camera_frames=_camera(wrist_left=122)))
    assert out["failures"] == ["camera_invalid"] and out["success"] is False
    assert out["basic_success"] is True  # the cut went through: the physical five are not changed by the camera


def test_the_camera_tolerance_is_zero_and_a_given_threshold_changes_it():
    assert _judge(_facts(camera_frames=_camera(front=1)))["failures"] == ["camera_invalid"]
    assert _judge(_facts(camera_frames=_camera(front=1)), {"camera_bad_frames_max": 1})["failures"] == []
    assert _judge(_facts(camera_frames=_camera(front=2)), {"camera_bad_frames_max": 1})["failures"] == ["camera_invalid"]


def test_a_missing_camera_record_or_a_camera_without_frames_is_unchecked_and_says_so():
    for cams in (None, {}, dict(CAMERA_CLEAN, wrist_left=None)):
        out = _judge(_facts(camera_frames=cams))
        assert "camera_invalid" in out["unchecked"] and "camera_frames missing" in out["unchecked"]["camera_invalid"]
        assert out["success"] is False
        _assert_partition(out)
    no_frames = _camera()
    no_frames["front"]["frames"] = 0
    assert "camera_invalid" in _judge(_facts(camera_frames=no_frames))["unchecked"]
    no_count = _camera()
    no_count["wrist_right"]["bad_frames"] = None
    assert "camera_invalid" in _judge(_facts(camera_frames=no_count))["unchecked"]


def test_a_negative_bad_frame_count_is_not_a_record_and_leaves_the_kind_unchecked():
    cams = _camera()
    cams["front"]["bad_frames"] = -1
    assert "camera_invalid" in _judge(_facts(camera_frames=cams))["unchecked"]


def test_the_frame_counts_and_ticks_of_a_camera_are_ints_and_its_dark_share_is_a_float():
    detail = _judge(_facts(camera_frames=_camera(wrist_left=122)))["details"]["camera_invalid"]["wrist_left"]
    assert detail["bad_frames"] == 122 and isinstance(detail["bad_frames"], int)
    assert detail["frames"] == 171 and isinstance(detail["frames"], int)
    assert detail["first_bad_tick"] == 17 and isinstance(detail["first_bad_tick"], int)
    assert isinstance(detail["max_dark_fraction"], float)


def test_the_record_error_of_the_camera_frames_is_quoted_in_the_reason_by_its_first_line():
    f = _facts(camera_frames=None)
    f["record_errors"] = {"camera_frames": {"first_error": "ValueError: shaped wrongly\nsecond line", "count": 1}}
    reason = _judge(f)["unchecked"]["camera_invalid"]
    assert "camera_frames: ValueError: shaped wrongly" in reason and "second line" not in reason


def test_a_stop_still_judges_the_frames_it_recorded_and_a_bad_one_fails_the_kind():
    clean = _judge(_stopped(_facts(), "press_early_contact", "controller", "P2a"))
    assert "camera_invalid" in clean["judged"] and "camera_invalid" not in clean["not_reached"]
    bad = _judge(_stopped(_facts(camera_frames=_camera(wrist_left=3)), "press_early_contact", "controller", "P2a"))
    assert bad["failures"] == ["press_early_contact", "camera_invalid"] and bad["failure_where"]["camera_invalid"] == "wrist_left"
    _assert_partition(bad)


def test_the_episode_failure_is_a_physics_kind_when_one_fires_beside_a_bad_camera():
    out = _judge(_facts(camera_frames=_camera(wrist_left=1), board={"max_move_mm": 3.0, "max_turn_deg": 0.0}))
    assert out["failures"] == ["board_moved", "camera_invalid"] and out["failure"] == "board_moved"
