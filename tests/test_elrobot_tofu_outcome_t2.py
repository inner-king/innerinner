# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the T2 (MPM) outcome judge (scripts/elrobot/twoarm/tofu_outcome_t2.py; DESIGN_tofu_T2_ko.md 3절 and 8절 N1): the 23 kinds
in the design's order, one trigger and one boundary per kind on a clean run, the four states (failures, judged, not_reached, unchecked)
with no input that raises, sim_blown's gating of the MPM kinds, the basic success (N1), the stop and gate heads, the record-only facts,
and the threshold values.

There is no MPM episode yet, so the clean run is synthetic: every number passes its own rule with margin, and a test changes one number to
test one rule. No data file is read.
"""

import copy
import random
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_outcome_t2 as t2  # noqa: E402
import tofu_thresholds_t2  # noqa: E402

CAMERAS = ("front", "wrist_left", "wrist_right")
GATE_NAMES = ("1_force", "2_move_yaw", "3_normal", "4_face_spot", "5_other_link", "6_two_arm")
DESIGN_ORDER = [
    "press_early_contact", "press_no_contact", "press_force_out_of_range", "press_off_face", "ik_residual", "time_out",
    "arm_collision", "sim_blown", "visual_penetration", "knife_mount_drift", "bolster_risk", "torque_saturation", "joint_limit",
    "press_slip", "cut_incomplete", "knife_not_down", "extra_cut", "wrong_piece_count", "thickness_out_of_range",
    "piece_fraction_low", "board_dig", "board_moved", "camera_invalid",
]
STOP_KINDS = ("press_early_contact", "press_no_contact", "press_force_out_of_range", "ik_residual", "time_out")
BASIC_FIVE = ("cut_incomplete", "extra_cut", "wrong_piece_count", "piece_fraction_low", "sim_blown")
RECORDED_KINDS = {"arm_collision", "sim_blown", "visual_penetration", "knife_mount_drift", "torque_saturation", "joint_limit",
                  "board_moved", "camera_invalid"}
OUT_KEYS = {"failure", "failures", "failure_where", "details", "judged", "not_reached", "unchecked", "press_slip_stage", "basic_success",
            "success", "outcome_incomplete", "thresholds", "kinds"}


def clean():
    """A run with every kind judged OK: one cut, two pieces of fraction 0.3, every distance and drift well inside its rule."""
    return {
        "stopped": None,
        "phases_run": ["P2a", "P2s", "P2b", "P3", "P4", "GATE", "R1", "R2", "R3a", "R3b", "R4"],
        "gate": {"conditions": {name: {"passed": True} for name in GATE_NAMES}},
        "arm_collision": False,
        "arm_scene_contact": False,
        "sim_blown": False,
        "visual_penetration": {"shell_min_mm": 5.0, "particle_min_mm": 3.0, "part": "left_fore", "phase": "R3b", "tick": 40,
                               "steps": 300, "unmeasured_steps": 0},
        "knife_mount_drift": {"max_mm": 0.1, "max_deg": 0.1, "phase": "R3b", "tick": 40},
        "bolster": {"clearance_mm": 4.0, "other_shape_touch": False, "first_touch_tick": None, "axis_offset_mm": 0.0},
        "torque_at_cap": {"max_run_steps": 0, "arm": "left", "joint": "j1", "start_stage": "P2b", "end_stage": "R4",
                          "first_step": None, "total_steps_at_cap": 0},
        "joint_limit": {"left": {"failed": False}, "right": {"failed": False}},
        "after_gate": {"centroid_move_mm": 0.1, "axis_turn_deg": 0.1, "first_tick": 20, "last_tick": 30},
        "ligament_mm": 0.0,
        "n_cuts": 1,
        "knife_not_down": {"min_mm": 0.5},
        "connected_pieces": 2,
        "small_piece_thickness_mm": 4.0,
        "slice_thickness_mm": 4.0,
        "smallest_piece_frac": 0.3,
        "blade_edge_min_mm": 0.5,
        "board": {"max_move_mm": 0.1, "max_turn_deg": 0.1},
        "camera_frames": {name: {"frames": 100, "bad_frames": 0} for name in CAMERAS},
    }


def evaluate(facts, thresholds=None):
    out = t2.evaluate_outcome_t2(facts, thresholds)
    _assert_partition(out)
    _assert_no_evaluator_error(out)
    return out


def _assert_partition(out):
    """Every kind is in exactly one of failures, judged, not_reached and unchecked. An unmapped stop name (in failures) is not a kind."""
    kinds = set(t2.KINDS_T2)
    places = [set(out["failures"]) & kinds, set(out["judged"]), set(out["not_reached"]), set(out["unchecked"]) & kinds]
    assert sum(len(p) for p in places) == len(set().union(*places)) == len(kinds)
    assert set().union(*places) == kinds
    assert len(out["failures"]) == len(set(out["failures"]))
    assert set(out) == OUT_KEYS


def _assert_no_evaluator_error(out):
    """evaluate_outcome_t2 turns a bug in a judge into 'evaluator error' unchecked reasons; a test must see none of them."""
    assert not any("evaluator error" in str(reason) for reason in out["unchecked"].values()), out["unchecked"]


def _gate(c, name, passed):
    c["gate"]["conditions"][name] = {"passed": passed}


# -------------------------------------------------------------------------------------------------------------- the structure
def test_the_kinds_are_the_design_order_and_count():
    assert list(t2.KINDS_T2) == DESIGN_ORDER
    assert len(t2.KINDS_T2) == 23 and len(set(t2.KINDS_T2)) == 23
    assert "force_below_threshold" not in t2.KINDS_T2
    assert t2.KINDS_T2[-1] == "camera_invalid"
    assert t2.KINDS_T2[t2.KINDS_T2.index("arm_collision") + 1] == "sim_blown"
    assert t2.KINDS_T2[t2.KINDS_T2.index("press_slip") + 1] == "cut_incomplete"


def test_the_gate_condition_names_are_the_t1_names():
    assert [name for name, _kind, _where in t2.GATE_CONDITIONS_T2] == list(GATE_NAMES)


def test_the_constant_tuples_name_real_kinds():
    assert set(t2.MPM_AFTER_SIM_BLOWN) <= set(t2.KINDS_T2)
    assert set(t2.AFTER_PRESS_KINDS_T2) <= set(t2.KINDS_T2)
    assert set(t2.BASIC_SUCCESS_KINDS_T2) <= set(t2.KINDS_T2)
    assert "knife_not_down" not in t2.BASIC_SUCCESS_KINDS_T2  # the design's N1 text (see the report's question list)


def test_the_facts_table_names_every_key_the_clean_run_uses():
    for key in clean():
        assert key in t2.__doc__, key
    assert "floating_count" in t2.__doc__ and "bottom_layer_height_mm" in t2.__doc__


def test_a_clean_run_judges_all_23_kinds_and_is_a_success():
    out = evaluate(clean())
    assert out["failures"] == [] and out["failure"] is None
    assert out["judged"] == DESIGN_ORDER
    assert out["not_reached"] == {} and out["unchecked"] == {}
    assert out["success"] is True and out["basic_success"] is True and out["outcome_incomplete"] is False
    assert out["kinds"] == DESIGN_ORDER


# ------------------------------------------------------------------------------------- one trigger per kind, from a clean run
def _torque(c, value):
    c["torque_at_cap"]["max_run_steps"] = value


TRIGGERS = [
    pytest.param("press_early_contact", lambda c: c.update(stopped="press_early_contact", stop_source="controller",
                                                            press_stage_reached="P2s"), "P2s", id="press_early_contact"),
    pytest.param("press_no_contact", lambda c: c.update(stopped="press_no_contact", stop_source="controller",
                                                         press_stage_reached="P2b"), "P2b_limit", id="press_no_contact"),
    pytest.param("press_force_out_of_range", lambda c: c.update(stopped="press_force_out_of_range", stop_source="controller",
                                                                 press_stage_reached="P3"), "P3_cap", id="press_force_out_of_range"),
    pytest.param("press_off_face", lambda c: _gate(c, "3_normal", False), "gate3", id="press_off_face"),
    pytest.param("ik_residual", lambda c: c.update(stopped="ik_residual", stop_source="runner_ik", press_stage_reached="P2a"),
                 "press_tick", id="ik_residual"),
    pytest.param("time_out", lambda c: c.update(stopped="time_out", stop_source="controller", press_stage_reached="P2b"),
                 "P2b_cap", id="time_out"),
    pytest.param("arm_collision", lambda c: c.update(arm_collision=True), "run", id="arm_collision"),
    pytest.param("sim_blown", lambda c: c.update(sim_blown=True), None, id="sim_blown"),
    pytest.param("visual_penetration", lambda c: c["visual_penetration"].update(shell_min_mm=0.0), "R3b", id="visual_penetration"),
    pytest.param("knife_mount_drift", lambda c: c["knife_mount_drift"].update(max_mm=0.6), "R3b", id="knife_mount_drift"),
    pytest.param("bolster_risk", lambda c: c["bolster"].update(clearance_mm=-0.1), "clearance", id="bolster_risk"),
    pytest.param("torque_saturation", lambda c: _torque(c, 13), "leftj1 P2b->R4", id="torque_saturation"),
    pytest.param("joint_limit", lambda c: c["joint_limit"]["right"].update(failed=True), "right", id="joint_limit"),
    pytest.param("press_slip", lambda c: c["after_gate"].update(centroid_move_mm=1.5), "after_gate", id="press_slip"),
    pytest.param("cut_incomplete", lambda c: c.update(ligament_mm=0.2), "ligament", id="cut_incomplete_ligament"),
    pytest.param("knife_not_down", lambda c: c["knife_not_down"].update(min_mm=2.5), "R3b", id="knife_not_down"),
    pytest.param("extra_cut", lambda c: c.update(n_cuts=2), "cuts", id="extra_cut"),
    pytest.param("wrong_piece_count", lambda c: c.update(connected_pieces=3), "pieces", id="wrong_piece_count"),
    pytest.param("thickness_out_of_range", lambda c: c.update(small_piece_thickness_mm=6.5), "cut", id="thickness_out_of_range"),
    pytest.param("piece_fraction_low", lambda c: c.update(smallest_piece_frac=0.19), "cut", id="piece_fraction_low"),
    pytest.param("board_dig", lambda c: c.update(blade_edge_min_mm=-1.5), "run", id="board_dig"),
    pytest.param("board_moved", lambda c: c["board"].update(max_move_mm=2.5), "run", id="board_moved"),
    pytest.param("camera_invalid", lambda c: c["camera_frames"]["front"].update(bad_frames=1), "front", id="camera_invalid"),
]


@pytest.mark.parametrize("kind, mutate, where", TRIGGERS)
def test_each_kind_fires_alone_from_a_clean_run(kind, mutate, where):
    c = clean()
    mutate(c)
    out = evaluate(c)
    assert out["failures"] == [kind], out["unchecked"]
    assert out["failure"] == kind
    assert out["failure_where"][kind] == where
    assert out["success"] is False
    assert out["basic_success"] is (kind not in STOP_KINDS and kind not in BASIC_FIVE)


def test_cut_incomplete_also_fires_on_no_cut():
    c = clean()
    c["n_cuts"] = 0
    out = evaluate(c)
    assert out["failures"] == ["cut_incomplete"]
    assert out["failure_where"]["cut_incomplete"] == "no_cut"
    assert out["basic_success"] is False


@pytest.mark.parametrize("name, kind, where", [
    ("3_normal", "press_off_face", "gate3"),
    ("4_face_spot", "press_off_face", "gate4"),
    ("5_other_link", "press_off_face", "gate5"),
])
def test_press_off_face_names_its_gate(name, kind, where):
    c = clean()
    _gate(c, name, False)
    out = evaluate(c)
    assert out["failures"] == [kind] and out["failure_where"][kind] == where
    assert out["unchecked"] == {}


def test_press_force_out_of_range_fires_on_gate_condition_one():
    c = clean()
    _gate(c, "1_force", False)
    out = evaluate(c)
    assert out["failures"] == ["press_force_out_of_range"]
    assert out["failure_where"]["press_force_out_of_range"] == "gate1"


def test_press_slip_fires_on_gate_condition_two_and_names_the_stage():
    c = clean()
    _gate(c, "2_move_yaw", False)
    out = evaluate(c)
    assert out["failures"] == ["press_slip"]
    assert out["failure_where"]["press_slip"] == "gate2"
    assert out["press_slip_stage"] == "gate"


@pytest.mark.parametrize("change, where", [
    (lambda c: _gate(c, "6_two_arm", False), "gate6"),
    (lambda c: c.update(arm_scene_contact=True), "scene"),
    (lambda c: c.update(arm_collision=True), "run"),
], ids=["gate6", "scene", "run"])
def test_arm_collision_names_its_source(change, where):
    c = clean()
    change(c)
    out = evaluate(c)
    assert out["failures"] == ["arm_collision"]
    assert out["failure_where"]["arm_collision"] == where


@pytest.mark.parametrize("pieces", [1, 3])
def test_wrong_piece_count_fires_on_any_count_but_two(pieces):
    c = clean()
    c["connected_pieces"] = pieces
    out = evaluate(c)
    assert out["failures"] == ["wrong_piece_count"]


def test_after_a_gate_stop_the_push_after_the_gate_is_not_read():
    c = clean()
    c.update(stopped="press_gate", stop_source="gate", press_stage_reached="GATE")
    c["after_gate"] = {"centroid_move_mm": 5.0, "axis_turn_deg": 5.0, "first_tick": None, "last_tick": None}
    out = evaluate(c)
    assert "press_slip" not in out["failures"] and "press_slip" in out["judged"]
    assert out["details"]["press_slip"]["after_gate"] == "after_gate not reached"


def test_no_physics_step_from_p2b_leaves_the_visual_kind_not_reached():
    c = clean()
    c["visual_penetration"] = {"steps": 0}
    out = evaluate(c)
    assert "visual_penetration" in out["not_reached"]


def test_a_guard_time_out_is_time_out_with_its_own_where():
    c = clean()
    c.update(stopped="press_tick_cap", stop_source="guard", press_stage_reached="P2b")
    out = evaluate(c)
    assert out["failures"] == ["time_out"]
    assert out["failure_where"]["time_out"] == "press_guard"


# ------------------------------------------------------------------------------------------ the four states and the stop heads
def test_a_press_stop_judges_only_the_recorded_kinds_and_its_own():
    c = clean()
    c.update(stopped="press_no_contact", stop_source="controller", press_stage_reached="P2b")
    out = evaluate(c)
    assert out["failures"] == ["press_no_contact"]
    assert set(out["judged"]) == RECORDED_KINDS


@pytest.mark.parametrize("stop, also_not_reached", [
    pytest.param({"stopped": "time_out", "stop_source": "controller", "press_stage_reached": "P2b"},
                 ("press_slip", "press_off_face"), id="controller_press"),
    # a gate stop reaches the gate's own conditions, so press_slip and press_off_face are judged there; only the after-press kinds wait
    pytest.param({"stopped": "press_gate", "stop_source": "gate", "press_stage_reached": "GATE"}, (), id="gate"),
])
def test_after_press_kinds_are_not_reached_on_a_press_or_gate_stop(stop, also_not_reached):
    c = clean()
    c.update(stop)
    out = evaluate(c)
    for kind in t2.AFTER_PRESS_KINDS_T2 + ("bolster_risk",) + also_not_reached:
        assert kind in out["not_reached"], kind
        assert kind not in out["failures"] and kind not in out["judged"]


def test_a_gate_stop_puts_its_first_failing_condition_first():
    c = clean()
    c.update(stopped="press_gate", stop_source="gate", press_stage_reached="GATE")
    _gate(c, "2_move_yaw", False)
    _gate(c, "3_normal", False)
    out = evaluate(c)
    assert out["failures"] == ["press_slip", "press_off_face"]
    assert out["failure"] == "press_slip"
    assert out["failure_where"] == {"press_slip": "gate2", "press_off_face": "gate3"}
    assert out["basic_success"] is False


def test_a_stop_without_its_source_is_unchecked_except_the_named_kind():
    c = clean()
    c["stopped"] = "time_out"
    out = evaluate(c)
    assert out["failures"] == ["time_out"]
    assert "press_slip" in out["unchecked"] and "stop_source" in out["unchecked"]["press_slip"]
    assert out["basic_success"] is False


def test_an_unmapped_stop_name_is_said_not_raised():
    c = clean()
    c.update(stopped="mystery", stop_source="controller", press_stage_reached="P2b")
    out = evaluate(c)
    assert out["failures"] == ["mystery"]
    assert "unmapped stop name: mystery" in out["unchecked"]["stop_name"]


def test_press_slip_is_not_reached_after_a_controller_stop():
    c = clean()
    c.update(stopped="ik_residual", stop_source="runner_ik", press_stage_reached="P2a")
    out = evaluate(c)
    assert "press_slip" in out["not_reached"]


def test_no_facts_is_unchecked_not_passed():
    out = evaluate({})
    assert out["failures"] == [] and out["judged"] == [] and out["not_reached"] == {}
    assert set(out["unchecked"]) == set(t2.KINDS_T2)
    assert out["success"] is False and out["basic_success"] is None and out["outcome_incomplete"] is True


def test_stopped_none_judges_the_stop_table_kinds_and_leaves_the_gate_kind_unchecked():
    out = evaluate({"stopped": None})
    assert {"press_early_contact", "press_no_contact", "ik_residual", "time_out"} <= set(out["judged"])
    assert "press_force_out_of_range" in out["unchecked"]


MISSING = [
    pytest.param("visual_penetration", ["visual_penetration"], id="visual_penetration"),
    pytest.param("knife_mount_drift", ["knife_mount_drift"], id="knife_mount_drift"),
    pytest.param("bolster", ["bolster_risk"], id="bolster"),
    pytest.param("torque_at_cap", ["torque_saturation"], id="torque_at_cap"),
    pytest.param("joint_limit", ["joint_limit"], id="joint_limit"),
    pytest.param("after_gate", ["press_slip"], id="after_gate"),
    pytest.param("camera_frames", ["camera_invalid"], id="camera_frames"),
    pytest.param("board", ["board_moved"], id="board"),
    pytest.param("blade_edge_min_mm", ["board_dig"], id="blade_edge_min_mm"),
    pytest.param("knife_not_down", ["knife_not_down"], id="knife_not_down"),
    pytest.param("phases_run", ["knife_not_down"], id="phases_run"),
    pytest.param("ligament_mm", ["cut_incomplete"], id="ligament_mm"),
    pytest.param("n_cuts", ["cut_incomplete", "extra_cut", "thickness_out_of_range", "piece_fraction_low"], id="n_cuts"),
    pytest.param("connected_pieces", ["wrong_piece_count"], id="connected_pieces"),
    pytest.param("smallest_piece_frac", ["piece_fraction_low"], id="smallest_piece_frac"),
    pytest.param("small_piece_thickness_mm", ["thickness_out_of_range"], id="small_piece_thickness_mm"),
    pytest.param("sim_blown", ["sim_blown"], id="sim_blown"),
    pytest.param("arm_collision", ["arm_collision"], id="arm_collision"),
    pytest.param("gate", ["press_force_out_of_range", "press_off_face", "press_slip", "arm_collision"], id="gate"),
]


@pytest.mark.parametrize("key, kinds", MISSING)
def test_a_missing_fact_leaves_its_kinds_unchecked_not_passed(key, kinds):
    c = clean()
    del c[key]
    out = evaluate(c)
    for kind in kinds:
        assert kind in out["unchecked"], kind
        assert kind not in out["failures"] and kind not in out["judged"]


@pytest.mark.parametrize("name, kind", [
    ("1_force", "press_force_out_of_range"),
    ("2_move_yaw", "press_slip"),
    ("3_normal", "press_off_face"),
    ("4_face_spot", "press_off_face"),
    ("5_other_link", "press_off_face"),
    ("6_two_arm", "arm_collision"),
])
def test_one_missing_gate_condition_leaves_its_kind_unchecked(name, kind):
    c = clean()
    del c["gate"]["conditions"][name]
    out = evaluate(c)
    assert kind in out["unchecked"] and kind not in out["failures"] and kind not in out["judged"]


@pytest.mark.parametrize("mutate, kinds", [
    pytest.param(lambda c: c.update(ligament_mm=float("nan")), ["cut_incomplete"], id="nan_ligament"),
    pytest.param(lambda c: c.update(ligament_mm=True), ["cut_incomplete"], id="bool_ligament"),
    pytest.param(lambda c: c.update(n_cuts=1.5), ["cut_incomplete", "extra_cut"], id="fractional_n_cuts"),
    pytest.param(lambda c: c.update(n_cuts=True), ["cut_incomplete", "extra_cut"], id="bool_n_cuts"),
    pytest.param(lambda c: c["board"].update(max_move_mm=float("inf")), ["board_moved"], id="inf_board_move"),
    pytest.param(lambda c: c["knife_not_down"].update(min_mm=float("nan")), ["knife_not_down"], id="nan_knife_not_down"),
    pytest.param(lambda c: c.update(smallest_piece_frac=1.5), ["piece_fraction_low"], id="fraction_above_one"),
    pytest.param(lambda c: c.update(smallest_piece_frac=-0.1), ["piece_fraction_low"], id="fraction_below_zero"),
    pytest.param(lambda c: c["visual_penetration"].update(shell_min_mm=float("nan")), ["visual_penetration"], id="nan_shell"),
    pytest.param(lambda c: c["camera_frames"]["front"].update(bad_frames="0"), ["camera_invalid"], id="string_bad_frames"),
    pytest.param(lambda c: c.update(arm_collision="no"), ["arm_collision"], id="string_arm_flag"),
    pytest.param(lambda c: c.update(sim_blown=1), ["sim_blown"], id="int_sim_blown"),
    pytest.param(lambda c: _gate(c, "2_move_yaw", "yes"), ["press_slip"], id="string_gate_passed"),
])
def test_a_value_that_is_not_a_finite_number_or_flag_is_unchecked(mutate, kinds):
    c = clean()
    mutate(c)
    out = evaluate(c)
    for kind in kinds:
        assert kind in out["unchecked"], kind
        assert kind not in out["failures"]


GARBAGE = [None, 0, "x", [], [1], float("nan"), {"stopped": 5}, {"stopped": "press_early_contact"},
           {"stopped": None, "gate": 5}, {"visual_penetration": "x"}, {"camera_frames": []},
           {"stopped": "time_out", "stop_source": 3}, {"gate": {"conditions": []}}, {"stopped": None, "record_errors": "x"},
           {"phases_run": "R3b", "knife_not_down": 3}, {"board": {"max_move_mm": float("nan")}}, {"stopped": 1, "stop_source": "gate"}]


@pytest.mark.parametrize("facts", GARBAGE)
def test_no_input_raises(facts):
    evaluate(facts)


def test_bad_thresholds_do_not_raise():
    evaluate(clean(), thresholds="x")
    evaluate(clean(), thresholds=float("nan"))


KEYS = ("passed", "min_mm", "max_mm", "max_deg", "max_move_mm", "shell_min_mm", "particle_min_mm", "steps", "unmeasured_steps", "failed",
        "clearance_mm", "other_shape_touch", "max_run_steps", "centroid_move_mm", "axis_turn_deg", "bad_frames", "frames", "conditions",
        "left", "right", "window_ended_by", "phase", "arm", "joint")
TOP = ("stopped", "stop_source", "press_stage_reached", "phases_run", "gate", "arm_collision", "arm_scene_contact", "sim_blown",
       "visual_penetration", "knife_mount_drift", "bolster", "torque_at_cap", "joint_limit", "after_gate", "ligament_mm", "n_cuts",
       "knife_not_down", "connected_pieces", "small_piece_thickness_mm", "slice_thickness_mm", "smallest_piece_frac",
       "blade_edge_min_mm", "board", "camera_frames", "record_errors", "floating_count", "bottom_layer_height_mm")
POOL = (None, True, False, 0, 1, 2, -1, 0.0, 0.2, 1.0, 2.5, -1.5, 12, 13, float("nan"), float("inf"), "x", "P2b", "controller",
        "gate", "time_out", "R3b", "", [], ["R3b"], [1, 2], {})


def _random_value(rng, depth):
    roll = rng.random()
    if depth > 0 and roll < 0.4:
        return {k: _random_value(rng, depth - 1) for k in rng.sample(KEYS, rng.randint(0, 6))}
    if depth > 0 and roll < 0.5:
        return [_random_value(rng, depth - 1) for _ in range(rng.randint(0, 3))]
    return copy.copy(rng.choice(POOL))


def test_random_facts_never_raise_and_always_partition():
    rng = random.Random(20261114)
    stops = ("time_out", "press_early_contact", "press_tick_cap", "ik_residual", "mystery", None)
    sources = ("controller", "runner_ik", "guard", "gate", "x", None)
    for _ in range(400):
        facts = {k: _random_value(rng, 2) for k in rng.sample(TOP, rng.randint(0, len(TOP)))}
        if rng.random() < 0.5:
            facts["stopped"] = rng.choice(stops)
        if rng.random() < 0.5:
            facts["stop_source"] = rng.choice(sources)
        evaluate(facts)


# ------------------------------------------------------------------------------------------------- sim_blown gates the MPM kinds
def test_sim_blown_leaves_the_mpm_kinds_after_it_unchecked():
    c = clean()
    c.update(sim_blown=True, ligament_mm=0.2)
    c["visual_penetration"]["shell_min_mm"] = 0.0
    c["blade_edge_min_mm"] = -1.5
    c["board"]["max_move_mm"] = 2.5
    out = evaluate(c)
    assert out["failures"] == ["sim_blown", "board_moved"]
    for kind in ("visual_penetration", "cut_incomplete", "board_dig"):
        assert "sim_blown" in out["unchecked"][kind], kind
    assert out["basic_success"] is False


def test_sim_blown_does_not_touch_kinds_before_it_or_outside_the_mpm():
    c = clean()
    c.update(sim_blown=True, arm_collision=True)
    c["knife_mount_drift"]["max_mm"] = 0.6
    out = evaluate(c)
    assert out["failures"] == ["arm_collision", "sim_blown", "knife_mount_drift"]


def test_a_press_stop_before_sim_blown_keeps_its_own_failure():
    c = clean()
    c.update(stopped="ik_residual", stop_source="runner_ik", press_stage_reached="P2a", sim_blown=True)
    out = evaluate(c)
    assert out["failures"] == ["ik_residual", "sim_blown"]
    assert "sim_blown" in out["unchecked"]["visual_penetration"]


@pytest.mark.parametrize("unknown", [pytest.param("missing", id="missing"), pytest.param(1, id="not_a_flag")])
def test_an_unknown_sim_blown_leaves_the_mpm_kinds_unchecked_with_its_own_reason(unknown):
    c = clean()
    if unknown == "missing":
        del c["sim_blown"]
    else:
        c["sim_blown"] = unknown
    out = evaluate(c)
    assert "sim_blown" in out["unchecked"]
    for kind in t2.MPM_AFTER_SIM_BLOWN:
        assert kind in out["unchecked"] and out["unchecked"][kind].startswith("sim_blown unknown"), kind
    for kind in ("knife_mount_drift", "torque_saturation", "joint_limit", "board_moved", "camera_invalid", "arm_collision"):
        assert kind in out["judged"], kind
    assert out["basic_success"] is None


def test_an_unknown_sim_blown_keeps_the_not_reached_kinds_not_reached():
    c = clean()
    del c["sim_blown"]
    c.update(stopped="press_early_contact", stop_source="controller", press_stage_reached="P2s")
    out = evaluate(c)
    for kind in t2.AFTER_PRESS_KINDS_T2 + ("bolster_risk", "press_slip", "press_off_face"):
        assert kind in out["not_reached"] and kind not in out["unchecked"], kind


def test_a_fired_sim_blown_keeps_the_not_reached_kinds_not_reached():
    c = clean()
    c.update(stopped="press_early_contact", stop_source="controller", press_stage_reached="P2s", sim_blown=True)
    out = evaluate(c)
    assert out["failures"] == ["press_early_contact", "sim_blown"]
    for kind in t2.AFTER_PRESS_KINDS_T2 + ("bolster_risk", "press_slip", "press_off_face"):
        assert kind in out["not_reached"] and kind not in out["unchecked"], kind
    assert "sim_blown" in out["unchecked"]["visual_penetration"]


def test_a_fired_sim_blown_keeps_the_own_reason_of_an_unchecked_kind():
    c = clean()
    c["sim_blown"] = True
    del c["blade_edge_min_mm"]
    out = evaluate(c)
    assert "blade_edge_min_mm missing" in out["unchecked"]["board_dig"]


def test_bolster_risk_judges_the_clearance_and_only_records_the_other_shape_flag():
    c = clean()
    c["bolster"] = {"clearance_mm": 4.0, "other_shape_touch": True, "first_touch_tick": 12, "axis_offset_mm": 0.3}
    out = evaluate(c)
    assert "bolster_risk" in out["judged"] and "bolster_risk" not in out["failures"]
    assert out["details"]["bolster_risk"]["other_shape_touch"] is True


def test_bolster_risk_does_not_need_the_other_shape_flag():
    c = clean()
    c["bolster"] = {"clearance_mm": 4.0}
    assert "bolster_risk" in evaluate(c)["judged"]


def test_bolster_risk_is_unchecked_without_a_clearance():
    c = clean()
    c["bolster"] = {"other_shape_touch": False}
    out = evaluate(c)
    assert "bolster.clearance_mm" in out["unchecked"]["bolster_risk"]


# ------------------------------------------------------------------------------------------------------- basic success (N1)
@pytest.mark.parametrize("mutate", [
    pytest.param(lambda c: c.update(ligament_mm=0.2), id="cut_incomplete"),
    pytest.param(lambda c: c.update(n_cuts=2), id="extra_cut"),
    pytest.param(lambda c: c.update(connected_pieces=3), id="wrong_piece_count"),
    pytest.param(lambda c: c.update(smallest_piece_frac=0.1), id="piece_fraction_low"),
    pytest.param(lambda c: c.update(sim_blown=True), id="sim_blown"),
])
def test_each_of_the_five_fired_makes_basic_success_false(mutate):
    c = clean()
    mutate(c)
    assert evaluate(c)["basic_success"] is False


def test_basic_success_is_true_on_the_clean_run():
    assert evaluate(clean())["basic_success"] is True


def test_knife_not_down_is_not_one_of_the_five():
    c = clean()
    c["knife_not_down"]["min_mm"] = 5.0
    out = evaluate(c)
    assert out["failures"] == ["knife_not_down"]
    assert out["basic_success"] is True


def test_a_press_stop_makes_basic_success_false_with_no_other_failure():
    c = clean()
    c.update(stopped="press_no_contact", stop_source="controller", press_stage_reached="P2b")
    out = evaluate(c)
    assert out["failures"] == ["press_no_contact"]
    assert out["basic_success"] is False


@pytest.mark.parametrize("key", ["ligament_mm", "connected_pieces", "n_cuts", "smallest_piece_frac", "sim_blown"])
def test_one_of_the_five_unchecked_makes_basic_success_none(key):
    c = clean()
    del c[key]
    assert evaluate(c)["basic_success"] is None


@pytest.mark.parametrize("frac, passed", [(0.2, True), (0.19999999, False)])
def test_piece_fraction_boundary_is_0_2(frac, passed):
    c = clean()
    c["smallest_piece_frac"] = frac
    assert evaluate(c)["basic_success"] is passed


@pytest.mark.parametrize("lig, passed", [(0.0, True), (1e-12, False)])
def test_ligament_boundary_is_zero(lig, passed):
    c = clean()
    c["ligament_mm"] = lig
    assert evaluate(c)["basic_success"] is passed


@pytest.mark.parametrize("n, passed", [(0, False), (1, True), (2, False)])
def test_n_cuts_must_be_exactly_one(n, passed):
    c = clean()
    c["n_cuts"] = n
    assert evaluate(c)["basic_success"] is passed


# -------------------------------------------------------------------------------------------- the threshold boundaries (T2 table)
BOUNDARIES = [
    pytest.param(lambda c, v: c["knife_not_down"].update(min_mm=v), 2.0, 2.0 + 1e-9, "knife_not_down", id="knife_not_down_2mm"),
    pytest.param(lambda c, v: c.update(blade_edge_min_mm=v), -1.0, -1.0 - 1e-9, "board_dig", id="board_dig_minus_1mm"),
    pytest.param(lambda c, v: c.update(small_piece_thickness_mm=v), 6.0, 6.25, "thickness_out_of_range", id="thickness_above_t_2mm"),
    pytest.param(lambda c, v: c.update(small_piece_thickness_mm=v), 2.0, 1.75, "thickness_out_of_range", id="thickness_below_t_2mm"),
    pytest.param(lambda c, v: c["visual_penetration"].update(shell_min_mm=v), 1e-9, 0.0, "visual_penetration", id="shell_zero"),
    pytest.param(lambda c, v: c["visual_penetration"].update(particle_min_mm=v), 0.0, -1e-9, "visual_penetration", id="particle_zero"),
    pytest.param(lambda c, v: c["after_gate"].update(centroid_move_mm=v), 1.0, 1.0 + 1e-9, "press_slip", id="centroid_1mm"),
    pytest.param(lambda c, v: c["after_gate"].update(axis_turn_deg=v), 1.0, 1.0 + 1e-9, "press_slip", id="axis_1deg"),
    pytest.param(lambda c, v: c["knife_mount_drift"].update(max_mm=v), 0.5, 0.5 + 1e-9, "knife_mount_drift", id="knife_mount_0_5mm"),
    pytest.param(lambda c, v: _torque(c, v), 12, 13, "torque_saturation", id="torque_12_steps"),
    pytest.param(lambda c, v: c["bolster"].update(clearance_mm=v), 0.0, -1e-9, "bolster_risk", id="bolster_zero"),
    pytest.param(lambda c, v: c["board"].update(max_move_mm=v), 2.0, 2.0 + 1e-9, "board_moved", id="board_2mm"),
    pytest.param(lambda c, v: c["camera_frames"]["front"].update(bad_frames=v), 0, 1, "camera_invalid", id="camera_no_bad_frame"),
]


@pytest.mark.parametrize("setter, pass_value, fire_value, kind", BOUNDARIES)
def test_threshold_boundary(setter, pass_value, fire_value, kind):
    c = clean()
    setter(c, pass_value)
    out = evaluate(c)
    assert kind in out["judged"] and kind not in out["failures"], out["failures"]
    c = clean()
    setter(c, fire_value)
    out = evaluate(c)
    assert out["failures"] == [kind]


def test_default_thresholds_are_the_module_table():
    out = evaluate(clean())
    assert out["thresholds"] == tofu_thresholds_t2.THRESHOLDS_T2
    assert out["thresholds"]["knife_not_down_mm"] == 2.0
    assert out["thresholds"]["board_dig_mm"] == -1.0
    assert out["thresholds"]["thickness_tol_mm"] == 2.0
    assert out["thresholds"]["piece_fraction_min"] == 0.20
    assert out["thresholds"]["visual_shell_mm"] == 0.0
    assert out["thresholds"]["visual_particle_mm"] == 0.0


def test_the_thresholds_argument_overrides_known_keys_only():
    c = clean()
    c["blade_edge_min_mm"] = -1.5
    out = evaluate(c, thresholds={"board_dig_mm": -2.0, "not_a_key": 9})
    assert "board_dig" in out["judged"]
    assert out["thresholds"]["board_dig_mm"] == -2.0
    assert "not_a_key" not in out["thresholds"]


def test_a_non_finite_threshold_keeps_the_default():
    out = evaluate(clean(), thresholds={"board_dig_mm": float("nan")})
    assert out["thresholds"]["board_dig_mm"] == -1.0


# ----------------------------------------------------------------------------------------- record-only facts never judge
def test_floating_count_and_bottom_layer_height_never_change_the_outcome():
    plain = evaluate(clean())
    noisy = clean()
    noisy.update(floating_count=800, bottom_layer_height_mm=1.04)
    assert evaluate(noisy) == plain
    lowered = clean()
    lowered.update(floating_count=0, bottom_layer_height_mm=-7.0)
    assert evaluate(lowered) == plain


def test_record_only_facts_do_not_change_a_failing_outcome_either():
    failing = clean()
    failing["ligament_mm"] = 0.2
    plain = evaluate(failing)
    failing.update(floating_count=800, bottom_layer_height_mm=1.04)
    assert evaluate(failing) == plain
    assert plain["failures"] == ["cut_incomplete"]


# ------------------------------------------------------------------------------- the batch record: knife_not_down on basic success
def _knife_fails(min_mm):
    c = clean()
    c["knife_not_down"]["min_mm"] = min_mm
    return evaluate(c)


def test_the_record_counts_a_basic_success_with_a_knife_not_down_failure():
    out = t2.basic_success_with_knife_not_down([evaluate(clean()), _knife_fails(2.5)])
    assert out == {"count": 1, "min_mm": [2.5], "skipped": 0}


def test_the_record_keeps_the_input_order_of_the_heights():
    out = t2.basic_success_with_knife_not_down([_knife_fails(2.5), evaluate(clean()), _knife_fails(3.25)])
    assert out == {"count": 2, "min_mm": [2.5, 3.25], "skipped": 0}


def test_the_record_does_not_count_a_failed_basic_success():
    c = clean()
    c["knife_not_down"]["min_mm"] = 2.5
    c["ligament_mm"] = 0.2
    out = evaluate(c)
    assert out["basic_success"] is False and "knife_not_down" in out["failures"]
    assert t2.basic_success_with_knife_not_down([out])["count"] == 0


def test_the_record_does_not_count_an_unknown_basic_success():
    c = clean()
    c["knife_not_down"]["min_mm"] = 2.5
    del c["n_cuts"]
    out = evaluate(c)
    assert out["basic_success"] is None and "knife_not_down" in out["failures"]
    assert t2.basic_success_with_knife_not_down([out])["count"] == 0


def test_the_record_of_nothing_is_empty_and_says_what_it_skipped():
    assert t2.basic_success_with_knife_not_down([]) == {"count": 0, "min_mm": [], "skipped": 0}
    assert t2.basic_success_with_knife_not_down([None, "x", 3]) == {"count": 0, "min_mm": [], "skipped": 3}


@pytest.mark.parametrize("value, height", [
    pytest.param(3, 3.0, id="integer"),
    pytest.param(2.5, 2.5, id="float"),
    pytest.param(float("nan"), None, id="nan"),
    pytest.param(True, None, id="bool"),
    pytest.param("2", None, id="string"),
])
def test_the_record_reads_the_height_as_a_finite_number(value, height):
    outcome = {"basic_success": True, "failures": ["knife_not_down"], "details": {"knife_not_down": {"min_mm": value}}}
    assert t2.basic_success_with_knife_not_down([outcome]) == {"count": 1, "min_mm": [height], "skipped": 0}


def test_no_cut_with_the_ligament_unknown_is_fail_no_cut_with_its_count():
    # the code's rule (design row 23: the ligament is above zero, or no cut was made at all): a short count decides even when the ligament is unknown
    c = clean()
    c["n_cuts"] = 0
    del c["ligament_mm"]
    out = evaluate(c)
    assert "cut_incomplete" in out["failures"]
    assert out["failure_where"]["cut_incomplete"] == "no_cut"
    assert out["details"]["cut_incomplete"]["n_cuts"] == 0
    assert out["basic_success"] is False


def test_one_cut_with_the_ligament_unknown_stays_unchecked_not_a_failure():
    c = clean()
    del c["ligament_mm"]
    out = evaluate(c)
    assert "cut_incomplete" in out["unchecked"]
    assert "cut_incomplete" not in out["failures"]


def test_a_known_ligament_at_zero_with_one_cut_is_ok():
    c = clean()
    c["ligament_mm"] = 0.0
    c["n_cuts"] = 1
    out = evaluate(c)
    assert "cut_incomplete" in out["judged"]
    assert "cut_incomplete" not in out["failures"] and "cut_incomplete" not in out["unchecked"]


def test_a_known_ligament_above_zero_with_one_cut_fails_as_ligament():
    c = clean()
    c["ligament_mm"] = 0.2
    out = evaluate(c)
    assert out["failure_where"]["cut_incomplete"] == "ligament"


# -------------------------------------------------------------------------------------------- 9판 3f: arm_collision without a press gate
def _v1_shape(c):
    """A V1 run: it never reached the press gate (press_stage_reached "press_off"), so it has no gate record at all, and it stopped nowhere."""
    c.pop("gate", None)
    c["stopped"] = None
    c["press_stage_reached"] = "press_off"
    return c


def test_9pan_3f_a_v1_run_with_both_flags_false_judges_arm_collision_ok_without_a_gate():
    out = evaluate(_v1_shape(clean()))
    assert "arm_collision" in out["judged"] and "arm_collision" not in out["unchecked"] and "arm_collision" not in out["failures"]


def test_9pan_3f_a_v1_run_with_the_run_flag_true_fails_arm_collision_as_run():
    c = _v1_shape(clean())
    c["arm_collision"] = True
    out = evaluate(c)
    assert out["failures"] == ["arm_collision"] and out["failure_where"]["arm_collision"] == "run"


def test_9pan_3f_a_v1_run_with_the_scene_flag_true_fails_arm_collision_as_scene():
    c = _v1_shape(clean())
    c["arm_scene_contact"] = True
    out = evaluate(c)
    assert out["failures"] == ["arm_collision"] and out["failure_where"]["arm_collision"] == "scene"


@pytest.mark.parametrize("key", ["arm_collision", "arm_scene_contact"])
def test_9pan_3f_a_v1_run_with_one_flag_missing_is_unchecked(key):
    c = _v1_shape(clean())
    del c[key]
    out = evaluate(c)
    assert "arm_collision" in out["unchecked"] and "arm_collision" not in out["judged"]


def test_9pan_3f_a_gate_run_without_its_gate6_is_still_unchecked():
    c = clean()
    del c["gate"]["conditions"]["6_two_arm"]
    out = evaluate(c)
    assert "arm_collision" in out["unchecked"] and "arm_collision" not in out["judged"]


def test_9pan_3f_the_gate_run_with_gate6_failed_still_fails_as_gate6_even_with_the_flags_false():
    c = clean()
    _gate(c, "6_two_arm", False)
    out = evaluate(c)
    assert out["failure_where"]["arm_collision"] == "gate6"


def test_9pan_3f_the_stage_alone_decides_whether_the_run_had_a_press_gate():
    """A run that stopped at its gate has a gate record and a stage other than "press_off": its gate6 is needed, whatever its flags say."""
    c = clean()
    c["stopped"] = "press_slip"
    c["stop_source"] = "gate"
    c["press_stage_reached"] = "GATE"
    c.pop("gate", None)
    out = evaluate(c)
    assert "arm_collision" in out["unchecked"]
