# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu layout (scripts/elrobot/twoarm/tofu_layout.py, coder 2, 2026-11-14).

The fixture is a synthetic layout with research 1's structure and synthetic numbers, so no test depends on a value of the file.
A test that does depend on the file reads it through TOFU_LAYOUT_JSON and skips when that is unset.
"""

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "tofu_layout", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "tofu_layout.py")
tl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tl)

Q_RIGHT = [-0.25971, 0.143808, -0.709468, 1.029876, -0.507514, 1.27355, 2.026024]
Q_LEFT_PRESS = [-0.909457, 0.03334, -0.101386, 0.890136, 0.027372, 0.73669, 0.904143]
Q_LEFT_PRE = [-0.905938, -0.046226, -0.18001, 0.884769, 0.026552, 0.900212, 0.904478]
Q_LEFT_HIGH = [-0.88, 0.02, -0.09, 0.87, 0.03, 0.72, 0.90]
CUT_X_KNIFE = 0.0500  # synthetic: the knife x of the tofu's centre on the blade (the file's own value is read by the real-file tests)
ORDER = ("allowed: the left arm presses first while the right arm is at its zero pose, then the right arm goes to its hover pose "
         "(clearance.left_approach 'direct, right at zero pose'); forbidden: the left arm moving zero -> pre-press in one "
         "joint-space line while the right arm hovers (0.5 mm, knife blade against the left Jaw_02); the 'via high' rows give "
         "the alternative with a waypoint 100 mm above the press point")
ALLOWED = [("left", ["prepress_20mm", "press"]), ("right", 0)]
FORBIDDEN = [("right", 0), ("left", ["prepress_20mm", "press"])]
VIA_HOVER = [("right", 0), ("left", ["high_100mm", "prepress_20mm", "press"])]
VIA_ZERO = [("left", ["high_100mm", "prepress_20mm", "press"]), ("right", 0)]


def make_layout():
    """A synthetic layout with research 1's structure (not its values)."""
    return {
        "frame": "world = synthetic",
        "tofu": {"centre_world_m": [0.030, 0.150, -0.045], "yaw_deg": 0.0,
                 "size_m": {"u_along_blade": 0.0918, "v_along_slices": 0.0963, "z": 0.03}, "top_z_m": -0.03},
        "knife": {"tofu_centre_at_knife_x_m": CUT_X_KNIFE,
                  "cut_lines_world": [{"slice_thickness_mm": 22,
                                       "endpoints_on_board_m": [[-0.020, 0.176, -0.06], [0.070, 0.176, -0.06]]}]},
        "left_press": {"press_point_world_m": [0.000, 0.120, -0.03], "q_left_press": list(Q_LEFT_PRESS),
                       "q_left_prepress_20mm": list(Q_LEFT_PRE), "q_left_high_100mm": list(Q_LEFT_HIGH)},
        "right_gripper_gear": 2.2028,
        "right_poses": [{"step": f"s{i}", "slice_thickness_mm": 22, "q_right": list(Q_RIGHT)} for i in range(15)],
        "randomisation": {"validated_bands": {"slice_t_mm": [22, 28], "press_d_mm": [15, 19], "press_lateral_mm": [-36, -22],
                                              "du_mm": [-7, 7], "dv_mm": [-9, 9], "yaw_deg": [-10, 10]}},
        "clearance": {"two_arm_min_pose_mm": 16.0, "two_arm_min_path_mm": 16.5,
                      "left_approach": {
                          "direct, right at zero pose": {"two_arm_min_mm": 40.0, "at": ["left pre-press->press", "P", "Q"]},
                          "direct, right at hover (first pose)": {"two_arm_min_mm": 0.5, "at": ["left zero->pre-press", "R", "S"]},
                          "via high, right at hover (first pose)": {"two_arm_min_mm": 19.0, "at": ["left high->pre-press", "T", "U"]},
                          "via high, right at zero pose": {"two_arm_min_mm": 35.0,
                                                           "at": ["left zero->high (tips 100 mm above)", "V", "W"]}}},
        "order_rule": ORDER,
        "spec_values_for_tofu_spec": {"placement_centre_xy_m": [0.030, 0.150], "asset_yaw_deg": 90.0,
                                      "press_point_xy_offset_from_centre_m": [-0.030, -0.030],
                                      "overpress_m_for_force_N": {"0.2": 0.0001}, "section_width_mm": 91.8},
    }


@pytest.fixture
def real():
    return make_layout()


def refused(d, match):
    with pytest.raises(tl.LayoutError, match=match):
        tl.check_layout(d)


def test_the_synthetic_layout_passes_the_checks(real):
    tl.check_layout(real)


def test_load_layout_returns_the_file_and_the_hash_of_its_bytes(tmp_path, real):
    f = tmp_path / "layout_tofu.json"
    f.write_bytes(json.dumps(real).encode("utf-8"))
    data, digest = tl.load_layout(f)
    assert digest == hashlib.sha256(f.read_bytes()).hexdigest() == tl.file_sha256(f)
    assert data["tofu"]["centre_world_m"] == real["tofu"]["centre_world_m"]


def test_the_layout_on_disk_passes_when_given():
    path = os.environ.get("TOFU_LAYOUT_JSON")
    if not path:
        pytest.skip("set TOFU_LAYOUT_JSON to check the layout file on disk")
    tl.load_layout(path)


def test_at_yaw_zero_the_blade_normal_is_world_y_and_parallel_to_the_long_side(real):
    n = tl.blade_normal_xy(real)
    assert abs(abs(n[1]) - 1.0) < 1e-9 and abs(n[0]) < 1e-9
    assert tl.misalignment_deg(real, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert tl.worst_misalignment_deg(real, (-10.0, 10.0)) == pytest.approx(10.0, abs=1e-6)  # the band's edges are absolute yaws


def test_the_asset_quaternion_is_the_layouts_orientation(real):
    pose = tl.tofu_pose(real)
    assert np.allclose(pose["asset_quat_xyzw"], [0.0, 0.0, 0.70711, 0.70711], atol=1e-4)
    assert pose["centre_m"] == pytest.approx([0.030, 0.150, -0.045])


def test_the_cut_point_and_the_asset_size_are_read_from_the_layout(real):
    assert tl.cut_point_knife_x_m(real) == pytest.approx(CUT_X_KNIFE)
    assert tl.asset_size_m(real) == pytest.approx((0.0963, 0.0918, 0.03))
    assert tl.bolster_face_knife_x_m(real) is None  # not in the layout yet: no value is assumed
    d = copy.deepcopy(real)
    d["knife"]["bolster_face_knife_x_m"] = 0.001
    assert tl.bolster_face_knife_x_m(d) == pytest.approx(0.001)


def test_a_missing_tofu_key_is_refused(real):
    d = copy.deepcopy(real)
    del d["tofu"]["centre_world_m"]
    refused(d, "tofu.centre_world_m")


def test_a_missing_top_level_key_is_refused(real):
    d = copy.deepcopy(real)
    del d["clearance"]
    refused(d, "missing key: clearance")


def test_a_missing_order_rule_is_refused(real):
    d = copy.deepcopy(real)
    del d["order_rule"]
    refused(d, "missing key: order_rule")


def test_a_missing_cut_point_is_refused(real):
    d = copy.deepcopy(real)
    del d["knife"]["tofu_centre_at_knife_x_m"]
    refused(d, "knife.tofu_centre_at_knife_x_m")


def test_a_missing_high_waypoint_is_refused(real):
    d = copy.deepcopy(real)
    del d["left_press"]["q_left_high_100mm"]
    refused(d, "left_press.q_left_high_100mm")


def test_a_left_approach_entry_without_its_minimum_is_refused(real):
    d = copy.deepcopy(real)
    del d["clearance"]["left_approach"]["direct, right at zero pose"]["two_arm_min_mm"]
    refused(d, "two_arm_min_mm")


def test_a_missing_validated_band_is_refused(real):
    d = copy.deepcopy(real)
    del d["randomisation"]["validated_bands"]["yaw_deg"]
    refused(d, "randomisation.validated_bands.yaw_deg")


def test_a_tofu_yaw_outside_the_validated_band_is_refused(real):
    d = copy.deepcopy(real)
    d["tofu"]["yaw_deg"] = 12.0
    refused(d, "outside the validated yaw band")


def test_a_long_side_not_along_the_blade_normal_is_refused(real):
    d = copy.deepcopy(real)
    d["spec_values_for_tofu_spec"]["asset_yaw_deg"] = 0.0  # the 96.3 mm side then runs along x, across the blade
    refused(d, "the knife does not cut along the long side")


def test_an_asset_turned_20_degrees_off_the_blade_normal_is_refused_over_the_yaw_band(real):
    d = copy.deepcopy(real)
    d["spec_values_for_tofu_spec"]["asset_yaw_deg"] = 110.0  # the long side is then 20 deg off the blade normal at every yaw of the band
    refused(d, "differ by up to")


def test_a_band_that_is_not_an_interval_is_refused(real):
    d = copy.deepcopy(real)
    d["randomisation"]["validated_bands"]["du_mm"] = 7.0  # the old half-width form: no longer a layout's band
    refused(d, "du_mm")


def test_clearance_below_the_research_threshold_is_refused(real):
    d = copy.deepcopy(real)
    d["clearance"]["two_arm_min_pose_mm"] = 8.0
    refused(d, "clearance")


def test_a_right_pose_with_six_joints_is_refused(real):
    d = copy.deepcopy(real)
    d["right_poses"][3]["q_right"] = d["right_poses"][3]["q_right"][:6]
    refused(d, r"right_poses\[3\]")


def test_a_press_point_off_the_placement_and_offset_is_refused(real):
    d = copy.deepcopy(real)
    d["left_press"]["press_point_world_m"][0] += 0.002
    refused(d, "press point")


def test_a_centre_off_the_spec_placement_is_refused(real):
    d = copy.deepcopy(real)
    d["tofu"]["centre_world_m"][1] += 0.001
    refused(d, "placement")


def test_the_randomised_ranges_must_lie_inside_the_validated_bands(real):
    v = real["randomisation"]["validated_bands"]
    ok = {"slice_t_mm": [22, 28], "press_d_mm": [15, 19], "press_lateral_mm": [-36, -22], "du_mm": [-7, 7], "dv_mm": [-9, 9],
          "yaw_deg": [-10, 10]}
    tl.check_band_inside_validated(ok, v)
    with pytest.raises(tl.LayoutError, match="press_d_mm"):
        tl.check_band_inside_validated(dict(ok, press_d_mm=[15, 20]), v)
    with pytest.raises(tl.LayoutError, match="yaw_deg"):
        tl.check_band_inside_validated(dict(ok, yaw_deg=[-11, 10]), v)
    with pytest.raises(tl.LayoutError, match="dv_mm"):
        tl.check_band_inside_validated(dict(ok, dv_mm=[-9, 10]), v)


def test_the_right_poses_are_fifteen_seven_joint_vectors_in_order(real):
    poses = tl.right_pose_list(real)
    assert len(poses) == 15
    assert all(q.shape == (7,) for _, _, q in poses)
    assert poses[0][0] == "s0"


def test_the_left_press_poses_have_seven_joints(real):
    q_press, q_pre = tl.left_press_q(real)
    assert q_press.shape == (7,) and q_pre.shape == (7,)


def _layout_file(tmp_path, real):
    """The synthetic layout written to a file, loaded: its sha256 as load_layout reports it."""
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(real), encoding="utf-8")
    _, sha = tl.load_layout(path)
    return sha


def test_a_pin_that_matches_the_layout_file_passes_and_records_true(tmp_path, real):
    sha = _layout_file(tmp_path, real)
    assert tl.pin_record(sha, sha) is True
    assert tl.pin_record(sha.upper(), sha) is True  # the case of the hex digits does not matter
    assert tl.pin_record(f" {sha} ", sha) is True  # nor the space around the pinned value


def test_a_pin_that_differs_from_the_layout_file_is_refused_and_the_message_names_both(tmp_path, real):
    sha = _layout_file(tmp_path, real)
    other = hashlib.sha256(b"a layout that is not this one").hexdigest()
    with pytest.raises(tl.LayoutError) as err:
        tl.pin_record(other, sha)
    assert other in str(err.value) and sha in str(err.value)


def test_no_pin_records_false_and_a_blank_pin_is_no_pin(tmp_path, real):
    sha = _layout_file(tmp_path, real)
    assert tl.pin_record(None, sha) is False
    assert tl.pin_record("", sha) is False and tl.pin_record("   ", sha) is False


def _pose_rows(slices, steps=("h60", "h30", "h0", "h30_up", "h60_up")):
    return [{"step": s, "slice_thickness_mm": t, "q_right": [0.0] * 7} for t in slices for s in steps]


def test_the_right_poses_group_by_their_float_slice_and_leave_out_a_pose_without_one():
    d = {"right_poses": _pose_rows([22, 26.5]) + [{"step": "h0", "q_right": [0.0] * 7}]}
    by = tl.right_poses_by_slice(d)
    assert list(by) == [22.0, 26.5] and set(by[26.5]) == set(tl.POSE_STEPS)


def test_the_interpolation_ends_are_the_outer_complete_slices_and_an_incomplete_middle_slice_is_no_end():
    by = tl.right_poses_by_slice({"right_poses": _pose_rows([22, 26, 30])})
    assert tl.interpolation_slices(by, [22, 30]) == (22.0, 30.0)
    rows = [r for r in _pose_rows([22, 26, 30]) if not (r["slice_thickness_mm"] == 26 and r["step"] == "h0")]
    assert tl.interpolation_slices(tl.right_poses_by_slice({"right_poses": rows}), [22, 30]) == (22.0, 30.0)


def test_an_interpolation_band_must_end_at_complete_slices_and_hold_two_of_them():
    by = tl.right_poses_by_slice({"right_poses": _pose_rows([22, 26, 30])})
    with pytest.raises(tl.LayoutError):
        tl.interpolation_slices(by, [22, 28])  # 28 mm is not a slice: the band reaches beyond the poses
    with pytest.raises(tl.LayoutError):
        tl.interpolation_slices(by, [26, 26.5])  # fewer than two complete slices lie inside


def test_file_sha256_is_the_hash_of_the_bytes(tmp_path):
    f = tmp_path / "layout.json"
    f.write_bytes(b'{"a": 1}\n')
    assert tl.file_sha256(f) == hashlib.sha256(b'{"a": 1}\n').hexdigest()


# --- the order rule and the left approaches -------------------------------------------------------------------------

def test_the_direct_approach_with_the_right_arm_at_zero_is_allowed(real):
    v = tl.judge_order(real, ALLOWED)
    assert v["verdict"] == "allowed"
    assert [c["key"] for c in v["checks"]] == ["direct, right at zero pose"]
    assert v["checks"][0]["two_arm_min_mm"] == pytest.approx(40.0)


def test_the_direct_approach_with_the_right_arm_at_its_first_pose_is_forbidden_and_refused(real):
    v = tl.judge_order(real, FORBIDDEN)
    assert v["verdict"] == "forbidden" and "0.5 mm" in v["reason"]
    with pytest.raises(tl.LayoutError, match="order refused \\(forbidden\\)"):
        tl.require_allowed_order(real, FORBIDDEN)


def test_the_via_high_approach_is_the_alternative_with_the_right_arm_at_its_first_pose(real):
    v = tl.judge_order(real, VIA_HOVER)
    assert v["verdict"] == "allowed" and v["checks"][0]["key"] == "via high, right at hover (first pose)"


def test_the_via_high_approach_with_the_right_arm_at_zero_is_allowed(real):
    assert tl.judge_order(real, VIA_ZERO)["verdict"] == "allowed"


def test_a_pose_the_table_does_not_cover_is_unverified_and_refused(real):
    plan = [("right", 3), ("left", ["prepress_20mm", "press"])]
    assert tl.judge_order(real, plan)["verdict"] == "unverified"
    with pytest.raises(tl.LayoutError, match="order refused \\(unverified\\)"):
        tl.require_allowed_order(real, plan)


def test_a_plan_that_never_presses_or_moves_the_left_twice_is_unverified(real):
    assert tl.judge_order(real, [("right", 0)])["verdict"] == "unverified"
    assert tl.judge_order(real, ALLOWED + [("left", ["prepress_20mm", "press"])])["verdict"] == "unverified"


def test_an_approach_that_is_not_zero_through_pre_press_to_press_is_unverified(real):
    for pts in (["press"], ["prepress_20mm", "high_100mm", "press"], ["high_100mm", "press"], ["prepress_20mm"]):
        assert tl.judge_order(real, [("left", pts)])["verdict"] == "unverified", pts


def test_the_right_pose_ids_must_be_zero_or_an_index(real):
    assert tl.judge_order(real, [("right", 99), ("left", ["prepress_20mm", "press"])])["verdict"] == "unverified"
    assert tl.judge_order(real, [("right", True), ("left", ["prepress_20mm", "press"])])["verdict"] == "unverified"


def test_the_order_rule_needs_a_forbidden_clause_for_an_approach_under_10_mm(real):
    d = copy.deepcopy(real)
    d["order_rule"] = d["order_rule"].replace("forbidden:", "note:")
    with pytest.raises(tl.LayoutError, match="no forbidden clause"):
        tl.check_layout(d)


def test_an_allowed_clause_may_not_quote_an_approach_under_10_mm(real):
    d = copy.deepcopy(real)
    d["order_rule"] = (d["order_rule"].replace("'direct, right at zero pose'", "'via high, right at zero pose'")
                       + "; forbidden: the left arm moving zero -> high while the right arm is at its zero pose (1 mm)")
    d["clearance"]["left_approach"]["via high, right at zero pose"]["two_arm_min_mm"] = 1.0
    with pytest.raises(tl.LayoutError, match="order_rule allows"):
        tl.check_layout(d)


def test_the_real_layout_gives_the_table_verdicts_it_states():
    path = os.environ.get("TOFU_LAYOUT_JSON")
    if not path:
        pytest.skip("set TOFU_LAYOUT_JSON to check the verdicts against the layout file")
    data, _ = tl.load_layout(path)
    assert tl.judge_order(data, ALLOWED)["verdict"] == "allowed"
    assert tl.judge_order(data, FORBIDDEN)["verdict"] == "forbidden"
    assert tl.judge_order(data, VIA_HOVER)["verdict"] == "allowed"
    assert tl.judge_order(data, VIA_ZERO)["verdict"] == "allowed"
    assert 0.0 < tl.cut_point_knife_x_m(data) < 0.1  # a sanity range only; the value itself is the file's
