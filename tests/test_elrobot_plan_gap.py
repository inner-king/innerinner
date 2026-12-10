# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the planned two-arm gap (scripts/elrobot/twoarm/plan_gap.py; C4d-2, design section 4; C14c-1, design 5.20): the steps of a
two-arm plan; the exact gap of a synthetic pair of cubes, where a step below 10 mm refuses the plan with its phase, tick, step, gap and
bodies; the step motion of a known move; the skipped-seed record, the summary and the refusal file; and, when the layout, the knife mount and
the collider hulls are on this machine, the seed-0 plan at sigma 0 with its validated exact gaps (22.245 mm for the top variant, 22.194 mm for
the bound, both at tick 102, the knife blade against Gripper_Jaw_02_v1_1)."""

import inspect, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_poses  # noqa: E402
import elrobot_kin as K  # noqa: E402
import knife_mount as km  # noqa: E402
import plan_gap as pg  # noqa: E402
import tofu_layout  # noqa: E402
import tofu_plan  # noqa: E402
import tofu_poses as tp  # noqa: E402
import tofu_random as tr  # noqa: E402
from exact_clearance import ExactClearance, write_hulls  # noqa: E402

LAYOUT_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json'))
KNIFE_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
HULLS = TWOARM / "collider_hulls.npz"
GEAR_CLOSED = 2.2028
CUBE_HALF_M = 0.010  # each synthetic part is a cube of side 20 mm, centred on its link's origin


def _row(qL, gL, qR, gR):
    return np.concatenate([np.asarray(qL, float), [gL], np.asarray(qR, float), [gR]])


def _cube(half):
    """The eight corners of a cube of half-width half [m]."""
    return np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])


def _write_cube_hulls(path):
    """A hulls file with two cubes, left_box and right_box, each in its own arm's frame. Only the union sets are used."""
    empty = np.zeros((0, 3))
    parts = {name: {"usd": empty, "stl": empty, "union": _cube(CUBE_HALF_M)} for name in ("left_box", "right_box")}
    write_hulls(path, parts, {"synthetic": "two 20 mm cubes"})
    return path


def _cube_link_poses(robot, q7, gear_rad, base_world_m):
    """A stand-in for arm_poses.arm_link_poses: each arm carries one cube and ignores its joints. The left cube stays at the origin; the right
    cube's centre is at x = its gear in metres, so the two cubes are gear apart and their gap is gear - 2 * CUBE_HALF_M."""
    if base_world_m[0] < 0.0:  # the left base sits at x = -0.10 m
        return {"left_box": np.eye(4), "Gripper_Base_v1_1": np.eye(4)}
    T = np.eye(4)
    T[0, 3] = float(gear_rad)
    return {"right_box": T, "Gripper_Base_v1_1": T.copy()}


@pytest.fixture
def cube_clearance(monkeypatch, tmp_path):
    monkeypatch.setattr(arm_poses, "arm_link_poses", _cube_link_poses)
    return ExactClearance(str(_write_cube_hulls(tmp_path / "cubes.npz")), shape="union")


def test_the_two_arm_steps_run_straight_between_ticks_and_hold_the_gears():
    plan = np.array([_row([0.0] * 7, 1.0, [0.0] * 7, 2.0), _row([0.12] * 7, 3.0, [0.24] * 7, 4.0)])
    S = pg.two_arm_steps(plan)
    assert S.shape == (24, 16)
    assert np.allclose(S[0, 0:7], 0.01) and np.allclose(S[11, 0:7], 0.12)  # tick 0's steps climb to tick 1's command
    assert np.allclose(S[0:12, 7], 1.0) and np.allclose(S[12:24, 7], 3.0)
    assert np.allclose(S[11, 8:15], 0.24) and np.allclose(S[0:12, 15], 2.0) and np.allclose(S[12:24, 15], 4.0)


def test_a_plan_that_is_not_ticks_by_sixteen_is_refused():
    with pytest.raises(ValueError):
        pg.two_arm_steps(np.zeros((3, 14)))


def test_the_exact_gap_of_two_cubes_is_their_separation_less_their_widths(cube_clearance):
    plan = np.array([_row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.040)])  # the cubes' centres are 40 mm apart: 40 - 2 * 10 = 20 mm
    out = pg.check_plan(None, cube_clearance, np.eye(4), plan, ["A"], with_motion=False)
    assert out["min_gap_mm"] == pytest.approx(20.0, abs=1e-6)
    assert out["argmin"]["gap_mm"] == pytest.approx(20.0, abs=1e-6) and out["step_motion"] is None


def test_a_step_below_ten_millimetres_refuses_the_plan_with_its_phase_tick_and_bodies(cube_clearance):
    plan = np.array([_row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.040),  # 20 mm
                     _row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.029),  # 9 mm: tick 1 is too close
                     _row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.040)])
    out = pg.check_plan(None, cube_clearance, np.eye(4), plan, ["A", "B", "C"])
    assert not out["ok"] and out["steps"] == 36 and out["steps_below_threshold"] == 12
    bad = out["first_bad"]
    assert bad["phase"] == "B" and bad["tick"] == 1 and bad["step_in_tick"] == 1
    assert bad["gap_mm"] == pytest.approx(9.0, abs=1e-6)
    assert bad["bodies"] == {"right": "right_box", "left": "left_box"}
    assert out["min_gap_mm"] == pytest.approx(9.0, abs=1e-6)
    assert out["argmin"]["tick"] == 1 and out["argmin"]["step_in_tick"] == 1


def test_a_plan_that_keeps_ten_millimetres_passes_and_its_largest_step_motion_is_found_over_the_whole_plan(cube_clearance):
    plan = np.array([_row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.040),
                     _row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.041),  # the right cube moves 1 mm into this tick
                     _row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.035)])  # and 6 mm into the last one
    out = pg.check_plan(None, cube_clearance, np.eye(4), plan, ["A", "B", "C"])
    assert out["ok"] and out["first_bad"] is None and out["steps_below_threshold"] == 0
    assert out["min_gap_mm"] == pytest.approx(15.0, abs=1e-6)  # 35 mm between the centres, less 20 mm
    assert out["step_motion"]["max_mm"] == pytest.approx(6.0, abs=1e-6)
    assert out["step_motion"]["half_mm"] == pytest.approx(3.0, abs=1e-6)
    assert out["step_motion"]["tick"] == 2 and out["step_motion"]["phase"] == "C"


def test_the_phases_must_name_every_tick(cube_clearance):
    plan = np.array([_row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, 0.040)] * 3)
    with pytest.raises(ValueError, match="phase names"):
        pg.check_plan(None, cube_clearance, np.eye(4), plan, ["A", "B"])


def test_the_skipped_seed_record_and_the_summary_count_each_reason():
    draws = {"slice_mm": 26, "yaw_deg": 3.0, "place_axis_mm": -2.0, "place_normal_mm": 4.0, "press_d_mm": 17.0,
             "press_lateral_mm": -30.0, "force_per_mm_n": 0.1}
    records = [pg.skipped_seed_record(5, draws, "plan_gap", {"phase": "R2", "tick": 20, "step_in_tick": 3, "gap_mm": 9.5,
                                                              "bodies": {"right": "knife_blade", "left": "Gripper_Jaw_02_v1_1"}}),
               pg.skipped_seed_record(6, draws, "pose_solve", {"poses": ["h0"]}),
               pg.skipped_seed_record(7, draws, "plan_gap", {"phase": "L5b", "tick": 3, "step_in_tick": 1, "gap_mm": 11.0,
                                                              "bodies": {"right": "knife_blade", "left": "ST3215_8_v1_1"}})]
    s = pg.summarize_skips(records)
    assert s == {"n_skipped": 3, "counts_by_reason": {"plan_gap": 2, "pose_solve": 1}}
    assert records[0]["seed"] == 5 and records[0]["draws"]["slice_mm"] == 26 and records[0]["detail"]["gap_mm"] == 9.5


DRAWS = {"slice_mm": 26, "yaw_deg": 3.0, "place_axis_mm": -2.0, "place_normal_mm": 4.0, "press_d_mm": 17.0, "press_lateral_mm": -30.0,
         "force_per_mm_n": 0.1}


def test_two_refusals_are_both_recorded_with_the_summary_and_no_episode_folder_is_made(tmp_path):
    batch = tmp_path / "batch"  # the batch folder does not exist yet: the first refusal makes it
    pg.record_refusal(batch, 5, DRAWS, "pose_solve", {"poses": ["h0"]})
    path = pg.record_refusal(batch, 6, DRAWS, "plan_gap", {"phase": "R2", "tick": 20, "step_in_tick": 3, "gap_mm": 9.5,
                                                           "bodies": {"right": "knife_blade", "left": "Gripper_Jaw_02_v1_1"}})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert [r["seed"] for r in payload["skipped"]] == [5, 6]  # the second call appended to the first call's record
    assert payload["n_skipped"] == 2 and payload["counts_by_reason"] == {"pose_solve": 1, "plan_gap": 1}
    assert payload["skipped"][1]["draws"] == DRAWS and payload["skipped"][1]["detail"]["gap_mm"] == 9.5
    assert sorted(p.name for p in batch.iterdir()) == [pg.SKIPPED_SEEDS_FILE]  # no episode folder: only the batch's file


def test_a_refusal_written_over_an_older_file_keeps_the_older_records(tmp_path):
    older = {"skipped": [pg.skipped_seed_record(1, DRAWS, "dart_infeasible", {"message": "earlier"})]}
    older.update(pg.summarize_skips(older["skipped"]))
    (tmp_path / pg.SKIPPED_SEEDS_FILE).write_text(json.dumps(older), encoding="utf-8")
    path = pg.record_refusal(tmp_path, 2, DRAWS, "clean_plan_gap", {"phase": "R1"})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["n_skipped"] == 2 and payload["counts_by_reason"] == {"dart_infeasible": 1, "clean_plan_gap": 1}
    assert payload["skipped"][0]["seed"] == 1 and payload["skipped"][0]["detail"] == {"message": "earlier"}


@pytest.mark.slow
@pytest.mark.skipif(not (LAYOUT_FILE.exists() and KNIFE_FILE.exists() and HULLS.exists()),
                    reason="the layout, the knife mount or the collider hulls are not on this machine")
def test_the_seed_zero_plan_at_sigma_zero_keeps_the_validated_exact_gaps():
    # the numbers of the code lead's check (validate_exact_clearance.py, 2026-11-14): 1404 steps per variant, the smallest exact gap at
    # physics step 1229 (tick 102, step 6 of the tick) between the knife blade and Gripper_Jaw_02_v1_1
    robot = K.Robot()
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    by_slice = tofu_layout.right_poses_by_slice(lay)
    bands = tr.bands_from_layout(lay)
    c0 = np.asarray(tofu_layout.tofu_pose(lay)["centre_m"], dtype=float)
    draws = tr.draw_episode(0, bands)
    _, poses, _ = tp.episode_geometry(robot, by_slice, T_knife, c0, draws, bands["slice_t_mm"])
    plan = tofu_plan.plan_episode(robot, lay, draws, poses, seed=0, sigma_m=0.0, tau_s=0.5, clip_m=0.025, dt_s=0.1, T_knife=T_knife,
                                  clearance=clearance, box_meas=None)
    for name, expected in (("top", 22.245), ("bound", 22.194)):
        gap = plan["variants"][name]["gap"]
        assert gap["ok"] and gap["steps"] == 1404
        assert gap["min_gap_mm"] == pytest.approx(expected, abs=5e-4)
        assert gap["argmin"]["tick"] == 102 and gap["argmin"]["step_in_tick"] == 6
        assert gap["argmin"]["bodies"] == {"right": "knife_blade", "left": "Gripper_Jaw_02_v1_1"}
        assert gap["substep"]["intervals_split"] == 0  # every pair of the zero-noise plan is proven by its bound (design 5.27)


# ------------------------------------------------------- the proof between physics steps (design 5.27; the code lead's rule, 2026-11-14)
CUBE_HALF = 0.010


def _two_cubes(robot, q7, gear_rad, base_world_m, left_x=0.0):
    """The left cube at left_x, the right cube at x = its gear (metres): a stand-in for arm_poses.arm_link_poses, ignoring the joints."""
    T = np.eye(4)
    if base_world_m[0] < 0.0:
        T[0, 3] = left_x
        return {"left_box": T, "Gripper_Base_v1_1": np.eye(4)}
    T[0, 3] = float(gear_rad)
    return {"right_box": T, "Gripper_Base_v1_1": T.copy()}


class _Cubes:
    """Two cubes that differ in x only: the gap is max(0, |x_right - left_x| - 2 * CUBE_HALF) in metres (overlapping cubes touch at 0).

    The step motion is the right cube's displacement (scale 1, as ExactClearance measures it), or scale times it, or fixed_motion_mm
    whenever the right cube moves. The gap is exact for the cubes; the motion is the only part a test may set.
    """

    def __init__(self, left_x=0.0, scale=1.0, fixed_motion_mm=None):
        self.left_x = left_x
        self.scale = scale
        self.fixed_motion_mm = fixed_motion_mm

    def min_distance(self, PL, PR, upper_m=None, knife_pose=None):
        xr = float(PR["right_box"][0, 3])
        return max(0.0, abs(xr - self.left_x) - 2 * CUBE_HALF), "right_box", "left_box"

    def relative_step_motion_mm(self, left_a, left_b, right_a, right_b, knife_a=None, knife_b=None):
        xa, xb = float(right_a["right_box"][0, 3]), float(right_b["right_box"][0, 3])
        if self.fixed_motion_mm is not None:
            return self.fixed_motion_mm if xa != xb else 0.0
        return self.scale * 1000.0 * abs(xb - xa)


def _step_rows(first_gear, second_gear, ticks=12):
    """Two ticks of 12 physics steps each: the right gear is first_gear over the first tick and second_gear over the second."""
    return np.array([_row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, first_gear)] * ticks + [_row([0.0] * 7, GEAR_CLOSED, [0.0] * 7, second_gear)] * ticks)


def test_a_large_step_motion_is_split_at_its_middle_and_the_halves_are_proven(monkeypatch):
    monkeypatch.setattr(arm_poses, "arm_link_poses", lambda *a: _two_cubes(*a, left_x=0.0))
    out = pg.check_plan(None, _Cubes(scale=1.8), np.eye(4), _step_rows(0.040, 0.0305), ["A"] * 12 + ["B"] * 12)
    sub = out["substep"]
    # the boundary pair: gaps 20 and 10.5 mm, motion 17.1 mm, bound (20 + 10.5 - 17.1) / 2 = 6.7 mm < 8: split; the middle, gear 0.03525,
    # has a gap of 15.25 mm; both halves then have bounds 13.35 and 8.6 mm, proven
    assert out["ok"] and sub["ok"] and sub["first_bad"] is None and sub["unproven"] == []
    assert sub["intervals_split"] == 1 and sub["midpoints"] == 1 and sub["max_depth"] == 1
    assert sub["min_mm"] == pytest.approx(15.25, abs=1e-6)


def test_a_middle_that_dips_under_eight_millimetres_refuses_the_plan_at_the_middle(monkeypatch):
    # the left cube sits at x = 0.036: the straight line of right-cube positions from 0.068 to 0.004 passes through it, so the middle overlaps
    monkeypatch.setattr(arm_poses, "arm_link_poses", lambda *a: _two_cubes(*a, left_x=0.036))
    out = pg.check_plan(None, _Cubes(left_x=0.036), np.eye(4), _step_rows(0.068, 0.004), ["A"] * 12 + ["B"] * 12)
    sub = out["substep"]
    assert out["steps_below_threshold"] == 0  # the step check passes: both ends are 12 mm from the cube
    assert out["ok"] is False and sub["ok"] is False
    bad = sub["first_bad"]
    # the gear changes between tick 11 (the twelfth row of the first block) and tick 12: the interval starts at step 11 of tick 11
    assert (bad["phase"], bad["tick"], bad["step_in_tick"], bad["depth"]) == ("A", 11, 12, 1)
    assert bad["gap_mm"] == pytest.approx(0.0, abs=1e-9)
    assert set(bad["bodies"]) == {"right", "left"}


def test_an_interval_the_depth_limit_leaves_unproven_refuses_the_plan(monkeypatch):
    monkeypatch.setattr(arm_poses, "arm_link_poses", lambda *a: _two_cubes(*a, left_x=0.0))
    out = pg.check_plan(None, _Cubes(fixed_motion_mm=16.0), np.eye(4), _step_rows(0.040, 0.0305), ["A"] * 12 + ["B"] * 12,
                        substep_max_depth=1)
    sub = out["substep"]
    # the boundary pair (bound 7.25 mm) is halved; the first half is proven (9.6 mm), the second has bound 4.875 mm and no depth is left
    assert out["ok"] is False and sub["ok"] is False and sub["first_bad"] is None
    assert len(sub["unproven"]) == 1
    left = sub["unproven"][0]
    assert left["depth"] == 1 and left["motion_mm"] == pytest.approx(16.0) and left["lb_mm"] == pytest.approx(4.875, abs=1e-9)
    assert (left["phase"], left["tick"], left["step_in_tick"]) == ("A", 11, 12)  # the same boundary, as in the dip test


def test_a_pair_the_bound_proves_at_the_top_is_not_split(monkeypatch):
    monkeypatch.setattr(arm_poses, "arm_link_poses", lambda *a: _two_cubes(*a, left_x=0.0))
    out = pg.check_plan(None, _Cubes(), np.eye(4), _step_rows(0.040, 0.038), ["A"] * 12 + ["B"] * 12)
    sub = out["substep"]
    assert out["ok"] and sub["ok"]
    assert sub["intervals_split"] == 0 and sub["midpoints"] == 0 and sub["min_mm"] is None and sub["max_depth"] == 0


def test_without_the_motion_there_is_no_substep_record(monkeypatch):
    monkeypatch.setattr(arm_poses, "arm_link_poses", lambda *a: _two_cubes(*a, left_x=0.0))
    out = pg.check_plan(None, _Cubes(), np.eye(4), _step_rows(0.040, 0.038), ["A"] * 12 + ["B"] * 12, with_motion=False)
    assert out["substep"] is None and out["step_motion"] is None and out["ok"]


SIGMA10_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/preplan_c14c_c14c_sigma10_0_100.json'))


@pytest.mark.slow
@pytest.mark.skipif(not (LAYOUT_FILE.exists() and KNIFE_FILE.exists() and HULLS.exists() and SIGMA10_FILE.exists()),
                    reason="the layout, the knife mount, the collider hulls or the sigma-10 dry run is not on this machine")
@pytest.mark.parametrize("seed", [18, 45])
def test_a_sigma_ten_plan_with_a_half_motion_over_two_millimetres_is_proven_above_ten(seed):
    # the dry run's record gives the premise (the top variant's half step motion over 2 mm); the plan itself is planned again with the
    # same calls the runner makes (plan rows are not in that record)
    record = next(r for r in json.loads(SIGMA10_FILE.read_text(encoding="utf-8")) if r["seed"] == seed)
    assert record["gap"]["top"]["step_motion"]["half_mm"] > 2.0
    import tofu_random as tr  # noqa: E402
    import tofu_poses as tp  # noqa: E402
    import tofu_plan  # noqa: E402
    robot = K.Robot()
    lay, _ = tofu_layout.load_layout(LAYOUT_FILE)
    T_knife = km.load_knife_mount(str(KNIFE_FILE))["T"]
    clearance = ExactClearance(str(HULLS), T_G_knife=T_knife)
    by_slice = tofu_layout.right_poses_by_slice(lay)
    bands = tr.bands_from_layout(lay)
    c0 = np.asarray(tofu_layout.tofu_pose(lay)["centre_m"], dtype=float)
    draws = tr.draw_episode(seed, bands)
    _, poses, _ = tp.episode_geometry(robot, by_slice, T_knife, c0, draws, bands["slice_t_mm"])
    plan = tofu_plan.plan_episode(robot, lay, draws, poses, seed=seed, sigma_m=0.010, tau_s=0.5, clip_m=0.025, dt_s=0.1, T_knife=T_knife,
                                  clearance=clearance, box_meas=None)
    gap = plan["variants"]["top"]["gap"]
    sub = gap["substep"]
    assert gap["ok"] and sub["ok"], sub
    assert sub["min_mm"] is None or sub["min_mm"] >= 10.19, sub


def test_the_half_step_motions_pass_the_knife_pose_as_the_source_shows():
    # the midpoint poses carry the knife (arm_poses_and_knife), and every half step motion is interval_motion with the knife poses at both
    # ends; a call that dropped them would prove the bound on the arms alone (the code lead's risk, 2026-11-14)
    src_prove = inspect.getsource(pg._prove_interval)
    assert "interval_motion(clearance, pose_a, pose_b)" in src_prove
    assert "pose_m = arm_poses_and_knife(robot, row_m, T_knife)" in src_prove
    assert "relative_step_motion_mm(" not in src_prove  # the proof reaches the motion only through interval_motion
    assert "pose_a[2], pose_b[2]" in inspect.getsource(pg.interval_motion)
    assert "interval_motion(clearance, poses[s - 1], pose)" in inspect.getsource(pg.check_plan)


def test_a_knife_that_moves_faster_than_the_arms_is_in_the_half_step_motion(tmp_path):
    empty = np.zeros((0, 3))
    parts = {"left_box": {"usd": empty, "stl": empty, "union": _cube(CUBE_HALF)},
             "right_box": {"usd": empty, "stl": empty, "union": _cube(CUBE_HALF)},
             "knife_blade": {"usd": empty, "stl": empty, "union": _cube(0.005)}}
    path = tmp_path / "knife_parts.npz"
    write_hulls(path, parts, {"synthetic": "a knife blade beside two cubes"})
    clearance = ExactClearance(str(path), shape="union")
    I = np.eye(4)

    def at_x(x):
        T = np.eye(4)
        T[0, 3] = x
        return T

    left = {"left_box": I}
    still_right = {"right_box": I, "Gripper_Base_v1_1": I}
    a, m = (left, still_right, at_x(0.0)), (left, still_right, at_x(0.010))  # the knife moves 10 mm; the arms do not move
    half = pg.interval_motion(clearance, a, m)
    assert half == pytest.approx(10.0, abs=1e-9)
    dropped_a, dropped_m = (left, {"right_box": I}, None), (left, {"right_box": I}, None)  # no knife pose and no mount: knife dropped
    assert pg.interval_motion(clearance, dropped_a, dropped_m) == pytest.approx(0.0, abs=1e-9)
    assert half > pg.interval_motion(clearance, dropped_a, dropped_m)
    # D is the left arm's move plus the larger of the right link's move and the knife's: 15 mm of link beats 10 mm of knife
    r0 = (left, {"right_box": I, "Gripper_Base_v1_1": I}, at_x(0.0))
    r1 = (left, {"right_box": at_x(0.015), "Gripper_Base_v1_1": I}, at_x(0.010))
    assert pg.interval_motion(clearance, r0, r1) == pytest.approx(15.0, abs=1e-9)


def test_the_substep_record_states_its_bound_and_its_one_line_limit(monkeypatch):
    monkeypatch.setattr(arm_poses, "arm_link_poses", lambda *a: _two_cubes(*a, left_x=0.0))
    out = pg.check_plan(None, _Cubes(scale=1.8), np.eye(4), _step_rows(0.040, 0.0305), ["A"] * 12 + ["B"] * 12)
    sub = out["substep"]
    assert sub["bound"] == pg.SUBSTEP_BOUND and "(d0 + d1 - delta) / 2" in sub["bound"]
    assert sub["limit"] == pg.SUBSTEP_LIMIT and "\n" not in sub["limit"] and sub["limit"].startswith("delta is the chord")
