# SPDX-License-Identifier: Apache-2.0
"""The two-arm gap per physics step and the shell part of the visual penetration (scripts/elrobot/twoarm/t2_two_arm_gap.py) on CPU, with a fake
exact object (the real one needs the hulls file; the real-data checks are marked). The checks: the arms' link poses from the robot's kinematics,
the unit, the determinism, a one-step error in the input showing at that step only, the left gear being the left arm's, a pair that cannot be
measured counted as NaN, the run's and the plan's arrays being separate data, the shell window in 1-based steps, the knife in the shell part,
and the shell's unmeasured and failed steps.
"""

import sys, os
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import arm_ik as ik  # noqa: E402
import arm_poses  # noqa: E402
import t2_two_arm_gap as TG  # noqa: E402
from arm_ik import BASE_WORLD_M  # noqa: E402
from t2_episode_loop import step_targets  # noqa: E402

TGT = np.array([0.2, -0.3, 0.1, 0.4, -0.2, 0.05, 0.3, 2.0, 0.1, 0.25, -0.15, 0.3, 0.2, -0.1, 0.4, 2.2])
JAW = "Gripper_Jaw_02_v1_1"  # a jaw link: it moves with the gear, unlike the base link


@pytest.fixture(scope="module")
def robot():
    import elrobot_kin as ek
    return ek.Robot()


class FakeExact:
    """The exact object's one method: the distance (m) between the two arms' gripper links, as the FK gives them; it can fail at chosen calls.
    Its parts are None (it names no part)."""

    def __init__(self, fail_at=()):
        self.calls = 0
        self.fail_at = set(fail_at)

    def min_distance(self, left, right, upper_m=None, knife_pose=None):
        i = self.calls
        self.calls += 1
        if i in self.fail_at:
            raise RuntimeError("the flat pair: GJK and the hull fallback both fail")
        return float(np.linalg.norm(left[ik.GRIPPER_LINK][:3, 3] - right[ik.GRIPPER_LINK][:3, 3])), None, None


class JawExact(FakeExact):
    """As FakeExact, but the distance is between the two jaw links, which move with the gripper gear."""

    def min_distance(self, left, right, upper_m=None, knife_pose=None):
        self.calls += 1
        return float(np.linalg.norm(left[JAW][:3, 3] - right[JAW][:3, 3])), "right", "left"


class _Step:
    def __init__(self, q16=None, skipped=False):
        self.q16 = q16
        self.skipped = skipped


def _steps():
    return step_targets(np.zeros(16), TGT, 12)


def test_the_gap_is_the_exact_distance_in_mm_at_each_step(robot):
    steps = _steps()
    gap, failed, first = TG.two_arm_gap_steps(FakeExact(), robot, steps)
    assert failed == 0 and first is None and gap.shape == (12,)
    for s in range(12):
        left = arm_poses.arm_link_poses(robot, steps[s, 0:7], steps[s, 7], BASE_WORLD_M["left"])
        right = arm_poses.arm_link_poses(robot, steps[s, 8:15], steps[s, 15], BASE_WORLD_M["right"])
        assert gap[s] == pytest.approx(1000.0 * np.linalg.norm(left[ik.GRIPPER_LINK][:3, 3] - right[ik.GRIPPER_LINK][:3, 3]), abs=1e-9)


def test_the_same_steps_give_the_same_gaps(robot):
    a, _, _ = TG.two_arm_gap_steps(FakeExact(), robot, _steps())
    b, _, _ = TG.two_arm_gap_steps(FakeExact(), robot, _steps())
    assert np.array_equal(a, b)


def test_a_one_step_error_in_the_input_shows_at_that_step_only(robot):
    steps = _steps()
    base, _, _ = TG.two_arm_gap_steps(FakeExact(), robot, steps)
    moved = steps.copy()
    moved[5, 0] += 1e-3  # step 6 (index 5): the left arm's first joint, a milliradian off
    gap, _, _ = TG.two_arm_gap_steps(FakeExact(), robot, moved)
    others = [i for i in range(12) if i != 5]
    assert np.array_equal(gap[others], base[others])  # the other steps do not move
    assert gap[5] != base[5]  # the step that was moved does


def test_the_left_gear_is_the_left_arms_and_moves_the_gap(robot):
    """The left arm takes row[7] and the right arm row[15]. With the jaw links as the measure, a swap of the two gears moves the gap, so a
    left arm given the right gear is caught."""
    q_left = np.array([0.2, -0.3, 0.1, 0.4, -0.2, 0.05, 0.3])
    q_right = np.array([0.1, 0.25, -0.15, 0.3, 0.2, -0.1, 0.4])
    row = np.concatenate([q_left, [0.0], q_right, [2.2]])  # left gear 0.0, right gear 2.2
    gap, _, _ = TG.two_arm_gap_steps(JawExact(), robot, row[None, :])
    lp = arm_poses.arm_link_poses(robot, q_left, 0.0, BASE_WORLD_M["left"])
    rp = arm_poses.arm_link_poses(robot, q_right, 2.2, BASE_WORLD_M["right"])
    assert gap[0] == pytest.approx(1000.0 * np.linalg.norm(lp[JAW][:3, 3] - rp[JAW][:3, 3]), abs=1e-9)
    swapped = row.copy()
    swapped[7] = 2.2  # the left gear changed: the gap must change with it
    gap2, _, _ = TG.two_arm_gap_steps(JawExact(), robot, swapped[None, :])
    assert gap2[0] != gap[0]


def test_a_pair_that_cannot_be_measured_is_nan_and_counted(robot):
    gap, failed, first = TG.two_arm_gap_steps(FakeExact(fail_at={2}), robot, _steps())
    assert np.isnan(gap[2]) and np.isfinite(np.delete(gap, 2)).all()
    assert failed == 1 and first.startswith("RuntimeError")


def test_the_steps_must_be_sixteen_wide(robot):
    with pytest.raises(ValueError, match="16"):
        TG.two_arm_gap_steps(FakeExact(), robot, np.zeros((3, 15)))


# ---- the run's measured gap from the steps' joints, and run_gap's two arrays

def test_the_measured_gap_is_counted_from_each_step_s_joints(robot):
    steps = _steps()
    via_steps = TG.measured_gap_of([_Step(q16=row) for row in steps], FakeExact(), robot)[0]
    direct = TG.two_arm_gap_steps(FakeExact(), robot, steps)[0]
    assert np.array_equal(via_steps, direct)  # the same function, the same joints


def test_a_step_without_joints_or_a_skipped_one_refuses_the_measured_gap(robot):
    with pytest.raises(ValueError, match="physics step 2"):
        TG.measured_gap_of([_Step(q16=np.zeros(16)), _Step(q16=None)], FakeExact(), robot)
    with pytest.raises(ValueError):
        TG.measured_gap_of([_Step(q16=np.zeros(16), skipped=True)], FakeExact(), robot)


def test_run_gap_gives_the_measured_and_the_planned_arrays_and_they_are_separate_data(robot):
    rows = np.array([np.zeros(16), TGT, TGT * 0.5])  # three ticks: S0, R3b, L5
    names = ["S0", "R3b", "L5"]
    steps = [_Step(q16=row) for row in TG.planned_steps16(rows)]  # the run's joints are the plan's, step by step
    out = TG.run_gap(steps, rows, names, robot, np.eye(4), exact=FakeExact())
    assert set(out) == {"measured_mm", "planned_mm", "steps_failed", "planned_steps_failed", "first_error"}  # no summary: the record makes it
    assert out["measured_mm"].shape == (36,) and out["planned_mm"].shape == (36,)
    assert np.array_equal(out["measured_mm"], out["planned_mm"])  # the same joints give the same gap
    assert out["steps_failed"] == 0 and out["planned_steps_failed"] == 0 and out["first_error"] is None
    # a run whose joints differ from the plan's is measured on its own joints: the two arrays are not the same data
    off = [_Step(q16=row + (np.arange(16) == 3) * 0.02) for row in TG.planned_steps16(rows)]
    out2 = TG.run_gap(off, rows, names, robot, np.eye(4), exact=FakeExact())
    assert not np.array_equal(out2["measured_mm"], out2["planned_mm"])
    assert np.array_equal(out2["planned_mm"], out["planned_mm"])  # the plan does not change with the run


def test_run_gap_names_its_first_failure_from_either_array(robot):
    rows = np.array([np.zeros(16), TGT])
    steps = [_Step(q16=row) for row in TG.planned_steps16(rows)]
    out = TG.run_gap(steps, rows, ["S0", "R3b"], robot, np.eye(4), exact=FakeExact(fail_at={4}))
    assert out["steps_failed"] == 1 and out["planned_steps_failed"] == 0 and out["first_error"].startswith("RuntimeError")


# ---- the plan's gap against the reference file (the real hulls, corner 64's top variant at 30 mm/s): slow (~20 s), so one corner

def test_the_planned_gap_at_30_mm_per_s_matches_the_reference_file_per_phase():
    import json
    import t2_layout as L
    from exact_clearance import ExactClearance
    REF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/checks/two_arm_both.json'
))
    hulls = TWOARM / "collider_hulls.npz"
    if not (REF.exists() and hulls.exists() and Path(L.PLAN_BOTH).exists()):
        pytest.skip("the reference file, the hulls or the plan is not on this machine")
    import elrobot_kin as ek
    import t2_knife_path as K
    rows, names = L.load_plan_rows(64, "top")
    ref = [r for r in json.loads(REF.read_text())["rows"] if r["variant"] == "top"][64]
    assert ref["ticks"] == len(names) == 158
    exact = ExactClearance(hulls, T_G_knife=K.load_t_knife(), shape="union")
    # The reference's minima are over 15 samples a tick (between_ticks), so the check uses those samples; the run's planned gap is per
    # physics step (12), which agrees at R2, R3, R4 and L5 and is higher at R3b (15.5619 against 15.5610) by the sampling alone.
    gap, failed, _first = TG.two_arm_gap_steps(exact, ek.Robot(), TG.planned_steps16(rows, per_tick=15))
    assert failed == 0 and np.isfinite(gap).all()
    names15 = [n for n in names for _ in range(15)]
    for phase in ("R2", "R3", "R3b", "R4", "L5"):  # the reference has these phases' minima (3 decimals)
        ours = min(gap[i] for i in range(len(gap)) if names15[i] == phase)
        assert abs(ours - ref["phases"][phase]["merged_mm"]) <= 5e-4 + 1e-9, (phase, ours, ref["phases"][phase]["merged_mm"])


def test_the_12_and_15_sample_planned_difference_is_pinned_to_its_measured_values():
    """The 12-sample (physics step) and 15-sample (reference) planned minima differ per phase.

    The 5 um line (set by the code lead before the measurement) holds for R3b (0.90 um) and fails for P4 (7.75 um, a 60.8 mm phase, so the
    judgement does not turn on it); the line stays where it was, and the result is recorded as it is.
    This test pins the measured values as a regression: 2026-11-15 measurement on corner 64, top, 30 mm/s, not the judgement bar. If the
    difference moves, the sampling or the path changed; check which before re-pinning. The 0.05 um tolerance was chosen after seeing the
    result.
    """
    import t2_layout as L
    from exact_clearance import ExactClearance
    hulls = TWOARM / "collider_hulls.npz"
    if not (hulls.exists() and Path(L.PLAN_BOTH).exists()):
        pytest.skip("the hulls or the plan is not on this machine")
    import elrobot_kin as ek
    import t2_knife_path as K
    rows, names = L.load_plan_rows(64, "top")
    exact = ExactClearance(hulls, T_G_knife=K.load_t_knife(), shape="union")
    robot = ek.Robot()
    g12, _f12, _ = TG.planned_gap_mm(exact, robot, rows)
    g15, _f15, _ = TG.two_arm_gap_steps(exact, robot, TG.planned_steps16(rows, per_tick=15))
    n12 = [n for n in names for _ in range(12)]
    n15 = [n for n in names for _ in range(15)]
    expected_mm = {"P4": 0.00775, "R3b": 0.00090}  # the measured differences (mm); every other phase: 0
    for phase in sorted(set(names)):
        m12 = min(g12[i] for i in range(len(g12)) if n12[i] == phase)
        m15 = min(g15[i] for i in range(len(g15)) if n15[i] == phase)
        assert abs((m12 - m15) - expected_mm.get(phase, 0.0)) <= 5e-5, (phase, m12 - m15)  # 0.05 um


# ---- the shell part (shell_penetration): the arrays of the record, the window in 1-based steps, the knife in the shell

def _shell_run():
    """Steps of a run with ticks S0, P2s, P2b, R3b, 12 steps each, the joints of the rows; names per tick."""
    names = ["S0", "P2s", "P2b", "R3b"]
    rows = np.array([np.zeros(16), TGT * 0.2, TGT * 0.4, TGT * 0.6])
    steps = [_Step(q16=row) for row in TG.planned_steps16(rows)]
    return steps, rows, names


def test_the_shell_arrays_and_the_window_in_1_based_steps(robot):
    steps, rows, names = _shell_run()
    out = TG.shell_penetration(steps, rows, names, robot, np.eye(4), exact=FakeExact())
    assert out["visual_window"] == (2 * 12 + 1, 48)  # from the first P2b step (25) to the last (48), both inclusive
    shell = np.asarray(out["vis_shell_min_step_mm"])
    assert shell.shape == (48,) and np.isnan(shell[:24]).all() and np.isfinite(shell[24:]).all()
    assert out["vis_part_step"][:24] == [""] * 24 and all(p == "None vs None" for p in out["vis_part_step"][24:])  # FakeExact names no part
    planned = np.asarray(out["planned_shell_step_mm"])
    assert planned.shape == (48,) and np.isnan(planned[:24]).all() and np.isfinite(planned[24:]).all()


def test_no_p2b_tick_means_no_window(robot):
    steps, rows, names = _shell_run()
    out = TG.shell_penetration(steps, rows, ["S0", "P2s", "P2s", "R3b"], robot, np.eye(4), exact=FakeExact())
    assert out["visual_window"] is None and out["planned_shell_step_mm"] is None
    assert np.isnan(np.asarray(out["vis_shell_min_step_mm"])).all()


def test_a_skipped_step_in_the_window_is_nan(robot):
    steps, rows, names = _shell_run()
    steps[30] = _Step(q16=None, skipped=True)  # a window step the coupler skipped
    out = TG.shell_penetration(steps, rows, names, robot, np.eye(4), exact=FakeExact())
    shell = np.asarray(out["vis_shell_min_step_mm"])
    assert np.isnan(shell[30]) and np.isfinite(shell[31]) and out["vis_part_step"][30] == ""


def test_a_failed_pair_in_the_window_is_nan_and_its_part_empty(robot):
    steps, rows, names = _shell_run()
    out = TG.shell_penetration(steps, rows, names, robot, np.eye(4), exact=FakeExact(fail_at={5}))  # the 6th pair: inside the window
    shell = np.asarray(out["vis_shell_min_step_mm"])
    assert np.isnan(shell[24 + 5]) and out["vis_part_step"][24 + 5] == ""


def test_the_knife_is_in_the_shell_part_at_the_blade_step(robot):
    """The shell part includes the knife: the nearest pair of the plan's tick 87 (the R2 minimum, knife blade against a left jaw) names a knife
    part on the right side. Real stl shells; slow-ish (a few seconds) and skipped when the hulls or the plan are missing."""
    from exact_clearance import ExactClearance
    import t2_knife_path as K
    import t2_layout as L
    hulls = TWOARM / "collider_hulls.npz"
    if not (hulls.exists() and Path(L.PLAN_BOTH).exists()):
        pytest.skip("the hulls or the plan is not on this machine")
    import elrobot_kin as ek
    rows, names = L.load_plan_rows(64, "top")
    exact = ExactClearance(hulls, T_G_knife=K.load_t_knife(), shape="stl")
    steps16 = TG.planned_steps16(rows)[87 * 12:88 * 12]
    gaps_m, parts, _f, _first = TG.pair_parts_of(exact, ek.Robot(), steps16)
    k = int(np.nanargmin(gaps_m))
    assert parts[k] is not None and "knife" in parts[k][0]  # the right side's part at the least distance is a knife part


def test_a_run_that_ends_before_its_first_p2b_step_has_no_window(robot):
    steps, rows, names = _shell_run()
    short = steps[:24]  # ticks S0 and P2s only: the run ends one step before the P2b tick's first step (25)
    out = TG.shell_penetration(short, rows, names, robot, np.eye(4), exact=FakeExact())
    assert out["visual_window"] is None
    assert len(out["vis_shell_min_step_mm"]) == 24 and np.isnan(np.asarray(out["vis_shell_min_step_mm"])).all()


def test_a_run_that_touches_p2b_on_exactly_one_step_has_a_one_step_window(robot):
    steps, rows, names = _shell_run()
    one = steps[:25]  # the first P2b step is the run's last: the window is that one step, both ends inclusive
    out = TG.shell_penetration(one, rows, names, robot, np.eye(4), exact=FakeExact())
    assert out["visual_window"] == (25, 25)
    shell = np.asarray(out["vis_shell_min_step_mm"])
    assert np.isnan(shell[:24]).all() and np.isfinite(shell[24])


# ---- the units and the part-name order of the shell (the gaps the exact object gives are in metres; the record's are in mm)

class KnownExact(FakeExact):
    """An exact object whose every pair is 12.5 mm (0.0125 m), named as a knife blade on the right and a jaw on the left."""

    def min_distance(self, left, right, upper_m=None, knife_pose=None):
        self.calls += 1
        return 0.0125, "knife_blade", "Gripper_Jaw_02_v1_1"


def test_the_shell_values_are_in_mm_of_the_metres_the_exact_object_gives(robot):
    steps, rows, names = _shell_run()
    out = TG.shell_penetration(steps, rows, names, robot, np.eye(4), exact=KnownExact())
    shell = np.asarray(out["vis_shell_min_step_mm"])
    assert np.allclose(shell[24:], 12.5, rtol=0.0, atol=1e-9) and np.isnan(shell[:24]).all()
    planned = np.asarray(out["planned_shell_step_mm"])
    assert np.allclose(planned[24:], 12.5, rtol=0.0, atol=1e-9)  # the plan's values carry the same unit


def test_the_shell_part_names_are_the_right_side_first_then_the_left(robot):
    steps, rows, names = _shell_run()
    out = TG.shell_penetration(steps, rows, names, robot, np.eye(4), exact=KnownExact())
    assert out["vis_part_step"][24] == "knife_blade vs Gripper_Jaw_02_v1_1"  # the right part, then the left part
    assert out["vis_part_step"][:24] == [""] * 24


def test_the_real_blade_pair_names_a_knife_part_on_the_right_and_a_link_on_the_left():
    """At the R2 blade step (tick 87, real stl shells): the pair that gives the least distance is the knife's part on the right, and a link of the arm
    on the left. Checked on the pair's names, in that order."""
    from exact_clearance import ExactClearance
    import t2_knife_path as K
    import t2_layout as L
    hulls = TWOARM / "collider_hulls.npz"
    if not (hulls.exists() and Path(L.PLAN_BOTH).exists()):
        pytest.skip("the hulls or the plan is not on this machine")
    import elrobot_kin as ek
    rows, names = L.load_plan_rows(64, "top")
    exact = ExactClearance(hulls, T_G_knife=K.load_t_knife(), shape="stl")
    gaps_m, parts, _f, _first = TG.pair_parts_of(exact, ek.Robot(), TG.planned_steps16(rows)[87 * 12:88 * 12])
    k = int(np.nanargmin(gaps_m))
    right, left = parts[k]
    assert right in exact.knife and left in exact.links  # the knife's part is on the right; the left is an arm link
