# SPDX-License-Identifier: Apache-2.0
"""The guard's static-only and arm-only records, beside the combined least distance (what a static clearance reads without an arm).

A fixed camera (one point set, the same at every step) keeps these short: the static surface and the arm distance are fakes with known values.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import camera_clearance as cc  # noqa: E402
import camera_guard_arms as cga  # noqa: E402

PHASES = ["P"]  # one tick: 12 steps
FIXED = {"wrist": cc.camera_points((0.0, 0.0, 0.03), np.eye(3), 256.0, 224, 224)[None]}  # (1, 10, 3): the same points at every step


class Fixed:
    """A static surface at one distance from every point (exact), with no triangle list: the check reads it as a surface with triangles."""
    names = ["surface"]

    def __init__(self, mm):
        self.mm = mm

    def clearance_m(self, points):
        n = len(np.asarray(points))
        return np.full(n, self.mm / 1000.0), np.array(["surface"] * n, dtype=object)


def _arm(mm, name):
    return lambda s, c, pts: (mm / 1000.0, name)


def test_with_no_arms_the_static_alone_is_the_combined_least_distance():
    out = cc.check_steps(FIXED, PHASES, static=Fixed(15.625))
    assert out["per_camera_static_min_mm"] == out["per_camera_min_mm"] == {"wrist": 15.625}
    assert out["static_argmin"]["clearance_mm"] == out["argmin"]["clearance_mm"] == 15.625
    assert out["static_argmin"]["surface"] == out["argmin"]["surface"] == "surface"
    assert out["static_argmin"]["status"] == cc.WITHIN and out["per_camera_static_status"] == {"wrist": cc.WITHIN}
    assert out["arm_argmin"] is None and out["per_camera_arm_min_mm"] == {"wrist": None}


def test_an_arm_closer_than_the_static_surface_leaves_the_static_record_at_the_static_distance():
    out = cc.check_steps(FIXED, PHASES, static=Fixed(15.625), arm_distance=_arm(3.90625, "knife"))
    assert out["per_camera_min_mm"] == {"wrist": 3.90625}  # the combined least is the arm's
    assert out["argmin"]["clearance_mm"] == 3.90625 and out["argmin"]["surface"] == "knife"
    assert out["per_camera_static_min_mm"] == {"wrist": 15.625}  # the static alone is not the arm's
    assert out["static_argmin"]["clearance_mm"] == 15.625 and out["static_argmin"]["surface"] == "surface"
    assert out["static_argmin"]["point"] is not None  # a static point, not an arm
    assert out["arm_argmin"]["clearance_mm"] == 3.90625 and out["arm_argmin"]["surface"] == "knife" and out["arm_argmin"]["point"] is None
    assert out["per_camera_arm_min_mm"] == {"wrist": 3.90625}


def test_a_static_surface_closer_than_the_arm_leaves_the_arm_record_at_the_arm_distance():
    out = cc.check_steps(FIXED, PHASES, static=Fixed(15.625), arm_distance=_arm(31.25, "arm_left"))
    assert out["per_camera_min_mm"] == {"wrist": 15.625} and out["argmin"]["surface"] == "surface"
    assert out["static_argmin"]["clearance_mm"] == 15.625
    assert out["arm_argmin"]["clearance_mm"] == 31.25 and out["arm_argmin"]["surface"] == "arm_left"


def test_the_combined_least_at_each_point_is_the_static_or_the_arm_least_whichever_is_smaller_over_the_steps():
    def arm_by_step(s, c, pts):  # 1 mm at step 0, rising 1 mm a step, so the arm is nearest at the first step
        return ((s + 1) / 1000.0, "knife")

    out = cc.check_steps(FIXED, PHASES, static=Fixed(15.625), arm_distance=arm_by_step)
    assert out["per_camera_min_mm"]["wrist"] == min(out["per_camera_static_min_mm"]["wrist"], out["arm_argmin"]["clearance_mm"]) == 1.0
    assert out["per_camera_static_min_mm"] == {"wrist": 15.625} and out["arm_argmin"]["step_in_tick"] == 1


def test_a_static_distance_beyond_the_pad_is_beyond_in_the_static_record_and_not_printed():
    out = cc.check_steps(FIXED, PHASES, static=Fixed(80.0))
    assert out["per_camera_static_status"] == {"wrist": cc.BEYOND} and out["per_camera_static_min_mm"] == {"wrist": None}
    assert out["static_argmin"]["clearance_mm"] is None and out["static_argmin"]["status"] == cc.BEYOND
    assert out["min_clearance_mm"] is None and out["min_status"] == cc.BEYOND


def test_with_no_static_surface_the_static_record_says_no_surface_and_the_arm_record_holds_the_distance():
    out = cc.check_steps(FIXED, PHASES, static=None, arm_distance=_arm(23.4375, "knife"))
    assert out["per_camera_static_status"] == {"wrist": cc.NO_SURFACE} and out["static_argmin"]["status"] == cc.NO_SURFACE
    assert out["static_argmin"]["clearance_mm"] is None and out["per_camera_static_min_mm"] == {"wrist": None}
    assert out["arm_argmin"]["clearance_mm"] == 23.4375 and out["per_camera_arm_min_mm"] == {"wrist": 23.4375}


def test_the_static_and_arm_records_are_plain_json_and_reach_the_variant_and_guard_records():
    out = cc.check_steps(FIXED, PHASES, static=Fixed(15.625), arm_distance=_arm(3.90625, "knife"))
    json.dumps(out)
    result = {"name": "top", "check": out, "seconds": {"total": 0.5, "arm_callback": 0.1, "arm_calls": 12}}
    variant = cga.variant_record(result)
    json.dumps(variant)
    for key in ("static_argmin", "per_camera_static_min_mm", "per_camera_static_status", "arm_argmin", "per_camera_arm_min_mm"):
        assert key in variant
    record = cga.guard_record("episode", [result], surfaces=None, mounts={})
    text = json.dumps(record)
    assert json.loads(text)["variants"]["top"]["arm_argmin"]["surface"] == "knife"


# ---------------------------------------------------- a path whose distances change at every step: the records must be the least, not the most
FOCAL, WIDTH, HEIGHT = 256.06095666135235, 224, 224


def _plane():
    """A square of two triangles at z = 0, 1 m wide: every point above it reads its height."""
    return cc.StaticSurfaces({"plane": np.array([[[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
                                                 [[-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]])})


def _path(heights):
    """A camera's points at every step: its eye at the given height above the plane, 0 m in x and y (the near plane 10 mm below the eye)."""
    return np.array([cc.camera_points((0.0, 0.0, z), np.eye(3), FOCAL, WIDTH, HEIGHT) for z in heights])


def test_each_camera_and_the_whole_path_read_their_least_distance_not_the_most_or_the_first_or_the_last():
    # three ticks of 12 steps. wrist_left dips to 25 mm (its near plane at 15 mm) at step 13; wrist_right dips to 28 mm (18 mm) at step 30.
    # Their static maxima are 50 and 40 mm, and the first and last steps read other values, so a record of the wrong end is visible.
    left = [0.060] * 12 + [0.040] + [0.025] + [0.040] * 10 + [0.050] * 12
    right = [0.050] * 30 + [0.028] + [0.050] * 5
    points = {"wrist_left": _path(left), "wrist_right": _path(right)}
    # the arms: the left arm's nearest distance is 9 mm at step 3 (the knife), the right arm's is 25 mm at step 21; each otherwise further
    arm_left = [40.0] * 36
    arm_left[3] = 9.0
    arm_right = [45.0] * 36
    arm_right[21] = 25.0
    arms = {"wrist_left": (arm_left, "knife"), "wrist_right": (arm_right, "arm_right")}
    phases = ["P1", "P2", "P3"]
    out = cc.check_steps(points, phases, static=_plane(), arm_distance=lambda s, cam, pts: (arms[cam][0][s] / 1000.0, arms[cam][1]))

    # what the path itself says, computed from the heights (the eye's distance is its height; the near plane's is 10 mm less)
    static_left = (np.array(left) - 0.01) * 1000.0
    static_right = (np.array(right) - 0.01) * 1000.0
    assert static_left.min() == pytest.approx(15.0) and static_right.min() == pytest.approx(18.0)

    # (a) each camera's static least is that camera's own least over the steps
    assert out["per_camera_static_min_mm"]["wrist_left"] == pytest.approx(static_left.min(), abs=1e-6)
    assert out["per_camera_static_min_mm"]["wrist_right"] == pytest.approx(static_right.min(), abs=1e-6)
    assert abs(out["per_camera_static_min_mm"]["wrist_left"] - static_left.max()) > 20.0  # not its most
    assert out["per_camera_static_status"] == {"wrist_left": cc.WITHIN, "wrist_right": cc.WITHIN}

    # (b) the whole path's static argmin: the nearest camera, step and surface (wrist_left at step 13: tick 1, step 2 of it)
    assert out["static_argmin"]["camera"] == "wrist_left"
    assert (out["static_argmin"]["tick"], out["static_argmin"]["step_in_tick"]) == (1, 2)
    assert out["static_argmin"]["surface"] == "plane"
    assert out["static_argmin"]["clearance_mm"] == pytest.approx(static_left.min(), abs=1e-6)
    assert out["static_argmin"]["status"] == cc.WITHIN

    # (c) each camera's arm least, and the whole arm record: the left arm's 9 mm at step 3 (tick 0, step 4) is the nearest arm distance
    assert out["per_camera_arm_min_mm"] == {"wrist_left": pytest.approx(9.0), "wrist_right": pytest.approx(25.0)}
    assert out["arm_argmin"]["camera"] == "wrist_left" and out["arm_argmin"]["surface"] == "knife"
    assert (out["arm_argmin"]["tick"], out["arm_argmin"]["step_in_tick"]) == (0, 4)
    assert out["arm_argmin"]["clearance_mm"] == pytest.approx(9.0)

    # (d) the combined least is the smaller of the static and the arm distance at each step, over the whole path: a mixed case, where the
    # arm is nearer on the left camera (9 mm at step 3, 15 mm static at step 13) and the static is nearer on the right (18 mm, the arm 25)
    combined_left = np.minimum(static_left, np.array(arm_left))
    combined_right = np.minimum(static_right, np.array(arm_right))
    assert out["per_camera_min_mm"]["wrist_left"] == pytest.approx(combined_left.min(), abs=1e-6)
    assert combined_left.min() == pytest.approx(9.0)
    assert out["per_camera_min_mm"]["wrist_right"] == pytest.approx(combined_right.min(), abs=1e-6)
    assert combined_right.min() == pytest.approx(18.0)
    assert out["min_clearance_mm"] == pytest.approx(min(combined_left.min(), combined_right.min()), abs=1e-6)
    assert out["min_clearance_mm"] == pytest.approx(9.0)
    assert out["argmin"]["camera"] == "wrist_left" and out["argmin"]["surface"] == "knife"
    json.dumps(out)
