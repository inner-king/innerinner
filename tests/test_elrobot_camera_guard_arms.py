# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the camera guard's arm side (scripts/elrobot/twoarm/camera_guard_arms.py; coder 2, 2026-11-14; the brief's B5 and B6).

The rules the runner's pre-start guard depends on, on synthetic cubes and on the real collider hulls: each camera leaves out only its own mount
body; the callback names the knife's blade when a left camera is within 15.8 mm of it at the R2 or L5 tick, and passes at 25 mm; the callback
counts its calls and its time; a variant's check pairs each wrist camera with the other arm; the wrist camera's points follow its Gripper_Base and
its mount; the guard's record is JSON; and the two diagnostic variables are refused the way the brief says."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import camera_clearance as cc  # noqa: E402
import camera_guard_arms as cga  # noqa: E402
from exact_clearance import ExactClearance, write_hulls  # noqa: E402

HULLS = TWOARM / "collider_hulls.npz"
IMG = 224
FOCAL = 250.0  # pixels; the rules do not depend on the focal length, only the points do
PHASES = ["S0", "L1", "L2", "L3", "L4", "R1", "R2", "R3", "R3b", "R4", "L5a", "L5b"]  # the runner's phase names, one tick each


def _T(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def _cube(half):
    return np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])


def _write_cubes(path, names, half=0.01):
    """A hulls file with one cube of the given half-width per name, each centred on its part's origin (union sets only)."""
    empty = np.zeros((0, 3))
    write_hulls(path, {n: {"usd": empty, "stl": empty, "union": _cube(half)} for n in names}, {"synthetic": f"cubes of half {half} m"})
    return path


@pytest.fixture(scope="module")
def real_clearance():
    if not HULLS.exists():
        pytest.skip("the collider hulls are not on this machine")
    return ExactClearance(str(HULLS), T_G_knife=None)


# --- B6: the two diagnostic variables ---------------------------------------------------------------------------------------

def test_with_no_variable_set_the_run_is_a_data_run_and_no_mounts_file_is_read():
    assert cga.guard_settings({}) == {"guard_only": False, "guard_only_value": "", "wrist_mounts_json": None}


def test_a_non_empty_camera_guard_only_turns_the_guard_only_run_on_and_a_blank_one_does_not():
    on = cga.guard_settings({"CAMERA_GUARD_ONLY": "1"})
    assert on["guard_only"] is True and on["guard_only_value"] == "1"
    assert cga.guard_settings({"CAMERA_GUARD_ONLY": "   "})["guard_only"] is False


def test_a_mounts_file_is_refused_without_camera_guard_only_and_accepted_with_it():
    with pytest.raises(ValueError) as err:
        cga.guard_settings({"WRIST_MOUNTS_JSON": "mounts.json"})
    assert str(err.value).startswith("refused:") and "CAMERA_GUARD_ONLY" in str(err.value)
    assert cga.guard_settings({"CAMERA_GUARD_ONLY": "1", "WRIST_MOUNTS_JSON": " mounts.json "})["wrist_mounts_json"] == "mounts.json"
    assert cga.guard_settings({"CAMERA_GUARD_ONLY": "1", "WRIST_MOUNTS_JSON": ""})["wrist_mounts_json"] is None


# --- B5: each camera leaves out only its own mount body ----------------------------------------------------------------------

NAMES = ["Gripper_Base_v1_1", "Joint_06_v1_1", "wrist_left_mount", "wrist_right_mount"]


def test_a_camera_is_measured_without_its_own_mount_body_and_with_every_other_part():
    own = {cga.WRIST_LEFT: ("wrist_left_mount",), cga.WRIST_RIGHT: ("wrist_right_mount",)}
    left = cga.measured_parts(cga.WRIST_LEFT, NAMES, own)
    right = cga.measured_parts(cga.WRIST_RIGHT, NAMES, own)
    assert "wrist_left_mount" not in left and "wrist_right_mount" in left  # the other camera's body stays in
    assert "wrist_right_mount" not in right and "wrist_left_mount" in right
    assert "Gripper_Base_v1_1" in left and "Gripper_Base_v1_1" in right  # the parent link keeps the rule


def test_an_empty_own_list_measures_every_part_and_that_is_what_ships():
    assert cga.OWN_MOUNT_PARTS == {cga.WRIST_LEFT: (), cga.WRIST_RIGHT: ()}  # nothing is named until research 1 names the bodies
    assert cga.measured_parts(cga.WRIST_LEFT, NAMES) == NAMES
    assert cga.measured_parts(cga.WRIST_RIGHT, NAMES, {cga.WRIST_LEFT: (), cga.WRIST_RIGHT: ()}) == NAMES
    assert cga.measured_parts(cga.FRONT, NAMES, {cga.WRIST_LEFT: ("wrist_left_mount",)}) == NAMES  # the front camera has none


def test_the_callback_leaves_out_only_its_own_mount_body(tmp_path):
    clearance = ExactClearance(str(_write_cubes(tmp_path / "hulls.npz", ["wrist_left_mount", "Joint_06_v1_1"])))
    poses = [({"wrist_left_mount": _T(0.30)}, {}, None)]  # the left arm's mount body: a 2 cm cube, its face at x = 0.31 m
    eye = np.tile([0.32, 0.0, 0.0], (10, 1))  # 1 cm off that face
    arms = cga.ArmClearance(clearance, poses, own={cga.WRIST_LEFT: ("wrist_left_mount",), cga.WRIST_RIGHT: ()})
    assert arms(0, cga.WRIST_LEFT, eye) is None  # its own body: not measured for it
    d, label = arms(0, cga.WRIST_RIGHT, eye)  # the other camera measures the same body
    assert label == "left:wrist_left_mount" and d == pytest.approx(0.01, abs=1e-9)


# --- B5: the knife blade is named at the R2 or L5 tick, against the real hulls ------------------------------------------------

def _blade_eye(clearance, gap_m):
    """The point gap_m in +x from the blade's largest-x vertex, with the knife at the identity pose (the synthetic knife placement)."""
    blade = clearance.knife["knife_blade"].points
    return blade[int(np.argmax(blade[:, 0]))] + np.array([gap_m, 0.0, 0.0])


def _knife_run(clearance, close_tick, gap_m):
    """Left-camera points and per-step poses. The camera stays where it is, gap_m from the blade, so its eye does not move between steps (a
    moving eye would read as step_too_large before any clearance is looked at). Only the knife moves: at close_tick it is at the identity, at
    every other step it is 2 m away. The arms are empty, so only the right knife is placed."""
    eye = _blade_eye(clearance, gap_m)
    steps = len(PHASES) * 12
    pts = np.tile(cc.camera_points(eye, np.eye(3), FOCAL, IMG, IMG), (steps, 1, 1))
    poses = [({}, {}, np.eye(4) if s // 12 == close_tick else _T(0.0, 2.0, 0.0)) for s in range(steps)]
    return pts, poses


@pytest.mark.parametrize("phase, tick", [("R2", 6), ("L5a", 10)])
def test_a_left_camera_within_15_8_mm_of_the_knife_blade_is_refused_naming_the_blade_at_that_tick(real_clearance, phase, tick):
    pts, poses = _knife_run(real_clearance, tick, gap_m=0.0158)
    check = cc.check_steps({cga.WRIST_LEFT: pts}, PHASES, static=None, arm_distance=cga.ArmClearance(real_clearance, poses))
    assert check["ok"] is False and check["reason"] == "clearance"
    bad = check["first_bad"]
    assert bad["camera"] == cga.WRIST_LEFT and bad["phase"] == phase and bad["step_in_tick"] == 1
    assert bad["surface"] == "right:knife_blade"
    assert bad["clearance_mm"] <= 15.8 + 1e-6


def test_at_25_mm_the_same_knife_passes_with_the_clearance_it_has(real_clearance):
    pts, poses = _knife_run(real_clearance, 6, gap_m=0.025)
    check = cc.check_steps({cga.WRIST_LEFT: pts}, PHASES, static=None, arm_distance=cga.ArmClearance(real_clearance, poses))
    assert check["ok"] is True and check["first_bad"] is None
    assert check["min_clearance_mm"] >= cc.CAMERA_CLEARANCE_MM


# --- B5: the callback counts its calls and its time -------------------------------------------------------------------------

def test_the_callback_counts_its_calls_and_the_clock_it_used(tmp_path):
    clearance = ExactClearance(str(_write_cubes(tmp_path / "hulls.npz", ["Joint_06_v1_1"])))
    ticks = iter(range(10_000))  # each call reads the clock twice, so each call takes one second on this clock
    poses = [({}, {}, np.eye(4))] * 5
    arms = cga.ArmClearance(clearance, poses, clock=lambda: float(next(ticks)))
    far = np.tile([1.0, 1.0, 1.0], (10, 1))
    assert all(arms(s, cga.FRONT, far) is None for s in range(5))
    assert arms.calls == 5 and arms.seconds == pytest.approx(5.0)


# --- B5: one variant's check pairs each wrist camera with the other arm ------------------------------------------------------

def _pair_run(tmp_path, right_x, name="top"):
    """Two arms, each with one cube at its Gripper_Base (the left at x = -0.5 m, the right at right_x), 2 ticks of 12 steps, the cameras 0.1 m in
    front of their Gripper_Base (the mount t = (0.1, 0, 0), the identity rotation). The variant is called name."""
    clearance = ExactClearance(str(_write_cubes(tmp_path / "pair.npz", [cga.GRIPPER_BASE])))
    mount = {"t_G_cam": np.array([0.1, 0.0, 0.0]), "R_G_cam": np.eye(3)}
    arm_poses = [({cga.GRIPPER_BASE: _T(-0.5, 0.0, 0.3)}, {cga.GRIPPER_BASE: _T(right_x, 0.0, 0.3)}, _T(0.0, 5.0, 0.0))] * 24
    kwargs = dict(front=(np.array([0.0, -1.0, 0.3]), np.eye(3), FOCAL), mounts={cga.WRIST_LEFT: mount, cga.WRIST_RIGHT: mount},
                  wrist_focal_px={cga.WRIST_LEFT: FOCAL, cga.WRIST_RIGHT: FOCAL}, phases=["S0", "L1"], static=None, clearance=clearance,
                  width=IMG, height=IMG)
    return cga.check_variant(name, arm_poses, **kwargs)


def test_a_variant_that_keeps_its_clearance_passes_and_counts_three_cameras_at_each_step(tmp_path):
    result = _pair_run(tmp_path, right_x=0.5)
    check = result["check"]
    assert check["ok"] is True and check["reason"] is None and check["steps"] == 24
    assert result["seconds"]["arm_calls"] == 3 * 24  # the front camera and both wrist cameras, at every step
    assert set(result["seconds"]) == {"total", "arm_callback", "arm_calls"}


def test_a_wrist_camera_within_20_mm_of_the_other_arm_is_refused_with_that_arm_named(tmp_path):
    # the right eye at x = -0.475 m: 15 mm from the left cube's face at x = -0.49 m, so the right camera fails against the left arm
    result = _pair_run(tmp_path, right_x=-0.575)
    check = result["check"]
    assert check["ok"] is False and check["reason"] == "clearance"
    assert check["first_bad"]["camera"] == cga.WRIST_RIGHT and check["first_bad"]["surface"] == "left:Gripper_Base_v1_1"
    assert check["first_bad"]["phase"] == "S0" and check["first_bad"]["clearance_mm"] < cc.CAMERA_CLEARANCE_MM


def test_the_steps_must_match_the_ticks(tmp_path):
    clearance = ExactClearance(str(_write_cubes(tmp_path / "bad.npz", [cga.GRIPPER_BASE])))
    mount = {"t_G_cam": np.array([0.1, 0.0, 0.0]), "R_G_cam": np.eye(3)}
    poses = [({cga.GRIPPER_BASE: _T()}, {cga.GRIPPER_BASE: _T()}, np.eye(4))] * 23  # two ticks of 12 steps need 24
    with pytest.raises(ValueError, match="physics steps for 2 ticks"):
        cga.check_variant("top", poses, front=(np.zeros(3), np.eye(3), FOCAL), mounts={cga.WRIST_LEFT: mount, cga.WRIST_RIGHT: mount},
                          wrist_focal_px={cga.WRIST_LEFT: FOCAL, cga.WRIST_RIGHT: FOCAL}, phases=["S0", "L1"], static=None,
                          clearance=clearance, width=IMG, height=IMG)


# --- B5: the wrist camera's points follow its Gripper_Base and its fixed mount --------------------------------------------------

def test_the_wrist_points_follow_the_gripper_base_and_the_fixed_mount():
    rng = np.random.default_rng(3)
    G = _T(*(rng.normal(size=3) * 0.1))
    G[:3, :3] = Rot.from_rotvec(rng.normal(size=3)).as_matrix()
    R_gc = Rot.from_rotvec([0.2, -0.4, 0.1]).as_matrix()
    t = np.array([0.05, 0.1, -0.09])
    pts = cga.wrist_points([{cga.GRIPPER_BASE: G}], {"t_G_cam": t, "R_G_cam": R_gc}, FOCAL, IMG, IMG)
    eye = G[:3, 3] + G[:3, :3] @ t
    assert pts.shape == (1, 10, 3) and np.allclose(pts[0, 0], eye)  # row 0 is the eye
    z_axis = (G[:3, :3] @ R_gc)[:, 2]
    assert np.allclose(pts[0, 5], eye - cc.NEAR_CLIP_M * z_axis)  # row 5 is the centre of the near plane


def test_each_wrist_camera_is_built_from_its_own_arm_and_its_own_mount(tmp_path, monkeypatch):
    # the points check_variant hands to check_steps: the left camera from the left arm's Gripper_Base and the left mount, the right camera from the
    # right arm's and the right mount. Every arm and every mount differs here, so giving a camera the other side's pose or mount changes its points
    seen = {}
    real_check_steps = cc.check_steps

    def record_points(points_by_camera, phases, **kwargs):
        seen.update({camera: np.asarray(points) for camera, points in points_by_camera.items()})
        return real_check_steps(points_by_camera, phases, **kwargs)

    monkeypatch.setattr(cc, "check_steps", record_points)
    G_left, G_right = _T(-0.5, 0.0, 0.3), _T(0.5, 0.1, 0.3)
    G_left[:3, :3] = Rot.from_rotvec([0.2, -0.1, 0.5]).as_matrix()
    G_right[:3, :3] = Rot.from_rotvec([-0.3, 0.2, 0.1]).as_matrix()
    mount_left = {"t_G_cam": np.array([0.10, 0.0, 0.0]), "R_G_cam": Rot.from_rotvec([0.0, 0.3, 0.0]).as_matrix()}
    mount_right = {"t_G_cam": np.array([0.0, 0.12, 0.0]), "R_G_cam": Rot.from_rotvec([0.4, 0.0, 0.0]).as_matrix()}
    clearance = ExactClearance(str(_write_cubes(tmp_path / "wiring.npz", [cga.GRIPPER_BASE])))
    arm_poses = [({cga.GRIPPER_BASE: G_left}, {cga.GRIPPER_BASE: G_right}, _T(0.0, 5.0, 0.0))] * 24
    cga.check_variant("top", arm_poses, front=(np.array([0.0, -1.0, 0.3]), np.eye(3), FOCAL),
                      mounts={cga.WRIST_LEFT: mount_left, cga.WRIST_RIGHT: mount_right},
                      wrist_focal_px={cga.WRIST_LEFT: FOCAL, cga.WRIST_RIGHT: FOCAL}, phases=["S0", "L1"], static=None,
                      clearance=clearance, width=IMG, height=IMG)
    for camera, G, mount in ((cga.WRIST_LEFT, G_left, mount_left), (cga.WRIST_RIGHT, G_right, mount_right)):
        eye = G[:3, 3] + G[:3, :3] @ mount["t_G_cam"]
        expected = cc.camera_points(eye, G[:3, :3] @ mount["R_G_cam"], FOCAL, IMG, IMG)  # the rotation is the Gripper_Base's times R_G_cam
        assert np.allclose(seen[camera], expected[None], atol=1e-12), camera


# --- the record: plain JSON, and the refusal names its variant --------------------------------------------------------------

def test_the_record_is_plain_json_and_the_refusal_names_the_variant_camera_and_surface(tmp_path):
    result = _pair_run(tmp_path, right_x=-0.575)
    detail = cga.refusal_detail(result)
    assert detail["variant"] == "top" and detail["reason"] == "clearance" and detail["camera"] == cga.WRIST_RIGHT
    mount = {"t_G_cam": np.array([0.1, 0.0, 0.0]), "R_G_cam": np.eye(3)}
    mounts = cga.mount_record(mount, mount, source="mounts.json", sha256="0" * 64, file_override=True)
    record = cga.guard_record("s0", [result], surfaces={"read": [], "skipped": []}, mounts=mounts, guard_only="1")
    text = json.dumps(record)  # raises when a value is not plain JSON
    assert record["ok"] is False and record["variants"]["top"]["reason"] == "clearance" and record["guard_only"] == "1"
    assert record["seconds"]["arm_calls"] == 72 and json.loads(text)["mounts"]["file_override"] is True
    assert record["own_mount_parts"] == {cga.WRIST_LEFT: [], cga.WRIST_RIGHT: []}


def test_the_refusal_names_the_variant_it_came_from_and_not_a_fixed_one(tmp_path):
    # a variant called bound must be named bound: a refusal_detail that wrote "top" whatever the variant would pass the other tests here
    result = _pair_run(tmp_path, right_x=-0.575, name="bound")
    assert result["name"] == "bound" and result["check"]["ok"] is False
    detail = cga.refusal_detail(result)
    assert detail["variant"] == "bound" and detail["reason"] == "clearance"
    assert detail["camera"] == cga.WRIST_RIGHT and detail["surface"] == "left:Gripper_Base_v1_1"


def test_a_guard_that_raised_is_not_ok_even_with_passing_variants(tmp_path):
    result = _pair_run(tmp_path, right_x=0.5)
    mount = {"t_G_cam": np.array([0.1, 0.0, 0.0]), "R_G_cam": np.eye(3)}
    record = cga.guard_record("s0", [result], surfaces=None, mounts=cga.mount_record(mount, mount, "c", "0", False),
                              error="RuntimeError: the surfaces are not there")
    assert record["ok"] is False and record["error"].startswith("RuntimeError") and record["surfaces"] is None
    assert cga.guard_record("s0", [], surfaces=None, mounts={}, error=None)["ok"] is False  # no variant ran: not a pass
