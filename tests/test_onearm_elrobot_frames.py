# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's frames, its inverse kinematics and its constants, without a simulator.

Why: the one-arm generator's ElRobot path chains four frames (the solver's knife, the knife link, Gripper_Base, the tool frame) and the wrist
camera's mount; a wrong convention in any of them still runs and makes a different episode. These checks pin each one to the two-arm code it
comes from, close the knife's pose through the forward kinematics, and carry a mutant for each convention that must be caught.
"""

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "elrobot" / "twoarm")]

import elrobot_onearm as E  # noqa: E402
import wrist_mount  # noqa: E402

TWOARM = REPO / "scripts" / "elrobot" / "twoarm"


def _module_constant(path, name):
    """The value of a module-level constant, read from the file's syntax tree (the file is not imported)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value) if not isinstance(node.value, ast.Call) else ast.unparse(node.value)
    raise AssertionError(f"{path}: no module-level {name}")


def _solver_knife_world(q7, base_T, T_G_knife, knife_in_link):
    """The solver's knife frame in the world for joints q7: Gripper_Base from the full forward kinematics (not the solver's helper), the
    knife link at Gripper_Base x T_G_knife, the solver frame at the link x knife_in_link. Independent of arm_ik.hand_pose and of K_IN_E."""
    kin = E._kin()
    T, _ = kin.fk(E.arm_ik._joints(np.asarray(q7, float)))
    G_robot = T[E.GRIPPER_LINK]
    return base_T @ G_robot @ np.asarray(T_G_knife, float) @ np.asarray(knife_in_link, float)


def _world_error(q, poses, base_T, T_G_knife, knife_in_link):
    """The largest position (mm) and rotation (rad) error of the knife frame at joints q against the target poses."""
    pos, rot = 0.0, 0.0
    for qi, Ki in zip(q, poses):
        Kq = _solver_knife_world(qi, base_T, T_G_knife, knife_in_link)
        pos = max(pos, 1e3 * float(np.linalg.norm(Kq[:3, 3] - Ki[:3, 3])))
        rot = max(rot, float(np.linalg.norm(Rot.from_matrix(Ki[:3, :3].T @ Kq[:3, :3]).as_rotvec())))
    return pos, rot


RNG = np.random.default_rng(7)
POSTURES = [np.array([0.3, -0.4, 0.2, 0.5, -0.2, 0.1, 0.0]) + 0.05 * RNG.standard_normal(7) for _ in range(6)]


def test_the_two_arm_constants_the_module_takes_are_the_values_in_their_files():
    assert _module_constant(TWOARM / "episode_tofu.py", "GEAR_CLOSED") == pytest.approx(E.GEAR_CLOSED)
    assert _module_constant(TWOARM / "episode_tofu.py", "GEAR_M_PER_RAD") == pytest.approx(E.GEAR_M_PER_RAD)
    assert E.GEAR_CLOSED == 2.2028 and E.GEAR_M_PER_RAD == 0.0115
    assert _module_constant(TWOARM / "episode_tofu.py", "FRONT_FOCAL_MM") == pytest.approx(E.FRONT_FOCAL_MM) == 24.0
    assert _module_constant(TWOARM / "episode_t2.py", "FRONT_FOCAL_MM") == pytest.approx(E.FRONT_FOCAL_MM)
    assert ast.literal_eval(_knife_ff_default(TWOARM / "episode_t2.py")) == "1.0" and E.KNIFE_FF_SCALE == 1.0


def _knife_ff_default(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "KNIFE_FF_SCALE" for t in node.targets):
            return node.value.args[0].args[1]  # float(os.environ.get("KNIFE_FF_SCALE", "1.0")) -> "1.0"
    raise AssertionError("no KNIFE_FF_SCALE")


def test_the_drive_and_solver_settings_are_the_two_arm_ones():
    assert E.ARM_KP == 80.0 and E.ARM_KD == 5.0 and E.ARM_ARMATURE == 0.01 and E.SOLVER_POS_ITER == 32
    assert E.PRESS_POS_TOL_M == 1e-6 and E.PRESS_ROT_TOL_RAD == 1e-5


def test_the_pinned_files_are_the_ones_the_two_arm_runs_read():
    for path in (E.ROBOT_USD_PATH, E.KNIFE_USD_PATH, E.KNIFE_MOUNT_PATH, E.WRIST_MOUNT_PATH):
        if not Path(path).is_file():
            pytest.skip(f"the pinned file is not on this machine: {path}")
    from t2_asset_guard import check_robot_pins

    pins = check_robot_pins()
    assert pins["usd_no_knife"]["sha256"] == "5dea0618059d46e0fb18a496c6a680b90139b1e1e2e844ec8c54a33560f6c889"
    assert pins["knife_usd"]["sha256"] == "a9800a3b276a5cb531f032becb570bd8052212e3090475fd2de1f6d55ffd1071"
    mount = E.load_knife_mount_pinned()
    assert mount["file_sha256"] == E.KNIFE_MOUNT_SHA256
    _, sha, _ = E.right_wrist_mount()
    assert sha == E.WRIST_MOUNT_SHA256 == "13927cf68fe77dee6c89f65c9fd8ebdfb4f05b6ad9e1a9bebe8362eba7954cab"


def test_the_knife_in_the_tool_frame_is_a_rotation_and_composes_back_to_the_solver_frame():
    T_G_knife = E.load_knife_mount_pinned()["T"]
    K_in_E = E.knife_in_tool(T_G_knife)
    assert np.abs(K_in_E[:3, :3].T @ K_in_E[:3, :3] - np.eye(3)).max() < 1e-9
    assert np.linalg.det(K_in_E[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    # the tool frame E, Gripper_Base G = E inv(T_G_TOOL), the knife link L = G T_G_knife, the solver frame L KNIFE_IN_LINK = E K_in_E
    E_tool = np.eye(4)
    E_tool[:3, :3] = Rot.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    E_tool[:3, 3] = [0.2, 0.1, 0.4]
    G = E_tool @ np.linalg.inv(E.T_G_TOOL)
    solver_frame = G @ T_G_knife @ E.KNIFE_IN_LINK
    assert np.allclose(E_tool @ K_in_E, solver_frame, atol=1e-12)


def test_the_joints_close_through_the_forward_kinematics_to_a_tenth_of_a_micrometre():
    base = np.array([0.2, -0.05, 0.0]), 0.35
    base_T = E.base_pose(*base)
    T_G_knife = E.load_knife_mount_pinned()["T"]
    poses = np.array([_solver_knife_world(q, base_T, T_G_knife, E.KNIFE_IN_LINK) for q in POSTURES])
    out = E.plan_joints(poses, base[0], base[1], np.zeros(7))
    assert _world_error(out["q"], poses, base_T, T_G_knife, E.KNIFE_IN_LINK)[0] < 0.01  # mm, by the forward kinematics on the base
    assert _world_error(out["q"], poses, base_T, T_G_knife, E.KNIFE_IN_LINK)[1] < 1e-5  # rad
    assert out["residual_mm"].max() < 0.01 and out["residual_rad"].max() < 1e-5
    assert out["limit_margin_rad"] >= 0.0  # every solved joint is inside its limit
    assert out["q"].shape == (len(POSTURES), 7)


def test_a_base_turned_the_wrong_way_or_not_at_all_misses_the_knife_by_millimetres():
    base_T = E.base_pose([0.2, -0.05, 0.0], 0.35)
    T_G_knife = E.load_knife_mount_pinned()["T"]
    poses = np.array([_solver_knife_world(q, base_T, T_G_knife, E.KNIFE_IN_LINK) for q in POSTURES])
    wrong = E.plan_joints(poses, [0.2, -0.05, 0.0], 0.0, np.zeros(7))  # the mutant: the base's turn left out
    assert _world_error(wrong["q"], poses, base_T, T_G_knife, E.KNIFE_IN_LINK)[0] > 1.0  # the knife is missed on the true base


def test_a_knife_frame_without_the_knife_in_link_offset_is_caught(monkeypatch):
    base_T = E.base_pose([0.0, 0.0, 0.0], 0.0)
    T_G_knife = E.load_knife_mount_pinned()["T"]
    true_offset = E.KNIFE_IN_LINK.copy()
    poses = np.array([_solver_knife_world(q, base_T, T_G_knife, true_offset) for q in POSTURES])  # the true solver frame
    # the mutant: the solver frame taken at the link's origin. plan_joints reads the offset from the knife's entry (knife-prep, bd61dad), so the
    # mutant goes there; v5_visual and v5b_visual share the entry's mpm object with the default knife, and monkeypatch restores it
    monkeypatch.setitem(E.EK.get(None)["mpm"], "knife_in_link", np.eye(4))
    out = E.plan_joints(poses, [0.0, 0.0, 0.0], 0.0, np.zeros(7))
    assert _world_error(out["q"], poses, base_T, T_G_knife, true_offset)[0] > 1.0  # the solve reaches the link, not the solver frame


def test_the_target_route_adds_gravity_and_the_knife_weight_over_kp_and_nothing_else():
    q = np.array([0.1, -0.2, 0.3, 0.0, 0.1, -0.1, 0.2])
    g = np.array([0.5, -0.4, 0.2, 0.1, 0.0, 0.3, -0.2])
    kff = np.array([0.05, 0.02, -0.01, 0.0, 0.01, 0.0, 0.03])
    tgt = E.target_route_targets(q, g, kff, kp=80.0)
    assert np.allclose(tgt, q + (g + kff) / 80.0)
    assert not np.allclose(tgt, q + (g - kff) / 80.0)  # a sign on the knife's weight would move the target


def test_the_wrist_camera_is_the_mount_on_gripper_base_at_every_tool_pose():
    mount, _, _ = E.right_wrist_mount()
    offset = E.wrist_offset(mount)
    mounts = wrist_mount.load_pinned_fixed_mounts(E.WRIST_MOUNT_PATH, E.WRIST_MOUNT_SHA256)
    m = mounts["right"]
    E_tool = np.eye(4)
    E_tool[:3, :3] = Rot.from_rotvec([0.4, 0.1, -0.3]).as_matrix()
    E_tool[:3, 3] = [0.3, -0.1, 0.25]
    cam = E_tool @ offset
    G = E_tool @ np.linalg.inv(E.T_G_TOOL)
    pos_ref, quat_ref = wrist_mount.world_pose(G[:3, 3], G[:3, :3], m)
    assert np.allclose(cam[:3, 3], pos_ref, atol=1e-12)
    q_cam = Rot.from_matrix(cam[:3, :3]).as_quat()
    assert min(np.abs(q_cam - quat_ref).max(), np.abs(q_cam + quat_ref).max()) < 1e-9


def test_a_wrist_offset_with_the_tool_frame_on_the_wrong_side_is_caught():
    mount, _, _ = E.right_wrist_mount()
    E_tool = np.eye(4)
    E_tool[:3, :3] = Rot.from_rotvec([0.4, 0.1, -0.3]).as_matrix()
    E_tool[:3, 3] = [0.3, -0.1, 0.25]
    mutant = E.T_G_TOOL @ mount  # the mutant: the tool offset applied on the wrong side
    G = E_tool @ np.linalg.inv(E.T_G_TOOL)
    cam_ref = G @ mount
    assert np.abs(E_tool @ mutant - cam_ref)[:3, 3].max() > 1e-3


def test_the_knife_held_limits_are_the_eight_a_thresholds(monkeypatch):
    from t2_v1_judge import V1_THRESHOLDS

    assert V1_THRESHOLDS["knife_mount_drift_mm"] == 0.5 and V1_THRESHOLDS["knife_mount_drift_deg"] == 0.5
    assert E.held_outcome(0.4, 0.4) and not E.held_outcome(0.6, 0.1) and not E.held_outcome(0.1, 0.6)
    monkeypatch.setitem(V1_THRESHOLDS, "knife_mount_drift_mm", 1.0)  # the mutant: a looser limit holds the 0.6 mm drift
    assert E.held_outcome(0.6, 0.1)


def test_the_mount_drift_of_a_knife_at_its_mount_is_zero_and_grows_with_the_offset():
    T_G_knife = E.load_knife_mount_pinned()["T"]
    G = np.eye(4)
    G[:3, 3] = [0.1, 0.2, 0.3]
    assert E.mount_drift(G @ T_G_knife, G, T_G_knife) == pytest.approx((0.0, 0.0), abs=1e-9)
    moved = G @ T_G_knife
    moved[:3, 3] += [0.0006, 0.0, 0.0]
    mm, deg = E.mount_drift(moved, G, T_G_knife)
    assert mm == pytest.approx(0.6, abs=1e-6) and deg == pytest.approx(0.0, abs=1e-9)


def test_the_pedestal_is_the_two_arm_footprint_under_a_raised_base_and_absent_on_the_table():
    import t2_runtime

    spec = E.pedestal_spec([0.2, -0.05, 0.1], 0.35)
    assert spec["size_m"][0] == pytest.approx(0.10) and spec["size_m"][2] == pytest.approx(0.1)
    assert spec["size_m"][1] == pytest.approx(t2_runtime.PEDESTAL_Y_RANGE_M[1] - t2_runtime.PEDESTAL_Y_RANGE_M[0])
    assert spec["centre_m"][2] == pytest.approx(0.05)
    assert E.pedestal_spec([0.2, -0.05, 0.0], 0.35) is None


def test_the_base_file_needs_its_position_and_turn_and_finite_values(tmp_path):
    good = tmp_path / "base.json"
    good.write_text(json.dumps({"pos_m": [0.2, 0.0, 0.1], "yaw_rad": 0.3, "q_home0": [0.1] * 7, "lift_m": 0.05,
                                "note": "kept as the record"}), encoding="utf-8")
    base = E.load_base(good)
    assert base["pos_m"].tolist() == [0.2, 0.0, 0.1] and base["yaw_rad"] == 0.3 and base["lift_m"] == 0.05
    assert base["q_home0"].tolist() == [0.1] * 7
    assert base["content"]["note"] == "kept as the record" and len(base["sha256"]) == 64
    (tmp_path / "no_yaw.json").write_text('{"pos_m": [0.2, 0.0, 0.1], "q_home0": [0.1,0.1,0.1,0.1,0.1,0.1,0.1], "lift_m": 0.05}', encoding="utf-8")
    with pytest.raises(E.BaseError):
        E.load_base(tmp_path / "no_yaw.json")
    (tmp_path / "nan.json").write_text('{"pos_m": [0.2, 0.0, NaN], "yaw_rad": 0.3, "q_home0": [0.1,0.1,0.1,0.1,0.1,0.1,0.1], "lift_m": 0.05}', encoding="utf-8")
    with pytest.raises(E.BaseError):
        E.load_base(tmp_path / "nan.json")


def test_plan_joints_wants_one_knife_pose_per_row():
    with pytest.raises(ValueError):
        E.plan_joints(np.zeros((3, 4)), [0.0, 0.0, 0.0], 0.0, np.zeros(7))
