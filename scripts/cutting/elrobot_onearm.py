# SPDX-License-Identifier: Apache-2.0
"""The ElRobot side of the one-arm tofu generator (``tofu_policy_episodes.py --robot elrobot``).

The arm is the two-arm runner's own: the no-knife v3 ElRobot USD, the v4 wrist knife (knife_wrist.usda, attached by a fixed joint at
Gripper_Base x T_G_KNIFE), the MPM knife T2_KNIFE with its KNIFE_IN_LINK, the inverse kinematics of arm_ik (each physics step, warm-started
from the step before), the target route of effort_model (gravity and the knife's weight over kp, added to the joint target and clipped by the
drive), the sim mount v3 wrist camera and the 24 mm focal length of the T1 runs. Nothing here is a new constant where the two-arm code has one:
the values below are read from those modules, or pinned to the file they come from by a test.

Frames. The solver's knife frame is the knife link's frame times KNIFE_IN_LINK. The hand the policy commands is the simulator's tool_frame,
Gripper_Base x T_G_TOOL. So the knife's pose in the tool frame is ``K_IN_E = inv(T_G_TOOL) @ T_G_KNIFE @ KNIFE_IN_LINK``, and the hand target of
a knife target K (world) is ``K @ inv(K_IN_E)``, as the generator's cook and move_knife already write it.

This module imports without Kit: the simulator's objects (the articulation view, the USD stage, PrimitiveObject, pxr) come in as arguments or
are imported inside the functions that need them. ``plan_joints`` is the CPU path the research 3 check uses without a simulator.
"""

import hashlib, os
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "elrobot" / "twoarm"
if str(TWOARM) not in sys.path:  # the two-arm modules import one another by their bare names
    sys.path.insert(0, str(TWOARM))

import arm_ik  # noqa: E402  (the inverse kinematics on the CPU, research 1's kinematics: elrobot_kin.py)
import drive_settings  # noqa: E402
import effort_model  # noqa: E402
import elrobot_kin  # noqa: E402
import knife_feedforward  # noqa: E402
import knife_mount  # noqa: E402
import press_poses  # noqa: E402
import t2_asset_guard  # noqa: E402
import t2_knife_geometry  # noqa: E402
import t2_knife_path  # noqa: E402  (the knife mount file and its pin)
import t2_runtime  # noqa: E402  (the pedestal's footprint)
import t2_scene_apply as SA  # noqa: E402  (the scene check's pose error and tolerances, as the two-arm runner's)
import wrist_mount  # noqa: E402

import elrobot_knife as EK  # noqa: E402  (the knives' bundles of five pins: --knife <key>; scripts/cutting)
import elrobot_draw as DR  # noqa: E402  (the draw's ranges: dice.draw of the base file; scripts/cutting)
import elrobot_zcap as ZC  # noqa: E402  (the dice's knife height cap: z_cap_m of the base file; scripts/cutting)

ARM = list(elrobot_kin.ARM)
JAW_1, JAW_2 = "rev_motor_08_1", "rev_motor_08_2"  # JAW_1 closes toward negative, JAW_2 toward positive (episode_t2.py 460)
GRIPPER_LINK = arm_ik.GRIPPER_LINK  # "Gripper_Base_v1_1"
ATTACH_FILTER_LINKS = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1")  # knife_feedforward.py, episode_t2 459

# The two-arm runner's values, each pinned to its file by a test (tests/test_onearm_constants.py reads the file's syntax tree).
GEAR_M_PER_RAD = 0.0115  # rev_motor_08_2 metres per gear radian (episode_t2.py, D 2)
GEAR_CLOSED = 2.2028  # the knife arm's gear: the closed limit, the jaws at +-0.0255 m (episode_t2.py)
FRONT_FOCAL_MM = 24.0  # the T1 cameras' focal length, the wrist mount's choice (episode_tofu.py)
KNIFE_FF_SCALE = 1.0  # the knife's weight as the arm's feedforward, times this (episode_t2.py's default; recorded in setup.json)

ARM_KP = effort_model.ARM_KP_NM_PER_RAD  # the arm drives' stiffness, N·m/rad (the knife arm's gain in the two-arm runner)
ARM_KD = effort_model.ARM_KD_NM_S_PER_RAD
ARM_ARMATURE = drive_settings.ARM_ARMATURE_DEFAULT  # kg·m² per arm joint, set on the drives (episode_t2.py 795-801)
SOLVER_POS_ITER = drive_settings.SOLVER_POS_ITER_DEFAULT
PRESS_POS_TOL_M = press_poses.PRESS_POS_TOL_M  # the IK's tolerances: finer than the 0.1 mm dead band of the default
PRESS_ROT_TOL_RAD = press_poses.PRESS_ROT_TOL_RAD

KNIFE_USD_PATH = t2_asset_guard.ROBOT_PINS["knife_usd"][0]
KNIFE_USD_SHA256 = t2_asset_guard.ROBOT_PINS["knife_usd"][1]
ROBOT_USD_PATH = t2_asset_guard.ROBOT_PINS["usd_no_knife"][0]
ROBOT_USD_SHA256 = t2_asset_guard.ROBOT_PINS["usd_no_knife"][1]
KNIFE_MOUNT_PATH = t2_knife_path.KNIFE_FRAME
KNIFE_MOUNT_SHA256 = t2_knife_path.KNIFE_FRAME_SHA256
WRIST_MOUNT_PATH = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/wrist_mounts_v3_20261114/wrist_mounts.json')  # sim mount v3 (T1 v3)
WRIST_MOUNT_SHA256 = "13927cf68fe77dee6c89f65c9fd8ebdfb4f05b6ad9e1a9bebe8362eba7954cab"

KNIFE_IN_LINK = t2_knife_geometry.KNIFE_IN_LINK
T2_KNIFE = t2_knife_geometry.T2_KNIFE
T_G_TOOL = arm_ik.T_G_TOOL_LEFT  # the simulator's tool_frame in Gripper_Base; see TOOL_FRAME_EVIDENCE for the right arm
TOOL_FRAME_EVIDENCE = (
    "tool_frame_in_gripper_base.json (sha256 f00a52ec44483c8c491fc76bbe6d563163ec4dc8707bf2e95bc2bb564c6b3244): the tool_frame pose "
    "recorded for the left and the right arm in the same 904 ticks agrees to 1e-5 mm, so the right arm's offset is the same matrix; the "
    "file's provenance names both arms' ee_left and ee_right"
)
PEDESTAL_X_HALF_M = t2_runtime.PEDESTAL_X_HALF_M
PEDESTAL_Y_RANGE_M = t2_runtime.PEDESTAL_Y_RANGE_M
FOOTPRINT_TOL_M = 0.001  # [hand] the base file's support footprint against the box the runner builds, per corner
PEDESTAL_SOURCE = "scripts/elrobot/twoarm/t2_runtime.py PEDESTAL_X_HALF_M, PEDESTAL_Y_RANGE_M"
FOOTPRINT_NOT_CHECKED = "검사 안 함: counter_support 없음"  # setup.json's words for a base file without the key


class BaseError(ValueError):
    """The robot base file is missing a key, or a value is not a finite number."""


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


LIFT_MAX_M = 0.08  # the two-arm lift after a cut (up[2, 3] += 0.08); the file's lift_m may be shorter, never longer
HOME_TOL_MM = 0.1  # the placement rule's IK residual limit (research 3; a hand value, marked as such in setup.json)
HOME_TOL_DEG = 0.1


class HomeError(ValueError):
    """q_home0's knife pose misses the nominal home pose (the placement rule's output) by more than the limit."""


SECOND_DEGS = (-90, 90)  # the dice's second direction relative to the first: yaw_a + pi/2 turned by 0 (+90) or by pi (-90)
FIRST_DEGS = (0, 180)  # the dice's first direction: the knife's yaw_a (0), or turned by pi (180)


def read_second_deg(data, path="the base file"):
    """``dice.second_deg`` of the base file's content: -90 or 90 (an int, or a float exactly equal to one), or None without the key.

    Raises:
        BaseError: ``dice`` is present and not an object, or the key is present with any other value (null among them).
    """
    if "dice" not in data:
        return None
    dice = data["dice"]
    if not isinstance(dice, dict):
        raise BaseError(f"{path}: dice must be an object, not {dice!r}")
    if "second_deg" not in dice:
        return None
    value = dice["second_deg"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in SECOND_DEGS:
        raise BaseError(f"{path}: dice.second_deg must be -90 or 90 (or left out: the knife plan chooses), not {value!r}")
    return int(value)


def read_second_offset_deg(data, path="the base file"):
    """``dice.second_offset_deg`` of the base file's content: finite float in (-180, 180) \\ {0}, or 90.0 without the key.

    Default 90.0 preserves legacy orthogonal 2-direction cutting (yaw_a + pi/2) byte-identically.
    """
    if "dice" not in data:
        return 90.0
    dice = data["dice"]
    if not isinstance(dice, dict):
        raise BaseError(f"{path}: dice must be an object, not {dice!r}")
    if "second_offset_deg" not in dice:
        return 90.0
    value = dice["second_offset_deg"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise BaseError(f"{path}: dice.second_offset_deg must be a finite number in (-180, 180) \\ {{0}}, not {value!r}")
    v = float(value)
    if v == 0.0 or abs(v) >= 180.0:
        raise BaseError(f"{path}: dice.second_offset_deg must be in (-180, 180) \\ {{0}}, not {value!r}")
    return v


def read_first_deg(data, path="the base file"):
    """``dice.first_deg`` of the base file's content: 0 or 180 (an int, or a float exactly equal to one), or None without the key.

    Raises:
        BaseError: ``dice`` is present and not an object, or the key is present with any other value (null among them).
    """
    if "dice" not in data:
        return None
    dice = data["dice"]
    if not isinstance(dice, dict):
        raise BaseError(f"{path}: dice must be an object, not {dice!r}")
    if "first_deg" not in dice:
        return None
    value = dice["first_deg"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in FIRST_DEGS:
        raise BaseError(f"{path}: dice.first_deg must be 0 or 180 (or left out: the knife plan chooses), not {value!r}")
    return int(value)


def require_directions(base):
    """A base file that is not a trial base names both cutting directions (dice.first_deg and dice.second_deg): left to the knife plan, the
    first direction went to pi on a scene without props (the plumbing runs B and C, 12-02: a plan that did not finish), and the rule's
    tools checked one pair only. ``base``: load_base's answer.

    Raises:
        BaseError: a key is missing and the base is not a trial base (the message names the base's path, its sha256's first 12 hex
            digits and the missing keys).
    """
    missing = [f"dice.{k}" for k in ("first_deg", "second_deg") if base[k] is None]
    if missing and base["sha256"] not in DR.TRIAL_BASE_SHA256:
        raise BaseError(f"{base['path']} (sha256 {base['sha256'][:12]}…) has no {', '.join(missing)} and is not a TRIAL base: the ElRobot's "
                        f"cutting directions come from its base file, and the knife plan does not choose them")


def load_base(path):
    """The robot base file: ``pos_m`` (the base link's origin in the world, m, z up) and ``yaw_rad`` (the base's turn about the world z) are
    required, and so are ``q_home0`` (the seven joints of the reference posture, rad: inside the joint limits) and ``lift_m`` (the lift after a
    cut, m: 0 < lift_m <= 0.08). ``z_cap_m`` is optional (the dice's knife height cap above the board's top, elrobot_zcap): when present it
    must be a finite positive number, and it comes back as ``z_cap`` (None without it). ``dice.first_deg`` is optional (the dice's first
    cutting direction forced): 0 or 180, back as ``first_deg`` (None without it: the knife plan chooses; require_directions refuses that
    for a base that is not a trial base). ``dice.second_deg`` is optional (the dice's
    second cutting direction forced, as the rule's tool forces it): -90 or +90, and it comes back as ``second_deg`` (None without it:
    the knife plan chooses). ``dice.draw`` is the five ranges the episodes draw from (elrobot_draw.check_range), back as ``draw``
    (None without it, which only a trial base may run with: elrobot_draw.bind). Any other key is kept as the record. Returns the
    parsed values, the file's content and its sha256.

    Raises:
        BaseError: when the file cannot be read or is not JSON, a required key is missing, a value is not finite, q_home0 is outside the
            joint limits, lift_m is not in (0, 0.08], z_cap_m is present and not a finite positive number, or dice is present and not
            an object, or its second_deg is present and not -90 or 90, or its first_deg is present and not 0 or 180, or its draw is
            present and check_range refuses it.
    """
    try:
        raw = Path(path).read_bytes()
    except OSError as err:  # a missing file is a refusal, not a traceback
        raise BaseError(f"{path}: the base file cannot be read ({err})") from err
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise BaseError(f"{path}: not a JSON file ({err})") from err
    need = ("pos_m", "yaw_rad", "q_home0", "lift_m")
    missing = [k for k in need if not isinstance(data, dict) or k not in data]
    if missing:
        raise BaseError(f"{path}: needs the keys {', '.join(need)} (missing: {', '.join(missing)})")
    pos = np.asarray(data["pos_m"], dtype=float)
    yaw = float(data["yaw_rad"])
    if pos.shape != (3,) or not np.all(np.isfinite(pos)) or not math.isfinite(yaw):
        raise BaseError(f"{path}: pos_m must be 3 finite values and yaw_rad a finite number")
    q_home0 = np.asarray(data["q_home0"], dtype=float)
    if q_home0.shape != (7,) or not np.all(np.isfinite(q_home0)):
        raise BaseError(f"{path}: q_home0 must be 7 finite joint angles (rad)")
    margin = joint_margin(q_home0)
    if margin < 0.0:
        raise BaseError(f"{path}: q_home0 is outside the joint limits (the smallest margin is {margin:.4f} rad)")
    lift = data["lift_m"]
    if not isinstance(lift, (int, float)) or isinstance(lift, bool) or not (0.0 < float(lift) <= LIFT_MAX_M):
        raise BaseError(f"{path}: lift_m must be a number in (0, {LIFT_MAX_M}] m, not {lift!r} (no silent default)")
    try:
        z_cap = ZC.read_cap(data)
    except ZC.CapError as err:
        raise BaseError(f"{path}: {err}") from err
    second = read_second_deg(data, path)
    second_offset_deg = read_second_offset_deg(data, path)
    first = read_first_deg(data, path)
    try:
        ranges = DR.read_draw(data)
    except DR.DrawError as err:
        raise BaseError(f"{path}: {err}") from None
    return {"pos_m": pos, "yaw_rad": yaw, "q_home0": q_home0, "lift_m": float(lift), "z_cap": z_cap, "second_deg": second,
            "second_offset_deg": second_offset_deg, "first_deg": first, "draw": ranges, "content": data,
            "sha256": hashlib.sha256(raw).hexdigest(), "path": str(path)}


def check_base_footprint(content, path="the base file"):
    """Compares the base file's support footprint with the box the runner builds under the base.

    A replaced background is placed under ``counter_support.footprint_xy_m`` (bg_placement), while the runner builds the pedestal from
    t2_runtime's constants (pedestal_spec). Nothing else ties the two, so a base file with another support would run with a picture and
    an obstacle that disagree.

    Args:
        content: The base file's parsed JSON. Without a ``counter_support`` key nothing is checked (kitchen runs and older base files).
        path: The file's name, for the error message.

    Returns:
        The record setup.json keeps: ``checked``, ``result``, ``max_diff_mm`` (None when not checked), ``tol_mm``, ``box_base_xy_m``
        and ``box_source``.

    Raises:
        BaseError: ``counter_support`` is not an object in the robot_base frame, ``footprint_xy_m`` is not 4 finite points, or, with the
            points paired one to one with the box's corners in any order, a point is more than FOOTPRINT_TOL_M from its corner.
    """
    y0, y1 = PEDESTAL_Y_RANGE_M
    box = np.array([[-PEDESTAL_X_HALF_M, y0], [PEDESTAL_X_HALF_M, y0], [PEDESTAL_X_HALF_M, y1], [-PEDESTAL_X_HALF_M, y1]])
    record = {"checked": False, "result": FOOTPRINT_NOT_CHECKED, "max_diff_mm": None, "tol_mm": 1e3 * FOOTPRINT_TOL_M,
              "box_base_xy_m": box.tolist(), "box_source": PEDESTAL_SOURCE}
    if "counter_support" not in content:
        return record
    support = content["counter_support"]
    if not isinstance(support, dict) or support.get("frame") != "robot_base":
        raise BaseError(f"{path}: counter_support must be an object whose frame is robot_base")
    try:
        foot = np.asarray(support["footprint_xy_m"], dtype=float)
    except (KeyError, TypeError, ValueError) as err:
        raise BaseError(f"{path}: counter_support.footprint_xy_m must be 4 points of 2 numbers ({err!r})") from err
    if foot.shape != (4, 2) or not np.all(np.isfinite(foot)):
        raise BaseError(f"{path}: counter_support.footprint_xy_m must be 4 points of 2 finite numbers, got shape {foot.shape}")
    # one corner for each point, in whatever order they are listed: two points on one corner do not pass
    worst = min(float(np.linalg.norm(foot - box[list(order)], axis=1).max()) for order in itertools.permutations(range(4)))
    if worst > FOOTPRINT_TOL_M:
        raise BaseError(f"{path}: counter_support.footprint_xy_m is {1e3 * worst:.2f} mm from the box the runner builds under the base "
                        f"(limit {1e3 * FOOTPRINT_TOL_M:g} mm; {PEDESTAL_SOURCE})")
    record.update(checked=True, result="pass", max_diff_mm=1e3 * worst)
    return record


def base_pose(pos_m, yaw_rad):
    """The base link's world pose (4x4): its origin at pos_m, turned by yaw_rad about the world z."""
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = np.asarray(pos_m, dtype=float)
    return T


def load_knife_mount_pinned(knife=None):
    """The knife's mount T_G_knife (orthonormal, review K0), with the file's sha256 and the check of the pin. ``knife``: the knife's key
    (elrobot_knife.KNIFES; the default knife's mount is KNIFE_MOUNT_PATH and KNIFE_MOUNT_SHA256 above)."""
    pin = EK.get(knife)["mount"]
    m = knife_mount.load_knife_mount(pin["path"])
    if m["file_sha256"] != pin["sha256"]:
        raise ValueError(f"the knife mount file's sha256 {m['file_sha256']} is not the pinned {pin['sha256']}")
    return m


def knife_in_tool(T_G_knife, knife_in_link=None):
    """The solver's knife frame in the tool frame: ``inv(T_G_TOOL) @ T_G_knife @ KNIFE_IN_LINK`` (``knife_in_link``: another knife's, the
    default's without it). A hand target of a knife target K is ``K @ inv(knife_in_tool(...))``."""
    return np.linalg.inv(T_G_TOOL) @ np.asarray(T_G_knife, dtype=float) @ (KNIFE_IN_LINK if knife_in_link is None else np.asarray(knife_in_link, dtype=float))


def wrist_offset(mount_T_G_cam):
    """The wrist camera's pose in the tool frame, so that ``eef @ offset`` is the camera (EpisodeRun.capture): the mount is in Gripper_Base."""
    return np.linalg.inv(T_G_TOOL) @ np.asarray(mount_T_G_cam, dtype=float)


def right_wrist_mount(path=None):
    """The sim mount's right item as a 4x4 (Gripper_Base to camera), with the file's sha256 pinned.

    When ``path`` is None, reads the default pinned v3 mount (WRIST_MOUNT_PATH / WRIST_MOUNT_SHA256).
    When ``path`` is provided, routes through ``wrist_mount.load_fixed_mounts(path)`` so the standard
    schema, finiteness, orthogonality (R^T R == I), and det(R) == +1 checks are all enforced.
    """
    if path is None or str(path) == str(WRIST_MOUNT_PATH):
        mounts = wrist_mount.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)
    else:
        mounts = wrist_mount.load_fixed_mounts(path)
    m = mounts["right"]
    T = np.eye(4)
    T[:3, :3] = np.asarray(m["R_G_cam"], dtype=float)
    T[:3, 3] = np.asarray(m["t_G_cam"], dtype=float)
    return T, mounts["sha256"], mounts["path"]


def mount_drift(knife_link_T, gripper_base_T, T_G_knife):
    """The knife link's difference from its mount, Gripper_Base x T_G_knife: (translation mm, rotation deg) (V1 item 8a's quantities)."""
    rel = np.linalg.inv(np.asarray(gripper_base_T, dtype=float) @ np.asarray(T_G_knife, dtype=float)) @ np.asarray(knife_link_T, dtype=float)
    mm = 1e3 * float(np.linalg.norm(rel[:3, 3]))
    deg = math.degrees(float(np.linalg.norm(Rot.from_matrix(rel[:3, :3]).as_rotvec())))
    return mm, deg


def target_route_targets(q_cmd, gravity, knife_ff, kp=ARM_KP):
    """The drive targets of the target route: ``q_cmd + (gravity + knife_ff) / kp`` (effort_model.drive_target_with_ff), so the drive's clamp
    covers the PD term and the feedforward together. ``knife_ff`` is already scaled by KNIFE_FF_SCALE."""
    ff = np.asarray(gravity, dtype=float) + np.asarray(knife_ff, dtype=float)
    return effort_model.drive_target_with_ff(np.asarray(q_cmd, dtype=float), ff, kp=kp)


_KIN = None


def _kin():
    global _KIN
    if _KIN is None:
        _KIN = elrobot_kin.Robot()
    return _KIN


def joint_limits():
    """The seven arm joints' limits (7, 2) [rad], from the URDF."""
    return np.asarray(_kin().limits(ARM), dtype=float)


def joint_margin(q):
    """The smallest distance of any joint from its limit [rad]; negative when a joint is outside its limit."""
    lim = _kin().limits(ARM)
    q = np.asarray(q, dtype=float)
    return float(np.min(np.minimum(q - lim[:, 0], lim[:, 1] - q)))


def solver_knife_world(q7, base_T, T_G_knife, knife_in_link=None):
    """The solver's knife frame in the world for joints q7, from the forward kinematics of Gripper_Base (the full chain, not the hand's
    helper): base x G x T_G_knife x KNIFE_IN_LINK (``knife_in_link``: another knife's, the default's without it)."""
    T, _ = _kin().fk(arm_ik._joints(np.asarray(q7, dtype=float)))
    link = KNIFE_IN_LINK if knife_in_link is None else np.asarray(knife_in_link, dtype=float)
    return np.asarray(base_T, dtype=float) @ T[GRIPPER_LINK] @ np.asarray(T_G_knife, dtype=float) @ link


def pose_error_mm_deg(K, K_ref):
    """The translation (mm) and the rotation (deg) between two world poses of the solver's knife frame."""
    mm = 1e3 * float(np.linalg.norm(np.asarray(K)[:3, 3] - np.asarray(K_ref)[:3, 3]))
    deg = math.degrees(float(np.linalg.norm(Rot.from_matrix(np.asarray(K_ref)[:3, :3].T @ np.asarray(K)[:3, :3]).as_rotvec())))
    return mm, deg


def check_home0(base, home0_world, *, T_G_knife=None, tol_mm=None, tol_deg=None, knife=None):
    """q_home0 is the placement rule's output: its knife pose, by the forward kinematics on the base, is the nominal home pose home0 (the
    knife's start pose on the solver's frame, z + 0.08) within tol_mm and tol_deg. Checked on the CPU, before the simulator starts.

    Raises:
        HomeError: when the pose misses home0 by more than a limit.
    """
    tol_mm = HOME_TOL_MM if tol_mm is None else tol_mm  # read at the call: a changed constant is the one in force
    tol_deg = HOME_TOL_DEG if tol_deg is None else tol_deg
    mount = load_knife_mount_pinned(knife)["T"] if T_G_knife is None else T_G_knife
    base_T = base_pose(base["pos_m"], base["yaw_rad"])
    K = solver_knife_world(base["q_home0"], base_T, mount, EK.get(knife)["mpm"]["knife_in_link"])
    mm, deg = pose_error_mm_deg(K, home0_world)
    if mm > tol_mm or deg > tol_deg:
        raise HomeError(f"q_home0's knife pose misses the nominal home0 by {mm:.4f} mm and {deg:.4f} deg (limits {tol_mm} mm, {tol_deg} deg)")
    return {"q_home0": [float(v) for v in base["q_home0"]], "fk_knife_m": K[:3, 3].tolist(), "home0_m": np.asarray(home0_world)[:3, 3].tolist(),
            "diff_mm": mm, "diff_deg": deg, "tol_mm": tol_mm, "tol_deg": tol_deg, "joint_margin_rad": joint_margin(base["q_home0"]),
            "tolerance_source": "research 3's placement-rule IK residual limit (a hand value, marked)"}


def solve_tool_pose(q_start, base_T, E_world):
    """One step of the arm's inverse kinematics: the joints that put the tool frame at E_world (world), starting from q_start. The generator's
    per-step IK (ElRobotArm.action) and plan_joints both call this; the residual is the solve's own."""
    E_r = np.linalg.inv(np.asarray(base_T, dtype=float)) @ np.asarray(E_world, dtype=float)
    goal_pos = E_r[:3, 3] + arm_ik.BASE_WORLD_M["left"]  # arm_ik.solve subtracts this offset: the goal is in the robot frame
    return arm_ik.solve(_kin(), np.asarray(q_start, dtype=float), goal_pos, E_r[:3, :3], "left", T_G_TOOL,
                        pos_tol_m=PRESS_POS_TOL_M, rot_tol_rad=PRESS_ROT_TOL_RAD)


def plan_joints(knife_poses_world, base_pos, base_yaw, q_start, *, T_G_knife=None, knife=None):
    """The arm's joints that put the knife at each given pose: the CPU path of the one-arm generator (research 3's pre-GPU check uses the
    same code). No simulator. Each pose is solved from the one before (the first from q_start, which is q_home0), with the same step the
    generator's per-step IK uses (solve_tool_pose).

    Args:
        knife_poses_world: (N, 4, 4) the solver's knife frame in the world, one per target.
        base_pos: the base link's world origin (3,).
        base_yaw: the base's turn about the world z [rad].
        q_start: the seven joints the first solve starts from (q_home0 in the generator).
        T_G_knife: the knife mount (4x4); the file's by default.
        knife: the knife's key (elrobot_knife.KNIFES), for the mount and the knife frame in the link; the default knife's without it.

    Returns:
        dict: ``q`` (N, 7) the joints [rad]; ``residual_mm`` (N,) and ``residual_rad`` (N,) the knife frame's error after the solve, from the
        forward kinematics; ``limit_margin_rad`` the smallest distance of any joint from its limit over all targets [rad] (negative: outside).
    """
    poses = np.asarray(knife_poses_world, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"knife_poses_world must be (N, 4, 4), not {poses.shape}")
    kin = _kin()
    K_in_E = knife_in_tool(load_knife_mount_pinned(knife)["T"] if T_G_knife is None else T_G_knife, EK.get(knife)["mpm"]["knife_in_link"])
    base_T = base_pose(base_pos, base_yaw)
    base_inv = np.linalg.inv(base_T)
    lim = kin.limits(ARM)
    lo, hi = lim[:, 0], lim[:, 1]
    q = np.asarray(q_start, dtype=float).reshape(7)
    n = poses.shape[0]
    out_q = np.zeros((n, 7))
    res_mm, res_rad = np.zeros(n), np.zeros(n)
    margin = math.inf
    for i in range(n):
        K_r = base_inv @ poses[i]  # the knife frame in the robot frame
        q, _, _, _ = solve_tool_pose(q, base_T, poses[i] @ np.linalg.inv(K_in_E))  # the tool target, then the shared step
        p, R = arm_ik.hand_pose(kin, q, "left", T_G_TOOL)  # the tool frame after the solve, in the robot frame
        tool_fk = np.eye(4)
        tool_fk[:3, :3], tool_fk[:3, 3] = R, p
        K_fk = tool_fk @ K_in_E
        res_mm[i] = 1e3 * float(np.linalg.norm(K_fk[:3, 3] - K_r[:3, 3]))
        res_rad[i] = float(np.linalg.norm(Rot.from_matrix(K_r[:3, :3].T @ K_fk[:3, :3]).as_rotvec()))
        out_q[i] = q
        margin = min(margin, float(np.min(np.minimum(q - lo, hi - q))))
    return {"q": out_q, "residual_mm": res_mm, "residual_rad": res_rad, "limit_margin_rad": margin}


class ElRobotArm:
    """The arm object of the generator's loop (the interface of tofu_og_cut.Arm): the hand is the tool frame, the joints are the arm's seven,
    and ``action`` solves the arm's inverse kinematics for the hand target each physics step, warm-started from the last solution.

    ``robot`` is the ElRobotDrive that writes the drive targets; ``Run.step`` calls ``arm.robot.apply_action(arm.action(E, g))``.
    """

    def __init__(self, robot, base_T):
        self.robot = ElRobotDrive(robot)
        self.arm = robot.default_arm
        self.base = np.asarray(base_T, dtype=float)
        self.base_inv = np.linalg.inv(self.base)
        self.arm_idx = np.array([self.robot.dd[n] for n in ARM], dtype=int)
        self._robot_sim = robot
        self.q_prev = self.joints()
        self.kin = _kin()
        self.max_residual_mm = 0.0
        self.max_residual_rad = 0.0
        self.solve_iterations = []
        # every solve since the episode's reset, recorded or not: the moves before the recording (the home move, the reset's steps) are solves too
        self.residuals_mm = []
        self.residuals_rad = []
        self.q_last = None  # the joint command of the latest solve (the IK answer, before the target route's feed-forward)
        self.joint_command = None  # the next step's joints, given instead of a hand target (command_joints)
        self.last_residual = None  # (mm, rad) of the latest solve: the rows and the policy ticks carry it

    def eef(self):
        p, q = self._robot_sim.eef_links[self.arm].get_position_orientation()
        return _pose(p, q)

    def joints(self):
        return np.asarray(self._robot_sim.get_joint_positions(), dtype=float)[self.arm_idx]

    def fingers(self):
        return np.asarray(self._robot_sim.get_joint_positions(), dtype=float)[self.robot.finger_idx]

    def reset_warm_start(self):
        """After a teleport: the next solve starts from the joints the arm now has."""
        self.q_prev = self.joints()

    def command_joints(self, q):
        """The next step's command is these seven joints, not the inverse kinematics of its hand target (the joint policy)."""
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError(f"a joint command is 7 finite angles, got shape {q.shape}")
        self.joint_command = q.copy()

    def hand_pose(self, q):
        """The world pose of the tool frame at the joints q (the forward kinematics the inverse kinematics inverts)."""
        return self.base @ self.kin.fk(arm_ik._joints(np.asarray(q, dtype=float)))[0][arm_ik.GRIPPER_LINK] @ T_G_TOOL

    def action(self, E_world, gripper=None):
        """The arm's joint target for a hand target (world). ``gripper`` is not used: the knife arm's jaws stay at GEAR_CLOSED, as in the
        two-arm runner, which writes the finger targets directly (the controller's units do not take a gear radian). After
        command_joints, this one step returns those joints without solving: everything after this (ElRobotDrive.apply_action: the
        target route, the feedforward, the jaws) is the same for both."""
        if getattr(self, "joint_command", None) is not None:  # the one branch between the two: no inverse kinematics, no residual
            q, self.joint_command = self.joint_command, None
            self.q_prev = q  # a later solve (a reset's, a move's) starts from the last command, as after a solve
            self.q_last = q.copy()
            self.last_residual = None
            return {"q": q}
        q, res_mm, res_rad, it = solve_tool_pose(self.q_prev, self.base, E_world)  # the same step plan_joints uses
        self.q_prev = q
        self.max_residual_mm = max(self.max_residual_mm, res_mm)
        self.max_residual_rad = max(self.max_residual_rad, res_rad)
        self.residuals_mm.append(float(res_mm))
        self.residuals_rad.append(float(res_rad))
        self.last_residual = (float(res_mm), float(res_rad))
        self.q_last = np.asarray(q, dtype=float).copy()
        self.solve_iterations.append(int(it))
        return {"q": np.asarray(q, dtype=float)}


def _pose(p, q):
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(np.asarray([float(v) for v in q], dtype=float)).as_matrix()
    T[:3, 3] = np.asarray([float(v) for v in p], dtype=float)
    return T


class ElRobotDrive:
    """Writes the arm's drive targets on the target route and the jaws' targets, before each physics step (the two-arm runner's apply_targets,
    the target-route branch). The robot's controllers are off (control_enabled False), so these targets are what the drives follow."""

    def __init__(self, robot):
        import torch as th

        self.th = th
        self.robot = robot
        self.dd = {n: int(robot.joints[n].dof_indices[0]) for n in robot.joints.keys()}
        self.idx9 = th.tensor([self.dd[n] for n in ARM + [JAW_1, JAW_2]], dtype=th.long)
        self.finger_idx = np.array([self.dd[JAW_1], self.dd[JAW_2]], dtype=int)
        j = GEAR_M_PER_RAD * GEAR_CLOSED
        self.jaws = (-j, j)

    def gravity(self):
        g = self.robot._articulation_view.get_generalized_gravity_forces()[0]
        return [float(g[self.dd[n]]) for n in ARM]

    def knife_ff(self):
        _, q_G = self.robot.links[GRIPPER_LINK].get_position_orientation()
        term = knife_feedforward.knife_gravity_term(self.robot._articulation_view, [self.dd[n] for n in ARM],
                                                    gripper_base_quat_xyzw=[float(v) for v in q_G])
        return [KNIFE_FF_SCALE * v for v in term]

    def apply_action(self, action):
        th = self.th
        tgt = target_route_targets(action["q"], self.gravity(), self.knife_ff(), kp=ARM_KP)
        jl, jr = self.jaws
        self.robot.set_joint_positions(th.tensor([[*tgt, jl, jr]], dtype=th.float), indices=self.idx9, drive=True)
        self.robot.set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=self.idx9[7:])


class DriveError(ValueError):
    """The arm's drives read back other settings than the target route assumes (K3: the simulator may overwrite the USD's gains)."""


class SceneMovedError(ValueError):
    """A prop of the scene moved (or turned) from its pose at the start of the run, beyond the tolerances."""


class RobotPoseError(ValueError):
    """The robot's base is not at the pose its file gives (the origin is what the scene gives an entry without a pose)."""


ARM_STIFFNESS_TOL = 1e-4  # N·m/rad: the arm drives' stiffness as the simulator stores it (float32) against ARM_KP
ARM_DAMPING_TOL = 1e-4  # N·m·s/rad, against ARM_KD
MAX_EFFORT_TOL = drive_settings.READBACK_TOL  # N·m, against the arm's torque limit (TORQUE_LIMIT_NM)


def drive_readback(robot):
    """The stiffness, damping and maximum effort of the arm joints and the jaws, as the simulator reports them (the two-arm runner's K3)."""
    return {jn: {"stiffness": float(robot.joints[jn].stiffness), "damping": float(robot.joints[jn].damping),
                 "max_effort": float(robot.joints[jn].max_effort)} for jn in ARM + [JAW_1, JAW_2]}


def check_drives(readback):
    """The arm joints must read ARM_KP, ARM_KD and TORQUE_LIMIT_NM: the target route divides by ARM_KP and clips at the limit, so a drive that
    reads other values makes the commanded targets wrong. The jaws are recorded only.

    Raises:
        DriveError: when an arm joint reads a stiffness, damping or maximum effort other than the expected.
    """
    problems = []
    for jn in ARM:
        r = readback[jn]
        if abs(r["stiffness"] - ARM_KP) > ARM_STIFFNESS_TOL:
            problems.append(f"{jn} stiffness {r['stiffness']} (expected {ARM_KP})")
        if abs(r["damping"] - ARM_KD) > ARM_DAMPING_TOL:
            problems.append(f"{jn} damping {r['damping']} (expected {ARM_KD})")
        if abs(r["max_effort"] - effort_model.TORQUE_LIMIT_NM) > MAX_EFFORT_TOL:
            problems.append(f"{jn} max effort {r['max_effort']} (expected {effort_model.TORQUE_LIMIT_NM})")
    if problems:
        raise DriveError("the arm's drives read back other settings than the target route assumes: " + "; ".join(problems[:4]))
    return {"expected": {"stiffness": ARM_KP, "damping": ARM_KD, "max_effort": effort_model.TORQUE_LIMIT_NM}, "arm_checked": list(ARM),
            "ok": True}


def setup_robot(robot, th):
    """The drive settings of the one-arm robot, as the two-arm runner sets them for its knife arm: the arm joints' armature and the solver's
    position iterations; the controllers off. The drives are read back and refused when they differ from the target route's (DriveError).
    Returns the values read back, for the record (the jaws' values are recorded only)."""
    arm_idx = th.tensor([int(robot.joints[n].dof_indices[0]) for n in ARM], dtype=th.long)
    robot._articulation_view.set_armatures(th.tensor([[ARM_ARMATURE] * 7], dtype=th.float), joint_indices=arm_idx)
    robot.solver_position_iteration_count = SOLVER_POS_ITER
    robot.control_enabled = False
    read = robot._articulation_view.get_armatures(joint_indices=arm_idx)
    readback = drive_readback(robot)
    check = check_drives(readback)
    return {"armature_kg_m2": ARM_ARMATURE, "armature_read_back": [float(v) for v in np.asarray(read).reshape(-1)],
            "position_iterations": SOLVER_POS_ITER, "kp_N_m_per_rad": ARM_KP, "kd_N_m_s_per_rad": ARM_KD,
            "knife_ff_scale": KNIFE_FF_SCALE, "gear_closed_rad": GEAR_CLOSED, "gear_m_per_rad": GEAR_M_PER_RAD,
            "drive_readback": readback, "drive_check": check}


def teleport(robot, idx, vals, th):
    """A teleport the two-arm runner uses (episode_t2 835-840): the drive target, then the pose without a drive, then zero velocities."""
    t = th.tensor([[*vals]], dtype=th.float)
    robot.set_joint_positions(t, indices=idx, drive=True)
    robot.set_joint_positions(t, indices=idx, drive=False)
    robot.set_joint_velocities(th.zeros_like(t), indices=idx, drive=False)


def arm_teleport_targets(q, jaws=None):
    """The seven arm values and the two jaw values of a teleport: the jaws at the knife grip unless given."""
    j = GEAR_M_PER_RAD * GEAR_CLOSED
    return [*[float(v) for v in q], *(jaws if jaws is not None else (-j, j))]


def filter_knife_pairs(stage, knife_prim_path, robot):
    """The knife's rigid body filters its collisions with its own gripper (the fixed joint does not, knife_feedforward.py)."""
    from pxr import Sdf, UsdPhysics

    frel = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(knife_prim_path)).GetFilteredPairsRel()
    for name in ATTACH_FILTER_LINKS:
        frel.AddTarget(Sdf.Path(robot.links[name].prim_path))


def attach_knife(robot, knife, stage, step, joint_path, T_G_knife, th):
    """The knife joins the wrist, once: the knife is gravity-free and stepped 30 times, placed at Gripper_Base x T_G_knife with zero
    velocity, gravity back on, and the fixed joint made (episode_t2 ~1190; the same routine re-attaches after a reset)."""
    from pxr import Gf, Sdf, UsdPhysics

    if stage.GetPrimAtPath(joint_path).IsValid():
        stage.RemovePrim(Sdf.Path(joint_path))
    knife.root_link.disable_gravity()
    for _ in range(30):
        step()
    p_g, q_g = robot.links[GRIPPER_LINK].get_position_orientation()
    G = _pose(p_g, q_g)
    K = G @ np.asarray(T_G_knife, dtype=float)
    kq = Rot.from_matrix(K[:3, :3]).as_quat()
    knife.set_position_orientation(position=th.tensor(K[:3, 3], dtype=th.float), orientation=th.tensor(kq, dtype=th.float))
    knife.set_linear_velocity(th.zeros(3, dtype=th.float))
    knife.set_angular_velocity(th.zeros(3, dtype=th.float))
    step()
    knife.root_link.enable_gravity()
    fj = UsdPhysics.FixedJoint.Define(stage, joint_path)
    fj.CreateBody0Rel().SetTargets([Sdf.Path(robot.links[GRIPPER_LINK].prim_path)])
    fj.CreateBody1Rel().SetTargets([Sdf.Path(knife.root_link.prim_path)])
    fj.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in np.asarray(T_G_knife)[:3, 3]]))
    qT = Rot.from_matrix(np.asarray(T_G_knife)[:3, :3]).as_quat()
    fj.CreateLocalRot0Attr().Set(Gf.Quatf(float(qT[3]), float(qT[0]), float(qT[1]), float(qT[2])))
    fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))
    fj.CreateLocalRot1Attr().Set(Gf.Quatf(1, 0, 0, 0))
    step()
    return {"joint": joint_path, "free_steps": 30, "knife_placed_at_m": K[:3, 3].tolist()}


def detach_knife(stage, joint_path):
    """Removes the fixed joint before a teleport of the arm (a knife joint would drag the knife with the arm: the reset in the two-arm runner)."""
    from pxr import Sdf

    if stage.GetPrimAtPath(joint_path).IsValid():
        stage.RemovePrim(Sdf.Path(joint_path))


def pedestal_spec(pos_m, yaw_rad):
    """The static box under the base when its origin is above the table top (z 0): the footprint of t2_runtime's pedestal in the base frame
    (x ±50 mm, y −10.7 … +56.6 mm), from the table top to the base's height. None when the base sits on the table (z <= 0)."""
    z = float(pos_m[2])
    if z <= 0.0:
        return None
    y0, y1 = PEDESTAL_Y_RANGE_M
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    centre_b = np.array([0.0, 0.5 * (y0 + y1), 0.0])
    centre_w = np.asarray(pos_m, dtype=float) + np.array([c * centre_b[0] - s * centre_b[1], s * centre_b[0] + c * centre_b[1], 0.0])
    centre_w[2] = 0.5 * z
    return {"centre_m": centre_w.tolist(), "size_m": [2.0 * PEDESTAL_X_HALF_M, float(y1 - y0), z], "yaw_rad": float(yaw_rad),
            "footprint_base_m": {"x": [-PEDESTAL_X_HALF_M, PEDESTAL_X_HALF_M], "y": [y0, y1]}}


def pedestal_box_entry(pos_m, yaw_rad):
    """The pedestal as the dice's knife plan measures it (placement rule v9b 1, dice_box_obstacle): a box in the base frame, x +-50 mm,
    y -10.7 ... +56.6 mm, z from the table top (-pos z) to the base's origin (0), posed by the base (world z turn yaw_rad, origin pos_m).
    The rule's tools build the same entry (path_check_v9b.pedestal_box_entry); a yawed box's world AABB is larger than the box. None when
    the base sits on the table (pedestal_spec)."""
    import dice_box_obstacle as DB  # noqa: E402 - pure numpy (the copy the rule's tools import, md5-pinned by its test)

    if pedestal_spec(pos_m, yaw_rad) is None:
        return None
    pos = np.asarray(pos_m, dtype=float)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    B = np.eye(4)
    B[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    B[:3, 3] = pos
    y0, y1 = PEDESTAL_Y_RANGE_M
    lo = np.array([-PEDESTAL_X_HALF_M, y0, -pos[2]])
    hi = np.array([PEDESTAL_X_HALF_M, y1, 0.0])
    return DB.box_entry(PEDESTAL_NAME, B, lo, hi)


def mount_check_fn(robot, knife, T_G_knife):
    """A zero-argument function that returns the knife link's mount drift (mm, deg) at this physics step (EpisodeRun reads it each step)."""

    def check():
        p_g, q_g = robot.links[GRIPPER_LINK].get_position_orientation()
        G = _pose(p_g, q_g)
        L = _pose(*knife.root_link.get_position_orientation())
        return mount_drift(L, G, T_G_knife)

    return check


def held_outcome(max_mm, max_deg):
    """held: the largest drift over the episode is within V1's 8a limits (0.5 mm, 0.5 deg; t2_v1_judge.V1_THRESHOLDS)."""
    from t2_v1_judge import V1_THRESHOLDS  # lazy: the judge imports the record code

    return bool(max_mm <= V1_THRESHOLDS["knife_mount_drift_mm"] and max_deg <= V1_THRESHOLDS["knife_mount_drift_deg"])


def episode_held(rows):
    """held of an ElRobot episode: the largest mount drift in mm and the largest in deg, each taken over every row of the episode (the
    rows' own maxima, not one row's pair), against held_outcome's limits."""
    return held_outcome(max((r["mount_drift_mm"] for r in rows), default=0.0), max((r["mount_drift_deg"] for r in rows), default=0.0))


#: The IK residual limit of an episode, a hand value (marked): the placement rule's residual limit (research 3), in mm and in deg. The
#: per-step solve stops at PRESS_POS_TOL_M (1e-6 m), so a good episode's residual is far below this; a limit above arm_ik's 0.1 mm dead band
#: would hide a lagging step.
IK_OVER_LIMIT_MM = 0.1
IK_OVER_LIMIT_DEG = 0.1


def over_limit_steps(res_mm, res_rad):
    """Per solve, whether its residual is over the limit (IK_OVER_LIMIT_MM or IK_OVER_LIMIT_DEG): a bool array, one entry per solve."""
    mm = np.asarray(res_mm, dtype=float)
    deg = np.degrees(np.asarray(res_rad, dtype=float))
    return (mm > IK_OVER_LIMIT_MM) | (deg > IK_OVER_LIMIT_DEG)


def ik_over_limit(res_mm, res_rad):
    """Whether an episode's IK is over the limit, and how many of its solves are.

    Args:
        res_mm, res_rad: the residual of every solve of the episode since its reset (ElRobotArm.residuals_mm / residuals_rad): each physics
            step's solve, the moves before the recording included.

    Returns:
        (bool, int): True when any solve is over the limit; the number of solves over it.
    """
    over = over_limit_steps(res_mm, res_rad)
    return bool(over.any()), int(over.sum())


def joint_track_max_rad(rows):
    """Per arm joint, the largest |command - measured| over the episode's physics rows: the command is the row's ``q_cmd`` (the IK answer of
    that step), the measured value its ``q0``..``q6`` (the joints after the step). Zeros for no rows."""
    if not rows:
        return np.zeros(7)
    cmd = np.asarray([r["q_cmd"] for r in rows], dtype=float)
    meas = np.asarray([[r[f"q{i}"] for i in range(7)] for r in rows], dtype=float)
    return np.max(np.abs(cmd - meas), axis=0)


def tracking_errors(ticks):
    """Per recorded tick, the hand's position error (mm) and rotation error (deg): the command (cmd: the target's position and its first two
    rotation columns, in the base frame) against the measured hand (state: the tool frame's position and quaternion xyzw, in the base frame).

    Returns:
        (mm, deg): two arrays, one entry per tick.
    """
    mm, deg = [], []
    for r in ticks:
        st, cm = np.asarray(r["state"], dtype=float), np.asarray(r["cmd"], dtype=float)
        mm.append(1e3 * float(np.linalg.norm(st[9:12] - cm[0:3])))
        x = cm[3:6] / np.linalg.norm(cm[3:6])  # the command's rotation: Gram-Schmidt on its two columns (rot6 in the generator)
        y = cm[6:9] - (x @ cm[6:9]) * x
        y = y / np.linalg.norm(y)
        R_cmd = np.column_stack([x, y, np.cross(x, y)])
        R_hand = Rot.from_quat(st[12:16]).as_matrix()
        deg.append(float(np.degrees(np.linalg.norm(Rot.from_matrix(R_hand.T @ R_cmd).as_rotvec()))))
    return np.asarray(mm), np.asarray(deg)


KNIFE_JOINT_PATH = "/World/knife_wrist_fixed_joint"  # the two-arm runner's joint path (episode_t2 ~1190)
KNIFE_NAME = "knife"  # tofu_og_cut.KNIFE: the knife's object name in the scene (the robot is "robot0", from robot_entry)


def yaw_quat_xyzw(yaw_rad):
    """The turn about the world z as a quaternion, xyzw (OmniGibson's order)."""
    return Rot.from_euler("z", float(yaw_rad)).as_quat()


def robot_entry(base):
    """The robot's config entry: the no-knife v3 USD, its observations the proprioception only, at the base file's pose (the config places the
    robot when the scene loads; without a pose it would stand at the origin, where the board and the pedestal are)."""
    return {"type": "ElRobot", "name": "robot0", "usd_path": ROBOT_USD_PATH, "obs_modalities": ["proprio"],
            "action_type": "continuous", "action_normalize": False, "self_collisions": True,
            "position": [float(v) for v in base["pos_m"]], "orientation": yaw_quat_xyzw(base["yaw_rad"]).tolist()}


#: the pedestal's object name in the scene (pedestal_object_config); the dice's obstacles leave it out (the placement rule's props)
PEDESTAL_NAME = "pedestal_onearm"


def pedestal_object_config(spec):
    """The pedestal as an object of the config, at its pose from the start (the config places it when the scene loads)."""
    return {"type": "PrimitiveObject", "name": PEDESTAL_NAME, "primitive_type": "Cube", "scale": [float(v) for v in spec["size_m"]],
            "fixed_base": True, "position": [float(v) for v in spec["centre_m"]], "orientation": yaw_quat_xyzw(spec["yaw_rad"]).tolist()}


def _np(x):
    return x.detach().cpu().numpy().astype(float) if hasattr(x, "detach") else np.asarray(x, dtype=float)


def scene_poses(scene, skip=("robot0", KNIFE_NAME)):
    """Every object's pose in the scene, by name (the robot and the knife are not props: they move by design)."""
    out = {}
    for obj in scene.objects:
        if obj.name in skip:
            continue
        p, q = obj.get_position_orientation()
        out[obj.name] = (_np(p), _np(q))
    return out


def check_scene_unmoved(before, after, pos_tol_mm=SA.POS_TOL_MM, ang_tol_deg=SA.ANG_TOL_DEG):
    """The props stand where they stood at the start: the board included, the prop nearest the base included. Both tolerances are the two-arm
    scene check's (t2_scene_apply: 1 mm and 0.1 deg).

    Raises:
        SceneMovedError: when a prop moved or turned beyond the tolerances, or is no longer in the scene.
    """
    problems, worst = [], {"name": None, "mm": 0.0, "deg": 0.0}
    for name, (p0, q0) in before.items():
        if name not in after:
            problems.append(f"{name}: not in the scene any more")
            continue
        p1, q1 = after[name]
        mm, deg = SA.pose_error(p0, q0, p1, q1)
        if mm > worst["mm"]:
            worst = {"name": name, "mm": mm, "deg": deg}
        if mm > pos_tol_mm or deg > ang_tol_deg:
            problems.append(f"{name} moved {mm:.3f} mm and turned {deg:.3f} deg")
    if problems:
        raise SceneMovedError("a prop moved from its pose at the start of the run: " + "; ".join(problems[:4]))
    return {"tolerance": {"pos_mm": pos_tol_mm, "angle_deg": ang_tol_deg}, "objects_checked": len(before),
            "max_move_mm": worst["mm"], "max_move_name": worst["name"], "max_turn_deg": worst["deg"], "ok": True}


def check_board_on_scene(board, scene_root, pos_tol_mm=SA.POS_TOL_MM, ang_tol_deg=SA.ANG_TOL_DEG):
    """The board's pose after the robot's preparation against its pose in the scene dict (the registry's root_link, as the generator
    writes it). The check before the preparation only sees the board's pose after the environment loads: a board the load moved is
    moved in both, so this is the comparison with the scene itself (the two-arm runner's rule: the board stands where the scene puts it).

    Raises:
        SceneMovedError: when the board is more than 1 mm or 0.1 deg from its scene pose.
    """
    p0 = np.asarray(scene_root["pos"], dtype=float)
    q0 = np.asarray(scene_root["ori"], dtype=float)
    p1, q1 = board.get_position_orientation()
    mm, deg = SA.pose_error(p0, q0, _np(p1), _np(q1))
    ok = mm <= pos_tol_mm and deg <= ang_tol_deg
    rec = {"scene_pos_m": p0.tolist(), "scene_ori_xyzw": q0.tolist(), "diff_mm": mm, "diff_deg": deg,
           "tolerance": {"pos_mm": pos_tol_mm, "angle_deg": ang_tol_deg}, "ok": bool(ok)}
    if not ok:
        raise SceneMovedError(f"the board is {mm:.3f} mm and {deg:.3f} deg from its pose in the scene: the environment moved it on load")
    return rec


def props_vs_scene(scene, registry, skip=()):
    """Each prop's difference from its registry pose in the scene dict. Recorded only: a prop that is not fixed may settle a little under
    gravity, so the difference is information, not a refusal. The robot, the knife, and the names in ``skip`` are not props here."""
    out = {}
    for obj in scene.objects:
        if obj.name in skip or obj.name in ("robot0", KNIFE_NAME) or obj.name not in registry:
            continue
        r = registry[obj.name]["root_link"]
        p1, q1 = obj.get_position_orientation()
        mm, deg = SA.pose_error(np.asarray(r["pos"], dtype=float), np.asarray(r["ori"], dtype=float), _np(p1), _np(q1))
        out[obj.name] = {"diff_mm": round(mm, 4), "diff_deg": round(deg, 4)}
    return out


def check_robot_base(robot, base, pos_tol_mm=SA.POS_TOL_MM, ang_tol_deg=SA.ANG_TOL_DEG):
    """The robot's base stands at the pose its file gives (the config's pose is applied at load; a missing one leaves it at the origin).

    Raises:
        RobotPoseError: when the base is off that pose.
    """
    p, q = robot.get_position_orientation()
    mm, deg = SA.pose_error(np.asarray(base["pos_m"], dtype=float), yaw_quat_xyzw(base["yaw_rad"]), _np(p), _np(q))
    if mm > pos_tol_mm or deg > ang_tol_deg:
        raise RobotPoseError(f"the robot's base is {mm:.2f} mm and {deg:.2f} deg from its file's pose (a robot at the origin would be "
                             f"{float(np.linalg.norm(base['pos_m'])) * 1e3:.0f} mm from it): the config must place it")
    return {"pos_m": [float(v) for v in base["pos_m"]], "diff_mm": mm, "diff_deg": deg, "ok": True}


def prepare_robot(og, env, robot, knife, arm, base, th, T_G_knife, home_check=None):
    """The start of an ElRobot episode, after the scene is read: the drives (read back and checked), the robot's base at its file's pose, the
    knife's filter with its own gripper, the arm at the reference posture q_home0 (the teleport: drive target, then pose, then zero
    velocities), and the knife attached at Gripper_Base x T_G_knife. The robot and the pedestal are placed by the config when the scene loads.
    Returns the record of those steps (for setup.json)."""
    stage = og.sim.stage
    rec = {"drives": setup_robot(robot, th)}  # DriveError when the drives read back other values
    rec["robot_base"] = check_robot_base(robot, base)  # RobotPoseError when the config did not place it
    if home_check is not None:
        rec["home0_check"] = home_check
    filter_knife_pairs(stage, knife.root_link.prim_path, robot)
    teleport(robot, arm.robot.idx9, arm_teleport_targets(base["q_home0"]), th)  # the reference posture, before the knife is attached
    arm.reset_warm_start()
    rec["q_home0"] = [float(v) for v in base["q_home0"]]
    rec["lift_m"] = float(base["lift_m"])
    rec["attach"] = attach_knife(robot, knife, stage, og.sim.step_physics, KNIFE_JOINT_PATH, T_G_knife, th)
    rec["attach"]["mount_drift_mm_deg"] = list(mount_check_fn(robot, knife, T_G_knife)())
    return rec
