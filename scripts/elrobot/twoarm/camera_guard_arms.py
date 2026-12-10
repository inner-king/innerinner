# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The arm side of the pre-start camera guard, and one variant's check (coder 2, 2026-11-14; the brief's B5 and B6).

Before a seed's folder is made, the runner places the three cameras at every physics step of a variant: the front camera at its fixed pose,
and each wrist camera at its arm's Gripper_Base pose with its fixed mount (wrist_mount.world_pose). camera_clearance.check_steps measures each
camera's ten points against the static surfaces and against the two arms and the knife. The arms come from ArmClearance, which reads the runner's
ExactClearance (the union hulls), so the knife counts for both wrist cameras.

Every camera keeps the same 20 mm. One exception is made per camera: its own mount body, the parts named in OWN_MOUNT_PARTS for it, is left out
of its own measurement, because the camera stands on that body. Its parent link (Gripper_Base_v1_1), the other arm, the knife and the other
cameras' bodies always count. An empty entry leaves every part in the measurement: that is the conservative state until research 1 names the
parts of the mount bodies in the hulls file.

Pure: numpy, scipy, and the camera_clearance and wrist_mount modules. No Isaac, OmniGibson or pxr, so these rules are tested on this machine.

The two diagnostic variables are read by guard_settings before the simulator boots. CAMERA_GUARD_ONLY (any non-empty value) builds the scene,
plans and guards, writes the record and stops. WRIST_MOUNTS_JSON replaces the constant mounts with a mount file; it is accepted only with
CAMERA_GUARD_ONLY, so a run that makes data cannot use another mount.
"""

import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import camera_clearance as cc
import wrist_mount as wm

FRONT = "front"
WRIST_LEFT = "wrist_left"
WRIST_RIGHT = "wrist_right"
#: The wrist cameras' parent link in both arms. It is also plan_gap's knife parent, so the knife and the camera share one frame.
GRIPPER_BASE = "Gripper_Base_v1_1"
#: The parts of each wrist camera's own mount body, by name. Empty until research 1 names them: then every part stays in the measurement.
#: The front camera has no mount body of its own.
OWN_MOUNT_PARTS = {WRIST_LEFT: (), WRIST_RIGHT: ()}
ENV_GUARD_ONLY = "CAMERA_GUARD_ONLY"
ENV_MOUNTS_JSON = "WRIST_MOUNTS_JSON"
POINTS_PER_CAMERA = 10  # camera_clearance.camera_points: the eye and the nine points of the near plane


def guard_settings(environ):
    """The two diagnostic variables of the guard, read from environ before anything boots.

    Args:
        environ: a mapping of environment variables (os.environ in the runner).

    Returns:
        dict: "guard_only" (bool: CAMERA_GUARD_ONLY holds a non-empty value), "guard_only_value" (its text, "" when unset), and
        "wrist_mounts_json" (the path, or None when WRIST_MOUNTS_JSON is unset or empty).

    Raises:
        ValueError: with a message that starts "refused:", when WRIST_MOUNTS_JSON is set without CAMERA_GUARD_ONLY.
    """
    only = str(environ.get(ENV_GUARD_ONLY) or "").strip()
    path = str(environ.get(ENV_MOUNTS_JSON) or "").strip()
    if path and not only:
        raise ValueError(f"refused: {ENV_MOUNTS_JSON} is accepted only with {ENV_GUARD_ONLY}; a run that makes data keeps the constant mounts")
    return {"guard_only": bool(only), "guard_only_value": only, "wrist_mounts_json": path or None}


def measured_parts(camera, link_names, own=None):
    """The link names a camera is measured against: all of them but the parts of its own mount body.

    The exclusion is per camera. Another camera's body names are not dropped for this one, so they stay in (the coordinator's rule, 11-14).

    Args:
        camera: the camera's name (FRONT, WRIST_LEFT or WRIST_RIGHT).
        link_names: every link name the arms' clearance measures.
        own: {camera: names of its own mount body}; OWN_MOUNT_PARTS when None.

    Returns:
        list: the names in their order, without the camera's own names.
    """
    own = OWN_MOUNT_PARTS if own is None else own
    drop = set(own.get(camera, ()))
    return [name for name in link_names if name not in drop]


class ArmClearance:
    """The arm callback of camera_clearance.check_steps: the least distance from a camera's points to the two arms and the knife at one step.

    At a step the right arm's knife is measured with the right arm, and both arms' links with the camera's own mount body left out. The distance
    is the smaller of the two sides; ties go to the left arm, as the first of the two. The label is "left:<link>" or "right:<link>", and the knife's
    parts carry their own names (knife_blade, knife_bolster, knife_handle).

    Args:
        clearance: exact_clearance.ExactClearance (the union shape) of the two arms.
        poses_by_step: one (PL, PR, knife) per physics step, as plan_gap.arm_poses_and_knife gives them (PL and PR are link pose dicts).
        own: {camera: its own mount body's part names}; OWN_MOUNT_PARTS when None.
        clock: a zero-argument clock in seconds (time.perf_counter by default; a test passes its own).

    Attributes:
        calls: how many times the callback was called.
        seconds: the callback's total time on the clock.
    """

    def __init__(self, clearance, poses_by_step, own=None, clock=time.perf_counter):
        self._clearance = clearance
        self._poses = list(poses_by_step)
        self._own = OWN_MOUNT_PARTS if own is None else own
        self._clock = clock
        self._names = {}
        self.calls = 0
        self.seconds = 0.0

    def __call__(self, step, camera, points):
        """(distance_m, label) of the nearest arm or knife part, or None when no part is placed at this step (check_steps' contract)."""
        t0 = self._clock()
        if camera not in self._names:
            self._names[camera] = measured_parts(camera, list(self._clearance.links), self._own)
        names = self._names[camera]
        PL, PR, knife = self._poses[step]
        dl, left_name, _ = self._clearance.distance_to_convex(PL, points, parts=names)
        dr, right_name, _ = self._clearance.distance_to_convex(PR, points, parts=names, knife_pose=knife)
        self.calls += 1
        self.seconds += self._clock() - t0
        d, label = min([(dl, f"left:{left_name}"), (dr, f"right:{right_name}")], key=lambda candidate: candidate[0])
        return None if not np.isfinite(d) else (float(d), label)


def wrist_points(arm_links_by_step, mount, focal_px, width, height):
    """(S, 10, 3): one wrist camera's points at every step, from its arm's Gripper_Base pose and its fixed mount.

    The pose is the one wrist_mount.world_pose gives: the eye is the Gripper_Base origin plus the rotated t_G_cam, and the camera's rotation is
    the Gripper_Base rotation times R_G_cam. The points are camera_clearance.camera_points', so row 0 is the eye.

    Args:
        arm_links_by_step: one {link name: 4x4 pose} per step, for the arm this camera is mounted on.
        mount: the fixed mount, a dict with t_G_cam (3,) and R_G_cam (3, 3).
        focal_px: the camera's focal length in pixels.
        width, height: the image size in pixels.

    Returns:
        np.ndarray: (len(arm_links_by_step), 10, 3) in metres.
    """
    out = np.empty((len(arm_links_by_step), POINTS_PER_CAMERA, 3))
    for s, links in enumerate(arm_links_by_step):
        G = np.asarray(links[GRIPPER_BASE], dtype=float)
        pos, quat = wm.world_pose(G[:3, 3], G[:3, :3], mount)
        out[s] = cc.camera_points(pos, Rot.from_quat(quat).as_matrix(), focal_px, width, height)
    return out


def check_variant(name, arm_poses, *, front, mounts, wrist_focal_px, phases, static, clearance, width, height,
                  required_mm=cc.CAMERA_CLEARANCE_MM, steps_per_tick=12, clock=time.perf_counter):
    """One variant's guard: all three cameras at every physics step, against the static surfaces and the arms (camera_clearance.check_steps).

    Args:
        name: "top" or "bound"; the result is keyed by it.
        arm_poses: one (PL, PR, knife) per physics step, from plan_gap.arm_poses_and_knife (len = len(phases) * steps_per_tick).
        front: (eye (3,), rotation (3, 3) with columns x, y, z, focal_px) of the fixed front camera.
        mounts: {WRIST_LEFT: mount, WRIST_RIGHT: mount}, each a dict with t_G_cam and R_G_cam.
        wrist_focal_px: {WRIST_LEFT: focal_px, WRIST_RIGHT: focal_px}, each wrist camera's focal length in pixels (its own aperture).
        phases: the stage name of each tick, one per tick of the variant's plan.
        static: camera_clearance.StaticSurfaces, or None when only the arms are measured.
        clearance: exact_clearance.ExactClearance (union) of the two arms.
        width, height: the image size in pixels.
        required_mm: the clearance every point must keep (20 mm).
        steps_per_tick: physics steps per tick (12).
        clock: the clock for the seconds record.

    Returns:
        dict: "name", "check" (camera_clearance.check_steps' result), and "seconds" ({"total", "arm_callback", "arm_calls"}).

    Raises:
        ValueError: when the steps do not match the ticks, or camera_clearance refuses its input.
    """
    phases = [str(p) for p in phases]
    if len(arm_poses) != len(phases) * steps_per_tick:
        raise ValueError(f"{name}: {len(arm_poses)} physics steps for {len(phases)} ticks of {steps_per_tick} steps")
    t0 = clock()
    eye, R, front_focal = front
    points = {
        FRONT: cc.camera_points(np.asarray(eye, dtype=float), np.asarray(R, dtype=float), front_focal, width, height)[None],
        WRIST_LEFT: wrist_points([p[0] for p in arm_poses], mounts[WRIST_LEFT], wrist_focal_px[WRIST_LEFT], width, height),
        WRIST_RIGHT: wrist_points([p[1] for p in arm_poses], mounts[WRIST_RIGHT], wrist_focal_px[WRIST_RIGHT], width, height),
    }
    arms = ArmClearance(clearance, arm_poses, clock=clock)
    check = cc.check_steps(points, phases, static=static, arm_distance=arms, required_mm=required_mm, steps_per_tick=steps_per_tick)
    return {"name": name, "check": check,
            "seconds": {"total": float(clock() - t0), "arm_callback": float(arms.seconds), "arm_calls": int(arms.calls)}}


def variant_record(result):
    """One variant's json record: check_steps' fields, and its seconds."""
    return {**result["check"], "seconds": dict(result["seconds"])}


def refusal_detail(result):
    """The detail of a camera_clearance refusal: the first bad point (empty for a step that is too large), the variant, and the reason."""
    check = result["check"]
    return {**(check["first_bad"] or {}), "variant": result["name"], "reason": check["reason"], "required_mm": check["required_mm"],
            "max_eye_step_mm": check["max_eye_step_mm"]}


def mount_record(left, right, source, sha256, file_override):
    """The mounts a guard used, for its record: where they came from, their hash, and the two T_G_cam as the runner's constants state them."""
    def side(mount):
        return {"position_m": np.asarray(mount["t_G_cam"], dtype=float).tolist(),
                "rotation_matrix": np.asarray(mount["R_G_cam"], dtype=float).tolist()}
    return {"source": str(source), "sha256": str(sha256), "file_override": bool(file_override),
            "left_T_G_cam": side(left), "right_T_G_cam": side(right)}


def guard_record(name, results, *, surfaces, mounts, required_mm=cc.CAMERA_CLEARANCE_MM, guard_only=None, error=None):
    """The guard's record: every variant's check, the surfaces read, the mounts used, the seconds, and the verdict.

    The record is JSON-ready (plain Python types). It is the episode's meta["camera_guard"] on a run that makes data, and the body of
    camera_guard_<name>.json on a CAMERA_GUARD_ONLY run.

    Args:
        name: the episode's name.
        results: the check_variant results that ran, in order.
        surfaces: scene_surfaces' record of the surfaces read (None when reading failed).
        mounts: mount_record's dict.
        required_mm: the clearance the guard required.
        guard_only: the text of CAMERA_GUARD_ONLY on a guard-only run, else None.
        error: the text of the exception the guard raised, or None.

    Returns:
        dict: "name", "ok" (every variant that ran passed, none raised, and at least one ran), "required_mm", "variants" (by name), "seconds"
        ({"total", "arm_callback", "arm_calls"} summed over the variants), "surfaces", "mounts", "own_mount_parts", "guard_only", "error".
    """
    seconds = {"total": float(sum(r["seconds"]["total"] for r in results)),
               "arm_callback": float(sum(r["seconds"]["arm_callback"] for r in results)),
               "arm_calls": int(sum(r["seconds"]["arm_calls"] for r in results))}
    return {"name": str(name), "ok": bool(results) and error is None and all(r["check"]["ok"] for r in results),
            "required_mm": float(required_mm), "variants": {r["name"]: variant_record(r) for r in results}, "seconds": seconds,
            "surfaces": surfaces, "mounts": mounts,
            "own_mount_parts": {camera: list(parts) for camera, parts in OWN_MOUNT_PARTS.items()},
            "guard_only": guard_only, "error": error}
