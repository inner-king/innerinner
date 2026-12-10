# SPDX-License-Identifier: Apache-2.0
"""One variant of the camera guard on the real kitchen mesh, on the run's own wrist path (a one-off check, not a test).

Inputs from files, no simulator:
- the arms: elrobot_kin.Robot forward kinematics over the pinned plan rows (t2_layout.load_plan_rows(64, top|bound); the top rows are
  re-timed for each allowed speed by t2_knife_path.plan_rows_for_speed, as the draft does at episode_t2.py 1156-1170);
- the wrist mounts: wrist_mount.load_pinned_fixed_mounts on the pinned file (the draft's WRIST_MOUNT_PATH);
- the kitchen frame: the cart's rig offset (t2_runtime.RigKitchen.from_cart on t2_kitchen.CART_FILE), applied to the arm poses as the draft does;
- the static surface: the kitchen background mesh (bg_tris.npy from the 0663a3e probe, its world triangles); the draft reads every visible
  gprim under /World with scene_surfaces.read_surfaces instead, so this is the background alone;
- the knife mount, the hulls of the arms (collider_hulls.npz) and the arms' exact clearance: as the draft does.
STAND-INS (the draft takes them from the simulator): the front camera's eye and focal length, and the wrist camera's focal length (the
camera record of the pinned mount file; the draft takes the aperture from the sim's camera).

Usage (with PYTHONPATH at the worktree, under systemd-run's memory cap):
    python camera_guard_real_path.py <worktree> <bg_tris.npy> <top@0.075|top@0.030|bound> [<planned_surfaces.npz> <planned_surfaces.json>]
Prints one JSON line.
"""
import json, os
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO, BG, VARIANT = sys.argv[1], sys.argv[2], sys.argv[3]
TW = REPO + "/scripts/elrobot/twoarm"
sys.path.insert(0, TW)
import camera_clearance as cc  # noqa: E402
import camera_guard_arms as cga  # noqa: E402
import elrobot_kin  # noqa: E402
import exact_clearance  # noqa: E402
import knife_mount  # noqa: E402
import plan_gap  # noqa: E402
import t2_cut_speed  # noqa: E402
import t2_kitchen  # noqa: E402
import t2_knife_path  # noqa: E402
import t2_layout  # noqa: E402
import t2_runtime  # noqa: E402
import wrist_mount as wm  # noqa: E402

CORNER = 64
IMG = 224
WRIST_FOCAL_PX = 256.06095666135235  # STAND-IN: the wrist camera's focal length (the pinned mount file's camera record)
WRIST_MOUNT_PATH = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/wrist_mounts_real_sq34_20261114/wrist_mounts.json')
WRIST_MOUNT_SHA256 = "0819a558d362ef0d655a5ac92199af1444ac64ce224d2d76f22cfbd3441dd4ef"
KNIFE_MOUNT = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json')
HULLS = TW + "/collider_hulls.npz"

t_start = time.perf_counter()
kin = elrobot_kin.Robot()
T_G_knife = knife_mount.load_knife_mount(KNIFE_MOUNT)["T"]
rig = t2_runtime.RigKitchen.from_cart(json.loads(t2_kitchen.CART_FILE.read_bytes()))
shift = np.eye(4)
shift[:3, 3] = rig.t
mounts = wm.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)
rows_top, names_top = t2_layout.load_plan_rows(CORNER, "top")
rows_bound, names_bound = t2_layout.load_plan_rows(CORNER, "bound")
if VARIANT == "bound":
    rows, names = rows_bound, names_bound
else:
    speed = float(VARIANT.split("@")[1])
    assert speed in t2_cut_speed.ALLOWED_M_S, speed
    out = t2_knife_path.plan_rows_for_speed(rows_top, names_top, speed, robot=kin, T_knife=T_G_knife)
    rows, names = out[0], (out[1] if len(out) > 1 else names_top)
steps = plan_gap.two_arm_steps(np.asarray(rows, dtype=float))
poses = [({n: shift @ M for n, M in PL.items()}, {n: shift @ M for n, M in PR.items()}, shift @ K)
         for PL, PR, K in (plan_gap.arm_poses_and_knife(kin, row, T_G_knife) for row in steps)]

# the kitchen's background, the only static surface here (the draft reads every visible gprim of the stage instead)
tris = np.load(BG)
# the planned scene (camera_guard_planned_scene.py build: an npz of surfaces and its json of names) when given, else the background alone
SCENE = sys.argv[4] if len(sys.argv) > 4 else None
if SCENE:
    surface_names = json.loads(Path(sys.argv[5]).read_text(encoding="utf-8"))["names"]
    with np.load(SCENE) as z:
        soups = {n: z[f"s{i:03d}"] for i, n in enumerate(surface_names)}
else:
    soups = {"mesh_background_0": tris}
static = cc.StaticSurfaces(soups)

# STAND-IN front camera: 0.8 m in front of the table centre, looking at it (the draft takes the eye from a simulator tool point)
V = tris.reshape(-1, 3)
h, e = np.histogram(V[:, 2], bins=200)
zt = 0.5 * (e[h.argmax()] + e[h.argmax() + 1])
sel = V[np.abs(V[:, 2] - zt) < 0.01]
centre = np.array([np.median(sel[:, 0]), np.median(sel[:, 1]), zt])
eye = centre + np.array([0.0, -0.8, 0.8])
z_ax = (eye - centre) / np.linalg.norm(eye - centre)
x_ax = np.cross([0.0, 0.0, 1.0], z_ax)
x_ax /= np.linalg.norm(x_ax)
y_ax = np.cross(z_ax, x_ax)
R_front = np.c_[x_ax, y_ax, z_ax]
front = (eye, R_front, WRIST_FOCAL_PX)

# where the arms are, in the mesh's frame: the gripper bases and the wrist eyes (the scene frame check, before the guard runs)
G = np.array([p[0][cga.GRIPPER_BASE][:3, 3] for p in poses])
clearance = exact_clearance.ExactClearance(HULLS, T_G_knife=T_G_knife)
setup_s = time.perf_counter() - t_start

# the static surfaces alone, exact within an explicit pad (argv[6], metres; the arms are left out): the guard's own points, built as check_variant
# (a pad of a few hundred mm keeps the static queries bounded; at 0.5 m a block keeps the whole scene and exhausts the 10 GB cap, so keep it small)
# builds them, so the static minimum is a value and not a beyond-the-pad flag (the default pad is 70 mm, so a planned-pose minimum above it reads beyond)
EXACT_PAD = float(sys.argv[6]) if len(sys.argv) > 6 else None
if EXACT_PAD is not None:
    points = {
        cga.FRONT: cc.camera_points(np.asarray(front[0], dtype=float), np.asarray(front[1], dtype=float), front[2], IMG, IMG)[None],
        cga.WRIST_LEFT: cga.wrist_points([p[0] for p in poses], mounts["left"], WRIST_FOCAL_PX, IMG, IMG),
        cga.WRIST_RIGHT: cga.wrist_points([p[1] for p in poses], mounts["right"], WRIST_FOCAL_PX, IMG, IMG),
    }
    t0 = time.perf_counter()
    chk = cc.check_steps(points, names, static=static, static_pad_m=EXACT_PAD, static_chunk_steps=cc.STATIC_CHUNK_STEPS)
    wall = time.perf_counter() - t0
    print(json.dumps({"variant": VARIANT, "static_only": True, "exact_pad_mm": EXACT_PAD * 1000.0, "check_s": round(wall, 2),
                      "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                      "static_argmin": chk["static_argmin"], "per_camera_static_min_mm": chk["per_camera_static_min_mm"],
                      "per_camera_static_status": chk["per_camera_static_status"], "steps": len(poses),
                      "surfaces": len(soups), "surface_triangles": int(sum(len(v) for v in soups.values()))}), flush=True)
    raise SystemExit(0)
t0 = time.perf_counter()
result = cga.check_variant(VARIANT, poses, front=front,
                           mounts={cga.WRIST_LEFT: mounts["left"], cga.WRIST_RIGHT: mounts["right"]},
                           wrist_focal_px={cga.WRIST_LEFT: WRIST_FOCAL_PX, cga.WRIST_RIGHT: WRIST_FOCAL_PX},
                           phases=names, static=static, clearance=clearance, width=IMG, height=IMG)
wall = time.perf_counter() - t0
chk = result["check"]
print(json.dumps({
    "variant": VARIANT, "steps": len(poses), "triangles": int(len(tris)),
    "setup_s": round(setup_s, 2), "check_s": round(wall, 2), "seconds": {k: round(v, 2) for k, v in result["seconds"].items()},
    "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
    "ok": chk["ok"], "reason": chk["reason"], "min_clearance_mm": chk["min_clearance_mm"], "min_exact": chk["min_exact"],
    "static_argmin": chk["static_argmin"], "per_camera_static_min_mm": chk["per_camera_static_min_mm"],
    "per_camera_static_status": chk["per_camera_static_status"], "arm_argmin": chk["arm_argmin"],
    "per_camera_arm_min_mm": chk["per_camera_arm_min_mm"], "surfaces": len(soups), "surface_triangles": int(sum(len(v) for v in soups.values())),
    "max_eye_step_mm": round(chk["max_eye_step_mm"], 3), "steps_below": chk["steps_below"],
    "gripper_base_xyz_min": np.round(G.min(axis=0), 3).tolist(), "gripper_base_xyz_max": np.round(G.max(axis=0), 3).tolist(),
    "mesh_xyz_min": np.round(V.min(axis=0), 3).tolist(), "mesh_xyz_max": np.round(V.max(axis=0), 3).tolist(),
    "table_z": round(float(zt), 4), "table_centre_xy": np.round(centre[:2], 3).tolist(),
    "gripper_base_xy_centroid": np.round(G[:, :2].mean(axis=0), 3).tolist(),
    "gripper_base_z_above_table_min_max": [round(float(G[:, 2].min() - zt), 3), round(float(G[:, 2].max() - zt), 3)],
    "front_eye": np.round(eye, 3).tolist(), "wrist_focal_px_stand_in": WRIST_FOCAL_PX,
}), flush=True)
