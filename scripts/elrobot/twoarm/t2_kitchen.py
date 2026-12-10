# SPDX-License-Identifier: Apache-2.0
"""The T2 kitchen scene as data (W5-2, the scene glue): what the runner does to research 3's kitchen scene, and where the T2 objects go.

The kitchen scene (lidar_kitchen_full_lidar) keeps its own objects and its background. The T2 build removes the Franka arm, the knife
and the tofu box (t2_asset_guard.RUNNER_REMOVES); moves the cutting board 80 mm toward the cart (research 1's board move: the board's
pose is in its record, pinned by sha256); places the cart and the two pedestals (t2_runtime.kitchen_boxes, coder 1's); puts the two
no-knife ElRobots on the pedestals' tops; and places the tofu's centre (the tofu is MPM particles, not a PhysX object).

This module only computes the plan. It starts no simulator and changes no file; the runner applies the plan with the OmniGibson calls.
Frames: the kitchen is the scene's frame; the rig is the layout's. The rig is the kitchen shifted by RigKitchen.t, with no turn.
"""

import hashlib, os
import json
from pathlib import Path

import numpy as np

import arm_ik as ik
import t2_asset_guard as G
import t2_layout as L
import t2_runtime as R

BOARD = "iter_1"  # the cutting board (ysnvwn), in the scene's objects; research 1's board move pulled it
BOARD_MOVE_M = (0.0, -0.08, 0.0)  # 80 mm toward the cart: the board record's moved_by_board_move_py_m (checked against the scene below)
CART_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_20261114/cart_D020.json'))
CART_SHA256 = "1a42ad82becf6a9f03f8d1850b65f717e80896dd6aa752afafb7bbafb17527b1"
BOARD_RECORD = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/board_move_20261114/objects_world_board_minus80mm.npz'))
BOARD_RECORD_SHA256 = "1034e9c34de5f2b925921af9e84739800e870c0583d59730267a8329275ac61b"
SCENE_FILE = Path(G.KITCHEN_SCENE) / "s14_og" / "reconstructed_og_scene.json"
SCENE_FILE_SHA256 = "a6450d612624d03cb29f88ea86f248bd0186a5464ec9a06a03deb854ce47b4f0"
QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)  # XYZW; the rig has no turn


class KitchenError(ValueError):
    """A pinned file that differs from its pin, or a record that disagrees with the scene it moves."""


def _read_pinned(path, sha256):
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise KitchenError(f"{path} has sha256 {got}, pinned {sha256}")
    return raw


def scene_init_order(scene_doc):
    """The scene's object names in their init order (the order the asset guard reads them in)."""
    return list(scene_doc["objects_info"]["init_info"].keys())


def scene_root_pose(scene_doc, name):
    """The object's root pose in the scene: (pos, ori XYZW)."""
    rl = scene_doc["state"]["registry"]["object_registry"][name]["root_link"]
    return np.asarray(rl["pos"], dtype=float), np.asarray(rl["ori"], dtype=float)


def board_record(path=BOARD_RECORD, sha256=BOARD_RECORD_SHA256):
    """The cutting board's pose as research 1's board move wrote it: (pos, ori XYZW, moved_by, levelled)."""
    _read_pinned(path, sha256)  # the pin is checked on the file's bytes first
    info = json.loads(str(np.load(path, allow_pickle=True)["info"]))
    rec = info["objects"][BOARD]
    return (np.asarray(rec["pose_pos"], dtype=float), np.asarray(rec["pose_ori"], dtype=float),
            np.asarray(rec["moved_by_board_move_py_m"], dtype=float), bool(rec.get("levelled", False)))


def kitchen_plan(layout, cart=CART_FILE, scene=SCENE_FILE, record=BOARD_RECORD):
    """The T2 scene's plan in the kitchen frame, from the pinned files.

    Args:
        layout: the pinned layout dict (t2_layout.load_pinned_layout()[0]).
        cart: the cart file's path (its sha256 is checked).
        scene: the kitchen scene's reconstructed_og_scene.json (its sha256 is checked).
        record: research 1's board record (its sha256 is checked).

    Returns:
        dict with: "rig_t" (3,) the rig's origin in the kitchen; "removed" (the guard's list, scene order); "kept" (the other objects of the
        scene, init order, with "poses" giving each one's root pose: the board's is the record's); "board" (name, pos, ori, moved_by,
        levelled); "boxes" (the cart and the two pedestals, from t2_runtime.kitchen_boxes); "robots" (left and right: the base in the
        kitchen and the identity turn); "tofu" (centre in the kitchen, yaw from the layout); "board_top_kitchen_m".

    Raises:
        KitchenError: a pinned file differs, or the board record does not agree with the scene plus the board move.
    """
    cart_raw = _read_pinned(cart, CART_SHA256)
    cart_dict = json.loads(cart_raw)
    scene_doc = json.loads(_read_pinned(scene, SCENE_FILE_SHA256))
    rig = R.RigKitchen.from_cart(cart_dict)

    order = scene_init_order(scene_doc)
    removed = [n for n in order if n in G.RUNNER_REMOVES]
    kept_names = [n for n in order if n not in G.RUNNER_REMOVES]
    if set(removed) != set(G.RUNNER_REMOVES):  # the scene's own order; the set must be the guard's list
        raise KitchenError(f"the scene's removed objects are {removed}, the guard's list is {list(G.RUNNER_REMOVES)}")

    pos_rec, ori_rec, moved, levelled = board_record(record)
    pos_s, ori_s = scene_root_pose(scene_doc, BOARD)
    # the record's pose is stored to about 2e-8 m (float32-level), so the check allows 1 micrometre
    if not np.allclose(pos_rec[:2] - pos_s[:2], np.asarray(BOARD_MOVE_M)[:2], atol=1e-6, rtol=0.0):
        raise KitchenError(f"the board record moved the board by {pos_rec[:2] - pos_s[:2]}, not {BOARD_MOVE_M[:2]}")
    if not np.allclose(moved, BOARD_MOVE_M, atol=1e-9, rtol=0.0):
        raise KitchenError(f"the record's moved_by {moved} is not the board move {BOARD_MOVE_M}")
    if not np.allclose(ori_rec, ori_s, atol=1e-12, rtol=0.0):
        raise KitchenError("the board's turn differs between the record and the scene")

    poses = {}
    for n in kept_names:
        if n == BOARD:
            poses[n] = (pos_rec.copy(), ori_rec.copy())
        else:
            poses[n] = scene_root_pose(scene_doc, n)

    tofu_rig = np.asarray(layout["tofu"]["centre_world_m"], dtype=float)
    robots = {}
    for side in ("left", "right"):
        base_rig = np.asarray(ik.BASE_WORLD_M[side], dtype=float)  # z = 0 is the pedestals' top in the rig
        robots[side] = dict(base_rig=base_rig, base_kitchen=rig.point(base_rig), quat_xyzw=np.asarray(QUAT_IDENTITY, dtype=float))

    board_top_rig = float(layout["t2_candidate"]["board_top_z_rig_m"])
    return {
        "rig_t": rig.t.copy(),
        "removed": removed,
        "kept": kept_names,
        "poses": poses,
        "board": dict(name=BOARD, pos=pos_rec.copy(), ori=ori_rec.copy(), moved_by=moved.copy(), levelled=levelled),
        "boxes": R.kitchen_boxes(cart_dict, layout),
        "robots": robots,
        "tofu": dict(centre_kitchen=rig.point(tofu_rig), yaw_deg=float(layout["tofu"]["yaw_deg"])),
        "board_top_kitchen_m": float(rig.point(np.array([0.0, 0.0, board_top_rig]))[2]),
    }


G1_POS_TOL_M = 1e-4  # 0.1 mm: the live robot base against the rig's base moved into the kitchen (G1)
G1_QUAT_TOL = 1e-6  # the base's turn: the quaternion's distance from the identity (XYZW), the rig having no turn


def check_robot_bases(live, plan, pos_tol_m=G1_POS_TOL_M, quat_tol=G1_QUAT_TOL):
    """G1: each robot base as the live scene holds it against the plan's base in the kitchen (the rig's base moved by RigKitchen).

    Args:
        live: dict side -> (pos (3,), quat XYZW (4,)) read from the live OmniGibson robot's base link, kitchen frame.
        plan: the kitchen_plan dict.

    Returns:
        dict side -> the position error [m] and the turn error (the quaternion's distance from the plan's identity).

    Raises:
        KitchenError: a side is missing, or a base is off by more than pos_tol_m or turned by more than quat_tol.
    """
    out = {}
    for side in ("left", "right"):
        if side not in live:
            raise KitchenError(f"G1: no live base for the {side} robot")
        pos, quat = live[side]
        want = plan["robots"][side]
        dp = float(np.linalg.norm(np.asarray(pos, dtype=float) - want["base_kitchen"]))
        q = np.asarray(quat, dtype=float)
        dq = float(min(np.linalg.norm(q - np.asarray(want["quat_xyzw"])), np.linalg.norm(q + np.asarray(want["quat_xyzw"]))))
        if dp > pos_tol_m or dq > quat_tol:
            raise KitchenError(f"G1: the {side} base is {dp * 1000:.4f} mm and {dq:.2e} off the plan (limits {pos_tol_m * 1000:.2f} mm, "
                               f"{quat_tol:.0e}): the run does not start")
        out[side] = dict(pos_error_m=dp, quat_error=dq)
    return out
