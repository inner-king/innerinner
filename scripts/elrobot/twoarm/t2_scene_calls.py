# SPDX-License-Identifier: Apache-2.0
"""The T2 kitchen scene as an ordered list of calls (EPISODE_T2_SCENE_APPLY.md, sections 1–9): the kitchen plan of t2_kitchen.kitchen_plan turned
into what the runner does, in order. Pure: no simulator, no file is written, and the scene JSON passed in is not changed.

The runner runs the list with the OmniGibson calls (thin, a first GPU run's check, G1). The list's order is the document's:
  1. the three removed objects (RUNNER_REMOVES) leave the scene JSON;
  2. the cutting board's pose is edited in the JSON: levelled by its own shape (level_board_pose), its recorded yaw kept;
  3. the scene is loaded from the edited JSON: the kept objects, each with its own collision flag from the JSON (nothing decided here);
  4. the cart and the two pedestals are added as boxes (collision on);
  5. the two ElRobots are placed on the pedestals' tops (the plan's bases, identity turn);
  6. the start guards (background, the kept names, the removed names, the robot bases), which the runner checks before physics.

Every repositioned or restored object gets zero velocities: a state saved while the simulator was paused carries live velocities, and replayed
against a placed pose they make the objects drift (AGENTS.md rule 3).
"""

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import t2_asset_guard as G

BACKGROUND = "mesh_background_0"  # the kitchen scene's background object (visual-only); category mesh_background
BOARD_NAME = "iter_1"  # the cutting board; the plan's "board" entry names it too
QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)  # XYZW
#: The kept props are fixed bodies in the simulator (DESIGN 503 and 510: the cutting board is a fixed body, as the T1 board is a fixed box). A
#: dynamic prop fell 1.0–1.8 m at the camera guard of 2708ea2 (review_codelead_1114/PROPS_FELL_T2_ko.md): nothing held it, the only collision
#: bodies being the cart and the pedestals. The edit is made in memory (the scene file and every USD stay byte-identical).
FIXED_REASON = "kept props are fixed bodies (DESIGN 503, 510; PROPS_FELL_T2_ko.md)"


BOARD_USD_SHA256 = "83792476498e8f387e43cc660e078f0e16846d7a094386d3b7a50a32b2935dfd"  # the cutting board's ysnvwn.usd (s13_usd), pinned
BOARD_SHAPE_FILE = Path(__file__).resolve().parent / "board_shape_ysnvwn.json"


def load_board_shape(path=BOARD_SHAPE_FILE):
    """The board's shape summary (board_shape_extract.py) as arrays, after its pin: the USD's sha256 must be BOARD_USD_SHA256.

    Returns:
        dict with the visual mesh's centroid (3,), cov (3, 3) and hull (M, 3) at the top level (what level_board_pose reads: P3 levels with the
        visual mesh alone), and collision_points (58, 3) of the collision mesh (what the 6c check reads). The asset frame.

    Raises:
        ValueError: the summary was made from another asset.
    """
    import json
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if d["usd_sha256"] != BOARD_USD_SHA256:
        raise ValueError(f"the board shape was extracted from {d['usd_sha256'][:16]}..., pinned {BOARD_USD_SHA256[:16]}...")
    vis = d["visual"]
    return {"centroid": np.asarray(vis["centroid"], dtype=float), "cov": np.asarray(vis["cov"], dtype=float),
            "hull": np.asarray(vis["hull"], dtype=float),
            "collision_points": np.asarray(d["collision"]["points"], dtype=float)}


def level_board_pose(pos, ori_xyzw, shape):
    """The board's pose with its thinnest direction vertical and its bottom on z = 0: P3's rule (tofu_policy_episodes.level_board), applied to the
    board's vertices as they sit in the world (the recorded pose).

    The normal is the thinnest principal direction of the board (the covariance's smallest eigenvector, which is the PCA of its vertices in the
    world too, since the world is the asset turned by the recorded pose), taken on the side that points up in the world (P3's n[2] >= 0, applied
    to the world normal: the sign of the asset normal would turn the board nearly over). The turn that makes the normal vertical is the smallest
    one (Rodrigues); P3 stops there. The board's centroid stays where it was in x and y, and the bottom goes to z = 0 (the lowest point is a hull
    vertex). The thickness is unchanged: the board's scale is not touched (P3 undoes its z scale for this board).

    Args:
        pos: the board root's position [m], world (the kitchen frame).
        ori_xyzw: the board root's orientation (XYZW).
        shape: load_board_shape() (centroid, cov, hull, in the asset frame).

    Returns:
        (pos_new (3,), ori_new (4,) XYZW).
    """
    p = np.asarray(pos, dtype=float)
    R0 = Rot.from_quat(np.asarray(ori_xyzw, dtype=float)).as_matrix()
    c_local = np.asarray(shape["centroid"], dtype=float)
    H = np.asarray(shape["hull"], dtype=float)
    _w, vecs = np.linalg.eigh(np.asarray(shape["cov"], dtype=float))
    n = vecs[:, 0]  # the thinnest direction (eigenvalues in ascending order)
    if (R0 @ n)[2] < 0.0:
        n = -n
    nw = R0 @ n
    k = np.cross(nw, [0.0, 0.0, 1.0])
    s, c = float(np.linalg.norm(k)), float(nw[2])
    if s < 1e-12:
        R_A = np.eye(3)
    else:
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]]) / s
        R_A = np.eye(3) + s * K + (1.0 - c) * K @ K
    R_full = R_A @ R0
    c_world = p + R0 @ c_local  # the centroid before, in the world
    xy = c_world[:2] - (R_full @ c_local)[:2]  # the same centroid in x and y after the turn
    z = -float((R_full @ H.T)[2].min())  # the bottom on z = 0 (the lowest point is a hull vertex)
    pos_new = np.array([xy[0], xy[1], z], dtype=float)
    return pos_new, Rot.from_matrix(R_full).as_quat()


def board_top(pos, ori_xyzw, shape):
    """The highest world z of the board at a pose [m] (its top: the 11.044 mm check of section 5 and 9)."""
    R = Rot.from_quat(np.asarray(ori_xyzw, dtype=float)).as_matrix()
    H = np.asarray(shape["hull"], dtype=float)
    return float((R @ H.T)[2].max() + np.asarray(pos, dtype=float)[2])


def _scene_object(name, entry, pos, ori):
    args = entry.get("args", {})
    visual_only = bool(args.get("visual_only", False))
    out = {"op": "scene_object", "name": name, "class_name": entry.get("class_name"), "category": args.get("category"),
           "visual_only": visual_only, "collision": not visual_only, "fixed_base": bool(args.get("fixed_base", False)),
           "pos": [float(v) for v in pos], "ori": [float(v) for v in ori], "zero_velocity": True}
    if entry.get("class_name") == "USDObject":
        out["usd_rel"] = args.get("usd_path")  # relative to the scene's folder (the background's)
    else:
        out["dataset"] = {k: args.get(k) for k in ("dataset_name", "category", "model")}
    return out


def scene_calls(plan, scene_doc, board_shape):
    """The ordered calls of the T2 kitchen scene (sections 1–9 of the design document).

    Args:
        plan: the dict of t2_kitchen.kitchen_plan (removed, kept, poses, board, boxes, robots).
        scene_doc: the kitchen scene's JSON as loaded (its own flags are read from it; it is not changed).
        board_shape: load_board_shape() (the board's shape summary, pinned by its USD).

    Returns:
        a list of dicts, each with "op" and its fields; the ops are "remove", "json_board_pose", "scene_object", "json_fixed_base", "add_box", "place_robot",
        "guard". Velocities are zero wherever an object is repositioned or restored.

    Raises:
        ValueError: the kept names are not the scene's objects that are not removed (the plan and the JSON disagree).
    """
    init = scene_doc["objects_info"]["init_info"]
    calls = []
    for name in plan["removed"]:
        calls.append({"op": "remove", "name": name, "reason": "RUNNER_REMOVES"})
    board = plan["board"]
    pos_b, ori_b = level_board_pose(board["pos"], board["ori"], board_shape)
    calls.append({"op": "json_board_pose", "name": board["name"], "pos": [float(v) for v in pos_b], "ori": [float(v) for v in ori_b],
                  "zero_velocity": True, "scale": "unchanged", "moved_by_board_move_m": [float(v) for v in board["moved_by"]]})
    expected = [n for n in init if n not in G.RUNNER_REMOVES]
    if expected != list(plan["kept"]):
        raise ValueError(f"the kept names {plan['kept']} are not the scene's objects that are not removed {expected}")
    for name in plan["kept"]:
        if name == board["name"]:
            calls.append(_scene_object(name, init[name], pos_b, ori_b))
        else:
            pos, ori = plan["poses"][name]
            calls.append(_scene_object(name, init[name], pos, ori))
    for name in plan["kept"]:
        if name == BACKGROUND:
            continue  # the background stays visual-only and collision-free (G1 5d): it is not a prop
        pos, ori = (pos_b, ori_b) if name == board["name"] else plan["poses"][name]
        calls.append({"op": "json_fixed_base", "name": name, "fixed_base": True, "pos": [float(v) for v in pos],
                      "ori": [float(v) for v in ori], "zero_velocity": True, "reason": FIXED_REASON})
    for box in plan["boxes"]:
        calls.append({"op": "add_box", "name": box["name"], "centre": list(box["centre_m"]), "size": list(box["size_m"]),
                      "collision": bool(box["collision"]), "zero_velocity": True})
    for side in ("left", "right"):
        r = plan["robots"][side]
        calls.append({"op": "place_robot", "side": side, "base": [float(v) for v in r["base_kitchen"]],
                      "quat_xyzw": list(QUAT_IDENTITY), "zero_velocity": True})
    calls.append({"op": "guard", "kind": "background", "name": BACKGROUND, "visual_only": True})
    calls.append({"op": "guard", "kind": "kept_names", "names": list(plan["kept"])})
    calls.append({"op": "guard", "kind": "removed_names", "names": sorted(G.RUNNER_REMOVES)})
    calls.append({"op": "guard", "kind": "robot_bases", "tolerance_m": 1e-4})
    return calls
