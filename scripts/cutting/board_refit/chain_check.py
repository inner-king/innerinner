# SPDX-License-Identifier: Apache-2.0
"""CPU end-to-end check of a kitchen scene for the tofu generator, run on an original scene and on a refit one.

The chain is tofu_policy_episodes.main's with --robot-side stage14 --food-on-board --level-board: load_reconstruction,
fit_food (the food's mask and size on the frame), the robot-facing ``across`` (read before the board moves, as the generator
does), level_board, then put_on_board with the board's top. It reads the scenes and writes a JSON record per scene; it does
not boot the simulator. Two records are compared field by field: the food's fit should match, and only the board-dependent
fields should differ.

Usage (repo on PYTHONPATH, simfoundry environment):
    python chain_check.py --scene <original scene> --scene <refit scene> --size 1920 1440 --out <record.json>
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import tofu_og_cut as T
import tofu_policy_episodes as E
from simfoundry.cutting.real2sim import fit_food, load_reconstruction, stage5_mask


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def chain(scene, size):
    scene = Path(scene)
    rec = load_reconstruction(scene)
    reg = json.loads((scene / T.SCENE_JSON).read_text())["state"]["registry"]["object_registry"]
    food, board = rec.find("tofu"), rec.find("board")
    mask = stage5_mask(scene, food.name, size)
    fitted = fit_food(rec, size, board="board", shape="box", fit=True)
    out = {"food_mask": {"sha256": _digest(mask), "pixels": int(mask.sum()),
                         "centroid_px": np.argwhere(mask).mean(axis=0).tolist()},
           "fit": {"shape_centre_m": fitted.shape.vertices.mean(axis=0).tolist(),
                   "shape_extent_m": np.ptp(fitted.shape.vertices, axis=0).tolist(),
                   "block_size_m": list(map(float, fitted.placement.block_size)),
                   "yaw_rad": float(fitted.placement.yaw), "corner_m": list(map(float, fitted.placement.corner)),
                   "board_z_m": float(fitted.board_z), "board_z_mesh_m": float(fitted.board_z_mesh)}}
    # the generator reads the robot-facing vector before level_board moves the board
    r0 = np.asarray(reg["robot0"]["root_link"]["pos"], float)
    target = board.mesh.vertices.mean(axis=0)
    facing = (target[:2] - r0[:2]) / np.linalg.norm(target[:2] - r0[:2])
    across = np.array([-facing[1], facing[0]])
    pos, quat = E.level_board(rec, reg)
    top = float(board.mesh.vertices[:, 2].max())
    put = E.put_on_board(rec, fitted, across, board_z=top)
    q = np.asarray(quat, float)
    q = -q if q[3] < 0 else q  # q and -q are one rotation; stored with w >= 0 so the comparison is of rotations
    out["level_board"] = {"pos_m": list(map(float, pos)), "quat_xyzw": list(map(float, q)),
                          "board_bounds_min_m": board.mesh.vertices.min(axis=0).tolist(),
                          "board_bounds_max_m": board.mesh.vertices.max(axis=0).tolist()}
    out["across"] = across.tolist()
    out["put_on_board"] = {"board_z_m": float(put.board_z), "yaw_rad": float(put.placement.yaw),
                           "corner_m": list(map(float, put.placement.corner)), "top_m": top}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, action="append", required=True, help="two scenes: the original, then the refit one")
    ap.add_argument("--size", type=int, nargs=2, required=True, metavar=("W", "H"), help="the frame's size the scene was built from")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if len(args.scene) != 2:
        raise SystemExit("give exactly two --scene arguments: the original, then the refit scene")
    records = {str(s): chain(s, tuple(args.size)) for s in args.scene}
    original, refit = (records[str(s)] for s in args.scene)
    report = {"original": str(args.scene[0]), "refit": str(args.scene[1]), "size": args.size,
              "records": records, "differences": {}}

    def walk(a, b, path=""):
        """Records every leaf that differs: numbers within 1e-9, everything else exactly."""
        if isinstance(a, dict):
            for k in a:
                walk(a[k], b[k], f"{path}.{k}" if path else k)
        elif isinstance(a, list) and a and all(isinstance(x, (int, float)) for x in a):
            if not np.allclose(a, b, rtol=0, atol=1e-9):
                report["differences"][path] = [a, b]
        elif isinstance(a, list):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(a, (int, float)) and not isinstance(a, bool):
            if not np.isclose(a, b, rtol=0, atol=1e-9):
                report["differences"][path] = [a, b]
        elif a != b:
            report["differences"][path] = [a, b]

    walk(original, refit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    for k in sorted(report["differences"]):
        a, b = report["differences"][k]
        print("DIFF", k, a, "->", b)
    print(f"{len(report['differences'])} differing fields; record written to {args.out}")


if __name__ == "__main__":
    main()
