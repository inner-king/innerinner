# SPDX-License-Identifier: Apache-2.0
"""Writes the refit board into a copy of a kitchen scene (the source is only read).

The copy takes every file of the source scene, as real copies (no hard links), because the runner reads more than the
reconstruction's JSON and poses: fit_food reads the stage-5 removal masks under s5_scene, and a copy without them fails
the run. Only the board's values change: its scale in the scene JSON, its root pose in the JSON's state, the two pose
files (settled_poses.json, pb_scene_poses.json) and its velocities (zero: rule 3 of AGENTS.md). Every other value is copied
as it is; ``changes.json`` lists what changed, and a test checks it.

Usage: write_boardfit_scene.py --source <scene dir> --report <refit.json> --out <new scene dir>
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import board_pose as P
import trimesh

BOARD = "iter_1"
BOARD_OBJ = "s11_sim/objects/cutting_board/ysnvwn/urdf/shape/visual/cutting_board_ysnvwn_link_textured_mesh.obj"


def copy_scene(source, out):
    """Copies every file of the source scene into ``out``. shutil.copy2 writes new files, so no hard link is kept."""
    shutil.copytree(source, out, copy_function=shutil.copy2, dirs_exist_ok=True)


def board_transform(source, report):
    """(scale (3,), R (3x3) world rotation, root position (3,)) of the refit board, from the report and the source mesh."""
    verts = np.asarray(trimesh.load(Path(source) / BOARD_OBJ, process=False, force="mesh").vertices, float)
    s = np.asarray(report["scale"], float)
    R = np.asarray(report["R_world"], float)
    placed = P.place(verts, s, R, report["centre_xy"], z_bottom=0.0)
    unshifted = (verts * s[None, :]) @ R.T
    pos = (placed - unshifted).mean(axis=0)
    return s, R, pos, placed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = json.loads(args.report.read_text())
    s, R, pos, placed = board_transform(args.source, report)
    quat = Rot.from_matrix(R).as_quat().tolist()  # xyzw
    copy_scene(args.source, args.out)

    changes = {}
    j_path = args.out / "s14_og" / "reconstructed_og_scene.json"
    j = json.loads(j_path.read_text(encoding="utf-8"))
    entry = j["objects_info"]["init_info"][BOARD]["args"]
    changes["objects_info.init_info.%s.args.scale" % BOARD] = [entry.get("scale"), s.tolist()]
    entry["scale"] = s.tolist()
    rl = j["state"]["registry"]["object_registry"][BOARD]["root_link"]
    changes["state.registry.object_registry.%s.root_link.pos" % BOARD] = [rl.get("pos"), pos.tolist()]
    changes["state.registry.object_registry.%s.root_link.ori" % BOARD] = [rl.get("ori"), quat]
    rl["pos"], rl["ori"] = pos.tolist(), quat
    for key in ("lin_vel", "ang_vel"):
        if key in rl:
            changes[f"state.registry.object_registry.{BOARD}.root_link.{key}"] = [rl[key], [0.0, 0.0, 0.0]]
            rl[key] = [0.0, 0.0, 0.0]
    j_path.write_text(json.dumps(j, indent=1), encoding="utf-8")

    for name in ("s14_og/settled_poses.json", "s12_physics/pb_scene_poses.json"):
        path = args.out / name
        poses = json.loads(path.read_text(encoding="utf-8"))
        changes[f"{name}.{BOARD}"] = [poses.get(BOARD), [pos.tolist(), quat]]
        poses[BOARD] = [pos.tolist(), quat]
        path.write_text(json.dumps(poses, indent=1), encoding="utf-8")

    (args.out / "changes.json").write_text(json.dumps({"board": BOARD, "source": str(args.source),
                                                        "report": str(args.report), "changes": changes,
                                                        "placed_bounds_min": placed.min(0).tolist(),
                                                        "placed_bounds_max": placed.max(0).tolist()}, indent=1))
    print("wrote", args.out, "scale", np.round(s, 4).tolist(), "pos", np.round(pos, 4).tolist())


if __name__ == "__main__":
    main()
