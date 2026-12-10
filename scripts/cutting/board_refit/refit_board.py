# SPDX-License-Identifier: Apache-2.0
"""Board refit: measures the cutting board from capture frames and writes the board's scale and pose for a kitchen scene.

Usage (simfoundry environment, after segment_frames.py has written the masks):
    python refit_board.py --source <scene dir> --capture <capture dir> --masks <masks dir> --frames 20293 ... \
        --out <refit report dir>

The output report (``refit.json``) holds the per-frame measurements, the medians, the chosen scale and pose, and the
residuals of the placed board's silhouette against each frame's mask (BOARD_REFIT_THRESHOLDS_ko.md, criteria 1-3).
The scene itself is written by write_boardfit_scene.py, after the thresholds are read.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot

import board_fit as B
import board_pose as P
import capture_geometry as G

BOARD = "iter_1"
BOARD_OBJ = "s11_sim/objects/cutting_board/ysnvwn/urdf/shape/visual/cutting_board_ysnvwn_link_textured_mesh.obj"


def board_state(source):
    """The board's scene JSON pose (xyzw ori) and its mesh in the object frame."""
    j = json.loads((Path(source) / "s14_og" / "reconstructed_og_scene.json").read_text(encoding="utf-8"))
    rl = j["state"]["registry"]["object_registry"][BOARD]["root_link"]
    mesh = trimesh.load(Path(source) / BOARD_OBJ, process=False, force="mesh")
    return rl, np.asarray(mesh.vertices, float)


def others_mask(masks, key_hand="hand_union", key_knife="knife_union"):
    return masks[key_hand] | masks[key_knife]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = G.load_frames_index(args.capture)
    C = np.load(args.source / "s4_frame" / "image_0_cam2world.npy")
    f0 = G.load_frame(args.capture, args.frames[0], index)
    M = G.scene_from_arkit_world(C, f0.T)  # the scene frame is the stage-4 frame of the first frame
    rl, verts = board_state(args.source)
    fits, masks_by_frame = [], {}
    for fid in args.frames:
        f = G.load_frame(args.capture, fid, index)
        m = np.load(args.masks / f"{fid:06d}.npz")
        board = m["board_best"].astype(bool)
        others = others_mask(m)
        masks_by_frame[fid] = (board, others)
        fits.append(B.fit_frame(f, M, board, others))
    fit_keys = ["long_m", "short_m", "yaw_rad", "z_top_m"]
    med = {k: float(np.median([x[k] for x in fits])) for k in fit_keys}
    centre = np.median([x["centre_xy"] for x in fits], axis=0)
    spread = {k: float(np.max(np.abs([x[k] - med[k] for x in fits]))) for k in fit_keys}

    R_base = Rot.from_quat(rl["ori"]).as_matrix()
    solved = P.fit_scale_and_yaw(verts, R_base, med["long_m"], med["short_m"], med["yaw_rad"])
    placed = P.place(verts, solved["scale"], solved["R_world"], centre, z_bottom=0.0)
    thickness = float(placed[:, 2].max() - placed[:, 2].min())

    residuals = {}
    for fid in args.frames:
        f = G.load_frame(args.capture, fid, index)
        board, others = masks_by_frame[fid]
        sil, _ = B.mesh_silhouette_uv(f, M, placed)
        residuals[fid] = B.residual_px(sil, board, others)

    report = {
        "source": str(args.source), "capture": str(args.capture), "frames": args.frames, "per_frame": fits,
        "median": med, "max_deviation_from_median": spread, "centre_xy": centre.tolist(),
        "scale": solved["scale"].tolist(), "R_world": solved["R_world"].tolist(),
        "placed_footprint": {"long_m": solved["footprint"][0], "short_m": solved["footprint"][1],
                             "yaw_rad": solved["footprint"][2]},
        "placed_thickness_m": thickness, "measured_top_m": med["z_top_m"],
        "residuals_px": residuals,
    }
    (args.out / "refit.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({"median": med, "scale": report["scale"], "placed_thickness_m": thickness,
                      "residuals": {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in residuals.items()}}, indent=1))


if __name__ == "__main__":
    main()
