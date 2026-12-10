# SPDX-License-Identifier: Apache-2.0
"""Board refit, round 2 (BOARD_REFIT_ROUND2_ko.md, md5 c7606d9a…): a direct silhouette fit on frame 20293 only, checked on the
held-out frames 20303 … 20393 (10 px apart in frame id, 10 frames) for the two-direction residuals.

- The fit: the board's centre x, y, the yaw (about z) and the body scales (s_long along the mesh's x, s_short on y and z),
  the bottom on z 0. Objective: mean(silhouette -> mask) + mean(mask -> silhouette) in RGB pixels, with the boundary pixels
  within NEAR_PX of the knife, the tray or a hand left out in both directions. Nelder-Mead from the first round's result.
- Occluders (addendum of 21:24:25, occluder_rule): a detection with more than 5 % of its own area on the board is the board,
  not an occluder and is discarded; the tray keeps its best remaining detection; a discarded knife or hand, or every
  discarded tray, rejects the frame. Every discard is logged per frame.
- Held-out frames: a frame counts when no hand mask lies within 20 px of the board mask, when its first-round rectangle
  centre is within 10 mm of frame 20293's, and when at most half of its outline is left out. Every counted frame must be
  within 5 px (mean) and 20 px (max) in both directions. Frame 20293 is reported, not counted.
- The first round's placement (the scale and pose from its two frames) is measured on the same frames, for the size
  difference and the residuals.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

import board_fit as B
import board_pose as P
import capture_geometry as G
from refit_board import BOARD_OBJ
from segment_frames import SCORE_MIN

NEAR_PX = 15
HAND_PX = 20
OCCLUDER_OVERLAP = 0.05  # addendum (21:24:25): a detection is an occluder only while at most this share of its own area is on the board
CENTRE_MM = 10.0
MEAN_PX, MAX_PX = 5.0, 20.0
FIT_FRAME = 20293
HELD_OUT = [FIT_FRAME + 10 * k for k in range(1, 11)]
KINDS = ("hand", "knife", "tray")


def share_on_board(mask, board):
    """|mask ∩ board| / |mask|: the share of a detection's own area that lies on the board (0 for an empty mask)."""
    n = int(mask.sum())
    return 0.0 if n == 0 else float((mask & board).sum()) / n


def _disjoint(a, b):
    """Whether two boxes (x0, y0, x1, y1) do not meet; then their masks do not meet either."""
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def _piece(det, mask, share):
    return {"score": float(det["score"]), "box": [float(v) for v in det["box"]], "mask": mask, "share": float(share)}


def detection_pieces(z, kind, board, entry):
    """One occluder kind's detections that score at least SCORE_MIN, best first, each with its share on the board.

    The saved masks hold the union of the kept detections and the best one, and nothing else. A detection's own mask is
    therefore known when it is the only one (its mask is the union), when it is the best of two (its mask is the best mask),
    and when it is the second of two with disjoint boxes (union minus best). When the union misses the board, every
    detection misses it too: share 0, whatever its own mask. Any other case cannot be split from the saved masks, so it
    raises rather than guesses.
    """
    dets = sorted((d for d in entry[kind] if d["score"] >= SCORE_MIN[kind]), key=lambda d: -d["score"])
    if len(dets) != len(entry[kind]):
        raise SystemExit(f"{kind}: the index holds a detection below {SCORE_MIN[kind]}, so the saved best mask may not be the first one")
    if not dets:
        return []
    union = z[f"{kind}_union"].astype(bool)
    best = z[f"{kind}_best"].astype(bool)
    if len(dets) == 1:
        return [_piece(dets[0], union, share_on_board(union, board))]
    if not (union & board).any():
        return [_piece(dets[0], best, 0.0)] + [_piece(d, None, 0.0) for d in dets[1:]]
    if len(dets) == 2 and _disjoint(dets[0]["box"], dets[1]["box"]):
        second = union & ~best
        return [_piece(dets[0], best, share_on_board(best, board)), _piece(dets[1], second, share_on_board(second, board))]
    raise SystemExit(f"{kind}: {len(dets)} detections and their union meets the board; their own masks are not in the saved file")


def occluder_rule(z, entry, board):
    """The addendum's rule on one frame (BOARD_REFIT_ROUND2_ko.md, 21:24:25), applied to the saved masks.

    For every occluder kind, a detection with more than OCCLUDER_OVERLAP of its own area on the board is discarded: it is the
    board, not an occluder. The tray then keeps its single highest-scoring remaining detection. The frame is rejected when a
    knife or a hand detection was discarded, or when every tray detection was. Returns the masks (hand, knife, tray) that the
    fit leaves out, and the frame's log: each detection with its share and status, each discard with its reason, and the
    reason for a rejection (None when the frame is kept).
    """
    log = {"detections": {}, "discarded": [], "rejected": None}
    reasons = []
    masks = {}
    for kind in KINDS:
        pieces = detection_pieces(z, kind, board, entry)
        for p in pieces:
            p["status"] = "discarded" if p["share"] > OCCLUDER_OVERLAP else "kept"
            if p["status"] == "discarded":
                reason = (f"{kind} detection, score {p['score']:.2f}: {p['share']:.1%} of its area on the board "
                          f"(more than {OCCLUDER_OVERLAP:.0%}), so it is the board, not an occluder")
                p["reason"] = reason
                log["discarded"].append({"kind": kind, "score": p["score"], "box": p["box"], "share": p["share"], "reason": reason})
        kept = [p for p in pieces if p["status"] == "kept"]
        if kind == "tray":
            for p in kept[1:]:
                p["status"] = "not kept: a higher-scoring tray detection is kept"
            chosen = kept[:1]
            if pieces and not chosen:
                reasons.append("every tray detection was discarded")
            masks[kind] = chosen[0]["mask"] if chosen else np.zeros(board.shape, bool)
            if chosen and chosen[0]["mask"] is None:  # cannot happen: a piece without its own mask has share 0, so it is kept only as the best
                raise SystemExit("tray: the kept detection has no mask of its own")
        else:
            masks[kind] = z[f"{kind}_union"].astype(bool)
            if any(p["status"] == "discarded" for p in pieces):
                reasons.append(f"a {kind} detection was discarded")
        log["detections"][kind] = [{k: v for k, v in p.items() if k != "mask"} for p in pieces]
    log["rejected"] = "; ".join(reasons) or None
    return masks, log


def load_frame_masks(folder, entry, fid):
    """A frame's board mask, the masks the fit leaves out (hand | knife | tray, after the addendum's rule), the hand mask
    (for the hand rule), and the frame's log (see occluder_rule)."""
    with np.load(Path(folder) / f"{fid:06d}.npz") as z:
        board = z["board_best"].astype(bool)
        masks, log = occluder_rule(z, entry[str(fid)], board)
        hand = z["hand_union"].astype(bool)
    return board, masks["hand"] | masks["knife"] | masks["tray"], hand, log


def hand_free(board, hand):
    """The first round's rule: no hand mask within HAND_PX of the board mask."""
    return int((ndimage.binary_dilation(board, iterations=HAND_PX) & hand).sum()) == 0


def silhouette_cost(frame, M, placed, board, others):
    sil, _ = B.mesh_silhouette_uv(frame, M, placed)
    r = B.residual_px(sil, board, others, near_px=NEAR_PX)
    return r["sil_to_mask_mean"] + r["mask_to_sil_mean"], r


def placed_from(verts, sL, sS, dth, cx, cy, R0):
    Rw = Rot.from_euler("z", dth).as_matrix() @ R0
    return P.place(verts, [sL, sS, sS], Rw, (cx, cy), 0.0), Rw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True, help="the round-2 masks folder (board, hand, knife, tray)")
    ap.add_argument("--first", type=Path, required=True, help="the first round's refit.json (the starting point)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)  # before anything is read or written: the run's log goes here too

    first = json.loads(args.first.read_text())
    verts = np.asarray(trimesh.load(args.source / BOARD_OBJ, process=False, force="mesh").vertices, float)
    index = G.load_frames_index(args.capture)
    C = np.load(args.source / "s4_frame" / "image_0_cam2world.npy")
    f0 = G.load_frame(args.capture, FIT_FRAME, index)
    M = G.scene_from_arkit_world(C, f0.T)
    R0 = np.array(first["R_world"])  # the first round's world rotation (its yaw is in it)

    seg_index = json.loads((args.masks / "segment_index.json").read_text())  # each frame's detections: score and box
    board0, others0, _, log0 = load_frame_masks(args.masks, seg_index, FIT_FRAME)
    if log0["rejected"]:
        raise SystemExit(f"frame {FIT_FRAME} is rejected by the occluder rule ({log0['rejected']}): not fit")
    x0 = np.array([first["scale"][0], first["scale"][1], 0.0, first["centre_xy"][0], first["centre_xy"][1]])

    def cost(x):
        placed, _ = placed_from(verts, x[0], x[1], x[2], x[3], x[4], R0)
        return silhouette_cost(f0, M, placed, board0, others0)[0]

    start = cost(x0)
    res = minimize(cost, x0, method="Nelder-Mead", options={"maxfev": 400, "xatol": 1e-5, "fatol": 1e-4})
    sL, sS, dth, cx, cy = res.x
    placed, Rw = placed_from(verts, sL, sS, dth, cx, cy, R0)
    _, r20293 = silhouette_cost(f0, M, placed, board0, others0)

    # the first round's placement, measured on the same frames
    placed1 = P.place(verts, first["scale"], np.array(first["R_world"]), first["centre_xy"], 0.0)
    fit20293 = B.fit_frame(f0, M, board0, others0, near_px=NEAR_PX)
    rows = []
    for fid in [FIT_FRAME] + HELD_OUT:
        f = G.load_frame(args.capture, fid, index)
        board, others, hand, occ = load_frame_masks(args.masks, seg_index, fid)
        free = hand_free(board, hand)
        fit1 = B.fit_frame(f, M, board, others, near_px=NEAR_PX)
        shift_mm = 1e3 * float(np.hypot(fit1["centre_xy"][0] - fit20293["centre_xy"][0], fit1["centre_xy"][1] - fit20293["centre_xy"][1]))
        sil_new, _ = B.mesh_silhouette_uv(f, M, placed)
        r_new = B.residual_px(sil_new, board, others, near_px=NEAR_PX)
        sil_old, _ = B.mesh_silhouette_uv(f, M, placed1)
        r_old = B.residual_px(sil_old, board, others, near_px=NEAR_PX)
        eligible = (fid != FIT_FRAME) and occ["rejected"] is None and free and shift_mm <= CENTRE_MM \
            and r_new["left_out_fraction"] <= 0.5
        ok = eligible and r_new["sil_to_mask_mean"] <= MEAN_PX and r_new["mask_to_sil_mean"] <= MEAN_PX \
            and r_new["sil_to_mask_max"] <= MAX_PX and r_new["mask_to_sil_max"] <= MAX_PX
        rows.append({"frame": fid, "occluders": occ, "rejected": occ["rejected"], "hand_free": free,
                     "centre_shift_mm": shift_mm, "eligible": bool(eligible),
                     "round2": r_new, "round1": r_old, "pass": bool(ok) if eligible else None,
                     "round1_long_m": fit1["long_m"], "round1_short_m": fit1["short_m"]})
    counted = [r for r in rows if r["eligible"]]
    all_pass = bool(counted) and all(r["pass"] for r in counted)
    passed = len(counted) >= 2 and all_pass
    footprint = P.footprint(placed)
    report = {
        "rule": "BOARD_REFIT_ROUND2_ko.md (c7606d9a…) with the addendum of 21:24:25 (05a34453…); fit on frame 20293 only; "
                "held-out 20303…20393",
        "fit_frame": FIT_FRAME, "near_px": NEAR_PX, "start_cost": float(start), "final_cost": float(res.fun),
        "fit_evals": int(res.nfev), "start": x0.tolist(), "fitted": res.x.tolist(),
        "round2_scale": [sL, sS, sS], "round2_centre_xy": [cx, cy], "round2_yaw_delta_rad": float(dth),
        "round2_footprint_long_short_yaw": [footprint[1], footprint[2], footprint[3]],
        "round1_scale": first["scale"], "round1_footprint": first["placed_footprint"],
        "short_side_diff_mm": 1e3 * (footprint[2] - first["placed_footprint"]["short_m"]),
        "long_side_diff_mm": 1e3 * (footprint[1] - first["placed_footprint"]["long_m"]),
        "fit_frame_round2": r20293, "rows": rows, "counted_frames": [r["frame"] for r in counted],
        "discard_log": [{"frame": r["frame"], "discarded": r["occluders"]["discarded"], "rejected": r["rejected"]} for r in rows],
        "pass": passed,
    }
    (args.out / "round2.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({"pass": passed, "counted": report["counted_frames"], "round2_scale": report["round2_scale"],
                      "short_side_diff_mm": round(report["short_side_diff_mm"], 2),
                      "long_side_diff_mm": round(report["long_side_diff_mm"], 2),
                      "discarded": {str(r["frame"]): [d["kind"] for d in r["occluders"]["discarded"]] for r in rows
                                    if r["occluders"]["discarded"]},
                      "rejected": {str(r["frame"]): r["rejected"] for r in rows if r["rejected"]}}, indent=1))


if __name__ == "__main__":
    main()
