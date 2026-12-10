# SPDX-License-Identifier: Apache-2.0
"""Segments the cutting board, the hands and the knife in capture frames with the pipeline's SAM3 (text prompts).

Used by the board refit (coder 1, 2026-11-28): the contour of the board in the frames the refit reads. GPU job: run it only
under the GPU lock and a memory cap (see BOARD_REFIT_PLAN_codelead_ko.md). Writes, per frame, ``<frame>.npz`` with the
board, hand and knife masks (the union over the prompt's detections above the score threshold, plus the best board mask
on its own) and ``segment_index.json`` with the scores and boxes of every detection.

Usage (simfoundry environment):
    SIMFOUNDRY_SAM3_CHECKPOINT=<sam3.pt> python segment_frames.py --capture <dir> --frames 20293 20333 ... --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

PROMPTS = {"board": "cutting board", "hand": "human hand", "knife": "knife", "tray": "tray"}
SCORE_MIN = {"board": 0.5, "hand": 0.3, "knife": 0.3, "tray": 0.3}  # tray: added for round 2 (the tray is excluded there)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="+", required=True, help="capture frame ids, e.g. 20293")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from simfoundry.models.sam_v3_gmask import SAM3

    args.out.mkdir(parents=True, exist_ok=True)
    taken = [args.out / f"{fid:06d}.npz" for fid in args.frames if (args.out / f"{fid:06d}.npz").exists()]
    if taken or (args.out / "segment_index.json").exists():
        raise SystemExit(f"refusing to overwrite an earlier run in {args.out}: {[p.name for p in taken] or 'segment_index.json'}")
    model = SAM3(confidence_threshold=0.3, device=args.device)
    index = {}
    for fid in args.frames:
        img = Image.open(args.capture / "rgb" / f"{fid:06d}.jpg").convert("RGB")
        h, w = img.size[1], img.size[0]
        out = {}
        index[fid] = {}
        for key, prompt in PROMPTS.items():
            masks, boxes, scores = model.predict_segmentation(img, prompt)
            masks = np.asarray(masks).reshape(-1, h, w).astype(bool) if len(masks) else np.zeros((0, h, w), bool)
            keep = [i for i, s in enumerate(scores) if s >= SCORE_MIN[key]]
            index[fid][key] = [{"score": float(scores[i]), "box": [float(v) for v in boxes[i]]} for i in range(len(scores))]
            union = np.any(masks[keep], axis=0) if keep else np.zeros((h, w), bool)
            best = masks[int(np.argmax(scores))] if len(scores) else np.zeros((h, w), bool)
            out[f"{key}_union"] = union
            out[f"{key}_best"] = best
        np.savez_compressed(args.out / f"{fid:06d}.npz", **out)
        print(f"frame {fid}: board {int(out['board_best'].sum())} px, hand {int(out['hand_union'].sum())} px, "
              f"knife {int(out['knife_union'].sum())} px", flush=True)
    (args.out / "segment_index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
