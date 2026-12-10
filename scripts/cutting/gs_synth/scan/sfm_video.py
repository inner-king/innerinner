"""[ours] Camera poses of the wrist-camera recording by structure from motion (COLMAP via pycolmap), no kinematics.

Input : synth/scans/orbit_20261207 (recorded orbit: NNNNN_wrist.jpg, frames.jsonl, states.jsonl),
        synth/scans/gs_20261207 (15 stationary captures), gripper_mask.png (the gripper rides with the camera)
Output: synth/scans/orbit_20261207/sfm/
          images/      links to the chosen frames (o_NNNNN.jpg = orbit, s_NNN.jpg = stationary)
          masks/       <image>.png, 0 = gripper (ignored by COLMAP)
          frames.jsonl name, source, q (rad, 8; orbit: interpolated at the exposure midpoint), joint speed (deg/s)
        with env TOP=<dir> (top_median.py output): images/top/top.jpg added as a second camera (camera per folder;
        wrist images then sit in images/wrist/), its mask from top_mask.png; frames.jsonl row with q = null
          database.db, sparse/<k>/  COLMAP reconstruction(s), one shared OPENCV camera
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap

APP = Path(__file__).resolve().parent.parent
SC = APP / "synth" / "scans"
O = SC / "orbit_20261207"
EVERY = int(sys.argv[1]) if len(sys.argv) > 1 else 3
OUT = SC / sys.argv[2] if len(sys.argv) > 2 else O / "sfm"
RECS = [SC / "orbit_20261207", SC / "gs_20261207_video", SC / "vid_20261207"]          # recorded while moving (frames.jsonl + states.jsonl)
STILLS = [SC / "gs_20261207", SC / "cover_20261207", SC / "explore_20261207"]               # stationary captures (samples.jsonl)
MASK = O / ("gripper_mask_wide.png" if len(sys.argv) > 2 else "gripper_mask.png")
SHARP = 35.0


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    TOP = os.environ.get("TOP")
    sub = "wrist/" if TOP else ""
    (OUT / "images" / sub).mkdir(parents=True)
    (OUT / "masks" / sub).mkdir(parents=True)
    mask = cv2.imread(str(MASK), cv2.IMREAD_GRAYSCALE)
    keep = np.where(mask > 0, 0, 255).astype(np.uint8)
    rows = []
    for R in (RECS if len(sys.argv) > 2 else [O]):
      tag = {"orbit_20261207": "o", "gs_20261207_video": "v"}.get(R.name, "w")
      fr = [json.loads(l) for l in open(R / "frames.jsonl")]
      st = [json.loads(l) for l in open(R / "states.jsonl")]
      ts = np.array([s["t"] for s in st]); qs = np.array([s["q"] for s in st])
      for k, f in enumerate(fr):
        if k % EVERY:
            continue
        p = R / f["files"]["wrist"]
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        g[mask > 0] = 0
        if cv2.Laplacian(g, cv2.CV_64F).var() < SHARP:
            continue
        tm = (f["t0"] + f["t1"]) / 2
        q = np.array([np.interp(tm, ts, qs[:, j]) for j in range(qs.shape[1])])
        q2 = np.array([np.interp(tm + 0.05, ts, qs[:, j]) for j in range(qs.shape[1])])
        rows.append({"name": f"{sub}{tag}_{f['j']:05d}.jpg", "src": str(p), "source": {"o": "orbit", "v": "video"}.get(tag, "video2"), "q": q.tolist(),
                     "speed_dps": round(float(np.degrees(np.max(np.abs(q2 - q)[:7])) / 0.05), 1)})
    for D_ in (STILLS if len(sys.argv) > 2 else STILLS[:1]):
      tag = {"gs_20261207": "s", "cover_20261207": "c"}.get(D_.name, "e")
      for l in open(D_ / "samples.jsonl"):
        s = json.loads(l)
        rows.append({"name": f"{sub}{tag}_{s['i']:03d}.jpg", "src": str(D_ / s["files"]["wrist"]), "source": "still",
                     "q": s["q"], "speed_dps": 0.0})
    for r in rows:
        os.symlink(r["src"], OUT / "images" / r["name"])
        cv2.imwrite(str(OUT / "masks" / (r["name"] + ".png")), keep)
    if TOP:
        (OUT / "images" / "top").mkdir(); (OUT / "masks" / "top").mkdir()
        os.symlink(Path(TOP).resolve() / "top.jpg", OUT / "images" / "top" / "top.jpg")
        tm = cv2.imread(str(Path(TOP) / "top_mask.png"), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(OUT / "masks" / "top" / "top.jpg.png"), np.where(tm > 0, 0, 255).astype(np.uint8))
        rows.append({"name": "top/top.jpg", "src": str(Path(TOP) / "top.jpg"), "source": "top", "q": None, "speed_dps": 0.0})
    with open(OUT / "frames.jsonl", "w") as fo:
        for r in rows:
            fo.write(json.dumps(r) + "\n")
    print(f"{len(rows)} images ({sum(r['source'] == 'orbit' for r in rows)} orbit, {sum(r['source'] == 'still' for r in rows)} still)", flush=True)

    db = OUT / "database.db"
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "OPENCV"
    ro.mask_path = str(OUT / "masks")
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = 4096
    t = time.time()
    pycolmap.extract_features(db, OUT / "images", camera_mode=pycolmap.CameraMode.PER_FOLDER if TOP else pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo)
    print(f"features {time.time() - t:.0f} s", flush=True)
    t = time.time()
    pycolmap.match_exhaustive(db)
    print(f"matching {time.time() - t:.0f} s", flush=True)
    t = time.time()
    (OUT / "sparse").mkdir()
    recs = pycolmap.incremental_mapping(db, OUT / "images", OUT / "sparse")
    print(f"mapping {time.time() - t:.0f} s", flush=True)
    for k, r in recs.items():
        cam = next(iter(r.cameras.values()))
        print(f"model {k}: {r.num_reg_images()} images, {r.num_points3D()} points, "
              f"reproj {r.compute_mean_reprojection_error():.2f} px, camera {cam.model} {np.round(cam.params, 3).tolist()}")


if __name__ == "__main__":
    main()
