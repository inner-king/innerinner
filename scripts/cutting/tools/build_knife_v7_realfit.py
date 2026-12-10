#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Build v7_realfit knife mount JSON and knife-frame hand points from REAL_KNIFE_MOUNT_FIT_r1.json.

Uses full_fit.T_G_knife verbatim (no hand-added angle) on the 24.5 x 7.0 cm blade geometry
(knife_in_link translation = [0.1225, 0, 0], reusing v6_real245 USDA and collider hulls).
Leaves knife_v6_real245/ and all existing knife assets untouched.
"""
import argparse, os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CUTTING = REPO / "scripts" / "cutting"
TWOARM = REPO / "scripts" / "elrobot" / "twoarm"
for _p in (REPO, CUTTING, TWOARM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import t2_knife_path  # noqa: E402
from scripts.cutting.tools import build_knife_v6_real245 as B6  # noqa: E402

FIT_JSON_DEFAULT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/REAL_KNIFE_MOUNT_FIT_r1.json'))
BLADE_LEN = 0.245


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-json", type=Path, default=FIT_JSON_DEFAULT)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    fit_raw = args.fit_json.read_bytes()
    fit_doc = json.loads(fit_raw.decode("utf-8"))
    T_v7 = np.asarray(fit_doc["full_fit"]["T_G_knife"], dtype=float)
    assert T_v7.shape == (4, 4) and np.all(np.isfinite(T_v7))

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    mount_path = out / "knife_mount_v7_realfit.json"
    mount_doc = {
        "schema": "elrobot_knife_mount/v7_realfit",
        "source_fit_json": str(args.fit_json),
        "source_fit_md5": hashlib.md5(fit_raw).hexdigest(),
        "source_fit_sha256": hashlib.sha256(fit_raw).hexdigest(),
        "note": "full_fit.T_G_knife verbatim from REAL_KNIFE_MOUNT_FIT_r1.json (0 hand-added angle); 24.5x7.0 cm blade, knife_in_link=(0.1225,0,0)",
        "T_G_knife": T_v7.tolist(),
    }
    mount_path.write_text(json.dumps(mount_doc, indent=2) + "\n", encoding="utf-8")

    # Transform v4 hand points into v7_realfit knife frame + add 24.5x7.0 cm bolster/handle vertices
    v4_hp = np.load(CUTTING / "data" / "elrobot_hand_points.npz")
    pts_v4 = np.asarray(v4_hp["hand_points_knife_frame"], dtype=float)
    v4_doc = json.loads(Path(t2_knife_path.KNIFE_FRAME).read_text(encoding="utf-8"))
    T_v4 = np.asarray(v4_doc["T_G_knife"], dtype=float)
    K_in_L_v4 = np.eye(4); K_in_L_v4[0, 3] = 0.08
    K_in_L_v7 = np.eye(4); K_in_L_v7[0, 3] = 0.5 * BLADE_LEN
    T_k7_from_k4 = np.linalg.inv(T_v7 @ K_in_L_v7) @ (T_v4 @ K_in_L_v4)
    pts_tf = (pts_v4 @ T_k7_from_k4[:3, :3].T) + T_k7_from_k4[:3, 3]

    meshes = B6.build_v6_meshes()
    extra = [meshes[nm][0] - np.array([0.5 * BLADE_LEN, 0.0, 0.0]) for nm in ("bolster", "handle")]
    all_pts = np.vstack([pts_tf] + extra)
    centroid = all_pts.mean(axis=0)
    hp_path = out / "elrobot_hand_points_v7_realfit.npz"
    np.savez(hp_path, hand_points_knife_frame=all_pts, hand_centroid=centroid)

    pins = {
        "schema": "knife_v7_realfit_pins/v1",
        "builder_script": str(Path(__file__).resolve()),
        "builder_md5": md5_of(Path(__file__).resolve()),
        "mount_path": str(mount_path),
        "mount_sha256": sha256_of(mount_path),
        "hand_points_path": str(hp_path),
        "hand_points_sha256": sha256_of(hp_path),
    }
    (out / "pins_v7_realfit.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pins, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
