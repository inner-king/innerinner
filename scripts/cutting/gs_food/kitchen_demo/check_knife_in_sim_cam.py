# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Positive control for the r5 knife pose: draw only the knife samples (white) in the sim's own wrist and top cameras
at a few ticks of episode 0 and lay them over the images the sim rendered there (red where the samples land).

usage: check_knife_in_sim_cam.py <out.png>
"""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_k1207_r5 as D   # noqa: E402  (module import only; main() is not run)
PR = Path(os.environ["SIMFOUNDRY_LOGS"]) / "render_gs_food_2026-12/proto_r1"
import cams_r1   # noqa: E402
import elrobot_knife as EK   # noqa: E402
import render_r1 as R   # noqa: E402
rs = R.rest_state(PR / "ep_v2_s0", "ep_00000")
geom = EK.get(rs["args"]["knife"])["mpm"]["geometry"]
kp, kn, _, _ = D.knife_model(D.KNIFE_TRIS, geom.half_length)
P = np.load(PR / "particles_v2_s0_cuda.npz"); z = np.load(PR / "ep_v2_s0/ep_00000.npz")
top, wr = cams_r1.load(str(PR / "ep_v2_s0/setup.json"), str(PR / "ep_v2_s0/ep_00000.npz"))
rows = []
for t in (40, 70, 100):
    Kw = P["knife_world"][P["tick_step"][t]]
    X = kp @ Kw[:3, :3].T + Kw[:3, 3]
    tiles = []
    for cam, img in ((top, z["images_top"][t]), (wr[t], z["images_wrist"][t])):
        K, T = cam.K_cv()
        H, W = img.shape[:2]
        p = (X - T[:3, 3]) @ T[:3, :3]
        ok = p[:, 2] > 1e-3
        u = (K[0, 0] * p[ok, 0] / p[ok, 2] + K[0, 2]) * W / (cam.W * cam.sx); v = (K[1, 1] * p[ok, 1] / p[ok, 2] + K[1, 2]) * H / (cam.H * cam.sy)
        a = img.astype(float).copy(); m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        a[v[m].astype(int), u[m].astype(int)] = 0.5 * a[v[m].astype(int), u[m].astype(int)] + 0.5 * np.array([255, 0, 0])
        tiles.append(Image.fromarray(np.concatenate([img, a.astype(np.uint8)], 1)).resize((W * 4, H * 2)))
    rows.append(tiles)
Wt = max(tl.size[0] for r in rows for tl in r); Ht = max(tl.size[1] for r in rows for tl in r)
c = Image.new("RGB", (Wt * 2, Ht * len(rows)), (255, 255, 255))
for i, r in enumerate(rows):
    for j, tl in enumerate(r):
        c.paste(tl, (j * Wt, i * Ht))
c.save(sys.argv[1]); print("saved", c.size)
