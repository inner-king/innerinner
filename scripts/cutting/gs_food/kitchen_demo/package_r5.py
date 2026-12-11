# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Package the r5 renders as a small dataset: per episode the three views' frames (rendered there by
demo_k1207_r5.py), data.npz (robot state, joint commands, phases, cut count, cameras) and a 3-view video frame set.

usage: package_r5.py <dataset dir> <proto_r1 dir> <ep> [<ep> ...]
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image

ds, proto = Path(sys.argv[1]), Path(sys.argv[2])
for k in map(int, sys.argv[3:]):
    d = ds / f"episode_{k:05d}"
    epd = proto / ("ep_v2_s0" if k == 0 else f"ep_v2_s0_e{k}")
    z = np.load(epd / f"ep_{k:05d}.npz"); j = json.loads((epd / f"ep_{k:05d}.json").read_text())
    cams = dict(np.load(d / "cameras.npz"))
    T = len(z["t"])
    n_img = sum(1 for _ in d.glob("top_t*.png"))
    assert n_img == T, (k, n_img, T)
    np.savez_compressed(d / "data.npz", t=z["t"], state=z["state"], joint_cmd=z["joint_cmd"], cmd=z["cmd"],
                        tick_phase=z["tick_phase"], tick_cuts_done=z["tick_cuts_done"], **cams)
    (d / "episode.json").write_text(json.dumps({"episode": k, "source_dir": str(epd), "seed": j.get("seed"),
                                                "draw": j.get("draw"), "outcome": j.get("outcome")}, indent=1, ensure_ascii=False))
    fr = d / "video_frames"; fr.mkdir(exist_ok=True)
    for t in range(T):
        c = Image.new("RGB", (1280, 720), (24, 24, 24))
        c.paste(Image.open(d / f"top_t{t:03d}.png"), (0, 0))
        c.paste(Image.open(d / f"oblique_t{t:03d}.png"), (640, 0))
        c.paste(Image.open(d / f"wrist_t{t:03d}.png").resize((640, 360), Image.BICUBIC), (320, 360))
        c.save(fr / f"f{t:03d}.png")
    print(json.dumps({"episode": k, "ticks": T, "outcome_pieces": j["outcome"]["connected_pieces"]}), flush=True)
