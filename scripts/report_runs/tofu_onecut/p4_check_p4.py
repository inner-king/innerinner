# SPDX-License-Identifier: Apache-2.0
"""Data check of proposal 4, control C0 (p4/plan_ko.md, md5 in plan_ko.md5, fixed before any run). Any miss -> no training:
  - >= 170 episodes after conversion;
  - no noise key in any generated episode (npz dart_offset / dart_offset_steps, json "dart");
  - every seed 0-179 has the same draw as the P3 DART demo of that seed and the same cook knife command (cmd_steps x
    the episode's knife_in_eef over hover, stroke, after) within 0.01 mm: the same plans, only the noise differs;
  - the share of ticks (from tick 2) whose next command is > 2 mm from the hand across the blade is under 8 % (twice P2's
    3.98 %), reported next to P2, the sigma-0 sample (5.06 %) and P3 (25.91 %), with check_p3.py's function.
Usage: check_p4.py <accepted.txt> <dataset root>. Writes logs/check_data.json."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "<LOGS>/final_veg/policy_design/p3")
import check_p3 as C  # noqa: E402

D = Path("<LOGS>/final_veg/policy_design/p4")
R4 = C.R / "runs_p4"
R3 = C.R / "runs_p3"
MIN_EPISODES, CMD_TOL_MM, ACROSS_MAX = 170, 0.01, 0.08


def where(root, prefix):
    out = {}
    for d in sorted(root.glob(prefix + "*")):
        if d.is_dir():
            for j in d.glob("ep_*.json"):
                out[int(j.stem[3:])] = d
    return out


acc_list, ds_root = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((ds_root / "tofu_image/meta/info.json").read_text())
c0, p3 = where(R4, "c0_"), where(R3, "dart_")
noise_keys, draw_diff, cook_bad, worst = [], [], [], 0.0
for s in range(180):
    j0, z0 = C.load(c0[s], s)
    if any(k in z0.files for k in ("dart_offset", "dart_offset_steps")) or "dart" in j0:
        noise_keys.append(s)
    j3, z3 = C.load(p3[s], s)
    if j0["draw"] != j3["draw"]:
        draw_diff.append(s)
    k0, k3 = C.cook_knife(j0, z0), C.cook_knife(j3, z3)
    d = float(1e3 * np.max(np.linalg.norm(k0 - k3, axis=1))) if len(k0) == len(k3) > 0 else math.inf
    worst = max(worst, d)
    if d > CMD_TOL_MM:
        cook_bad.append([s, d])
across = C.across_share(C.npz_list(acc_list))
out = dict(episodes=info["total_episodes"], frames=info["total_frames"], episodes_ok=info["total_episodes"] >= MIN_EPISODES,
           seeds_found=len(c0), noise_keys=noise_keys, draw_differs=draw_diff, cook_over_tol=cook_bad, cook_max_mm=worst,
           across_c0=across, across_reference=dict(p2=0.0398, sigma0_sample=0.0506, p3=0.2591), across_ok=across["share_gt2"] < ACROSS_MAX)
out["pass"] = bool(out["episodes_ok"] and len(c0) == 180 and not noise_keys and not draw_diff and not cook_bad and out["across_ok"])
(D / "logs").mkdir(exist_ok=True)
(D / "logs/check_data.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
