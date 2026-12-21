#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Vegetable pilot base file (teammate, 2026-12-10; VEG_PILOT_PLAN_r1 section 4 R1, P-V0): the v9e base with ONLY q_home0 solved anew for the nominal home0 of a
30 x 60 x 15 mm food box (the runner's own nominal_args home0, captured by teammate's probe on the stub: veg_r1_probe.json 'veg_box_30x60x15'), plus the paired
yaw file (it names the base file's md5). The tofu base v9e and its yaw file are not touched. Everything else in the base (pos_m, yaw_rad, lift_m, z_cap_m, dice, rule) is
the v9e file's, so the pedestal and the pose of the arm stay the ones the demonstrations use; only the first pose (home0) moves, because it sits above the food.
usage: veg_write_base_r1.py <tree> [--out-dir DIR]   (simfoundry env, CPU)"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("tree")
ap.add_argument("--out-dir", default="<LOGS>/one_arm_elrobot/placement")
ap.add_argument("--probe", default="<LOGS>/onearm_dice_policy/review_home_saw_research2/veg_r1_probe.json")
a = ap.parse_args()
ROOT = Path(a.tree).resolve()
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting"), str(ROOT / "scripts" / "elrobot" / "twoarm"), str(ROOT)]
import elrobot_onearm as EO  # noqa: E402

P = Path("<LOGS>/one_arm_elrobot/placement")
BASE = P / "v9e_robot_base_20261202_142143.json"
YAW = P / "v9e_tofu_nominal_yaw_20261202_142143.json"
raw = BASE.read_bytes()
base = json.loads(raw)
home0 = np.array(json.loads(Path(a.probe).read_text())["veg_box_30x60x15"]["home0"], float)
mount = EO.load_knife_mount_pinned("v5b_visual")["T"]
o = EO.plan_joints(home0[None], base["pos_m"], base["yaw_rad"], np.asarray(base["q_home0"], float), T_G_knife=mount, knife="v5b_visual")
q = [float(v) for v in o["q"][0]]
res_mm, res_deg, margin = float(o["residual_mm"][-1]), math.degrees(float(o["residual_rad"][-1])), float(o["limit_margin_rad"])
assert res_mm <= 0.1 and res_deg <= 0.1, (res_mm, res_deg)
new = dict(base)
new["q_home0"] = q
stamp = time.strftime("%Y%m%d_%H%M%S")
new["written"] = stamp
new["veg_pilot"] = {
    "what": "v9e base with q_home0 solved anew for the nominal home0 of a 30 x 60 x 15 mm food box (cucumber stand-in); every other key is v9e's (the tofu-specific records passing_seeds, accept, dice.food_m describe the tofu scan)",
    "derived_from": {"file": str(BASE), "md5": hashlib.md5(raw).hexdigest(), "sha256": hashlib.sha256(raw).hexdigest()},
    "home0_source": {"file": a.probe, "md5": hashlib.md5(Path(a.probe).read_bytes()).hexdigest(), "key": "veg_box_30x60x15"},
    "q_home0_v9e": base["q_home0"], "ik_residual_mm": res_mm, "ik_residual_deg": res_deg, "joint_limit_margin_rad": margin,
    "food_box_mm": [30, 60, 15], "plan": "VEG_PILOT_PLAN_r1_ko.md section 4 R1"}
out = Path(a.out_dir) / f"v9e_veg_base_{stamp}.json"
out.write_text(json.dumps(new, indent=1))
b2 = out.read_bytes()
yaw = json.loads(YAW.read_text())
yaw["what"] = "tofu nominal yaw for " + out.name + " (the vegetable pilot's v9e base), the runner's --tofu-yaw-file; same psi as the v9e file's"
yaw["robot_base_json"] = out.name
yaw["robot_base_md5"] = hashlib.md5(b2).hexdigest()
yout = Path(a.out_dir) / f"v9e_veg_tofu_nominal_yaw_{stamp}.json"
yout.write_text(json.dumps(yaw, indent=1))
# the runner's own check on the written file
b = EO.load_base(out)
EO.check_home0(b["content"], home0, T_G_knife=mount, knife="v5b_visual")
print("IK residual mm/deg", round(res_mm, 5), round(res_deg, 6), "| margin rad", round(margin, 4), "| check_home0 PASS")
print("base", out, "md5", hashlib.md5(b2).hexdigest(), "sha256", hashlib.sha256(b2).hexdigest()[:12])
print("yaw ", yout, "md5", hashlib.md5(yout.read_bytes()).hexdigest())
