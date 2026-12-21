#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Writes the runner argument lists of the 'previous way + the new wrist camera' demonstrations (teammate, 2026-12-10, teammate's decision 10:2x).
The list is run_demo_mat_r1b.sh's reconstruct_args (the original chunk setup.json + the two material flags) + ONLY the wrist camera (the wrist alone at 16:9; the top camera as before, 304x224 direct):
  --wrist-mount-json wrist_mount_real_20261208.json (md5 e65a0f4e...), --wrist-focal-mm 17.07221546875, --wrist-render-16-9-resize.
One token per line, so a lab server without the original demo folders can run them. Then checks the list against the argv the mat_r1 demo really ran
(the first chunk log): the two lists must differ in exactly these three flags (+ --seeds, --out and the Kit/portable-root tail)."""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

D = Path("<LOGS>/one_arm_elrobot/dice_runner")
SEEDS = D / "mat_r1_seeds.json"
WRIST_JSON = "<LOGS>/one_arm_elrobot/placement/wrist_mount_real_20261208.json"
WRIST_FOCAL = "17.07221546875"
doc = json.loads(SEEDS.read_text())
for bg in ("kitchen_mesh", "kitchen_p1"):
    a = json.loads(Path(doc["backgrounds"][bg]["orig_setup_json"]).read_text())["args"]
    f = ["--mode", str(a["mode"]), "--dx", str(a["dx"]), "--physics-hz", str(a["physics_hz"]), "--policy-hz", str(a["policy_hz"]), "--img", str(a["img"]),
         "--warmup-renders", str(a["warmup_renders"]), "--robot-standoff", str(a["robot_standoff"]), "--robot-side", str(a["robot_side"]),
         "--fit-support", str(a["fit_support"]), "--food-shape", str(a["food_shape"]), "--food-height", str(a["food_height"]),
         "--approach-ang-speed", str(a["approach_ang_speed"]), "--dice", str(a["dice"][0]), str(a["dice"][1]), "--dice-descend", str(a["dice_descend"]),
         "--dice-board-gap-mm", str(a["dice_board_gap_mm"]), "--knife", str(a["knife"]), "--floor-plane-visible", str(a["floor_plane_visible"]),
         "--skybox", str(a["skybox"]), "--scene", str(a["scene"]), "--photo", str(a["photo"]), "--background", str(a["background"]), "--robot", str(a["robot"]),
         "--robot-base-json", str(a["robot_base_json"]), "--robot-base-rule", str(a["robot_base_rule"]), "--tofu-yaw-file", str(a["tofu_yaw_file"]),
         "--tofu-yaw-rule", str(a["tofu_yaw_rule"]), "--top-camera", str(a["top_camera"]), "--top-size", str(a["top_size"][0]), str(a["top_size"][1]),
         "--cameras", str(a["cameras"])]
    if a.get("food_on_board"):
        f.append("--food-on-board")
    if a.get("level_board"):
        f.append("--level-board")
    if a.get("visual_background_root"):
        f += ["--visual-background-root", str(a["visual_background_root"])]
    if a.get("clear") == []:
        f.append("--clear")
    elif a.get("clear"):
        f += ["--clear"] + [str(x) for x in a["clear"]]
    f += ["--knife-material", doc["knife_material"], "--robot-material", doc["robot_material"]]
    base = list(f)
    f += ["--wrist-mount-json", WRIST_JSON, "--wrist-focal-mm", WRIST_FOCAL, "--wrist-render-16-9-resize"]
    out = D / f"realwrist_args_{bg}_r1.txt"
    out.write_text("\n".join(f) + "\n")
    # control: the argv the mat_r1 demo really ran
    first = sorted((D / "demos" / f"demo_4d071e9_{bg}_v5b_visual_mat_r1").glob("chunk_[0-9][0-9][0-9][0-9][0-9].log"))[0]
    log = first.read_text(errors="replace")
    m = re.search(r"Passing the following args to the base kit application:\s*(\[.*\])", log)
    real = ast.literal_eval(m.group(1))
    i = real.index("--seeds")
    real_base = real[:i]
    same = real_base == base
    print(bg, "tokens", len(f), "base list == mat_r1's real argv before --seeds:", same, "md5", hashlib.md5(out.read_bytes()).hexdigest(), out.name)
    if not same:
        print("  only in real:", [t for t in real_base if t not in base][:10], "only in mine:", [t for t in base if t not in real_base][:10])
        sys.exit(1)
