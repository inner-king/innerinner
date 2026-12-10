# SPDX-License-Identifier: Apache-2.0
"""Positive control of placement.py: under the inventory's conditions the tool reproduces BG_PLAN §3's five-class numbers.

BG_PLACEMENT_RULE §1 requires the control to pass (every class within 0.1 percentage point of the recorded row) before a
scene is scored. The conditions are the inventory's: the camera of topdown_camera_20261128_204306.json referenced to the
kitchen board, the psi of BG_PLAN §2 as the rig yaw, the poses of the DROID backgrounds (holeIndices dropped), and the
board centre at the centre of the usable rectangle (or the given centre, for throwaway). The E arm boxes are the
kept robotbox clusters, grown by 1 cm.

Usage: python control.py --out <json>   (needs pxr: the simfoundry-editor environment)
"""

import argparse, os
import json
from pathlib import Path

import numpy as np

import placement as P

HERE_INV = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/bg_inventory_20261128'))
CAMERA = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/topdown_camera_20261128_204306.json'))
MAILBOX = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/final_veg/yt_fix/design/xv2/Data/mailbox_xv2_r1/s14_og/background/mesh_background_0.usd')
THROWAWAY = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/final_veg/yt_fix/design/xv2/Data/throwaway_xv2_r1/s14_og/background/mesh_background_0.usd')
DROID_V1 = (os.environ.get("SIMFOUNDRY_OLD_CLONE", "SimFoundry") + '/assets/backgrounds/mesh_backgrounds/droid_v1_norobot.usd')
DROID_V2 = (os.environ.get("SIMFOUNDRY_OLD_CLONE", "SimFoundry") + '/assets/backgrounds/mesh_backgrounds/droid_v2.usd')
POSE_V1 = [0.2707073604808121, -0.1681528118306067, -0.9632288943621545, 0.6021388193327848, -0.3789668508195991,
           -0.37127489680227904, 0.5966304712607736]
POSE_V2 = [-0.3940523131, 0.0057489028, -1.001481161, 0.4791198197, -0.5211414681, -0.5176875663, 0.4804740911]
ROBOTBOX = HERE_INV / "robotbox" / "robotbox_throwaway_xv2_r1.json"

# BG_PLAN §3 (summary_5class.txt): 상판 / 1–5 cm / 벽 / 낮음 / 메시 없음, per cent
CONFIGS = [
    dict(name="mailbox_xv2_r1 0 deg", usd=MAILBOX, pose=None, zband=None, close=0, yaw=0, board=None,
         expected=(78.5, 2.6, 17.5, 0.0, 1.3)),
    dict(name="throwaway_xv2_r1 0 deg (board 0.023 0.096)", usd=THROWAWAY, pose=None, zband=None, close=0, yaw=0,
         board=(0.023, 0.096), expected=(57.8, 6.9, 32.2, 2.9, 0.2), arm=True),
    dict(name="droid_v1_norobot 270 deg", usd=DROID_V1, pose=POSE_V1, zband=0.15, close=1, yaw=270, board=None,
         expected=(97.2, 2.8, 0.0, 0.0, 0.0)),
    dict(name="droid_v2 90 deg", usd=DROID_V2, pose=POSE_V2, zband=0.15, close=1, yaw=90, board=None,
         expected=(87.3, 5.5, 1.5, 5.4, 0.2)),
    # D' candidates (evaluation only; DPRIME_SELECTION_RULE): the same USD, pose and zband as the 90 deg row, the turn alone differs;
    # the inventory's rows of the same scene (summary_5class.txt)
    dict(name="droid_v2 0 deg", usd=DROID_V2, pose=POSE_V2, zband=0.15, close=1, yaw=0, board=None,
         expected=(77.2, 2.1, 0.0, 20.7, 0.0)),
    dict(name="droid_v2 270 deg", usd=DROID_V2, pose=POSE_V2, zband=0.15, close=1, yaw=270, board=None,
         expected=(79.6, 0.0, 0.0, 20.3, 0.0)),
]
TOLERANCE_PP = 0.1


def run(camera=CAMERA, robotbox=ROBOTBOX):
    clusters = [c for c in json.loads(Path(robotbox).read_text())["clusters"] if c["keep"]]
    boxes = P.arm_boxes_from_clusters(clusters)
    rows = []
    for cfg in CONFIGS:
        bg = P.Background.measure(cfg["usd"], camera, pose=cfg["pose"], zband=cfg["zband"], close_cells=cfg["close"],
                                  ref_xy=P.KITCHEN_BOARD, yaw_deg=cfg["yaw"], board=cfg["board"], sampler="v2", seed=0)
        centre = bg.ref_centre
        cls = bg.classes(centre)
        ours = P.five_classes(cls)
        ours_t = (ours["counter"], ours["off_1to5cm"], ours["wall_over5cm"], ours["low_over5cm"], ours["no_mesh"])
        diff = [round(o - e, 3) for o, e in zip(ours_t, cfg["expected"])]
        row = {"name": cfg["name"], "centre": [round(v, 4) for v in centre], "surface_h_m": round(bg.surf.h, 5),
               "ours": [round(v, 3) for v in ours_t], "expected": list(cfg["expected"]), "diff": diff,
               "max_abs_diff_pp": round(max(abs(d) for d in diff), 3), "rays": int(cls.size)}
        if cfg.get("arm"):
            hit = bg.first_hits(centre)
            row["arm_rays"] = P.arm_ray_count(hit, boxes, bg.surf.h)
            row["arm_boxes"] = [[round(v, 4) for v in b] for b in boxes]
            row["arm_expected"] = 0  # BG_PLAN §3: 팔 광선 0 at 0 deg
        rows.append(row)
    worst = max(r["max_abs_diff_pp"] for r in rows)
    arm_ok = all(r.get("arm_rays", 0) == r.get("arm_expected", 0) for r in rows if "arm_expected" in r)
    return {"tolerance_pp": TOLERANCE_PP, "rows": rows, "largest_difference_pp": worst,
            "arm_rays_match": arm_ok, "pass": bool(worst <= TOLERANCE_PP and arm_ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=Path, default=CAMERA)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = run(args.camera)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res["rows"]:
        print(f"{r['name']}: ours {r['ours']} expected {r['expected']} diff {r['diff']}"
              + (f" arm rays {r['arm_rays']}" if "arm_rays" in r else ""))
    print(f"largest difference {res['largest_difference_pp']} pp (tolerance {TOLERANCE_PP}); pass {res['pass']}")


if __name__ == "__main__":
    main()
