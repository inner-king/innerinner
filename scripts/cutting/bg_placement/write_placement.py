# SPDX-License-Identifier: Apache-2.0
"""Writes one replaced background's placement file (bg_placement/v1), which the one-arm generator reads (--background-placement).

The place is chosen by BG_PLACEMENT_RULE v1.4 (v1.3 with the work volume's height W_top = max(0.40, the base's
arm_top_z_above_counter_m + 0.05), recorded as w_top_m, w_top_source and arm_top_z_above_counter_m): exact clipping, no closing of the flat map, the support taken from the base
JSON's counter_support at every candidate, the candidate nearest the usable rectangle's centre. The background moves, not the
bundle: the written pose is R_new, t_new of placement.background_pose with dz = -h (0 when |h| <= 1 mm).

Readings of the rule fixed by the code lead before any score (2026-12-01): the pose takes dz only; the background's z_offset_m
(backgrounds.py) is recorded, never added, and where it is not zero |dz - z_offset_m| <= 1 mm or nothing is written. zband is the
inventory's (control.CONFIGS: 0.15 for the DROID backgrounds, none for B and E); close_cells is 0.

Nothing is written when the base JSON fails a check or no candidate meets every condition. The exit code says which.

A file written from research 1's base v9b3 is a trial file whatever the flags say. A trial file's name holds TRIAL and it goes to
onearm_dice_policy/bg_placement_TRIAL/ only. An existing file is not overwritten.

Needs pxr (the simfoundry-editor environment). Usage:
  python write_placement.py --background <id> --robot-base-json <json> --top-camera <json> --scene <scene dir> \\
      --rule <BG_PLACEMENT_RULE_v1.4 md> [--robotbox <json>] [--trial] --out <json>
"""

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]

import backgrounds as BG  # noqa: E402
import control  # noqa: E402
import placement as P  # noqa: E402
import run_record as RR  # noqa: E402
from trial_bases import TRIAL_BASE_SHA256  # noqa: E402 - the one list of trial bases (elrobot_draw.py reads it too)

SCHEMA = "bg_placement/v1"
SCENE_JSON = "s14_og/reconstructed_og_scene.json"
RULE_MD5 = "f302bf5bf1ee442de6ba4c59ed33d893"  # BG_PLACEMENT_RULE v1.4 (code lead), frozen
RULE_CAMERA_MD5 = "cec166d5ec20eba142e1647f1316b2ed"  # the scoring camera (v1.2 §0): topdown_camera_20261128_214129.json
TRIAL_FOLDER = ("onearm_dice_policy", "bg_placement_TRIAL")
DZ_DEADBAND_M = 0.001  # |h| at or below this: the background is not moved in z (v1.2 §6)
TOP_TOL_M = 0.001  # the placed top, h + dz, within this of z 0 [hand]
OFFSET_TOL_M = 0.001  # |dz - z_offset_m| where z_offset_m is not zero [hand]
ARM_BOX_BACKGROUNDS = ("mailbox", "throwaway", "droid2_0", "droid2_270")  # B, E and the D' candidates take a robot-box file (B's may keep
# no cluster); C and D (90 deg) take none
#: background id -> its row of control.CONFIGS: the USD, its pose (R_bg, t_bg) and the inventory's zband
CONFIG_PREFIX = {"mailbox": "mailbox_xv2_r1", "throwaway": "throwaway_xv2_r1", "droid1_norobot": "droid_v1_norobot",
                 "droid2": "droid_v2 90", "droid2_0": "droid_v2 0", "droid2_270": "droid_v2 270"}  # a row is named "<scene> <turn> deg ..."
VOLATILE_KEYS = ("written",)  # left out when two writes of the same inputs are compared

EXIT_NO_PLACE, EXIT_BASE, EXIT_INPUT = 3, 4, 5


class Refused(Exception):
    """Nothing is written. ``code`` is the exit code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def config_of(background_id):
    """The control.CONFIGS row of a replaced background."""
    (cfg,) = [c for c in control.CONFIGS if c["name"].startswith(CONFIG_PREFIX[background_id] + " ")]
    return cfg


def sha256_file(path):
    return RR.file_sha256(Path(path))


def _entry(path):
    return {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}


def usd_layers(usd):
    """The other layer files the USD composes (the DROID backgrounds' usdz), as paths, sorted. Textures are not layers."""
    from pxr import UsdUtils

    layers, _, unresolved = UsdUtils.ComputeAllDependencies(str(usd))
    if unresolved:
        raise Refused(EXIT_INPUT, f"{usd}: unresolved references {list(unresolved)}")
    root = Path(usd).resolve()
    return sorted(str(Path(x.realPath).resolve()) for x in layers if Path(x.realPath).resolve() != root)


def table_sha256(table):
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":"), default=float).encode()).hexdigest()


def height_change(h, background_id):
    """dz = -h, 0 inside the deadband; refuses a top that does not come to z 0, or a z_offset_m that says otherwise."""
    dz = 0.0 if abs(h) <= DZ_DEADBAND_M else -float(h)
    if abs(h + dz) > TOP_TOL_M:
        raise Refused(EXIT_NO_PLACE, f"the placed top h + dz = {1e3 * (h + dz):.3f} mm is not 0 within 1 mm")
    offset = BG.z_offset_m(background_id)
    if offset != 0.0 and abs(dz - offset) > OFFSET_TOL_M:
        raise Refused(EXIT_NO_PLACE, f"dz {1e3 * dz:.3f} mm differs from {background_id}'s z_offset_m {1e3 * offset:.3f} mm "
                                     "by more than 1 mm")
    return dz


def check_out(out, trial):
    out = Path(out).resolve()
    if trial:
        if "TRIAL" not in out.name or (out.parent.parent.name, out.parent.name) != TRIAL_FOLDER:
            raise Refused(EXIT_INPUT, f"a trial file is named *TRIAL* and goes to {'/'.join(TRIAL_FOLDER)}/, not {out}")
    elif "TRIAL" in out.name or out.parent.name == TRIAL_FOLDER[1]:
        raise Refused(EXIT_INPUT, f"{out} is a trial name or folder, and this file is not a trial file")
    if out.exists():
        raise Refused(EXIT_INPUT, f"{out} exists: a placement file is not overwritten")
    return out


def build(background_id, robot_base_json, top_camera, scene_dir, rule, robotbox=None, trial=False):
    """The placement document of one replaced background (without writing it). Raises Refused."""
    if background_id not in CONFIG_PREFIX or BG.background(background_id).source != "replaced":
        raise Refused(EXIT_INPUT, f"{background_id!r} is not a replaced background")
    if hashlib.md5(Path(rule).read_bytes()).hexdigest() != RULE_MD5:
        raise Refused(EXIT_INPUT, f"{rule} is not the frozen rule (md5 {RULE_MD5})")
    camera_md5 = hashlib.md5(Path(top_camera).read_bytes()).hexdigest()
    if camera_md5 != RULE_CAMERA_MD5:
        raise Refused(EXIT_INPUT, f"{top_camera} is not the rule's scoring camera (md5 {RULE_CAMERA_MD5}, got {camera_md5})")
    if (background_id in ARM_BOX_BACKGROUNDS) != (robotbox is not None):
        need = "needs" if background_id in ARM_BOX_BACKGROUNDS else "takes no"
        raise Refused(EXIT_INPUT, f"{background_id} {need} --robotbox (v1.2 §4)")
    cfg = config_of(background_id)
    usd = Path(cfg["usd"])
    scene_json = Path(scene_dir) / SCENE_JSON
    inputs = {"usd": _entry(usd), "usd_layers": [_entry(p) for p in usd_layers(usd)],
              "robot_base_json": _entry(robot_base_json), "top_camera_json": _entry(top_camera),
              "scene_json": _entry(scene_json), "rule_md5": RULE_MD5, "zband": cfg["zband"], "close_cells": 0,
              "usd_pose_xyz_xyzw": cfg["pose"]}
    boxes = []
    if robotbox is not None:
        clusters = [c for c in json.loads(Path(robotbox).read_text())["clusters"] if c["keep"]]
        boxes = P.arm_boxes_from_clusters(clusters)
        inputs["robotbox_json"] = _entry(robotbox)
    trial = bool(trial or inputs["robot_base_json"]["sha256"] in TRIAL_BASE_SHA256)
    psi = float(BG.background(background_id).yaw_deg)
    c_g = np.asarray(P.BOARDFIT_C_G, float)

    def support_at(centre):
        return P.base_counter_support(robot_base_json, centre, psi, c_g=c_g, scene_json=scene_json)

    try:
        support_at((0.0, 0.0))  # the base's checks do not depend on the centre: a bad base stops before the measuring
        w_top, w_top_source, arm_top = P.work_top(json.loads(Path(robot_base_json).read_text()))
    except P.BaseRejected as err:
        raise Refused(EXIT_BASE, f"the base JSON is rejected: {err}") from None
    bg = P.Background.measure(str(usd), str(top_camera), pose=cfg["pose"], zband=cfg["zband"], close_cells=0,
                              ref_xy=P.BOARDFIT_C_G, yaw_deg=psi, w_top=w_top)
    chosen, table = P.choose(bg, psi, support_at, boxes)
    if chosen is None:
        n = len(table)
        broken = {"S": sum(r["S_bad_cells"] > 0 for r in table), "V": sum(r["V_bad_cells"] > 0 for r in table),
                  "C1": sum(r["C1_no_mesh_share"] > P.C1_MAX for r in table),
                  "C2": sum(r["C2_arm_rays"] > 0 for r in table), "C3": sum(r["C3_blocked_rays"] > 0 for r in table)}
        raise Refused(EXIT_NO_PLACE, f"{background_id}: no candidate of {n} meets every condition (candidates failing: {broken}); "
                                     "the yaw and the background are not changed")
    (row,) = [r for r in table if tuple(r["centre"]) == (float(chosen[0]), float(chosen[1]))][:1]
    h = float(bg.surf.h)
    dz = height_change(h, background_id)
    if cfg["pose"] is None:
        R_bg, t_bg = np.eye(3), np.zeros(3)
    else:
        R_bg, t_bg = P.quat_xyzw_to_mat(cfg["pose"][3:]), np.asarray(cfg["pose"][:3], float)
    R_new, t_new = P.background_pose(psi, R_bg, t_bg, np.asarray(chosen, float), c_g, dz)
    quat = Rot.from_matrix(R_new).as_quat()
    if quat[3] < 0:  # one sign of the two that name the same rotation
        quat = -quat
    tool = RR.runner_record(HERE / "placement.py", repo=HERE)
    tool["writer_sha256"] = sha256_file(__file__)
    return {
        "schema": SCHEMA, "background_id": background_id, "trial": trial,
        "psi_deg": psi, "c_star_xy": [float(chosen[0]), float(chosen[1])], "c_g_xy": [float(v) for v in c_g],
        "h_m": h, "dz_m": dz, "z_offset_m": BG.z_offset_m(background_id), "placed_top_m": h + dz,
        "R_new": [[float(v) for v in r] for r in R_new], "t_new": [float(v) for v in t_new],
        "pos": [float(v) for v in t_new], "ori_xyzw": [float(v) for v in quat],
        "conditions": {"chosen": {k: row[k] for k in ("S_bad_cells", "V_bad_cells", "C1_no_mesh_share", "C2_arm_rays",
                                                      "C3_blocked_rays", "distance_to_c0")},
                       "candidates": len(table), "passing": sum(bool(r["pass"]) for r in table),
                       "candidate_table_sha256": table_sha256(table), "arm_boxes": len(boxes)},
        "w_top_m": w_top, "w_top_source": w_top_source,
        **({} if arm_top is None else {P.ARM_TOP_KEY: arm_top}),
        "inputs": inputs, "tool": tool,
        "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def write(doc, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as fh:  # never over an existing file
        fh.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--background", required=True, choices=sorted(CONFIG_PREFIX))
    ap.add_argument("--robot-base-json", type=Path, required=True)
    ap.add_argument("--top-camera", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--rule", type=Path, required=True)
    ap.add_argument("--robotbox", type=Path, default=None)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        # the trial rule is applied to the name before the long measurement, and again to the document
        base_trial = sha256_file(args.robot_base_json) in TRIAL_BASE_SHA256
        check_out(args.out, args.trial or base_trial)
        doc = build(args.background, args.robot_base_json, args.top_camera, args.scene, args.rule, robotbox=args.robotbox,
                    trial=args.trial)
        write(doc, check_out(args.out, doc["trial"]))
    except Refused as err:
        print(f"[placement] refused (exit {err.code}): {err}", file=sys.stderr)
        return err.code
    print(f"[placement] {'TRIAL ' if doc['trial'] else ''}{args.out}: c* {doc['c_star_xy']}, dz {1e3 * doc['dz_m']:.3f} mm, "
          f"{doc['conditions']['passing']} of {doc['conditions']['candidates']} candidates pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
