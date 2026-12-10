# SPDX-License-Identifier: Apache-2.0
"""D3 smoke judge (criteria: onearm_dice_policy/D3_D6_CRITERIA_draft_ko.md, section 'D3 스모크'): PASS, FAIL or 자료 없음
(NA) for each item of a run folder. CPU only; it reads the record (setup.json, the episode json, the episode npz, the logs)
and runs no simulator.

Usage:
    d3_smoke_judge.py <run folder> [--episode FILE] [--reference-log LOG] [--log LOG] [--dispositions JSON]
                      [--scene-json FILE] [--out JSON]

A missing input is 자료 없음 (NA), never PASS. The thresholds are imported, not copied: tofu_thresholds (the camera rules),
t2_v1_judge.V1_THRESHOLDS (the knife-hand drift), top_camera's readback tolerances, tofu_policy_episodes.dice_success (the
dice verdict, recomputed and compared with the recorded one), and backgrounds (the removals and the z offset).

Items (D3 smoke, 통과 1–4):
  1  setup gate: the drives read back (1.1), the robot base (1.2), no prop moved (1.3), the top camera read back (1.4),
     the background's lighting and hue read back (1.5), the removed objects are the rule's (1.6), the z offset recorded (1.7)
  2  result: dice_success basic (2.1), held (2.2), the knife-hand drift of V1 8a (2.3), ik_over_limit (2.4), sim_blown (2.5),
     the commit the GO names and a clean tree (2.6, setup.runner.commit and dirty False), and, in a policy run only, the
     clipped ticks zero (2.7: the step limit's, limit_step_clipped_ticks; for the ElRobot's joint policy, which has no step
     limit, the targets cut to the joint limits, joint_clipped_ticks); in an ElRobot episode only, its safety record after the
     run saw no contact (2.8; no record is 자료 없음)
  3  cameras, top and wrist: no black, flat, occluded or saturated frame (3.top, 3.wrist)
  4  new warnings against the reference log, each one dispositioned (4)
The report rows (보고) are listed without a verdict.

--dispositions is a JSON object: {kind: {"disposition": "no_effect" | "affects", "reason": "..."}}, where kind is the
normalised warning line the judge prints in item 4 (timestamps, paths, hashes and numbers replaced). A kind with no reason
is not dispositioned; "affects" fails item 4.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(HERE), str(HERE / "policy"), str(HERE.parent / "elrobot" / "twoarm")]

import backgrounds as BG  # noqa: E402
import t2_v1_judge as V1  # noqa: E402
import safety_verdict as SV  # noqa: E402  (an ElRobot episode's safety record, safety_posthoc.py)
import tofu_policy_episodes as RUN  # noqa: E402  (dice_success)
import tofu_thresholds as TT  # noqa: E402
import top_camera as TC  # noqa: E402

PASS, FAIL, NA = "PASS", "FAIL", "자료 없음"
SATURATION_LEVEL = 250  # a pixel whose three channels all exceed this is saturated [hand]
SATURATION_FRACTION = 0.5  # a frame whose saturated share exceeds this is bad [hand]
ANSI = re.compile(r"\x1b\[[0-9;]*m")
WARN = re.compile(r"(?i)\b(warn(ing)?|error)\b")


def row(group, code, name, value, rule, state, reason=""):
    return {"group": group, "code": code, "name": name, "value": value, "rule": rule, "state": state, "reason": reason}


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _load_json(path):
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


# ---- item 1: the setup gate ----------------------------------------------------------------------------------------------------

def item1(setup, ep, scene_json):
    rows = []
    setup = setup or {}
    el = setup.get("elrobot") or {}
    drv = el.get("drives") or {}
    chk = drv.get("drive_check") or {}
    rb = drv.get("drive_readback")
    exp = chk.get("expected")
    arm = chk.get("arm_checked")
    if rb is None or exp is None or arm is None:
        rows.append(row("1", "1.1", "drive readback", None, "arm joints read back the expected stiffness, damping, max effort",
                        NA, "setup.elrobot.drives.drive_readback / drive_check missing"))
    else:
        bad = []
        for j in arm:
            r = rb.get(j) or {}
            for key in ("stiffness", "damping", "max_effort"):
                if not (_num(r.get(key)) and abs(r[key] - exp[key]) <= 1e-6 * max(1.0, abs(exp[key]))):
                    bad.append(f"{j}.{key}={r.get(key)}")
        rows.append(row("1", "1.1", "drive readback", len(arm), "arm joints = expected", FAIL if bad else PASS,
                        "; ".join(bad[:4])))

    rbase = el.get("robot_base")
    if rbase is None or "ok" not in rbase:
        rows.append(row("1", "1.2", "robot base pose", None, "the base was placed by its file (ok)", NA,
                        "setup.elrobot.robot_base missing"))
    else:
        rows.append(row("1", "1.2", "robot base pose", rbase.get("diff_mm"), "ok True", PASS if rbase["ok"] is True else FAIL))

    su = el.get("scene_unmoved")
    if su is None or "ok" not in su or "tolerance" not in su:
        rows.append(row("1", "1.3", "no prop moved", None, "max move <= tolerance and max turn <= tolerance", NA,
                        "setup.elrobot.scene_unmoved missing"))
    else:
        tol = su["tolerance"]
        good = (su["ok"] is True and _num(su.get("max_move_mm")) and _num(su.get("max_turn_deg"))
                and su["max_move_mm"] <= tol["pos_mm"] and su["max_turn_deg"] <= tol["angle_deg"])
        rows.append(row("1", "1.3", "no prop moved", su.get("max_move_mm"), "max move and turn within tolerance",
                        PASS if good else FAIL))

    tc = (setup.get("top_camera") or {}).get("readback")
    need = ("fx", "fy", "cx", "cy", "position_mm", "rotation_deg")
    if tc is None or any(k not in tc for k in need):
        rows.append(row("1", "1.4", "top camera read back", None,
                        f"px <= {TC.READBACK_PX}, mm <= {TC.READBACK_MM}, deg <= {TC.READBACK_DEG}", NA,
                        "setup.top_camera.readback missing or incomplete"))
    else:
        bad = [k for k in ("fx", "fy", "cx", "cy") if not (_num(tc[k]) and tc[k] <= TC.READBACK_PX)]
        bad += ["position_mm"] if not (_num(tc["position_mm"]) and tc["position_mm"] <= TC.READBACK_MM) else []
        bad += ["rotation_deg"] if not (_num(tc["rotation_deg"]) and tc["rotation_deg"] <= TC.READBACK_DEG) else []
        rows.append(row("1", "1.4", "top camera read back", tc, "tolerances of top_camera", FAIL if bad else PASS, ", ".join(bad)))

    bgr = (ep or {}).get("background")
    applied = (bgr or {}).get("applied")
    if bgr is None or applied is None:
        rows.append(row("1", "1.5", "background lighting and hue read back", None,
                        "lighting True; mesh_hue True on the 5c mesh", NA, "no applied record in the episode's background"))
    else:
        kind = BG.BACKGROUNDS[bgr["id"]].source if bgr.get("id") in BG.BACKGROUNDS else None
        mesh = kind == "kitchen_mesh"  # the runner draws the hue for the 5c mesh only (background_apply.py): a replaced scene has none
        need = {"lighting": True}
        if mesh:
            need["mesh_hue"] = True
        missing = [k for k in need if k not in applied]
        wrong = [k for k in need if k in applied and applied[k] is not need[k]]
        state = NA if missing else (FAIL if wrong else PASS)
        why = (f"not read back: {missing}" if missing else f"not applied: {wrong}" if wrong else "")
        rows.append(row("1", "1.5", "background lighting and hue read back", applied,
                        "lighting True; mesh_hue True on the 5c mesh (plate reported only)", state, why))

    bgs = setup.get("background")
    if bgs is None:
        rows.append(row("1", "1.6", "removed objects are the rule's", None, "removed == removed_objects(scene)", NA,
                        "setup.background missing"))
        rows.append(row("1", "1.7", "background z offset recorded", None, "finite, equals the background's", NA,
                        "setup.background missing"))
    else:
        if scene_json is None or not Path(scene_json).is_file():
            rows.append(row("1", "1.6", "removed objects are the rule's", bgs.get("removed"),
                            "removed == removed_objects(scene)", NA, "the scene JSON is not on this machine"))
        else:
            try:
                init = json.loads(Path(scene_json).read_text())["objects_info"]["init_info"]
                expect = BG.removed_objects(init, bgs["id"])
                ok = bgs.get("removed") == expect
                rows.append(row("1", "1.6", "removed objects are the rule's", bgs.get("removed"),
                                "removed == removed_objects(scene)", PASS if ok else FAIL,
                                "" if ok else f"record {bgs.get('removed')} vs rule {expect}"))
            except (KeyError, TypeError, ValueError) as err:
                rows.append(row("1", "1.6", "removed objects are the rule's", bgs.get("removed"),
                                "removed == removed_objects(scene)", NA, f"scene JSON unreadable: {err}"))
        z = bgs.get("background_z_offset_m")
        try:
            want = BG.z_offset_m(bgs["id"])
        except (KeyError, ValueError):
            want = None
        if not _num(z):
            rows.append(row("1", "1.7", "background z offset recorded", z, "finite, equals the background's", NA,
                            "background_z_offset_m missing"))
        else:
            ok = want is not None and abs(z - want) <= 1e-12
            rows.append(row("1", "1.7", "background z offset recorded", z, "finite, equals the background's", PASS if ok else FAIL))
    return rows


# ---- item 2: the result --------------------------------------------------------------------------------------------------

def recomputed_basic(setup, ep):
    """The dice_success basic verdict recomputed from the episode's own record: the one function item 2.1 and the demonstration selection
    (policy/demo_selection.py) share. Returns ``(basic, None)``, or ``(None, (rule, reason))`` when an input is missing, the two texts item
    2.1 prints for it."""
    o = (ep or {}).get("outcome") or {}
    dz = o.get("dice")
    args = (setup or {}).get("args") or {}
    needed = ("held", "hand_drift_deg", "board_moved_mm", "dice_basic")
    if dz is None or any(k not in o for k in needed) or "max_hand_drift_deg" not in args or "max_board_move_mm" not in args:
        return None, ("dice_success basic (recomputed) and the recorded verdict agree",
                      "outcome.dice or its inputs, or setup.args' drift and move limits, missing")
    moved = max(o["other_objects_moved_mm"].values()) if o.get("other_objects_moved_mm") else None
    a = SimpleNamespace(max_hand_drift_deg=args["max_hand_drift_deg"], max_board_move_mm=args["max_board_move_mm"])
    dz_full = dict(dz)
    dz_full.setdefault("ratio_min", None)
    dz_full.setdefault("ratio_max", None)
    dz_full.setdefault("crumbs_mass_frac", 0.0)
    dz_full.setdefault("escaped_frac", 0.0)
    try:
        basic, _ = RUN.dice_success(o, dz_full, moved, a)
    except (KeyError, TypeError) as err:
        return None, ("dice_success basic", f"dice_success input missing: {err}")
    return basic, None


def item2(setup, ep, expected_commit=None):
    rows = []
    o = (ep or {}).get("outcome") or {}
    basic, missing = recomputed_basic(setup, ep)
    if missing is not None:
        rows.append(row("2", "2.1", "dice_success basic", None, missing[0], NA, missing[1]))
    else:
        agree = bool(o["dice_basic"]) == bool(basic)
        state = FAIL if not agree else (PASS if basic else FAIL)
        rows.append(row("2", "2.1", "dice_success basic", bool(basic), "dice_success basic; the record agrees", state,
                        "" if agree else f"record says {o['dice_basic']}, recomputed {basic}"))

    held = o.get("held")
    if held is None:
        rows.append(row("2", "2.2", "held", None, "held is True", NA, "outcome.held missing"))
    else:
        rows.append(row("2", "2.2", "held", held, "held is True", PASS if held is True else FAIL))

    mm, deg = o.get("mount_drift_max_mm"), o.get("mount_drift_max_deg")
    if not (_num(mm) and _num(deg)):
        rows.append(row("2", "2.3", "knife-hand drift (V1 8a)", None, "<= V1 knife_mount_drift_mm and _deg", NA,
                        "outcome.mount_drift_max_mm / _deg missing"))
    else:
        lim_mm, lim_deg = V1.V1_THRESHOLDS["knife_mount_drift_mm"], V1.V1_THRESHOLDS["knife_mount_drift_deg"]
        ok = mm <= lim_mm and deg <= lim_deg
        rows.append(row("2", "2.3", "knife-hand drift (V1 8a)", [mm, deg], f"<= {lim_mm} mm, <= {lim_deg} deg",
                        PASS if ok else FAIL))

    for code, name, key, want in (("2.4", "ik_over_limit", "ik_over_limit", False), ("2.5", "sim_blown", "sim_blown", False)):
        v = o.get(key)
        if v is None:
            rows.append(row("2", code, name, None, f"{key} is {want}", NA, f"outcome.{key} missing"))
        else:
            rows.append(row("2", code, name, v, f"{key} is {want}", PASS if v is want else FAIL))

    runner = (setup or {}).get("runner") or {}
    commit, gsha = runner.get("commit"), runner.get("generator_sha256")
    gsha_ok = isinstance(gsha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", gsha) is not None
    if expected_commit is None:
        rows.append(row("2", "2.6", "code commit is the GO's", commit, "setup.runner.commit == --expected-commit", NA,
                        "no --expected-commit given (the GO's SHA)"))
    elif commit is None:
        rows.append(row("2", "2.6", "code commit is the GO's", None, "setup.runner.commit == --expected-commit", NA,
                        "setup.runner.commit missing (the runner does not write it)"))
    elif commit != expected_commit or not gsha_ok:
        rows.append(row("2", "2.6", "code commit is the GO's", commit, "setup.runner.commit == --expected-commit", FAIL,
                        f"record {commit}, expected {expected_commit}; generator_sha256 ok: {gsha_ok}"))
    elif runner.get("dirty") is True:  # the commit is there, but the run's tree had changes the commit does not hold
        rows.append(row("2", "2.6", "code commit is the GO's", commit,
                        "setup.runner.commit == --expected-commit and dirty False", FAIL,
                        "setup.runner.dirty True: the run's code is not the commit's"))
    elif not isinstance(runner.get("dirty"), bool):
        rows.append(row("2", "2.6", "code commit is the GO's", commit,
                        "setup.runner.commit == --expected-commit and dirty False", NA,
                        "setup.runner.dirty missing or not a bool (the runner does not write it)"))
    else:
        rows.append(row("2", "2.6", "code commit is the GO's", commit,
                        "setup.runner.commit == --expected-commit and dirty False", PASS))

    if (ep or {}).get("mode") == "policy":  # the ceiling run only: the smoke does not judge it
        # the ElRobot's joint policy has no step limit: its targets are cut to the joint limits, and a ceiling run's (the demonstration's
        # own commands) must never be cut
        name, key = (("joint targets clipped ticks", "joint_clipped_ticks") if ep.get("robot") == "elrobot"
                     else ("limit step clipped ticks", "limit_step_clipped_ticks"))
        clipped = o.get(key)
        if clipped is None:
            rows.append(row("2", "2.7", name, None, f"{key} == 0 (policy run)", NA,
                            f"outcome.{key} missing (the runner does not count the clipped ticks)"))
        else:
            rows.append(row("2", "2.7", name, clipped, f"{key} == 0 (policy run)", PASS if clipped == 0 else FAIL))
    return rows


def safety_rows(ep_path, ep):
    """2.8, an ElRobot episode only: its safety record saw no contact. No record is 자료 없음, never PASS."""
    if not ep or ep.get("robot") != "elrobot" or ep_path is None:
        return []
    state, reason = SV.verdict(ep_path, ep)
    want = "safety_posthoc.py's record of this episode: no knife_self, eye or h_ped contact"
    return [row("2", "2.8", "safety (after the run)", state, want,
                {SV.CLEAN: PASS, SV.CONTACT: FAIL}.get(state, NA), reason)]


# ---- item 3: the cameras -------------------------------------------------------------------------------------------------

def frame_flags(frame):
    """(black, flat, occluded, saturated) of one frame (H, W, 3) uint8, with the inventory's and the T1 rules."""
    f = frame.astype(np.float32)
    black = f.mean() < TT.THRESHOLDS["camera_black_mean"]
    flat = f.std() < TT.THRESHOLDS["camera_flat_std"]
    occ = float(np.mean(np.max(frame, axis=-1) < TT.THRESHOLDS["camera_occluded_channel_max"]))
    occluded = occ > TT.THRESHOLDS["camera_occluded_fraction"]
    sat = float(np.mean(np.min(frame, axis=-1) > SATURATION_LEVEL))
    return bool(black), bool(flat), bool(occluded), bool(sat > SATURATION_FRACTION)


def item3(npz_path):
    rows = []
    z = None
    if npz_path is not None and Path(npz_path).is_file():
        z = np.load(npz_path)
    for cam in ("top", "wrist"):
        key = f"images_{cam}"
        if z is None or key not in z.files:
            rows.append(row("3", f"3.{cam}", f"{cam} camera frames", None,
                            "no black, flat, occluded or saturated frame", NA, f"{key} not in the episode npz"))
            continue
        frames = z[key]
        counts = {"black": 0, "flat": 0, "occluded": 0, "saturated": 0}
        bad = 0
        names = ("black", "flat", "occluded", "saturated")
        for fr in frames:
            flags = frame_flags(fr)
            bad += any(flags)
            for n, v in zip(names, flags):
                counts[n] += v
        rows.append(row("3", f"3.{cam}", f"{cam} camera frames", {"frames": len(frames), "bad": bad, **counts},
                        "bad frames == 0 (black, flat, occluded, saturated)", PASS if bad == 0 else FAIL,
                        "" if bad == 0 else ", ".join(f"{k} {v}" for k, v in counts.items() if v)))
    return rows


# ---- item 4: the new warnings -------------------------------------------------------------------------------------------

def warning_kinds(path):
    kinds = set()
    for line in Path(path).read_text(errors="replace").splitlines():
        line = ANSI.sub("", line)
        if not WARN.search(line):
            continue
        k = re.sub(r"\[[^\]]*\]", "", line)  # timestamps and tags
        k = re.sub(r"/\S+", "P", k)  # paths
        k = re.sub(r"\b[0-9a-fA-F]{8,}\b", "H", k)  # hashes
        k = re.sub(r"\d+(\.\d+)?", "N", k)  # numbers
        kinds.add(" ".join(k.split())[:160])
    return kinds


def item4(log_path, ref_path, dispositions):
    if log_path is None or not Path(log_path).is_file():
        return [row("4", "4", "new warnings", None, "every kind not in the reference log is dispositioned", NA, "no run log")]
    if ref_path is None or not Path(ref_path).is_file():
        return [row("4", "4", "new warnings", None, "every kind not in the reference log is dispositioned", NA,
                    "no reference log")]
    run, ref = warning_kinds(log_path), warning_kinds(ref_path)
    new = sorted(run - ref)
    if not new:
        return [row("4", "4", "new warnings", 0, "every kind not in the reference log is dispositioned", PASS,
                    f"{len(run)} kinds, all in the reference")]
    disp = dispositions or {}
    missing = [k for k in new if k not in disp]
    affects = [k for k in new if k in disp and disp[k].get("disposition") == "affects"]
    unreasoned = [k for k in new if k in disp and disp[k].get("disposition") == "no_effect" and not disp[k].get("reason")]
    if affects:
        state, why = FAIL, f"{len(affects)} kind(s) affect the run"
    elif missing or unreasoned:
        state, why = NA, f"{len(missing)} new kind(s) not dispositioned, {len(unreasoned)} without a reason"
    else:
        state, why = PASS, f"{len(new)} new kind(s), each dispositioned with a reason"
    return [row("4", "4", "new warnings", new, "every kind not in the reference log is dispositioned", state, why)]


# ---- reports (보고) ----------------------------------------------------------------------------------------------------

def reports(setup, ep):
    o = (ep or {}).get("outcome") or {}
    dz = o.get("dice") or {}
    items = [
        ("cut clearance, per cut (measured, commanded)", "cut_clearance" in o or "cut_clearance" in dz),
        ("slip reach on slip cuts", "slip_reach" in o),
        ("knife-hand drift (max)", "mount_drift_max_mm" in o),
        ("tracking error", "tracking_mm_max" in o),
        ("piece masses", "piece_mass_g" in dz),
        ("strict verdict", "dice_strict" in o),
        ("wall clock and MPM ms per step", "wall_s" in o and "mpm_step_ms" in o),
        ("RSS and VRAM maxima", False),
        ("one-tick screen delay", False),
        ("top and wrist mosaics, mp4 and GIF without text", False),
    ]
    return [row("report", "-", name, "present" if ok else None, "reported, not judged", "보고" if ok else NA,
                "" if ok else "not in the record") for name, ok in items]


# ---- the run ------------------------------------------------------------------------------------------------------------

def judge_episode(run_dir, ep_path, setup, *, reference_log=None, log=None, dispositions=None, scene_json=None,
                  expected_commit=None):
    ep = _load_json(ep_path) if ep_path is not None else None
    npz = Path(ep_path).with_suffix(".npz") if ep_path is not None else None
    if scene_json is None and setup is not None and (setup.get("args") or {}).get("scene"):
        cand = Path(setup["args"]["scene"]) / "s14_og" / "reconstructed_og_scene.json"
        scene_json = cand if cand.is_file() else None
    rows = (item1(setup, ep, scene_json) + item2(setup, ep, expected_commit) + safety_rows(ep_path, ep) + item3(npz)
            + item4(log, reference_log, dispositions))
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r["state"])
    verdict = {g: (FAIL if FAIL in s else (PASS if all(x == PASS for x in s) else NA)) for g, s in groups.items()}
    overall = FAIL if FAIL in verdict.values() else (NA if NA in verdict.values() else PASS)
    return {"run": str(run_dir), "episode": Path(ep_path).name if ep_path is not None else None, "rows": rows + reports(setup, ep),
            "groups": verdict, "verdict": overall}


def judge_run(run_dir, *, episode=None, reference_log=None, log=None, dispositions=None, scene_json=None, expected_commit=None):
    run_dir = Path(run_dir)
    setup = _load_json(run_dir / "setup.json")
    eps = [episode] if episode else sorted(p for p in run_dir.glob("ep_*.json") if not p.name.endswith("_track.json"))
    if not eps:
        return [{"run": str(run_dir), "episode": None, "rows": [row("1", "1.0", "episode record", None, "one episode json", NA,
                                                                  "no ep_*.json in the run folder")],
                 "groups": {"1": NA}, "verdict": NA}]
    return [judge_episode(run_dir, p, setup, reference_log=reference_log, log=log, dispositions=dispositions,
                          scene_json=scene_json, expected_commit=expected_commit) for p in eps]


def print_report(results):
    for res in results:
        print(f"== {res['run']} / {res['episode']}: verdict {res['verdict']} (groups {res['groups']})")
        for r in res["rows"]:
            v = "" if r["value"] is None else f" value={str(r['value'])[:80]}"
            print(f"  {r['code']:>7} {r['state']:<8} {r['name']}{v}" + (f"  [{r['reason']}]" if r["reason"] else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--episode", type=Path, default=None)
    ap.add_argument("--reference-log", type=Path, default=None)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--dispositions", type=Path, default=None)
    ap.add_argument("--scene-json", type=Path, default=None)
    ap.add_argument("--expected-commit", default=None, help="the commit the GO names; the record must carry the same")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    disp = json.loads(args.dispositions.read_text()) if args.dispositions else None
    results = judge_run(args.run, episode=args.episode, reference_log=args.reference_log, log=args.log, dispositions=disp,
                        scene_json=args.scene_json, expected_commit=args.expected_commit)
    print_report(results)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
