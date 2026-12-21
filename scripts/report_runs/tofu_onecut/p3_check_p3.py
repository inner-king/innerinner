# SPDX-License-Identifier: Apache-2.0
"""Checks of proposal 3 before any training (p3/plan_ko.md, md5 a8a6ef90ef1367138ff1145d8f1294df, fixed 2026-11-04
14:34 before any run). Subcommands, each writing logs/check_<name>.json:

  across <name>=<accepted.txt | run dir> ...   share of ticks (from tick 2) whose next command is > 2 mm from the hand
                                               across the blade; the same function as gap_across.py (P2: 0.0398)
  t1 <A dir>                                   generator difference: fresh ffa310e run A against the P2 demos gen_a 0-3
  t0 <A dir> <B dir> [<C dir>]                 sigma-0 twin: draw, cook knife command, dart_offset; C = second ffa310e run
  smoke <A dir> <B dir> <S dir>                sigma-10 smoke: the plan's five conditions
  data <accepted.txt> <dataset root> <A dir> <B dir>   episodes after conversion, across share against P2 and sigma 0
  grips <new run dir> ...                      report only: the old demos' knife-in-hand recovered from the new runs'
                                               cook commands (criteria fixed in STATE.md before running it)

Why the cook knife command and not the hand: the cook's knife pose comes from the plan alone (draw, scene), while the
hand command is that pose times the regrasp's knife-in-hand, which changes from run to run (NOTES 10-27 19:11).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

R = Path("<LOGS>/tofu_policy")
D = Path("<LOGS>/final_veg/policy_design/p3")
WT = Path("<REPO>")
SF = "<CONDA>/envs/simfoundry/bin/python"
P2_LIST = R / "demos_lidar/accepted.txt"
OLD = R / "runs_lidar/gen_a"
SEEDS = (0, 1, 2, 3)
COOK = ("hover", "stroke", "after")
CMD_TOL_MM, EDGE_MARGIN_MM, CLIP_M, SAME_TOL = 0.01, 1.0, 0.025, 1e-5
GAP_MM, MIN_SMOKE_OK, MIN_EPISODES, ACROSS_FACTOR, SIGMA0_BAND = 2.0, 3, 170, 2.0, 0.02


def load(d, s):
    d = Path(d)
    return json.loads((d / f"ep_{s:05d}.json").read_text()), np.load(d / f"ep_{s:05d}.npz")


def pose9(a):  # the generator's pose9
    a = np.asarray(a, dtype=float)
    b1 = a[3:6] / np.linalg.norm(a[3:6])
    b2 = a[6:9] - (b1 @ a[6:9]) * b1
    b2 /= np.linalg.norm(b2)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)


def quat_R(q):  # xyzw
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ang_deg(Ra, Rb):
    """Angle between two rotations [deg] in the atan2 form. Why not acos((tr - 1) / 2): near 0 it amplifies rounding by a
    square root, and with the float32 commands its floor is 0.01-0.02 deg, the size of the thresholds it is compared
    with (twin_a seeds 0-3: acos 0.0098-0.0216 deg against atan2 0.0000013-0.0000025 deg for the same rotations)."""
    M = np.asarray(Ra, float).T @ np.asarray(Rb, float)
    v = 0.5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    return math.degrees(math.atan2(float(np.linalg.norm(v)), (np.trace(M) - 1) / 2))


def across_mm(z):
    """|next command - hand| across the blade [mm] at every tick from 2 (gap_across.py, unchanged)."""
    st, cmd, ph, cs = z["state"].astype(float), z["cmd"].astype(float), z["step_phase"], z["cmd_steps"].astype(float)
    T = len(cmd)
    every = round(len(ph) / T)
    idx = [min(i * every, len(cs) - 1) for i in range(T)]
    P, Q = cmd[:, :2] - cmd[:, :2].mean(0), cs[idx, :2, 3] - cs[idx, :2, 3].mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    Rb = (U @ Vt).T
    yaw = float(z["block"][3])
    ay = np.array([-math.sin(yaw), math.cos(yaw)])
    act = np.concatenate([cmd[1:], cmd[-1:]])
    gw = (act[:, :2] - st[:, 9:11]) @ Rb.T * 1e3
    return np.abs(gw[2:] @ ay)


def npz_list(spec):
    p = Path(spec)
    if p.is_dir():
        return sorted(p.glob("ep_*.npz"))
    return [Path(l.split()[0]) for l in p.read_text().split("\n") if l.strip()]


def across_share(paths):
    v = np.concatenate([across_mm(np.load(p)) for p in paths])
    return dict(episodes=len(paths), ticks=int(len(v)), share_gt2=float(np.mean(v > GAP_MM)))


def cook_knife(j, z):
    """World knife command positions [m] over the cook (hover, stroke, after): cmd_steps x the episode's knife-in-hand."""
    m = np.isin(z["step_phase"], COOK)
    return (z["cmd_steps"][m].astype(float) @ np.asarray(j["knife_in_eef"], float))[:, :3, 3]


def stroke_edge(z):
    return z["steps"][z["step_phase"] == "stroke"][:, 8:10].astype(float)


def hand_diff(za, zb):
    """Tick-by-tick hand-state and command differences over the common ticks: position [mm], orientation [deg]."""
    n = min(len(za["t"]), len(zb["t"]))
    sa, sb, ca, cb = za["state"][:n].astype(float), zb["state"][:n].astype(float), za["cmd"][:n], zb["cmd"][:n]
    hp = 1e3 * np.linalg.norm(sa[:, 9:12] - sb[:, 9:12], axis=1)
    ho = np.array([ang_deg(quat_R(a[12:16]), quat_R(b[12:16])) for a, b in zip(sa, sb)])
    cp = 1e3 * np.linalg.norm(ca[:, :3].astype(float) - cb[:, :3].astype(float), axis=1)
    co = np.array([ang_deg(pose9(a), pose9(b)) for a, b in zip(ca, cb)])
    f = lambda v: dict(median=round(float(np.median(v)), 4), max=round(float(np.max(v)), 4))
    return dict(common_ticks=int(n), hand_mm=f(hp), hand_deg=f(ho), cmd_mm=f(cp), cmd_deg=f(co))


def dart_zero(z):
    return all(k not in z.files or not np.any(z[k]) for k in ("dart_offset", "dart_offset_steps"))


def approach_report(z):
    """Report only (teammate's two notes, 2026-11-04): the largest knife force in the approach [N], and the largest
    step-to-step change of the clean command and of the command actually sent (clean + dart_offset_steps) [mm]. A
    second approach that started from the offset pose would show as a jump of up to the offset in the clean command."""
    a = z["step_phase"] == "approach"
    f = np.linalg.norm(z["steps"][a][:, 1:4].astype(float), axis=1)
    c = z["cmd_steps"][a][:, :3, 3].astype(float)
    sent = c.copy()
    if "dart_offset_steps" in z.files:
        sent[:, :2] += z["dart_offset_steps"][a].astype(float)
    step = lambda x: float(1e3 * np.max(np.linalg.norm(np.diff(x, axis=0), axis=1))) if len(x) > 1 else math.nan
    return dict(approach_max_force_n=round(float(np.max(f)), 4) if len(f) else None,
                approach_clean_cmd_max_step_mm=round(step(c), 4), approach_sent_cmd_max_step_mm=round(step(sent), 4))


def save_check(j, z, setup, seed, sigma_mm=10.0, tau_s=0.3, clip_mm=25.0):
    """The saved noise record of one sigma > 0 episode (the teammate's list, 2026-11-04: this save path first runs in
    the smoke). Structural items must all hold, else the recorder is wrong and nothing is generated; the hand-minus-plan
    residual is a report of whether the arm really moved by the recorded offset (tracking error only)."""
    out, ok = {}, True
    T, N = len(z["t"]), len(z["steps"])
    has = "dart_offset" in z.files and "dart_offset_steps" in z.files
    out["keys"] = bool(has)
    if not has:
        return dict(out, save_ok=False)
    o, os_ = z["dart_offset"].astype(float), z["dart_offset_steps"].astype(float)
    out["shapes_ok"] = bool(o.shape == (T, 2) and os_.shape == (N, 2))
    appr_s, appr_t = z["step_phase"] == "approach", z["tick_phase"] == "approach"
    out["steps_zero_outside_approach"] = bool(not np.any(os_[~appr_s]))
    out["ticks_zero_outside_approach"] = bool(not np.any(o[~appr_t]))
    out["steps_within_clip"] = bool(np.max(np.abs(os_)) <= 1e-3 * clip_mm + 1e-9)
    out["ticks_within_clip"] = bool(np.max(np.abs(o)) <= 1e-3 * clip_mm + 1e-9)
    last = np.where(appr_s)[0][-1]
    out["last_approach_step_zero"] = bool(not np.any(os_[last]))
    out["nonzero_steps"] = int(np.sum(np.any(os_ != 0, axis=1)))
    jt = np.abs(z["steps"][None, :, 0].astype(float) - z["t"][:, None].astype(float)).argmin(axis=1)
    out["tick_vs_step_max_mm"] = float(1e3 * np.max(np.abs(o - os_[jt])))
    d = j.get("dart") or {}
    out["info_dart"] = d
    out["info_ok"] = bool(abs(d.get("sigma_mm", -1) - sigma_mm) < 1e-9 and abs(d.get("tau_s", -1) - tau_s) < 1e-9
                          and abs(d.get("clip_mm", -1) - clip_mm) < 1e-9 and d.get("rng") == f"default_rng([{seed}, 0xDA27])")
    # 5b05fe3 writes the seed's value into the text (ab79a16 meant the letters "seed"; teammate 16:0x)
    args = setup.get("args", {})
    out["setup_args_dart"] = {k: args.get(k) for k in ("dart_sigma_mm", "dart_tau_s", "dart_clip_mm")}
    out["setup_ok"] = bool(args.get("dart_sigma_mm") == sigma_mm)
    # report: the hand really moved by the offset (world xy), at approach ticks, base yaw fitted as in across_mm
    cmd, cs, st = z["cmd"].astype(float), z["cmd_steps"].astype(float), z["state"].astype(float)
    P, Q = cmd[:, :2] - cmd[:, :2].mean(0), cs[jt, :2, 3] - cs[jt, :2, 3].mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    Rb = (U @ Vt).T
    moved = (st[:, 9:11] - cmd[:, :2]) @ Rb.T  # hand minus the clean command at the same tick, world xy [m]
    res = 1e3 * np.linalg.norm(moved[appr_t] - o[appr_t], axis=1)
    out["hand_minus_plan_vs_offset_mm"] = dict(median=round(float(np.median(res)), 3), max=round(float(np.max(res)), 3))
    out["save_ok"] = bool(out["shapes_ok"] and out["steps_zero_outside_approach"] and out["ticks_zero_outside_approach"]
                          and out["steps_within_clip"] and out["ticks_within_clip"] and out["last_approach_step_zero"]
                          and out["tick_vs_step_max_mm"] < 1e-6 and out["info_ok"] and out["setup_ok"])
    return out


def write(name, out):  # CHECK_OUT: another folder for dry runs, so they never look like the real checks
    o = Path(os.environ.get("CHECK_OUT", str(D / "logs")))
    o.mkdir(exist_ok=True)
    (o / f"check_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_across(args):
    out = {}
    for a in args:
        name, spec = a.split("=", 1)
        out[name] = across_share(npz_list(spec))
    write("across", out)


def cmd_t1(a_dir):
    out, stop = {}, []
    for s in SEEDS:
        ja, za = load(a_dir, s)
        jo, zo = load(OLD, s)
        blk = float(np.max(np.abs(za["block"].astype(float) - zo["block"].astype(float))))
        r = dict(draw_same=ja["draw"] == jo["draw"], block_max_diff=blk, ticks=[int(len(za["t"])), int(len(zo["t"]))],
                 **hand_diff(za, zo))
        if not r["draw_same"] or blk > SAME_TOL:
            stop.append(s)
        out[str(s)] = r
    out["stop"] = bool(stop)
    out["stop_seeds"] = stop
    write("t1", out)


def twin(a_dir, b_dir):
    per, worst = {}, 0.0
    for s in SEEDS:
        ja, za = load(a_dir, s)
        jb, zb = load(b_dir, s)
        ka, kb = cook_knife(ja, za), cook_knife(jb, zb)
        d = float(1e3 * np.max(np.linalg.norm(ka - kb, axis=1))) if len(ka) == len(kb) > 0 else math.inf
        worst = max(worst, d)
        Ga, Gb = np.asarray(ja["knife_in_eef"], float), np.asarray(jb["knife_in_eef"], float)
        # the regrasp's grip, A against B: report only (is the A-old grip difference the procedure or the rerun spread?)
        grip = dict(grip_rot_deg=round(ang_deg(Ga[:3, :3], Gb[:3, :3]), 4),
                    grip_pos_mm=round(float(1e3 * np.linalg.norm(Ga[:3, 3] - Gb[:3, 3])), 4))
        per[str(s)] = dict(draw_same=ja["draw"] == jb["draw"], cook_steps=[len(ka), len(kb)], cook_knife_max_mm=d,
                           b_dart_zero=dart_zero(zb), **grip, **hand_diff(za, zb))
    return per, worst


def cmd_t0(a_dir, b_dir, c_dir=None):
    per, worst = twin(a_dir, b_dir)
    ok_draw = all(v["draw_same"] for v in per.values())
    ok_zero = all(v["b_dart_zero"] for v in per.values())
    out = dict(per_seed=per, cook_knife_max_mm=worst, draw_same=ok_draw, b_dart_zero=ok_zero,
               cook_within_tol=worst <= CMD_TOL_MM)
    if worst > CMD_TOL_MM and c_dir is not None:  # the simulator, or the patch? (plan: C-A >= half of B-A -> simulator)
        _, worst_c = twin(a_dir, c_dir)
        out["c_minus_a_max_mm"] = worst_c
        out["simulator_spread"] = worst_c >= 0.5 * worst
    out["pass"] = bool(ok_draw and ok_zero and (out["cook_within_tol"] or out.get("simulator_spread", False)))
    write("t0", out)


def cmd_smoke(a_dir, b_dir, s_dir):
    per, ok = {}, dict(draw=True, cook=True, offsets=True)
    ea, eb = [], []
    for s in SEEDS:
        ja, za = load(a_dir, s)
        jb, zb = load(b_dir, s)
        js, zs = load(s_dir, s)
        ka, ks = cook_knife(ja, za), cook_knife(js, zs)
        d = float(1e3 * np.max(np.linalg.norm(ka - ks, axis=1))) if len(ka) == len(ks) > 0 else math.inf
        off = zs["dart_offset"].astype(float) if "dart_offset" in zs.files else None
        tp = zs["tick_phase"]
        offs_ok = off is not None and np.any(off) and not np.any(off[tp != "approach"]) and np.max(np.abs(off)) <= CLIP_M + 1e-9
        a_e, b_e, s_e = stroke_edge(za), stroke_edge(zb), stroke_edge(zs)
        n_ab, n_as = min(len(a_e), len(b_e)), min(len(a_e), len(s_e))
        ea.append(1e3 * np.linalg.norm(s_e[:n_as] - a_e[:n_as], axis=1))
        eb.append(1e3 * np.linalg.norm(b_e[:n_ab] - a_e[:n_ab], axis=1))
        appr = zs["step_phase"] == "approach"
        per[str(s)] = dict(draw_same=js["draw"] == ja["draw"], cook_knife_max_mm=d, offsets_ok=bool(offs_ok),
                           offset_max_mm=None if off is None else round(float(1e3 * np.max(np.abs(off))), 3),
                           offset_ticks_nonzero=None if off is None else int(np.sum(np.any(off != 0, axis=1))),
                           stroke_edge_s_minus_a_median_mm=round(float(np.median(ea[-1])), 4),
                           stroke_edge_b_minus_a_median_mm=round(float(np.median(eb[-1])), 4),
                           approach_track_err_max_mm=round(float(np.nanmax(zs["steps"][appr, 5])), 3),
                           hand_drift_deg=js["outcome"].get("hand_drift_deg"),
                           report_S=approach_report(zs), report_A=approach_report(za),
                           save=save_check(js, zs, json.loads((Path(s_dir) / "setup.json").read_text()), s))
        ok["draw"] &= per[str(s)]["draw_same"]
        ok["cook"] &= d <= CMD_TOL_MM
        ok["offsets"] &= bool(offs_ok)
    sel = Path(os.environ.get("CHECK_OUT", str(D / "logs"))) / "smoke_select"
    env = dict(os.environ, IGNORE_DIG="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([SF, str(WT / "scripts/cutting/policy/select_demos.py"), "--runs", str(s_dir), "--out", str(sel)],
                   env=env, check=True)
    idx = json.loads((sel / "demos_index.json").read_text())
    accepted = sum(e["accepted"] for e in idx)
    sa, sb = float(np.median(np.concatenate(ea))), float(np.median(np.concatenate(eb)))
    out = dict(per_seed=per, draw_same=ok["draw"], cook_within_tol=ok["cook"], offsets_ok=ok["offsets"],
               accepted=accepted, rejected_why={str(e["seed"]): e["why"] for e in idx if not e["accepted"]},
               stroke_edge_s_minus_a_median_mm=sa, stroke_edge_b_minus_a_median_mm=sb,
               stroke_edge_ok=sa <= sb + EDGE_MARGIN_MM)
    out["pass"] = bool(ok["draw"] and ok["cook"] and ok["offsets"] and accepted >= MIN_SMOKE_OK and out["stroke_edge_ok"])
    # not a plan criterion: a wrong saved record is a recorder bug, and nothing is generated until it is fixed
    out["save_ok"] = bool(all(v["save"]["save_ok"] for v in per.values()))
    write("smoke", out)


def cmd_data(acc_list, ds_root, a_dir, b_dir):
    info = json.loads((Path(ds_root) / "tofu_image/meta/info.json").read_text())
    p2 = across_share(npz_list(P2_LIST))
    new = across_share(npz_list(acc_list))
    s0 = across_share(sorted(Path(a_dir).glob("ep_*.npz")) + sorted(Path(b_dir).glob("ep_*.npz")))
    out = dict(episodes=info["total_episodes"], frames=info["total_frames"], episodes_ok=info["total_episodes"] >= MIN_EPISODES,
               across_p2=p2, across_new=new, across_sigma0=s0,
               across_ok=new["share_gt2"] >= ACROSS_FACTOR * p2["share_gt2"],
               sigma0_within_band=abs(s0["share_gt2"] - p2["share_gt2"]) <= SIGMA0_BAND)
    out["pass"] = bool(out["episodes_ok"] and out["across_ok"])
    write("data", out)


def cmd_grips(new_dirs):
    """Report only (STATE.md, criteria fixed before the run): old knife-in-hand = inv(old cmd_steps) x new cmd_steps x new
    knife_in_eef over the cook, for every old P2 demo; the first episodes of the four old processes against their own
    setup.json grasp. "네 개 모두 복원" only if (1) the recovery's spread over the cook is < 0.001 mm for the four, and
    (2)-(3) each of the four is within 0.01 mm and 0.01 deg of its folder's setup grasp."""
    old_dirs = {s: R / "runs_lidar" / f"gen_{'abcd'[s // 45]}" for s in range(180)}
    new_of = {}
    for d in new_dirs:
        for j in Path(d).glob("ep_*.json"):
            new_of[int(j.stem[3:])] = Path(d)
    per, worst_spread = {}, 0.0
    for s in range(180):
        if s not in new_of:
            continue
        jn, zn = load(new_of[s], s)
        jo, zo = load(old_dirs[s], s)
        mn, mo = np.isin(zn["step_phase"], COOK), np.isin(zo["step_phase"], COOK)
        En, Eo = zn["cmd_steps"][mn].astype(float), zo["cmd_steps"][mo].astype(float)
        if len(En) != len(Eo) or len(En) == 0:
            per[str(s)] = dict(cook_steps=[int(len(En)), int(len(Eo))], recovered=False)
            continue
        Gn = np.asarray(jn["knife_in_eef"], float)
        Go = np.linalg.inv(Eo) @ (En @ Gn)  # one recovered knife-in-hand per cook step
        Gm = Go[len(Go) // 2]
        spread = float(1e3 * max(np.linalg.norm(g[:3, 3] - Gm[:3, 3]) for g in Go))
        spread_deg = max(ang_deg(g[:3, :3], Gm[:3, :3]) for g in Go)
        worst_spread = max(worst_spread, spread)
        r = dict(cook_steps=int(len(En)), spread_mm=round(spread, 6), spread_deg=round(spread_deg, 7),
                 old_vs_new_pos_mm=round(float(1e3 * np.linalg.norm(Gm[:3, 3] - Gn[:3, 3])), 4),
                 old_vs_new_rot_deg=round(ang_deg(Gm[:3, :3], Gn[:3, :3]), 4))
        if s in (0, 45, 90, 135):
            Gs = np.asarray(json.loads((old_dirs[s] / "setup.json").read_text())["grasp"]["knife_in_eef"], float)
            r.update(vs_setup_pos_mm=round(float(1e3 * np.linalg.norm(Gm[:3, 3] - Gs[:3, 3])), 4),
                     vs_setup_rot_deg=round(ang_deg(Gm[:3, :3], Gs[:3, :3]), 4))
        per[str(s)] = r
    four = [per.get(str(s), {}) for s in (0, 45, 90, 135)]
    ok = all(f.get("spread_mm", math.inf) < 0.001 and f.get("vs_setup_pos_mm", math.inf) <= 0.01
             and f.get("vs_setup_rot_deg", math.inf) <= 0.01 for f in four)
    rest = [v for k, v in per.items() if int(k) not in (0, 45, 90, 135) and "old_vs_new_pos_mm" in v]
    out = dict(per_seed=per, recovered=len([v for v in per.values() if "spread_mm" in v]), worst_spread_mm=worst_spread,
               four_first_episodes=dict(zip(("0", "45", "90", "135"), four)), all_four_recovered=ok,
               sentence="네 개 모두 복원" if ok else "시드 0은 복원, 나머지 셋은 자세 분리로 확인",
               other_176_old_vs_new_pos_mm=dict(median=float(np.median([v["old_vs_new_pos_mm"] for v in rest])) if rest else None,
                                                max=float(np.max([v["old_vs_new_pos_mm"] for v in rest])) if rest else None),
               other_176_old_vs_new_rot_deg=dict(median=float(np.median([v["old_vs_new_rot_deg"] for v in rest])) if rest else None,
                                                 max=float(np.max([v["old_vs_new_rot_deg"] for v in rest])) if rest else None))
    write("grips", out)


if __name__ == "__main__":
    c, rest = sys.argv[1], sys.argv[2:]
    {"across": lambda: cmd_across(rest), "t1": lambda: cmd_t1(*rest), "t0": lambda: cmd_t0(*rest),
     "smoke": lambda: cmd_smoke(*rest), "data": lambda: cmd_data(*rest), "grips": lambda: cmd_grips(rest)}[c]()
