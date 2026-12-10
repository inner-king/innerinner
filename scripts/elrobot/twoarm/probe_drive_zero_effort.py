# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe: the drive at zero effort, under a partial feedforward, a target scan, an effort alone, gravity off, and the gains and max
efforts (coder 2, 2026-11-14). Written for the code lead's review; run only after the GO.

Configuration A: the left arm alone in the bare scene, as probe_drive_target_route.py, whose build, teleport, feedforward, drive
readers and contact reader this file imports, so the scene and the drive are that probe's. Every row starts from a teleport to
the zero pose with zero targets, zero velocities and zero efforts on all nine DOFs, so no effort from an earlier row stays in PhysX.

Groups (run_probe_zero_effort.sh, one gpu_run.sh job each): p1 = partial, scan; p2 = eonly; p3 = gravity (it switches gravity off,
so it runs last in its process); p4 = gains (then the max-force checks). Every process first runs the read-only block (1), which
also dumps every collision prim of the stage with its approximation and flags (the code lead, 2026-11-14), and a fresh R_pd (5),
so each process has its own sag reference.

  readonly  (1) the view's gains, max efforts, limits, targets, velocities and efforts; the joint limits from the joint API; the
            gravity feedforward at the zero pose; every collision prim (path, type, approximation, collision and rigid body flags)
            (no physics step)
  R_pd      (5) zero efforts, zero targets, gravity as built
  partial   (2) efforts f g on joints 2 to 4 and g on the others (g: the runner's feedforward, recomputed every step), zero targets
  scan      (7) zero efforts; joint 3's target -3 .. +8 deg, the others zero
  eonly     (6) an external E on one joint and nothing else (no feedforward), zero targets; joints 1 to 4, E from -3 to +3 N·m
  gravity   (3) gravity off on every link; efforts -s g0 with s = 0 (the control), 0.25, 0.5, 1.0, 1.5; g0 is the gravity-on
            feedforward at the zero pose
  gains     (4) kp, kd and the max force one at a time (read back before each row), then R_pd; the as-built values are restored;
            then the first-step check (joint 1, target 0.5 rad, max force 0.5 / 1.0 / 2.94 N·m) and the change in mid-motion
            (2.94 -> 0.5 N·m before physics step 11): the first step whose acceleration shows the new force

Every row records the 7 final joint positions (deg), the last physics step's joint velocities (deg/s), whether the arm is at rest
(pdr's rule), the target read back, the contacts of the last physics step with a normal force above zero (link, partner body,
normal and total force), and the raw contact entries (zero-force ones too). A stop with no contact shows as an empty list.

Usage:
  probe_drive_zero_effort.py run --items partial,scan --out DIR/NAME.json   (one GPU job, under gpu_run.sh)
  probe_drive_zero_effort.py analyse DIR                                    (CPU: the tables of the JSON files in DIR)
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_model  # noqa: E402  (kp, kd, the stall limit)
import probe_drive_target_route as pdr  # noqa: E402  (the scene, the drive and the readers, as that probe)

WORKTREE = Path(__file__).resolve().parents[3]
ARM = pdr.ARM
JAWS = pdr.JAWS
ZERO7 = np.zeros(7)
KP = effort_model.ARM_KP_NM_PER_RAD
KD = effort_model.ARM_KD_NM_S_PER_RAD
LIMIT = effort_model.TORQUE_LIMIT_NM
ITEMS = ["partial", "scan", "eonly", "gravity", "gains"]
PARTIAL_F = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.25, 1.5]
PARTIAL_JOINTS = (1, 2, 3)  # joints 2 to 4, as indices into ARM
SCAN_J3_DEG = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
EONLY_JOINTS = ["rev_motor_01", "rev_motor_02", "rev_motor_03", "rev_motor_04"]
EONLY_E = [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
GRAVITY_S = [0.0, 0.25, 0.5, 1.0, 1.5]
GAIN_ROWS = [  # label, kp, kd, max force: one factor at a time from the as-built values
    ("asbuilt", KP, KD, LIMIT), ("kp40", 40.0, KD, LIMIT), ("kp160", 160.0, KD, LIMIT), ("kp320", 320.0, KD, LIMIT),
    ("kd1", KP, 1.0, LIMIT), ("kd20", KP, 20.0, LIMIT), ("max6", KP, KD, 6.0), ("max20", KP, KD, 20.0),
]
FIRST_STEP_MAX = [0.5, 1.0, LIMIT]
CHANGE_AT, CHANGE_STEPS, CHANGE_TO = 11, 20, 0.5
KEYWORDS = ("gain", "effort", "limit", "stiff", "damp", "gravit", "force", "velocit")
VIEW_READS = ["get_gains", "get_max_efforts", "get_max_velocities", "get_joint_limits", "get_friction_coefficients",
              "get_joint_position_targets", "get_joint_velocity_targets", "get_joint_positions", "get_joint_velocities",
              "get_applied_joint_efforts", "get_measured_joint_efforts", "get_generalized_gravity_forces"]
NOTES = {
    "partial": "efforts f*g on joints 2-4 (ARM[1:4]) and g on joints 1, 5, 6, 7; g = the runner's feedforward, recomputed every "
               "step; targets zero",
    "scan": "efforts zero; joint 3 target as listed (deg), the others zero; q3_minus_target_deg = q3 - target",
    "eonly": "efforts E (N·m) on one joint only, no feedforward; targets zero; at_joint_limit compares the joint with its limits "
             "from readonly",
    "gravity": "gravity disabled on every link before the rows; efforts -s*g0 on the seven arm joints; g0 = the gravity-on "
               "feedforward at the zero pose; s = 0 is the control",
    "gains": "kp (N·m/rad), kd (N·m·s/rad), max force (N·m) set on the seven arm joints and read back before each row; the as-built "
             "values are restored after the block",
    "max_effort_first_step": "joint 1 only: max force e, target 0.5 rad, zero efforts; q1 after steps 1-5. The first-step "
                             "displacement is proportional to e if the clamp applies from the first step",
    "max_effort_change": "joint 1: max force 2.94 until physics step 10; set to 0.5 before physics step 11, 20 steps in all; "
                         "accel_k = (v_k - v_(k-1)) / dt with v_0 = 0; first_step_below_half_median = the first k >= 11 whose "
                         "acceleration is below half the median of the accelerations of steps 2-10",
}


def deg(v):
    return [round(float(np.degrees(x)), 4) for x in np.asarray(v, dtype=float).ravel()]


def part_vec(p):
    """A view reading as a numpy array, with the batch dimension dropped."""
    arr = p.detach().cpu().numpy() if hasattr(p, "detach") else np.asarray(p)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def view_parts(a, method):
    out = getattr(a["robot"]._articulation_view, method)()
    return list(out) if isinstance(out, (tuple, list)) else [out]


def dof_values(a, arr):
    return {n: np.round(np.atleast_1d(arr[a["dof"][n]]), 7).tolist() for n in ARM + JAWS}


def gains_readback(a):
    kps, kds = [part_vec(p) for p in view_parts(a, "get_gains")][:2]
    maxf = part_vec(view_parts(a, "get_max_efforts")[0])
    return {"kp": [round(float(kps[a["dof"][n]]), 6) for n in ARM], "kd": [round(float(kds[a["dof"][n]]), 6) for n in ARM],
            "max": [round(float(maxf[a["dof"][n]]), 6) for n in ARM]}


def fresh(a, th):
    """Teleport to the zero pose with zero velocities and zero efforts on all nine DOFs."""
    pdr.teleport(a, th)
    a["robot"].set_joint_efforts(th.zeros((1, 9), dtype=th.float), indices=a["idx9"])


def drive(a, th, tgt7, eff7):
    """One physics step's commands: the arm targets (rad), the arm efforts (N·m), and the jaws at their targets with zero effort."""
    a["robot"].set_joint_positions(th.tensor([[*tgt7, *pdr.jaw_targets(a["gear"])]], dtype=th.float), indices=a["idx9"], drive=True)
    a["robot"].set_joint_efforts(th.tensor([[*eff7, 0.0, 0.0]], dtype=th.float), indices=a["idx9"])


def set_max(a, th, names, values):
    idx = th.tensor([a["dof"][n] for n in names], dtype=th.long)
    a["robot"]._articulation_view.set_max_efforts(th.tensor([list(values)], dtype=th.float), joint_indices=idx)


def set_gains(a, th, kp, kd, maxf):
    """kp, kd and the max force on the arm's seven joints: each a scalar or a list of seven."""
    kp, kd, maxf = (np.broadcast_to(np.asarray(v, dtype=float), (7,)).tolist() for v in (kp, kd, maxf))
    idx = a["idx9"][:7]
    view = a["robot"]._articulation_view
    view.set_gains(kps=th.tensor([kp], dtype=th.float), kds=th.tensor([kd], dtype=th.float), joint_indices=idx)
    view.set_max_efforts(th.tensor([maxf], dtype=th.float), joint_indices=idx)


def set_gravity(a, on):
    for link in a["robot"].links.values():
        fn = getattr(link, "enable_gravity" if on else "disable_gravity", None)
        if fn is not None:
            fn()


def _authored(attr):
    return attr.Get() if attr is not None and attr.IsValid() else None


def collision_inventory(stage):
    """Every prim of the stage with a collision API: its path, type, approximation and the flags that decide whether it collides,
    and the rigid body above it with its enabled and kinematic flags (the USD attributes, as authored)."""
    import omnigibson.lazy as lazy
    pxr = lazy.pxr
    rows = []
    for prim in stage.Traverse():
        try:
            if not prim.HasAPI(pxr.UsdPhysics.CollisionAPI):
                continue
            col = pxr.UsdPhysics.CollisionAPI(prim)
            approx = prim.GetAttribute("physics:approximation")
            body = prim.GetParent()
            while body is not None and not body.IsPseudoRoot() and not body.HasAPI(pxr.UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            has_body = body is not None and not body.IsPseudoRoot() and body.HasAPI(pxr.UsdPhysics.RigidBodyAPI)
            rb = pxr.UsdPhysics.RigidBodyAPI(body) if has_body else None
            rows.append({
                "path": str(prim.GetPath()), "type": str(prim.GetTypeName()), "active": bool(prim.IsActive()),
                "collision_enabled": _authored(col.GetCollisionEnabledAttr()),
                "approximation": _authored(approx),
                "rigid_body": str(body.GetPath()) if rb is not None else None,
                "rigid_body_enabled": _authored(rb.GetRigidBodyEnabledAttr()) if rb is not None else None,
                "kinematic_enabled": _authored(rb.GetKinematicEnabledAttr()) if rb is not None else None,
            })
        except Exception as e:  # noqa: BLE001 - recorded, not raised
            rows.append({"path": str(prim.GetPath()), "error": f"{type(e).__name__}: {str(e)[:160]}"})
    return rows


def readonly(og, th, a, dt):
    r = a["robot"]
    fresh(a, th)
    ro = {"physics_dt_s": dt, "control_enabled": bool(r.control_enabled),
          "joint_limits_rad": {n: [float(r.joints[n].lower_limit), float(r.joints[n].upper_limit)] for n in ARM + JAWS},
          "view_methods": sorted(m for m in dir(r._articulation_view) if m.startswith(("get_", "set_"))
                                 and any(k in m for k in KEYWORDS)),
          "views": {}, "collision_prims": collision_inventory(og.sim.stage)}
    for method in VIEW_READS:
        try:
            ro["views"][method] = [dof_values(a, part_vec(p)) for p in view_parts(a, method)]
        except Exception as e:  # noqa: BLE001 - recorded, not raised
            ro["views"][method] = f"unavailable: {type(e).__name__}: {str(e)[:160]}"
    try:
        ro["as_built"] = {**gains_readback(a), "source": "view"}
    except Exception as e:  # noqa: BLE001
        ro["as_built"] = {"kp": [KP] * 7, "kd": [KD] * 7, "max": [LIMIT] * 7,
                          "source": f"constants: {type(e).__name__}: {str(e)[:120]}"}
    ro["g0_N_m"] = [round(float(v), 6) for v in pdr.feedforward(a)]
    ro["targets_at_zero_pose_rad"] = pdr.read_targets(a)
    return ro


def until_rest(og, th, a, dt, command):
    """Physics steps with command(a) before each, until the arm rests (pdr's rule) or MAX_STEPS. Returns the steps, the rest flag,
    the final positions and the last step's joint velocities."""
    prev = pdr.positions(a)
    speeds, steps, before = [], 0, prev
    while True:
        command(a)
        og.sim.step_physics()
        steps += 1
        cur = pdr.positions(a)
        before, prev = prev, cur
        speeds.append(np.abs(cur - before) / dt)
        at_rest = bool(np.max(speeds[-pdr.REST_WINDOW:]) < pdr.REST_SPEED_RAD_S)
        if (steps >= pdr.MIN_STEPS and at_rest) or steps >= pdr.MAX_STEPS:
            break
    return {"steps": steps, "at_rest": at_rest, "q": cur, "v_last": (cur - before) / dt}


def row(og, th, a, dt, label, command, **extra):
    """One variant: a fresh start, the command before every step until rest, and the record."""
    fresh(a, th)
    res = until_rest(og, th, a, dt, command)
    raw = pdr.contacts(a["robot"].links, dt)
    forced = [c for c in raw if "error" in c or c.get("normal_N", 0.0) > 1e-6]
    v = res["v_last"]
    return {"label": label, **extra, "steps": res["steps"], "at_rest": res["at_rest"], "q_deg": deg(res["q"]),
            "v_last_deg_s": deg(v), "v_last_max_deg_s": round(float(np.degrees(np.abs(v).max())), 5),
            "target_readback_rad": pdr.read_targets(a), "contacts_at_end": forced, "contacts_raw_last_step": raw}


def first_step_check(og, th, a, dt, asb):
    """Joint 1 alone, target 0.5 rad, zero efforts: the displacement after the first five steps for each max force."""
    tgt = np.zeros(7)
    tgt[0] = 0.5
    out = []
    for e in FIRST_STEP_MAX:
        fresh(a, th)
        set_max(a, th, ["rev_motor_01"], [e])
        qs = []
        for _ in range(5):
            drive(a, th, tgt, ZERO7)
            og.sim.step_physics()
            qs.append(float(pdr.positions(a)[0]))
        set_max(a, th, ["rev_motor_01"], [asb["max"][0]])
        out.append({"max_N_m": e, "q1_rad_steps_1_to_5": [round(x, 9) for x in qs], "dq1_step1_rad": round(qs[0], 9)})
    return out


def change_check(og, th, a, dt, asb):
    """Joint 1 at 2.94 N·m, then 0.5 N·m set before physics step 11: the accelerations, and the first step below half their pre-change
    median."""
    tgt = np.zeros(7)
    tgt[0] = 0.5
    fresh(a, th)
    set_max(a, th, ["rev_motor_01"], [asb["max"][0]])
    qs = [float(pdr.positions(a)[0])]
    for k in range(1, CHANGE_STEPS + 1):
        if k == CHANGE_AT:
            set_max(a, th, ["rev_motor_01"], [CHANGE_TO])
        drive(a, th, tgt, ZERO7)
        og.sim.step_physics()
        qs.append(float(pdr.positions(a)[0]))
    set_max(a, th, ["rev_motor_01"], [asb["max"][0]])
    v = np.concatenate([[0.0], np.diff(np.array(qs)) / dt])  # v[k]: the joint 1 speed after step k (v[0] = 0 at the start)
    acc = np.diff(v) / dt  # acc[k - 1]: the acceleration during step k
    med = float(np.median(acc[1:CHANGE_AT - 1]))  # steps 2 .. CHANGE_AT - 1, before the change
    below = [k for k in range(CHANGE_AT, CHANGE_STEPS + 1) if acc[k - 1] < 0.5 * med]
    return {"set_before_physics_step": CHANGE_AT, "from_N_m": asb["max"][0], "to_N_m": CHANGE_TO,
            "q1_rad": [round(x, 9) for x in qs], "speed_rad_s": [round(float(x), 6) for x in v],
            "accel_rad_s2": [round(float(x), 4) for x in acc], "pre_change_median_accel_rad_s2": round(med, 4),
            "first_step_below_half_median": below[0] if below else None}


def run_process(og, th, a, dt, items):
    def zero_cmd(a_):
        drive(a_, th, ZERO7, ZERO7)

    def partial_cmd(f):
        def cmd(a_):
            eff = np.array(pdr.feedforward(a_), dtype=float)
            for k in PARTIAL_JOINTS:
                eff[k] *= f
            drive(a_, th, ZERO7, eff)
        return cmd

    def scan_cmd(deg_j3):
        tgt = np.zeros(7)
        tgt[2] = np.radians(deg_j3)

        def cmd(a_):
            drive(a_, th, tgt, ZERO7)
        return cmd

    def effort_cmd(eff):
        def cmd(a_):
            drive(a_, th, ZERO7, eff)
        return cmd

    ro = readonly(og, th, a, dt)
    asb = ro["as_built"]
    g0 = np.array(ro["g0_N_m"])
    rows = {"R_pd": row(og, th, a, dt, "R_pd", zero_cmd)}
    if "partial" in items:
        rows["partial"] = [row(og, th, a, dt, f"f={f}", partial_cmd(f), f=f) for f in PARTIAL_F]
    if "scan" in items:
        out = []
        for d in SCAN_J3_DEG:
            r = row(og, th, a, dt, f"j3 target {d} deg", scan_cmd(d), target_j3_deg=d)
            r["q3_minus_target_deg"] = round(r["q_deg"][2] - d, 4)
            out.append(r)
        rows["scan"] = out
    if "eonly" in items:
        out = []
        for jn in EONLY_JOINTS:
            k = ARM.index(jn)
            lo, hi = ro["joint_limits_rad"][jn]
            for E in EONLY_E:
                eff = np.zeros(7)
                eff[k] = E
                r = row(og, th, a, dt, f"{jn} E={E}", effort_cmd(eff), joint=jn, E_N_m=E,
                        E_over_kp_deg=round(float(np.degrees(E / KP)), 4))
                x = np.radians(r["q_deg"][k])
                r["at_joint_limit"] = bool(x <= lo + 1e-3 or x >= hi - 1e-3)
                out.append(r)
        rows["eonly"] = out
    if "gravity" in items:
        set_gravity(a, False)
        g_off = [round(float(v), 6) for v in pdr.feedforward(a)]
        out = []
        for s in GRAVITY_S:
            eff = -s * g0
            out.append(row(og, th, a, dt, f"s={s}", effort_cmd(eff), s=s, efforts_N_m=[round(float(v), 6) for v in eff]))
        rows["gravity"] = {"g_off_N_m": g_off, "rows": out}
    if "gains" in items:
        out = []
        for label, kp, kd, maxf in GAIN_ROWS:
            set_gains(a, th, kp, kd, maxf)
            out.append(row(og, th, a, dt, label, zero_cmd, kp_set=kp, kd_set=kd, max_set=maxf, readback=gains_readback(a)))
        set_gains(a, th, asb["kp"], asb["kd"], asb["max"])
        rows["gains"] = out
        rows["max_effort_first_step"] = first_step_check(og, th, a, dt, asb)
        rows["max_effort_change"] = change_check(og, th, a, dt, asb)
    return {"readonly": ro, "rows": rows}


def git_state():
    def git(*args):
        return subprocess.run(["git", "-C", str(WORKTREE), *args], capture_output=True, text=True, timeout=60).stdout
    try:
        dirty = [x for x in git("status", "--porcelain").splitlines() if x.strip()]
        return {"head": git("rev-parse", "HEAD").strip(), "dirty_lines": dirty}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:160]}"}


def run(out_path, items):
    import omnigibson as og
    import torch as th
    out = Path(out_path)
    setup = pdr.build(og, th, "A", out.parent)
    a = setup["arms"][0]
    dt = float(og.sim.get_physics_dt())
    body = run_process(og, th, a, dt, items)
    for p in body["readonly"]["collision_prims"]:  # the dump, on the console as well as in the json
        print("collision", p.get("path"), "approx", p.get("approximation"), "enabled", p.get("collision_enabled"),
              "rigid_body", p.get("rigid_body"), "rb_enabled", p.get("rigid_body_enabled"), "kinematic", p.get("kinematic_enabled"),
              p.get("error", ""), flush=True)
    body.update({"probe": "probe_drive_zero_effort", "config": "A", "arm": a["name"], "items": items, "git": git_state(),
                 "physics_dt_s": dt, "omnigibson_file": og.__file__, "kp_model": KP, "kd_model": KD, "limit_N_m": LIMIT,
                 "notes": NOTES, "pid": os.getpid()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, flush=True)
    og.shutdown()


def _row_line(r):
    q = " ".join(f"{x:9.3f}" for x in r["q_deg"])
    con = "; ".join(f"{c.get('link', '?')} <-> {c.get('body1', c.get('error', '?'))} {c.get('normal_N', '')} N"
                    for c in r.get("contacts_at_end", [])[:4]) or "none"
    return (f"  {r['label']:<24} q_deg {q} | vmax {r['v_last_max_deg_s']:10.4f} | steps {r['steps']:5d} "
            f"rest {int(bool(r['at_rest']))} | contacts {con}")


def analyse(d):
    for f in sorted(Path(d).glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        git = data.get("git", {})
        print(f"== {f.name}: items {data.get('items')} HEAD {str(git.get('head', '?'))[:9]} "
              f"dirty lines {len(git.get('dirty_lines', []))}")
        ro = data["readonly"]
        print("  as built:", ro.get("as_built"))
        print("  joint limits (rad):", {k: [round(x, 5) for x in v] for k, v in ro["joint_limits_rad"].items()})
        print(f"  collision prims: {len(ro.get('collision_prims', []))}")
        rows = data["rows"]
        print(_row_line(rows["R_pd"]))
        for r in rows.get("partial", []):
            print(_row_line(r))
        for r in rows.get("scan", []):
            print(_row_line(r), "| q3 - target", r["q3_minus_target_deg"])
        for r in rows.get("eonly", []):
            print(_row_line(r), "| at limit", r["at_joint_limit"])
        if "gravity" in rows:
            print("  gravity g_off (N·m):", rows["gravity"]["g_off_N_m"])
            for r in rows["gravity"]["rows"]:
                print(_row_line(r))
        for r in rows.get("gains", []):
            print(_row_line(r), "| readback", r.get("readback"))
        for r in rows.get("max_effort_first_step", []):
            print("  first step", r)
        if "max_effort_change" in rows:
            c = rows["max_effort_change"]
            print("  change: pre-median accel", c["pre_change_median_accel_rad_s2"], "first step below half", c["first_step_below_half_median"])
            print("  accel per step:", c["accel_rad_s2"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="zero-effort drive probe (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one process of items in the simulator (GPU)")
    r.add_argument("--items", default="", help="comma list of: " + ", ".join(ITEMS) + " (the read-only block and R_pd always run)")
    r.add_argument("--out", required=True)
    s = sub.add_parser("analyse", help="print the tables of the JSON files in a directory (CPU)")
    s.add_argument("dir")
    args = ap.parse_args(argv)
    if args.cmd == "analyse":
        analyse(args.dir)
        return 0
    items = [x.strip() for x in args.items.split(",") if x.strip()]
    unknown = [x for x in items if x not in ITEMS]
    if unknown:
        ap.error(f"unknown items: {unknown}")
    if "gravity" in items and "gains" in items:
        ap.error("gravity and gains are not run in one process: the gravity block leaves gravity off")
    items = [x for x in ITEMS if x in items]
    try:
        run(args.out, items)
        status = 0
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


if __name__ == "__main__":
    sys.exit(main())
