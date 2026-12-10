# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe p6: joint armature (the rotor inertia reflected through the gear), against the compliance question (coder 2, 2026-11-14;
the code lead's plan after p5 and the coordinator's rules for it). Configuration A: the left arm alone, the bare scene, self-collisions
on, physics 1/120 s.

Physical basis (ESTIMATES, not checked against a datasheet): the armature is the rotor inertia reflected through the gear,
I_joint = I_rotor × gear². I_rotor ~ 1e-7 kg·m² is the typical value for a 13-16 mm coreless motor (the code lead's estimate, about
three-fold uncertain); the gear ratio 1:345 is the Feetech STS3215 listing value (not read from the datasheet). The product is
0.012 kg·m². The URDF speed limit 4.71 rad/s (45 rpm) and the stall torque 2.94 N·m are consistent with that servo's listing.
The jaws get zero armature: the same 0.012 on a mimic prismatic jaw would be ~90 kg of equivalent mass (0.012 / 0.0115²). The
stall limit is at the output shaft, so the rotor inertia torque is physical here and is not in the modelled torque record (json).

Per setting (armature kg·m² on each of the seven arm joints, position iterations; velocity iterations 1), in the simulator:
  a) the compliance matrix at the zero pose: efforts g (the feedforward at the zero pose) hold the pose; joints 1-4 loaded one at a time
     by ±0.3 and ±0.6 N·m; C[i, j] = displacement of joint i per N·m on joint j (the slope through zero)
  b) the zero-effort R_pd sag of joints 1-7 at kd 1, 5 and 20 (kp 80), and the self-contacts at each rest (pairs of the robot's links)
  d) the wall time per physics step (600 steps, no rendering)
  e) the transient: from the zero-pose hold, the joint-3 target steps to +0.1 rad; the trajectory over 1.5 s; 'regrav' recomputes g
     every physics step (as the runner does), 'fixed' uses g from the zero pose; rise (10-90 %), overshoot (% of the step), settling (2 %)
Pass (zero pose): (1) off-diagonal ratio ≤ 0.1; (2) the joint-3 sag changes ≤ 10 % between kd 5 and kd 1 or kd 20; (3) every diagonal
stiffness 1/C_ii in 74-85 N·m/rad; (4) the joint-3 sag at kd 5 ≤ 0.7 deg. Pass (two postures): the press pose, the same (1) and (3),
for both variants. The cylinder episode regression is not in this probe (it needs the runner; the code lead's item after p6).
Selection (the coordinator's rule): among the pass-both settings, at the lowest position count that passes, the armature closest to the
estimate 0.012 kg·m² (in log scale); if it is more than three times away (below 0.004 or above 0.036), it is flagged as a numerical choice.

Also recorded: the self-collision switch read back (the USD attribute physxArticulation:enabledSelfCollisions and the object's own
attribute, if any); the solver counts and armature read back after writing; the sag change against the baseline (armature 0, position
32), so the table says whether PhysX took the write; each Kz with its own armature and position count.

Usage:
  probe_drive_armature.py run --out DIR/armature.json [--layout PATH]     (one GPU job, under gpu_run.sh)
  probe_drive_armature.py table DIR/armature.json                           (CPU: the one-line table)
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_drive_solver as ps  # noqa: E402  (the scene, the solver, the criteria and the readers of p5)

ARMATURE = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]  # kg·m² per arm joint
POS = [32, 128, 255]  # position iterations; the velocity iterations stay at 1 (p5: no effect)
VEL = 1
ESTIMATE = {
    "armature_kg_m2": 0.012,
    "rotor_kg_m2": 1e-7,
    "gear_ratio": 345,
    "status": ("ESTIMATE, NOT CHECKED: rotor inertia 1e-7 kg·m² is a typical value for a 13-16 mm coreless motor (the code lead's "
               "estimate, about three-fold uncertain); gear 1:345 is the Feetech STS3215 listing value, not read from the datasheet"),
    "jaws": "zero: the same value on a mimic prismatic jaw would be ~90 kg of equivalent mass (0.012 / 0.0115²)",
    "torque_record_note": "the stall limit is at the output shaft; the rotor inertia torque acts in the physics and is not in the "
                          "modelled torque record (effort_model), which is PD + feedforward only",
    "selection_flag_factor": 3.0,
}
STEP_RAD = 0.1
STEP_S = 1.5
TAIL_S = 0.2
TRACE_EVERY = 6  # physics steps between the trace samples kept in the json


def set_armature(arm, th, value):
    arm["robot"]._articulation_view.set_armatures(th.tensor([[float(value)] * 7], dtype=th.float), joint_indices=arm["idx9"][:7])


def read_armature(arm, th):
    try:
        v = arm["robot"]._articulation_view.get_armatures(joint_indices=arm["idx9"][:7])
        v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        return [round(float(x), 9) for x in np.asarray(v, dtype=float).reshape(-1)[:7]]
    except Exception as e:  # noqa: BLE001 - recorded, not raised
        return f"unavailable: {type(e).__name__}: {str(e)[:120]}"


def read_self_flags(arm):
    """The self-collision switch as the USD and as the object carry it: read back, so 'no self-contact' can be told from 'the switch
    does not reach PhysX'."""
    out = {}
    root = getattr(arm["robot"], "articulation_root_path", None)
    try:
        import omnigibson.lazy as lazy
        v = lazy.isaacsim.core.utils.prims.get_prim_property(root, "physxArticulation:enabledSelfCollisions")
        out["usd_physxArticulation_enabledSelfCollisions"] = None if v is None else bool(v)
    except Exception as e:  # noqa: BLE001
        out["usd_physxArticulation_enabledSelfCollisions"] = f"unavailable: {type(e).__name__}: {str(e)[:120]}"
    out["object_self_collisions_attr"] = repr(getattr(arm["robot"], "self_collisions", "absent"))[:120]
    return out


def self_contacts(arm, dt):
    """The robot's own link pairs in contact in the last physics step (normal force above zero), from the contact reports."""
    raw = ps.pdr.contacts(arm["robot"].links, dt)
    pairs = []
    for c in raw:
        if "error" in c or c.get("normal_N", 0.0) <= 1e-6:
            continue
        partner = str(c.get("body1", ""))
        if "elrobot" in partner or "left_arm" in partner:
            pairs.append([c.get("link"), partner, c.get("normal_N")])
    return len(pairs), pairs[:6]


def hold_cmd_regrav(th, q_hold, ext7):
    """The hold with the feedforward recomputed at every physics step (the runner's way)."""
    def cmd(arm):
        ps.pdz.drive(arm, th, q_hold, np.array(ps.pdr.feedforward(arm), dtype=float) + ext7)
    return cmd


def compliance_flex(og, th, arm, dt, q_hold, joints, regrav):
    """ps.compliance with the feedforward either held from q_hold or recomputed every step."""
    q_hold = np.asarray(q_hold, dtype=float)
    ps.teleport_to(arm, th, q_hold)
    g_hold = np.array(ps.pdr.feedforward(arm), dtype=float)
    cols, rows = [], []
    for j in joints:
        disp, loads = [], []
        for load in ps.LOADS:
            ext = np.zeros(7)
            ext[j] = load
            ps.teleport_to(arm, th, q_hold)
            cmd = hold_cmd_regrav(th, q_hold, ext) if regrav else ps.hold_cmd(th, q_hold, g_hold, ext)
            res = ps.settle_rest(og, arm, dt, cmd)
            d = res["q"] - q_hold
            disp.append(d[list(joints)])
            loads.append(load)
            rows.append({"joint": ps.ARM[j], "E_N_m": load, "regrav": regrav, "steps": res["steps"], "at_rest": res["at_rest"],
                         "q_deg": ps.pdz.deg(res["q"]), "dq_deg": ps.pdz.deg(d)})
        D = np.array(disp)
        E = np.array(loads)
        cols.append((D * E[:, None]).sum(axis=0) / float((E ** 2).sum()))
    return np.array(cols).T, rows


def transient_metrics(q3, dt, step):
    """The rise (10-90 % of the final value, s), the overshoot (% of the step) and the settling time (within 2 % of the step, s)."""
    q = np.asarray(q3, dtype=float)
    tail = max(1, int(round(TAIL_S / dt)))
    final = float(np.mean(q[-tail:]))
    t = (np.arange(len(q)) + 1) * dt

    def first_at(frac):
        idx = np.nonzero(q >= frac * final)[0] if final != 0.0 else np.array([], dtype=int)
        return float(t[idx[0]]) if len(idx) else None

    t10, t90 = first_at(0.1), first_at(0.9)
    outside = np.nonzero(np.abs(q - final) > 0.02 * step)[0]
    settle = float(t[outside[-1]] + dt) if len(outside) else 0.0
    return {"final_rad": round(final, 6), "rise_s": None if (t10 is None or t90 is None) else round(t90 - t10, 4),
            "overshoot_pct": round(max(0.0, (float(q.max()) - final) / final * 100.0), 3) if final != 0.0 else None,
            "settle_s": round(settle, 4), "settled_within_duration": bool(len(outside) == 0 or outside[-1] < len(q) - 1),
            "trace_deg_every_6_steps": [round(float(np.degrees(x)), 4) for x in q[::TRACE_EVERY]]}


def step_response(og, th, arm, dt, regrav):
    """From the zero-pose hold: the joint-3 target steps to STEP_RAD; the efforts are g (regrav: every step; fixed: from the zero pose)."""
    ps.teleport_to(arm, th, ps.ZERO7)
    g0 = np.array(ps.pdr.feedforward(arm), dtype=float)
    tgt = np.zeros(7)
    tgt[2] = STEP_RAD
    n = int(round(STEP_S / dt))
    q3 = []
    for _ in range(n):
        g = np.array(ps.pdr.feedforward(arm), dtype=float) if regrav else g0
        ps.pdz.drive(arm, th, tgt, g)
        og.sim.step_physics()
        q3.append(float(ps.pdr.positions(arm)[2]))
    return transient_metrics(q3, dt, STEP_RAD)


def press_measure(og, th, arm, dt, press_q, armature, pos):
    """The press pose, both variants: the 7×7 matrix, the 4×4 criteria, the tool_frame z compliance and K_z (N/mm), and the diagonal
    model's K_z. Each record names the setting it was measured at."""
    ps.set_solver(arm, pos, VEL)
    set_armature(arm, th, armature)
    out = {"armature_kg_m2": armature, "position_iterations": pos, "velocity_iterations": VEL}
    for label, regrav in (("regrav", True), ("fixed", False)):
        C7, rows = compliance_flex(og, th, arm, dt, press_q, list(range(7)), regrav)
        d = {"C7": C7.tolist(), "offdiag_ratio_4x4": float(ps.offdiag_ratio(C7[:4, :4])),
             "K_diag_4x4": [round(float(1.0 / C7[i, i]), 3) for i in range(4)], "rows": rows}
        d["c1_offdiag_press"] = bool(d["offdiag_ratio_4x4"] <= ps.OFFDIAG_MAX)
        d["c3_diag_press"] = bool(all(ps.DIAG_LO <= k <= ps.DIAG_HI for k in d["K_diag_4x4"]))
        # the matrix's last load displaced the arm: put it back at the press pose, and take one held step so the link transforms
        # follow the pose before the Jacobian is read
        ps.teleport_to(arm, th, press_q)
        g_press = np.array(ps.pdr.feedforward(arm), dtype=float)
        ps.pdz.drive(arm, th, np.asarray(press_q, dtype=float), g_press)
        og.sim.step_physics()
        J, note = ps.tool_z_row(og, th, arm)
        d["jacobian_note"] = note
        if J is not None:
            Jv = np.array(J)
            Cz = float(Jv @ C7 @ Jv)
            d["Cz_m_per_N"] = Cz
            d["Kz_N_per_mm"] = (1.0 / Cz) / 1000.0 if Cz > 0 else None
            d["Kz_diag_N_per_mm"] = (1.0 / (float(np.sum(Jv ** 2)) / ps.KP)) / 1000.0
        out[label] = d
    out["pass_press"] = bool(out["regrav"]["c1_offdiag_press"] and out["regrav"]["c3_diag_press"]
                             and out["fixed"]["c1_offdiag_press"] and out["fixed"]["c3_diag_press"])
    return out


def measure(og, th, arm, dt, armature, pos, sag_base):
    ps.set_solver(arm, pos, VEL)
    set_armature(arm, th, armature)
    rb_solver = ps.read_solver(arm)
    rb_arm = read_armature(arm, th)
    C4, rows_a = compliance_flex(og, th, arm, dt, ps.ZERO7, ps.LOADED, regrav=False)
    sag, rows_b, self_c = {}, [], {}
    for kd in ps.KD_SWEEP:
        res = ps.zero_effort_sag(og, th, arm, dt, kd)
        sag[kd] = res
        n_self, pairs = self_contacts(arm, dt)
        self_c[str(kd)] = {"count": n_self, "pairs": pairs}
        rows_b.append({"kd": kd, "steps": res["steps"], "at_rest": res["at_rest"], "q_deg": ps.pdz.deg(res["q"])})
    ps.pdz.set_gains(arm, th, ps.KP, ps.KD, ps.LIMIT)
    ms = ps.wall_ms_per_step(og, th, arm, dt)
    transient = {"regrav": step_response(og, th, arm, dt, True), "fixed": step_response(og, th, arm, dt, False)}
    diag = np.array([C4[i, i] for i in range(4)])
    K_diag = (1.0 / diag).tolist()
    sag3 = {kd: float(np.degrees(sag[kd]["q"][2])) for kd in ps.KD_SWEEP}
    sens = max(abs(sag3[1.0] - sag3[5.0]), abs(sag3[20.0] - sag3[5.0])) / abs(sag3[5.0])
    physics_change = (max(abs(float(np.degrees(sag[5.0]["q"][k] - sag_base[k]))) for k in range(7)) if sag_base is not None else None)
    crit = {"c1_offdiag": bool(ps.offdiag_ratio(C4) <= ps.OFFDIAG_MAX), "c2_sens": bool(sens <= ps.SENS_MAX),
            "c3_diag": bool(all(ps.DIAG_LO <= k <= ps.DIAG_HI for k in K_diag)), "c4_sag3": bool(abs(sag3[5.0]) <= ps.SAG3_MAX_DEG)}
    return {"setting": [pos, VEL], "armature_kg_m2": armature, "readback_solver": rb_solver, "readback_armature": rb_arm,
            "physics_change_vs_base_deg": physics_change, "C4": C4.tolist(), "offdiag_ratio": float(ps.offdiag_ratio(C4)),
            "K_diag_Nm_per_rad": [round(k, 3) for k in K_diag], "sag3_deg": {str(k): round(v, 4) for k, v in sag3.items()},
            "sag3_sens": round(float(sens), 4), "ms_per_step": round(ms, 4), "criteria_zero": crit,
            "pass_zero": all(crit.values()), "transient": transient, "self_contacts_at_rest": self_c,
            "rows_a": rows_a, "rows_b": rows_b, "q_at_rest_kd5_deg": ps.pdz.deg(sag[5.0]["q"])}


def table_line(line):
    k = line["K_diag_Nm_per_rad"]
    s = line["sag3_deg"]
    tr = line["transient"]
    selfc = {kd: v["count"] for kd, v in line.get("self_contacts_at_rest", {}).items()}
    txt = (f"arm {line['armature_kg_m2']:<6} pos {line['setting'][0]:>3} rb {line['readback_solver']} arm_rb {str(line['readback_armature'])[:24]} | "
           f"offdiag {line['offdiag_ratio']:.3f} | K_ii {k[0]:7.2f} {k[1]:7.2f} {k[2]:7.2f} {k[3]:7.2f} | "
           f"sag3 kd1 {s['1.0']:8.4f} kd5 {s['5.0']:8.4f} kd20 {s['20.0']:8.4f} deg, sens {line['sag3_sens']:.3f} | "
           f"self-contacts {selfc} | step j3 regrav: over {tr['regrav']['overshoot_pct']} % rise {tr['regrav']['rise_s']} s "
           f"settle {tr['regrav']['settle_s']} s | {line['ms_per_step']:.3f} ms | zero pass {line['pass_zero']} "
           f"{{ {', '.join(f'{c}: {bool(v)}' for c, v in line['criteria_zero'].items())} }}")
    if "press" in line:
        p = line["press"]
        for label in ("regrav", "fixed"):
            q = p[label]
            kz = q.get("Kz_N_per_mm")
            txt += (f"\n      press [arm {p['armature_kg_m2']}, pos {p['position_iterations']}, vel {p['velocity_iterations']}] {label}: "
                    f"offdiag4 {q['offdiag_ratio_4x4']:.3f} K4 {[round(x, 2) for x in q['K_diag_4x4']]} "
                    f"Kz {None if kz is None else round(kz, 3)} Kz_diag {round(q['Kz_diag_N_per_mm'], 3)} jac {q['jacobian_note']}")
        txt += f"  pass_press {p['pass_press']}"
    return txt


def select(lines):
    """The coordinator's rule: among the pass-both settings, at the lowest passing position count, the armature closest to the estimate
    in log scale; more than the flag factor away from the estimate is flagged as a numerical choice."""
    both = [s for s in lines if s.get("pass_both")]
    if not both:
        return {"chosen": None, "reason": "no setting passes both postures"}
    pos_min = min(s["setting"][0] for s in both)
    at_min = [s for s in both if s["setting"][0] == pos_min]
    est = ESTIMATE["armature_kg_m2"]
    best = min(at_min, key=lambda s: abs(math.log(max(s["armature_kg_m2"], 1e-12) / est)) if s["armature_kg_m2"] > 0 else math.inf)
    factor = ESTIMATE["selection_flag_factor"]
    far = best["armature_kg_m2"] <= 0 or not (est / factor <= best["armature_kg_m2"] <= est * factor)
    return {"chosen": {"armature_kg_m2": best["armature_kg_m2"], "position_iterations": best["setting"][0]},
            "lowest_passing_position_iterations": pos_min,
            "flag": "numerical choice: far from the estimate; ask the coordinator before use" if far else "within the flag factor of the estimate",
            "passing_both": [[s["armature_kg_m2"], s["setting"][0]] for s in both]}


def run_armature(og, th, out, layout):
    arm = ps.build_a(og, th, self_collisions=True)
    dt = float(og.sim.get_physics_dt())
    base_solver = ps.read_solver(arm)
    base_arm = read_armature(arm, th)
    flags = read_self_flags(arm)
    lines, sag_base = [], None
    for pos in POS:
        for a_val in ARMATURE:
            line = measure(og, th, arm, dt, a_val, pos, sag_base)
            if sag_base is None:
                sag_base = np.array(line["q_at_rest_kd5_deg"]) * np.pi / 180.0
            lines.append(line)
            print(table_line(line), flush=True)
    passing = [s for s in lines if s["pass_zero"]]
    press_for = passing if passing else [min(lines, key=lambda s: (sum(not v for v in s["criteria_zero"].values()), s["offdiag_ratio"]))]
    press_q = ps.press_pose(layout)
    for s in press_for:
        s["press"] = press_measure(og, th, arm, dt, press_q, s["armature_kg_m2"], s["setting"][0])
        s["pass_both"] = bool(s["pass_zero"] and s["press"]["pass_press"])
        print("press:", table_line(s), flush=True)
    for s in lines:
        s.setdefault("pass_both", False)
    selection = select(lines)
    print("selection:", selection, flush=True)
    result = {"part": "armature", "self_collisions": True, "self_collision_flags_read": flags, "physics_dt_s": dt,
              "velocity_iterations": VEL, "baseline_solver_readback": base_solver, "baseline_armature_readback": base_arm,
              "jaws_armature_kg_m2": 0.0, "physics_estimate": ESTIMATE, "press_measured_for": [[s["armature_kg_m2"], s["setting"][0]] for s in press_for],
              "selection": selection, "layout": layout, "omnigibson_file": og.__file__, "settings": lines}
    write(out, result)


def write(out, result):
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", p, flush=True)


def table(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"== {Path(path).name} part {data.get('part')} dt {data.get('physics_dt_s')} self_collisions {data.get('self_collisions')}")
    print("self-collision flags read:", data.get("self_collision_flags_read"))
    print("selection:", data.get("selection"))
    for s in data.get("settings", []):
        print(table_line(s))


def main(argv=None):
    ap = argparse.ArgumentParser(description="p6 armature probe (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the armature grid in the simulator (GPU)")
    r.add_argument("--out", required=True)
    r.add_argument("--layout", default=ps.DEFAULT_LAYOUT)
    t = sub.add_parser("table", help="print the one-line table of a JSON file (CPU)")
    t.add_argument("path")
    args = ap.parse_args(argv)
    if args.cmd == "table":
        table(args.path)
        return 0
    import omnigibson as og
    import torch as th
    status = 0
    try:
        run_armature(og, th, args.out, args.layout)
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    try:
        og.shutdown()
    except Exception:  # noqa: BLE001
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


if __name__ == "__main__":
    sys.exit(main())
