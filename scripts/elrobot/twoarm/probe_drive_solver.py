# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe p5: the solver iteration counts, the self-collision switch and the physics step, against the compliance question (coder 2,
2026-11-14; the criteria are the code lead's, agreed with the coordinator). Configuration A: the left arm alone, the bare scene.

For each solver setting (position, velocity iterations), in the simulator:
  a) the compliance matrix at the zero pose: efforts g hold the pose, and joints 1-4 are loaded one at a time by ±0.3 and ±0.6 N·m;
     C[i, j] is the displacement of joint i per N·m on joint j (rad per N·m, the slope through zero over the four loads)
  b) the zero-effort R_pd sag of joints 1-7 at kd 1, 5 and 20 (kp 80)
  d) the wall time per physics step (600 steps, no rendering)
  c) only for the passing settings (or the best one when none passes): the same matrix at the press pose q_left_press (read from the
     layout file, joints 1-7), the tool_frame z compliance C_z = J_z C J_zᵀ and K_z (N/mm), and the diagonal model's K_z from Σ J_j² / kp
Criteria, one line per setting: (1) every off-diagonal |C_ij| is at most 0.1 of the diagonals of its row and column; (2) the R_pd sag
of joint 3 changes by at most 10 % between kd 5 and kd 1 and between kd 5 and kd 20; (3) every diagonal stiffness 1/C_ii is in
74-85 N·m/rad; (4) the R_pd sag of joint 3 at kd 5 is at most 0.7 deg; (5) criteria 1 and 3 also hold at the press pose.

Reach: each setting is written with robot.solver_position_iteration_count and robot.solver_velocity_iteration_count and read back; the
zero-effort sag is compared with the baseline setting, so the table says whether PhysX took the write.

Parts (one GPU job each):
  grid      self_collisions True, physics 1/120 s: (a), (b), (d) for every setting in GRID; (c) for the passing settings.
  selfcoll  self_collisions False at the baseline iterations, then physics 1/240 s if the simulator takes it: the same lines.

Usage:
  probe_drive_solver.py run --part grid --out DIR/grid.json [--layout PATH]
  probe_drive_solver.py run --part selfcoll --out DIR/selfcoll.json
  probe_drive_solver.py table DIR/grid.json DIR/selfcoll.json   (CPU: the one-line table from the JSON files)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_model  # noqa: E402  (kp, kd, the stall limit)
import probe_drive_target_route as pdr  # noqa: E402  (the drive, the readers, the feedforward)
import probe_drive_zero_effort as pdz  # noqa: E402  (drive, fresh, set_gains, deg: the same helpers as p1-p4)

WORKTREE = Path(__file__).resolve().parents[3]
KP = effort_model.ARM_KP_NM_PER_RAD
KD = effort_model.ARM_KD_NM_S_PER_RAD
LIMIT = effort_model.TORQUE_LIMIT_NM
ARM = pdr.ARM
JAWS = pdr.JAWS
ZERO7 = np.zeros(7)
GRID = [(32, 1), (32, 4), (32, 16), (32, 64), (128, 1), (128, 16), (255, 1), (255, 64)]
LOADS = [-0.6, -0.3, 0.3, 0.6]
LOADED = [0, 1, 2, 3]  # joints 1-4, indices into ARM
KD_SWEEP = [1.0, 5.0, 20.0]
REST_RAD_S = 1e-4  # the strict rest of this probe: the largest joint speed over the last REST_WINDOW steps
REST_WINDOW = 30
MIN_STEPS = 60
MAX_STEPS = 3000
WALL_STEPS = 600
DEFAULT_LAYOUT = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/layout_tofu.json')
DIAG_LO, DIAG_HI = 74.0, 85.0
OFFDIAG_MAX = 0.1
SENS_MAX = 0.10
SAG3_MAX_DEG = 0.7


def build_a(og, th, self_collisions):
    """Configuration A (as probe_drive_target_route.build): the left arm alone, control off, the given self-collision switch."""
    import simfoundry.robots  # noqa: F401  (registers the ElRobot class)
    spec = {"type": "ElRobot", "obs_modalities": ["proprio"], "action_type": "continuous", "action_normalize": False,
            "self_collisions": bool(self_collisions), "usd_path": pdr.USD3}
    env = og.Environment(configs={"scene": {"type": "Scene", "use_floor_plane": False}, "robots": [dict(spec, name="left_arm")]})
    env.reset()
    r = {x.name: x for x in env.robots}["left_arm"]
    r.control_enabled = False
    dof = {n: int(r.joints[n].dof_indices[0]) for n in r.joints.keys()}
    return {"robot": r, "name": "left_arm", "dof": dof, "gear": 0.0, "knife": False,
            "idx9": th.tensor([dof[n] for n in ARM + JAWS], dtype=th.long)}


def teleport_to(arm, th, q7):
    """Teleport the arm to q7 with zero velocities and zero efforts; the drive targets follow (drive=True), as pdr.teleport does."""
    t = th.tensor([[*np.asarray(q7, dtype=float), *pdr.jaw_targets(arm["gear"])]], dtype=th.float)
    arm["robot"].set_joint_positions(t, indices=arm["idx9"], drive=True)
    arm["robot"].set_joint_positions(t, indices=arm["idx9"], drive=False)
    arm["robot"].set_joint_velocities(th.zeros_like(t), indices=arm["idx9"], drive=False)
    arm["robot"].set_joint_efforts(th.zeros((1, 9), dtype=th.float), indices=arm["idx9"])


def settle_rest(og, arm, dt, command):
    """Physics steps with command(arm) before each, until the arm is at rest (the largest joint speed over the last REST_WINDOW steps
    is under REST_RAD_S, after MIN_STEPS) or MAX_STEPS. Returns the steps, the rest flag, the final positions and the last speed."""
    prev = pdr.positions(arm)
    speeds, steps, before, at_rest = [], 0, prev, False
    while True:
        command(arm)
        og.sim.step_physics()
        steps += 1
        cur = pdr.positions(arm)
        before, prev = prev, cur
        speeds.append(np.abs(cur - before) / dt)
        at_rest = bool(np.max(speeds[-REST_WINDOW:]) < REST_RAD_S)
        if (steps >= MIN_STEPS and at_rest) or steps >= MAX_STEPS:
            break
    return {"steps": steps, "at_rest": at_rest, "q": cur, "v_last_deg_s": np.degrees((cur - before) / dt)}


def hold_cmd(th, q_hold, g_hold, ext7):
    """The hold: targets at q_hold, efforts g_hold (the feedforward at q_hold) plus the external load."""
    def cmd(arm):
        pdz.drive(arm, th, q_hold, g_hold + ext7)
    return cmd


def compliance(og, th, arm, dt, q_hold, joints):
    """The compliance matrix at the hold pose q_hold for the joints in `joints` (indices into ARM): C[i, j] is the displacement of
    joint i per N·m on joint j, the slope through zero over the four loads. Returns C and the per-load rows."""
    q_hold = np.asarray(q_hold, dtype=float)
    teleport_to(arm, th, q_hold)
    g_hold = np.array(pdr.feedforward(arm), dtype=float)
    cols, rows = [], []
    for j in joints:
        disp, loads = [], []
        for load in LOADS:
            ext = np.zeros(7)
            ext[j] = load
            teleport_to(arm, th, q_hold)
            res = settle_rest(og, arm, dt, hold_cmd(th, q_hold, g_hold, ext))
            d = res["q"] - q_hold
            disp.append(d[list(joints)])
            loads.append(load)
            rows.append({"joint": ARM[j], "E_N_m": load, "steps": res["steps"], "at_rest": res["at_rest"],
                         "q_deg": pdz.deg(res["q"]), "dq_deg": pdz.deg(d), "v_last_deg_s": [round(float(x), 6) for x in res["v_last_deg_s"]]})
        D = np.array(disp)
        E = np.array(loads)
        cols.append((D * E[:, None]).sum(axis=0) / float((E ** 2).sum()))
    return np.array(cols).T, rows


def offdiag_ratio(C):
    """The largest |C_ij| over min(|C_ii|, |C_jj|) for i != j: criterion 1 asks for at most OFFDIAG_MAX."""
    n = C.shape[0]
    worst = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                worst = max(worst, abs(C[i, j]) / min(abs(C[i, i]), abs(C[j, j])))
    return worst


def zero_effort_sag(og, th, arm, dt, kd):
    """R_pd at kd: zero efforts and zero targets from the zero pose, until rest; kp is 80 and the max force is unchanged."""
    pdz.set_gains(arm, th, KP, kd, LIMIT)
    teleport_to(arm, th, ZERO7)
    res = settle_rest(og, arm, dt, lambda a_: pdz.drive(a_, th, ZERO7, ZERO7))
    return res


def wall_ms_per_step(og, th, arm, dt):
    """The wall time of one physics step, averaged over WALL_STEPS steps at the zero-effort hold; no rendering."""
    teleport_to(arm, th, ZERO7)
    t0 = time.perf_counter()
    for _ in range(WALL_STEPS):
        pdz.drive(arm, th, ZERO7, ZERO7)
        og.sim.step_physics()
    return (time.perf_counter() - t0) / WALL_STEPS * 1000.0


def set_solver(arm, pos, vel):
    arm["robot"].solver_position_iteration_count = int(pos)
    arm["robot"].solver_velocity_iteration_count = int(vel)


def read_solver(arm):
    out = []
    for attr in ("solver_position_iteration_count", "solver_velocity_iteration_count"):
        try:
            v = getattr(arm["robot"], attr)
            out.append(int(float(np.asarray(v).reshape(-1)[0])))
        except Exception as e:  # noqa: BLE001 - recorded, not raised
            out.append(f"unavailable: {type(e).__name__}: {str(e)[:120]}")
    return out


def press_pose(layout_path):
    """q_left_press from the layout file (7 joints); the file is read, not copied into the code."""
    d = json.loads(Path(layout_path).read_text(encoding="utf-8"))
    q = [float(v) for v in d["left_press"]["q_left_press"]]
    if len(q) != 7:
        raise SystemExit(f"left_press.q_left_press has {len(q)} values, not 7")
    return q


def tool_z_row(og, th, arm):
    """The z row of the tool_frame's linear Jacobian over the seven arm joints (m per rad), from the articulation view. Returns the
    row and a note on the indexing, or the error text."""
    view = arm["robot"]._articulation_view
    jac = view.get_jacobians()
    jac = jac.detach().cpu().numpy() if hasattr(jac, "detach") else np.asarray(jac)
    shape = list(jac.shape)
    names = list(getattr(view, "body_names", []))
    body = names.index("tool_frame") if "tool_frame" in names else None
    if body is None:  # the view's own lookup takes a body (link) name, as controllable_object.py uses it
        try:
            body = int(view.get_body_index("tool_frame"))
        except Exception:  # noqa: BLE001 - recorded through the note below
            body = None
    if body is None:
        return None, f"tool_frame body index not found; jacobian shape {shape}"
    cols = [int(arm["dof"][n]) for n in ARM]
    if jac.ndim == 4:
        row = jac[0, body, 2, cols]
    elif jac.ndim == 3:
        row = jac[body, 2, cols]
    else:
        return None, f"unexpected jacobian shape {shape}"
    return [float(v) for v in row], f"body {body}, jacobian shape {shape}"


def measure(og, th, arm, dt, pos, vel, press_q, with_press, sag_base):
    set_solver(arm, pos, vel)
    rb = read_solver(arm)
    C4, rows_a = compliance(og, th, arm, dt, ZERO7, LOADED)
    sag = {}
    rows_b = []
    for kd in KD_SWEEP:
        res = zero_effort_sag(og, th, arm, dt, kd)
        sag[kd] = res
        rows_b.append({"kd": kd, "steps": res["steps"], "at_rest": res["at_rest"], "q_deg": pdz.deg(res["q"])})
    pdz.set_gains(arm, th, KP, KD, LIMIT)
    ms = wall_ms_per_step(og, th, arm, dt)
    diag = np.array([C4[i, i] for i in range(4)])
    K_diag = (1.0 / diag).tolist()
    sag3 = {kd: float(np.degrees(sag[kd]["q"][2])) for kd in KD_SWEEP}
    sens = max(abs(sag3[1.0] - sag3[5.0]), abs(sag3[20.0] - sag3[5.0])) / abs(sag3[5.0])
    physics_change = (max(abs(float(np.degrees(sag[5.0]["q"][k] - sag_base[k]))) for k in range(7)) if sag_base is not None else None)
    crit = {"c1_offdiag": bool(offdiag_ratio(C4) <= OFFDIAG_MAX), "c2_sens": bool(sens <= SENS_MAX),
            "c3_diag": bool(all(DIAG_LO <= k <= DIAG_HI for k in K_diag)), "c4_sag3": bool(abs(sag3[5.0]) <= SAG3_MAX_DEG)}
    line = {"setting": [pos, vel], "readback": rb, "physics_change_vs_base_deg": physics_change,
            "C4": C4.tolist(), "offdiag_ratio": offdiag_ratio(C4), "K_diag_Nm_per_rad": [round(k, 3) for k in K_diag],
            "sag3_deg": {str(k): round(v, 4) for k, v in sag3.items()}, "sag3_sens": round(sens, 4),
            "ms_per_step": round(ms, 4), "criteria_zero": crit, "pass_zero": all(crit.values()),
            "rows_a": rows_a, "rows_b": rows_b, "q_at_rest_kd5_deg": pdz.deg(sag[5.0]["q"])}
    line["sag_kd5_q_deg"] = line["q_at_rest_kd5_deg"]
    if with_press and press_q is not None:
        C7, rows_c = compliance(og, th, arm, dt, press_q, list(range(7)))
        press = {"C7": C7.tolist(), "offdiag_ratio_4x4": offdiag_ratio(C7[:4, :4]),
                 "K_diag_4x4": [round(float(1.0 / C7[i, i]), 3) for i in range(4)], "rows_c": rows_c}
        press["c1_offdiag_press"] = bool(press["offdiag_ratio_4x4"] <= OFFDIAG_MAX)
        press["c3_diag_press"] = bool(all(DIAG_LO <= k <= DIAG_HI for k in press["K_diag_4x4"]))
        J, note = tool_z_row(og, th, arm)
        press["jacobian_note"] = note
        if J is not None:
            Jv = np.array(J)
            Cz = float(Jv @ C7 @ Jv)
            press["Cz_m_per_N"] = Cz
            press["Kz_N_per_mm"] = (1.0 / Cz) / 1000.0 if Cz > 0 else None
            Cz_diag = float(np.sum(Jv ** 2) / KP)
            press["Kz_diag_N_per_mm"] = (1.0 / Cz_diag) / 1000.0
        line["press"] = press
        line["pass_press"] = bool(press["c1_offdiag_press"] and press["c3_diag_press"])
    return line


def table_line(line):
    k = line["K_diag_Nm_per_rad"]
    s = line["sag3_deg"]
    txt = (f"{str(tuple(line['setting'])):>12} rb {line['readback']} | offdiag {line['offdiag_ratio']:.3f} | "
           f"K_ii {k[0]:7.2f} {k[1]:7.2f} {k[2]:7.2f} {k[3]:7.2f} | sag3 kd1 {s['1.0']:8.4f} kd5 {s['5.0']:8.4f} kd20 {s['20.0']:8.4f} "
           f"deg, sens {line['sag3_sens']:.3f} | {line['ms_per_step']:.3f} ms/step | zero pass {line['pass_zero']} "
           f"{ {c: bool(v) for c, v in line['criteria_zero'].items()} }")
    if "press" in line:
        p = line["press"]
        kz = p.get("Kz_N_per_mm")
        txt += (f" | press offdiag4 {p['offdiag_ratio_4x4']:.3f} K4 {[round(x, 2) for x in p['K_diag_4x4']]} "
                f"Kz {None if kz is None else round(kz, 3)} Kz_diag {round(p['Kz_diag_N_per_mm'], 3)} press pass {line.get('pass_press')}")
    return txt


def run_grid(og, th, out, layout):
    arm = build_a(og, th, self_collisions=True)
    dt = float(og.sim.get_physics_dt())
    base_rb = read_solver(arm)
    settings = []
    sag_base = None
    for pos, vel in GRID:
        line = measure(og, th, arm, dt, pos, vel, None, False, sag_base)
        if sag_base is None:
            sag_base = np.array(line["q_at_rest_kd5_deg"]) * np.pi / 180.0
        settings.append(line)
        print(table_line(line), flush=True)
    passing = [s for s in settings if s["pass_zero"]]
    targets = passing if passing else [min(settings, key=lambda s: (sum(not v for v in s["criteria_zero"].values()), s["offdiag_ratio"]))]
    press_q = press_pose(layout)
    for s in settings:
        if s in targets:
            pos, vel = s["setting"]
            again = measure(og, th, arm, dt, pos, vel, press_q, True, sag_base)
            s.update({k: again[k] for k in ("press", "pass_press")})
            print("press:", table_line(again), flush=True)
    result = {"part": "grid", "self_collisions": True, "physics_dt_s": dt, "baseline_readback": base_rb,
              "press_candidates": [s["setting"] for s in targets], "layout": layout, "omnigibson_file": og.__file__,
              "settings": settings}
    write(out, result)


def run_selfcoll(og, th, out):
    arm = build_a(og, th, self_collisions=False)
    dt0 = float(og.sim.get_physics_dt())
    set_solver(arm, 32, 1)
    line0 = measure(og, th, arm, dt0, 32, 1, None, False, None)
    sag_base = np.array(line0["q_at_rest_kd5_deg"]) * np.pi / 180.0
    lines = [{"label": "selfcoll_off", "dt_s": dt0, **line0}]
    print("selfcoll_off:", table_line(line0), flush=True)
    dt240 = None
    try:
        og.sim.set_simulation_dt(physics_dt=1.0 / 240.0)
        dt240 = float(og.sim.get_physics_dt())
        status = f"physics dt now {dt240}"
    except Exception as e:  # noqa: BLE001
        status = f"unavailable: {type(e).__name__}: {str(e)[:160]}"
    print("dt 1/240:", status, flush=True)
    if dt240 is not None and abs(dt240 - 1.0 / 240.0) < 1e-9:
        line1 = measure(og, th, arm, dt240, 32, 1, None, False, sag_base)
        lines.append({"label": "selfcoll_off_dt240", "dt_s": dt240, **line1})
        print("selfcoll_off_dt240:", table_line(line1), flush=True)
    result = {"part": "selfcoll", "lines": lines, "dt_switch": status, "omnigibson_file": og.__file__}
    write(out, result)


def write(out, result):
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", p, flush=True)


def run(part, out, layout):
    import omnigibson as og
    import torch as th
    if part == "grid":
        run_grid(og, th, out, layout)
    else:
        run_selfcoll(og, th, out)
    og.shutdown()


def table(paths):
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        print(f"== {Path(p).name} part {data.get('part')}")
        for s in data.get("settings", []):
            print(table_line(s))
        for ln in data.get("lines", []):
            print(f"{ln['label']}:", table_line(ln))
        if "dt_switch" in data:
            print("dt switch:", data["dt_switch"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="p5 solver probe (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one part in the simulator (GPU)")
    r.add_argument("--part", required=True, choices=["grid", "selfcoll"])
    r.add_argument("--out", required=True)
    r.add_argument("--layout", default=DEFAULT_LAYOUT)
    t = sub.add_parser("table", help="print the one-line table of JSON files (CPU)")
    t.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "table":
        table(args.paths)
        return 0
    try:
        run(args.part, args.out, args.layout)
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
