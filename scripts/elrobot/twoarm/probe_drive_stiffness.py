# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe: the effective stiffness of each arm joint's drive, as the simulator applies it (coder 2, 2026-11-14).
Written for the code lead's review; not run until the GO.

Why: the variant-4 feedforward moves each arm joint's drive target by ff / kp with kp = 80 N·m/rad (the USD value, 1.3962634
per degree on all seven arm joints, and the ElRobot config). The refused p0c settle held the arm 0.6 to 7.4 degrees off its
target; the residuals fit effective stiffnesses of about 8 N·m/rad on joint 3 and about 30 on joints 2 and 4, not 80.

Method, per configuration, in one process. The probed arm is the left arm. Each run teleports every arm to the zero pose
with zero drive targets and zero velocities, then steps with the gravity feedforward as an effort (the runner's way), so the
arm stays near zero. A run is at rest when the last 10 steps' finite-difference joint speed is under 1e-3 rad/s on every joint
of the probed arm. It runs 120 steps at least and 1200 at most: kd / kp = 0.6 s at kp = 8 is longer than 120 steps.
The runs are: a baseline (gravity only), and for each joint j a run with +0.3 N·m and one with -0.3 N·m added to j.
kp_plus[j] = 0.3 / (q_plus[j] - q_base[j]) and kp_minus[j] = 0.3 / (q_base[j] - q_minus[j]), in N·m/rad. The baseline is the
same for every joint, so it is run once per configuration.

Configurations: A, one ElRobot (the left arm alone, as probe_drive_semantics); B, the runner's two arms (right and left, no
knife, placed at the runner's RIGHT and LEFT positions with identity orientation; no objects and no cameras).
The readings at the start of each configuration are recorded, and a call that fails is recorded with its error.

Usage:
  probe_drive_stiffness.py run --config A|B --out DIR/A.json    (one GPU job, under gpu_run.sh)
  probe_drive_stiffness.py analyse DIR                           (CPU only: reads A.json and B.json, prints the table)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_model  # noqa: E402  (the 80 N·m/rad the model assumes, for the comparison only)

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))  # the simfoundry package: python -I does not add the script's directory or the cwd
USD = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda')
RIGHT = [0.10, 0.0, 0.0]  # the runner's pedestal positions (identity orientation)
LEFT = [-0.10, 0.0, 0.0]
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
PERTURB_NM = 0.3  # far below the 2.94 N·m stall limit, so the clamp does not act
REST_SPEED_RAD_S = 1e-3
REST_WINDOW = 10
MIN_STEPS = 120
MAX_STEPS = 1200
TRACE_EVERY = 10
MODEL_KP = effort_model.ARM_KP_NM_PER_RAD


def to_list(x):
    if hasattr(x, "detach"):
        return np.round(x.detach().cpu().numpy().astype(float), 6).tolist()
    if isinstance(x, (list, tuple)):
        return [to_list(v) for v in x]
    return x


def safe(fn):
    """The value of a reading, or the error text if the call is not available."""
    try:
        return to_list(fn())
    except Exception as e:  # noqa: BLE001 - a reading that fails is recorded, not raised
        return f"unavailable: {type(e).__name__}: {str(e)[:160]}"


def readings(robot):
    view = robot._articulation_view
    out = {"articulation_gains": safe(lambda: view.get_gains()),
           "max_efforts": safe(lambda: view.get_max_efforts()),
           "armatures": safe(lambda: view.get_armatures()),
           "friction_coefficients": safe(lambda: view.get_friction_coefficients()),
           "robot_scale": safe(lambda: robot.scale),
           "link_mass_sum_kg": safe(lambda: sum(float(link.mass) for link in robot.links.values() if hasattr(link, "mass")))}
    out["og_joints"] = {}
    for n in ARM:
        joint = robot.joints[n]
        out["og_joints"][n] = {k: safe(lambda k=k: getattr(joint, k))
                               for k in ("stiffness", "damping", "max_effort", "lower_limit", "upper_limit")}
    return out


def run_rest(og, th, arms, probe, extra_joint, extra_nm):
    """Teleports every arm to zero, then steps with the gravity effort; the probe arm also gets extra_nm on extra_joint.
    Returns the probe arm's joint positions (rad) at the end, the steps taken, whether it is at rest, and a trace."""
    zero = th.zeros((1, len(ARM)), dtype=th.float)
    for a in arms:
        a["robot"].set_joint_positions(zero, indices=a["idx"], drive=True)
        a["robot"].set_joint_positions(zero, indices=a["idx"], drive=False)
        a["robot"].set_joint_velocities(zero, indices=a["idx"], drive=False)
    dt = float(og.sim.get_physics_dt())

    def probe_positions():
        r = probe["robot"]
        return np.array([float(r.get_joint_positions().float()[probe["dof"][n]]) for n in ARM])

    q_prev = probe_positions()
    speeds, trace, steps = [], [], 0
    while True:
        for a in arms:
            g = a["robot"]._articulation_view.get_generalized_gravity_forces()[0]
            vals = [float(g[a["dof"][n]]) for n in ARM]
            if a is probe and extra_joint is not None:
                vals[ARM.index(extra_joint)] += extra_nm
            a["robot"].set_joint_efforts(th.tensor([vals], dtype=th.float), indices=a["idx"])
        og.sim.step_physics()
        steps += 1
        q = probe_positions()
        speeds.append(np.abs(q - q_prev) / dt)
        q_prev = q
        if steps % TRACE_EVERY == 0:
            trace.append(np.round(q, 6).tolist())
        at_rest = bool(np.max(speeds[-REST_WINDOW:]) < REST_SPEED_RAD_S)
        if (steps >= MIN_STEPS and at_rest) or steps >= MAX_STEPS:
            break
    return {"q_rad": np.round(q_prev, 7).tolist(), "steps": steps, "at_rest": at_rest,
            "speed_last_rad_s": np.round(speeds[-1], 6).tolist(), "trace_every_10_steps": trace}


def run_config(cfg, out_path):
    import omnigibson as og
    import simfoundry.robots  # noqa: F401
    import torch as th

    specs = [{"type": "ElRobot", "name": "left_arm", "usd_path": USD, "obs_modalities": ["proprio"],
              "action_type": "continuous", "action_normalize": False, "self_collisions": True}]
    if cfg == "B":
        specs.insert(0, dict(specs[0], name="right_arm"))
    env = og.Environment(configs={"scene": {"type": "Scene", "use_floor_plane": False}, "robots": specs})
    env.reset()
    by_name = {r.name: r for r in env.robots}
    ident = th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float)
    if cfg == "B":
        by_name["right_arm"].set_position_orientation(position=th.tensor(RIGHT, dtype=th.float), orientation=ident)
        by_name["left_arm"].set_position_orientation(position=th.tensor(LEFT, dtype=th.float), orientation=ident)
    arms = []
    for name in (["right_arm"] if cfg == "B" else []) + ["left_arm"]:
        r = by_name[name]
        r.control_enabled = False
        dof = {n: int(r.joints[n].dof_indices[0]) for n in r.joints.keys()}
        arms.append({"robot": r, "name": name, "dof": dof, "idx": th.tensor([dof[n] for n in ARM], dtype=th.long)})
    probe = arms[-1]  # the left arm is last in both configurations
    result = {"config": cfg, "usd": USD, "arms": [a["name"] for a in arms], "perturb_nm": PERTURB_NM,
              "model_kp_N_m_per_rad": MODEL_KP, "physics_dt_s": float(og.sim.get_physics_dt()),
              "readings": {a["name"]: readings(a["robot"]) for a in arms},
              "baseline": run_rest(og, th, arms, probe, None, 0.0), "joints": {}, "omnigibson_file": og.__file__}
    for j in ARM:
        plus = run_rest(og, th, arms, probe, j, +PERTURB_NM)
        minus = run_rest(og, th, arms, probe, j, -PERTURB_NM)
        k = ARM.index(j)
        dq_p = plus["q_rad"][k] - result["baseline"]["q_rad"][k]
        dq_m = result["baseline"]["q_rad"][k] - minus["q_rad"][k]
        result["joints"][j] = {"plus": plus, "minus": minus,
                               "kp_plus": PERTURB_NM / dq_p if abs(dq_p) > 1e-12 else None,
                               "kp_minus": PERTURB_NM / dq_m if abs(dq_m) > 1e-12 else None}
        print(j, "kp_plus", result["joints"][j]["kp_plus"], "kp_minus", result["joints"][j]["kp_minus"], flush=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    og.shutdown()


def analyse(folder):
    folder = Path(folder)
    res = {c: json.loads((folder / f"{c}.json").read_text(encoding="utf-8"))
           for c in ("A", "B") if (folder / f"{c}.json").exists()}

    def fmt(x):
        return "-" if x is None else f"{x:7.2f}"

    lines = [f"model kp (USD, runner) = {MODEL_KP:.0f} N·m/rad",
             "joint     kp+ A     kp- A     kp+ B     kp- B   rest A   rest B"]
    table = {}
    for j in ARM:
        row = {}
        for c, r in res.items():
            pj = r["joints"][j]
            row[c] = (pj["kp_plus"], pj["kp_minus"], pj["plus"]["at_rest"] and pj["minus"]["at_rest"])
        table[j] = row
        cells = []
        for c in ("A", "B"):
            if c in row:
                cells += [fmt(row[c][0]), fmt(row[c][1]), str(row[c][2])]
            else:
                cells += ["-", "-", "-"]
        lines.append(f"{j:<9} {cells[0]:>8}  {cells[1]:>8}  {cells[3]:>8}  {cells[4]:>8}  {cells[2]:>6}  {cells[5]:>6}")
    for c, r in res.items():
        lines.append(f"{c}: arms {r['arms']}; baseline at rest {r['baseline']['at_rest']} after {r['baseline']['steps']} steps")
    print("\n".join(lines))
    out = {"table": {j: {c: {"kp_plus": v[0], "kp_minus": v[1], "at_rest": v[2]} for c, v in row.items()}
                     for j, row in table.items()}}
    (folder / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="effective joint stiffness of the arm drives (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one configuration in the simulator (GPU)")
    r.add_argument("--config", required=True, choices=["A", "B"])
    r.add_argument("--out", required=True)
    a = sub.add_parser("analyse", help="the table from A.json and B.json (CPU)")
    a.add_argument("folder")
    args = ap.parse_args(argv)
    if args.cmd == "analyse":
        analyse(args.folder)
        return 0
    try:
        run_config(args.config, args.out)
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
