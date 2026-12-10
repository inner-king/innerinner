# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe: is the drive's force limit (2.94 N·m) applied to the PD term alone, or to PD + feedforward together?
(coder 2, 2026-11-13, v2). Written for the code lead's review; not run until the GO.

One ElRobot arm alone (the left arm, no knife), joint rev_motor_01, control_enabled False. Each case is its own process, so
no joint state carries over. The feedforward ff reaches the joint in one of two ways:

  effort  the runner's way: the drive target is the case's target, and ff - ext goes through set_joint_efforts.
  target  variant 4: the feedforward is folded into the drive target (target + ff / kp, kp = 80 N·m/rad), and only -ext goes
          through set_joint_efforts. The drive's clamp then sees PD + ff as one number.

ext is an external torque on the joint (the sag test), sent as an effort of -ext.

The clamp hypotheses:
  P  the clamp covers the PD term alone, and the effort adds on top of it (the runner's model would then be wrong)
  T  the clamp covers PD + ff together (what the coordinator asked for)

Cases:
  saturated, alpha test (the drive target is 0.5 rad away, so PD = 40 N·m before the clamp; 6 physics steps):
    A0 effort ff 0 (the reference)      A1 effort ff +2      A2 effort ff -2
    B1 target ff +2                     B2 target ff -2
  sag test (drive target 0; ext = 3.5 N·m, above the limit, pushes the joint negative; 120 physics steps = 1 s):
    S0 effort ff 0      (control: slides under both hypotheses)
    S1 effort ff +2     (the runner's way: holds under P, slides under T)
    S2 target ff +2     (variant 4: slides if the drive's clamp covers the whole drive force, under P and T alike)

Predictions:
  P: A1/A0 = 1.68, A2/A0 = 0.32 (clamp on PD, ff on top); S1 holds at -(ext - ff)/kp = -0.019 rad.
  T: A1/A0 = 1.00, A2/A0 = 1.00; S1 slides (clamp(PD + ff) - ext < 0 at every position).
  Both: B1/A0 = B2/A0 = 1.00 (saturated, so these cases do not separate P from T); S0 and S2 slide.

The alpha fit uses the joint POSITIONS with a velocity term, theta_n = v0 t_n + alpha t_n^2 / 2 (n = 1..N), because the velocity
readings are not trusted. The sag measure is the final displacement. Saturation is checked with the finite-difference velocity.

Usage:
  probe_drive_semantics.py run --case A1 --out DIR/A1.json      (one GPU job, under gpu_run.sh; see run_probe_drive.sh)
  probe_drive_semantics.py analyse DIR                          (CPU only: reads the eight JSONs, writes DIR/analysis.json)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_model  # noqa: E402  (the runner's numbers: kp, kd and the stall limit)

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))  # the simfoundry package: python -I does not add the script's directory or the cwd
USD_NO_KNIFE = ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda'
))
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
JOINT = "rev_motor_01"
J = ARM.index(JOINT)
KP = effort_model.ARM_KP_NM_PER_RAD
KD = effort_model.ARM_KD_NM_S_PER_RAD
LIMIT = effort_model.TORQUE_LIMIT_NM
SETTLE_STEPS = 10
HOLD_TOL_RAD = 0.05  # a final displacement at most this large is a hold
SLIDE_TOL_RAD = 0.2  # at least this large is a slide
VELOCITY_LIMIT_RAD_S = 4.71  # the URDF joint velocity limit: a fit whose velocities reach it is suspect
VELOCITY_NEAR = 0.9  # a peak at or above this share of the limit is flagged

CASES = {
    "A0": dict(mode="effort", ff=0.0, ext=0.0, target=0.5, steps=6),
    "A1": dict(mode="effort", ff=2.0, ext=0.0, target=0.5, steps=6),
    "A2": dict(mode="effort", ff=-2.0, ext=0.0, target=0.5, steps=6),
    "B1": dict(mode="target", ff=2.0, ext=0.0, target=0.5, steps=6),
    "B2": dict(mode="target", ff=-2.0, ext=0.0, target=0.5, steps=6),
    "S0": dict(mode="effort", ff=0.0, ext=3.5, target=0.0, steps=120),
    "S1": dict(mode="effort", ff=2.0, ext=3.5, target=0.0, steps=120),
    "S2": dict(mode="target", ff=2.0, ext=3.5, target=0.0, steps=120),
}


def fit_v0_alpha(theta, dt):
    """Least squares of theta_n = v0 t_n + alpha t_n^2 / 2 over n = 1..N, with t_n = n dt. Returns (v0, alpha)."""
    t = np.arange(1, len(theta) + 1) * float(dt)
    A = np.column_stack([t, 0.5 * t * t])
    (v0, alpha), *_ = np.linalg.lstsq(A, np.asarray(theta, dtype=np.float64), rcond=None)
    return float(v0), float(alpha)


def run_case(name, out_path):
    """One case in the simulator. Returns nothing; writes the JSON."""
    import omnigibson as og
    import simfoundry.robots  # noqa: F401
    import torch as th

    c = CASES[name]
    env = og.Environment(configs={"scene": {"type": "Scene", "use_floor_plane": False},
                                  "robots": [{"type": "ElRobot", "name": "left_arm", "usd_path": USD_NO_KNIFE,
                                              "obs_modalities": ["proprio"], "action_type": "continuous",
                                              "action_normalize": False, "self_collisions": True}]})
    env.reset()
    robot = env.robots[0]
    robot.control_enabled = False
    dof = {n: int(robot.joints[n].dof_indices[0]) for n in robot.joints.keys()}
    idx = th.tensor([dof[n] for n in ARM], dtype=th.long)
    dt = float(og.sim.get_physics_dt())
    zeros = th.zeros((1, len(ARM)), dtype=th.float)
    # at rest at zero: positions and drive targets at zero, velocities zero (as the runner's teleport leaves them)
    robot.set_joint_positions(zeros, indices=idx, drive=True)
    robot.set_joint_positions(zeros, indices=idx, drive=False)
    robot.set_joint_velocities(zeros, indices=idx, drive=False)
    for _ in range(SETTLE_STEPS):
        og.sim.step_physics()
    start = float(robot.get_joint_positions().float()[dof[JOINT]])
    gravity = float(robot._articulation_view.get_generalized_gravity_forces()[0][dof[JOINT]])
    if c["mode"] == "effort":
        eff_target, effort = c["target"], c["ff"] - c["ext"]
    else:
        eff_target, effort = c["target"] + c["ff"] / KP, -c["ext"]
    tgt = zeros.clone()
    tgt[0, J] = eff_target
    eff = th.zeros((1, len(ARM)), dtype=th.float)
    eff[0, J] = effort
    robot.set_joint_positions(tgt, indices=idx, drive=True)
    theta = []
    for _ in range(c["steps"]):
        robot.set_joint_efforts(eff, indices=idx)
        og.sim.step_physics()
        theta.append(float(robot.get_joint_positions().float()[dof[JOINT]]) - start)
    theta = np.asarray(theta, dtype=np.float64)
    v0, alpha = fit_v0_alpha(theta, dt)
    v_fd = np.diff(np.concatenate([[0.0], theta])) / dt
    pd_est = KP * (eff_target - theta) - KD * v_fd  # the PD term the clamp sees, from the measured positions
    v_peak = float(np.abs(v_fd).max())
    limit_note = ("possible effect: the peak velocity is at or near the 4.71 rad/s URDF limit, so the fit may be low"
                  if v_peak >= VELOCITY_NEAR * VELOCITY_LIMIT_RAD_S
                  else "clear: the peak velocity is well below the URDF limit")
    res = {"case": name, **c, "effective_target_rad": eff_target, "effort_N_m": effort, "dt_s": dt, "kp": KP, "kd": KD,
           "limit_N_m": LIMIT, "theta_rad": [round(float(x), 7) for x in theta], "v0_rad_s": v0, "alpha_rad_s2": alpha,
           "final_theta_rad": float(theta[-1]), "min_theta_rad": float(theta.min()), "max_theta_rad": float(theta.max()),
           "pd_min_est_N_m": float(pd_est.min()),
           "saturated_throughout": bool(pd_est.min() > LIMIT) if c["steps"] <= 6 else None,
           "v_fd_last_rad_s": float(v_fd[-1]), "v_fd_peak_abs_rad_s": v_peak, "velocity_limit_note": limit_note,
           "gravity_on_joint_N_m": gravity, "omnigibson_file": og.__file__}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(name, "alpha", round(alpha, 4), "final", round(float(theta[-1]), 4), flush=True)
    og.shutdown()


def holds(r):
    return abs(r["final_theta_rad"]) <= HOLD_TOL_RAD


def slides(r):
    return abs(r["final_theta_rad"]) >= SLIDE_TOL_RAD


def analyse(folder):
    """Reads the case JSONs in ``folder``, prints the numbers and the verdict, and writes analysis.json there."""
    folder = Path(folder)
    R = {}
    for name in CASES:
        p = folder / f"{name}.json"
        if p.exists():
            R[name] = json.loads(p.read_text(encoding="utf-8"))
    lines, out = [], {"cases_found": sorted(R)}
    if "A0" in R:
        a0 = R["A0"]["alpha_rad_s2"]
        ratios = {}
        for name in ("A1", "A2", "B1", "B2"):
            if name in R:
                ratios[name] = R[name]["alpha_rad_s2"] / a0
                lines.append(f"{name}: alpha ratio to A0 {ratios[name]:.3f}; saturated throughout "
                             f"{R[name]['saturated_throughout']}; v0 {R[name]['v0_rad_s']:+.3f} rad/s; "
                             f"peak |v| {R[name].get('v_fd_peak_abs_rad_s', float('nan')):.3f} rad/s")
        out["alpha_ratios"] = ratios
    flagged = [n for n in CASES if n in R and str(R[n].get("velocity_limit_note", "")).startswith("possible")]
    out["velocity_flagged"] = flagged
    if flagged:
        lines.append("velocity-limit flag (the fit may be low; do not trust its ratio): " + ", ".join(flagged))
    for name in ("S0", "S1", "S2"):
        if name in R:
            f = R[name]["final_theta_rad"]
            verdict = "holds" if holds(R[name]) else ("slides" if slides(R[name]) else "in between")
            lines.append(f"{name}: final displacement {f:+.4f} rad -> {verdict}")
            out[name] = verdict
    s0, s1, s2 = R.get("S0"), R.get("S1"), R.get("S2")
    if s0 is not None and not slides(s0):
        verdict = "invalid: the control S0 held, so the external torque did not exceed the limit"
    elif s1 is not None and holds(s1):
        verdict = "P: the clamp covers the PD term alone; the effort adds on top (the runner's model is wrong)"
    elif s1 is not None and slides(s1):
        verdict = "T: the clamp covers PD + ff together (the runner's model is right)"
    else:
        verdict = "undecided"
    out["verdict"] = verdict
    if s2 is not None:
        out["S2_variant4"] = ("slides, as a clamp on the whole drive force gives" if slides(s2)
                              else "holds: variant 4 does not work as assumed")
        lines.append("S2 (variant 4): " + out["S2_variant4"])
    lines.append("verdict: " + verdict)
    print("\n".join(lines))
    (folder / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="drive-semantics probe (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one case in the simulator (GPU)")
    r.add_argument("--case", required=True, choices=sorted(CASES))
    r.add_argument("--out", required=True)
    a = sub.add_parser("analyse", help="the verdict from the case JSONs (CPU)")
    a.add_argument("folder")
    args = ap.parse_args(argv)
    if args.cmd == "analyse":
        analyse(args.folder)
        return 0
    try:
        run_case(args.case, args.out)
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
