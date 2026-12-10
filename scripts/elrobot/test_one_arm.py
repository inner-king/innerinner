# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test 1 (one ElRobot arm), first part (coder 2, 2026-11-12). Runs in Kit: put it under gpu_run.sh.

What it checks, all recorded in one JSON file in --out:
  1. Load: the converted asset with the tool frame, through simfoundry.robots.ElRobot.
  2. Joint limits as OmniGibson reads them (the units are printed, so a degree/radian slip shows up).
  3. Masses: each link's mass as PhysX reports it, the tool frame's mass, and the arm total. The total is compared with
     the 0.800298 kg of run 004 (the sum of the authored link masses).
  4. Gravity holding torques at the three reference poses of research 1 (their CPU values, no knife, gear and fingers
     open). The joint is held with its drive at the pose, the sim settles, and the measured joint efforts are averaged.
     Both possible sign conventions are reported; the one that matches is named.
  5. Gripper close: the fingers are driven to their limits with nothing between them. The peak finger speed (from the
     joint velocities) is compared with the 0.054 m/s cap, and the measured finger efforts are recorded.

Not in this script (later parts of test 1): the grip-force slip runs with the cube and the knife block, and the IK reach.

Usage (under the GPU lock, in the simfoundry env, from the worktree):
  gpu_run.sh --what "elrobot test1" --max-min 20 -- env LD_LIBRARY_PATH=/path/to/work/compat_libs/lib \\
    /path/to/miniforge3/envs/simfoundry/bin/python -I -B scripts/elrobot/test_one_arm.py \\
    --usd <elrobot.usda> --reference <gravity_reference_55g.json> --out <dir>
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
sys.path.insert(0, str(WORKTREE))  # the worktree first: the simfoundry this test runs must be the worktree's
os.environ.setdefault("OMNIGIBSON_HEADLESS", "true")

ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
FINGERS = ["rev_motor_08_1", "rev_motor_08_2"]  # left, right
FINGER_CLOSE = {"rev_motor_08_1": -0.0255, "rev_motor_08_2": 0.0255}  # the joint limits, metres
FINGER_SPEED_CAP = 0.054  # m/s
MASS_CHECK_KG = 0.800298  # run 004: the sum of the authored link masses


def _floats(values):
    return [float(v) for v in values]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Test 1 part 1: load, limits, masses, gravity holding torques, gripper close.")
    ap.add_argument("--usd", required=True, help="the converted elrobot.usda (with the tool frame)")
    ap.add_argument("--reference", required=True, help="research 1's gravity_reference_55g.json")
    ap.add_argument("--out", required=True, help="folder for test1_part1.json (outside the repository)")
    ap.add_argument("--settle-steps", type=int, default=600, help="sim steps to settle at each pose")
    ap.add_argument("--sample-steps", type=int, default=60, help="sim steps averaged after settling")
    ap.add_argument("--no-self-collisions", action="store_true",
                    help="turn the links' self-collisions off. In this build the arm does not move with them off "
                         "(diag 11-12 22:10), so the default is on")
    args = ap.parse_args(argv)

    import simfoundry  # noqa: E402  (after the sys.path insert, on purpose)

    sim_file = Path(simfoundry.__file__).resolve()
    if WORKTREE not in sim_file.parents:
        print(f"refused: simfoundry comes from {sim_file}, not from the worktree {WORKTREE}", flush=True)
        return 3

    import omnigibson as og  # boots Kit: this is the GPU part
    import simfoundry.robots  # noqa: F401  (registers ElRobot with OmniGibson)
    import torch as th
    from omnigibson.macros import gm

    result = {
        "time": time.strftime("%F %T"),
        "omnigibson_file": og.__file__,
        "omnigibson_version": og.__version__,
        "simfoundry_file": str(sim_file),
        "usd": str(Path(args.usd).resolve()),
        "physics_dt_s": 1.0 / gm.DEFAULT_PHYSICS_FREQ,
        "self_collisions": not args.no_self_collisions,
    }
    print(f"omnigibson.__file__ = {og.__file__}  simfoundry.__file__ = {sim_file}", flush=True)

    cfg = {
        "scene": {"type": "Scene"},
        "robots": [
            {
                "type": "ElRobot",
                "name": "elrobot",
                "usd_path": str(Path(args.usd).resolve()),
                "obs_modalities": ["proprio"],
                "action_type": "continuous",
                "self_collisions": not args.no_self_collisions,
            }
        ],
    }
    env = og.Environment(configs=cfg)
    env.reset()
    robot = env.robots[0]

    joints = robot.joints  # name -> joint prim; each has the DOF index it drives
    names = list(joints.keys())
    dof = {name: int(joints[name].dof_indices[0]) for name in names}
    n_dof = len(names)
    result["n_dof"] = n_dof
    result["joint_names"] = names
    result["joints"] = {}
    for name in names:
        j = joints[name]
        result["joints"][name] = {
            "dof": dof[name],
            "lower_limit": float(j.lower_limit),
            "upper_limit": float(j.upper_limit),
            "max_effort": float(j.max_effort),
            "max_velocity": float(j.max_velocity),
            "stiffness": float(j.stiffness),
            "damping": float(j.damping),
        }
        print(f"joint {name}: dof {dof[name]}, limits [{j.lower_limit:.4f}, {j.upper_limit:.4f}], "
              f"max_effort {j.max_effort:.3f}, max_velocity {j.max_velocity:.4f}", flush=True)
    missing = [n for n in ARM + FINGERS if n not in dof]
    if missing or n_dof != 9:
        raise SystemExit(f"unexpected joint set: n_dof={n_dof}, missing={missing}")

    # masses: PhysX's own numbers, per link
    link_masses = {name: float(link.mass) for name, link in robot.links.items()}
    result["link_mass_kg"] = link_masses
    result["tool_frame_mass_kg"] = link_masses.get("tool_frame")
    result["arm_total_mass_kg"] = float(sum(link_masses.values()))
    result["arm_total_mass_expected_kg"] = MASS_CHECK_KG
    print(f"tool_frame mass (PhysX): {result['tool_frame_mass_kg']} kg", flush=True)
    print(f"arm total mass (PhysX): {result['arm_total_mass_kg']:.6f} kg (expected {MASS_CHECK_KG})", flush=True)

    def hold(q7, label):
        """Holds the arm at q7 (fingers open) with its drives, settles, and returns the averaged joint values."""
        full = th.zeros(n_dof)
        for name, value in zip(ARM, q7):
            full[dof[name]] = float(value)
        robot.set_joint_positions(full, drive=False)
        robot.set_joint_positions(full, drive=True)
        for _ in range(args.settle_steps):
            og.sim.step()
        eff_sum = th.zeros(n_dof)
        pos_sum = th.zeros(n_dof)
        for _ in range(args.sample_steps):
            og.sim.step()
            eff_sum += robot.get_joint_efforts().float()
            pos_sum += robot.get_joint_positions().float()
        eff = (eff_sum / args.sample_steps).tolist()
        pos = (pos_sum / args.sample_steps).tolist()
        print(f"{label}: measured efforts (arm) {[round(eff[dof[n]], 4) for n in ARM]}", flush=True)
        return eff, pos

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    result["gravity"] = {}
    for label, pose in reference["poses"].items():
        q7 = pose["q"]
        ref = pose["g_no_knife"]
        eff, pos = hold(q7, label)
        measured = [eff[dof[n]] for n in ARM]
        sag = [pos[dof[n]] - q for n, q in zip(ARM, q7)]
        errors = {}
        for convention, sign in (("as_measured", 1.0), ("negated", -1.0)):
            diff = [sign * m - r for m, r in zip(measured, ref)]
            scale = max(abs(r) for r in ref) or 1.0
            errors[convention] = {
                "diff_nm": _floats(diff),
                "max_abs_diff_nm": max(abs(d) for d in diff),
                "max_abs_diff_pct_of_largest_reference": 100.0 * max(abs(d) for d in diff) / scale,
            }
        best = min(errors, key=lambda c: errors[c]["max_abs_diff_nm"])
        result["gravity"][label] = {
            "q_target": _floats(q7),
            "q_sag_rad": _floats(sag),
            "max_sag_deg": max(abs(s) for s in sag) * 180.0 / math.pi,
            "measured_nm": _floats(measured),
            "reference_nm": _floats(ref),
            "errors": errors,
            "matching_convention": best,
        }
        print(f"{label}: best convention {best}, max diff {errors[best]['max_abs_diff_nm']:.4f} N*m "
              f"({errors[best]['max_abs_diff_pct_of_largest_reference']:.2f} % of the largest reference torque), "
              f"max sag {result['gravity'][label]['max_sag_deg']:.3f} deg", flush=True)

    # gripper close: nothing between the fingers
    hold([0.0] * 7, "gripper close: arm at zero pose")
    close = th.zeros(n_dof)
    for name in ARM:
        close[dof[name]] = 0.0
    for name in FINGERS:
        close[dof[name]] = FINGER_CLOSE[name]
    robot.set_joint_positions(close, drive=True)
    peak_speed = 0.0
    trace = []
    for step in range(300):
        og.sim.step()
        vel = robot.get_joint_velocities().float()
        peak_speed = max(peak_speed, max(abs(float(vel[dof[n]])) for n in FINGERS))
        if step % 30 == 0:
            pos = robot.get_joint_positions().float()
            trace.append({n: float(pos[dof[n]]) for n in FINGERS})
    final_eff = robot.get_joint_efforts().float()
    result["gripper_close"] = {
        "peak_finger_speed_m_s": peak_speed,
        "speed_cap_m_s": FINGER_SPEED_CAP,
        "final_finger_positions_m": {n: float(robot.get_joint_positions()[dof[n]]) for n in FINGERS},
        "final_finger_efforts_n": {n: float(final_eff[dof[n]]) for n in FINGERS},
        "trace_every_30_steps": trace,
    }
    print(f"gripper close: peak finger speed {peak_speed:.4f} m/s (cap {FINGER_SPEED_CAP}), "
          f"final finger efforts {result['gripper_close']['final_finger_efforts_n']}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test1_part1.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'test1_part1.json'}", flush=True)
    og.shutdown()
    return 0


if __name__ == "__main__":
    # the same failure rule as import_elrobot.py: Kit turns an exception into status 0, so the status is set here
    try:
        status = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
