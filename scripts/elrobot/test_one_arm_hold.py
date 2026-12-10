# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test 1 (one ElRobot arm), hold part (coder 2, 2026-11-12; commands through the controller from 2026-11-13). Runs in Kit:
put it under gpu_run.sh.

For each reference pose (P0, P1, P2 of research 1) and each case (no knife; the 0.18 kg knife block as a point mass at its
centroid on Gripper_Base_v1_1, the wrist-fixed knife):
  - the arm target is sent through its controller (JointController, absolute joint targets, no delta; action_normalize off),
    which deploys the target at every physics step (controllable_object.py, step). A target written with
    set_joint_positions(drive=True) is overwritten by the controller's own command at the next step, so the hold cannot be
    set that way;
  - the arm settles for --settle-steps (10 s at 120 Hz by default: the drive converges in seconds, not in 0.06 s);
  - the joint angle error (rad) and the tool-frame position error (mm) are measured against the pose itself, averaged over
    the last --sample-steps window; the reference tool position is read with the joints set exactly to the pose (one step);
  - the drift of every joint between the two last windows (rad/s) is recorded, so a window that is still moving is visible;
  - the measured joint efforts are averaged and compared with research 1's CPU values, both as the reference and corrected
    for the gripper gear, which has 1e-6 kg in PhysX instead of 2.48 g (research 1's deltas, no-knife case only);
  - the gains, effort limits, controller class and each link's gravity flag are recorded.

The knife point mass is added to the link's mass and centre of mass after load, and the original values are restored after
the knife case. Writes test1_hold.json to --out.

Usage (under the GPU lock, from the worktree):
  gpu_run.sh --what "elrobot test1 hold" --max-min 25 -- env LD_LIBRARY_PATH=/path/to/work/compat_libs/lib \\
    /path/to/miniforge3/envs/simfoundry/bin/python -I -B scripts/elrobot/test_one_arm_hold.py \\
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
FINGERS = ["rev_motor_08_1", "rev_motor_08_2"]
KNIFE_MASS_KG = 0.18
KNIFE_CENTROID_IN_GRIPPER_BASE = [0.000334, 0.115668, -0.09779]  # research 1's point, metres, in Gripper_Base_v1_1
GEAR_DELTA_NM = {  # research 1: torques change when the gear is 1e-6 kg instead of 2.48 g (no knife), new minus reference
    "P0 zero pose (arm straight out along +y)": [0.0, 0.00647, 0.00649, 0.00559, 0.0, 0.00254, 0.0],
    "P1 fixed knife, cut 0.14 m ahead, 30 mm above board": [0.0, 0.00234, 0.00203, 0.00217, 0.00092, -0.00057, 0.0],
    "P2 fixed knife, cut 0.18 m ahead, 30 mm above board": [0.0, 0.00333, 0.00237, 0.00235, 0.00099, -0.00049, 0.0],
}
TOOL_FRAME = "tool_frame"


def _floats(values):
    return [float(v) for v in values]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Test 1 hold part: gravity torques and hold error at the reference poses.")
    ap.add_argument("--usd", required=True)
    ap.add_argument("--reference", required=True, help="research 1's gravity_reference_55g.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--settle-steps", type=int, default=1200, help="10 s at 120 Hz")
    ap.add_argument("--sample-steps", type=int, default=60)
    args = ap.parse_args(argv)
    if args.settle_steps <= 2 * args.sample_steps:
        ap.error("--settle-steps must leave room for two sample windows")

    import simfoundry  # noqa: E402  (after the sys.path insert, on purpose)

    sim_file = Path(simfoundry.__file__).resolve()
    if WORKTREE not in sim_file.parents:
        print(f"refused: simfoundry comes from {sim_file}, not from the worktree {WORKTREE}", flush=True)
        return 3

    import omnigibson as og
    import simfoundry.robots  # noqa: F401  (registers ElRobot)
    import torch as th
    from omnigibson.macros import gm

    result = {
        "time": time.strftime("%F %T"),
        "omnigibson_file": og.__file__,
        "omnigibson_version": og.__version__,
        "simfoundry_file": str(sim_file),
        "usd": str(Path(args.usd).resolve()),
        "physics_dt_s": 1.0 / gm.DEFAULT_PHYSICS_FREQ,
        "link_gravity": "on (OmniGibson default off, re-enabled by the ElRobot class: keep_gravity=True)",
        "settle_steps": args.settle_steps,
        "sample_steps": args.sample_steps,
    }
    cfg = {
        "scene": {"type": "Scene"},
        "robots": [{"type": "ElRobot", "name": "elrobot", "usd_path": str(Path(args.usd).resolve()),
                    "obs_modalities": ["proprio"], "action_type": "continuous", "action_normalize": False,
                    "self_collisions": True}],
    }
    env = og.Environment(configs=cfg)
    env.reset()
    robot = env.robots[0]
    joints = robot.joints
    dof = {n: int(joints[n].dof_indices[0]) for n in joints.keys()}
    n_dof = len(dof)

    arm_key = f"arm_{robot.default_arm}"
    arm_idx = robot.controller_action_idx[arm_key]
    assert len(arm_idx) == len(ARM), f"{arm_key} has {len(arm_idx)} action slots, expected {len(ARM)}"
    result["arm_controller"] = {"name": robot._controllers[arm_key].__class__.__name__, "action_idx": [int(i) for i in arm_idx]}
    # the controller input limit is removed (OmniGibson default (-1, 1) rad clipped every target beyond 57 deg)
    result["arm_controller"]["command_input_limits"] = "removed (None): the controller input limit (-1, 1) rad is not applied"
    print("arm controller:", result["arm_controller"], flush=True)

    # gains and limits as read back from the physics (not from the code that set them)
    result["drives"] = {
        n: {
            "stiffness": float(joints[n].stiffness), "damping": float(joints[n].damping),
            "max_effort": float(joints[n].max_effort), "max_velocity": float(joints[n].max_velocity),
            "lower_limit": float(joints[n].lower_limit), "upper_limit": float(joints[n].upper_limit),
        }
        for n in ARM + FINGERS
    }
    result["link_gravity_flags"] = {}
    for name, link in robot.links.items():
        try:
            attr = link.prim.GetAttribute("physxRigidBody:disableGravity")
            flag = attr.Get() if attr.IsValid() and attr.HasAuthoredValue() else "not authored (gravity on)"
        except Exception as err:
            flag = f"unreadable: {err!r}"[:120]
        result["link_gravity_flags"][name] = flag
    print("link gravity flags:", result["link_gravity_flags"], flush=True)

    def command(q7):
        """The arm target, sent through the arm's controller (absolute joint targets)."""
        action = th.zeros(robot.action_dim)
        action[arm_idx] = th.tensor(_floats(q7), dtype=th.float)
        robot.apply_action(action)

    def set_pose(q7):
        """The joints set exactly to q7 (no drive), and the controller's target set to q7 as well."""
        full = th.zeros(n_dof)
        for name, value in zip(ARM, q7):
            full[dof[name]] = float(value)
        robot.set_joint_positions(full, drive=False)
        command(q7)

    def tool_position():
        return _floats(robot.links[TOOL_FRAME].get_position())

    def reference_tool(q7):
        """The tool position with the joints set exactly to q7 and the target at q7, after one step: the position the hold
        should give (one step is 8 ms, so the sag in it is negligible)."""
        set_pose(q7)
        og.sim.step()
        return tool_position()

    def hold(q7):
        set_pose(q7)
        for _ in range(args.settle_steps - 2 * args.sample_steps):
            og.sim.step()

        def window():
            eff_sum, pos_sum, tool_sum = th.zeros(n_dof), th.zeros(n_dof), [0.0, 0.0, 0.0]
            for _ in range(args.sample_steps):
                og.sim.step()
                eff_sum += robot.get_joint_efforts().float()
                pos_sum += robot.get_joint_positions().float()
                tool = tool_position()
                tool_sum = [a + b for a, b in zip(tool_sum, tool)]
            n = args.sample_steps
            return eff_sum / n, pos_sum / n, [v / n for v in tool_sum]

        _, pos_before, _ = window()
        eff, pos, tool = window()
        # the centres of the two windows are sample_steps apart
        drift = (pos - pos_before) / (args.sample_steps * (1.0 / gm.DEFAULT_PHYSICS_FREQ))
        return eff.tolist(), pos.tolist(), tool, drift.tolist()

    reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))

    base = robot.links["Gripper_Base_v1_1"]
    original_mass = float(base.mass)
    original_com = base.center_of_mass.clone() if hasattr(base.center_of_mass, "clone") else base.center_of_mass

    def run_case(case, with_knife):
        out = {}
        for label, pose in reference["poses"].items():
            q7 = pose["q"]
            ref_key = "g_knife" if with_knife else "g_no_knife"
            ref_torque = pose[ref_key]
            tool_ref = reference_tool(q7)
            eff, pos, tool, drift = hold(q7)
            measured = [eff[dof[n]] for n in ARM]
            angle_err = [pos[dof[n]] - q for n, q in zip(ARM, q7)]
            tool_err_mm = [1000.0 * (a - b) for a, b in zip(tool, tool_ref)]
            drift_arm = [drift[dof[n]] for n in ARM]
            entry = {
                "q_target_rad": _floats(q7),
                "joint_angle_error_rad": _floats(angle_err),
                "max_joint_angle_error_deg": max(abs(e) for e in angle_err) * 180.0 / math.pi,
                "drift_rad_per_s": _floats(drift_arm),
                "max_abs_drift_deg_per_s": max(abs(d) for d in drift_arm) * 180.0 / math.pi,
                "tool_reference_m": _floats(tool_ref),
                "tool_held_m": _floats(tool),
                "tool_position_error_mm": _floats(tool_err_mm),
                "tool_error_norm_mm": math.sqrt(sum(e * e for e in tool_err_mm)),
                "measured_nm": _floats(measured),
                "reference_nm": _floats(ref_torque),
                "diff_vs_reference_nm": _floats([m - r for m, r in zip(measured, ref_torque)]),
            }
            if not with_knife:
                delta = GEAR_DELTA_NM[label]
                corrected = [r + d for r, d in zip(ref_torque, delta)]
                entry["reference_with_gear_1e-6_nm"] = _floats(corrected)
                entry["diff_vs_gear_corrected_nm"] = _floats([m - c for m, c in zip(measured, corrected)])
            out[label] = entry
            print(f"[{case}] {label}: max angle error {entry['max_joint_angle_error_deg']:.4f} deg, tool error "
                  f"{entry['tool_error_norm_mm']:.3f} mm, drift {entry['max_abs_drift_deg_per_s']:.4f} deg/s, "
                  f"angle error deg {[round(e * 180.0 / math.pi, 3) for e in angle_err]}, "
                  f"measured {[round(m, 4) for m in measured]}", flush=True)
        return out

    result["no_knife"] = run_case("no knife", with_knife=False)

    # knife: the block's mass and centre of mass added to the gripper base, the same way as research 1's point mass
    knife_k = th.tensor(KNIFE_CENTROID_IN_GRIPPER_BASE, dtype=th.float)
    com0 = th.tensor(_floats(original_com), dtype=th.float).reshape(-1)
    new_mass = original_mass + KNIFE_MASS_KG
    new_com = (original_mass * com0 + KNIFE_MASS_KG * knife_k) / new_mass
    base.mass = new_mass
    base.center_of_mass = new_com.reshape(1, 3)
    result["knife_point_mass"] = {
        "mass_before_kg": original_mass, "mass_after_kg": float(base.mass),
        "com_before_m": _floats(com0), "com_after_m": _floats(new_com),
    }
    print("knife mass set:", result["knife_point_mass"], flush=True)
    result["with_knife"] = run_case("knife 0.18 kg", with_knife=True)
    base.mass = original_mass
    base.center_of_mass = original_com.reshape(1, 3) if hasattr(original_com, "reshape") else original_com

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test1_hold.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'test1_hold.json'}", flush=True)
    og.shutdown()
    return 0


if __name__ == "__main__":
    try:
        status = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
