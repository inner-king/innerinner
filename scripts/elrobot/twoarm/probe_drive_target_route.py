# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe: does the drive hold where variant 4 sends it? (coder 2, 2026-11-14). Written for the code lead's review; not run
until the GO.

Background: the refused p0c settle held the arms with the feedforward folded into the drive target (target = g / kp, no effort
on the arm joints), and the static offsets it reached (left joint 3 at +4.6 deg) need more than the drive can give. The
stiffness probe measured kp = 74-85 N·m/rad on every arm joint, so the question is the target path.

Configurations: C, the runner's scene (the same environment with its three cameras, both arms at the runner's RIGHT and LEFT,
the table, the two pedestals, the board, the cucumber, and the knife attached to the right Gripper_Base by the runtime fixed
joint with the attachment filters, as episode_1b.py does); A, the left arm alone in the bare scene, where the 11-13 mystery
came from. The code lead's order: A first (with the effort sweep below), then C.

Variants (each run for both arms, from a teleport to the zero pose with zero targets and zero velocities, until the arms are
at rest: the last 10 steps' finite-difference speed under 1e-3 rad/s on every arm joint, 120 to 1200 steps). g is the gravity
feedforward (the knife's term added for the right arm in C), as the runner computes it at every physics step:
  R_eff       efforts g on the arm joints; target 0            (the earlier, effort way: expected q = 0)
  R_tgt       no arm efforts (jaws zero); target g / kp        (variant 4: expected q = 0)
  R_pd        no arm efforts; target 0                         (the drive alone: expected q = -g / kp)
  R_both      efforts g; target g / kp                         (the feedforward counted twice: expected q = g / kp)
  R_tgt_full  as R_tgt, but zero efforts on all nine DOFs      (does the jaws-only call matter?)
  R_jc        the 11-13 controller path (jc_command): apply_action with the zero target, no efforts; expected q = -g / kp

Sweep (configuration A only, after the variants): the effort path holds the zero pose, and an external torque E is added on
joints 1 to 4 through the effort channel, for E in SWEEP_E. A static displacement x(E) = E / kp (linear) means the drive
counters E; a run that does not rest within MAX_STEPS, or stops at a joint limit, is a runaway, and the last speed and
position are recorded. Joint 1 is the control: its earlier stiffness probe held 2.94 N·m.

Read-backs at the end of each variant: the view's position targets (get_dof_position_targets), applied efforts and measured
efforts (get_applied_joint_efforts, get_measured_joint_efforts), and the target read back through the joint API.
Gripper jaw targets are the runner's hold values (right gear closed, left gear 0) in every variant.

Recorded per variant and arm: the steps and whether the arm is at rest; the joint positions at the end; the residual to the zero
target in degrees; the expected q under the model (from g at the zero pose); the target written at the last step and the
target read back from the articulation view (or the error text); the positions of the first 60 steps every 10 steps; and the
contacts of every link at the end (body names and normal and total force), which in C include the knife.

Usage:
  probe_drive_target_route.py run --config C|A --out DIR/C.json   (one GPU job, under gpu_run.sh)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import effort_model  # noqa: E402  (kp, the stall limit)
import knife_feedforward  # noqa: E402  (the knife's weight term, as the runner uses it)

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))  # the simfoundry package: python -I does not add the script's directory or the cwd
USD3 = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda')
KNIFE_USD = ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda'
))
CUC_USD = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/cut_once/assets/cucumber/cucumber.usda')
T_G_KNIFE_JSON = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json')
RIGHT = [0.10, 0.0, 0.0]
LEFT = [-0.10, 0.0, 0.0]
CUC_CENTRE = [0.0, 0.16, -0.04]
CUC_QUAT = Rot.from_matrix(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])).as_quat()  # axis z -> y, as the runner
GEAR_M_PER_RAD = 0.0115
GEAR_CLOSED = 2.2028
IMG = 224
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
JAWS = ["rev_motor_08_1", "rev_motor_08_2"]
KP = effort_model.ARM_KP_NM_PER_RAD
REST_SPEED_RAD_S = 1e-3
REST_WINDOW = 10
MIN_STEPS = 120
MAX_STEPS = 1200
TRACE_STEPS = 60
VARIANTS = {
    "R_eff": {"arm_effort": "g", "arm_target": "zero", "jaw_effort": "jaws"},
    "R_tgt": {"arm_effort": "none", "arm_target": "g_kp", "jaw_effort": "jaws"},
    "R_pd": {"arm_effort": "none", "arm_target": "zero", "jaw_effort": "jaws"},
    "R_both": {"arm_effort": "g", "arm_target": "g_kp", "jaw_effort": "jaws"},
    "R_tgt_full": {"arm_effort": "none", "arm_target": "g_kp", "jaw_effort": "all9"},
    "R_jc": {"arm_effort": "none", "arm_target": "zero", "jaw_effort": "none"},  # the 11-13 controller path (see jc_command)
}
SWEEP_JOINTS = ["rev_motor_01", "rev_motor_02", "rev_motor_03", "rev_motor_04"]
SWEEP_E = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.6, -0.3, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0]  # N·m, external, on one joint


def jaw_targets(gear):
    j = GEAR_M_PER_RAD * float(gear)
    return [-j, j]


def positions(a):
    r = a["robot"]
    return np.array([float(r.get_joint_positions().float()[a["dof"][n]]) for n in ARM])


def feedforward(a):
    """The gravity feedforward of the arm's seven joints, as the runner computes it: PhysX's generalized gravity, plus the
    knife's weight for the right arm (knife_feedforward.knife_gravity_term)."""
    r = a["robot"]
    g_all = r._articulation_view.get_generalized_gravity_forces()[0]
    g = np.array([float(g_all[a["dof"][n]]) for n in ARM])
    if a["knife"]:
        _, q_G = r.links["Gripper_Base_v1_1"].get_position_orientation()
        g = g + np.array(knife_feedforward.knife_gravity_term(r._articulation_view, [a["dof"][n] for n in ARM],
                                                              gripper_base_quat_xyzw=[float(v) for v in q_G]))
    return g


def teleport(a, th):
    t = th.tensor([[*np.zeros(7), *jaw_targets(a["gear"])]], dtype=th.float)
    a["robot"].set_joint_positions(t, indices=a["idx9"], drive=True)
    a["robot"].set_joint_positions(t, indices=a["idx9"], drive=False)
    a["robot"].set_joint_velocities(th.zeros_like(t), indices=a["idx9"], drive=False)


def apply(a, mode, th):
    """One physics step's drive commands for one arm, as the variant defines them. Returns the arm target written."""
    spec = VARIANTS[mode]
    g = feedforward(a)
    tgt = np.zeros(7) if spec["arm_target"] == "zero" else g / KP
    a["robot"].set_joint_positions(th.tensor([[*tgt, *jaw_targets(a["gear"])]], dtype=th.float), indices=a["idx9"], drive=True)
    if spec["jaw_effort"] == "all9":
        arm_eff = g if spec["arm_effort"] == "g" else np.zeros(7)
        a["robot"].set_joint_efforts(th.tensor([[*arm_eff, 0.0, 0.0]], dtype=th.float), indices=a["idx9"])
    elif spec["arm_effort"] == "g":
        a["robot"].set_joint_efforts(th.tensor([[*g, 0.0, 0.0]], dtype=th.float), indices=a["idx9"])
    else:
        a["robot"].set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=a["idx9"][7:])
    return tgt


def jc_command(a, th):
    """The arm target through the controller, as scripts/elrobot/test_one_arm_hold.py sends it (2026-11-13): an action vector
    with the arm's slots set to the target, then apply_action; the controller deploys it on the next step. The target is the
    zero pose; the finger slots stay zero, as in that test."""
    r = a["robot"]
    action = th.zeros(r.action_dim)
    action[r.controller_action_idx[f"arm_{r.default_arm}"]] = th.zeros(7)
    r.apply_action(action)
    return np.zeros(7)


def read_view(a, method):
    """An articulation-view reading for the arm and jaw DOFs, or the error text if the method is not available."""
    try:
        v = getattr(a["robot"]._articulation_view, method)()
        v = v[0] if len(v.shape) == 2 else v
        return {n: round(float(v[a["dof"][n]]), 7) for n in ARM + JAWS}
    except Exception as e:  # noqa: BLE001 - recorded, not raised
        return f"unavailable: {type(e).__name__}: {str(e)[:120]}"


def read_targets(a):
    try:
        t = a["robot"]._articulation_view.get_joint_position_targets()
        t = t[0] if len(t.shape) == 2 else t
        return [float(t[a["dof"][n]]) for n in ARM]
    except Exception as e:  # noqa: BLE001 - a read-back that is not available is recorded, not raised
        return f"unavailable: {type(e).__name__}: {str(e)[:160]}"


def contacts(links, dt):
    """The contacts of each link in a dict (name -> link) in the last physics step: body names, normal and total force."""
    out = []
    for lname, link in links.items():
        try:
            cl = link.contact_list()
        except Exception as e:  # noqa: BLE001
            out.append({"link": lname, "error": f"{type(e).__name__}: {str(e)[:120]}"})
            continue
        for c in cl:
            imp = np.array([float(v) for v in c.impulse])
            nrm = np.array([float(v) for v in c.normal])
            dtc = float(c.dt) if float(c.dt) > 0 else dt
            out.append({"link": lname, "body0": "/".join(str(c.body0).split("/")[-2:]),
                        "body1": "/".join(str(c.body1).split("/")[-2:]),
                        "normal_N": round(float(abs(nrm @ imp)) / dtc, 4), "total_N": round(float(np.linalg.norm(imp)) / dtc, 4)})
    return out


def run_variant(og, th, arms, mode, dt, knife_link=None):
    for a in arms:
        teleport(a, th)
        # the efforts of the variant before stay in PhysX: clear all nine DOFs first, so R_pd and R_tgt start with no effort
        a["robot"].set_joint_efforts(th.zeros((1, 9), dtype=th.float), indices=a["idx9"])
    if mode == "R_jc":  # the controller deploys its command only while control is enabled (controllable_object.py, step)
        for a in arms:
            a["robot"].control_enabled = True
    g0 = {a["name"]: feedforward(a) for a in arms}
    prev = {a["name"]: positions(a) for a in arms}
    trace = [{"step": 0, **{a["name"]: prev[a["name"]].round(6).tolist() for a in arms}}]
    speeds, steps, last_tgt = [], 0, {}
    while True:
        if mode == "R_jc":  # the controller path: one call of og.sim.step(), timed by the simulator's clock
            for a in arms:
                last_tgt[a["name"]] = jc_command(a, th)
            t0 = float(og.sim.current_time)
            og.sim.step()
            dt_call = float(og.sim.current_time) - t0
        else:
            for a in arms:
                last_tgt[a["name"]] = apply(a, mode, th)
            og.sim.step_physics()
            dt_call = dt
        steps += 1
        cur = {a["name"]: positions(a) for a in arms}
        speeds.append(np.concatenate([np.abs(cur[k] - prev[k]) / dt_call for k in cur]))
        prev = cur
        if steps <= TRACE_STEPS and steps % 10 == 0:
            trace.append({"step": steps, **{k: v.round(6).tolist() for k, v in cur.items()}})
        at_rest = bool(np.max(speeds[-REST_WINDOW:]) < REST_SPEED_RAD_S)
        if (steps >= MIN_STEPS and at_rest) or steps >= MAX_STEPS:
            break
    if mode == "R_jc":  # back to the bare hold for the read-backs and the variants after it
        for a in arms:
            a["robot"].control_enabled = False
    rec = {"steps": steps, "at_rest": at_rest, "trace_first_60_steps": trace, "arms": {}}
    for a in arms:
        q = cur[a["name"]]
        pred = np.zeros(7) if mode in ("R_eff", "R_tgt", "R_tgt_full") else (
            g0[a["name"]] / KP if mode == "R_both" else -g0[a["name"]] / KP)  # R_pd and R_jc: the drive alone sags by g / kp
        rd = read_targets(a)
        wr = last_tgt[a["name"]]
        rec["arms"][a["name"]] = {
            "q_rad": np.round(q, 7).tolist(), "residual_deg": np.round(-np.degrees(q), 4).tolist(),
            "pred_q_rad_model": np.round(pred, 7).tolist(), "g_at_zero_N_m": np.round(g0[a["name"]], 4).tolist(),
            "target_written_last_rad": np.round(wr, 7).tolist(),
            "target_read_back_rad": rd if isinstance(rd, str) else np.round(rd, 7).tolist(),
            "target_readback_minus_written_max_rad": (None if isinstance(rd, str)
                                                      else round(float(np.max(np.abs(np.asarray(rd) - wr))), 7)),
            "view_dof_position_targets": read_view(a, "get_dof_position_targets"),
            "view_applied_efforts": read_view(a, "get_applied_joint_efforts"),
            "view_measured_efforts": read_view(a, "get_measured_joint_efforts"),
            "contacts_at_end": contacts(a["robot"].links, dt),
        }
    if knife_link is not None:
        rec["knife_contacts_at_end"] = contacts({"knife_root": knife_link}, dt)
    return rec


def run_sweep(og, th, arms, dt):
    """Configuration A's effort sweep. The effort path holds the zero pose (efforts g, targets zero), and an external torque E
    is added on one joint through the effort channel. While the drive can counter E, the static displacement is E / kp; past
    the drive's effective limit the joint runs away, which shows as no rest after MAX_STEPS or as a stop at the joint limit."""
    a = arms[0]
    out = {}
    for jn in SWEEP_JOINTS:
        k = ARM.index(jn)
        lo, hi = float(a["robot"].joints[jn].lower_limit), float(a["robot"].joints[jn].upper_limit)
        rows = []
        for E in SWEEP_E:
            teleport(a, th)
            ext = np.zeros(7)
            ext[k] = E
            prev, speeds, steps = positions(a), [], 0
            while True:
                g = feedforward(a)
                a["robot"].set_joint_positions(th.tensor([[*np.zeros(7), *jaw_targets(a["gear"])]], dtype=th.float),
                                               indices=a["idx9"], drive=True)
                a["robot"].set_joint_efforts(th.tensor([[*(g + ext), 0.0, 0.0]], dtype=th.float), indices=a["idx9"])
                og.sim.step_physics()
                steps += 1
                cur = positions(a)
                speeds.append(np.abs(cur - prev) / dt)
                prev = cur
                at_rest = bool(np.max(speeds[-REST_WINDOW:]) < REST_SPEED_RAD_S)
                if (steps >= MIN_STEPS and at_rest) or steps >= MAX_STEPS:
                    break
            x = float(cur[k])
            rows.append({"E_N_m": E, "x_rad": round(x, 7), "x_linear_pred_rad": round(E / KP, 7),
                         "at_rest": at_rest, "at_joint_limit": bool(x <= lo + 1e-3 or x >= hi - 1e-3),
                         "steps": steps, "speed_last_rad_s": round(float(np.max(speeds[-1])), 7),
                         "q_final_deg": np.round(np.degrees(cur), 4).tolist()})
            print(jn, "E", E, "x", round(x, 5), "rest", at_rest, "steps", steps, flush=True)
        out[jn] = {"joint_limits_rad": [lo, hi], "rows": rows}
    return out


def build(og, th, cfg, out_dir):
    from omnigibson.macros import gm
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject
    import omnigibson.lazy as lazy
    import simfoundry.robots  # noqa: F401
    from simfoundry.cutting import rule

    ident = th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float)
    robot_spec = {"type": "ElRobot", "obs_modalities": ["proprio"], "action_type": "continuous",
                  "action_normalize": False, "self_collisions": True, "usd_path": USD3}
    if cfg == "A":
        env = og.Environment(configs={"scene": {"type": "Scene", "use_floor_plane": False},
                                      "robots": [dict(robot_spec, name="left_arm")]})
        env.reset()
        names = ["left_arm"]
        by = {r.name: r for r in env.robots}
        scene, knife, cut_rule = None, None, None
    else:
        gm.ENABLE_TRANSITION_RULES = True  # as the runner: before the scene loads, the rule is a transition rule
        out_dir.mkdir(parents=True, exist_ok=True)
        rule.configure(pieces_dir=str(out_dir / "pieces"))
        cams = [{"sensor_type": "VisionSensor", "name": n, "modalities": ["rgb"],
                 "sensor_kwargs": {"image_height": IMG, "image_width": IMG, "clipping_range": [0.01, 20.0]},
                 "position": [0.0, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0]}
                for n in ("front", "wrist_left", "wrist_right")]
        env = og.Environment(configs={"env": {"external_sensors": cams}, "scene": {"type": "Scene", "use_floor_plane": False},
                                      "robots": [dict(robot_spec, name="right_arm"), dict(robot_spec, name="left_arm")]})
        env.reset()
        scene = env.scene
        cut_rule = rule.get_cutting_rule(scene)
        assert cut_rule is not None, "the cutting rule is not registered"
        by = {r.name: r for r in env.robots}
        right, left = by["right_arm"], by["left_arm"]
        for r, pos in ((right, RIGHT), (left, LEFT)):
            r.set_position_orientation(position=th.tensor(pos, dtype=th.float), orientation=ident)
        table = PrimitiveObject(name="table", primitive_type="Cube", scale=[1.2, 1.0, 0.16], fixed_base=True)
        ped_r = PrimitiveObject(name="pedestal_right", primitive_type="Cube", scale=[0.10, 0.068, 0.08], fixed_base=True)
        ped_l = PrimitiveObject(name="pedestal_left", primitive_type="Cube", scale=[0.10, 0.068, 0.08], fixed_base=True)
        board = PrimitiveObject(name="board", primitive_type="Cube", scale=[0.30, 0.26, 0.02], fixed_base=True)
        cuc = USDObject(name="cucumber", usd_path=CUC_USD, fixed_base=False,
                        cutting={"role": "cuttable", "force_per_mm_n": 0.5})
        knife = USDObject(name="knife", usd_path=KNIFE_USD, fixed_base=False, cutting={"role": "knife", "blade": "blade"})
        for o in (table, ped_r, ped_l, board, cuc, knife):
            scene.add_object(o)
        og.sim.step()
        table.set_position_orientation(position=th.tensor([0.0, 0.2, -0.16], dtype=th.float), orientation=ident)
        ped_r.set_position_orientation(position=th.tensor([0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
        ped_l.set_position_orientation(position=th.tensor([-0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
        board.set_position_orientation(position=th.tensor([0.0, 0.18, -0.07], dtype=th.float), orientation=ident)
        cuc.set_position_orientation(position=th.tensor(CUC_CENTRE, dtype=th.float), orientation=th.tensor(CUC_QUAT, dtype=th.float))
        cuc.root_link.mass = 0.24
        scene.transition_rule_api.refresh_all_rules()
        names = ["right_arm", "left_arm"]
        for r in (right, left):
            r.control_enabled = False
        # the knife, as episode_1b.py lines 354-377: teleport, 30 steps, the knife at Gripper_Base x T, the fixed joint, the filters
        T_G = np.array(json.load(open(T_G_KNIFE_JSON))["T_G_knife"])
        arms_tmp = [{"robot": right, "dof": {n: int(right.joints[n].dof_indices[0]) for n in right.joints.keys()},
                     "gear": GEAR_CLOSED},
                    {"robot": left, "dof": {n: int(left.joints[n].dof_indices[0]) for n in left.joints.keys()}, "gear": 0.0}]
        for a in arms_tmp:
            a["idx9"] = th.tensor([a["dof"][n] for n in ARM + JAWS], dtype=th.long)
            teleport(a, th)
        for _ in range(30):
            og.sim.step_physics()
        gp, gq = right.links["Gripper_Base_v1_1"].get_position_orientation()
        M = np.eye(4)
        M[:3, :3] = Rot.from_quat([float(v) for v in gq]).as_matrix()
        M[:3, 3] = [float(v) for v in gp]
        K_world = M @ T_G
        kq = Rot.from_matrix(K_world[:3, :3]).as_quat()
        knife.set_position_orientation(position=th.tensor(K_world[:3, 3], dtype=th.float), orientation=th.tensor(kq, dtype=th.float))
        og.sim.step_physics()
        fj = lazy.pxr.UsdPhysics.FixedJoint.Define(og.sim.stage, "/World/knife_wrist_fixed_joint")
        fj.CreateBody0Rel().SetTargets([lazy.pxr.Sdf.Path(right.links["Gripper_Base_v1_1"].prim_path)])
        fj.CreateBody1Rel().SetTargets([lazy.pxr.Sdf.Path(knife.root_link.prim_path)])
        fj.CreateLocalPos0Attr().Set(lazy.pxr.Gf.Vec3f(*[float(v) for v in T_G[:3, 3]]))
        qT = Rot.from_matrix(T_G[:3, :3]).as_quat()
        fj.CreateLocalRot0Attr().Set(lazy.pxr.Gf.Quatf(float(qT[3]), float(qT[0]), float(qT[1]), float(qT[2])))
        fj.CreateLocalPos1Attr().Set(lazy.pxr.Gf.Vec3f(0, 0, 0))
        fj.CreateLocalRot1Attr().Set(lazy.pxr.Gf.Quatf(1, 0, 0, 0))
        frel = lazy.pxr.UsdPhysics.FilteredPairsAPI.Apply(
            og.sim.stage.GetPrimAtPath(knife.root_link.prim_path)).GetFilteredPairsRel()
        for jn in ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"):
            frel.AddTarget(lazy.pxr.Sdf.Path(right.links[jn].prim_path))
        for _ in range(10):
            og.sim.step_physics()
    arms = []
    for name in names:
        r = by[name]
        r.control_enabled = False
        dof = {n: int(r.joints[n].dof_indices[0]) for n in r.joints.keys()}
        gear = GEAR_CLOSED if name == "right_arm" and cfg == "C" else 0.0
        arms.append({"robot": r, "name": name, "dof": dof, "gear": gear, "knife": name == "right_arm" and cfg == "C",
                     "idx9": th.tensor([dof[n] for n in ARM + JAWS], dtype=th.long)})
    return {"arms": arms, "knife": knife if cfg == "C" else None, "rule": cut_rule if cfg == "C" else None}


def run_config(cfg, out_path):
    import omnigibson as og
    import torch as th

    out = Path(out_path)
    setup = build(og, th, cfg, out.parent)
    arms = setup["arms"]
    knife_link = setup["knife"].root_link if setup["knife"] is not None else None
    dt = float(og.sim.get_physics_dt())
    result = {"config": cfg, "physics_dt_s": dt, "arms": [a["name"] for a in arms], "usd3": USD3,
              "knife_usd": KNIFE_USD if cfg == "C" else None, "cucumber_usd": CUC_USD if cfg == "C" else None,
              "model_kp_N_m_per_rad": KP, "omnigibson_file": og.__file__, "variants": {}}
    for mode in VARIANTS:
        result["variants"][mode] = run_variant(og, th, arms, mode, dt, knife_link)
        r = result["variants"][mode]
        print(mode, "steps", r["steps"], "rest", r["at_rest"],
              {k: round(float(np.max(np.abs(v["residual_deg"]))), 3) for k, v in r["arms"].items()}, flush=True)
    if cfg == "A":  # the sweep is for the bare arm; configuration C runs only the variants
        result["sweep"] = run_sweep(og, th, arms, dt)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    og.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description="drive target route test (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one configuration in the simulator (GPU)")
    r.add_argument("--config", required=True, choices=["C", "A"])
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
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
