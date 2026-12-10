# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-arm cutting layout v4 cuts80 (research 1's file), run in the simulation (coder 2, 2026-11-13). Not part of the repository.

Scene: two no-knife v3 arms (the same asset); the wrist knife attached at runtime to the right Gripper_Base (the same
fixed-joint method verified in probe_runtime_knife.py); table, pedestals, board (top -0.06), cucumber (dia 40, length 200,
axis y, centre (0, 0.16, -0.04), mass 0.24 kg).
Feedforward: the PhysX generalized gravity of each arm's articulation (view.get_generalized_gravity_forces), recomputed each
step at the current configuration, plus the drive (kp 80, kd 5). First a check: that gravity at the zero pose with the knife
matches research 1's v4 knife torque (P0), which tells whether the knife is in the articulation's gravity.
Left arm: held at q_left_grasp (research's grasp), fingers open.
Right arm: zero -> pose 1 -> ... -> pose 12 -> zero, joint-space straight lines (1 s each), held 2 s at each pose.
Recorded per pose: joint error at the end of the hold, the knife's straight-edge midpoint world position (knife frame
x = 0.048 m) against research's target, and the contacts of the last 60 steps. Contacts are grouped by pair; each pair's
force per physics step = sum of impulse / dt over that step's contacts; the record has the per-step series, the window mean,
the window max, and the window sum over steps (all named as such).
argv: no-knife usd, knife usd, layout json, name.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

WORKTREE = Path((os.environ.get("SIMFOUNDRY_REPO", ".") + '/.claude/worktrees/codelead-elrobot-import'))
sys.path.insert(0, str(WORKTREE))
os.environ.setdefault("OMNIGIBSON_HEADLESS", "true")
USD3, KNIFE_USD, LAYOUT, NAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
OUT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/%s.json') % NAME)
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
JAWS = ["rev_motor_08_1", "rev_motor_08_2"]
RIGHT = np.array([0.10, 0.0, 0.0])
LEFT = np.array([-0.10, 0.0, 0.0])
T_G_KNIFE = np.array(json.load(open((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json')))["T_G_knife"])
TAU_V4_P0 = [0.0001, -1.2209, -1.2264, -1.0034, -0.0014, -0.3763, -0.0026]  # research 1 v4 knife, P0
MOVE_STEPS = 120
HOLD_STEPS = 240
RECORD = 60
DT = 1.0 / 120.0
KNIFE_EDGE_X = 0.050  # research 1: the straight edge midpoint along the blade (knife frame)


def mat(pos, quat_xyzw):
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(quat_xyzw).as_matrix()
    M[:3, 3] = pos
    return M


def main():
    import simfoundry
    assert WORKTREE in Path(simfoundry.__file__).resolve().parents
    import omnigibson as og
    import omnigibson.lazy as lazy
    import simfoundry.robots  # noqa: F401
    import torch as th
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject

    lay = json.load(open(LAYOUT))
    q_left = lay["q_left_grasp"]
    poses = lay["right_poses"]
    res = {"name": NAME, "layout": LAYOUT, "layout_note": lay["note"][:200], "omnigibson_file": og.__file__,
           "gravity_check": {}, "poses": []}
    env = og.Environment(configs={"scene": {"type": "Scene", "use_floor_plane": False},
                                  "robots": [
                                      {"type": "ElRobot", "name": "right_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True},
                                      {"type": "ElRobot", "name": "left_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True}]})
    env.reset()
    robots = {r.name: r for r in env.robots}
    right, left = robots["right_arm"], robots["left_arm"]
    ident = th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float)
    right.set_position_orientation(position=th.tensor(RIGHT, dtype=th.float), orientation=ident)
    left.set_position_orientation(position=th.tensor(LEFT, dtype=th.float), orientation=ident)
    for r in (right, left):
        r.control_enabled = False
    table = PrimitiveObject(name="table", primitive_type="Cube", scale=[1.2, 1.0, 0.16], fixed_base=True)
    ped_r = PrimitiveObject(name="pedestal_right", primitive_type="Cube", scale=[0.10, 0.068, 0.08], fixed_base=True)
    ped_l = PrimitiveObject(name="pedestal_left", primitive_type="Cube", scale=[0.10, 0.068, 0.08], fixed_base=True)
    board = PrimitiveObject(name="board", primitive_type="Cube", scale=[0.30, 0.26, 0.02], fixed_base=True)
    cuc = PrimitiveObject(name="cucumber", primitive_type="Cylinder", radius=0.02, height=0.20)
    knife = USDObject(name="knife", usd_path=KNIFE_USD, fixed_base=False)
    for o in (table, ped_r, ped_l, board, cuc, knife):
        env.scene.add_object(o)
    og.sim.step()
    table.set_position_orientation(position=th.tensor([0.0, 0.2, -0.16], dtype=th.float), orientation=ident)
    ped_r.set_position_orientation(position=th.tensor([0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
    ped_l.set_position_orientation(position=th.tensor([-0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
    board.set_position_orientation(position=th.tensor([0.0, 0.18, -0.07], dtype=th.float), orientation=ident)
    cy = Rot.from_matrix(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])).as_quat()
    cuc.set_position_orientation(position=th.tensor([0.0, 0.16, -0.04], dtype=th.float), orientation=th.tensor(cy, dtype=th.float))
    cuc.root_link.mass = 0.24

    dR = {n: int(right.joints[n].dof_indices[0]) for n in right.joints.keys()}
    dL = {n: int(left.joints[n].dof_indices[0]) for n in left.joints.keys()}
    idxR = th.tensor([dR[n] for n in ARM + JAWS], dtype=th.long)
    idxL = th.tensor([dL[n] for n in ARM + JAWS], dtype=th.long)

    def teleport(robot, index, q):
        vals = th.tensor([[*q, 0.0, 0.0]], dtype=th.float)
        robot.set_joint_positions(vals, indices=index, drive=True)
        robot.set_joint_positions(vals, indices=index, drive=False)

    def gravity(robot, dd):
        g = robot._articulation_view.get_generalized_gravity_forces()[0]
        return [float(g[dd[n]]) for n in ARM]

    M_KNIFE = 0.18
    G_VEC = np.array([0.0, 0.0, -9.80665])
    C_G = np.array([-0.00066, 0.07391, -0.06448])  # knife centre of mass in the Gripper_Base frame (v4 build)

    def knife_ff(robot, dd):
        # the runtime knife is outside the articulation, so its weight is added here: tau_knife = -Jc^T (m g), where Jc is the
        # linear Jacobian of the knife centre (a point fixed in Gripper_Base), from the articulation view. Sign checked
        # against research 1's knife effect at P0/P1/P2 (within 0.05 N*m).
        view = robot._articulation_view
        names = list(view._body_names)
        gi = names.index("Gripper_Base_v1_1")
        J = view.get_jacobians()[0][gi]
        Jv, Jw = J[:3, :], J[3:, :]
        p_G, q_G = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        R_G = Rot.from_quat([float(v) for v in q_G]).as_matrix()
        cw = R_G @ C_G
        Sk = np.array([[0, -cw[2], cw[1]], [cw[2], 0, -cw[0]], [-cw[1], cw[0], 0]])
        Jc = Jv.cpu().numpy()[:, [dd[n] for n in ARM]] - Sk @ Jw.cpu().numpy()[:, [dd[n] for n in ARM]]
        return [float(v) for v in -(Jc.T @ (M_KNIFE * G_VEC))]

    teleport(right, idxR, [0.0] * 7)
    teleport(left, idxL, q_left)
    for _ in range(30):
        og.sim.step_physics()
    # the knife placement: Gripper_Base x T (v4 build, verified by probe_runtime_knife.py), then the runtime fixed joint
    gp, gq = right.links["Gripper_Base_v1_1"].get_position_orientation()
    K_world = mat([float(v) for v in gp], [float(v) for v in gq]) @ T_G_KNIFE
    kq = Rot.from_matrix(K_world[:3, :3]).as_quat()
    knife.set_position_orientation(position=th.tensor(K_world[:3, 3], dtype=th.float), orientation=th.tensor(kq, dtype=th.float))
    og.sim.step_physics()
    fj = lazy.pxr.UsdPhysics.FixedJoint.Define(og.sim.stage, "/World/knife_wrist_fixed_joint")
    fj.CreateBody0Rel().SetTargets([lazy.pxr.Sdf.Path(right.links["Gripper_Base_v1_1"].prim_path)])
    fj.CreateBody1Rel().SetTargets([lazy.pxr.Sdf.Path(knife.root_link.prim_path)])
    fj.CreateLocalPos0Attr().Set(lazy.pxr.Gf.Vec3f(*[float(v) for v in T_G_KNIFE[:3, 3]]))
    qT = Rot.from_matrix(T_G_KNIFE[:3, :3]).as_quat()
    fj.CreateLocalRot0Attr().Set(lazy.pxr.Gf.Quatf(float(qT[3]), float(qT[0]), float(qT[1]), float(qT[2])))
    fj.CreateLocalPos1Attr().Set(lazy.pxr.Gf.Vec3f(0, 0, 0))
    fj.CreateLocalRot1Attr().Set(lazy.pxr.Gf.Quatf(1, 0, 0, 0))
    for _ in range(10):
        og.sim.step_physics()
    GRIP_N = 42.6
    for jn in JAWS:
        left.joints[jn].max_effort = GRIP_N
    for _ in range(240):
        # the left hand grips the cucumber: jaws driven closed beyond their limits, the cap is the grip force
        left.set_joint_positions(th.tensor([[*q_left, -0.035, 0.035]], dtype=th.float), indices=idxL, drive=True)
        left.set_joint_efforts(th.tensor([[*gravity(left, dL), 0.0, 0.0]], dtype=th.float), indices=idxL)
        og.sim.step_physics()
    # the slip reference: the cucumber's position once the grip has settled (the grip settle itself is not slip)
    cuc_ref = np.array([float(x) for x in cuc.get_position_orientation()[0]])
    res["cucumber_reference_after_grip_m"] = [round(float(v), 5) for v in cuc_ref]
    res["left_grip_cap_N"] = GRIP_N
    res["left_jaws_after_grip"] = [round(float(left.get_joint_positions().float()[dL[n]]), 5) for n in JAWS]
    if os.environ.get("FILTER_KNIFE", "0") == "1":
        # the attachment pairs: the knife against its own right gripper (touching at rest), as the rule of the coordinator
        kp_ = og.sim.stage.GetPrimAtPath(knife.root_link.prim_path)
        frel = lazy.pxr.UsdPhysics.FilteredPairsAPI.Apply(kp_).GetFilteredPairsRel()
        for jn in ["Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"]:
            frel.AddTarget(lazy.pxr.Sdf.Path(right.links[jn].prim_path))
        res["knife_filter_pairs"] = ["Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"]
        for _ in range(10):
            og.sim.step_physics()

    # gravity check (knife on, zero pose): PhysX gravity of the right articulation vs research's v4 knife torque
    res["gravity_check"]["right_zero_pose_knife_on_physx_N_m"] = [round(v, 4) for v in gravity(right, dR)]
    res["gravity_check"]["knife_term_at_zero_N_m"] = [round(v, 4) for v in knife_ff(right, dR)]
    res["gravity_check"]["ff_total_at_zero_N_m"] = [round(a + b, 4) for a, b in zip(gravity(right, dR), knife_ff(right, dR))]
    res["gravity_check"]["research_v4_P0_N_m"] = TAU_V4_P0[1:4]

    def knife_edge_world():
        kp, kq_ = knife.root_link.get_position_orientation()
        Kw = mat([float(v) for v in kp], [float(v) for v in kq_])
        return (Kw @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]

    def step_contacts(step_pairs):
        # the knife is its own object (runtime attachment), so its contacts are read from its root link as well
        for c in knife.root_link.contact_list():
            s0, s1 = str(c.body0), str(c.body1)
            theirs = s1 if "knife" in s0 else s0
            key = "knife_wrist_link | " + theirs.split("/", 2)[-1]
            dt = float(c.dt) if float(c.dt) > 0 else DT
            step_pairs.setdefault(key, np.zeros(3))
            step_pairs[key] = step_pairs[key] + np.array([float(v) for v in c.impulse]) / dt
        for ln, link in list(right.links.items()) + list(left.links.items()):
            side = "R" if link is right.links.get(ln) and ln in right.links and link in right.links.values() else "L"
            for c in link.contact_list():
                s0, s1 = str(c.body0), str(c.body1)
                mine = s0 if s0.endswith("/" + ln) else s1
                theirs = s1 if mine == s0 else s0
                a, b = ln, theirs.split("/", 2)[-1]
                if a == b:
                    continue
                key = " | ".join(sorted([a, b]))
                dt = float(c.dt) if float(c.dt) > 0 else DT
                step_pairs.setdefault(key, np.zeros(3))
                step_pairs[key] = step_pairs[key] + np.array([float(v) for v in c.impulse]) / dt

    def move_and_hold(q_from, q_to, move_steps, hold_steps, record):
        series = {}
        rec_pairs = {}
        seg_disp = {"max_mm": 0.0}
        for k in range(move_steps + hold_steps):
            if k < move_steps:
                a = (k + 1) / move_steps
                q = [q_from[i] + a * (q_to[i] - q_from[i]) for i in range(7)]
            else:
                q = list(q_to)
            right.set_joint_positions(th.tensor([[*q, -0.0255, 0.0255]], dtype=th.float), indices=idxR, drive=True)
            g = [a + b for a, b in zip(gravity(right, dR), knife_ff(right, dR))]
            right.set_joint_efforts(th.tensor([[*g, 0.0, 0.0]], dtype=th.float), indices=idxR)
            left.set_joint_positions(th.tensor([[*q_left, -0.035, 0.035]], dtype=th.float), indices=idxL, drive=True)
            left.set_joint_efforts(th.tensor([[*gravity(left, dL), 0.0, 0.0]], dtype=th.float), indices=idxL)
            og.sim.step_physics()
            cpos = np.array([float(x) for x in cuc.get_position_orientation()[0]])
            disp_mm = float(np.linalg.norm(cpos - cuc_ref)) * 1000
            res.setdefault("cucumber_max_displacement_mm", 0.0)
            res["cucumber_max_displacement_mm"] = max(res["cucumber_max_displacement_mm"], round(disp_mm, 3))
            seg_disp["max_mm"] = max(seg_disp["max_mm"], disp_mm)
            if record and k >= move_steps + hold_steps - RECORD:
                sp = {}
                step_contacts(sp)
                for key, f in sp.items():
                    series.setdefault(key, []).append(float(np.linalg.norm(f)))
                    rec_pairs.setdefault(key, []).append(f)
        return series, rec_pairs, seg_disp["max_mm"]

    def summarize(series):
        out = {}
        for key, vals in series.items():
            arr = np.array(vals + [0.0] * (RECORD - len(vals)))
            out[key] = {"per_step_N": [round(float(x), 2) for x in arr[: RECORD]],
                        "window_mean_per_step_N": round(float(arr.mean()), 3),
                        "window_max_per_step_N": round(float(arr.max()), 3),
                        "window_sum_over_steps_N": round(float(arr.sum()), 3)}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["window_sum_over_steps_N"]))

    seq = [("zero_start", None, [0.0] * 7, None)] + [(f"cut{p['cut_from_grip_mm']}_h{p['height_above_board_mm']}", None, p["q_right"], p) for p in poses] + [("zero_end", None, [0.0] * 7, None)]
    if os.environ.get("SEQ_LIMIT"):
        seq = seq[: int(os.environ["SEQ_LIMIT"])]
    q_prev = [0.0] * 7
    for label, _, q_to, p in seq:
        series, _, seg_max = move_and_hold(q_prev, q_to, MOVE_STEPS, HOLD_STEPS, True)
        q_now = [float(v) for v in [right.get_joint_positions().float()[dR[n]] for n in ARM]]
        kmid = knife_edge_world()
        entry = {"label": label, "q_err_deg_end": [round(float(np.degrees(q_now[i] - q_to[i])), 3) for i in range(7)],
                 "knife_edge_mid_world_m": [round(float(v), 5) for v in kmid]}
        if p is not None:
            tgt = np.array(p["target_world_m"])
            entry["target_world_m"] = [round(float(v), 5) for v in tgt]
            entry["knife_edge_error_mm"] = round(float(np.linalg.norm(kmid - tgt)) * 1000, 3)
            entry["research_clearance_two_arm_mm"] = p["two_arm_clearance_mm_sim_left_grasp"]
            entry["f_down_stall_research_N"] = p["f_down_stall_N"]
        entry["contacts_hold_window"] = summarize(series)
        entry["cucumber_max_displacement_this_pose_mm"] = round(seg_max, 3)
        res["poses"].append(entry)
        q_prev = q_to
        err = entry.get("knife_edge_error_mm", "-")
        print(NAME, label, "edge err mm", err, "max q err deg", max(abs(x) for x in entry["q_err_deg_end"]),
              "contacts", list(entry["contacts_hold_window"].keys())[:4], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", OUT, flush=True)
    og.shutdown()


if __name__ == "__main__":
    try:
        main()
        status = 0
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
