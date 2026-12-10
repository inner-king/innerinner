# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One cut at the 80 mm position of research 1's layout, through the runtime cutting rule (coder 2, 2026-11-13).

Step 1a of milestone 1: the same two-arm scene and layout path as probe_layout.py (no-knife v3 arms, the wrist knife attached
at runtime to the right Gripper_Base, the left arm holding the cucumber at q_left_grasp with 42.6 N), with the cucumber
now a cuttable USD object and the knife a ``cutting`` knife. The right arm goes down through the layout's cut-80 poses
(joint-space lines, held at each pose, gravity feedforward as in probe_layout.py) and stops at the first cut.

The cutting rule is stepped after every physics step (rule.py reads each physics step's contacts; the simulator runs it
once per simulator step, which would be a few physics steps late). Each cut is read from rule.cut_log: the record keeps the
threshold, the section width, the sustained forces, the contact point and the blade's approach speed.

Afterwards: the arm holds for 2 s with the pieces, the script counts the pieces, and it renders a photo from the viewer
camera. Results go to <out>/<name>/cut_once.json, the photo to <out>/<name>/cut_once.png, the pieces to <out>/<name>/pieces.

argv: no-knife usd, knife usd, layout json, output directory, name.
Run through scripts/elrobot/gpu_run.sh (the GPU lock), e.g.:
  gpu_run.sh --what "1a cut once" --max-min 15 -- python scripts/elrobot/twoarm/cut_once.py USD3 KNIFE LAYOUT OUT name
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))
os.environ.setdefault("OMNIGIBSON_HEADLESS", "true")
USD3, KNIFE_USD, LAYOUT, OUT_DIR, NAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
OUT = Path(OUT_DIR) / NAME
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
JAWS = ["rev_motor_08_1", "rev_motor_08_2"]
ATTACH_FILTER_LINKS = ["Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"]
RIGHT = np.array([0.10, 0.0, 0.0])
LEFT = np.array([-0.10, 0.0, 0.0])
T_G_KNIFE = np.array(json.load(open(
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json')))["T_G_knife"])
MOVE_STEPS = 120  # 1 s of joint-space motion per pose
HOLD_STEPS = 120  # 1 s held at each pose before the next one, enough for the blade to press
POST_CUT_STEPS = 240  # 2 s after the cut with the pieces
GRIP_N = 42.6
KNIFE_EDGE_X = 0.050  # research 1: the straight edge midpoint along the blade (knife frame)
M_KNIFE = 0.18
G_VEC = np.array([0.0, 0.0, -9.80665])
C_G = np.array([-0.00066, 0.07391, -0.06448])  # knife centre of mass in the Gripper_Base frame (v4 build)
CUC_CENTRE = np.array([0.0, 0.16, -0.04])
CUC_QUAT = Rot.from_matrix(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])).as_quat()  # axis z -> y
CUC_USD = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/cut_once/assets/cucumber/cucumber.usda')
CUTTING_CUCUMBER = {"role": "cuttable", "force_per_mm_n": 0.5}  # threshold 0.5 N/mm x the 40 mm section = 20 N
CUTTING_KNIFE = {"role": "knife", "blade": "blade"}
STAND_IN = "원기둥 대역(Ø40 × 200 mm, 0.24 kg)"  # not a cucumber mesh: the name every record and report uses
BOARD_TOP_Z = -0.06  # the board is 2 cm thick at z -0.07, so its top is -0.06


def mat(pos, quat_xyzw):
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(quat_xyzw).as_matrix()
    M[:3, 3] = pos
    return M


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """Orientation (xyzw) of a camera at ``eye`` looking at ``target``; a camera looks down its local -z."""
    z = -(np.asarray(target, float) - np.asarray(eye, float))
    z = z / np.linalg.norm(z)
    x = np.cross(np.asarray(up, float), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return Rot.from_matrix(np.column_stack([x, y, z])).as_quat()


def main():
    import simfoundry
    assert WORKTREE in Path(simfoundry.__file__).resolve().parents
    import omnigibson as og
    import omnigibson.lazy as lazy
    import simfoundry.robots  # noqa: F401
    import torch as th
    from omnigibson.macros import gm
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject

    from simfoundry.cutting import cylinder_asset, rule

    # The rule is a transition rule: it must be imported (above) and transition rules turned on before the scene loads.
    # apply_teleop_omnigibson_macros() would also change other macros; only this flag is set here.
    gm.ENABLE_TRANSITION_RULES = True
    OUT.mkdir(parents=True, exist_ok=True)
    pieces_dir = OUT / "pieces"
    rule.configure(pieces_dir=str(pieces_dir))
    if not Path(CUC_USD).exists():
        cylinder_asset.write_cylinder_usd(CUC_USD)
    lay = json.load(open(LAYOUT))
    q_left = lay["q_left_grasp"]
    poses = [p for p in lay["right_poses"] if p["cut_from_grip_mm"] == 80]
    res = {"name": NAME, "stand_in": STAND_IN, "usd_no_knife": USD3, "knife_usd": KNIFE_USD, "cucumber_usd": CUC_USD,
           "omnigibson_file": og.__file__, "cutting_settings": {k: getattr(rule.SETTINGS, k) for k in
                                                                ("min_force_n", "sustain_s", "start_overlap_m",
                                                                 "rearm_s", "contact_separation_m")},
           "poses": [], "cuts": [], "pieces": []}

    env = og.Environment(configs={"scene": {"type": "Scene", "use_floor_plane": False},
                                  "robots": [
                                      {"type": "ElRobot", "name": "right_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True},
                                      {"type": "ElRobot", "name": "left_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True}]})
    env.reset()
    scene = env.scene
    cut_rule = rule.get_cutting_rule(scene)
    assert cut_rule is not None, "the cutting rule is not registered: transition rules or the import are missing"
    # diagnostic: every evaluation of the force condition, with the candidates it was given and the run length it saw
    evals = []
    _orig_condition = rule.BladeForceCondition.__call__

    def _spy_condition(self, object_candidates):
        n_knife, n_cuttable = len(object_candidates["knife"]), len(object_candidates["cuttable"])
        out = _orig_condition(self, object_candidates)
        evals.append([self._rule.monitor._step, n_knife, n_cuttable,
                      sum(len(s) for _, _, s in self._rule.last_window.runs), bool(out)])
        return out

    rule.BladeForceCondition.__call__ = _spy_condition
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
    cuc = USDObject(name="cucumber", usd_path=CUC_USD, fixed_base=False, cutting=CUTTING_CUCUMBER)
    knife = USDObject(name="knife", usd_path=KNIFE_USD, fixed_base=False, cutting=CUTTING_KNIFE)
    for o in (table, ped_r, ped_l, board, cuc, knife):
        scene.add_object(o)
    og.sim.step()
    table.set_position_orientation(position=th.tensor([0.0, 0.2, -0.16], dtype=th.float), orientation=ident)
    ped_r.set_position_orientation(position=th.tensor([0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
    ped_l.set_position_orientation(position=th.tensor([-0.10, 0.023, -0.04], dtype=th.float), orientation=ident)
    board.set_position_orientation(position=th.tensor([0.0, 0.18, -0.07], dtype=th.float), orientation=ident)
    cuc.set_position_orientation(position=th.tensor(CUC_CENTRE, dtype=th.float),
                                 orientation=th.tensor(CUC_QUAT, dtype=th.float))
    cuc.root_link.mass = cylinder_asset.CUCUMBER_MASS
    # the rule builds its candidates from the scene's objects; refresh them now that the cuttable and the knife are in it
    scene.transition_rule_api.refresh_all_rules()
    res["cutting_roles_in_scene"] = {"knife": [o.name for o in scene.objects if rule.cutting_spec(o)
                                               and rule.cutting_spec(o)["role"] == "knife"],
                                     "cuttable": [o.name for o in scene.objects if rule.cutting_spec(o)
                                                  and rule.cutting_spec(o)["role"] == "cuttable"]}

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

    def knife_ff(robot, dd):
        # the runtime knife is outside the articulation: its weight enters as tau = -Jc^T (m g), as in probe_layout.py
        view = robot._articulation_view
        gi = list(view._body_names).index("Gripper_Base_v1_1")
        J = view.get_jacobians()[0][gi]
        Jv, Jw = J[:3, :], J[3:, :]
        _, q_G = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        R_G = Rot.from_quat([float(v) for v in q_G]).as_matrix()
        cw = R_G @ C_G
        Sk = np.array([[0, -cw[2], cw[1]], [cw[2], 0, -cw[0]], [-cw[1], cw[0], 0]])
        Jc = Jv.cpu().numpy()[:, [dd[n] for n in ARM]] - Sk @ Jw.cpu().numpy()[:, [dd[n] for n in ARM]]
        return [float(v) for v in -(Jc.T @ (M_KNIFE * G_VEC))]

    def pieces_now():
        names = [n for r in cut_rule.cut_log for n in r.get("pieces", [])]
        out = []
        for n in names:
            obj = scene.object_registry("name", n)
            if obj is not None:
                out.append({"name": n, "pos_m": [round(float(v), 5) for v in obj.get_position_orientation()[0]]})
        return out

    def knife_edge_world():
        kp, kq_ = knife.root_link.get_position_orientation()
        Kw = mat([float(v) for v in kp], [float(v) for v in kq_])
        return (Kw @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]

    def physics_step(q_right, q_left=None):
        """One physics step: both arms' drives and gravity feedforward, then the cutting rule for this step."""
        right.set_joint_positions(th.tensor([[*q_right, -0.0255, 0.0255]], dtype=th.float), indices=idxR, drive=True)
        g = [a + b for a, b in zip(gravity(right, dR), knife_ff(right, dR))]
        right.set_joint_efforts(th.tensor([[*g, 0.0, 0.0]], dtype=th.float), indices=idxR)
        left.set_joint_positions(th.tensor([[*q_left, -0.035, 0.035]], dtype=th.float), indices=idxL, drive=True)
        left.set_joint_efforts(th.tensor([[*gravity(left, dL), 0.0, 0.0]], dtype=th.float), indices=idxL)
        og.sim.step_physics()
        if phase_name[0] is not None:
            sample_contacts(phase_name[0])
        cut_rule_step()

    def cut_rule_step():
        if gm.ENABLE_TRANSITION_RULES:
            scene.transition_rule_api.step()
        if trace is not None:
            trace.append(blade_sample())

    trace = None  # per physics step while a pose is held: [force N, separation mm] of the blade on the cucumber, or None
    phase_name = [None]  # "grip", "descent" or "post_cut": which tally the contacts of this step go to
    tally = {}  # phase -> {"steps", "kinds": {pair kind: {"steps", "max_N"}}, "cucumber_max_disp_mm"}
    cuc_ref = [None]  # the cucumber centre once the grip has settled (the slip reference)

    def classify(path):
        p = str(path)
        if "right_arm" in p:
            return "R"
        if "left_arm" in p:
            return "L"
        for tag, name in (("K", "knife"), ("C", "cucumber"), ("P", "pedestal"), ("B", "board"), ("T", "table")):
            if name in p:
                return tag
        return "O"

    def contact_step():
        """{pair kind: largest contact force of that kind this physics step (N)} over both arms' links."""
        out = {}
        for link in list(right.links.values()) + list(left.links.values()) + [knife.root_link]:
            for c in link.contact_list():
                kind = "-".join(sorted([classify(c.body0), classify(c.body1)]))
                dt = float(c.dt) if float(c.dt) > 0 else DT
                f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt
                out[kind] = max(out.get(kind, 0.0), f)
        return out

    def sample_contacts(phase):
        t_ = tally.setdefault(phase, {"steps": 0, "kinds": {}})
        t_["steps"] += 1
        for kind, f in contact_step().items():
            k_ = t_["kinds"].setdefault(kind, {"steps": 0, "max_N": 0.0})
            k_["steps"] += 1
            k_["max_N"] = max(k_["max_N"], f)
        if phase == "descent" and cuc_ref[0] is not None and scene.object_registry("name", "cucumber") is not None:
            pos = np.array([float(v) for v in cuc.get_position_orientation()[0]])
            d = float(np.linalg.norm(pos - cuc_ref[0])) * 1000
            t_["cucumber_max_disp_mm"] = max(t_.get("cucumber_max_disp_mm", 0.0), d)

    def blade_sample():
        # the diagnostic of the blade's contact run in the monitor, read after the rule's step (private attributes)
        mon = cut_rule.monitor
        run = mon._runs.current.get((knife, cuc))
        if run is None or run["last"] != mon._step:
            return None
        f, s, _ = run["steps"][-1]
        return [round(float(f), 3), round(float(s) * 1000, 3)]

    # the knife at Gripper_Base x T, then the runtime fixed joint (as probe_layout.py)
    teleport(right, idxR, [0.0] * 7)
    teleport(left, idxL, q_left)
    for _ in range(30):
        og.sim.step_physics()
    gp, gq = right.links["Gripper_Base_v1_1"].get_position_orientation()
    K_world = mat([float(v) for v in gp], [float(v) for v in gq]) @ T_G_KNIFE
    kq = Rot.from_matrix(K_world[:3, :3]).as_quat()
    knife.set_position_orientation(position=th.tensor(K_world[:3, 3], dtype=th.float),
                                   orientation=th.tensor(kq, dtype=th.float))
    og.sim.step_physics()
    fj = lazy.pxr.UsdPhysics.FixedJoint.Define(og.sim.stage, "/World/knife_wrist_fixed_joint")
    fj.CreateBody0Rel().SetTargets([lazy.pxr.Sdf.Path(right.links["Gripper_Base_v1_1"].prim_path)])
    fj.CreateBody1Rel().SetTargets([lazy.pxr.Sdf.Path(knife.root_link.prim_path)])
    fj.CreateLocalPos0Attr().Set(lazy.pxr.Gf.Vec3f(*[float(v) for v in T_G_KNIFE[:3, 3]]))
    qT = Rot.from_matrix(T_G_KNIFE[:3, :3]).as_quat()
    fj.CreateLocalRot0Attr().Set(lazy.pxr.Gf.Quatf(float(qT[3]), float(qT[0]), float(qT[1]), float(qT[2])))
    fj.CreateLocalPos1Attr().Set(lazy.pxr.Gf.Vec3f(0, 0, 0))
    fj.CreateLocalRot1Attr().Set(lazy.pxr.Gf.Quatf(1, 0, 0, 0))
    # the attachment pairs: the knife against its own right gripper, touching at rest (layout_path_v5 applied these too)
    frel = lazy.pxr.UsdPhysics.FilteredPairsAPI.Apply(og.sim.stage.GetPrimAtPath(knife.root_link.prim_path)).GetFilteredPairsRel()
    for jn in ATTACH_FILTER_LINKS:
        frel.AddTarget(lazy.pxr.Sdf.Path(right.links[jn].prim_path))
    res["knife_filter_pairs"] = ATTACH_FILTER_LINKS
    for _ in range(10):
        og.sim.step_physics()

    # the left hand grips the cucumber: jaws driven beyond their limits, the joint effort capped at the grip force
    for jn in JAWS:
        left.joints[jn].max_effort = GRIP_N
    phase_name[0] = "grip"
    for _ in range(240):
        left.set_joint_positions(th.tensor([[*q_left, -0.035, 0.035]], dtype=th.float), indices=idxL, drive=True)
        left.set_joint_efforts(th.tensor([[*gravity(left, dL), 0.0, 0.0]], dtype=th.float), indices=idxL)
        og.sim.step_physics()
        cut_rule_step()
    res["cucumber_after_grip_m"] = [round(float(v), 5) for v in cuc.get_position_orientation()[0]]
    cuc_ref[0] = np.array([float(v) for v in cuc.get_position_orientation()[0]])

    # the descent through the cut-80 poses; each pose is reached in joint space and held
    cut_n = len(cut_rule.cut_log)
    q_now = [0.0] * 7
    cut_done = False
    cut_pose = None
    phase_name[0] = "descent"
    for idx, p in enumerate(poses):
        q_to = p["q_right"]
        label = f"{idx}_cut{p['cut_from_grip_mm']}_h{p['height_above_board_mm']}"
        trace = []
        evals.clear()
        for k in range(MOVE_STEPS + HOLD_STEPS):
            a = min(1.0, (k + 1) / MOVE_STEPS)
            q = [q_now[i] + a * (q_to[i] - q_now[i]) for i in range(7)]
            physics_step(q, q_left)
            if not cut_done and any("refused" not in r for r in cut_rule.cut_log[cut_n:]):
                cut_done = True
                cut_pose = label
                phase_name[0] = "post_cut"  # the path goes on after the cut: down to the board, then back
        q_now = [float(v) for v in [right.get_joint_positions().float()[dR[n]] for n in ARM]]
        entry = {"label": label, "target_world_m": [round(float(v), 5) for v in p["target_world_m"]],
                 "knife_edge_mid_world_m": [round(float(v), 5) for v in knife_edge_world()],
                 "q_err_deg_end": [round(float(np.degrees(q_now[i] - q_to[i])), 3) for i in range(7)],
                 "rule_decisions": {str(k): v for k, v in cut_rule.last_decisions.items()},
                 "rule_last_forces_N": {str(k): round(float(v), 3) for k, v in cut_rule.last_forces.items()},
                 "steps_at_pose": k + 1, "blade_trace_force_N_sep_mm": trace,
                 "condition_evals_n": len(evals), "condition_evals_sample": evals[::30],
                 "knife_edge_above_board_mm": round((float(knife_edge_world()[2]) - BOARD_TOP_Z) * 1000, 3),
                 "pieces_after_pose": pieces_now()}
        trace = None
        res["poses"].append(entry)
        print(NAME, label, {k: v for k, v in entry.items() if k not in ("blade_trace_force_N_sep_mm", "condition_evals_sample")}, flush=True)

    phase_name[0] = None
    res["cut_occurred"] = cut_done
    res["cut_pose"] = cut_pose
    res["contacts_by_phase"] = tally
    res["cut_log"] = [r for r in cut_rule.cut_log[cut_n:]]
    res["stand_in"] = STAND_IN
    if cut_done:
        phase_name[0] = "post_cut"
        for _ in range(POST_CUT_STEPS):
            physics_step(q_now, q_left)
        names = [r["pieces"] for r in res["cut_log"] if "pieces" in r]
        names = [n for group in names for n in group]
        res["pieces"] = []
        for n in names:
            obj = scene.object_registry("name", n)
            if obj is None:
                res["pieces"].append({"name": n, "in_scene": False})
                continue
            pos = [round(float(v), 5) for v in obj.get_position_orientation()[0]]
            mass = obj.root_link.mass  # the piece's recorded mass (args.mass) is what the scene keeps; PhysX's is the read-back
            res["pieces"].append({"name": n, "in_scene": True, "pos_m": pos, "mass_kg_physx": round(float(mass), 4)})
        res["parent_still_in_scene"] = scene.object_registry("name", "cucumber") is not None
        res["pieces_in_scene"] = sum(1 for p in res["pieces"] if p.get("in_scene"))

        # photos of the cut from the viewer camera, aimed at the blade's contact point: a side view (the cut plane is
        # edge-on, so the gap between the two halves shows) and a higher view
        cp = np.array(res["cut_log"][0]["contact_point"]) if res["cut_log"] and "contact_point" in res["cut_log"][0] else np.array(CUC_CENTRE)
        views = {"side": cp + np.array([0.30, 0.06, 0.02]), "high": cp + np.array([0.16, -0.14, 0.20])}
        res["photos"] = {}
        for name, eye in views.items():
            try:
                cam = og.sim.viewer_camera
                cam.set_position_orientation(position=th.tensor(eye, dtype=th.float),
                                             orientation=th.tensor(look_at_quat(eye, cp), dtype=th.float))
                for _ in range(6):
                    og.sim.render()
                obs = cam.get_obs()
                rgb = obs[0]["rgb"] if isinstance(obs, tuple) else obs["rgb"]
                from PIL import Image
                path = OUT / f"cut_once_{name}.png"
                Image.fromarray(np.asarray(rgb)[..., :3].astype(np.uint8)).save(path)
                res["photos"][name] = str(path)
            except Exception as e:  # noqa: BLE001 - a missing photo must not hide the cut record
                res["photos"][name] = f"{type(e).__name__}: {e}"

    res["sim_time_s"] = float(og.sim.current_time)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cut_once.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(NAME, "cut_occurred", cut_done, "pieces", res.get("pieces_in_scene"), flush=True)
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
