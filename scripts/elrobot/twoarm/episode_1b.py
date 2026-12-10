# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One two-arm episode of milestone 1b (coder 2, 2026-11-13): the R1 runner with a scripted R2 expert, in D 9's format.

Scene (temporary until research 1's numbers come, as the design says): two no-knife v3 ElRobot arms on their pedestals, the
board (top -0.06 m), the cutting stand-in 원기둥 대역(Ø40 × 200 mm, 0.24 kg) on the board, and the wrist knife attached at runtime
to the right Gripper_Base (as cut_once.py). The cutting rule is on: the knife cuts what it presses.

Timeline (10 Hz ticks, 12 physics steps per tick at 120 Hz; tick 0 is the episode's first observation):
  S0   3 ticks   both arms hold their start poses (left at zero, right at zero with the knife's jaws closed)
  L1  15 ticks   left arm: zero -> pre-grasp (6 cm above the grasp point), joint-space line
  L2  12 ticks   left arm: pre-grasp -> grasp point, a straight line at about 0.05 m/s, joint targets from IK
  L3   5 ticks   the left jaws close beyond their limits, grip force capped at 42.6 N (as cut_once.py)
  L4   3 ticks   grip check (the gate): both jaws touch the stand-in, the gear is not at its closed limit, and the stand-in
                 moves less than 1 mm over the window. If it fails, the episode ends here with grasp_failed.
  R1  15 ticks   right arm: zero pose -> layout pose h60 (6 cm above the cut line), joint-space line
  R2  10 ticks   right arm: h60 -> h30
  R3  15 ticks   right arm presses at h30 (the cut happens here, if it does)
  R3b 10 ticks   right arm: h30 -> h0 (the board), whether or not it cut: the path goes on
  R4  10 ticks   right arm: h0 -> h60 (retreat)
  L5a  5 ticks   left jaws open at the grasp point
  L5b 10 ticks   left arm lifts 6 cm straight up (IK), jaws open
The right arm's joint targets are research 1's layout (robot/figs/layout_recommend_v4_cuts80.json). The left arm's approach,
descent and lift use IK on the Gripper_Base Jacobian (the tool frame's offset) in the simulator's own kinematics.

Records (D 9): images_front, images_wrist_left, images_wrist_right (T, 224, 224, 3) uint8; state (T, 16), action (T, 16),
action_exec (T, 16), ee_left, ee_right (T, 7), knife (T, 7), ff_gravity_torque (T, 16), torque_model_clipped_mean (T, 16), torque_demand_absmax (T, 16) (the drive model: modelled, not measured), phase (T), blade_force_N (T). The 16 entries
are [L q1..q7, L gear, R q1..q7, R gear]; gear = the rev_motor_08_2 position / 0.0115 m per rad. blade_force_N is the largest
blade force of the tick, over every piece the knife touches. Analysis only: stand_in (T, 7) and jaw_touch (T, 2).

Cameras: the front camera is aimed at the board centre from between the arms, at 24 mm focal length, and its distance is fitted
so the board, the stand-in and both tool points fill 70 % of the frame. The right wrist camera stands one stroke above its
tool frame along the tool's up axis and looks at the knife edge midpoint. The left wrist camera stands 10 cm behind and 10 cm
above its tool frame and looks at the stand-in. All three poses are provisional (camera_pose: provisional in the json).
Each tick renders RENDERS_PER_TICK times (default 6) and records the read after the last render: a wrist camera's new pose
shows from the 5th render (coder 1, 11-13). The earlier episodes used 2 and do not record the key. A warm-up render before tick 0
keeps the first frames from stale views.

The runner refuses to start when tracked files differ from HEAD, so generator_commit matches the code that ran.

argv: no-knife usd, knife usd, layout json, output dir, name.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist_mount as wm  # noqa: E402  (the fixed wrist mounts, CPU-tested)
import tofu_dart  # noqa: E402  (the DART noise, copied unchanged from 5b05fe3)
import time_base  # noqa: E402  (the tick and the physics steps, read from the simulator)
import effort_model  # noqa: E402  (the drive model of the arm torque: modelled, not measured)
import knife_feedforward  # noqa: E402  (the knife's weight in the feedforward; the same function the knife test checks)
import drive_settings  # noqa: E402  (the arm armature and the solver's position iterations, from the environment; 2026-11-14)
import knife_mount  # noqa: E402  (the wrist knife's mount, made orthonormal; review K0; pure)
import press_control  # noqa: E402  (the solver record for the json; pure)

WORKTREE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKTREE))
os.environ.setdefault("OMNIGIBSON_HEADLESS", "true")
USD3, KNIFE_USD, LAYOUT, OUT_DIR, NAME = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
OUT = Path(OUT_DIR) / NAME
DIAG = os.environ.get("DIAG", "0") == "1"
RENDERS_PER_TICK = int(os.environ.get("RENDERS_PER_TICK", "6"))  # renders before each tick's read (the wrist pose shows from the 5th)
if RENDERS_PER_TICK < 1:
    raise SystemExit("RENDERS_PER_TICK must be at least 1")
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]
JAW_1, JAW_2 = "rev_motor_08_1", "rev_motor_08_2"  # JAW_1 closes toward negative, JAW_2 toward positive
ATTACH_FILTER_LINKS = ["Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1", "ST3215_8_v1_1"]
JAW_LINKS = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1")
RIGHT = np.array([0.10, 0.0, 0.0])
LEFT = np.array([-0.10, 0.0, 0.0])
# The mount made orthonormal (review K0): the file's rotation is not orthonormal (det 0.99943), and the runner's products with the raw
# matrix were off by 1.91 mm at the blade tip (cut_world, the camera aim). The simulator takes the nearest rotation anyway, so its
# physics does not change. The record goes into the json as meta["knife_mount"].
KNIFE_MOUNT = knife_mount.load_knife_mount(
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
T_G_KNIFE = KNIFE_MOUNT["T"]
TICK_HZ = 10
IMG = 224
GEAR_M_PER_RAD = 0.0115  # rev_motor_08_2 metres per gear radian (D 2)
GEAR_CLOSED = 2.2028  # the gear's closed limit (the jaws at +-0.0255 m)
GEAR_GRIP = 3.04  # the grip command: the jaws driven to +-0.035 m, beyond their limits, with the effort capped below
GRIP_N = 42.6
BOARD_TOP_Z = -0.06
BOARD_CENTRE = np.array([0.0, 0.18, -0.06])  # the board's top-face centre (the board is at z -0.07, 2 cm thick)
CUC_CENTRE = np.array([0.0, 0.16, -0.04])
CUC_QUAT = Rot.from_matrix(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])).as_quat()  # axis z -> y
CUC_USD = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/cut_once/assets/cucumber/cucumber.usda')
STAND_IN = "원기둥 대역(Ø40 × 200 mm, 0.24 kg)"  # not a cucumber mesh; every record names it so
# the knife's weight in the feedforward is knife_feedforward.knife_gravity_term (its mass and centre of mass are the module's),
# times this factor: 1.0 for every episode; the knife-scale test (settle only) sets other values, and the json records it
KNIFE_FF_SCALE = float(os.environ.get("KNIFE_FF_SCALE", "1.0"))
if not np.isfinite(KNIFE_FF_SCALE) or KNIFE_FF_SCALE < 0.0:
    raise SystemExit("KNIFE_FF_SCALE must be a finite number, zero or more")
# The feedforward route (2026-11-14): "effort", the default, sends the gravity and knife feedforward as the arm joints' efforts, so
# the drive's clamp covers the PD term alone; "target" folds it into the drive target (variant 4), so the clamp covers PD + FF. The
# json records the route and what the clamp covers (effort_model.FF_ROUTE_FACTS). Route switch only; the settle and render code is
# the same on both routes.
try:
    FF_ROUTE = effort_model.resolve_ff_route(os.environ.get("FF_ROUTE"))
except ValueError as e:
    raise SystemExit(str(e))
# the arm armature and the solver's position iterations (2026-11-14; p6 chose 0.01 kg·m² and 32, the coordinator accepted it; the
# default adoption is confirmed by the cylinder regression, _smoke_p0f). An invalid value refuses the run.
try:
    ARM_ARMATURE = drive_settings.resolve_armature(os.environ.get("ARM_ARMATURE"))
    SOLVER_POS_ITER = drive_settings.resolve_pos_iter(os.environ.get("SOLVER_POS_ITER"))
except ValueError as e:
    raise SystemExit(str(e))
KNIFE_EDGE_X = 0.050  # research 1: the straight edge midpoint along the blade (knife frame)
FRONT_HORIZONTAL = np.array([0.0, -1.0, 0.0])  # from the board centre, toward the viewer (between the arms)
FRONT_FOCAL_MM = 24.0
FRONT_FILL_MAX = 0.75  # the larger of the frame fills: the search keeps the smaller one as large as it can
GRIPPER_LINKS = ["Gripper_Base_v1_1", "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "ST3215_8_v1_1"]  # the occluders
ZERO = [0.0] * 7
ARM_CONTACT_N = 0.5  # a left-arm contact with the right arm or the knife above this force is an arm collision (N)
DART_TAU_S, DART_CLIP_M, DART_DT = 0.3, 0.025, 0.1  # tofu_dart's knot spacing and cut; the tick time
SEED = int(os.environ.get("SEED", "0"))
SIGMA_MM = float(os.environ.get("SIGMA_MM", "0"))
# boundary tests only: fix the cut position or the threshold instead of drawing them from the seed (the json says so)
CUT_MM_OVERRIDE = os.environ.get("CUT_MM")
FORCE_PER_MM_OVERRIDE = os.environ.get("FORCE_PER_MM_N")
THRESHOLD_RANGE_N_MM = (0.35, 0.645)  # milestone 2 draws each episode's force_per_mm_n from this range, per seed
PRE_GRASP_LIFT_M = 0.06
# P0-7 (revised): the start settle, in physics steps (120 Hz). The first check is at SETTLE_MIN_STEPS, then every
# effort_model.SETTLE_CHECK_STEPS; a start that has not converged by SETTLE_MAX_STEPS refuses the episode (see settle_start).
SETTLE_MIN_STEPS, SETTLE_MAX_STEPS = 60, 300
PHASES = [(0, "S0", 3), (1, "L1", 15), (2, "L2", 12), (3, "L3", 5), (4, "L4", 3), (5, "R1", 15), (6, "R2", 10),
          (7, "R3", 15), (8, "R3b", 10), (9, "R4", 10), (10, "L5a", 5), (11, "L5b", 10)]
MONTAGE_TICKS = [0, 26, 53, 79, 105]


def cart_path(p0, R0, p1, R1, n):
    """n poses from (p0, R0) to (p1, R1), the first after one step: positions lerp, rotations slerp about the relative rotation."""
    rv = Rot.from_matrix(R0.T @ R1).as_rotvec()
    return [(p0 + (k / n) * (p1 - p0), R0 @ Rot.from_rotvec((k / n) * rv).as_matrix()) for k in range(1, n + 1)]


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


def pack(qL, gL, qR, gR):
    """The 16-entry command: [L q1..q7, L gear, R q1..q7, R gear]."""
    return np.array([*qL, gL, *qR, gR], dtype=np.float64)


def repo_state():
    """The commit and a hash of the diff. Refuses when a tracked file differs from HEAD: the record must match the code."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(WORKTREE), *args], text=True)

    dirty = git("status", "--porcelain", "--untracked-files=no").strip()
    if dirty:
        raise SystemExit("refused: tracked files differ from HEAD (commit or stash them first):\n" + dirty)
    diff = git("diff", "HEAD")
    return {"commit": git("rev-parse", "HEAD").strip(), "describe": git("describe", "--always", "--dirty").strip(),
            "diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest()}


def project_fill(points, eye, R_cam, focal_px, cx, cy):
    """The fraction of the frame the points' projected box fills: (width, height)."""
    pc = (np.asarray(points) - eye) @ R_cam  # camera coordinates, looking down -z
    depth = -pc[:, 2]
    u = cx + focal_px * pc[:, 0] / depth
    v = cy - focal_px * pc[:, 1] / depth
    return (u.max() - u.min()) / (2 * cx), (v.max() - v.min()) / (2 * cy)


def _read_armature(robot, idx):
    """The armature (kg·m²) of the joints at the DOF indices idx, read back from the articulation view."""
    v = robot._articulation_view.get_armatures(joint_indices=idx)
    v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return [round(float(x), 9) for x in np.asarray(v, dtype=float).reshape(-1)]


def _read_solver(robot):
    """The solver's position and velocity iteration counts, read back from the articulation."""
    pos = int(float(np.asarray(robot.solver_position_iteration_count).reshape(-1)[0]))
    vel = int(float(np.asarray(robot.solver_velocity_iteration_count).reshape(-1)[0]))
    return pos, vel


def _self_collision_flag(robot):
    """The self-collision switch as the articulation's USD attribute carries it, or None when the simulator does not give it."""
    try:
        import omnigibson.lazy as lazy
        v = lazy.isaacsim.core.utils.prims.get_prim_property(robot.articulation_root_path,
                                                             "physxArticulation:enabledSelfCollisions")
        return None if v is None else bool(v)
    except Exception:  # noqa: BLE001 - recorded as unreadable, not raised
        return None


def main():
    import simfoundry
    assert WORKTREE in Path(simfoundry.__file__).resolve().parents
    state = repo_state()  # before anything is built: a dirty tree is refused here
    import omnigibson as og
    import omnigibson.lazy as lazy
    import simfoundry.robots  # noqa: F401
    import torch as th
    from omnigibson.macros import gm
    from omnigibson.objects.primitive_object import PrimitiveObject
    from omnigibson.objects.usd_object import USDObject

    from simfoundry.cutting import rule

    gm.ENABLE_TRANSITION_RULES = True  # before the scene loads: the rule is a transition rule
    OUT.mkdir(parents=True, exist_ok=True)
    rule.configure(pieces_dir=str(OUT / "pieces"))
    force_per_mm_n = (float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE
                      else float(np.random.default_rng([SEED, 0x6D6D]).uniform(*THRESHOLD_RANGE_N_MM)))
    lay = json.load(open(LAYOUT))
    q_left_research = lay["q_left_grasp"]

    def layout_pose(height, cut):
        return next(p for p in lay["right_poses"] if p["cut_from_grip_mm"] == cut and p["height_above_board_mm"] == height)["q_right"]

    # milestone 2 draws the cut position (80, 95 or 110 mm from the grip) per seed; the path follows the layout's poses for it
    cut_mm = int(CUT_MM_OVERRIDE) if CUT_MM_OVERRIDE else int(np.random.default_rng([SEED, 0xC07]).choice([80, 95, 110]))
    q_h60, q_h30, q_h0 = layout_pose(60, cut_mm), layout_pose(30, cut_mm), layout_pose(0, cut_mm)
    # the right camera's mount is chosen at the 80 mm bottom pose for every episode (one fixed mount)
    q_h0_rep = layout_pose(0, 80)

    cams_cfg = []
    for n in ("front", "wrist_left", "wrist_right"):
        cams_cfg.append({"sensor_type": "VisionSensor", "name": n, "modalities": ["rgb"],
                         "sensor_kwargs": {"image_height": IMG, "image_width": IMG, "clipping_range": [0.01, 20.0]},
                         "position": [0.0, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0]})
    env = og.Environment(configs={"env": {"external_sensors": cams_cfg},
                                  "scene": {"type": "Scene", "use_floor_plane": False},
                                  "robots": [
                                      {"type": "ElRobot", "name": "right_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True},
                                      {"type": "ElRobot", "name": "left_arm", "usd_path": USD3, "obs_modalities": ["proprio"],
                                       "action_type": "continuous", "action_normalize": False, "self_collisions": True}]})
    cams = {n: env.external_sensors[n] for n in ("front", "wrist_left", "wrist_right")}
    env.reset()
    scene = env.scene
    cut_rule = rule.get_cutting_rule(scene)
    assert cut_rule is not None, "the cutting rule is not registered"
    try:
        time_base_rec = time_base.check_time_base(float(og.sim.get_physics_dt()), float(og.sim.get_sim_step_dt()))
    except ValueError as e:
        raise SystemExit(f"refused: {e}")
    steps_per_tick = time_base_rec["steps_per_tick"]
    # the re-arm clock counts og.sim.current_time: one physics step must advance it by one physics step, or the knife would
    # re-arm at the wrong time (or never). Checked once here, and recorded.
    t_before = float(og.sim.current_time)
    og.sim.step_physics()
    clock_step = float(og.sim.current_time) - t_before
    if abs(clock_step - time_base_rec["physics_dt_s"]) > 1e-6:
        raise SystemExit(f"refused: og.sim.current_time advances {clock_step:.9f} s per physics step, not "
                         f"{time_base_rec['physics_dt_s']:.9f} s; the knife re-arm clock would be wrong")
    time_base_rec["sim_clock_step_s"] = clock_step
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
    cuc = USDObject(name="cucumber", usd_path=CUC_USD, fixed_base=False,
                    cutting={"role": "cuttable", "force_per_mm_n": force_per_mm_n})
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

    dR = {n: int(right.joints[n].dof_indices[0]) for n in right.joints.keys()}
    dL = {n: int(left.joints[n].dof_indices[0]) for n in left.joints.keys()}
    idxR = th.tensor([dR[n] for n in ARM + [JAW_1, JAW_2]], dtype=th.long)
    idxL = th.tensor([dL[n] for n in ARM + [JAW_1, JAW_2]], dtype=th.long)
    # the arm joints' armature and the solver's position iterations, set now that the robots exist, and read back into the json.
    # The jaws keep armature 0 (drive_settings.JAWS_NOTE); ARM_ARMATURE 0 reproduces the coupled conditioning of the earlier episodes.
    arm_read, jaws_read = {}, {}
    for side, robot_, dd in (("right", right, dR), ("left", left, dL)):
        arm_idx = th.tensor([dd[n] for n in ARM], dtype=th.long)
        jaw_idx = th.tensor([dd[JAW_1], dd[JAW_2]], dtype=th.long)
        robot_._articulation_view.set_armatures(th.tensor([[ARM_ARMATURE] * 7], dtype=th.float), joint_indices=arm_idx)
        robot_.solver_position_iteration_count = SOLVER_POS_ITER
        arm_read[side] = _read_armature(robot_, arm_idx)
        jaws_read[side] = _read_armature(robot_, jaw_idx)
    solver_pos, solver_vel = _read_solver(right)
    self_flag = _self_collision_flag(right)
    solver_info = press_control.solver_record(solver_pos, solver_vel, float(og.sim.get_physics_dt()), self_flag)
    solver_info["self_collisions_read"] = self_flag
    solver_info["position_iterations_set"] = SOLVER_POS_ITER
    solver_info["left_arm_read_back_position_velocity"] = list(_read_solver(left))

    def drive_readback():
        """The stiffness, damping and max_effort of the arm joints and the jaws, both arms, as the simulator reports them (K3). Read
        only: the physics does not change."""
        return {side: {jn: {"stiffness": float(robot_.joints[jn].stiffness), "damping": float(robot_.joints[jn].damping),
                            "max_effort": float(robot_.joints[jn].max_effort)} for jn in ARM + [JAW_1, JAW_2]}
                for side, robot_ in (("left", left), ("right", right))}

    DRIVE_START = drive_readback()  # after the armature and solver settings, before the episode
    LOW = np.array([float(left.joints[n].lower_limit) for n in ARM])
    HIGH = np.array([float(left.joints[n].upper_limit) for n in ARM])
    LOW_R = np.array([float(right.joints[n].lower_limit) for n in ARM])
    HIGH_R = np.array([float(right.joints[n].upper_limit) for n in ARM])

    def teleport(robot, index, vals):
        t = th.tensor([[*vals]], dtype=th.float)
        robot.set_joint_positions(t, indices=index, drive=True)
        robot.set_joint_positions(t, indices=index, drive=False)
        # a teleport keeps the joints' velocities, and the IK probes leave one that carries into the start (P0-7)
        robot.set_joint_velocities(th.zeros_like(t), indices=index, drive=False)

    def gravity(robot, dd):
        g = robot._articulation_view.get_generalized_gravity_forces()[0]
        return [float(g[dd[n]]) for n in ARM]

    def knife_ff(robot, dd):
        """The knife's weight as the arm's feedforward: knife_feedforward.knife_gravity_term, times KNIFE_FF_SCALE."""
        _, q_G = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        term = knife_feedforward.knife_gravity_term(robot._articulation_view, [dd[n] for n in ARM],
                                                    gripper_base_quat_xyzw=[float(v) for v in q_G])
        return [KNIFE_FF_SCALE * v for v in term]

    def jaws(gear):
        j = GEAR_M_PER_RAD * float(gear)
        return -j, j

    def tool_pose(robot):
        p, q = robot.links["tool_frame"].get_position_orientation()
        return np.array([float(v) for v in p]), np.array([float(v) for v in q])

    def set_arm_q(robot, index, q, gear):
        """Put an arm's joints at q (gripper at ``gear``) and let one physics step update the poses: forward kinematics."""
        teleport(robot, index, [*q, *jaws(gear)])
        og.sim.step_physics()

    def set_left_q(q):
        set_arm_q(left, idxL, q, 0.0)

    def control_pose(robot):
        """The controlled point and its rotation: the left tool frame, or the right knife's edge midpoint (the knife is rigid
        to the right Gripper_Base, so the point is fixed in that frame)."""
        if robot is left:
            p, qq = tool_pose(left)
            return p, Rot.from_quat(qq).as_matrix()
        # The knife is a separate body that lags the wrist for a step after a teleport: the IK reads the wrist link and the mount (K1).
        gp, gq = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        K = mat([float(v) for v in gp], [float(v) for v in gq]) @ T_G_KNIFE
        return (K @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3], K[:3, :3]

    def arm_jacobian(robot, dd):
        """The 6 x 7 Jacobian of the controlled point, from the Gripper_Base body's Jacobian."""
        view = robot._articulation_view
        gi = list(view._body_names).index("Gripper_Base_v1_1")
        J = view.get_jacobians()[0][gi].cpu().numpy()
        Jv, Jw = J[:3, :], J[3:, :]
        pG, _ = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        pC, _ = control_pose(robot)
        r = pC - np.array([float(v) for v in pG])
        Sr = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        return np.vstack([Jv - Sr @ Jw, Jw])[:, [dd[n] for n in ARM]]

    def solve_ik(robot, index, dd, lo, hi, q0, p_goal, R_goal, gear, iters=80, lam=0.02, q_ref=None):
        """Damped least squares on the controlled point's pose, warm-started at q0 and kept inside the joint limits.

        q_ref (optional): the clean command. A null-space pull keeps the solution on its branch, so a small offset moves
        the command a little rather than jumping to another joint configuration with the same hand pose; each step is
        capped at 0.1 rad per joint.
        """
        q = np.clip(np.asarray(q0, dtype=np.float64), lo, hi)
        for _ in range(iters):
            set_arm_q(robot, index, q, gear)
            p, R = control_pose(robot)
            e_p = p_goal - p
            e_r = Rot.from_matrix(R_goal @ R.T).as_rotvec()
            if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 2e-3:
                break
            J = arm_jacobian(robot, dd)
            e = np.concatenate([e_p, e_r])
            Jp = J.T @ np.linalg.inv(J @ J.T + lam ** 2 * np.eye(6))
            dq = Jp @ e
            if q_ref is not None:
                dq = dq + (np.eye(7) - Jp @ J) @ (0.5 * (np.asarray(q_ref, dtype=np.float64) - q))
            q = np.clip(q + np.clip(dq, -0.1, 0.1), lo, hi)
        set_arm_q(robot, index, q, gear)
        p, R = control_pose(robot)
        resid = (float(np.linalg.norm(p_goal - p)) * 1000,
                 float(np.linalg.norm(Rot.from_matrix(R_goal @ R.T).as_rotvec())))
        return q, resid

    def ik_left(q0, p, R):
        return solve_ik(left, idxL, dL, LOW, HIGH, q0, p, R, 0.0)

    def ik_right(q0, p, R):
        return solve_ik(right, idxR, dR, LOW_R, HIGH_R, q0, p, R, GEAR_CLOSED)

    # ---- the set-up, before any tick: the grasp point, the layout's cut point, the front camera, the left arm's path -----
    teleport(right, idxR, [*ZERO, *jaws(GEAR_CLOSED)])
    teleport(left, idxL, [*ZERO, *jaws(0.0)])
    # The knife is parked far away through the planning and the set-up (review K2): the IK, the camera framing and the left arm's
    # path never see it, and it joins the wrist once, in the attach block before the start settle. The collision filter against the
    # wrist links is set up here, before the knife is parked, as before.
    PARK_POS = np.array([3.0, 3.0, 3.0])  # m, far from every body; the knife rests here, gravity off, until the attach block

    def park_knife():
        """The knife at rest far away, gravity off (review K2)."""
        knife.set_position_orientation(position=th.tensor(PARK_POS, dtype=th.float),
                                       orientation=th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float))
        knife.set_linear_velocity(th.zeros(3, dtype=th.float))
        knife.set_angular_velocity(th.zeros(3, dtype=th.float))
        knife.root_link.disable_gravity()

    frel = lazy.pxr.UsdPhysics.FilteredPairsAPI.Apply(og.sim.stage.GetPrimAtPath(knife.root_link.prim_path)).GetFilteredPairsRel()
    for jn in ATTACH_FILTER_LINKS:
        frel.AddTarget(lazy.pxr.Sdf.Path(right.links[jn].prim_path))
    park_knife()
    for _ in range(30):
        og.sim.step_physics()

    # the grasp point: the tool frame at research 1's grasp configuration
    set_left_q(q_left_research)
    p_grasp, quat_grasp = tool_pose(left)
    R_grasp = Rot.from_quat(quat_grasp).as_matrix()
    # the right tool at the cut's first pose, for the front camera's framing
    teleport(right, idxR, [*q_h30, *jaws(GEAR_CLOSED)])
    og.sim.step_physics()
    p_right_h30, _ = tool_pose(right)
    teleport(right, idxR, [*ZERO, *jaws(GEAR_CLOSED)])

    # the front camera: aimed at the board's centre from between the arms, the distance fitted to a 70 % frame fill
    cam_front = cams["front"]
    cam_front.focal_length = FRONT_FOCAL_MM
    ap_h = float(cam_front.horizontal_aperture)
    focal_px = IMG * FRONT_FOCAL_MM / ap_h  # square pixels at 224 × 224
    cx = cy = IMG / 2.0
    frame_points = np.array([[x, y, z] for x in (-0.15, 0.15) for y in (0.05, 0.31) for z in (BOARD_TOP_Z,)]
                            + [CUC_CENTRE + np.array([dx, dy, dz]) for dx in (-0.02, 0.02) for dy in (-0.10, 0.10)
                               for dz in (-0.02, 0.02)]
                            + [p_grasp, p_right_h30])
    # the search: for each elevation, the distance at which the larger fill reaches FRONT_FILL_MAX; keep the elevation whose
    # smaller fill is largest, so the board, the stand-in and both tools fill the frame as evenly as this lens allows
    best = None
    for elev_deg in range(20, 81, 2):
        el = np.radians(elev_deg)
        direction = np.array([FRONT_HORIZONTAL[0] * np.cos(el), FRONT_HORIZONTAL[1] * np.cos(el), np.sin(el)])
        lo, hi = 0.05, 3.0
        for _ in range(50):
            d = 0.5 * (lo + hi)
            eye = BOARD_CENTRE + d * direction
            R_cam = Rot.from_quat(look_at_quat(eye, BOARD_CENTRE)).as_matrix()
            fw, fh = project_fill(frame_points, eye, R_cam, focal_px, cx, cy)
            if max(fw, fh) > FRONT_FILL_MAX:
                lo = d
            else:
                hi = d
        eye = BOARD_CENTRE + hi * direction
        R_cam = Rot.from_quat(look_at_quat(eye, BOARD_CENTRE)).as_matrix()
        fw, fh = project_fill(frame_points, eye, R_cam, focal_px, cx, cy)
        if best is None or min(fw, fh) > best["min_fill"]:
            best = {"elevation_deg": elev_deg, "eye": eye, "fill_width": fw, "fill_height": fh, "min_fill": min(fw, fh)}
    front_eye = best["eye"]
    front_quat = look_at_quat(front_eye, BOARD_CENTRE)
    cam_front.set_position_orientation(position=th.tensor(front_eye, dtype=th.float),
                                       orientation=th.tensor(front_quat, dtype=th.float))
    front_fit = {"eye_m": front_eye.tolist(), "target_m": BOARD_CENTRE.tolist(), "focal_length_mm": FRONT_FOCAL_MM,
                 "horizontal_aperture_mm": ap_h, "elevation_deg": best["elevation_deg"],
                 "fill_width": round(best["fill_width"], 3), "fill_height": round(best["fill_height"], 3),
                 "fill_rule": "the larger fill at %.2f, the elevation that balances the two fills best" % FRONT_FILL_MAX,
                 "points": "board top corners, the stand-in's ends and sides, both tool points"}

    # the approach. The clean plans are the joint lines that converged in the earlier runs: L1 from zero to the pre-grasp
    # point, L2 the IK descent to the grasp point, R1 and R2 from zero to the layout's 60 and 30 mm poses. An approach tick's
    # command is IK( hand pose of the clean plan + DART offset ), warm-started at the clean command: the label stays the
    # clean plan, and the command follows the offset (tofu_dart.py, copied unchanged). Offsets fall to zero at the contact.
    p_pre = p_grasp + np.array([0.0, 0.0, PRE_GRASP_LIFT_M])
    q_pre, res_pre = ik_left(q_left_research, p_pre, R_grasp)
    q_h30_ik = np.asarray(q_h30, dtype=np.float64)
    # one integer per arm, from SeedSequence([seed, 0xDA27, arm]) (left arm 0, right arm 1): distinct across seeds and arms
    dart_seed = {arm: int(np.random.SeedSequence([SEED, tofu_dart.RNG_TAG, arm]).generate_state(1)[0]) for arm in (0, 1)}
    noise_L = tofu_dart.DartNoise(dart_seed[0], SIGMA_MM * 1e-3, DART_TAU_S, DART_CLIP_M) if SIGMA_MM > 0 else None
    noise_R = tofu_dart.DartNoise(dart_seed[1], SIGMA_MM * 1e-3, DART_TAU_S, DART_CLIP_M) if SIGMA_MM > 0 else None

    def lerp_q(a_q, b_q, n):
        a_q, b_q = np.asarray(a_q, dtype=np.float64), np.asarray(b_q, dtype=np.float64)
        return [a_q + (k / n) * (b_q - a_q) for k in range(1, n + 1)]

    def exec_with_offset(robot, index, dd, lo, hi, q_clean, off, gear):
        """The command of a tick: IK of the clean hand pose moved by the DART offset (x, y), warm-started at the clean command."""
        if not np.any(off):
            return np.asarray(q_clean, dtype=np.float64).copy(), (0.0, 0.0)
        set_arm_q(robot, index, q_clean, gear)
        p, R = control_pose(robot)
        return solve_ik(robot, index, dd, lo, hi, q_clean, p + np.array([off[0], off[1], 0.0]), R, gear, q_ref=q_clean)

    # L1: the joint line from zero to the pre-grasp point; the offset (weight 1)
    L1_clean = lerp_q(ZERO, q_pre, 15)
    L1_off, L1_exec, res_L1 = [], [], []
    for k, q_c in enumerate(L1_clean):
        off = tofu_dart.step_offset(noise_L, 1.0, k * DART_DT)
        q_e, r_e = exec_with_offset(left, idxL, dL, LOW, HIGH, q_c, off, 0.0)
        L1_off.append(off); L1_exec.append(q_e); res_L1.append(r_e)

    # L2: the IK descent to the grasp point (clean), the offset falling to zero at the grasp
    L2_clean, res_path = [], []
    q_run = q_pre
    for j in range(12):
        p_j = p_pre + (j + 1) / 12.0 * (p_grasp - p_pre)
        q_c, r_c = ik_left(q_run, p_j, R_grasp)
        L2_clean.append(q_c); res_path.append(r_c)
        q_run = q_c
    q_hold = L2_clean[-1].copy()
    L2_off, L2_exec, res_L2 = [], [], []
    for j, q_c in enumerate(L2_clean):
        w = 1.0 - tofu_dart.min_jerk((j + 1) / 12.0)
        off = tofu_dart.step_offset(noise_L, w, (15 + j) * DART_DT)
        q_e, r_e = exec_with_offset(left, idxL, dL, LOW, HIGH, q_c, off, 0.0)
        L2_off.append(off); L2_exec.append(q_e); res_L2.append(r_e)

    # R1 and R2: the joint lines from zero to the layout's 60 mm pose and from there to the 30 mm pose; the offset on R1
    # (weight 1) and on R2 (falling to zero at the 30 mm pose, where the knife meets the cut)
    R1_clean = lerp_q(ZERO, q_h60, 15)
    R1_off, R1_exec, res_R1 = [], [], []
    for k, q_c in enumerate(R1_clean):
        off = tofu_dart.step_offset(noise_R, 1.0, k * DART_DT)
        q_e, r_e = exec_with_offset(right, idxR, dR, LOW_R, HIGH_R, q_c, off, GEAR_CLOSED)
        R1_off.append(off); R1_exec.append(q_e); res_R1.append(r_e)
    R2_clean = lerp_q(q_h60, q_h30, 10)
    R2_off, R2_exec, res_R2 = [], [], []
    for j, q_c in enumerate(R2_clean):
        w = 1.0 - tofu_dart.min_jerk((j + 1) / 10.0)
        off = tofu_dart.step_offset(noise_R, w, (15 + j) * DART_DT)
        q_e, r_e = exec_with_offset(right, idxR, dR, LOW_R, HIGH_R, q_c, off, GEAR_CLOSED)
        R2_off.append(off); R2_exec.append(q_e); res_R2.append(r_e)

    # the left arm's lift (L5b): clean, no DART
    q_lift, res_lift = [], []
    q_run = q_hold
    p_lift = p_grasp + np.array([0.0, 0.0, PRE_GRASP_LIFT_M])
    for k in range(1, 11):
        p_k = p_grasp + (k / 10.0) * (p_lift - p_grasp)
        q_run, r_k = ik_left(q_run, p_k, R_grasp)
        q_lift.append(q_run.copy())
        res_lift.append(r_k)

    # the wrist cameras: one fixed mount each, in the Gripper_Base frame, chosen at a representative pose and kept
    for cam_name in ("wrist_left", "wrist_right"):
        cams[cam_name].focal_length = FRONT_FOCAL_MM
    focal_wrist = IMG * FRONT_FOCAL_MM / float(cams["wrist_left"].horizontal_aperture)

    def link_boxes(robot, names):
        out = []
        for n in names:
            lo, hi = robot.links[n].aabb
            out.append((np.array([float(v) for v in lo]), np.array([float(v) for v in hi])))
        return out

    def all_link_boxes(robot):
        out = []
        for n in robot.links:
            try:
                out += link_boxes(robot, [n])
            except Exception:  # noqa: BLE001 - a link without collision geometry has no box
                continue
        return out

    def gripper_pose(robot):
        p, q = robot.links["Gripper_Base_v1_1"].get_position_orientation()
        return np.array([float(v) for v in p]), Rot.from_quat([float(v) for v in q]).as_matrix()

    # the left camera: at the grasp (the L2 end), aimed at the stand-in
    set_left_q(q_hold)
    G_l, R_l = gripper_pose(left)
    LEFT_MOUNT = wm.choose_mount(G_l, R_l, CUC_CENTRE, occlusion_boxes=link_boxes(left, GRIPPER_LINKS),
                                 body_boxes=all_link_boxes(left), focal_px=focal_wrist, width=IMG, height=IMG)
    # the right camera: at the 80 mm bottom pose (h0), aimed at the cut point (the knife edge midpoint), the stand-in in view
    teleport(right, idxR, [*q_h0_rep, *jaws(GEAR_CLOSED)])
    og.sim.step_physics()
    G_r, R_r = gripper_pose(right)
    # the knife is rigid to the right Gripper_Base, so the cut point is fixed in that frame (the knife edge midpoint)
    cut_world = (mat(G_r, Rot.from_matrix(R_r).as_quat()) @ T_G_KNIFE @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]
    # the knife's box is the box of the knife on the wrist: the knife is placed there at rest for one physics step, read, and parked
    # again (review K2; the knife is parked until the attach block)
    K_r = mat(G_r, Rot.from_matrix(R_r).as_quat()) @ T_G_KNIFE
    knife.set_position_orientation(position=th.tensor(K_r[:3, 3], dtype=th.float),
                                   orientation=th.tensor(Rot.from_matrix(K_r[:3, :3]).as_quat(), dtype=th.float))
    knife.set_linear_velocity(th.zeros(3, dtype=th.float))
    knife.set_angular_velocity(th.zeros(3, dtype=th.float))
    og.sim.step_physics()
    knife_lo, knife_hi = knife.root_link.aabb
    knife_box = [(np.array([float(v) for v in knife_lo]), np.array([float(v) for v in knife_hi]))]
    park_knife()
    RIGHT_MOUNT = wm.choose_mount(G_r, R_r, cut_world, occlusion_boxes=link_boxes(right, GRIPPER_LINKS),
                                  body_boxes=all_link_boxes(right) + knife_box, focal_px=focal_wrist, width=IMG, height=IMG,
                                  extra_points=[CUC_CENTRE])
    if LEFT_MOUNT is None or RIGHT_MOUNT is None:
        raise SystemExit("refused: no fixed wrist mount meets the rule (outside the bodies, cut point in the central 40 %)")

    # back to the episode's start: the left arm at zero (the start settle runs once the tick functions exist, below)
    teleport(left, idxL, [*ZERO, *jaws(0.0)])
    teleport(right, idxR, [*ZERO, *jaws(GEAR_CLOSED)])
    # the knife joins the wrist here, once, before the start settle (review K2): it was parked far away through the planning, so no
    # teleport during the planning dragged it through a joint. The arms are at zero with the knife free (gravity off); the knife goes
    # to Gripper_Base x T_G_KNIFE with zero velocity, gravity comes back on, and the joint is made (2026-11-14: the start-pose attach).
    knife_joint_path = "/World/knife_wrist_fixed_joint"
    knife_before = np.array([float(v) for v in knife.get_position_orientation()[0]])  # the parking place: not attached before
    if og.sim.stage.GetPrimAtPath(knife_joint_path).IsValid():  # no joint exists before this attach (review K2)
        og.sim.stage.RemovePrim(lazy.pxr.Sdf.Path(knife_joint_path))
    knife.root_link.disable_gravity()
    for _ in range(30):
        og.sim.step_physics()
    gp_s, gq_s = right.links["Gripper_Base_v1_1"].get_position_orientation()
    K_start = mat([float(v) for v in gp_s], [float(v) for v in gq_s]) @ T_G_KNIFE
    kq_s = Rot.from_matrix(K_start[:3, :3]).as_quat()
    knife.set_position_orientation(position=th.tensor(K_start[:3, 3], dtype=th.float), orientation=th.tensor(kq_s, dtype=th.float))
    knife.set_linear_velocity(th.zeros(3, dtype=th.float))
    knife.set_angular_velocity(th.zeros(3, dtype=th.float))
    og.sim.step_physics()
    knife.root_link.enable_gravity()
    fj_s = lazy.pxr.UsdPhysics.FixedJoint.Define(og.sim.stage, knife_joint_path)
    fj_s.CreateBody0Rel().SetTargets([lazy.pxr.Sdf.Path(right.links["Gripper_Base_v1_1"].prim_path)])
    fj_s.CreateBody1Rel().SetTargets([lazy.pxr.Sdf.Path(knife.root_link.prim_path)])
    fj_s.CreateLocalPos0Attr().Set(lazy.pxr.Gf.Vec3f(*[float(v) for v in T_G_KNIFE[:3, 3]]))
    qT_s = Rot.from_matrix(T_G_KNIFE[:3, :3]).as_quat()
    fj_s.CreateLocalRot0Attr().Set(lazy.pxr.Gf.Quatf(float(qT_s[3]), float(qT_s[0]), float(qT_s[1]), float(qT_s[2])))
    fj_s.CreateLocalPos1Attr().Set(lazy.pxr.Gf.Vec3f(0, 0, 0))
    fj_s.CreateLocalRot1Attr().Set(lazy.pxr.Gf.Quatf(1, 0, 0, 0))
    og.sim.step_physics()
    knife_attach = {"joint": knife_joint_path, "free_steps": 30, "parked_at_m": PARK_POS.tolist(),
                    "knife_moved_mm": round(float(np.linalg.norm(K_start[:3, 3] - knife_before)) * 1000.0, 3)}

    def place_cuc():
        """The cucumber at its start pose, at rest."""
        cuc.set_position_orientation(position=th.tensor(CUC_CENTRE, dtype=th.float), orientation=th.tensor(CUC_QUAT, dtype=th.float))
        cuc.set_linear_velocity(th.zeros(3, dtype=th.float))
        cuc.set_angular_velocity(th.zeros(3, dtype=th.float))

    place_cuc()

    # ---- the expert's targets, per tick: the clean plan (the labels) and the executed command (with the DART offset) ----
    hold0 = pack(ZERO, 0.0, ZERO, GEAR_CLOSED)
    grip_from = pack(q_hold, 0.0, ZERO, GEAR_CLOSED)
    grip16 = pack(q_hold, GEAR_GRIP, ZERO, GEAR_CLOSED)
    NO_DART = np.zeros((2, 2))
    clean, exe, dart = {}, {}, {}

    def linear(a, b, n):
        return [a + (k + 1) / n * (b - a) for k in range(n)]

    def both(code, seq):
        clean[code], exe[code], dart[code] = seq, seq, [NO_DART] * len(seq)

    both(0, [hold0] * 3)
    clean[1] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L1_clean]
    exe[1] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L1_exec]
    dart[1] = [np.array([o, [0.0, 0.0]]) for o in L1_off]
    clean[2] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L2_clean]
    exe[2] = [pack(q, 0.0, ZERO, GEAR_CLOSED) for q in L2_exec]
    dart[2] = [np.array([o, [0.0, 0.0]]) for o in L2_off]
    both(3, linear(grip_from, grip16, 5))
    both(4, [grip16] * 3)
    clean[5] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R1_clean]
    exe[5] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R1_exec]
    dart[5] = [np.array([[0.0, 0.0], o]) for o in R1_off]
    clean[6] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R2_clean]
    exe[6] = [pack(q_hold, GEAR_GRIP, qR, GEAR_CLOSED) for qR in R2_exec]
    dart[6] = [np.array([[0.0, 0.0], o]) for o in R2_off]
    both(7, [pack(q_hold, GEAR_GRIP, q_h30_ik, GEAR_CLOSED)] * 15)
    both(8, linear(pack(q_hold, GEAR_GRIP, q_h30_ik, GEAR_CLOSED), pack(q_hold, GEAR_GRIP, q_h0, GEAR_CLOSED), 10))
    both(9, linear(clean[8][-1], pack(q_hold, GEAR_GRIP, q_h60, GEAR_CLOSED), 10))
    both(10, linear(clean[9][-1], pack(q_hold, 0.0, q_h60, GEAR_CLOSED), 5))
    both(11, [pack(q, 0.0, q_h60, GEAR_CLOSED) for q in q_lift])
    assert all(len(clean[c]) == n == len(exe[c]) == len(dart[c]) for c, _, n in PHASES), "a phase's targets do not match its ticks"
    plan_clean, plan_exec, plan_dart = clean, exe, dart

    cur = {"target": hold0.copy(), "blade": [], "grav_left": np.zeros(7), "grav_right": np.zeros(7), "tick": 0, "phase": 0}
    arm_hits = []

    def apply_targets(tgt):
        """The tick's drive targets and the gravity and knife feedforward, by FF_ROUTE. The effort route (the default) sends the
        clean targets and the feedforward as the arm joints' efforts: the drive's clamp covers the PD term alone and the feedforward
        adds on top. The target route folds the feedforward into the drive target, q_target + ff / kp, with no arm effort, so the
        clamp covers PD + FF together (variant 4, probe_drive_semantics 2026-11-13). The modelled demand is the same on both."""
        qLt, gLt, qRt, gRt = tgt[:7], tgt[7], tgt[8:15], tgt[15]
        jl, jlr = jaws(gLt)
        jr, jrr = jaws(gRt)
        if FF_ROUTE == "target":
            g_right = np.array([a + b for a, b in zip(gravity(right, dR), knife_ff(right, dR))])
            g_left = np.array(gravity(left, dL))
            right.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qRt, g_right), jr, jrr]], dtype=th.float),
                                      indices=idxR, drive=True)
            right.set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=idxR[7:])  # the jaws only: no effort on the arm joints
            left.set_joint_positions(th.tensor([[*effort_model.drive_target_with_ff(qLt, g_left), jl, jlr]], dtype=th.float),
                                     indices=idxL, drive=True)
            left.set_joint_efforts(th.zeros((1, 2), dtype=th.float), indices=idxL[7:])  # the jaws only: no effort on the arm joints
        else:
            right.set_joint_positions(th.tensor([[*qRt, jr, jrr]], dtype=th.float), indices=idxR, drive=True)
            g_right = [a + b for a, b in zip(gravity(right, dR), knife_ff(right, dR))]
            right.set_joint_efforts(th.tensor([[*g_right, 0.0, 0.0]], dtype=th.float), indices=idxR)
            left.set_joint_positions(th.tensor([[*qLt, jl, jlr]], dtype=th.float), indices=idxL, drive=True)
            g_left = gravity(left, dL)
            left.set_joint_efforts(th.tensor([[*g_left, 0.0, 0.0]], dtype=th.float), indices=idxL)
        cur["grav_left"], cur["grav_right"] = np.array(g_left), np.array(g_right)

    def arm_contacts():
        """The left arm's contacts with the right arm or the knife (the knife is rigid to the right gripper), in this step."""
        hits = []
        for lname, link in left.links.items():
            for c in link.contact_list():
                s0, s1 = str(c.body0), str(c.body1)
                other = s1 if "left_arm" in s0 else s0
                if "right_arm" in other or "knife" in other:
                    dt = time_base.contact_dt(float(c.dt), time_base_rec["physics_dt_s"])
                    f = float(np.linalg.norm([float(v) for v in c.impulse])) / dt
                    if f > ARM_CONTACT_N:
                        hits.append(("L:" + lname, other.split("/")[-1], f))
        return hits

    arm_idx_L = [dL[n] for n in ARM]
    arm_idx_R = [dR[n] for n in ARM]
    model_prev = {"L": None, "R": None}
    steps_demand_all, steps_clipped_all = [], []

    def model_step(tgt, sink=None):
        """The drive model of this physics step, from the positions before it: the demand and the clipped output of each
        arm joint (modelled, not measured; see effort_model.py)."""
        dt_phys = time_base_rec["physics_dt_s"]
        qL = left.get_joint_positions().float().cpu().numpy()[arm_idx_L]
        qR = right.get_joint_positions().float().cpu().numpy()[arm_idx_R]
        qdL = effort_model.finite_difference(qL, model_prev["L"], dt_phys)
        qdR = effort_model.finite_difference(qR, model_prev["R"], dt_phys)
        outL, demL = effort_model.modelled_torque(tgt[:7], qL, qdL, cur["grav_left"], clamp_covers_ff=(FF_ROUTE == "target"))
        outR, demR = effort_model.modelled_torque(tgt[8:15], qR, qdR, cur["grav_right"], clamp_covers_ff=(FF_ROUTE == "target"))
        model_prev["L"], model_prev["R"] = qL.copy(), qR.copy()
        out, dem = np.concatenate([outL, outR]), np.concatenate([demL, demR])
        if sink is not None:  # the start settle: its own record, not the ticks'
            sink.append((out, dem))
            return
        cur["clipped"].append(out)
        cur["demand"].append(dem)
        steps_clipped_all.append(out)
        steps_demand_all.append(dem)

    def physics_step(tgt, sink=None):
        apply_targets(tgt)
        model_step(tgt, sink)
        og.sim.step_physics()
        scene.transition_rule_api.step()  # the rule's step (it runs once per physics step here, see rule.py)
        for pair_l, pair_r, f in arm_contacts():
            arm_hits.append({"tick": cur["tick"], "phase": cur["phase"], "pair": [pair_l, pair_r], "force_N": round(f, 3)})
        for (k, _c), run in cut_rule.monitor._runs.current.items():
            if k is knife and run["last"] == cut_rule.monitor._step:
                cur["blade"].append(float(run["steps"][-1][0]))

    # P0-7 (revised): the start settle. The arms hold their start poses through the tick's own physics step (the feedforward on,
    # the drive model, the rule's step); those steps go to their own record, so the tick arrays keep 12 steps per tick. The start
    # is checked after SETTLE_MIN_STEPS and then every effort_model.SETTLE_CHECK_STEPS; it has converged when settle_check says
    # so (the joints have stopped moving; the residual is what the feedforward leaves). A start not converged by SETTLE_MAX_STEPS,
    # or converged with a residual above effort_model.SETTLE_RESIDUAL_BOUND_DEG, refuses the episode. With strict=False (the
    # settle-only runs) nothing is refused: the state is returned as it stands.
    settle_target = np.concatenate([hold0[:7], hold0[8:15]])
    settle_target_deg = np.degrees(settle_target)
    phys_dt_settle = time_base_rec["physics_dt_s"]

    def settle_positions_deg():
        """The arm joints' positions in degrees (left 7 then right 7)."""
        qL = left.get_joint_positions().float().cpu().numpy()[arm_idx_L]
        qR = right.get_joint_positions().float().cpu().numpy()[arm_idx_R]
        return np.degrees(np.concatenate([qL, qR]))

    def settle_start(strict=True):
        rec, hist, checks = [], [settle_positions_deg()], []
        n = 0
        while True:
            for _ in range(SETTLE_MIN_STEPS if n == 0 else effort_model.SETTLE_CHECK_STEPS):
                physics_step(hold0, sink=rec)
                hist.append(settle_positions_deg())
                n += 1
            conv = effort_model.settle_check(np.array(hist), settle_target_deg, phys_dt_settle, rec[-1][1],
                                             first_check=SETTLE_MIN_STEPS)
            checks.append([n, conv["residual_max_deg"]])
            if conv["converged"] or n >= SETTLE_MAX_STEPS:
                break
        if strict and not conv["converged"]:
            raise SystemExit(f"refused: the start did not converge in {n} physics steps ({conv['reason']}); the residual (deg, "
                             f"left 7 then right 7) {conv['residual_deg']}, the last demand (N·m) "
                             f"{np.round(rec[-1][1], 3).tolist()}, the largest residual at each check {checks}")
        if strict and conv["residual_max_deg"] > effort_model.SETTLE_RESIDUAL_BOUND_DEG:
            raise SystemExit(f"refused: the start converged with a residual of {conv['residual_max_deg']} deg, above the bound of "
                             f"{effort_model.SETTLE_RESIDUAL_BOUND_DEG} deg; the residual (deg) {conv['residual_deg']}, the "
                             f"feedforward error estimate (N·m) {conv['residual_pd_nm']}")
        return n, conv, rec, checks

    def knife_pose():
        p, q = knife.root_link.get_position_orientation()
        return np.array([float(v) for v in p]), np.array([float(v) for v in q])

    def knife_edge_world():
        p, q = knife_pose()
        return (mat(p, q) @ np.array([KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]

    def set_wrist_cameras():
        """Each wrist camera is rigidly fixed to its Gripper_Base, through the mount chosen at setup."""
        for name, robot, mount in (("wrist_left", left, LEFT_MOUNT), ("wrist_right", right, RIGHT_MOUNT)):
            G, R = gripper_pose(robot)
            pos, quat = wm.world_pose(G, R, mount)
            cams[name].set_position_orientation(position=th.tensor(pos, dtype=th.float), orientation=th.tensor(quat, dtype=th.float))

    def read_all():
        out = {}
        for n in ("front", "wrist_left", "wrist_right"):
            obs = cams[n].get_obs()
            rgb = obs[0]["rgb"] if isinstance(obs, tuple) else obs["rgb"]
            out[n] = np.asarray(rgb)[..., :3].astype(np.uint8)
        return out

    def capture(with_convergence=False):
        """Observe the tick: pose the wrist cameras, render RENDERS_PER_TICK times, and read after the last render; that read is
        the observation. The first read is kept for DIAG. With with_convergence, eight more renders (no physics) show whether
        the observation has converged: the mean absolute difference (0-255) of each camera from the converged read."""
        set_wrist_cameras()
        first = None
        for k in range(RENDERS_PER_TICK):
            og.sim.render()
            if DIAG and k == 0:  # the first read is for the DIAG record only
                first = read_all()
        obs = read_all()
        conv = None
        if with_convergence:
            for _ in range(8):
                og.sim.render()
            after = read_all()
            conv = {n: float(np.abs(obs[n].astype(np.float32) - after[n].astype(np.float32)).mean()) for n in obs}
        return obs, first, conv

    def jaw_touch_cuc():
        out = []
        for jn in JAW_LINKS:
            out.append(any("cucumber" in str(c.body0) or "cucumber" in str(c.body1) for c in left.links[jn].contact_list()))
        return np.array(out)

    # the start settle (P0-7), then the cucumber back at its start pose, at rest
    settle_steps, conv, settle_rec, settle_checks = settle_start(strict=True)
    place_cuc()
    settle_demand = np.array([d for _, d in settle_rec], dtype=np.float32)
    res = np.array(conv["residual_deg"])
    settle_info = {"settle_physics_steps": settle_steps, "settle_converged": conv["converged"],
                   "settle_criterion": ("converged: the largest joint error changes by less than 0.02 deg between the last three "
                                        "checks (every 30 physics steps from step 60); the last step's joint speed (finite "
                                        "difference) under 0.05 deg/s on every joint; the last demand under the 2.94 N·m stall "
                                        "limit; refused if not converged by step 300, or if the residual is above 1.0 deg"),
                   "settle_residual_bound_note": "1.0 deg is an arbitrary guard, about three times the 0.35 deg of right joint 3 "
                                                 "in _smoke_p0b; it is not a physical bound",
                   "settle_residual_deg": conv["residual_deg"], "settle_residual_pd_nm": conv["residual_pd_nm"],
                   "settle_residual_max_deg": conv["residual_max_deg"],
                   "settle_residual_max_left_deg": round(float(np.abs(res[:7]).max()), 5),
                   "settle_residual_max_right_deg": round(float(np.abs(res[7:]).max()), 5),
                   "settle_checks_residual_max_deg": settle_checks,
                   "settle_change_last_deg": conv.get("last_change_deg"),
                   "settle_velocity_last_deg_s": conv.get("velocity_last_deg_s"),
                   "settle_demand_last_max_N_m": conv["demand_last_max_N_m"],
                   "settle_min_steps": SETTLE_MIN_STEPS, "settle_check_steps": effort_model.SETTLE_CHECK_STEPS,
                   "settle_max_steps": SETTLE_MAX_STEPS,
                   "settle_demand_absmax_N_m": [round(float(v), 4) for v in np.abs(settle_demand).max(axis=0)],
                   "settle_demand_order": "per arm joint, left 7 then right 7; the steps are in episode.npz as settle_torque_demand_steps"}

    # warm-up: the renderer's first frames show old views (the tick-0 images of the first run); render until they settle
    for _ in range(3):
        set_wrist_cameras()
        og.sim.render()
        read_all()

    keys = ("front", "wrist_left", "wrist_right", "state", "action", "action_exec", "ee_left", "ee_right", "knife",
            "ff_gravity_torque", "torque_model_clipped_mean", "torque_demand_absmax", "phase", "blade_force_N", "stand_in", "jaw_touch", "dart_offset")
    rec = {k: [] for k in keys}
    diag = {"first_read_front": [], "first_read_wrist_left": [], "first_read_wrist_right": [],
            "render_convergence_mean_abs_0_255": []}  # per tick: front, wrist_left, wrist_right (DIAG only)
    phase_start = {}
    phases_run = []
    stopped = None
    gate_result = None
    tick = 0
    for code, name, n_ticks in PHASES:
        phase_start[name] = tick
        if name == "L3":  # the grip: the jaws' effort capped at 42.6 N, the drive beyond their limits (cut_once.py)
            for jn in (JAW_1, JAW_2):
                left.joints[jn].max_effort = GRIP_N
        for i in range(n_ticks):
            cur["blade"] = []
            cur["clipped"], cur["demand"] = [], []
            cur["tick"], cur["phase"] = tick, code
            imgs, first, conv = capture(with_convergence=DIAG)
            qLs = [float(left.get_joint_positions().float()[dL[n]]) for n in ARM]
            qRs = [float(right.get_joint_positions().float()[dR[n]]) for n in ARM]
            gL = float(left.get_joint_positions().float()[dL[JAW_2]]) / GEAR_M_PER_RAD
            gR = float(right.get_joint_positions().float()[dR[JAW_2]]) / GEAR_M_PER_RAD
            pl, ql = tool_pose(left)
            pr, qr = tool_pose(right)
            kp, kq = knife_pose()
            alive = scene.object_registry("name", "cucumber") is not None
            cp, cq = cuc.get_position_orientation() if alive else (None, None)
            rec["front"].append(imgs["front"])
            rec["wrist_left"].append(imgs["wrist_left"])
            rec["wrist_right"].append(imgs["wrist_right"])
            rec["state"].append(np.array([*qLs, gL, *qRs, gR]))
            rec["ee_left"].append(np.concatenate([pl, ql]))
            rec["ee_right"].append(np.concatenate([pr, qr]))
            rec["knife"].append(np.concatenate([kp, kq]))
            rec["phase"].append(code)
            rec["stand_in"].append(np.concatenate([[float(v) for v in cp], [float(v) for v in cq]]) if alive
                                   else np.full(7, np.nan))
            rec["jaw_touch"].append(jaw_touch_cuc())
            if DIAG:
                diag["first_read_front"].append(first["front"])
                diag["first_read_wrist_left"].append(first["wrist_left"])
                diag["first_read_wrist_right"].append(first["wrist_right"])
                diag["render_convergence_mean_abs_0_255"].append([conv[n] for n in ("front", "wrist_left", "wrist_right")])
            tgt_clean = plan_clean[code][i]
            tgt = plan_exec[code][i]
            start = cur["target"].copy()
            for s in range(steps_per_tick):
                physics_step(start + (s + 1) / steps_per_tick * (tgt - start))
            cur["target"] = tgt.copy()
            rec["action"].append(tgt_clean.copy())
            rec["action_exec"].append(tgt.copy())
            rec["dart_offset"].append(plan_dart[code][i].copy())
            rec["ff_gravity_torque"].append(np.array([*cur["grav_left"], 0.0, *cur["grav_right"], 0.0]))
            clip_arr, dem_arr = np.array(cur["clipped"]), np.array(cur["demand"])
            rec["torque_model_clipped_mean"].append(np.concatenate(
                [clip_arr[:, :7].mean(0), [0.0], clip_arr[:, 7:].mean(0), [0.0]]))
            rec["torque_demand_absmax"].append(np.concatenate(
                [np.abs(dem_arr[:, :7]).max(0), [0.0], np.abs(dem_arr[:, 7:]).max(0), [0.0]]))
            rec["blade_force_N"].append(max(cur["blade"], default=0.0))
            tick += 1
        phases_run.append(name)
        if name == "L4":
            # the gate (D 4.1, L4): both jaws touch the stand-in, the gear is not at its closed limit, and the stand-in moves
            # less than 1 mm over the window. Only then does the right arm start R1.
            l4 = np.array([p == 4 for p in rec["phase"]])
            touch = np.array(rec["jaw_touch"])[l4]
            sic = np.array(rec["stand_in"])[l4]
            moved = float(np.nanmax(np.linalg.norm(sic[:, :3] - sic[0, :3], axis=1)) * 1000) if np.isfinite(sic[:, 0]).all() else np.inf
            gear_end = float(left.get_joint_positions().float()[dL[JAW_2]]) / GEAR_M_PER_RAD
            gate = {"jaw_1_touch": bool(touch[:, 0].any()), "jaw_2_touch": bool(touch[:, 1].any()),
                    "gear_end_rad": round(gear_end, 3), "gear_limit_rad": GEAR_CLOSED,
                    "stand_in_moved_mm": round(moved, 3)}
            gate["passed"] = bool(gate["jaw_1_touch"] and gate["jaw_2_touch"] and gear_end < GEAR_CLOSED - 0.05 and moved < 1.0)
            gate_result = gate
            if not gate["passed"]:
                stopped = "grasp_failed"
                break

    T = tick
    arrays = {
        "images_front": np.stack(rec["front"]),
        "images_wrist_left": np.stack(rec["wrist_left"]),
        "images_wrist_right": np.stack(rec["wrist_right"]),
        "state": np.stack(rec["state"]).astype(np.float32),
        "action": np.stack(rec["action"]).astype(np.float32),
        "action_exec": np.stack(rec["action_exec"]).astype(np.float32),
        "ee_left": np.stack(rec["ee_left"]).astype(np.float32),
        "ee_right": np.stack(rec["ee_right"]).astype(np.float32),
        "knife": np.stack(rec["knife"]).astype(np.float32),
        "ff_gravity_torque": np.stack(rec["ff_gravity_torque"]).astype(np.float32),
        "torque_model_clipped_mean": np.stack(rec["torque_model_clipped_mean"]).astype(np.float32),
        "torque_demand_absmax": np.stack(rec["torque_demand_absmax"]).astype(np.float32),
        "torque_demand_steps": np.array(steps_demand_all, dtype=np.float32),
        "torque_clipped_steps": np.array(steps_clipped_all, dtype=np.float32),
        "settle_torque_demand_steps": settle_demand,
        "phase": np.array(rec["phase"], dtype=np.int16),
        "blade_force_N": np.array(rec["blade_force_N"], dtype=np.float32),
        "stand_in": np.stack(rec["stand_in"]).astype(np.float32),
        "jaw_touch": np.array(rec["jaw_touch"], dtype=bool),
        "dart_offset": np.concatenate([np.stack(rec["dart_offset"]), np.zeros((len(rec["dart_offset"]), 2, 1))], axis=2)
                       .astype(np.float32),  # (T, arm, x y z) on the world; z is zero
    }
    np.savez_compressed(OUT / "episode.npz", **arrays)
    if DIAG:
        np.savez_compressed(OUT / "diag_first_reads.npz", **{k: np.stack(v) for k, v in diag.items()})
    # the five ticks the coordinator reviews, side by side: rows are the cameras, columns the ticks
    from PIL import Image
    ticks = [min(t, T - 1) for t in MONTAGE_TICKS]
    rows = [np.concatenate([arrays[f"images_{c}"][t] for t in ticks], axis=1) for c in ("front", "wrist_left", "wrist_right")]
    Image.fromarray(np.concatenate(rows, axis=0)).save(OUT / "five_ticks.png")
    # the torque record (modelled, not measured): seconds per arm joint and demand level in two columns, the raw count and the
    # count without single-step spikes (P0-8), for the whole episode and for each stage; and the time the clipped output sat
    # at the stall limit. Computed from the stored physics steps; each step belongs to its tick's stage (12 per tick).
    phys_dt_rec = time_base_rec["physics_dt_s"]
    levels = effort_model.TORQUE_LEVELS_NM
    dem_steps = np.array(steps_demand_all)
    step_stage = np.repeat(np.array(rec["phase"], dtype=np.int16), steps_per_tick)
    assert len(step_stage) == len(dem_steps), "the physics steps do not match the ticks"
    ot_raw = effort_model.over_time_s(dem_steps, phys_dt_rec, levels, min_run_steps=1)
    ot_run = effort_model.over_time_s(dem_steps, phys_dt_rec, levels, min_run_steps=effort_model.SPIKE_MIN_RUN_STEPS)
    st_raw = effort_model.over_time_by_stage(dem_steps, step_stage, phys_dt_rec, levels, min_run_steps=1)
    st_run = effort_model.over_time_by_stage(dem_steps, step_stage, phys_dt_rec, levels,
                                             min_run_steps=effort_model.SPIKE_MIN_RUN_STEPS)
    ot_lim = effort_model.at_limit_s(np.array(steps_clipped_all), phys_dt_rec)

    def two_columns(raw, run, offset, j):
        cols = {}
        for lv in levels:
            cols[f"demand_over_{lv}_N_m_s"] = round(float(raw[lv][offset + j]), 4)
            cols[f"demand_over_{lv}_N_m_s_without_single_step_spikes"] = round(float(run[lv][offset + j]), 4)
        return cols

    effort_over_time = {}
    for side, offset in (("left", 0), ("right", 7)):
        effort_over_time[side] = {ARM[j]: {**two_columns(ot_raw, ot_run, offset, j),
                                           "output_at_limit_s": round(float(ot_lim[offset + j]), 4)} for j in range(7)}
    effort_by_stage = {}
    for code, name, _ in PHASES:
        if code in st_raw:
            effort_by_stage[name] = {side: {ARM[j]: two_columns(st_raw[code], st_run[code], offset, j) for j in range(7)}
                                     for side, offset in (("left", 0), ("right", 7))}
    cut_records = list(cut_rule.cut_log)
    cut_occurred = any("refused" not in r for r in cut_records)
    pieces_alive = [n for r in cut_records for n in r.get("pieces", []) if scene.object_registry("name", n) is not None]
    arm_collision = len(arm_hits) > 0
    if stopped == "grasp_failed":
        failure = "grasp_failed"
    elif arm_collision:
        failure = "arm_collision"
    elif not cut_occurred:
        failure = "force_below_threshold"
    else:
        failure = None
    meta = {
        **settle_info,
        "name": NAME, "seed": SEED, "sigma_mm": SIGMA_MM, "force_per_mm_n": force_per_mm_n, "cut_from_grip_mm": cut_mm,
        "cut_seed_choices_mm": [80, 95, 110],
        "overrides": {"cut_mm": CUT_MM_OVERRIDE, "force_per_mm_n": FORCE_PER_MM_OVERRIDE},
        "threshold_range_n_per_mm": list(THRESHOLD_RANGE_N_MM),
        "stand_in": STAND_IN, "ticks": T, "tick_hz": TICK_HZ, "renders_per_tick": RENDERS_PER_TICK,
        "diag": DIAG, "diag_note": "DIAG=1 adds eight renders per tick after the observation (no physics), for the convergence "
                                   "numbers; those runs are not data episodes, which are made with DIAG=0 (the extra renders may "
                                   "change the renderer's state for later ticks)",
        "ff_route_name": FF_ROUTE, "ff_route": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["ff_route"],
        "knife_ff_scale": KNIFE_FF_SCALE,
        "torque_limit_enforced_on": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["torque_limit_enforced_on"], "time_base": time_base_rec,
        "joint_effort_basis": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["joint_effort_basis"],
        "knife_assumption": "chef knife, 0.18 kg, its centre of mass in the Gripper_Base frame (knife_feedforward); the knife is a "
                            "runtime fixed joint outside the arm's PhysX gravity, so its weight is in the feedforward times knife_ff_scale; "
                            "stall limit 2.94 N·m from research 2's table (TABLE_knife_limit_ko.md, column 나) and the user's decision 11-12",
        "torque_record": {"label": effort_model.MODEL_LABEL,
                          "formula": effort_model.FF_ROUTE_FACTS[FF_ROUTE]["torque_formula"], "clamp_covers_ff": FF_ROUTE == "target", "recorded_effort_note": drive_settings.TORQUE_NOTE,
                          "kp_N_m_per_rad": effort_model.ARM_KP_NM_PER_RAD, "kd_N_m_s_per_rad": effort_model.ARM_KD_NM_S_PER_RAD,
                          "limit_N_m": effort_model.TORQUE_LIMIT_NM,
                          "measured_efforts_not_used": "the simulator's measured joint efforts do not show the drive output: elrobot_test1/twoarm/j2_sweep.json (cases sweep_j3_tau-0.4_cap2.94 and sweep_j3_tau0.7_cap2.94)",
                          "steps_saved": "torque_demand_steps, torque_clipped_steps: one row per physics step, 7 left then 7 right arm joints"},
        "effort_over_time_s": {"basis": "modelled demand, per physics step; output_at_limit_s is the clipped output at the stall limit "
                                        "(the clamped PD term on the effort route)",
                               "columns": {
                                   "demand_over_X_N_m_s": "raw: seconds in which the modelled demand |kp (q_target - q) - kd qdot + ff| is above X N·m, every physics step counted",
                                   "demand_over_X_N_m_s_without_single_step_spikes": "the same, counting only runs of at least 2 consecutive physics steps; a one-step spike (a finite-difference velocity jump, say) is left out",
                                   "by_stage": "the same two columns for each stage's physics steps; a run is cut at the stage's ends",
                                   "transients": "a peak in S0 (the start settle; the settle_* keys above) or in R4 (the retreat after the cut) is a transient, not a steady load: read it apart from the holds and the moves"},
                               "left": effort_over_time["left"], "right": effort_over_time["right"],
                               "by_stage": effort_by_stage},
        "tick0": "the episode's first observation (before S0's first action)",
        "generator_commit": state["commit"], "generator_describe": state["describe"],
        "generator_diff_sha256": state["diff_sha256"],
        "layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": KNIFE_USD, "cucumber_usd": CUC_USD,
        "scene_placement": "temporary: research 1's numbers are not in yet",
        "state_layout": [f"L_q{i}" for i in range(1, 8)] + ["L_gear"] + [f"R_q{i}" for i in range(1, 8)] + ["R_gear"],
        "action_layout": "same as state_layout: the clean joint targets for the next tick",
        "gear": {"m_per_rad": GEAR_M_PER_RAD, "closed_rad": GEAR_CLOSED, "grip_rad": GEAR_GRIP, "grip_force_N": GRIP_N},
        "cameras": {
            "front": {"camera_pose": "provisional", "frame": "world", "fixed": True, "fit": front_fit},
            "wrist_left": {"camera_pose": "provisional", "frame": "Gripper_Base_v1_1", "rigid": True,
                           "T_G_cam": {"position_m": LEFT_MOUNT["t_G_cam"], "rotation_matrix": LEFT_MOUNT["R_G_cam"]},
                           "representative_pose": "grasp (end of L2)", "target": "stand-in centre",
                           "clearance_m": LEFT_MOUNT["clearance_m"], "target_uv": LEFT_MOUNT["target_uv"],
                           "focal_length_mm": FRONT_FOCAL_MM},
            "wrist_right": {"camera_pose": "provisional", "frame": "Gripper_Base_v1_1", "rigid": True,
                            "T_G_cam": {"position_m": RIGHT_MOUNT["t_G_cam"], "rotation_matrix": RIGHT_MOUNT["R_G_cam"]},
                            "representative_pose": "80 mm bottom (h0)", "target": "knife edge midpoint (the cut point)",
                            "clearance_m": RIGHT_MOUNT["clearance_m"], "target_uv": RIGHT_MOUNT["target_uv"],
                            "extra_uv_stand_in": RIGHT_MOUNT["extra_uv"], "focal_length_mm": FRONT_FOCAL_MM},
            "size": [IMG, IMG], "render": "two renders per tick, the second read is recorded"},
        "dart": {"sigma_mm": SIGMA_MM, "tau_s": DART_TAU_S, "clip_mm": DART_CLIP_M * 1000,
                 "source": "scripts/cutting/tofu_dart.py at commit 5b05fe3", "blob_sha1": "620a8e820605d093a263e2f78fc092b6f525a096",
                 "streams": "SeedSequence([seed, tofu_dart.RNG_TAG, arm]).generate_state(1)[0]; arm 0 left, arm 1 right",
                 "stream_integers": {"left": dart_seed[0], "right": dart_seed[1]},
                 "applied": "left L1 (weight 1), L2 (falling to 0 at the grasp); right R1 (weight 1), R2 (falling to 0 at the 30 mm pose)",
                 "labels": "action = the clean IK plan; action_exec = the IK of the plan plus the offset"},
        "right_path_ik_residual_mm_rad": {"R1": [[round(a, 4), round(b, 5)] for a, b in res_R1],
                                          "R2": [[round(a, 4), round(b, 5)] for a, b in res_R2]},
        "phases_run": phases_run,
        "phases": [{"code": c, "name": n, "ticks": k, "start_tick": phase_start.get(n)} for c, n, k in PHASES],
        "phase_deviations": ["R0 (knife pick) skipped: the knife is fixed to the right Gripper_Base at runtime",
                             "the right arm's joint targets are the layout's, not IK (research 1 solved them)",
                             "L5 opens and then lifts 6 cm straight up (IK, the jaws open)"],
        "left_path": {"pre_grasp_ik_residual_mm_rad": [round(res_pre[0], 4), round(res_pre[1], 5)],
                      "descent_ik_residual_mm_rad": [[round(a, 4), round(b, 5)] for a, b in res_path],
                      "lift_ik_residual_mm_rad": [[round(a, 4), round(b, 5)] for a, b in res_lift]},
        "grasp_check": gate_result,
        "stopped": stopped,
        "cut_log": cut_records, "cut_occurred": cut_occurred,
        "rule_last_decisions": {str(k): v for k, v in cut_rule.last_decisions.items()},
        "pieces_in_scene_at_end": pieces_alive, "failure": failure,
        "arm_collision": arm_collision, "arm_collision_hits": len(arm_hits), "arm_collision_events": arm_hits[:50],
        "success": bool(cut_occurred and len(pieces_alive) == 2 and failure is None),
        "knife_edge_above_board_mm_end": round((float(knife_edge_world()[2]) - BOARD_TOP_Z) * 1000, 3),
        "knife_fixed_joint": "/World/knife_wrist_fixed_joint (runtime), filters on the four attachment links",
        "feedforward": "on: PhysX gravity of each articulation, plus the knife's weight term on the right arm",
        "cutting_rule": {"threshold": "force_per_mm_n x section width (drawn per seed, see force_per_mm_n)",
                         "sustain_s": rule.SETTINGS.sustain_s},
    }
    meta["armature"] = drive_settings.armature_record(ARM_ARMATURE, arm_read, jaws_read)
    meta["drive_readback"] = drive_settings.readback_record(DRIVE_START, drive_readback(), arm_joints=ARM)  # K3: recorded, not refused
    meta["knife_mount"] = knife_mount.record(KNIFE_MOUNT)  # the mount's file and matrix hashes and the size of its correction (K0)
    meta["solver"] = solver_info
    meta["knife_attach_after_planning"] = knife_attach
    (OUT / "episode.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(NAME, "ticks", T, "stopped", stopped, "cut", meta["cut_occurred"], "stand_in", STAND_IN, flush=True)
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
