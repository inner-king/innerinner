# SPDX-License-Identifier: Apache-2.0
"""The closure harness H: the T2 draft's main() closures that the tick loop first calls, run on strict fakes with the real ports and loop.

Why: the slot 2 run stopped at a line of main() before the loop (the background names, 1521). The loop's own closures (capture, knife_pose,
tool_pose, apply_targets, the drive model, the probe and the step readings) are only defined inside main(), so no unit test reached them with
simulator-shaped values. This harness takes the closures from episode_t2.py by its syntax tree (their source as written), runs them in a namespace
that holds the module-level constants of the draft (executed from the draft's own module-level statements) and the values main() gives them, and
drives the real t2_episode_loop.make_ports and run_episode_loop for a few ticks.

The fakes are strict: an attribute that is not modelled raises AttributeError, and each stop is a line of the discovery table (DISCOVERY below)
with the fake or the draft that must change. A modelled attribute states its return type and shape, and its source line in the pinned OmniGibson
clone (deps d89aae4e0, read only) where the clone has it; an attribute owned by Isaac Sim (not in the clone) says so. The CUDA-only solver is
not run: its record and positions are fakes with the real return types, and the solver build is not called.

Scope: the closures and the loop's first ticks (the hard gate of the next GPU run, per the code lead's narrowed scope). The finish and the notes
are not run here.
"""

import os
# the BLAS and OpenMP pools are capped before numpy and torch load them: each pool otherwise takes every core (24 threads a process), and the
# suite then starves the other jobs on the box (todo 65). Only effective when this file is the first to import numpy; a run that imports numpy
# earlier keeps its own pool.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import ast
import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch as th

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DRAFT = TWOARM / "episode_t2.py"
OG_CLONE = Path((os.environ.get("SIMFOUNDRY_OLD_CLONE", "SimFoundry") + '/deps/BEHAVIOR-1K/OmniGibson/omnigibson'))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the worktree's simfoundry first: the env may resolve an older clone (memory: simfoundry-env-old-clone)
sys.path.insert(0, str(TWOARM))
import simfoundry as _sf  # noqa: E402
assert ROOT in Path(_sf.__file__).resolve().parents, f"simfoundry resolves outside the worktree: {_sf.__file__}"

CLOSURES = ("capture", "read_all", "set_wrist_cameras", "gripper_pose", "knife_pose", "tool_pose", "jaws", "gravity", "knife_ff",
            "apply_targets", "model_step")

# Each stop of the harness, in order: (what stopped, where it is, what changes). Filled in as the harness runs.
DISCOVERY = []

# The pinned inputs the slot runs with (the same five arguments, EPISODE_T2 command). OUT_DIR is not written by the harness.
PINNED_ARGS = (
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda'),
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda'),
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/layout.json'),
    "/tmp/elrobot_t2_closure_harness_out",
    "H",
)


KNIFE_PRIM_PATH = "/World/knife"  # a stand-in for the scene's knife prim path (the knife root link's prim_path is a str)


class Strict:
    """A fake: only the attributes it defines exist. Any other attribute raises: a stop to record, not a value to invent."""

    def __getattr__(self, name):
        raise AttributeError(f"{type(self).__name__}.{name} is not modelled by the harness (a stop: a fake to add or a draft read to check)")


class FakeLink(Strict):
    """A rigid link: get_position_orientation() -> (pos, quat) as torch float tensors, (3,) and (4,) xyzw, world frame.

    Source: the clone's xform_prim.BasePrim.get_position_orientation returns (th.Tensor pos, th.Tensor quat) (xform_prim.py 255-269).
    """

    def __init__(self, name, pos, quat, prim_path=None):
        self.name = name
        self._pos = th.tensor(pos, dtype=th.float32)
        self._quat = th.tensor(quat, dtype=th.float32)
        if prim_path is not None:  # BasePrim.prim_path is a str (the USD path of the prim)
            self.prim_path = prim_path

    def get_position_orientation(self, frame="world", clone=True):
        return self._pos.clone(), self._quat.clone()

    def contact_list(self):
        return []  # the raw contact list of the simulator (Isaac Sim's CsRawData records): none in these ticks


class FakeView(Strict):
    """The articulation view of a robot. Isaac Sim owns it (not in the clone); the draft's own calls fix the shapes: get_generalized_gravity_forces()
    is indexed [0] by the draft (gravity, knife_ff), so it returns (1, n_dof). Set calls take (1, k) tensors with indices."""

    def __init__(self, robot):
        self._robot = robot

    # the body names the feedforward looks the Gripper_Base up by (knife_feedforward.py 49, the view's body_names); the Isaac view owns them
    body_names = ["base_link", "Gripper_Base_v1_1", "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "ST3215_8_v1_1"]

    def get_generalized_gravity_forces(self, clone=True):
        return th.zeros((1, self._robot.n_dof), dtype=th.float32) + 0.01 * th.arange(self._robot.n_dof, dtype=th.float32)

    def get_jacobians(self, clone=True):
        """(envs, bodies, 6, dofs) as the Isaac ArticulationView returns them (owned by Isaac Sim, not in the clone; knife_feedforward.py 49-53
        takes [0] and then the body row, a (6, dofs) matrix)."""
        n_b, n_d = len(self.body_names), self._robot.n_dof
        base = th.arange(n_b * 6 * n_d, dtype=th.float32).reshape(n_b, 6, n_d)
        return (0.001 * base).unsqueeze(0)

    def set_joint_position_targets(self, positions, joint_indices=None):
        _check_view_input(positions, joint_indices, self._robot.n_dof, "set_joint_position_targets")
        self._robot.targets.append(("position_targets", positions.clone(), joint_indices))

    def set_joint_efforts(self, efforts, joint_indices=None):
        _check_view_input(efforts, joint_indices, self._robot.n_dof, "set_joint_efforts")
        self._robot.targets.append(("efforts", efforts.clone(), joint_indices))


def _check_view_input(values, indices, n_dof, name):
    if not isinstance(values, th.Tensor) or values.dim() != 2 or values.shape[0] != 1:
        raise TypeError(f"{name}: the articulation view takes (1, k) tensors, not {getattr(values, 'shape', type(values).__name__)}")
    k = values.shape[1]
    if indices is not None and len(indices) != k:
        raise ValueError(f"{name}: {k} values for {len(indices)} indices")
    if indices is not None and max(int(i) for i in indices) >= n_dof:
        raise IndexError(f"{name}: an index past the {n_dof} degrees of freedom")


class FakeJoint(Strict):
    """A joint prim. dof_indices is a Python list of int (the clone's joint_prim.py 595-601: list(range(offset, offset + n_dof)))."""

    def __init__(self, dof):
        self._dof = dof

    @property
    def dof_indices(self):
        return [self._dof]


class FakeRobot(Strict):
    """An ElRobot arm as the draft uses it: joints (name -> dof), links, the joint positions as a 1-D tensor (the clone's entity_prim.get_joint_positions
    returns view(n_dof), 924-938), the articulation view, and the set calls (entity_prim.set_joint_positions with drive, 708-727)."""

    def __init__(self, names, rest):
        self.n_dof = len(names)
        self._q = th.tensor(rest, dtype=th.float32)
        self.targets = []
        self.joints = {n: FakeJoint(i) for i, n in enumerate(names)}
        self.links = {"Gripper_Base_v1_1": FakeLink("Gripper_Base_v1_1", [0.4, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0]),
                      "tool_frame": FakeLink("tool_frame", [0.45, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0])}
        self._articulation_view = FakeView(self)

    def get_joint_positions(self, normalized=False):
        return self._q.clone().view(self.n_dof)

    def set_joint_efforts(self, efforts, indices=None, normalized=False):
        """entity_prim.py 769-790: the view's set_joint_efforts(efforts, joint_indices=indices), no drive flag (the efforts are instantaneous)."""
        self._articulation_view.set_joint_efforts(efforts, joint_indices=indices)

    def set_joint_positions(self, positions, indices=None, normalized=False, drive=False):
        if drive:
            self._articulation_view.set_joint_position_targets(positions, joint_indices=indices)
        else:
            _check_view_input(positions, indices, self.n_dof, "set_joint_positions")
            self._q[list(indices)] = positions.reshape(-1)


class FakeCamera(Strict):
    """A VisionSensor: get_obs() returns (obs dict, info dict) (the clone's sensor_base.get_obs, 71-85): obs['rgb'] a uint8 tensor of (H, W, 4)."""

    def __init__(self, size):
        self._size = size
        self.pose = None

    def set_position_orientation(self, position=None, orientation=None, frame="world"):
        self.pose = (position, orientation)

    def get_obs(self):
        h = self._size
        return ({"rgb": th.zeros((h, h, 4), dtype=th.uint8)}, {})


class FakeCoupling(Strict):
    """The coupling (simfoundry two_tool_cosim.TwoToolCoupling): the settings solver_record reads back (COUPLING_KEYS, the same values as the
    module's COUPLING_PARAMS), knife_in_link (the module's KNIFE_IN_LINK, a 4x4), and no plate."""

    def __init__(self, params, knife_in_link):
        for k, v in params.items():
            setattr(self, k, v)
        self.knife_in_link = knife_in_link
        self.plate = None
        self.blown_reasons = []
        self.blown_first = None  # two_tool_cosim.py 224: None until the first blow (a run that never blew, as the harness's run is)


class FakeCoupler(Strict):
    """The step coupler (simfoundry's og_two_tool_cosim.TwoToolStepCoupler). Its constructor stores ``str(knife_body)`` (og_cosim.py 312), and
    its records, steps and pose error are written by the post-step callback, which exists only after start() subscribes it (og_cosim.py 322-328).
    Until then a physics step records nothing, as in the simulator; the physics step port then refuses the step (t2_physics_step.py 85)."""

    def __init__(self, knife_body=None):
        if not isinstance(knife_body, str):  # the real constructor builds Sdf.Path(str(knife_body)): an object's repr is ill-formed (og_cosim.py 308-316)
            raise ValueError(f"Sdf.Path({str(knife_body)!r}): ill-formed: a knife body must be its prim path (a str)")
        self.knife_body = str(knife_body)  # the real constructor's str()
        self.subscribed = False
        self._subs = []  # og_cosim.start() keeps the two subscriptions here (og_cosim.py 322-328)
        self.steps = []
        self.records = []
        self.begin_cut = False
        self.pose_error = None
        self.pose_error_steps = 0
        self.physics_steps = 0
        self.wrench = None
        self.apply_wrench = False

    def start(self):
        """og_cosim.PhysicsStepCoupler.start (322-328): the pre- and post-step callbacks are subscribed from here on (two subscriptions)."""
        self.subscribed = True
        self._subs = ["pre_step", "post_step"]

    def stop(self):
        """og_cosim.PhysicsStepCoupler.stop: the subscriptions are dropped; no further records."""
        self.subscribed = False
        self._subs = []


class FakeSim(Strict):
    """og.sim: the physics step, the render, the clock. Physics and render are fakes; the step appends the coupler's record (see FakeCoupler)."""

    def __init__(self, coupler, robots):
        self._coupler, self._robots = coupler, robots
        self.current_time = 0.0
        self._phys_dt = 1.0 / 120.0
        self.n_steps = 0

    def get_physics_dt(self):
        return self._phys_dt

    def get_sim_step_dt(self):
        return 1.0 / 30.0  # the records assume one sim step of 1/30 s (time_base.check_time_base)

    def step_physics(self):
        """One physics step. With the coupler subscribed, its post-step callback runs: the knife's rigid body is read at its path (the real
        rigid_body_pose raises when PhysX has no body there), then one TwoToolStep (og_two_tool_cosim.py 95-120; the real class, simfoundry
        two_tool_cosim.py 104; the rested-free fields are zero, no plate) and one record with pos and quat as lists of floats. Not subscribed:
        nothing is recorded."""
        from simfoundry.cutting.two_tool_cosim import TwoToolStep
        self.n_steps += 1
        self.current_time += self._phys_dt
        coupler = self._coupler
        if not coupler.subscribed:
            return
        if not (isinstance(coupler.knife_body, str) and coupler.knife_body.startswith("/")):
            raise RuntimeError(f"PhysX has no rigid body at {coupler.knife_body} (og_cosim.rigid_body_pose)")
        coupler.physics_steps += 1
        coupler.steps.append(TwoToolStep(force=np.zeros(3), moment=np.zeros(3), point=np.zeros(3), advanced=True, cut=None, wall_s=0.0,
                                         substeps=1, force_applied=np.zeros(3), moment_applied=np.zeros(3), capped=False, rest_reason="",
                                         near_knife=False, near_plate=False, press_force=np.full(3, np.nan), press_moment=np.full(3, np.nan),
                                         press_load_centre=np.full(2, np.nan)))
        coupler.records.append(dict(t=float(self.current_time), physics_step=int(coupler.physics_steps), pos=[0.0, 0.0, 0.0],
                                    quat=[0.0, 0.0, 0.0, 1.0], plate_centre=None, plate_yaw=None, applied=False))

    def render(self):
        return None


class FakeBoard(Strict):
    """The cutting board's root: get_position_orientation() as torch tensors (xform_prim.py 255-269)."""

    def __init__(self):
        self.root_link = FakeLink("iter_1", [0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])

    def get_position_orientation(self):
        return self.root_link.get_position_orientation()


class FakeSolver(Strict):
    """The MPM solver after its build: positions() a float numpy array (N, 3) (mpm.py 2253-2255). The build itself is CUDA-only and not run;
    the attributes solver_record reads are the objects the build was given (the knife geometry, the config, the material), and _press is None
    as MPMCuttingSim's __init__ sets it (mpm.py, read directly by t2_mpm_tofu._plate_record)."""

    def __init__(self, sim_config, knife_geometry, material, n=8):
        self._x = np.linspace(0.0, 0.1, 3 * n).reshape(n, 3)
        self.dt = 1e-3
        self.config = sim_config
        self.knife_geometry = knife_geometry
        self.material = material
        self._press = None
        self.n_cuts = 0
        self.n_pieces = 1  # mpm.py 1612 (one grid field before any cut)
        self._cut_frames = []  # mpm.py 1616: a list, one frame per cut
        self.warnings = []  # mpm.py 1644: the messages the solver emitted (none in this run: the build is not run)
        self.block_min = np.array([0.0, 0.0, 0.0])  # mpm.py 1453-1454: float arrays (3,); the values here are stand-ins
        self.block_max = self.block_min + np.array([0.1, 0.1, 0.1])

    def positions(self):
        return self._x.copy()

    def pieces(self):
        """mpm.py 2257-2259: the piece index of each particle, int (N,)."""
        return np.zeros(len(self._x), dtype=int)

    def piece_groups(self):
        """mpm.py 2370-2392: the physical piece of each grid field, int (n_pieces,); one group before any cut."""
        return np.zeros(self.n_pieces, dtype=int)

    def connected_pieces(self):
        """mpm.py 2393-2395: the same formula as the real method, over the fake's piece_groups and pieces."""
        return len(np.unique(self.piece_groups()[np.unique(self.pieces())]))

    def ligament_height(self, c, x=None):
        """mpm.py 2435: a float [m]; 0 for a cut that is through, and the draft calls it only when a cut was made (n_cuts > 0)."""
        raise AssertionError("ligament_height is called only with a cut (piece_facts checks n_cuts first)")


def _draft_text(source=None):
    """The draft's text: the file, or the given text (a mutant of it, for the tests)."""
    return DRAFT.read_text(encoding="utf-8") if source is None else source


def draft_module_namespace(out_dir=None, source=None):
    """The draft's module-level statements, executed (its imports and constants); main() and the __main__ block are left out.

    out_dir: the folder the tail writes its files to (a scratch folder; the pinned OUT_DIR when not given)."""
    os.environ.setdefault("V_CUT_M_S", "0.03")
    tree = ast.parse(_draft_text(source))
    body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == "main")
            and not (isinstance(n, ast.If) and "__main__" in ast.unparse(n.test))]
    ns = {"__name__": "episode_t2_module", "__file__": str(DRAFT)}
    sys.path.insert(0, str(TWOARM))
    argv = sys.argv
    args = list(PINNED_ARGS)
    if out_dir is not None:
        args[3] = str(out_dir)
    sys.argv = [str(DRAFT), *args]  # the module-level code reads the five run arguments (USD3, KNIFE, LAYOUT, OUT_DIR, NAME)
    try:
        exec(compile(ast.Module(body=body, type_ignores=[]), str(DRAFT), "exec"), ns)
    finally:
        sys.argv = argv
    return ns


def main_closures(source=None):
    """The FunctionDef nodes of the closures the loop reaches, from main()'s syntax tree (their source as written)."""
    tree = ast.parse(_draft_text(source))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    defs = {n.name: n for n in ast.walk(main) if isinstance(n, ast.FunctionDef) and n is not main}
    missing = [c for c in CLOSURES if c not in defs]
    if missing:
        raise KeyError(f"the closures are not in main(): {missing}")
    return {c: defs[c] for c in CLOSURES}


def build(ns, ticks=2, source=None):
    """The namespace of the closures: the draft's module-level names, the values main() gives them (fakes with real types), and the closures."""
    import t2_episode_loop as EL
    import t2_run_readings as RR
    import t2_visual_probe as VP
    import elrobot_kin as EK
    import time_base

    arm = ns["ARM"]
    jaws = [ns["JAW_1"], ns["JAW_2"]]
    names = arm + jaws
    left = FakeRobot(names, np.zeros(len(names)))
    right = FakeRobot(names, np.zeros(len(names)))
    cams = {n: FakeCamera(8) for n in ("front", "wrist_left", "wrist_right")}
    coupler = FakeCoupler(KNIFE_PRIM_PATH)  # a placeholder: run_tail gives the simulator the coupler the draft builds
    sim = FakeSim(coupler, (left, right))
    og = SimpleNamespace(sim=sim, render=lambda: None)
    knife = SimpleNamespace(root_link=FakeLink("knife", [0.3, 0.0, 0.3], [0.0, 0.0, 0.0, 1.0], prim_path=KNIFE_PRIM_PATH), name="knife")
    import t2_mpm_tofu as MT
    import t2_knife_geometry as KG
    from simfoundry.cutting.materials import FIRM_TOFU
    solver = FakeSolver(MT.SIM_CONFIG, KG.T2_KNIFE, FIRM_TOFU)
    board = FakeBoard()
    dR = {n: int(right.joints[n].dof_indices[0]) for n in right.joints.keys()}
    dL = {n: int(left.joints[n].dof_indices[0]) for n in left.joints.keys()}
    idxR = th.tensor([dR[n] for n in names], dtype=th.long)
    idxL = th.tensor([dL[n] for n in names], dtype=th.long)
    time_base_rec = time_base.check_time_base(float(sim.get_physics_dt()), float(sim.get_sim_step_dt()))
    hold0 = np.zeros(16)
    cur = {"target": hold0.copy(), "blade": [], "grav_left": np.zeros(7), "grav_right": np.zeros(7), "tick": 0, "phase": 0}
    steps_demand_all, steps_clipped_all = [], []
    model_prev = {"L": None, "R": None}
    arm_idx_L = [dL[n] for n in arm]
    arm_idx_R = [dR[n] for n in arm]
    mounts = ns["wm"].load_pinned_fixed_mounts(ns["WRIST_MOUNT_PATH"], ns["WRIST_MOUNT_SHA256"])  # main()'s wrist_in_use (pinned file)
    gains = ns["ARM_GAINS"]  # module-level try block (effort_model.arm_gains)
    g = dict(ns)
    g.update(dict(og=og, np=np, th=th, cams=cams, left=left, right=right, knife=knife, dL=dL, dR=dR, idxL=idxL, idxR=idxR,
                  arm_idx_L=arm_idx_L, arm_idx_R=arm_idx_R, cur=cur, model_prev=model_prev, steps_demand_all=steps_demand_all,
                  steps_clipped_all=steps_clipped_all, time_base_rec=time_base_rec, DIAG=False, RENDERS_PER_TICK=1,
                  LEFT_KP=gains["left"]["kp"], LEFT_KD=gains["left"]["kd"], RIGHT_KP=gains["right"]["kp"], RIGHT_KD=gains["right"]["kd"],
                  LEFT_MOUNT=mounts["left"], RIGHT_MOUNT=mounts["right"], wm=ns["wm"], Rot=ns["Rot"]))
    code = "\n\n".join(ast.unparse(fn) for fn in main_closures(source).values())
    exec(compile(code, str(DRAFT), "exec"), g)
    return g, dict(left=left, right=right, sim=sim, coupler=coupler, solver=solver, board=board, knife=knife, dL=dL, dR=dR, cams=cams)


def run(ticks=2, source=None):
    """Runs the closures and the real ports and loop for ``ticks`` ticks of the first phase. Returns the loop's result."""
    import t2_episode_loop as EL
    import t2_run_readings as RR
    import t2_visual_probe as VP
    import elrobot_kin as EK

    ns = draft_module_namespace(source=source)
    g, f = build(ns, ticks, source)
    kin_robot = EK.Robot()
    PHASES, rows = EL.v1_plan(kin_robot, ns["T_G_KNIFE"], v_cut_m_s=float(os.environ["V_CUT_M_S"]))
    if ticks is not None:  # a short run: the first phase only, cut to ``ticks`` (the loop's own code path; the rows are the plan's)
        first = PHASES[0]
        PHASES = ((first[0], first[1], ticks),)
        rows = {first[0]: tuple(np.asarray(r)[:ticks] for r in rows[first[0]])}
    tool = g["tool_pose"]
    g["cur"].update(clipped=[], demand=[])  # the draft's own line, before the ports (episode_t2.py: "cur.update(clipped=[], demand=[])")
    apply_model = RR.apply_then_model(g["apply_targets"], g["model_step"])
    planes, probe_links, probe_knives = VP.part_planes_from_hulls(TWOARM / "collider_hulls.npz")
    probe = VP.make_probe_step(parts_planes=planes, link_names=probe_links, knife_names=probe_knives, robot=kin_robot,
                               T_knife=ns["T_G_KNIFE"], read_positions=f["solver"].positions, rig_from_solver=np.eye(4),
                               cache=VP.Cache(), bolster_names=["knife_bolster", "knife_handle"])
    step_readings = RR.make_step_readings(left_links=f["left"].links, right_links=f["right"].links, knife_link=f["knife"].root_link,
                                          knife_pose_fn=g["knife_pose"], phys_dt_s=g["time_base_rec"]["physics_dt_s"],
                                          background_names={"mesh_background_0": True}, blade_kframe=ns["KNIFE_BLADE_KFRAME"],
                                          board_top_z=ns["t2_runtime"].BOARD_TOP_P3_KITCHEN_M)
    joint_map = (f["dL"], f["dR"], ns["ARM"], ns["JAW_2"], ns["GEAR_M_PER_RAD"])
    ports = EL.make_ports(capture=g["capture"], knife_pose=g["knife_pose"], tool_pose=tool, apply_targets=apply_model,
                          sim_step=f["sim"].step_physics, coupler=f["coupler"], solver=f["solver"], board=f["board"],
                          left=f["left"], right=f["right"], joint_map=joint_map, probe_step=probe, step_readings=step_readings)
    f["coupler"].start()  # the draft starts its coupler before the loop (episode_t2.py: coupler.start())
    return EL.run_episode_loop(PHASES, rows, ports, None, start_target=g["cur"]["target"])


def _head_commit():
    import subprocess
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def run_tail(out_dir, source=None):
    """The draft's own statements from the O coupling block (line 1423) to the end of main(), on the fakes. The start path (lines 685-1421) is
    not run: the values it gives the tail are the harness's, with the types the draft reads (listed in DISCOVERY as they are set).

    The CUDA-only solver build is replaced by a function with the module's real signature (checked by inspect.signature), returning the fake
    solver, coupling and coupler with the real return shape; the live kept-pose check is replaced by a function with the real signature that
    returns a record with ok true and no object list (the live check is the GPU run's; this harness does not model the scene's poses).
    """
    import inspect
    import json as _json
    import tempfile  # noqa: F401  (the caller makes out_dir)
    import t2_early_notes  # noqa: F401
    import t2_mem
    import t2_mpm_tofu as MT
    import t2_layout
    import t2_runtime
    import t2_kitchen
    import t2_scene_apply
    import t2_start_guard
    import t2_knife_geometry as KG
    import elrobot_kin as EK
    from simfoundry.cutting.render import CUT_RGB

    ns = draft_module_namespace(out_dir, source)
    g, f = build(ns, source=source)
    real_build = MT.build_run_solver
    real_sig = inspect.signature(real_build)
    real_check = t2_scene_apply.check_kept_poses
    check_sig = inspect.signature(real_check)
    DISCOVERY.append(("start path not run", "episode_t2.py 685-1421",
                      "values given by the harness with the types the tail reads (layout, rig, kinematics, kept-pose records, the scene reading)"))

    def fake_build(plan, knife_body, device, live_board_top_z, *, coupler_factory=None):
        real_sig.bind(plan, knife_body, device, live_board_top_z, coupler_factory=coupler_factory)  # the draft's call matches the real signature
        MT.require_knife_path(knife_body)  # the real guard (t2_mpm_tofu): an object is refused before anything is built
        coupler = FakeCoupler(knife_body)
        f["sim"]._coupler = coupler  # the simulator's step appends to this coupler (its post-step callback)
        coupling = FakeCoupling(MT.COUPLING_PARAMS, KG.KNIFE_IN_LINK)
        coupler.coupling = coupling  # the step coupler's base (PhysicsStepCoupler) holds its coupling (og_two_tool_cosim.py 28; coder 1's seed list)
        return f["solver"], coupling, coupler, np.eye(4)

    def fake_check(scene, planned, label):
        check_sig.bind(scene, planned, label)
        return {"label": label, "tolerance": {"pos_mm": 1.0, "angle_deg": 0.1}, "objects": {}, "ok": True}

    lay_path = sys.argv[3] if len(sys.argv) > 3 else PINNED_ARGS[2]
    layout_pinned = t2_layout.load_pinned_layout()
    press_rows_top, press_names_top = t2_layout.load_plan_rows(64, "top")
    rig = t2_runtime.RigKitchen.from_cart(_json.loads(t2_kitchen.CART_FILE.read_bytes()))
    kin_robot = EK.Robot()
    scene = SimpleNamespace(name="scene")
    import t2_asset_guard as _AG  # the knife file's pin (the draft's knife hash is read from the guard's record)
    g.update(dict(
        layout_pinned=layout_pinned, layout_sha256=t2_layout.load_t2_layout()["layout_sha256"],  # the draft's line 666-667
        CORNER=64, press_rows_top=press_rows_top, press_names_top=press_names_top, rig=rig, kin_robot=kin_robot, scene=scene,
        board=f["board"], env=SimpleNamespace(robots=[f["left"], f["right"]]), K_start=np.eye(4), tool_check_mm=1.0,
        park_clearance_m=0.5, park_names=["iter_1"], LOW=np.full(7, -2.0), HIGH=np.full(7, 2.0), LOW_R=np.full(7, -2.0),
        HIGH_R=np.full(7, 2.0), ASSET_GUARD={"robot_pins": {"knife_usd": {"sha256": _AG.ROBOT_PINS["knife_usd"][1]}}},  # the guard's record: the knife file's pin (the start path, not run)
        state={"commit": _head_commit()},  # main()'s repo_state() refuses a dirty tree (the start path, not run); the commit is read here

        PROVENANCE=t2_start_guard.provenance(ns["WORKTREE"]), cut_rule=SimpleNamespace(cut_log=[], last_decisions={}),
        scene_reading={"base_offsets": {"left": {"pos_error_m": 0.0}, "right": {"pos_error_m": 0.0}}, "background_collider": {"visual_only": True, "collision_prims": 0},  # t2_run_readings.py 629 (the reader), t2_run_facts.py 97-99
                       "errors": {}},
        TOFU_MATERIAL={"food": "mpm", "material": "FIRM_TOFU", "dx_m": MT.DX_M, "interior_color": [float(v) for v in CUT_RGB]},
        FIXED_PLAN=t2_scene_apply.fixed_bodies(layout_pinned[0]), t2_mem=t2_mem, t2_early_notes=sys.modules["t2_early_notes"],
        t2_mpm_tofu=MT, t2_scene_apply=t2_scene_apply, t2_start_guard=t2_start_guard,
        KEPT_POSE_RECORD={"after the first physics step": fake_check(scene, [], "after the first physics step"),
                          "before the camera guard": fake_check(scene, [], "before the camera guard")},
    ))
    g["og"].shutdown = lambda: None

    def fake_settle_start(strict=True):
        """The start settle (main's settle_start, not run here): the values the draft reads after it (episode_t2.py 1423-1463): the steps, the
        convergence record with the keys settle_info reads, the settle's (step, demand) pairs (one entry, so the per-joint maximum has a shape),
        and the checks' residuals. A stand-in with the same shape; the settle's own physics is the GPU run's."""
        conv = {"converged": True, "residual_deg": [0.0] * 14, "residual_pd_nm": [0.0] * 14, "residual_max_deg": 0.0,
                "last_change_deg": 0.0, "velocity_last_deg_s": 0.0, "demand_last_max_N_m": [0.0] * 14}
        return 5, conv, [(0, np.zeros(14))], [0.0]

    g["settle_start"] = fake_settle_start
    import t2_knife_start
    g["t2_knife_start"] = t2_knife_start
    gp_fake = f["right"].links["Gripper_Base_v1_1"].get_position_orientation()[0]  # the knife start block (before the exec range) binds these
    g["knife_start_facts"] = t2_knife_start.read_at_start(f["right"], f["dR"], g["ARM"], gp_fake)
    # the board's bounding box (the clone's xform_prim.aabb, 374-381: (lo, hi) torch tensors, world frame); its top is the kitchen board top
    import t2_runtime as RT
    f["board"].root_link.aabb = (th.tensor([0.1, -0.13, -0.07], dtype=th.float32),
                                 th.tensor([0.3, 0.13, float(RT.BOARD_TOP_P3_KITCHEN_M)], dtype=th.float32))
    DISCOVERY.append(("start settle not run", "episode_t2.py settle_start (1423)",
                      "stand-in with the keys settle_info reads; one (step, demand) pair so the maximum has a shape"))
    g["time_base_rec"] = g["time_base_rec"]
    MT.build_run_solver = fake_build
    t2_scene_apply.check_kept_poses = fake_check
    try:
        tree = ast.parse(_draft_text(source))
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        stmts = [s for s in main.body if s.lineno >= 1423]
        exec(compile(ast.Module(body=stmts, type_ignores=[]), str(DRAFT), "exec"), g)
    finally:
        MT.build_run_solver = real_build
        t2_scene_apply.check_kept_poses = real_check
    return g


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "2"
    if arg == "tail":
        import tempfile
        g = run_tail(tempfile.mkdtemp(prefix="t2_harness_tail_"))
        print("tail done:", "ticks_result" in g, g["ticks_result"].ticks if "ticks_result" in g else None)
        raise SystemExit(0)
    result = run(ticks=None if arg == "all" else int(arg))
    print("ticks", result.ticks, "steps", len(result.steps), "stopped", result.stopped, "ended_by", result.ended_by)
