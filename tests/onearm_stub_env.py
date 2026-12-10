# SPDX-License-Identifier: Apache-2.0
"""A stub environment for the one-arm ElRobot generator: the generator's own code runs on CPU past og.Environment, up to the first episode's
knife coupler (the KnifeCoupling call), with strict fakes for the simulator's objects.

What is real: the generator's main() (every line before the coupler), prepare_robot and its checks, the target route's arithmetic, the
ElRobot's forward kinematics and inverse kinematics (elrobot_kin, arm_ik), the T module's Run.step and move_knife, the pinned knife's and
the robot's frames, the scene JSON the generator wrote (the object poses come from its state registry, as OmniGibson loads them).

What is modelled, and how: the robot is kinematic (a drive write sets the joint at once, so the hand follows the target); its base is the
config's pose, and without one it stands at the origin, as OmniGibson places an unposed robot. The knife follows the gripper rigidly once
the fixed joint is defined and stops when the joint is removed. The props are static. The board's extents are a 0.6 x 0.5 x 0.02 m box (the
USD is not read here). The pxr classes are recorders, except the stage's prims, which the knife's attachment reads.

What is not: the solver (the MPM sim is the harness's FakeSolver), the physics, the cameras' images (black frames), and the coupler. The run
stops at KnifeCoupling, so the coupler's own code is not run.
"""

import contextlib
import importlib
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from onearm_generator_harness import REGISTRY, Stop, run_to_environment

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "elrobot" / "twoarm")]
import elrobot_onearm as E  # noqa: E402
import tofu_og_cut as T  # noqa: E402
import simfoundry.cutting.cosim as COS  # noqa: E402
import simfoundry.cutting.og_cosim as OGC  # noqa: E402
import simfoundry.cutting.render as RENDER  # noqa: E402

GEN = REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"
IDENT_Q = [0.0, 0.0, 0.0, 1.0]
_LAST_ENV = {}  # the most recent stub environment's objects, for the rigid-body reads of the run
_LOAD_SHIFT = None  # (model id, offset in m): an object the load moves away from its scene pose (the board, in the tests that move it)


class Strict:
    """A fake whose unmodelled attributes raise: the message names the attribute, so a new read is a stop, not a silent value."""

    def __getattr__(self, name):
        raise AttributeError(f"{type(self).__name__}.{name} is not modelled by the stub environment")


class _Rec:
    """A recorder for the pxr classes, which Kit provides: any attribute is another recorder, and a call returns one."""

    def __getattr__(self, name):
        return _Rec()

    def __call__(self, *a, **k):
        return _Rec()


def _pxr_module(stage_ref):
    """pxr's classes the generator and the attach routines use. FixedJoint.Define defines the joint on the stage; the rest are recorders."""
    mod = types.ModuleType("pxr")
    mod.Gf = _Rec()
    mod.Sdf = SimpleNamespace(Path=lambda p: str(p))

    class FixedJoint:
        @staticmethod
        def Define(stage, path):
            stage.define(str(path))
            return _Rec()

    mod.UsdPhysics = SimpleNamespace(FixedJoint=FixedJoint, FilteredPairsAPI=SimpleNamespace(Apply=lambda prim: _Rec()))
    return mod


class FakeStage(Strict):
    def __init__(self):
        self.prims = set()
        self.knife = None
        self.removed = []

    def GetPrimAtPath(self, path):
        return SimpleNamespace(IsValid=lambda: str(path) in self.prims)

    def define(self, path):
        self.prims.add(path)
        if path == E.KNIFE_JOINT_PATH and self.knife is not None:
            self.knife.attach()

    def RemovePrim(self, path):
        self.prims.discard(str(path))
        self.removed.append(str(path))
        if str(path) == E.KNIFE_JOINT_PATH and self.knife is not None:
            self.knife.detach()

    def has(self, path):
        return path in self.prims


class FakeSkybox(Strict):
    """og.sim.skybox: the dome light's intensity and colour as plain attributes (the --background apply sets and reads them)."""

    def __init__(self):
        self.intensity = 2500.0
        self.color = [1.0, 1.0, 1.0]


class FakeSim(Strict):
    def __init__(self, stage):
        self.stage = stage
        self.steps = 0
        self.skybox = FakeSkybox()
        self.couplers = []  # the started couplers: each physics step runs their post-step, as the simulator's callbacks do

    def get_physics_dt(self):
        return 1.0 / 120.0

    def _physics(self):
        self.steps += 1
        for c in list(self.couplers):
            c._post_step(self.get_physics_dt())

    def step(self):
        self._physics()

    def step_physics(self):
        self._physics()

    def render(self):
        pass

    def render_on_step(self, flag):
        return contextlib.nullcontext()


class FakeView(Strict):
    """The articulation view: the arm's armatures (set and read back, the drive settings), the gravity forces (zero: the stub's physics is
    kinematic), and the Gripper_Base body's Jacobian (a finite difference of the forward kinematics: the knife's feedforward reads it)."""

    def __init__(self, robot, n_dof=9):
        self.robot = robot
        self.arm = np.zeros(7)
        self.n_dof = n_dof
        self.body_names = [E.GRIPPER_LINK]

    def set_armatures(self, values, joint_indices=None):
        self.arm[:] = np.asarray(values, float).reshape(-1)[:7]

    def get_armatures(self, joint_indices=None):
        return np.full((1, len(np.asarray(joint_indices).reshape(-1))), 0.01)

    def get_generalized_gravity_forces(self, clone=True):
        return np.zeros((1, self.n_dof))

    def get_jacobians(self, clone=True):
        r = self.robot
        q = r.q9[:7].copy()
        T0 = r._gripper_world()
        J = np.zeros((6, self.n_dof))
        h = 1e-6
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = h
            T1 = r.base_T @ E._kin().fk(E.arm_ik._joints(q + dq))[0][E.GRIPPER_LINK]
            J[:3, j] = (T1[:3, 3] - T0[:3, 3]) / h
            J[3:, j] = Rot.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_rotvec() / h
        return np.array([[J]])  # (env, body, 6, dof)


class FakeJoint(Strict):
    def __init__(self, dof, stiffness, damping, max_effort):
        self.dof_indices = [dof]
        self.stiffness, self.damping, self.max_effort = stiffness, damping, max_effort


class FakeLink(Strict):
    """A link whose pose is ``pose_fn()`` (a 4x4 world matrix); a link without a pose function raises when its pose is read."""

    def __init__(self, prim_path, pose_fn=None):
        self.prim_path = prim_path
        self._pose_fn = pose_fn

    def get_position_orientation(self, frame=None, clone=None):
        if self._pose_fn is None:
            raise AttributeError(f"link {self.prim_path} has no modelled pose")
        M = self._pose_fn()
        return _t(M[:3, 3]), _t(Rot.from_matrix(M[:3, :3]).as_quat())


def _t(x):
    """A pose's value as OmniGibson returns it: a float32 torch tensor (the generator calls .clone() on them)."""
    return torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32)


def _pose(p, q):
    M = np.eye(4)
    M[:3, :3] = Rot.from_quat(np.asarray(q, float)).as_matrix()
    M[:3, 3] = np.asarray(p, float)
    return M


class FakeRobot(Strict):
    """The ElRobot, kinematic: its joints (the arm's seven, then the two jaws, the order of ElRobotDrive's indices), its base pose, and the
    forward kinematics of its tool frame and gripper base. Every drive write is recorded and sets the joint at once.

    STIFFNESS is the arm joints' stiffness as the stub robot reads it back (the target route's value; a test sets another to model a USD
    that overwrites the gain)."""

    STIFFNESS = E.ARM_KP

    def __init__(self, base_pos, base_quat):
        self.name = "robot0"
        self.default_arm = "default"
        self.base_T = _pose(base_pos, base_quat)
        self.q9 = np.zeros(9)
        self.joints = {}
        for i, n in enumerate(list(E.ARM) + [E.JAW_1, E.JAW_2]):
            jaw = n in (E.JAW_1, E.JAW_2)
            self.joints[n] = FakeJoint(i, 1.0 if jaw else self.STIFFNESS, 0.5 if jaw else E.ARM_KD,
                                       1.0 if jaw else E.effort_model.TORQUE_LIMIT_NM)
        self._articulation_view = FakeView(self)
        self.links = {E.GRIPPER_LINK: FakeLink(f"/World/robot0/{E.GRIPPER_LINK}", self._gripper_world)}
        for n in E.ATTACH_FILTER_LINKS:  # the filter's links have prim paths (their poses are not read here)
            if n != E.GRIPPER_LINK:
                self.links[n] = FakeLink(f"/World/robot0/{n}")
        self.eef_links = {"default": FakeLink("/World/robot0/tool", self._tool_world)}
        self.calls = []
        self.control_enabled = None  # set by the run; a value that no code reads

    def _fk(self):
        T_fk, _ = E._kin().fk(E.arm_ik._joints(self.q9[:7]))
        return T_fk

    def _gripper_world(self):
        return self.base_T @ self._fk()[E.GRIPPER_LINK]

    def _tool_world(self):
        return self._gripper_world() @ E.T_G_TOOL

    def get_position_orientation(self, frame=None, clone=None):
        return _t(self.base_T[:3, 3]), _t(Rot.from_matrix(self.base_T[:3, :3]).as_quat())

    def get_joint_positions(self, normalized=False):
        return self.q9.copy()

    def set_joint_positions(self, positions, indices=None, drive=False, normalized=False):
        idx = np.asarray(indices).reshape(-1).astype(int)
        vals = np.asarray(positions, float).reshape(-1)[: len(idx)]
        self.q9[idx] = vals  # kinematic: the drive reaches its target at once
        self.calls.append(("set_joint_positions", drive, idx.tolist(), vals.tolist()))

    def set_joint_velocities(self, velocities, indices=None, drive=False, normalized=False):
        self.calls.append(("set_joint_velocities", drive, np.asarray(velocities, float).reshape(-1).tolist()))

    def set_joint_efforts(self, efforts, indices=None, normalized=False):
        self.calls.append(("set_joint_efforts", None, np.asarray(efforts, float).reshape(-1).tolist()))


class FakeCamera(Strict):
    def __init__(self, name, sensor=None):
        self.name = name
        self.focal_length = None
        self.poses = []
        self.reads = 0
        self.from_config = sensor is not None
        # a sensor the generator builds from its config (--top-camera): its size, lens and placement are the config's
        kw = (sensor or {}).get("sensor_kwargs", {})
        self.width, self.height = int(kw.get("image_width", 224)), int(kw.get("image_height", 224))
        self.horizontal_aperture = kw.get("horizontal_aperture")
        self._config_focal = kw.get("focal_length")
        self._config_pose = (sensor or {}).get("position"), (sensor or {}).get("orientation")

    def set_position_orientation(self, position=None, orientation=None, frame="world"):
        self.poses.append((np.asarray(position, float).tolist(), np.asarray(orientation, float).tolist()))

    def get_obs(self):
        self.reads += 1
        # the front and wrist frames stay zeros as before; a config-built camera's frame carries its read number, so a test can tell ticks apart
        value = self.reads % 256 if self.from_config else 0
        return ({"rgb": np.full((self.height, self.width, 4), value, np.uint8)}, {})

    @property
    def camera_parameters(self):
        """The render product's view and projection in OmniGibson's row-vector convention (world point x -> [x 1] V, then P),
        built from the sensor's own config: the stub's model of the simulator, which the GPU read-back gate checks for real."""
        C, q = (np.asarray(v, float) for v in self._config_pose)
        x, y, z, w = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        V = np.eye(4)
        V[:3, :3] = R
        V[3, :3] = -C @ R
        fx = self._config_focal * self.width / self.horizontal_aperture
        P = np.zeros((4, 4))
        P[0, 0], P[1, 1] = 2 * fx / self.width, 2 * fx / self.height  # square pixels: fy = fx, P11 scales by H
        P[2, 0], P[2, 1] = 1.0 - 2 * (self.width / 2) / self.width, 2 * (self.height / 2) / self.height - 1.0
        P[2, 2], P[2, 3], P[3, 2] = 5.0e-4, -1.0, 1.0e-2
        return {"cameraViewTransform": V.reshape(-1).tolist(), "cameraProjection": P.reshape(-1).tolist(),
                "renderProductResolution": [self.width, self.height]}


class FakeBodyLink(FakeLink):
    """The knife's rigid body: its gravity flag, its prim path, and its pose (the knife's own)."""

    def __init__(self, owner):
        super().__init__(f"/World/{owner.name}", owner.pose_matrix)
        self.gravity = True

    def disable_gravity(self):
        self.gravity = False

    def enable_gravity(self):
        self.gravity = True


class FakeObject(Strict):
    """A prop, static. The knife (E.KNIFE_NAME) is the one object that a fixed joint can attach to the gripper."""

    kinematic_only = False  # OmniGibson's EntityPrim.kinematic_only: a rigid body with velocities

    @property
    def prim_path(self):  # the step log takes the board's, to tell the knife's contacts with it from the others
        return f"/World/{self.name}"

    def __init__(self, name, pos, quat, stage=None, robot=None, aabb=None):
        self.name = name
        self._M = _pose(pos, quat)
        self._stage, self._robot = stage, robot
        self._attached_rel = None
        self._aabb = aabb
        self.root_link = FakeBodyLink(self)
        self.lin_vel = np.zeros(3)
        self.ang_vel = np.zeros(3)

    def pose_matrix(self):
        if self._attached_rel is not None:  # the fixed joint: the knife moves with the gripper, rigidly
            return self._robot._gripper_world() @ self._attached_rel
        return self._M

    def attach(self):
        self._attached_rel = np.linalg.inv(self._robot._gripper_world()) @ self._M

    def detach(self):
        self._M = self.pose_matrix()
        self._attached_rel = None

    def get_position_orientation(self, frame=None, clone=None):
        M = self.pose_matrix()
        return _t(M[:3, 3]), _t(Rot.from_matrix(M[:3, :3]).as_quat())

    def set_position_orientation(self, position=None, orientation=None, frame=None):
        M = self.pose_matrix().copy()
        if position is not None:
            M[:3, 3] = np.asarray(position, float)
        if orientation is not None:
            M[:3, :3] = Rot.from_quat(np.asarray(orientation, float)).as_matrix()
        if self._attached_rel is not None:
            self._attached_rel = np.linalg.inv(self._robot._gripper_world()) @ M
        else:
            self._M = M

    def set_linear_velocity(self, v):
        self.lin_vel = np.asarray(v, float)

    def set_angular_velocity(self, v):
        self.ang_vel = np.asarray(v, float)

    @property
    def aabb(self):
        lo, hi = self._aabb if self._aabb is not None else (np.array([-0.3, -0.25, 0.0]), np.array([0.3, 0.25, 0.02]))
        p = self.pose_matrix()[:3, 3]
        return p + lo, p + hi


class FakeScene(Strict):
    def __init__(self, objects):
        self.objects = objects
        self._by_name = {o.name: o for o in objects}

    def object_registry(self, key, value):
        if key != "name":
            raise AttributeError(f"object_registry({key!r}) is not modelled")
        return self._by_name[value]


class FakeEnv(Strict):
    def __init__(self, configs):
        og = sys.modules["omnigibson"]
        stage = FakeStage()
        importlib.import_module("omnigibson.objects")  # the real environment loads the object classes, which register their types
        # OmniGibson looks each config's type up in its registry: a type that no import registered is refused at the environment
        for cfg in configs.get("robots") or []:
            assert cfg["type"] in REGISTRY["robots"], \
                f"Invalid robot type received! Registered: {sorted(REGISTRY['robots'])}; got: {cfg['type']}"
        for cfg in configs.get("objects") or []:
            assert cfg["type"] in REGISTRY["objects"], \
                f"Invalid object type received! Registered: {sorted(REGISTRY['objects'])}; got: {cfg['type']}"
        robots_cfg = configs.get("robots") or []
        if robots_cfg:
            r = robots_cfg[0]
            # OmniGibson places a robot at its config's pose; without one, at the origin (identity orientation)
            pos, quat = r.get("position", [0.0, 0.0, 0.0]), r.get("orientation", IDENT_Q)
        else:
            pos, quat = [0.0, 0.0, 0.0], IDENT_Q
        self.robot = FakeRobot(pos, quat)
        stage.robot = self.robot
        objs = []
        scene_json = configs["scene"]["scene_file"]  # the generator's scene dict (the edit_scene output), as the config carries it
        if not isinstance(scene_json, dict):
            scene_json = json.loads(Path(scene_json).read_text(encoding="utf-8"))
        registry = scene_json["state"]["registry"]["object_registry"]
        for name in scene_json["objects_info"]["init_info"]:
            reg = registry[name]["root_link"]
            objs.append(FakeObject(name, reg["pos"], reg["ori"], stage=stage, robot=self.robot))
        for cfg in configs.get("objects") or []:  # the config's own objects (the pedestal): placed at their config poses
            objs.append(FakeObject(cfg["name"], cfg.get("position", [0.0, 0.0, 0.0]), cfg.get("orientation", IDENT_Q), stage=stage,
                                   robot=self.robot, aabb=(np.array([-0.05, -0.06, 0.0]), np.array([0.05, 0.06, 0.1]))))
        if _LOAD_SHIFT is not None:  # the environment's load moves one object off the scene's pose (a board pushed while loading)
            model, offset = _LOAD_SHIFT
            init_args = scene_json["objects_info"]["init_info"]
            moved = [o for o in objs if init_args.get(o.name, {}).get("args", {}).get("model") == model]
            assert len(moved) == 1, f"the load shift needs one object of model {model}, found {len(moved)}"
            moved[0].set_position_orientation(position=moved[0].pose_matrix()[:3, 3] + np.asarray(offset, float))
        knife = next(o for o in objs if o.name == E.KNIFE_NAME)
        stage.knife = knife
        self.stage = stage
        self.scene = FakeScene(objs)
        self.robots = [self.robot]
        # the cameras the config names: front and wrist as before (zero frames; --cameras may leave front out), and top from its config
        named = {s["name"]: s for s in configs["env"]["external_sensors"]}
        self.external_sensors = {n: FakeCamera(n) for n in ("front", "wrist") if n in named}
        if "top" in named:
            self.external_sensors["top"] = FakeCamera("top", named["top"])
        self.sim = FakeSim(stage)
        og.sim = self.sim  # the generator reads og.sim (the stage, the physics step) from the module
        _LAST_ENV.clear()
        _LAST_ENV.update({"objects": {o.root_link.prim_path: o for o in objs}, "robot": self.robot, "env": self, "sim": self.sim,
                          "by_name": {o.name: o for o in objs},
                          "init_args": {n: v["args"] for n, v in scene_json["objects_info"]["init_info"].items()}})

    def reset(self):
        return None


def _rigid_body_pose(prim_path):
    """og_cosim.rigid_body_pose on the stub: the pose of the object whose body has this prim path."""
    obj = _LAST_ENV["objects"][prim_path]
    M = obj.pose_matrix()
    return _t(M[:3, 3]), _t(Rot.from_matrix(M[:3, :3]).as_quat())


class _CookStub:
    """cook_stroke is the real solver's planner, which the stub solver does not run: this stand-in returns the knife's pose on the block at
    the start (the knife held over the block's centre, 0.05 m above it) for the traj's state(0), and the same at every time."""

    def __init__(self, *a, **k):
        pass

    def state(self, t):
        return (SimpleNamespace(origin=np.array([0.0, 0.0, 0.05]), axes=lambda: (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                                                                                  np.array([0, 0, 1.0]))), None)


def make_environment(configs):
    return FakeEnv(configs)


def run_to_coupler(argv, *, generator_path=GEN, name="gen_stub_coupler"):
    """Runs the generator on the stub environment up to the first episode's KnifeCoupling call.

    Returns the harness's capture plus ``coupling`` (the KnifeCoupling call's kwargs), ``run`` (the EpisodeRun's instance at that point),
    ``cams`` (the cameras with their focal lengths), ``env`` (the stub environment), and ``setup`` (setup.json as the generator wrote it, when it
    got that far).
    """
    spy = {}
    orig_run_init = T.Run.__init__

    def knife_coupling(*args, **kwargs):
        spy["coupling"] = {"args": len(args), "kwargs": kwargs}
        raise Stop()

    def run_init(self, *a, **k):
        orig_run_init(self, *a, **k)
        spy.setdefault("runs", []).append(self)

    out = Path(argv[argv.index("--out") + 1])
    saved_pxr = sys.modules.get("pxr")
    sys.modules["pxr"] = _pxr_module(None)  # the generator's and the attach routines' pxr imports, recorders on the stub stage
    try:
        captured = run_to_environment(generator_path, argv, name=name, environment=make_environment,
                                      patches=[(COS, "KnifeCoupling", knife_coupling), (T.Run, "__init__", run_init),
                                               (OGC, "rigid_body_pose", _rigid_body_pose)])
    finally:
        if saved_pxr is None:
            sys.modules.pop("pxr", None)
        else:
            sys.modules["pxr"] = saved_pxr
    captured["coupling"] = spy.get("coupling")
    captured["run"] = (spy.get("runs") or [None])[-1]
    captured["env"] = _LAST_ENV.get("env")
    captured["cams"] = dict(_LAST_ENV["env"].external_sensors) if _LAST_ENV.get("env") is not None else {}
    setup = out / "setup.json"
    captured["setup"] = json.loads(setup.read_text(encoding="utf-8")) if setup.is_file() else None
    return captured


# ---- the positive control: the generator's first episode to the end of its record, on good values (wiring, not physics) ----

class GoodSolver(Strict):
    """The solver's values of a good episode: two pieces of equal mass, no ligament, one complete cut, the particles on the block. The
    stroke's motion is the knife's (T.cook), the solver's steps are the coupler's records (FakeBaseCoupler): nothing here is a physics step."""

    N = 40

    def __init__(self, material, block_size, knife, config, device="cuda:0", inside=None):
        self.knife_geometry = knife
        size = np.asarray(block_size, dtype=float)
        self.block_min = np.zeros(3)
        self.block_max = size.copy()
        self.board_z = 0.0
        self.dt = 1.0 / 120.0
        self.particle_mass = 2e-3  # kg per particle: a declared value, the mass sum of the episode's record
        self.n_particles = self.N
        self.n_cuts = 1
        self.config = config
        xs = np.linspace(0.1, 0.9, self.N) * size[0]
        self.x0 = np.stack([xs, np.full(self.N, 0.5 * size[1]), np.full(self.N, 0.5 * size[2])], axis=1)
        self.skin = np.zeros((0, 3))
        self._pieces = np.array([0] * (self.N // 2) + [1] * (self.N // 2))  # the piece of each particle
        self._groups = np.array([0, 1])  # the group of each piece: groups per particle = piece_groups()[pieces()]
        # the one cut's frame (origin, e_u, e_v, e_w): the plane across the block's middle, as the two pieces above are on either side of it
        self._cut_frames = [(np.array([0.5 * size[0], 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))]

    def positions(self):
        return self.x0.copy()

    def pieces(self):
        return self._pieces.copy()

    def piece_groups(self):
        return self._groups.copy()

    def connected_pieces(self):
        return 2

    def cut_complete(self, i):
        return True

    def ligament_height(self, c, x):
        return 0.0


class FakeBaseCoupler(Strict):
    """The coupler's base (og_cosim.PhysicsStepCoupler) as the generator uses it: start and stop, the wrench the capped subclass reads, and one
    record per physics step while started (the Run.step reads them). The forces are small: well under the cap."""

    FORCE = np.array([0.2, 0.0, -0.4])  # N

    def __init__(self, coupling, prim_path, apply_wrench=True):
        self.coupling = coupling
        self.prim_path = prim_path
        self.apply_wrench = apply_wrench
        self.records = []
        self.wrench = None
        self.started = False

    def start(self):
        self.started = True
        _LAST_ENV["sim"].couplers.append(self)

    def stop(self):
        self.started = False
        if self in _LAST_ENV["sim"].couplers:
            _LAST_ENV["sim"].couplers.remove(self)

    def _post_step(self, dt):
        force, point, moment = self.FORCE.copy(), np.zeros(3), np.zeros(3)
        self.wrench = (force, point, moment)
        self.records.append({"solver_t": len(self.records) * dt, "advanced": True, "cut": False, "force": force, "moment": moment,
                             "wall_s": 1e-4})


class FakeCoupling(Strict):
    """KnifeCoupling as the episode uses it: the solver, the solver-to-world frame and the armed flag (the cut count reads it)."""

    def __init__(self, sim, S, **kw):
        self.sim = sim
        self.S = S
        self.armed = True
        self.kwargs = kw

    def world_from_sim(self):
        return np.linalg.inv(self.S)


class FakeFoodPoints(Strict):
    """The food's points in the stage (the viewer's markers): the stub keeps the last positions, which is all the episode reads."""

    def __init__(self, stage, path, skin, radius, unused, rgb, albedo=None):
        self.path = path
        self.last = None

    def update(self, X):
        self.last = np.asarray(X, dtype=float)


def _board_hulls(path):
    """The board's colliders as the generator asks for them. Before the environment exists (edit_scene places the board from its hull's top),
    the stub's box; after it (BoardTop measures the knife's clearance over the board's placed pose), the flat slab of _flat_board_hulls.
    The two are the same board: the first is in the scene's frame, the second in the world's."""
    if "init_args" not in _LAST_ENV:
        return [_box_hull_local()]
    return _flat_board_hulls(path)


def _flat_board_hulls(path):
    """The board's collider as a flat slab in the world at the board's origin height, written in the board's own frame: BoardTop maps a hull
    through the board's scale and orientation, so the slab is ((corner - origin) R) / scale. The board is found by its category and model
    (the board's USD path ends objects/<category>/<model>/usd), so the slab follows the scene's board whatever its registry orientation.
    The stub's board is 0.6 x 0.5 m in the world; the top is the origin's height."""
    parts = Path(path).parts  # .../objects/<category>/<model>/usd/<file>
    model = parts[-3]
    for name, args in _LAST_ENV["init_args"].items():
        if args.get("model") == model:
            obj = _LAST_ENV["by_name"][name]
            M = obj.pose_matrix()
            R, origin = M[:3, :3], M[:3, 3]
            scale = np.asarray(args.get("scale", [1.0, 1.0, 1.0]), dtype=float)
            top = origin[2]
            corners = np.array([[x, y, z] for x in (origin[0] - 0.3, origin[0] + 0.3) for y in (origin[1] - 0.25, origin[1] + 0.25)
                                for z in (top - 0.02, top)])
            return [((corners - origin) @ R) / scale[None, :]]  # the hull in the board's frame: BoardTop maps it back through R and scale
    raise KeyError(f"no object of the scene is the board model {model}")


def _box_hull_local():
    """The harness's box (0.6 x 0.5 x 0.02 m, top at 0.02 m) in the board's frame, as edit_scene reads it before the environment exists."""
    import itertools

    return np.array([[x, y, z] for x, y, z in itertools.product((-0.3, 0.3), (-0.25, 0.25), (0.0, 0.02))], dtype=float)


def _tofu_look(x0, skin, seed=0, cloth_period=6.0e-3, cloth=0.045):
    """The albedo and gloss of each particle (render.tofu_look reads the cloth and seed; the stub's colours are flat)."""
    n = len(x0)
    return np.full((n, 3), 0.5), np.zeros(n)


def run_to_episode(argv, *, generator_path=GEN, name="gen_stub_episode", load_shift=None):
    """Runs the generator's first episode on the good values, through its record: the judge, the outcome, the episode arrays and its JSON.

    The exit after the last episode is an exception (the harness catches it). Returns the harness's capture plus ``coupling`` (the
    KnifeCoupling kwargs), ``run`` (the EpisodeRun), ``env`` (the stub environment), ``setup`` (setup.json) and ``episode`` (ep_00000.json as
    the generator wrote it), and ``npz`` (the path of ep_00000.npz).
    """
    spy = {}
    global _LOAD_SHIFT
    _LAST_ENV.clear()  # the stub's state is per run: nothing from an earlier run may answer the pre-environment calls
    _LOAD_SHIFT = load_shift
    orig_run_init = T.Run.__init__

    def knife_coupling(*args, **kwargs):
        spy["coupling"] = {"args": len(args), "kwargs": kwargs}
        return FakeCoupling(args[0], args[1], **kwargs)

    def run_init(self, *a, **k):
        orig_run_init(self, *a, **k)
        spy.setdefault("runs", []).append(self)

    def exit_after_record(code=0):
        raise Stop()  # the generator's os._exit(0) after its last episode

    # every IK solve of the run, in order, as the arm returned it: the positive control checks the rows' joint commands against these,
    # so a command written from anywhere else (zeros, the previous step's) is caught. The class is the module the generator imports, which
    # is a mutant's module when a test has swapped it in.
    solves = []
    arm_cls = sys.modules["elrobot_onearm"].ElRobotArm
    arm_action = arm_cls.action

    def recording_action(self, E_world, gripper=None):
        out = arm_action(self, E_world, gripper)
        solves.append(np.asarray(out["q"], dtype=float).copy())
        return out

    out = Path(argv[argv.index("--out") + 1])
    saved_pxr = sys.modules.get("pxr")
    sys.modules["pxr"] = _pxr_module(None)
    try:
        captured = run_to_environment(generator_path, argv, name=name, environment=make_environment, solver_factory=GoodSolver,
                                      board_hulls=_board_hulls,
                                      patches=[(COS, "KnifeCoupling", knife_coupling), (T.Run, "__init__", run_init),
                                               (OGC, "rigid_body_pose", _rigid_body_pose), (OGC, "PhysicsStepCoupler", FakeBaseCoupler),
                                               (OGC, "FoodPoints", FakeFoodPoints), (RENDER, "tofu_look", _tofu_look),
                                               (os, "_exit", exit_after_record), (arm_cls, "action", recording_action)])
    finally:
        _LOAD_SHIFT = None
        if saved_pxr is None:
            sys.modules.pop("pxr", None)
        else:
            sys.modules["pxr"] = saved_pxr
    captured["coupling"] = spy.get("coupling")
    captured["run"] = (spy.get("runs") or [None])[-1]
    captured["env"] = _LAST_ENV.get("env")
    captured["cams"] = dict(_LAST_ENV["env"].external_sensors) if _LAST_ENV.get("env") is not None else {}
    setup = out / "setup.json"
    captured["setup"] = json.loads(setup.read_text(encoding="utf-8")) if setup.is_file() else None
    ep = out / "ep_00000.json"
    captured["episode"] = json.loads(ep.read_text(encoding="utf-8")) if ep.is_file() else None
    captured["npz"] = out / "ep_00000.npz" if (out / "ep_00000.npz").is_file() else None
    captured["solves"] = solves
    return captured
