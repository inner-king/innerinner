# SPDX-License-Identifier: Apache-2.0
"""The two-tool step coupler (simfoundry/cutting/og_two_tool_cosim.py) on a fake PhysX: no Isaac Sim, CPU only.

``omnigibson`` is faked in ``sys.modules`` with the calls the base class makes. A physics step is run by calling the
callbacks in PhysX's order: pre-step, the solver, post-step. Every call the fake gets goes to one log, so the order of
the knife's read, the plate's read, the coupling's call and the applied wrenches can be checked. Most tests use a stub
coupling; the ones that compare with the knife coupling run the real solver on a small block.
"""

import ast
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting import og_cosim  # noqa: E402
from simfoundry.cutting.cosim import KnifeCoupling, matrix_to_quat_xyzw  # noqa: E402
from simfoundry.cutting.knife import KnifePose  # noqa: E402
from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.og_cosim import PhysicsStepCoupler  # noqa: E402
from simfoundry.cutting.og_two_tool_cosim import TwoToolStepCoupler, press_reaction_z, rest_reasons  # noqa: E402
from simfoundry.cutting.press_plate import PenaltyParams, PressPlateState  # noqa: E402
from simfoundry.cutting.two_tool_cosim import PlatePose, TwoToolCoupling, TwoToolStep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DX = 4e-3
BLOCK = (0.032, 0.024, 0.016)
CONFIG = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03)
H = 1.0 / 120.0  # a physics step
ACROSS = -math.pi / 2.0  # the blade's edge along -y, its normal along +x
PLATE_HALF_U = 3.0e-3
PLATE_HALF_V = 9.4e-3
PATH_ID = 4242  # the id the fake PhysX gives the knife's prim path
KNIFE = "/World/knife/body"
IDENT = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))  # a knife body at the origin


# -- helpers ----------------------------------------------------------------------------


def _sim():
    return MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")


def _top(sim):
    return float(sim.positions()[:, 2].max()) + 0.5 * DX / CONFIG.particles_per_axis


def _centre(sim):
    return 0.5 * (sim.block_min + sim.block_max)[:2]


def _plate(centre, bottom, kappa=0.25, eta=0.5):
    """A penalty plate whose underside centre is at ``centre`` (x, y) and ``bottom`` (z)."""
    return PressPlateState(np.array([centre[0], centre[1], bottom]), 0.0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                           footprint="penalty", penalty=PenaltyParams(kappa=kappa, eta=eta))


def _world_frame(yaw=math.radians(35.0), shift=(0.4, -0.2, 0.75)):
    """A world in which the solver's box is turned and moved: the matrix that maps world to solver."""
    c, s = math.cos(yaw), math.sin(yaw)
    W = np.eye(4)
    W[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    W[:3, 3] = shift
    return np.linalg.inv(W)


def _body(pose_sim, sim_from_world):
    """World pose (position, xyzw) of a knife body whose frame is the solver's knife frame."""
    W = np.linalg.inv(sim_from_world)
    R = W[:3, :3] @ np.stack(pose_sim.axes(), axis=1)
    return W[:3, :3] @ pose_sim.origin + W[:3, 3], matrix_to_quat_xyzw(R)


def _world_plate(solver_centre, solver_yaw, sim_from_world):
    """The world PlatePose of a solver-frame pose: the inverse of the coupling's map, the yaw turned back."""
    W = np.linalg.inv(sim_from_world)
    theta = math.atan2(float(sim_from_world[1, 0]), float(sim_from_world[0, 0]))
    return PlatePose(W[:3, :3] @ np.asarray(solver_centre, dtype=float) + W[:3, 3], solver_yaw - theta)


def _far_knife(sim):
    """A knife held well outside the solver's box, at the height of the block's top."""
    Lx = float(sim.domain_size[0])
    c = 0.5 * (sim.block_min + sim.block_max)
    return KnifePose(np.array([Lx + 0.10, c[1], sim.block_max[2] + 0.006]), ACROSS)


def _knife_path(sim, k, n_far, n_app):
    """The knife's solver-frame pose at step k: far off, moved in over the block, then down onto it at 8 cm/s."""
    Lx = float(sim.domain_size[0])
    c = 0.5 * (sim.block_min + sim.block_max)
    hover = sim.block_max[2] + 0.006
    bottom = sim.board_z + 0.3e-3
    far = np.array([Lx + 0.10, c[1], hover])
    over = np.array([c[0] + 1.0e-3, c[1], hover])
    if k < n_far:
        origin = far
    elif k < n_far + n_app:
        origin = far + (k - n_far + 1) / n_app * (over - far)
    else:
        z = max(bottom, hover - 0.08 * (k - n_far - n_app + 1) * H)
        origin = np.array([over[0], over[1], z])
    return KnifePose(origin, ACROSS)


def _capped_coupler_class(base_cls, f_max, m_max):
    """``capped_coupler`` from scripts/cutting/tofu_policy_episodes.py, read from its source (no Isaac needed)."""
    tree = ast.parse((ROOT / "scripts/cutting/tofu_policy_episodes.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "capped_coupler")
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "capped_coupler", "exec"), ns)
    return ns["capped_coupler"](base_cls, f_max, m_max)


def _answer(force_applied=(0.0, 0.0, 1.0), moment_applied=(0.0, 0.0, 0.0), measured=None, measured_moment=None,
            advanced=True, press_force=None, rest_reason=None):
    """A TwoToolStep as the coupling gives it; ``force_applied=None`` stands for a non-finite measured wrench."""
    applied = None if force_applied is None else np.asarray(force_applied, dtype=float)
    moment = None if applied is None else np.asarray(moment_applied, dtype=float)
    if measured is None:
        measured = applied
    if measured_moment is None:
        measured_moment = np.zeros(3)
    if rest_reason is None:
        rest_reason = "" if advanced else "not_near"
    return TwoToolStep(
        force=None if measured is None else np.asarray(measured, dtype=float),
        moment=np.asarray(measured_moment, dtype=float), point=np.zeros(3),
        advanced=advanced, force_applied=applied, moment_applied=moment, rest_reason=rest_reason,
        press_force=press_force,
    )


class StubCoupling:
    """A coupling that answers each step with the next scripted ``TwoToolStep`` and keeps the calls it got."""

    def __init__(self, log, answers, plate=None):
        self.log = log
        self.answers = list(answers)
        self.plate = plate
        self.blown = False
        self.records = []
        self.calls = []

    def step(self, dt, pos, quat, begin_cut=None, plate_pose=None):
        self.calls.append(dict(dt=dt, pos=pos, quat=quat, begin_cut=begin_cut, plate_pose=plate_pose))
        self.log.append(("coupling",))
        return self.answers.pop(0)


class FakePhysX:
    """The OmniGibson calls the coupler makes, logged to one list, and PhysX's order of the callbacks."""

    def __init__(self, log):
        self.log = log
        self.subs = []  # (callback, pre_step, order), as subscribed
        self.poses = []  # the knife body's (position, quaternion) at each physics step, in order
        self.sim = SimpleNamespace(
            current_time=0.0,
            stage_id=7,
            pi=SimpleNamespace(subscribe_physics_on_step_events=self._subscribe),
            psi=SimpleNamespace(apply_force_at_pos=self._apply_force, apply_torque=self._apply_torque),
        )

    def reset(self):
        self.log.clear()
        self.subs.clear()
        self.poses.clear()
        self.sim.current_time = 0.0

    def rigid_body_pose(self, path):
        self.log.append(("knife", path))
        pos, quat = self.poses.pop(0)
        return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)

    def _subscribe(self, callback, pre_step, order):
        self.subs.append((callback, bool(pre_step), int(order)))
        return len(self.subs) - 1

    def _apply_force(self, stage, body, force, point):
        self.log.append(("force", stage, body, tuple(force), tuple(point)))

    def _apply_torque(self, stage, body, torque):
        self.log.append(("torque", stage, body, tuple(torque)))

    def physics_step(self, dt):
        """One physics step, as PhysX runs it: the pre-step callbacks, the solver, then the post-step callbacks."""
        for callback, pre, _ in sorted(self.subs, key=lambda s: s[2]):
            if pre:
                callback(dt)
        self.sim.current_time += dt
        for callback, pre, _ in sorted(self.subs, key=lambda s: s[2]):
            if not pre:
                callback(dt)


@pytest.fixture
def physx(monkeypatch):
    log = []
    fake = FakePhysX(log)
    og = types.ModuleType("omnigibson")
    og.sim = fake.sim
    lazy = types.ModuleType("omnigibson.lazy")
    lazy.pxr = SimpleNamespace(PhysicsSchemaTools=SimpleNamespace(sdfPathToInt=lambda path: PATH_ID),
                               Sdf=SimpleNamespace(Path=str))
    og.lazy = lazy
    monkeypatch.setitem(sys.modules, "omnigibson", og)
    monkeypatch.setitem(sys.modules, "omnigibson.lazy", lazy)
    monkeypatch.setattr(og_cosim, "rigid_body_pose", fake.rigid_body_pose)
    return fake


def _forces(log):
    """The wrench entries PhysX was given, in order."""
    return [e for e in log if e[0] in ("force", "torque")]


# -- the wrench reaches PhysX one physics step late ---------------------------------------


def test_the_wrench_of_one_physics_step_is_applied_before_the_next_physics_step(physx):
    coupling = StubCoupling(physx.log, [_answer((0.0, 0.0, 1.0)), _answer((0.0, 0.0, 2.0))])
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert physx.log == [
        ("knife", KNIFE), ("coupling",),
        ("force", 7, PATH_ID, (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), ("torque", 7, PATH_ID, (0.0, 0.0, 0.0)),
        ("knife", KNIFE), ("coupling",),
    ]


def test_the_applied_force_is_the_capped_one_the_coupling_gave_not_the_measured_one(physx):
    coupling = StubCoupling(physx.log, [_answer((0.0, 0.0, 2.0), measured=(0.0, 0.0, 10.0)),
                                        _answer(advanced=False)])
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert [e[3] for e in _forces(physx.log) if e[0] == "force"] == [(0.0, 0.0, 2.0)]


def test_the_applied_moment_is_the_capped_one_the_coupling_gave_not_the_measured_one(physx):
    coupling = StubCoupling(physx.log, [_answer(moment_applied=(0.0, 0.0, 0.5), measured_moment=(0.0, 0.0, 4.0)),
                                        _answer(advanced=False)])
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert [e for e in physx.log if e[0] == "torque"] == [("torque", 7, PATH_ID, (0.0, 0.0, 0.5))]


def test_a_rested_or_non_finite_step_does_not_apply_the_wrench_of_the_step_before(physx):
    answers = [
        _answer((0.0, 0.0, 1.0)),  # 1: runs; its wrench is applied before step 2
        _answer((0.0, 0.0, 9.0), advanced=False),  # 2: rested, with a force it should not give: nothing after it
        _answer(force_applied=None),  # 3: a non-finite wrench: nothing after it either
        _answer((0.0, 0.0, 4.0)),  # 4: runs; its wrench is applied before step 5
        _answer((0.0, 0.0, 5.0)),
    ]
    coupling = StubCoupling(physx.log, answers)
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT] * 5)
    for _ in range(5):
        physx.physics_step(H)
    assert [e[3] for e in _forces(physx.log) if e[0] == "force"] == [(0.0, 0.0, 1.0), (0.0, 0.0, 4.0)]


@pytest.mark.parametrize("answer", [
    _answer(force_applied=None),  # a non-finite measured wrench: the coupling gives None, and blows
    _answer(force_applied=(0.0, 0.0, 1.0), advanced=False),  # rested, yet with a force: still nothing is applied
])
def test_a_non_finite_or_rested_step_applies_nothing(physx, answer):
    coupling = StubCoupling(physx.log, [answer, answer])
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert _forces(physx.log) == []
    assert wrapper.wrench is None
    assert [r["applied"] for r in wrapper.records] == [False, False]


def test_a_control_run_measures_and_applies_nothing(physx):
    coupling = StubCoupling(physx.log, [_answer((0.0, 0.0, 1.0)), _answer((0.0, 0.0, 1.0))])
    wrapper = TwoToolStepCoupler(coupling, KNIFE, apply_wrench=False)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert _forces(physx.log) == []
    assert [r["applied"] for r in wrapper.records] == [False, False]


# -- the plate's pose ----------------------------------------------------------------------


def test_the_plate_pose_is_read_once_per_step_after_the_knife_and_given_to_the_coupling(physx):
    given = [PlatePose([0.1, 0.2, 0.3], 0.5), PlatePose([0.1, 0.2, 0.25], 0.6)]
    poses = list(given)

    def plate_pose_fn():
        physx.log.append(("plate",))
        return poses.pop(0)

    coupling = StubCoupling(physx.log, [_answer(), _answer(advanced=False)], plate=object())
    wrapper = TwoToolStepCoupler(coupling, KNIFE, plate_pose_fn=plate_pose_fn)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert [e[0] for e in physx.log] == [
        "knife", "plate", "coupling", "force", "torque", "knife", "plate", "coupling",
    ]
    assert coupling.calls[0]["plate_pose"] is given[0]
    assert coupling.calls[1]["plate_pose"] is given[1]
    assert wrapper.records[0]["plate_centre"] == [0.1, 0.2, 0.3]
    assert wrapper.records[0]["plate_yaw"] == 0.5


def test_a_plate_needs_its_pose_function_and_a_pose_function_needs_a_plate():
    with pytest.raises(ValueError, match="plate_pose_fn"):
        TwoToolStepCoupler(StubCoupling([], [], plate=object()), KNIFE)
    with pytest.raises(ValueError, match="no plate"):
        TwoToolStepCoupler(StubCoupling([], []), KNIFE, plate_pose_fn=lambda: None)


# -- a pose that is not finite -------------------------------------------------------------------


GOOD_PLATE = PlatePose([0.1, 0.2, 0.3], 0.5)


KNIFE_NAN = (np.array([np.nan, 0.0, 0.0]), IDENT[1])


@pytest.mark.parametrize("tools, knife_bad, plate_bad", [
    (["knife"], KNIFE_NAN, None),
    (["knife"], (np.zeros(3), np.array([np.nan, 0.0, 0.0, 1.0])), None),  # the quaternion alone, position finite
    (["plate"], None, PlatePose([np.inf, 0.2, 0.3], 0.5)),  # the centre
    (["plate"], None, PlatePose([0.1, 0.2, 0.3], np.nan)),  # the yaw
    (["knife", "plate"], KNIFE_NAN, PlatePose([0.1, np.inf, 0.3], 0.5)),  # both at one step
])
def test_a_non_finite_pose_skips_the_step_and_keeps_the_first_one_for_the_runner(physx, tools, knife_bad, plate_bad):
    knife = [IDENT, knife_bad or IDENT, IDENT, IDENT]
    plates = iter([GOOD_PLATE, plate_bad or GOOD_PLATE, GOOD_PLATE, GOOD_PLATE])
    coupling = StubCoupling(physx.log, [_answer((0.0, 0.0, 1.0)), _answer((0.0, 0.0, 3.0)), _answer((0.0, 0.0, 4.0))],
                            plate=object())
    wrapper = TwoToolStepCoupler(coupling, KNIFE, plate_pose_fn=lambda: next(plates))
    wrapper.start()
    physx.poses.extend(knife)
    for _ in range(4):
        physx.physics_step(H)
    assert len(coupling.calls) == 3  # the coupling is not asked on the skipped step
    assert [e[3] for e in _forces(physx.log) if e[0] == "force"] == [(0.0, 0.0, 1.0), (0.0, 0.0, 3.0)]
    assert len(wrapper.records) == 3 and wrapper.physics_steps == 3
    assert [r["physics_step"] for r in wrapper.records] == [1, 2, 3]  # no gap in the numbering
    assert len(wrapper.steps) == 3
    assert set(wrapper.pose_error) == {"tool", "tools", "t", "after_steps"}
    assert wrapper.pose_error["tool"] == tools[0]  # the knife first
    assert wrapper.pose_error["tools"] == tools
    assert wrapper.pose_error["t"] == pytest.approx(2 * H)  # the simulation clock at the skipped step
    assert wrapper.pose_error["after_steps"] == 1  # one step ran before it; the skipped one does not count
    assert isinstance(wrapper.pose_error["t"], float) and isinstance(wrapper.pose_error["after_steps"], int)
    json.dumps(wrapper.pose_error, allow_nan=False)
    assert wrapper.pose_error_steps == 1


def test_the_first_pose_error_is_kept_and_later_ones_only_count(physx):
    knife = [IDENT, KNIFE_NAN, IDENT, IDENT]
    plates = iter([GOOD_PLATE, GOOD_PLATE, PlatePose([np.inf, 0.0, 0.0], 0.5), GOOD_PLATE])
    coupling = StubCoupling(physx.log, [_answer((0.0, 0.0, 1.0)), _answer((0.0, 0.0, 4.0))], plate=object())
    wrapper = TwoToolStepCoupler(coupling, KNIFE, plate_pose_fn=lambda: next(plates))
    wrapper.start()
    physx.poses.extend(knife)
    for _ in range(4):
        physx.physics_step(H)
    # Step 3 has a bad plate too, but the record stays the knife's: the first one, not the last one.
    assert wrapper.pose_error["tool"] == "knife"
    assert wrapper.pose_error["tools"] == ["knife"]
    assert wrapper.pose_error["t"] == pytest.approx(2 * H)
    assert wrapper.pose_error["after_steps"] == 1
    assert wrapper.pose_error_steps == 2
    assert len(coupling.calls) == 2
    # The wrench of step 1 is applied once, before step 2; the skipped steps 2 and 3 leave nothing for step 4.
    assert [e[3] for e in _forces(physx.log) if e[0] == "force"] == [(0.0, 0.0, 1.0)]


def test_a_begin_cut_asked_on_a_skipped_step_waits_for_the_next_step_that_runs(physx):
    coupling = StubCoupling(physx.log, [_answer(), _answer()])
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    wrapper.begin_cut = True
    physx.poses.extend([(np.array([np.nan, 0.0, 0.0]), IDENT[1]), IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    physx.physics_step(H)
    assert [c["begin_cut"] for c in coupling.calls] == [True, None]


def test_a_fresh_coupler_has_no_pose_error(physx):
    wrapper = TwoToolStepCoupler(StubCoupling(physx.log, []), KNIFE)
    assert wrapper.pose_error is None and wrapper.pose_error_steps == 0


# -- begin_cut, draining, the pure readers, blown -----------------------------------------------


def test_a_begin_cut_is_passed_on_the_next_step_only(physx):
    coupling = StubCoupling(physx.log, [_answer(), _answer()])
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    wrapper.begin_cut = True
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert [c["begin_cut"] for c in coupling.calls] == [True, None]
    assert wrapper.begin_cut is None


def test_drain_steps_hands_over_each_step_once_in_order(physx):
    answers = [_answer() for _ in range(3)]
    wrapper = TwoToolStepCoupler(StubCoupling(physx.log, answers), KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT] * 3)
    physx.physics_step(H)
    physx.physics_step(H)
    first = wrapper.drain_steps()
    assert len(first) == 2 and first[0] is answers[0] and first[1] is answers[1]
    assert wrapper.drain_steps() == []
    physx.physics_step(H)
    second = wrapper.drain_steps()
    assert len(second) == 1 and second[0] is answers[2]
    assert wrapper.steps == []


def test_rest_reasons_and_press_reaction_keep_a_rested_step_as_nan_and_not_as_zero():
    steps = [
        _answer(press_force=np.array([0.0, 0.0, 2.5])),
        _answer(advanced=False, press_force=np.full(3, np.nan)),  # rested, with a plate
        _answer(advanced=False),  # rested, without a plate: press_force is None
        _answer(advanced=False, rest_reason="near"),
    ]
    assert rest_reasons(steps) == ["", "not_near", "not_near", "near"]
    z = press_reaction_z(steps)
    assert z[0] == 2.5
    assert np.isnan(z[1]) and np.isnan(z[2]) and np.isnan(z[3])
    assert all(isinstance(v, float) for v in z)


def test_a_blown_coupling_is_read_through_and_its_finite_wrench_is_still_applied(physx):
    coupling = StubCoupling(physx.log, [_answer((0.0, 0.0, 3.0)), _answer(advanced=False)])
    coupling.blown = True
    wrapper = TwoToolStepCoupler(coupling, KNIFE)
    wrapper.start()
    physx.poses.extend([IDENT, IDENT])
    physx.physics_step(H)
    physx.physics_step(H)
    assert wrapper.blown is True
    assert ("force", 7, PATH_ID, (0.0, 0.0, 3.0), (0.0, 0.0, 0.0)) in physx.log
    with pytest.raises(AttributeError):
        wrapper.blown = False


def test_the_default_order_is_ten_so_the_callbacks_run_after_omnigibson_s_own(physx):
    wrapper = TwoToolStepCoupler(StubCoupling(physx.log, []), KNIFE)
    wrapper.start()
    assert [order for _, _, order in physx.subs] == [10, 10]


def test_start_subscribes_the_two_callbacks_at_the_order_given_and_stop_drops_the_wrench(physx):
    wrapper = TwoToolStepCoupler(StubCoupling(physx.log, []), KNIFE, order=12)
    wrapper.start()
    assert [(pre, order) for _, pre, order in physx.subs] == [(True, 12), (False, 12)]
    wrapper.wrench = (np.zeros(3), np.zeros(3), np.zeros(3))
    wrapper.stop()
    assert wrapper.wrench is None


# -- records ----------------------------------------------------------------------------------


def test_a_record_holds_the_poses_and_the_application_and_none_of_the_coupling_s_numbers(physx):
    wrapper = TwoToolStepCoupler(StubCoupling(physx.log, [_answer()]), KNIFE)
    wrapper.start()
    # Distinct position and quaternion, so that a record with the two swapped is not taken for a right one.
    physx.poses.append((np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.6, 0.0, 0.8])))
    physx.physics_step(H)
    rec = wrapper.records[0]
    assert set(rec) == {"t", "physics_step", "pos", "quat", "plate_centre", "plate_yaw", "applied"}
    assert rec["pos"] == [1.0, 2.0, 3.0]
    assert rec["quat"] == [0.0, 0.6, 0.0, 0.8]
    assert rec["t"] == pytest.approx(H)
    assert rec["physics_step"] == 1
    assert rec["plate_centre"] is None and rec["plate_yaw"] is None
    assert rec["applied"] is True


def test_the_records_of_a_plate_are_json_and_number_the_steps_as_the_coupling_does(physx):
    sim = _sim()
    S = _world_frame()
    c = _centre(sim)
    top = _top(sim)
    plate = _plate(c, top + 0.012)
    sim.set_press_plate(plate)
    coupling = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, plate=plate)
    bottoms = np.linspace(top + 0.012, top + 0.002, 8)
    world = [_world_plate((c[0], c[1], z), 0.0, S) for z in bottoms]
    seen = iter(world)
    wrapper = TwoToolStepCoupler(coupling, KNIFE, plate_pose_fn=lambda: next(seen))
    wrapper.start()
    physx.poses.extend([_body(_far_knife(sim), S)] * 8)
    for _ in range(8):
        physx.physics_step(H)
    assert len(wrapper.records) == len(coupling.records) == 8
    assert [r["physics_step"] for r in wrapper.records] == [r["step"] for r in coupling.records] == list(range(1, 9))
    json.dumps(wrapper.records, allow_nan=False)  # no NaN in this module's records
    assert [r["applied"] for r in wrapper.records] == [r["advanced"] for r in coupling.records]
    assert wrapper.records[-1]["plate_centre"] == pytest.approx(world[-1].centre.tolist())
    assert wrapper.records[-1]["plate_yaw"] == pytest.approx(world[-1].yaw)
    assert wrapper.records[-1]["t"] == pytest.approx(8 * H)


# -- the knife coupling, without a plate, and with a cap -----------------------------------------


def _drive(physx, wrapper, poses, begin_at):
    """Runs the wrapper through the knife's poses, one physics step each; returns the wrenches PhysX was given."""
    physx.reset()
    wrapper.start()
    for k, pose in enumerate(poses):
        if k == begin_at:
            wrapper.begin_cut = True
        physx.poses.append(pose)
        physx.physics_step(H)
    wrapper.stop()
    return _forces(physx.log)


def test_without_a_plate_the_wrenches_are_those_of_the_base_class_bit_for_bit(physx):
    S = _world_frame()
    base_sim, two_sim = _sim(), _sim()
    poses = [_body(_knife_path(base_sim, k, n_far=3, n_app=6), S) for k in range(40)]
    base = PhysicsStepCoupler(KnifeCoupling(base_sim, S, auto_cut=False, settle=0.0), KNIFE)
    two = TwoToolStepCoupler(TwoToolCoupling(two_sim, S, auto_cut=False, settle=0.0), KNIFE)
    base_w = _drive(physx, base, poses, begin_at=9)
    two_w = _drive(physx, two, poses, begin_at=9)
    assert two_w == base_w
    assert any(e[0] == "force" and any(v != 0.0 for v in e[3]) for e in two_w), "the knife never met the food"
    assert [r["applied"] for r in two.records] == [r["advanced"] for r in two.coupling.records]
    assert not two.blown


def test_with_a_cap_the_wrenches_are_those_of_capped_coupler_on_the_same_knife_path(physx):
    S = _world_frame()
    f_max, m_max = 1.0e-3, 5.0  # a force cap low enough that the knife is capped on every step it meets the food
    base_sim, two_sim = _sim(), _sim()
    poses = [_body(_knife_path(base_sim, k, n_far=3, n_app=6), S) for k in range(40)]
    Capped = _capped_coupler_class(PhysicsStepCoupler, f_max, m_max)
    base = Capped(KnifeCoupling(base_sim, S, auto_cut=False, settle=0.0), KNIFE)
    two = TwoToolStepCoupler(
        TwoToolCoupling(two_sim, S, auto_cut=False, settle=0.0, f_max=f_max, m_max=m_max), KNIFE)
    base_w = _drive(physx, base, poses, begin_at=9)
    two_w = _drive(physx, two, poses, begin_at=9)
    assert two_w == base_w
    assert two.coupling.wrench_cap_steps > 0, "the cap never changed a wrench: the test says nothing"
