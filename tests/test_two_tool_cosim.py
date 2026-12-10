# SPDX-License-Identifier: Apache-2.0
"""The two-tool coupling (simfoundry/cutting/two_tool_cosim.py): a knife and a press plate on one MPM food.

All on the CPU, without Isaac Sim.
"""

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting.cosim import KnifeCoupling, matrix_to_quat_xyzw  # noqa: E402
from simfoundry.cutting.knife import KnifePose  # noqa: E402
from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig, SolverWarning  # noqa: E402
from simfoundry.cutting.press_plate import PenaltyParams, PressPlateState  # noqa: E402
from simfoundry.cutting.two_tool_cosim import (  # noqa: E402
    PlatePose, PlateTrajectory, TwoToolCoupling, cap_wrench,
)

ROOT = Path(__file__).resolve().parents[1]
DX = 4e-3
BLOCK = (0.032, 0.024, 0.016)
CONFIG = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03)
H = 1.0 / 120.0  # a physics step
ACROSS = -math.pi / 2.0  # the blade's edge along -y, its normal along +x
PLATE_HALF_U = 3.0e-3
PLATE_HALF_V = 9.4e-3
WAKE = 0.01  # the coupling's wake margin (the default)


# -- helpers ----------------------------------------------------------------------------


def _sim():
    return MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")


def _settled():
    sim = _sim()
    sim.advance(0.3)
    return sim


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


def _far_knife(sim):
    """A knife held well outside the solver's box (beyond the wake margin), at the height of the block's top."""
    Lx = float(sim.domain_size[0])
    c = 0.5 * (sim.block_min + sim.block_max)
    return KnifePose(np.array([Lx + 0.10, c[1], sim.block_max[2] + 0.006]), ACROSS)


def _near_knife(sim):
    """A knife hovering over the block's middle, inside the wake margin: a step with it runs the solver."""
    c = 0.5 * (sim.block_min + sim.block_max)
    return KnifePose(np.array([c[0] + 1.0e-3, c[1], sim.block_max[2] + 0.006]), ACROSS)


def _knife_path(sim, k, n_far=20, n_app=25):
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


def _record_substeps(sim, plate):
    """Wraps sim.substep so that every substep's plate velocity is kept, as the solver sees it."""
    seen = []
    inner = sim.substep

    def substep(dt):
        seen.append((float(dt), plate.velocity.copy()))
        inner(dt)

    sim.substep = substep
    return seen


# -- the no-plate case is the knife coupling ---------------------------------------------


def test_without_a_plate_the_coupling_is_the_knife_coupling_bit_for_bit():
    """The same knife path (far, approach, cut, leave) gives the same wrenches, particles and cut state.

    Checked step by step.
    """
    S = _world_frame()
    direct = _sim()
    coupled = _sim()
    # settle 0 so that the far part of the path idles: the idle steps must agree too
    link = KnifeCoupling(direct, S, auto_cut=False, settle=0.0)
    two = TwoToolCoupling(coupled, S, auto_cut=False, settle=0.0)
    cut_at = 20 + 25  # the first step of the descent begins the cut
    for k in range(cut_at + 40):
        pose = _knife_path(direct, k)
        begin = True if k == cut_at else False
        a = link.step(H, *_body(pose, S), begin_cut=begin)
        b = two.step(H, *_body(pose, S), begin_cut=begin)
        for name in ("advanced", "cut", "substeps"):
            assert getattr(a, name) == getattr(b, name), (k, name)
        for name in ("force", "moment", "point"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), (k, name)
        assert np.array_equal(direct.positions(), coupled.positions()), k
        assert np.array_equal(direct.knife_impulse.numpy(), coupled.knife_impulse.numpy()), k
        assert np.array_equal(direct.knife_moment.numpy(), coupled.knife_moment.numpy()), k
        for c in range(direct.n_cuts):
            assert np.array_equal(direct.crack_front(c), coupled.crack_front(c)), (k, c)
    assert direct.n_cuts == coupled.n_cuts >= 1
    assert two.idle_steps == link.idle_steps > 0
    assert not two.blown


def test_a_plate_argument_must_be_on_the_solver():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) + 0.002)
    with pytest.raises(ValueError, match="set_press_plate"):
        TwoToolCoupling(sim, _world_frame(), plate=plate)


def test_a_tilted_world_frame_is_refused_for_a_plate():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    tilt = np.eye(4)
    a = math.radians(10.0)
    tilt[:3, :3] = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    with pytest.raises(ValueError, match="z axis"):
        TwoToolCoupling(sim, tilt, plate=plate)


def test_a_plate_pose_and_a_plate_go_together():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = _world_frame()
    with_plate = TwoToolCoupling(sim, S, plate=plate)
    with pytest.raises(ValueError, match="plate_pose"):
        with_plate.step(H, *_body(_far_knife(sim), S))
    knife_only = TwoToolCoupling(_sim(), S)
    with pytest.raises(ValueError, match="without a plate"):
        knife_only.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(np.zeros(3), 0.0))


# -- frames and the plate's pose ---------------------------------------------------------


def test_the_plate_centre_and_yaw_map_into_the_solver_frame():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = _world_frame(yaw=math.radians(30.0), shift=(0.4, -0.2, 0.75))
    cp = TwoToolCoupling(sim, S, plate=plate)
    world_centre = np.array([0.45, -0.10, 0.80])
    world_yaw = math.radians(20.0)
    p = cp._solver_plate(PlatePose(world_centre, world_yaw))
    assert np.allclose(p.centre, S[:3, :3] @ world_centre + S[:3, 3], atol=1e-12)
    R = S[:3, :3]
    u = R @ np.array([math.cos(world_yaw), math.sin(world_yaw), 0.0])
    assert math.cos(p.yaw) == pytest.approx(u[0], abs=1e-12)
    assert math.sin(p.yaw) == pytest.approx(u[1], abs=1e-12)


def test_the_plate_yaw_stays_continuous_across_pi():
    """Turning the plate through the branch cut at +-pi moves its yaw by 2 degrees a step, never by a full turn."""
    sim = _settled()
    plate = _plate(np.array([sim.domain_size[0] + 0.1, 0.0]), _top(sim) + 0.002)  # far: the rule does not wake
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    yaws = []
    for k in range(20):
        world_yaw = math.radians(170.0 + 2.0 * k)  # runs past 180 degrees
        cp.step(H, *_body(knife, S), plate_pose=PlatePose(np.array([sim.domain_size[0] + 0.1, 0.0, plate.centre[2]]),
                                                       world_yaw))
        yaws.append(cp.plate_prev.yaw)
    steps = np.diff(yaws)
    assert np.all(np.abs(steps) < math.radians(3.0))
    assert yaws[-1] - yaws[0] == pytest.approx(math.radians(38.0), abs=1e-9)


# -- the rest rule ------------------------------------------------------------------------


def test_a_far_knife_and_a_far_plate_rest_after_settle_and_linger():
    sim = _settled()
    plate = _plate(np.array([sim.domain_size[0] + 0.1, 0.0]), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    for _ in range(10):
        step = cp.step(H, *_body(knife, S), plate_pose=PlatePose(np.array([sim.domain_size[0] + 0.1, 0.0,
                                                                       plate.centre[2]]), 0.0))
        assert not step.advanced
        assert step.rest_reason == "not_near"
        assert not step.near_knife and not step.near_plate


def test_a_pressing_plate_keeps_the_solver_awake_while_the_knife_is_far():
    """The plate's outline is tested against the box, as the blade is: it runs for as long as it stays in the box."""
    sim = _settled()
    c = _centre(sim)
    plate = _plate(c, _top(sim) + 0.010)  # above the material, inside the box: near, but no contact
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    for _ in range(40):
        step = cp.step(H, *_body(knife, S), plate_pose=PlatePose(np.array([c[0], c[1], plate.centre[2]]), 0.0))
        assert step.advanced
        assert step.rest_reason == ""
        assert step.near_plate and not step.near_knife


def test_a_plate_arriving_wakes_the_solver_on_that_step():
    sim = _settled()
    plate = _plate(np.array([sim.domain_size[0] + 0.1, 0.0]), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    Lx = float(sim.domain_size[0])
    # the outline's near edge is at centre - half_u: it reaches the box's margin at centre = Lx + margin + half_u
    xs = [Lx + 0.10] * 5 + [Lx + 0.02, Lx + 0.012, Lx + 0.005]
    woke = []
    for x in xs:
        step = cp.step(H, *_body(knife, S), plate_pose=PlatePose(np.array([x, 0.0, plate.centre[2]]), 0.0))
        woke.append(step.advanced)
    assert woke[:6] == [False] * 6  # Lx + 0.02 is still outside the margin
    assert woke[6] is True  # Lx + 0.012 is the first step within it
    assert all(woke[6:])


def test_the_plate_outline_is_tested_against_the_box_with_the_wake_margin():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    cp = TwoToolCoupling(sim, np.eye(4), plate=plate)
    hi = np.asarray(sim.domain_size, dtype=float)
    # Along x the outline's far edge is at centre + half_u: near as long as that edge is at or past -margin.
    edge = -WAKE - PLATE_HALF_U
    assert cp._near_plate(PlatePose(np.array([edge + 1e-6, 0.5 * hi[1], 0.02]), 0.0))
    assert not cp._near_plate(PlatePose(np.array([edge - 1e-6, 0.5 * hi[1], 0.02]), 0.0))
    # Along z the underside is the lower edge: near while it is at or below the box top plus the margin.
    top = hi[2] + WAKE
    assert cp._near_plate(PlatePose(np.array([0.5 * hi[0], 0.5 * hi[1], top - 1e-6]), 0.0))
    assert not cp._near_plate(PlatePose(np.array([0.5 * hi[0], 0.5 * hi[1], top + 1e-6]), 0.0))


def test_a_begin_cut_runs_a_far_step_and_says_so():
    sim = _settled()
    plate = _plate(np.array([sim.domain_size[0] + 0.1, 0.0]), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    step = cp.step(H, *_body(_far_knife(sim), S), begin_cut=True,
                   plate_pose=PlatePose(np.array([sim.domain_size[0] + 0.1, 0.0, plate.centre[2]]), 0.0))
    assert step.advanced and step.rest_reason == ""
    assert not step.near_knife and not step.near_plate


# -- the plate at rest and in motion ----------------------------------------------------


def test_a_rested_step_has_no_plate_reaction_and_puts_the_plate_at_its_end_pose():
    sim = _settled()
    plate = _plate(np.array([sim.domain_size[0] + 0.1, 0.0]), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    Lx = float(sim.domain_size[0])
    for k in range(5):
        end = PlatePose(np.array([Lx + 0.10 - 1e-3 * (k + 1), 0.0, plate.centre[2]]), 0.02 * (k + 1))
        step = cp.step(H, *_body(knife, S), plate_pose=end)
        assert not step.advanced
        assert np.all(np.isnan(step.press_force)) and np.all(np.isnan(step.press_moment))
        assert np.all(np.isnan(step.press_load_centre))
        assert np.array_equal(step.force, np.zeros(3)) and np.array_equal(step.moment, np.zeros(3))
        assert np.allclose(plate.centre, end.centre, atol=0.0)
        assert plate.yaw == pytest.approx(end.yaw, abs=1e-12)  # through atan2, so not bit-exact
        assert np.array_equal(plate.velocity, np.zeros(3))
    rec = cp.records[-1]
    assert rec["press_force"] is None or all(math.isnan(v) for v in rec["press_force"])


def test_the_plate_reaction_of_a_pressing_plate_is_upward_and_matches_a_hand_value():
    """One full substep with the plate still on the material: the reaction is the penalty force summed by hand.

    The hand value uses the particles' positions before the step, the penalty's overlap and penetration, and the
    stiffness kappa m_p / dt^2 (eta = 0, so there is no damping). It does not read the solver's own press output.
    """
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    bottom = top - 1.0e-3
    kappa = 0.25
    plate = _plate(c, bottom, kappa=kappa, eta=0.0)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    spacing = DX / CONFIG.particles_per_axis
    x = sim.positions().astype(float)
    cu = x[:, 0] - c[0]
    cv = x[:, 1] - c[1]
    ou = np.maximum(0.0, np.minimum(cu + 0.5 * spacing, PLATE_HALF_U) - np.maximum(cu - 0.5 * spacing, -PLATE_HALF_U))
    ov = np.maximum(0.0, np.minimum(cv + 0.5 * spacing, PLATE_HALF_V) - np.maximum(cv - 0.5 * spacing, -PLATE_HALF_V))
    w = ou * ov / (spacing * spacing)
    delta = np.minimum((x[:, 2] + 0.5 * spacing) - bottom, 2.0e-3)
    kn = kappa * sim.particle_mass / (sim.dt * sim.dt)
    hand = float(np.sum(np.where(delta > 0.0, w * kn * delta, 0.0)))
    assert hand > 0.0
    dt = sim.dt  # one full substep: the solver's span is the same substep
    step = cp.step(dt, *_body(_far_knife(sim), S), plate_pose=PlatePose(np.array([c[0], c[1], bottom]), 0.0))
    assert step.advanced
    assert step.press_force[2] > 0.0
    assert abs(step.press_force[0]) < 1e-9 and abs(step.press_force[1]) < 1e-9
    assert step.press_force[2] == pytest.approx(hand, rel=1e-4)


def test_the_plate_velocity_is_the_straight_line_velocity_in_every_substep_of_the_step_that_wakes():
    """A plate moving at a constant speed, far from the box, then in: every substep's velocity is the line's.

    The last substep of the step is partial (its length is 0.37 of a full one), the case where a query at the middle
    of a substep is wrong. The solver asks for the plate at the end of each substep (mpm.advance, codelead/t2-mpm).
    """
    sim = _settled()
    v = np.array([-0.1, 0.0, 0.0])
    Lx = float(sim.domain_size[0])
    z = _top(sim) + 0.02
    start = np.array([Lx + 0.030, 0.5 * float(sim.domain_size[1]), z])
    plate = _plate(start, z)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    dt = (40 + 0.37) * sim.dt  # 40 full substeps and a partial one of 0.37 of a substep
    seen = _record_substeps(sim, plate)
    woke_at = None
    rested = 0
    for k in range(60):
        centre = start + v * dt * k
        n_before = len(seen)
        step = cp.step(dt, *_body(knife, S), plate_pose=PlatePose(centre, 0.0))
        if not step.advanced:
            rested += 1
            continue
        if woke_at is None:
            woke_at = k
        for sub_dt, vel in seen[n_before:]:
            assert np.allclose(vel, v, rtol=1e-9, atol=1e-12), (k, sub_dt, vel)
        if k >= woke_at + 4:
            break
    assert rested >= 20  # the plate moved at least 20 mm while the solver rested
    assert woke_at is not None and woke_at >= 20


# -- the trajectory ---------------------------------------------------------------------


def test_the_plate_trajectory_is_linear_and_held_at_its_ends():
    start = PlatePose(np.array([0.0, 0.0, 0.1]), 0.0)
    end = PlatePose(np.array([0.2, -0.1, 0.1]), 0.5)
    tr = PlateTrajectory.linear(1.0, 1.5, start, end)
    c, yaw = tr.state(1.25)
    assert np.allclose(c, [0.1, -0.05, 0.1]) and yaw == pytest.approx(0.25)
    assert np.allclose(tr.state(0.5)[0], start.centre) and tr.state(0.5)[1] == 0.0
    assert np.allclose(tr.state(2.0)[0], end.centre) and tr.state(2.0)[1] == pytest.approx(0.5)


def test_the_plate_trajectory_takes_the_short_way_round_the_yaw():
    start = PlatePose(np.zeros(3), math.radians(170.0))
    end = PlatePose(np.zeros(3), math.radians(-170.0))
    tr = PlateTrajectory.linear(0.0, 1.0, start, end)
    assert tr.end_yaw == pytest.approx(math.radians(190.0))
    assert tr.state(1.0)[1] == pytest.approx(math.radians(190.0))


def test_a_plate_trajectory_needs_a_step():
    with pytest.raises(ValueError):
        PlateTrajectory.linear(1.0, 1.0, PlatePose(np.zeros(3), 0.0), PlatePose(np.zeros(3), 0.0))


# -- the wrench cap ----------------------------------------------------------------------


def _capped_coupler_from_policy_script(f_max, m_max):
    """``capped_coupler`` from scripts/cutting/tofu_policy_episodes.py, taken from its source.

    The module itself needs Isaac, so only that function is run.
    """
    tree = ast.parse((ROOT / "scripts/cutting/tofu_policy_episodes.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "capped_coupler")
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "capped_coupler", "exec"), ns)

    class Base:
        def __init__(self, wrench):
            self.wrench = wrench

        def _post_step(self, dt):
            pass

    return ns["capped_coupler"](Base, f_max, m_max), Base


@pytest.mark.parametrize("force, moment", [
    ((3.0, 0.0, 4.0), (0.1, 0.0, 0.0)),  # under both caps: unchanged
    ((30.0, 40.0, 0.0), (0.1, 0.0, 0.0)),  # the force over: |F| = 50 exactly at the cap, unchanged
    ((60.0, 0.0, 0.0), (0.1, 0.0, 0.0)),  # the force over, not ten times
    ((0.0, 0.0, 0.0), (0.0, 0.0, 6.0)),  # the moment over alone: not blown
    ((70.0, 0.0, 0.0), (0.0, 0.0, 9.0)),  # both over
    ((600.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # ten times the force cap: blown
])
def test_the_cap_gives_what_capped_coupler_gives_on_the_same_input(force, moment):
    f_max, m_max = 50.0, 5.0
    fa, ma, flags = cap_wrench(force, moment, f_max, m_max)
    Capped, Base = _capped_coupler_from_policy_script(f_max, m_max)
    obj = Capped(None)
    obj.wrench = (np.array(force, float), np.zeros(3), np.array(moment, float))
    obj._post_step(H)
    applied_f, _, applied_m = obj.wrench
    assert np.array_equal(fa, applied_f)
    assert np.array_equal(ma, applied_m)
    assert flags["over_10x"] == bool(obj.blown)


def test_the_cap_keeps_the_measured_and_the_applied_values_apart_and_says_what_it_did():
    fa, ma, flags = cap_wrench((60.0, 0.0, 0.0), (0.0, 0.0, 10.0), 50.0, 5.0)
    assert np.allclose(fa, [50.0, 0.0, 0.0]) and np.allclose(ma, [0.0, 0.0, 5.0])
    assert flags == dict(capped=True, nonfinite=False, over_10x=False)
    fa, ma, flags = cap_wrench((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 50.0, 5.0)
    assert np.array_equal(fa, [1.0, 0.0, 0.0]) and flags["capped"] is False


@pytest.mark.parametrize("force, moment, point", [
    ((np.nan, 0.0, 0.0), (0.0, 0.0, 0.0), None),
    ((1.0, 0.0, 0.0), (np.inf, 0.0, 0.0), None),
    ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (np.nan, 0.0, 0.0)),
])
def test_a_non_finite_wrench_is_not_applied(force, moment, point):
    fa, ma, flags = cap_wrench(force, moment, 50.0, 5.0, point)
    assert fa is None and ma is None
    assert flags["nonfinite"] is True


def test_the_cap_is_counted_once_per_step_the_knife_is_capped_and_the_record_keeps_both_wrenches():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) + 0.010)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate, f_max=1e-3)
    real = sim.advance

    def hard(t, traj=None, press_trajectory=None):
        real(t, traj, press_trajectory=press_trajectory)  # the solver runs; its knife answer is replaced
        return np.array([0.5, 0.0, 0.0]), np.zeros(3)

    sim.advance = hard
    c = _centre(sim)
    for _ in range(3):
        cp.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(np.array([c[0], c[1], plate.centre[2]]), 0.0))
    assert cp.wrench_cap_steps == 3
    rec = cp.records[-1]
    assert rec["capped"] is True
    assert rec["force"] == pytest.approx([0.5, 0.0, 0.0])
    assert rec["force_applied"] == pytest.approx([1e-3, 0.0, 0.0])


# -- blow-up ----------------------------------------------------------------------------


def test_a_non_finite_knife_force_blows_the_coupling_and_it_stays_blown():
    sim = _settled()
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0)
    real = sim.advance

    def nan_force(t, traj=None, press_trajectory=None):
        real(t, traj, press_trajectory=press_trajectory)
        return np.array([np.nan, 0.0, 0.0]), np.zeros(3)

    sim.advance = nan_force
    knife = _near_knife(sim)
    cp.step(H, *_body(knife, S))
    assert cp.blown and cp.blown_reasons == ["nonfinite_wrench"]
    assert cp.blown_first["reason"] == "nonfinite_wrench" and cp.blown_first["step"] == cp.steps == 1
    assert cp.records[-1]["force_applied"] is None
    sim.advance = real
    cp.step(H, *_body(knife, S))  # a clean step later
    assert cp.blown and cp.blown_reasons == ["nonfinite_wrench"]
    assert cp.blown_first["step"] == 1


def test_a_force_over_ten_times_the_cap_blows_the_coupling_with_its_own_reason():
    sim = _settled()
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0)
    real = sim.advance

    def huge(t, traj=None, press_trajectory=None):
        real(t, traj, press_trajectory=press_trajectory)
        return np.array([600.0, 0.0, 0.0]), np.zeros(3)

    sim.advance = huge
    cp.step(H, *_body(_near_knife(sim), S))
    assert cp.blown_reasons == ["force_over_10x_cap"]
    assert cp.records[-1]["force_applied"] == pytest.approx([50.0, 0.0, 0.0])


def test_a_particle_in_the_wall_band_blows_the_coupling_once_and_for_good():
    sim = _settled()
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0)
    knife = _near_knife(sim)
    pts = sim.x.numpy().astype(np.float32).copy()
    pts[0] = [4.4 * DX, 0.5 * float(sim.domain_size[1]), float(sim.block_min[2]) + 0.005]
    sim.x = wp.array(pts, dtype=wp.vec3, device="cpu")
    with pytest.warns(SolverWarning, match="wall band"):
        cp.step(H, *_body(knife, S))
    assert cp.blown and cp.blown_reasons == ["wall_band"]
    first = dict(cp.blown_first)
    cp.step(H, *_body(knife, S))
    assert cp.blown_first == first
    assert cp.blown_reasons == ["wall_band"]


def test_a_non_finite_particle_is_found_by_check_particles_and_blows_the_coupling():
    sim = _settled()
    cp = TwoToolCoupling(sim, np.eye(4), auto_cut=False)
    assert cp.check_particles() is True and not cp.blown
    pts = sim.x.numpy().astype(np.float32).copy()
    pts[3, 0] = np.nan
    sim.x = wp.array(pts, dtype=wp.vec3, device="cpu")
    assert cp.check_particles() is False
    assert cp.blown and cp.blown_reasons == ["nonfinite_particles"]
    assert cp.blown_first["step"] == cp.steps == 0


def test_a_non_finite_plate_reaction_blows_the_coupling():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) - 0.001)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    real = sim.advance

    def bad_plate(t, traj=None, press_trajectory=None):
        out = real(t, traj, press_trajectory=press_trajectory)
        sim.press_force = np.array([np.nan, 0.0, 0.0])
        return out

    sim.advance = bad_plate
    c = _centre(sim)
    cp.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(np.array([c[0], c[1], plate.centre[2]]), 0.0))
    assert cp.blown_reasons == ["nonfinite_plate"]


# -- records ----------------------------------------------------------------------------


def test_the_records_hold_every_field_and_dump_to_json():
    sim = _settled()
    plate = _plate(_centre(sim), _top(sim) - 0.001)
    sim.set_press_plate(plate)
    S = _world_frame()
    cp = TwoToolCoupling(sim, S, plate=plate, auto_cut=False, settle=0.0, linger=0.0)
    for _ in range(3):
        cp.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(np.array([0.0, 0.0, 0.1]), 0.0))
    cp.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(np.array([0.0, 0.0, 0.1]), 0.0))
    keys = {
        "step", "solver_t", "advanced", "rest_reason", "near_knife", "near_plate", "cut", "wall_s", "substeps",
        "force", "moment", "force_applied", "moment_applied", "capped", "plate_centre", "plate_yaw",
        "press_force", "press_moment", "press_load_centre", "press_penetration", "press_penetration_wmean",
        "press_capped", "press_contacts", "press_work", "press_area",
        "press_tangential", "press_clamped", "press_xi_max", "press_slip",
    }
    for rec in cp.records:
        assert set(rec) == keys
        json.dumps(rec)  # NaN is allowed; anything else that is not JSON would raise
    assert len(cp.records) == 4
    assert [r["step"] for r in cp.records] == [1, 2, 3, 4]
    # the optional friction fields are read with getattr: absent in this solver, so recorded as None
    assert all(r["press_tangential"] is None and r["press_slip"] is None for r in cp.records)


def test_a_record_of_a_knife_without_a_plate_has_no_plate_fields():
    sim = _settled()
    cp = TwoToolCoupling(sim, np.eye(4), auto_cut=False)
    cp.step(H, *_body(_far_knife(sim), np.eye(4)))
    rec = cp.records[-1]
    assert rec["press_force"] is None and rec["plate_centre"] is None and rec["near_plate"] is False
    json.dumps(rec)


def test_a_pressing_plate_gives_an_upward_reaction_in_the_records_over_a_short_episode():
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    plate = _plate(c, top + 0.001)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    speed = 0.556e-3 / 0.1  # the penalty tests' approach speed
    for k in range(36):
        z = max(top - 0.001, top + 0.001 - speed * k * H)
        cp.step(H, *_body(knife, S), plate_pose=PlatePose(np.array([c[0], c[1], z]), 0.0))
    pressed = [r for r in cp.records if r["press_force"] is not None and r["press_force"][2] > 0.0]
    assert pressed, "the plate never pushed on the material"
    assert all(r["rest_reason"] == "" for r in cp.records)
    assert not cp.blown
    assert all(r["press_capped"] == 0 for r in cp.records)


def test_a_far_plate_does_not_change_the_knife_result():
    """A plate that is never near leaves the knife's solver run the same as the knife coupling's (bit for bit)."""
    S = _world_frame()
    direct = _sim()
    coupled = _sim()
    far_plate = _plate(np.array([0.0, 0.0]), float(coupled.domain_size[2]) + 0.5)  # high above, outside the box
    coupled.set_press_plate(far_plate)
    link = KnifeCoupling(direct, S, auto_cut=False, settle=0.0)
    two = TwoToolCoupling(coupled, S, auto_cut=False, settle=0.0, plate=far_plate)
    cut_at = 20 + 25
    far_pose = PlatePose(np.array([0.0, 0.0, 0.5]), 0.0)
    for k in range(cut_at + 30):
        pose = _knife_path(direct, k)
        begin = True if k == cut_at else False
        a = link.step(H, *_body(pose, S), begin_cut=begin)
        b = two.step(H, *_body(pose, S), begin_cut=begin, plate_pose=far_pose)
        assert np.array_equal(a.force, b.force), k
        assert np.array_equal(a.moment, b.moment), k
        assert np.array_equal(direct.positions(), coupled.positions()), k
    assert direct.n_cuts == coupled.n_cuts >= 1


# -- the survivors of the mutation review (coordinator's list, 2026-11-15) -------------------------


def test_the_plate_path_runs_for_the_linger_after_the_plate_leaves_and_then_rests():
    """linger keeps the solver awake for linger seconds after the last near step; a plate that left rests after that."""
    sim = _settled()
    c = _centre(sim)
    plate = _plate(c, _top(sim) + 0.010)
    sim.set_press_plate(plate)
    S = np.eye(4)
    linger = 0.1
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=linger, plate=plate)
    knife = _far_knife(sim)
    near = PlatePose(np.array([c[0], c[1], plate.centre[2]]), 0.0)
    far = PlatePose(np.array([float(sim.domain_size[0]) + 0.1, 0.0, plate.centre[2]]), 0.0)
    for _ in range(3):
        assert cp.step(H, *_body(knife, S), plate_pose=near).advanced
    after = [cp.step(H, *_body(knife, S), plate_pose=far) for _ in range(30)]
    ran = 0
    while ran < len(after) and after[ran].advanced:
        ran += 1
    assert abs(ran - linger / H) <= 1.0  # about 12 steps of linger, not zero and not 30
    assert all(not s.advanced and s.rest_reason == "not_near" for s in after[ran:])


def test_the_knife_record_says_near_when_the_start_is_near_and_the_end_is_far():
    sim = _settled()
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0)
    cp.step(H, *_body(_near_knife(sim), S))
    step = cp.step(H, *_body(_far_knife(sim), S))  # the start pose is near, the end is far
    assert step.advanced
    assert step.near_knife is True and step.near_plate is False
    assert cp.records[-1]["near_knife"] is True


def test_a_rested_step_leaves_the_plate_with_zero_velocity_whatever_it_had_before():
    sim = _settled()
    Lx = float(sim.domain_size[0])
    plate = _plate(np.array([Lx + 0.1, 0.0]), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    plate.velocity = np.array([0.5, 0.0, 0.0])  # left by an earlier, moving step
    step = cp.step(H, *_body(_far_knife(sim), S),
                   plate_pose=PlatePose(np.array([Lx + 0.1, 0.0, plate.centre[2]]), 0.0))
    assert not step.advanced
    assert np.array_equal(plate.velocity, np.zeros(3))


def test_the_first_step_puts_the_plate_at_its_first_pose_so_that_no_substep_jumps():
    """The plate is built somewhere else; the first step starts it at its first pose.

    So every substep has zero velocity.
    """
    sim = _settled()
    c = _centre(sim)
    top = _top(sim)
    S = np.eye(4)
    first = PlatePose(np.array([c[0], c[1], top + 0.010]), 0.0)
    plate = _plate(np.array([c[0] + 0.05, c[1]]), top + 0.060)
    sim.set_press_plate(plate)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    seen = _record_substeps(sim, plate)
    step = cp.step(H, *_body(_far_knife(sim), S), plate_pose=first)
    assert step.advanced and len(seen) >= 1
    for sub_dt, vel in seen:
        assert np.allclose(vel, 0.0, atol=1e-12), (sub_dt, vel)
    assert np.allclose(plate.centre, first.centre, atol=1e-12)


def test_a_runtime_error_puts_the_plate_back_at_its_start_and_the_second_call_gets_the_same_end():
    sim = _settled()
    c = _centre(sim)
    top = _top(sim)
    S = np.eye(4)
    p0 = PlatePose(np.array([c[0], c[1], top + 0.010]), 0.0)
    p1 = PlatePose(np.array([c[0] + 0.002, c[1], top + 0.010]), 0.1)
    plate = _plate(c, top + 0.010)
    sim.set_press_plate(plate)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    cp.step(H, *_body(knife, S), plate_pose=p0)  # the plate's last pose is p0
    real = sim.advance
    calls = []

    def flaky(t, traj=None, press_trajectory=None):
        calls.append(dict(entry_centre=plate.centre.copy(), entry_yaw=float(plate.yaw),
                          end=press_trajectory.state(t)))
        if len(calls) == 1:
            plate.centre = plate.centre + np.array([0.0, 0.0, 0.004])  # the failed call has moved the plate
            raise RuntimeError("too many pieces")
        return real(t, traj, press_trajectory=press_trajectory)

    sim.advance = flaky
    try:
        step = cp.step(H, *_body(knife, S), plate_pose=p1)
    finally:
        sim.advance = real
    assert len(calls) == 2
    assert np.allclose(calls[1]["entry_centre"], p0.centre, atol=1e-12)  # put back at its start
    assert calls[1]["entry_yaw"] == pytest.approx(p0.yaw, abs=1e-12)
    assert np.allclose(calls[1]["end"][0], p1.centre, atol=1e-12)  # the same end pose
    assert calls[1]["end"][1] == pytest.approx(p1.yaw, abs=1e-12)
    assert step.advanced
    assert any("too many pieces" in str(e.get("error", "")) for e in cp.log)


def test_the_idle_steps_count_the_rested_steps_of_the_plate_path():
    sim = _settled()
    Lx = float(sim.domain_size[0])
    plate = _plate(np.array([Lx + 0.1, 0.0]), _top(sim) + 0.002)
    sim.set_press_plate(plate)
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    knife = _far_knife(sim)
    far = PlatePose(np.array([Lx + 0.1, 0.0, plate.centre[2]]), 0.0)
    for _ in range(7):
        assert not cp.step(H, *_body(knife, S), plate_pose=far).advanced
    assert cp.idle_steps == 7
    c = _centre(sim)
    near = PlatePose(np.array([c[0], c[1], plate.centre[2]]), 0.0)
    assert cp.step(H, *_body(knife, S), plate_pose=near).advanced
    assert cp.idle_steps == 7


def test_the_plate_reaction_is_turned_into_the_world_frame_like_the_knife_force():
    """The solver's reaction is in its frame; the step and the record are in the world's, as the knife's are."""
    sim = _settled()
    c = _centre(sim)
    top = _top(sim)
    solver_centre = np.array([c[0] + 0.002, c[1], top - 0.001])  # off centre, so the reaction has a moment
    plate = _plate(solver_centre[:2], solver_centre[2])
    sim.set_press_plate(plate)
    S = _world_frame()
    W = np.linalg.inv(S)
    world_centre = W[:3, :3] @ solver_centre + W[:3, 3]
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    step = cp.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(world_centre, 0.0))
    assert step.advanced
    R = S[:3, :3]
    solver_moment = sim.press_moment.copy()
    assert np.linalg.norm(solver_moment) > 1e-9  # the check below must be able to fail
    assert np.allclose(step.press_moment, R.T @ solver_moment, rtol=1e-9, atol=1e-15)
    assert np.allclose(step.press_force, R.T @ sim.press_force, rtol=1e-9, atol=1e-15)
    assert np.allclose(cp.records[-1]["press_moment"], R.T @ solver_moment, rtol=1e-9, atol=1e-15)


def test_the_blown_reasons_keep_their_order_and_the_first_blow_stays_the_first():
    sim = _settled()
    S = np.eye(4)
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0)
    real = sim.advance
    knife = _near_knife(sim)

    def with_force(force):
        def advance(t, traj=None, press_trajectory=None):
            real(t, traj, press_trajectory=press_trajectory)
            return np.asarray(force, float), np.zeros(3)
        return advance

    sim.advance = with_force([np.nan, 0.0, 0.0])
    cp.step(H, *_body(knife, S))
    first = dict(cp.blown_first)
    sim.advance = with_force([600.0, 0.0, 0.0])
    cp.step(H, *_body(knife, S))
    sim.advance = real
    x = sim.x.numpy().astype(np.float32).copy()
    x[0] = [4.4 * DX, 0.5 * float(sim.domain_size[1]), float(sim.block_min[2]) + 0.005]
    sim.x = wp.array(x, dtype=wp.vec3, device="cpu")
    with pytest.warns(SolverWarning, match="wall band"):
        cp.step(H, *_body(knife, S))
    assert cp.blown_reasons == ["nonfinite_wrench", "force_over_10x_cap", "wall_band"]
    assert cp.blown_first == first
    assert cp.blown_first["reason"] == "nonfinite_wrench" and cp.blown_first["step"] == 1


def test_a_sideways_part_of_the_plate_force_is_turned_into_the_world_frame():
    """Friction would put x and y parts in the reaction; the step and the record must turn them into the world frame.

    The solver's own force is replaced after an ordinary advance by a known vector with x and y parts, so the test does
    not depend on whether the plate has friction yet.
    """
    sim = _settled()
    c = _centre(sim)
    top = _top(sim)
    solver_centre = np.array([c[0], c[1], top + 0.001])
    plate = _plate(solver_centre[:2], solver_centre[2])
    sim.set_press_plate(plate)
    S = _world_frame(yaw=math.radians(30.0), shift=(0.4, -0.2, 0.75))
    W = np.linalg.inv(S)
    world_centre = W[:3, :3] @ solver_centre + W[:3, 3]
    cp = TwoToolCoupling(sim, S, auto_cut=False, settle=0.0, linger=0.0, plate=plate)
    real = sim.advance
    known = np.array([0.3, -0.2, 0.5])  # solver frame, with a sideways part

    def sideways(t, traj=None, press_trajectory=None):
        out = real(t, traj, press_trajectory=press_trajectory)
        sim.press_force = known.copy()
        return out

    sim.advance = sideways
    try:
        step = cp.step(H, *_body(_far_knife(sim), S), plate_pose=PlatePose(world_centre, 0.0))
    finally:
        sim.advance = real
    assert step.advanced
    R = S[:3, :3]
    expected = R.T @ known
    assert not np.allclose(expected, known)  # the check below must be able to fail
    assert np.allclose(step.press_force, expected, rtol=1e-12, atol=1e-15)
    assert np.allclose(cp.records[-1]["press_force"], expected, rtol=1e-12, atol=1e-15)
