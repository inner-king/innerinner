# SPDX-License-Identifier: Apache-2.0
"""Solver-level tests of the penalty press plate: what ``MPMCuttingSim.advance`` reports (press_force, press_moment,
press_load_centre, press_work) and what its accumulators keep from one advance to the next. CPU, one small block.

The moving-plate tests (work, reset) need the plate's pose read at the END of each partial substep (the endpose fix,
5577ce4); with the middle pose their plate velocity is off on the first and on the last substep.
"""

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.press_plate import PenaltyParams, PressPlateState  # noqa: E402

DX = 4e-3
BLOCK = (0.032, 0.024, 0.016)
CONFIG = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03)
HALF_SPACING = 0.5 * DX / CONFIG.particles_per_axis
PLATE_HALF_U = 3.0e-3
PLATE_HALF_V = 9.4e-3
PHYS = 1.0 / 120.0
V_DOWN = 1.0e-2  # m/s, the moving plate's speed along -z
V_UP = 1.0e-2  # m/s, along +z


def _settled():
    sim = MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")
    sim.advance(0.3)
    return sim


def _top(sim):
    return float(sim.positions()[:, 2].max()) + HALF_SPACING


def _centre(sim):
    return 0.5 * (sim.block_min + sim.block_max)[:2]


def _plate(xy, bottom):
    return PressPlateState(np.array([xy[0], xy[1], bottom]), 0.0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                           footprint="penalty", penalty=PenaltyParams(kappa=0.5, eta=1.0))


class _Line:
    """A straight line at constant velocity ``v``, through ``p_t0`` at the sim time ``t0``, at a constant yaw."""

    def __init__(self, p_t0, v, t0, yaw=0.0):
        self.p_t0, self.v, self.t0 = np.asarray(p_t0, float), np.asarray(v, float), float(t0)
        self.yaw = float(yaw)

    def state(self, t):
        return self.p_t0 + self.v * (t - self.t0), self.yaw


def test_a_partial_advance_reports_the_same_reaction_force_as_a_full_one():
    """The first substep sees the same state either way, so press_force (impulse over span) must not depend on whether
    that substep is full or partial. A partial substep that used the full dt in its impulse would report f_n / f."""
    forces = []
    for frac in (1.0, 0.4):
        sim = _settled()
        top = _top(sim)
        sim.set_press_plate(_plate(_centre(sim), top - 0.001))
        sim.advance(sim.time + frac * sim.dt)
        forces.append(sim.press_force.copy())
    assert forces[0][2] > 0.0  # the material pushes the plate up
    assert forces[1] == pytest.approx(forces[0], rel=1e-5)


def test_the_moment_is_the_reaction_of_the_load_centre_and_the_load_centre_lies_on_the_contact():
    """A plate that overhangs the block's +x edge by 2 mm: the load sits on its inner part, so the load centre is at
    negative u. With every force along z, the reaction moment is (cy F, -cx F, 0), F being the reaction force."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    bmax = float(sim.block_max[0])
    sim.set_press_plate(_plate((bmax - 1.0e-3, c[1]), top - 0.001))
    for _ in range(12):
        sim.advance(sim.time + PHYS)
    force = float(sim.press_force[2])
    cx, cy = sim.press_load_centre
    assert force > 0.0
    assert -3.0e-3 < cx < -0.5e-3
    assert sim.press_moment[0] == pytest.approx(cy * force, rel=1e-4, abs=1e-12)
    assert sim.press_moment[1] == pytest.approx(-cx * force, rel=1e-4, abs=1e-12)
    assert sim.press_moment[2] == pytest.approx(0.0, abs=1e-12)


def test_the_work_is_the_reaction_impulse_dotted_with_the_plate_velocity():
    """A plate descending at a constant speed onto the material: press_work = sum imp . v_plate, which for a straight-line
    plate equals -press_force_z * span * v_z."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    track = _Line((c[0], c[1], top + 0.0005), (0.0, 0.0, -V_DOWN), t0=sim.time)
    centre0, yaw0 = track.state(sim.time)
    sim.set_press_plate(PressPlateState(centre0, yaw0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                                        footprint="penalty", penalty=PenaltyParams(kappa=0.5, eta=1.0)))
    for _ in range(12):  # the plate reaches the material and presses in
        sim.advance(sim.time + PHYS, press_trajectory=track)
    t0 = sim.time
    sim.advance(t0 + PHYS, press_trajectory=track)
    span = sim.time - t0
    assert sim.press_work > 0.0
    assert sim.press_work == pytest.approx(-sim.press_force[2] * span * (-V_DOWN), rel=1e-4)


def test_the_accumulators_of_a_capped_moving_advance_do_not_leak_into_the_next_advance():
    """The first advance has a capped penetration, an off-centre load and work done; the second, with the plate lifted
    clear, must report nothing of them: force, moment, work, load centre, penetration, cap count and contacts all zero."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    bmax = float(sim.block_max[0])
    start = np.array([bmax - 1.0e-3, c[1], top - 0.005])  # 5 mm inside: past delta_max = 2 mm
    track = _Line(start, (0.0, 0.0, V_UP), t0=sim.time)  # rising: the penetration shrinks and the plate does negative work
    centre0, yaw0 = track.state(sim.time)
    sim.set_press_plate(PressPlateState(centre0, yaw0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                                        footprint="penalty", penalty=PenaltyParams(kappa=0.5, eta=1.0)))
    sim.advance(sim.time + PHYS, press_trajectory=track)
    assert sim.press_capped > 0
    assert np.any(sim.press_moment != 0.0)
    assert sim.press_work != 0.0
    # the plate lifted clear of the material: no contact anywhere in the next advance
    sim._press.centre = np.array([bmax - 1.0e-3, c[1], top + 0.02])
    sim.advance(sim.time + PHYS)
    assert sim.press_contacts == 0
    assert np.all(sim.press_force == 0.0)
    assert np.all(sim.press_moment == 0.0)
    assert sim.press_work == 0.0
    assert np.all(sim.press_load_centre == 0.0)
    assert sim.press_penetration == 0.0
    assert sim.press_penetration_wmean == 0.0
    assert sim.press_capped == 0


def _friction_plate(centre, bottom, yaw, mu=0.5):
    return PressPlateState(np.array([centre[0], centre[1], bottom]), yaw, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                           footprint="penalty", penalty=PenaltyParams(kappa=0.5, eta=1.0, mu=mu))


def _press_then_drag(velocity, yaw=0.0, steps=24):
    """Presses the plate 1 mm into the material with no drag, then drags it at a constant world velocity."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    bottom = top - 0.001
    sim.set_press_plate(_friction_plate(c, bottom, yaw))
    for _ in range(24):
        sim.advance(sim.time + PHYS)
    track = _Line((c[0], c[1], bottom), (velocity[0], velocity[1], 0.0), t0=sim.time, yaw=yaw)
    for _ in range(steps):
        sim.advance(sim.time + PHYS, press_trajectory=track)
    return sim


def test_a_plate_dragged_along_y_is_resisted_along_y_and_the_reaction_is_reported_in_y():
    """The y component of the friction reaches the reported force and the sideways reaction, with the same sign and the
    sum of the two at the Coulomb bound: |F_sideways| <= mu F_n."""
    sim = _press_then_drag((0.0, 5.0e-3))
    tan = sim.press_tangential
    assert tan[1] < 0.0  # the material pushes the plate back, against its +y motion
    assert sim.press_force[:2] == pytest.approx(tan, rel=1e-5, abs=1e-12)
    assert float(np.hypot(*tan)) <= 0.5 * sim.press_force[2] * (1.0 + 1e-6) + 1e-15


def test_a_yawed_plate_dragged_diagonally_is_resisted_against_its_world_velocity():
    """The plate is yawed, so its footprint is in its own frame; the drag and the reaction are world x, y."""
    v = np.array([3.0e-3, 4.0e-3])
    sim = _press_then_drag(v, yaw=0.4)
    tan = sim.press_tangential
    assert float(tan @ v) < 0.0  # the reaction opposes the world velocity
    assert sim.press_force[:2] == pytest.approx(tan, rel=1e-5, abs=1e-12)
    assert float(np.hypot(*tan)) <= 0.5 * sim.press_force[2] * (1.0 + 1e-6) + 1e-15


class _FrictionReference:
    """An independent float64 recount of the penalty friction, substep by substep, from the particle state the kernel reads
    just before it (positions, velocities, the plate's centre, yaw and velocity). It keeps its own slip per particle, so it
    gives the per-advance press_slip, press_xi_max, press_clamped and press_tangential that the solver must report. The
    spring constant is written out here as k_t = 0.5 k_n (not imported), so a changed KT_RATIO in the solver shows up."""

    def __init__(self, sim):
        self.sim = sim
        self.xi = np.zeros((sim.n_particles, 2))
        self.orig = sim._press_penalty_step
        self.reset()

    def reset(self):
        self.slip = 0.0
        self.ximax = 0.0
        self.clamped = 0
        self.ft_acc = np.zeros(2)
        self.span = 0.0

    def hook(self, dt):
        self._recount(float(dt))
        self.span += float(dt)
        self.orig(dt)

    def _recount(self, dt):
        sim = self.sim
        plate = sim._press
        pen = plate.penalty
        x = np.asarray(sim.x.numpy(), dtype=float)
        v = np.asarray(sim.v.numpy(), dtype=float)
        m = float(sim.particle_mass)
        s = sim.dx / sim.config.particles_per_axis
        cx, cy, zb = (float(q) for q in plate.centre)
        ang = float(plate.yaw)
        e_u = np.array([np.cos(ang), np.sin(ang)])
        e_v = np.array([-np.sin(ang), np.cos(ang)])
        rel = x[:, :2] - np.array([cx, cy])
        cu = rel @ e_u
        cv = rel @ e_v
        ou = np.clip(np.minimum(cu + 0.5 * s, plate.half_u) - np.maximum(cu - 0.5 * s, -plate.half_u), 0.0, None) / s
        ov = np.clip(np.minimum(cv + 0.5 * s, plate.half_v) - np.maximum(cv - 0.5 * s, -plate.half_v), 0.0, None) / s
        w = ou * ov
        delta_raw = x[:, 2] + 0.5 * s - zb
        contact = (w > 0.0) & (delta_raw > 0.0)
        self.xi[~contact] = 0.0
        if not contact.any():
            return
        dtf = float(sim.dt)
        kn = pen.kappa * m / dtf ** 2
        c = pen.eta * np.sqrt(kn * m)
        kt = 0.5 * kn
        ct = pen.eta * np.sqrt(kt * m)
        delta = np.minimum(delta_raw, pen.delta_max)
        rate = v[:, 2] - float(plate.velocity[2])
        fn = w * (kn * delta + c * np.maximum(rate, 0.0))
        vrel = v[:, :2] - plate.velocity[:2]
        xs = self.xi + vrel * dt
        ft = -kt * xs - ct * vrel
        cap = pen.mu * fn
        ftn = np.hypot(ft[:, 0], ft[:, 1])
        over = contact & (ftn > cap)
        scale = np.ones_like(ftn)
        nz = over & (ftn > 0.0)
        scale[nz] = cap[nz] / ftn[nz]
        ft[over] *= scale[over, None]
        xs[over] = -(ft[over] + ct * vrel[over]) / kt
        self.clamped += int(over.sum())
        self.slip += float(np.sum(np.hypot(vrel[over, 0], vrel[over, 1]) * dt))
        self.ximax = max(self.ximax, float(np.max(np.hypot(xs[contact, 0], xs[contact, 1]))))
        self.xi[contact] = xs[contact]
        self.ft_acc += ft[contact].sum(axis=0) * dt


def test_a_drag_above_the_cap_reports_the_slip_the_largest_slip_and_the_clamped_count_the_particles_give():
    """Over each advance, the solver's press_slip, press_xi_max, press_clamped and press_tangential agree with the
    independent recount from the particle state; the drag is above the cap, so the slip is live."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    bottom = top - 0.001
    sim.set_press_plate(_friction_plate(c, bottom, 0.0))
    ref = _FrictionReference(sim)
    sim._press_penalty_step = ref.hook
    for _ in range(12):
        ref.reset()
        sim.advance(sim.time + PHYS)
        _assert_matches_reference(sim, ref)
    track = _Line((c[0], c[1], bottom), (5.0e-3, 0.0, 0.0), t0=sim.time)
    drag_clamped = 0
    for _ in range(12):
        ref.reset()
        sim.advance(sim.time + PHYS, press_trajectory=track)
        _assert_matches_reference(sim, ref)
        drag_clamped += sim.press_clamped
        if sim.press_clamped > 0:
            assert sim.press_slip > 0.0
        assert sim.press_xi_max > 0.0
    assert drag_clamped > 0  # the drag reached the cap, so the slip was really tested


def test_a_small_drag_below_the_cap_in_one_partial_substep_gives_the_spring_with_k_t_half_k_n():
    """From rest, one partial substep, a drag under the cap: the reaction is sum of (k_t dt + c_t) v_rel with k_t = 0.5 k_n,
    so the solver's press_tangential equals the recount, and a different ratio would not."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    bottom = top - 0.001
    sim.set_press_plate(_friction_plate(c, bottom, 0.0))
    ref = _FrictionReference(sim)
    sim._press_penalty_step = ref.hook
    track = _Line((c[0], c[1], bottom), (1.0e-4, 0.0, 0.0), t0=sim.time)
    ref.reset()
    sim.advance(sim.time + 0.5 * sim.dt, press_trajectory=track)
    assert sim.press_contacts > 0
    assert sim.press_clamped == 0
    assert ref.clamped == 0
    _assert_matches_reference(sim, ref)
    assert sim.press_tangential[0] < 0.0  # the material pushes the plate back, against its +x motion
    assert sim.press_xi_max > 0.0


def _assert_matches_reference(sim, ref):
    assert sim.press_slip == pytest.approx(ref.slip, rel=1e-3, abs=1e-15)
    assert sim.press_xi_max == pytest.approx(ref.ximax, rel=1e-3, abs=1e-15)
    assert sim.press_clamped == ref.clamped
    assert sim.press_tangential == pytest.approx(-ref.ft_acc / ref.span, rel=1e-3, abs=1e-15)
