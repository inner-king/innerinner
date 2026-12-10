# SPDX-License-Identifier: Apache-2.0
"""Tests of the Cundall-Strack friction of the penalty press plate (design 0.3 section 4, 2026-11-15: friction items, the
1-DOF check of k_t : k_n = 0.5, and the brief's items). CPU, small synthetic scenes. The F1-F3 pre-test is a separate run.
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


def _settled():
    sim = MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")
    sim.advance(0.3)
    return sim


def _top(sim):
    return float(sim.positions()[:, 2].max()) + HALF_SPACING


def _centre(sim):
    return 0.5 * (sim.block_min + sim.block_max)[:2]


def _plate(xy, bottom, mu):
    return PressPlateState(np.array([xy[0], xy[1], bottom]), 0.0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                           footprint="penalty", penalty=PenaltyParams(kappa=0.5, eta=1.0, mu=mu))


class _Drag:
    """The plate's underside is held at ``bottom``; its centre moves along x at ``speed`` after ``t0``."""

    def __init__(self, xy, bottom, speed, t0):
        self.xy, self.bottom, self.speed, self.t0 = np.asarray(xy, float), bottom, speed, t0

    def state(self, t):
        x = self.xy[0] + self.speed * max(0.0, t - self.t0)
        return np.array([x, self.xy[1], self.bottom]), 0.0


def test_with_mu_zero_the_tangential_state_stays_zero():
    sim = _settled()
    top = _top(sim)
    sim.set_press_plate(_plate(_centre(sim), top - 0.001, mu=0.0))
    for _ in range(24):
        sim.advance(sim.time + PHYS)
    assert np.all(sim.press_tangential == 0.0)
    assert sim.press_clamped == 0
    assert sim.press_xi_max == 0.0


def test_a_dragged_plate_is_resisted_and_the_friction_is_capped_at_mu_times_the_normal():
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    sim.set_press_plate(_plate(c, top - 0.001, mu=0.5))
    for _ in range(24):
        sim.advance(sim.time + PHYS)  # the plate is pressed, the material is at rest
    track = _Drag(c, top - 0.001, speed=5.0e-3, t0=sim.time)  # 5 mm/s along +x: faster than the stick
    for _ in range(24):
        sim.advance(sim.time + PHYS, press_trajectory=track)
        span = PHYS
        tangential = np.hypot(*sim.press_tangential)
        assert tangential * span <= 0.5 * sim.press_load[2] * (1.0 + 1e-6) + 1e-15
    assert sim.press_tangential[0] < 0.0  # the material pushes the plate back, against the drag
    assert sim.press_clamped > 0  # the particles slid at the friction limit


def test_the_grid_gains_the_tangential_impulse_too():
    """The momentum the grid gains from the penalty (normal and sideways) equals the reported impulse, in float32 grids."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    sim.set_press_plate(_plate(c, top - 0.001, mu=0.5))
    track = _Drag(c, top - 0.001, speed=5.0e-3, t0=0.0)
    gained = np.zeros(3)
    original = sim._press_penalty_step

    def recording(dt):
        before = sim.grid_v.numpy().astype(float).copy()
        original(dt)
        gained[:] += (sim.grid_v.numpy().astype(float) - before).reshape(-1, 3).sum(axis=0)

    sim._press_penalty_step = recording
    sim.advance(sim.time + 0.1, press_trajectory=track)
    reported = sim._press_impulse.numpy()[0].astype(float)
    assert np.any(gained[:2] != 0.0)
    assert np.allclose(reported, gained, rtol=1.0e-5, atol=1.0e-12)


def test_the_slip_is_forgotten_once_the_particle_leaves_the_contact():
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    sim.set_press_plate(_plate(c, top - 0.001, mu=0.5))
    track = _Drag(c, top - 0.001, speed=5.0e-3, t0=0.0)
    for _ in range(12):
        sim.advance(sim.time + PHYS, press_trajectory=track)
    assert np.abs(sim._press_xi.numpy()).max() > 0.0
    sim.set_press_plate(_plate(c, top + 0.02, mu=0.5))  # the plate lifted clear: no contact anywhere
    sim.advance(sim.time + PHYS)
    assert np.all(sim._press_xi.numpy() == 0.0)


def test_a_negative_friction_coefficient_is_refused():
    with pytest.raises(ValueError, match="mu"):
        PenaltyParams(kappa=0.5, eta=1.0, mu=-0.1)
