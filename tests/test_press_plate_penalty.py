# SPDX-License-Identifier: Apache-2.0
"""Tests of the particle-level penalty contact of the press plate (footprint "penalty"; design 0.3 section 4, approved
2026-11-15 01:08:49). CPU only, small synthetic scenes. The A2 band is not used here; these are the brief's test items.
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
SPEED = 0.556e-3 / 0.1


class _Approach:
    def __init__(self, xy, z0, z1):
        self.xy, self.z0, self.z1 = xy, z0, z1

    def state(self, t):
        return np.array([self.xy[0], self.xy[1], max(self.z1, self.z0 - SPEED * max(0.0, t - 0.3))]), 0.0


def _settled():
    sim = MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")
    sim.advance(0.3)
    return sim


def _top(sim):
    return float(sim.positions()[:, 2].max()) + HALF_SPACING


def _centre(sim):
    return 0.5 * (sim.block_min + sim.block_max)[:2]


def _penalty(xy, bottom, kappa=0.25, eta=0.5):
    return PressPlateState(np.array([xy[0], xy[1], bottom]), 0.0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0,
                           footprint="penalty", penalty=PenaltyParams(kappa=kappa, eta=eta))


def test_the_penalty_rule_refuses_a_friction_it_does_not_have():
    with pytest.raises(ValueError, match="no friction"):
        PressPlateState(np.array([0.0, 0.0, 0.02]), 0.0, PLATE_HALF_U, PLATE_HALF_V, friction=0.5,
                        footprint="penalty", penalty=PenaltyParams(kappa=0.25, eta=0.5))


def test_the_weighted_mean_penetration_is_reported_when_pressed():
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    sim.set_press_plate(_penalty(c, top - 0.001))
    for _ in range(12):
        sim.advance(sim.time + PHYS)
    assert 0.0 < sim.press_penetration_wmean <= sim.press_penetration


def test_the_penalty_rule_needs_its_parameters():
    with pytest.raises(ValueError, match="PenaltyParams"):
        PressPlateState(np.zeros(3), 0.0, PLATE_HALF_U, PLATE_HALF_V, friction=0.0, footprint="penalty")
    with pytest.raises(ValueError):
        PenaltyParams(kappa=0.0, eta=0.5)


def test_a_penalty_plate_above_the_material_pushes_nothing():
    sim = _settled()
    sim.set_press_plate(_penalty(_centre(sim), _top(sim) + 0.015))
    sim.advance(sim.time + 0.2)
    assert np.all(sim.press_force == 0.0)
    assert sim.press_contacts == 0


def test_a_penalty_plate_held_above_the_top_face_is_still_zero():
    sim = _settled()
    sim.set_press_plate(_penalty(_centre(sim), _top(sim) + 0.001))
    forces = []
    for _ in range(24):
        sim.advance(sim.time + PHYS)
        forces.append(sim.press_force[2])
    assert max(abs(f) for f in forces) == 0.0


def test_pressing_down_gives_an_upward_reaction_and_pushes_the_material_down():
    sim = _settled()
    top = _top(sim)
    z_before = sim.positions()[:, 2].copy()
    c = _centre(sim)
    sim.set_press_plate(_penalty(c, top + 0.001))
    track = _Approach(c, top + 0.001, top - 0.001)
    for _ in range(84):
        sim.advance(sim.time + PHYS, press_trajectory=track)
    for _ in range(24):
        sim.advance(sim.time + PHYS, press_trajectory=track)
    assert sim.press_force[2] > 0.0  # the material pushes the plate up
    assert sim.press_penetration > 0.0
    z_after = sim.positions()[:, 2]
    inside = (np.abs(sim.positions()[:, 0] - c[0]) <= PLATE_HALF_U) & (np.abs(sim.positions()[:, 1] - c[1]) <= PLATE_HALF_V)
    assert float(np.mean(z_after[inside] - z_before[inside])) < 0.0  # the footprint's material is pushed down


def test_the_grid_gains_exactly_the_penalty_impulse():
    """The momentum the penalty adds to the grid (sum over the nodes of the change) equals the reported impulse sum f_p dt."""
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    sim.set_press_plate(_penalty(c, top - 0.001))
    gained = np.zeros(3)
    original = sim._press_penalty_step

    def recording(dt):
        before = sim.grid_v.numpy().astype(float).copy()
        original(dt)
        gained[:] += (sim.grid_v.numpy().astype(float) - before).reshape(-1, 3).sum(axis=0)

    sim._press_penalty_step = recording
    sim.advance(sim.time + 0.05)
    reported = sim._press_impulse.numpy()[0].astype(float)
    assert np.any(gained != 0.0)
    assert np.allclose(reported, gained, rtol=1.0e-5, atol=1.0e-12)


def test_the_penalty_area_is_the_footprint_area_when_pressed():
    sim = _settled()
    top = _top(sim)
    c = _centre(sim)
    sim.set_press_plate(_penalty(c, top - 0.001))
    areas = []
    for _ in range(24):
        sim.advance(sim.time + PHYS)
        areas.append(sim.press_area)
    plate_area = 4.0 * PLATE_HALF_U * PLATE_HALF_V
    assert float(np.mean(areas[8:])) == pytest.approx(plate_area, rel=0.05)


def test_the_penalty_force_is_continuous_in_x_on_a_synthetic_block():
    """Repository approximation of the continuity item (not the A2 band): x offsets 0 to 4 mm, max / min <= 1.5."""
    forces = []
    for off in (0.0, 1.0, 2.0, 3.0, 4.0):
        sim = _settled()
        top = _top(sim)
        c = _centre(sim)
        track = _Approach((c[0] + 1e-3 * off, c[1]), top + 0.001, top - 0.001)
        sim.set_press_plate(_penalty((c[0] + 1e-3 * off, c[1]), top + 0.001))
        F = []
        for k in range(120):
            sim.advance(sim.time + PHYS, press_trajectory=track)
            if k >= 96:
                F.append(float(sim.press_force[2]))
        forces.append(float(np.mean(F)))
    assert min(forces) > 0.0
    assert max(forces) / min(forces) <= 1.5, forces


def test_a_deep_plate_is_capped_at_the_penetration_limit_and_the_cap_is_counted():
    sim = _settled()
    top = _top(sim)
    sim.set_press_plate(_penalty(_centre(sim), top - 0.005))  # 5 mm inside the material: far past delta_max = 2 mm
    sim.advance(sim.time + PHYS)
    assert sim.press_capped > 0
    assert sim.press_penetration <= 2.0e-3 * (1.0 + 1e-6)  # float32 positions: the cap is exact to float32
    assert np.isfinite(sim.press_force).all()


def test_the_momentum_balances_end_to_end_with_gravity_off():
    """Gravity off, the block moving up into a plate above it: the change of the particles' total momentum is the plate's
    reported impulse (the board and the walls are not reached)."""
    cfg = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03, gravity=0.0)
    sim = MPMCuttingSim(FIRM_TOFU, BLOCK, config=cfg, device="cpu")
    lift = np.zeros((sim.n_particles, 3), dtype=np.float32)
    lift[:, 2] = 0.012  # clear of the board: its clamp is an impulse the press ledger does not count
    sim.x.assign(np.asarray(sim.positions(), dtype=np.float32) + lift)
    top = float(sim.positions()[:, 2].max()) + HALF_SPACING
    c = _centre(sim)
    vel0 = np.zeros((sim.n_particles, 3))
    vel0[:, 2] = 0.01
    sim.v.assign(vel0)
    sim.set_press_plate(_penalty(c, top + 0.001))
    p0 = float(sim.particle_mass) * sim.v.numpy().astype(float).sum(axis=0)
    total = np.zeros(3)
    for _ in range(36):
        sim.advance(sim.time + PHYS)
        total += sim.press_force * PHYS
    p1 = float(sim.particle_mass) * sim.v.numpy().astype(float).sum(axis=0)
    change = p1 - p0
    assert abs(change[2]) > 0.0
    assert change[2] == pytest.approx(-total[2], rel=1e-3)
