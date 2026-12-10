# SPDX-License-Identifier: Apache-2.0
"""Tests of the press plate on the MPM solver (press_plate.py; design 0.3, section 4, route B). CPU only, small scenes."""

import ast
import inspect
import math

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting import press_plate  # noqa: E402
from simfoundry.cutting.knife import KnifePose  # noqa: E402
from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.press_plate import PressPlateState  # noqa: E402

DX = 4e-3
BLOCK = (0.032, 0.024, 0.016)
CONFIG = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03)
HALF_SPACING = 0.5 * DX / CONFIG.particles_per_axis
PLATE_HALF_U = 3.0e-3  # 6.0 mm
PLATE_HALF_V = 9.4e-3  # 18.8 mm
PHYS = 1.0 / 120.0


class _Approach:
    """The plate's underside goes straight down at speed v from z0 once t0 has come, and stops at z1."""

    def __init__(self, centre_xy, z0, v, z1, t0):
        self.xy = np.asarray(centre_xy, dtype=float)
        self.z0, self.v, self.z1, self.t0 = z0, v, z1, t0

    def state(self, t):
        z = max(self.z1, self.z0 - self.v * max(0.0, t - self.t0))
        return np.array([self.xy[0], self.xy[1], z]), 0.0


def _settled(config=CONFIG):
    sim = MPMCuttingSim(FIRM_TOFU, BLOCK, config=config, device="cpu")
    sim.advance(0.2)
    return sim


def _top(sim):
    return float(sim.positions()[:, 2].max()) + HALF_SPACING


def _centre(sim):
    return 0.5 * (sim.block_min + sim.block_max)[:2]


def _plate(bottom, xy):
    return PressPlateState(np.array([xy[0], xy[1], bottom]), 0.0, PLATE_HALF_U, PLATE_HALF_V)


def test_without_a_plate_the_solver_is_unchanged():
    a = _settled()
    b = MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")
    b.set_press_plate(None)
    b.advance(0.2)
    assert np.array_equal(a.positions(), b.positions())
    assert np.array_equal(a.pieces(), b.pieces())


def test_a_plate_above_the_material_pushes_nothing():
    sim = _settled()
    sim.set_press_plate(_plate(_top(sim) + 0.015, _centre(sim)))
    sim.advance(0.3)
    assert np.all(sim.press_force == 0.0)
    assert sim.press_contacts == 0


def test_a_plate_held_one_millimetre_above_the_top_face_pushes_at_most_0_01_newton():
    sim = _settled()
    sim.set_press_plate(_plate(_top(sim) + 0.001, _centre(sim)))
    forces = []
    for k in range(36):
        sim.advance(sim.time + PHYS)
        forces.append(sim.press_force[2])
    assert max(forces) <= 0.01
    assert np.mean(forces[:12]) <= 0.01


def test_the_plate_first_responds_at_the_top_face_not_above_it():
    sim = _settled()
    top = _top(sim)
    centre = _centre(sim)
    sim.set_press_plate(_plate(top + 0.001, centre))
    track = _Approach(centre, top + 0.001, 0.00556, top - 0.001, sim.time)
    first = None
    for k in range(84):
        t_end = sim.time + PHYS
        sim.advance(t_end, press_trajectory=track)
        if first is None and sim.press_force[2] > 0.0:
            first = (k, -(track.state(t_end)[0][2] - top) * 1e3)
    assert first is not None
    # the plate's depth below the first top face when the material first pushes back: within a step's travel of 0
    assert -0.1 <= first[1] <= 0.2, first
    assert sim.press_force[2] > 0.0  # held 1 mm below, the material pushes back upward


def test_the_plate_adds_no_crack_work():
    sim = _settled()
    top = _top(sim)
    centre = _centre(sim)
    sim.set_press_plate(_plate(top - 0.001, centre))
    sim.advance(sim.time + 0.1)
    assert float(sim.crack_work.numpy()[0]) == 0.0
    assert sim.active_cut < 0


def test_a_press_trajectory_without_a_plate_is_refused():
    sim = _settled()
    with pytest.raises(ValueError, match="set_press_plate"):
        sim.advance(sim.time + PHYS, press_trajectory=_Approach(_centre(sim), 0.02, 0.0, 0.01, sim.time))


def test_a_plate_is_refused_when_hold_presses_the_top():
    held = MPMCuttingSim(FIRM_TOFU, BLOCK, config=SimConfig(dx=DX, side_margin=0.03, top_margin=0.03, hold="top_pressure"),
                         device="cpu")
    with pytest.raises(ValueError, match="hold"):
        held.set_press_plate(_plate(0.02, _centre(held)))


def test_the_momentum_ledger_balances_substep_by_substep():
    """The reported impulse is the momentum the nodes gain from the plate, substep by substep, over one advance."""
    sim = _settled()
    top = _top(sim)
    centre = _centre(sim)
    sim.set_press_plate(_plate(top + 0.001, centre))
    track = _Approach(centre, top + 0.001, 0.00556, top - 0.001, sim.time)
    gained = np.zeros(3)
    original = sim._press_step

    def recording(dt):
        before = sim.grid_v.numpy().astype(float).copy()
        mass = sim.grid_m.numpy().astype(float).copy()
        original(dt)
        diff = sim.grid_v.numpy().astype(float) - before
        mask = mass > 1.0e-14
        gained[:] += (mass[..., None] * diff)[mask].sum(axis=0)

    sim._press_step = recording  # the solver calls self._press_step, so this shadows the method
    sim.advance(sim.time + 0.4, press_trajectory=track)
    reported = sim._press_impulse.numpy()[0].astype(float)
    assert np.any(gained != 0.0)
    # dp = m (v_after - v_before) is formed in float32, as the solver forms its own impulses; the sums are float64
    assert np.allclose(reported, gained, rtol=1.0e-6, atol=1.0e-12)


def test_a_knife_in_the_plate_footprint_takes_its_nodes_from_the_plate():
    sim = _settled()
    top = _top(sim)
    centre = _centre(sim)
    sim.set_press_plate(_plate(top - 0.001, centre))
    sim.advance(sim.time + 0.05)
    sim._press_impulse.zero_()
    sim._press_count.zero_()
    sim._press_step(sim.dt)
    without_knife = int(sim._press_count.numpy()[0])
    sim.set_knife(KnifePose(np.array([centre[0], centre[1], top + 0.02]), 0.0))
    sim._press_count.zero_()
    sim._press_step(sim.dt)
    with_knife = int(sim._press_count.numpy()[0])
    assert without_knife > 0
    assert with_knife < without_knife


def test_the_plate_does_not_read_the_piece_side_or_the_cut():
    """The code (not the docstring) names neither the piece side nor the cut's work."""
    tree = ast.parse(inspect.getsource(press_plate))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    assert "field_side" not in names
    assert "crack_work" not in names
    assert "active_cut" not in names


def test_a_moved_plate_has_the_straight_line_velocity_and_a_still_one_has_none():
    plate = PressPlateState(np.array([0.0, 0.0, 0.02]), 0.0, PLATE_HALF_U, PLATE_HALF_V)
    plate.move(np.array([0.0, 0.0, 0.0195]), 0.0, 0.5 * PHYS)
    assert np.allclose(plate.velocity, [0.0, 0.0, -0.0005 / (0.5 * PHYS)])
    plate.move(plate.centre, plate.yaw, PHYS)
    assert np.allclose(plate.velocity, 0.0)


def test_a_plate_with_no_size_is_refused():
    with pytest.raises(ValueError):
        PressPlateState(np.zeros(3), 0.0, 0.0, PLATE_HALF_V)


def _pressed(footprint, yaw=0.0, steps=60):
    sim = _settled()
    top = _top(sim)
    centre = _centre(sim)
    plate = PressPlateState(np.array([centre[0], centre[1], top - 0.001]), yaw, PLATE_HALF_U, PLATE_HALF_V,
                            footprint=footprint)
    sim.set_press_plate(plate)
    contacts, areas, columns = [], [], []
    for _ in range(steps):
        sim.advance(sim.time + PHYS)
        contacts.append(sim.press_contacts)
        areas.append(sim.press_area)
        columns.append(sim.press_area_col)
    return sim, contacts, areas, columns


def test_the_inside_rule_contacts_fewer_nodes_than_the_halo_rule():
    _, halo_contacts, halo_areas, _ = _pressed("halo", steps=36)
    _, inside_contacts, inside_areas, _ = _pressed("inside", steps=36)
    assert sum(inside_contacts) < sum(halo_contacts)
    assert sum(inside_areas) < sum(halo_areas)


def test_the_area_rule_weights_add_up_to_the_plate_area():
    """Once per grid column, the contacted weights times dx^2 give the plate's area (112.8 mm^2 here) within a few per cent."""
    _, _, areas, columns = _pressed("area", steps=36)
    plate_area = 4.0 * PLATE_HALF_U * PLATE_HALF_V
    # once per grid column the weights add up to the plate's area, within a few per cent
    assert float(np.mean(columns[12:])) == pytest.approx(plate_area, rel=0.05)
    # over the vertical contact band the weights count each column once per contacted layer: at least the column sum
    assert float(np.mean(areas[12:])) >= float(np.mean(columns[12:]))


def test_the_area_rule_is_refused_for_a_yawed_plate():
    sim = _settled()
    top = _top(sim)
    centre = _centre(sim)
    sim.set_press_plate(PressPlateState(np.array([centre[0], centre[1], top - 0.001]), 0.3, PLATE_HALF_U, PLATE_HALF_V,
                                        footprint="area"))
    with pytest.raises(ValueError, match="not yawed"):
        sim.advance(sim.time + PHYS)


def test_an_unknown_footprint_rule_is_refused():
    with pytest.raises(ValueError, match="footprint"):
        PressPlateState(np.zeros(3), 0.0, PLATE_HALF_U, PLATE_HALF_V, footprint="ring")


def test_the_axes_are_orthonormal_for_any_yaw():
    for yaw in (0.0, 0.3, math.pi / 2.0, 2.5):
        plate = PressPlateState(np.zeros(3), yaw, PLATE_HALF_U, PLATE_HALF_V)
        e_u, e_v = plate.axes()
        assert math.isclose(float(e_u @ e_u), 1.0, rel_tol=1e-12)
        assert math.isclose(float(e_u @ e_v), 0.0, abs_tol=1e-12)
