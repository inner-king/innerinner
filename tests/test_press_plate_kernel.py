# SPDX-License-Identifier: Apache-2.0
"""Kernel-level tests of the penalty press plate: ``press_penalty_scatter`` called directly on a few particles, with the
expected values worked out by hand in numpy (not by the kernel). CPU, fast.

Covered: every output (impulse, moment with yaw, load centre, work, contacts, capped count, area, largest and weighted
penetration), the overlap product at a corner, the partial substep (impulse with dt, stiffness with dt_full), the damping
for a plate moving down and for particles moving down, the grid's momentum and first moment, the Cundall-Strack friction
(slip integration with the partial substep, k_t = KT_RATIO k_n, the damping c_t, the clamp at mu f_n with the slip following
the clamp, the sign of the sideways reaction and the friction counters), the slip reset out of contact on both branches, the
weights of a dense lattice that tiles the plate at an offset (also half a cell in u and v), the work (load[3] = imp . v_plate),
a deep particle outside the footprint that must not count, the edge particle's unweighted spring and weighted cap, and the
solver's accumulators after two advance calls (those are in test_press_plate_sim.py as well).

Friction note (design 4, 2026-11-15 02:4x): the spring k_t xi is not weighted by w_p, while the cap mu f_n is. A particle with
w_p < 1 on the plate's edge therefore sits at its Coulomb cap even when the material is at rest. Its sideways force is
min(k_t |xi|, mu w_p f_n): continuous in w_p, tending to zero as w_p does. The net sideways force cancels, so the pre-test
F1-F3 stays small. The alternative (k_t times w_p) is recorded in the design and not adopted.
"""

import math

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.press_plate import KT_RATIO, PenaltyParams, PressPlateState, press_penalty_scatter  # noqa: E402

DX = 4.0e-3
S = 2.0e-3  # the particle spacing
CX, CY, ZB = 0.08, 0.08, 0.04  # the plate's underside centre (on the grid, away from the edges)
HU, HV = 3.0e-3, 9.4e-3
MASS = 8.488e-6  # kg, a T2 particle
DTF = 1.9164e-4  # s, the solver's full substep for T2
KAPPA, ETA, DELTA_MAX = 0.5, 1.0, 2.0e-3
GRID = 40


def _kn():
    return KAPPA * MASS / DTF ** 2


def _c_normal(kn):
    return ETA * math.sqrt(kn * MASS)


def _launch(xs, vs, *, dt=DTF / 2.0, plate_v=(0.0, 0.0, 0.0), yaw=0.0, mu=0.0, xi0=None):
    """Runs the penalty kernel once on the given particles; returns every output in numpy form."""
    n = len(xs)
    c, s_ = math.cos(yaw), math.sin(yaw)
    e_u = np.array([c, s_], dtype=np.float32)
    e_v = np.array([-s_, c], dtype=np.float32)
    x = wp.array(np.asarray(xs, dtype=np.float32), dtype=wp.vec3, device="cpu")
    v = wp.array(np.asarray(vs, dtype=np.float32), dtype=wp.vec3, device="cpu")
    piece = wp.zeros(n, dtype=int, device="cpu")
    grid_v = wp.zeros((1, GRID, GRID, GRID), dtype=wp.vec3, device="cpu")
    impulse = wp.zeros(1, dtype=wp.vec3d, device="cpu")
    moment = wp.zeros(1, dtype=wp.vec3d, device="cpu")
    load = wp.zeros(4, dtype=wp.float64, device="cpu")
    contacts = wp.zeros(1, dtype=int, device="cpu")
    area = wp.zeros(1, dtype=wp.float64, device="cpu")
    maxpen = wp.zeros(1, dtype=float, device="cpu")
    pen_acc = wp.zeros(2, dtype=wp.float64, device="cpu")
    capped = wp.zeros(1, dtype=int, device="cpu")
    xi = wp.array(np.zeros((n, 2), np.float32) if xi0 is None else np.asarray(xi0, np.float32), dtype=wp.vec2, device="cpu")
    ft_acc = wp.zeros(2, dtype=wp.float64, device="cpu")
    clamped = wp.zeros(1, dtype=int, device="cpu")
    ximax = wp.zeros(1, dtype=float, device="cpu")
    slip = wp.zeros(1, dtype=wp.float64, device="cpu")
    wp.launch(
        press_penalty_scatter,
        dim=n,
        inputs=[x, v, piece, wp.vec3(CX, CY, ZB), wp.vec2(*e_u), wp.vec2(*e_v), HU, HV, wp.vec3(*plate_v), S, MASS,
                KAPPA, ETA, dt, DTF, DX, grid_v, impulse, moment, load, contacts, area, maxpen, pen_acc, DELTA_MAX,
                capped, xi, mu, KT_RATIO, ft_acc, clamped, ximax, slip],
        device="cpu",
    )
    return {
        "impulse": impulse.numpy()[0].astype(float), "moment": moment.numpy()[0].astype(float),
        "load": load.numpy().astype(float), "contacts": int(contacts.numpy()[0]),
        "area": float(area.numpy()[0]) * DX * DX, "maxpen": float(maxpen.numpy()[0]),
        "pen_acc": pen_acc.numpy().astype(float), "capped": int(capped.numpy()[0]),
        "grid": grid_v.numpy().astype(float), "xi": xi.numpy().astype(float), "ft_acc": ft_acc.numpy().astype(float),
        "clamped": int(clamped.numpy()[0]), "ximax": float(ximax.numpy()[0]), "slip": float(slip.numpy()[0]),
    }


def _at(du, dv, delta, yaw=0.0):
    """A particle whose top face is ``delta`` above the underside, at plate-frame offset (du, dv) from the centre."""
    c, s_ = math.cos(yaw), math.sin(yaw)
    x = CX + c * du - s_ * dv
    y = CY + s_ * du + c * dv
    z = ZB + delta - S / 2.0
    return (x, y, z)


# -- the normal force and the outputs of one particle ------------------------------------------------------------------

def test_one_particle_at_the_centre_gives_every_output_by_hand():
    dt = DTF / 2.0  # a partial substep: the impulse uses dt, the stiffness and damping use the full substep
    delta = 5.0e-4
    out = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt)
    fn = _kn() * delta  # w = 1 and rate = 0, so no damping
    assert out["impulse"] == pytest.approx([0.0, 0.0, -fn * dt], rel=1e-5, abs=1e-18)
    assert out["moment"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-18)  # the particle is at the plate's centre
    assert out["load"][:3] == pytest.approx([0.0, 0.0, fn * dt], rel=1e-5, abs=1e-18)
    assert out["load"][3] == pytest.approx(0.0, abs=1e-18)  # the plate does not move
    assert out["contacts"] == 1
    assert out["capped"] == 0
    assert out["area"] == pytest.approx(S * S, rel=1e-5)  # one whole cell under the plate
    assert out["maxpen"] == pytest.approx(delta, rel=1e-5)
    assert out["pen_acc"] == pytest.approx([delta, 1.0], rel=1e-5)


def test_the_moment_with_yaw_is_the_offset_crossed_with_the_impulse_and_its_arm_has_no_z():
    yaw = math.radians(30.0)
    du, dv = 1.0e-3, 0.5e-3
    delta = 5.0e-4
    dt = DTF / 2.0
    out = _launch([_at(du, dv, delta, yaw)], [(0.0, 0.0, 0.0)], dt=dt, yaw=yaw)
    fn = _kn() * delta
    imp_z = -fn * dt
    rx = math.cos(yaw) * du - math.sin(yaw) * dv  # the world offset of the particle from the centre
    ry = math.sin(yaw) * du + math.cos(yaw) * dv
    assert out["moment"] == pytest.approx(np.cross([rx, ry, 0.0], [0.0, 0.0, imp_z]), rel=1e-4, abs=1e-18)
    # the load centre is in the plate's frame: the particle's u and v, weighted by its normal impulse
    assert out["load"][0] == pytest.approx(fn * dt * du, rel=1e-4)
    assert out["load"][1] == pytest.approx(fn * dt * dv, rel=1e-4)


def test_the_capped_penetration_is_used_and_counted():
    dt = DTF / 2.0
    out = _launch([_at(0.0, 0.0, 3.0e-3)], [(0.0, 0.0, 0.0)], dt=dt)  # 3 mm: past delta_max = 2 mm
    assert out["capped"] == 1
    assert out["maxpen"] == pytest.approx(DELTA_MAX, abs=1e-7)  # float32 positions: 0.1 um
    assert out["impulse"][2] == pytest.approx(-_kn() * DELTA_MAX * dt, rel=1e-5)


def test_the_damping_acts_only_while_the_penetration_grows_and_scales_with_its_rate():
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    c = _c_normal(kn)
    # the plate moving down at 0.5 m/s with the particle at rest: the penetration grows at 0.5 m/s
    grow = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(0.0, 0.0, -0.5))
    assert grow["impulse"][2] == pytest.approx(-(kn * delta + c * 0.5) * dt, rel=1e-5)
    # the particle moving down faster than the plate: the penetration shrinks, so no damping
    shrink = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, -0.3)], dt=dt, plate_v=(0.0, 0.0, 0.0))
    assert shrink["impulse"][2] == pytest.approx(-(kn * delta) * dt, rel=1e-5)


def test_the_stiffness_uses_the_full_substep_and_the_impulse_the_partial_one():
    """Halving the substep halves the impulse and leaves the force unchanged."""
    delta = 5.0e-4
    full = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=DTF)
    half = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=DTF / 2.0)
    assert half["impulse"][2] == pytest.approx(0.5 * full["impulse"][2], rel=1e-5)
    assert full["impulse"][2] == pytest.approx(-_kn() * delta * DTF, rel=1e-5)


def test_the_corner_weight_is_the_product_of_the_two_shares():
    """A cell straddling both edges: its weight is (u share) x (v share), not the smaller of the two."""
    out = _launch([_at(3.5e-3, 9.9e-3, 5.0e-4)], [(0.0, 0.0, 0.0)], dt=DTF / 2.0)
    w = (0.5 / 2.0) * (0.5 / 2.0)  # 0.0625
    assert out["pen_acc"][1] == pytest.approx(w, rel=1e-4)
    assert out["area"] == pytest.approx(w * S * S, rel=1e-4)  # 0.25 mm^2, the overlap of the cell with the plate


def test_a_dense_lattice_offset_from_the_plate_grid_weighs_to_the_plate_area():
    """Cells of a lattice tile the plane, so the weights of the cells under the plate add to the plate's area, however the
    plate sits against the lattice."""
    xs, vs = [], []
    for i in range(-6, 6):
        for j in range(-8, 8):
            xs.append(_at(0.3e-3 + i * S, 0.7e-3 + j * S, 5.0e-4))
            vs.append((0.0, 0.0, 0.0))
    out = _launch(xs, vs, dt=DTF / 2.0)
    assert out["area"] == pytest.approx(4.0 * HU * HV, rel=1e-5)  # 112.8 mm^2


def test_the_largest_and_the_weighted_mean_penetration_come_from_the_right_particles():
    dt = DTF / 2.0
    out = _launch([_at(0.0, 0.0, 4.0e-4), _at(3.5e-3, 9.9e-3, 8.0e-4)], [(0.0, 0.0, 0.0)] * 2, dt=dt)
    assert out["maxpen"] == pytest.approx(8.0e-4, abs=1e-7)  # float32 positions near z = 0.04 m: 0.1 um
    w2 = 0.0625
    assert out["pen_acc"][1] == pytest.approx(1.0 + w2, rel=1e-5)
    assert out["pen_acc"][0] == pytest.approx(4.0e-4 + w2 * 8.0e-4, rel=1e-5)


# -- the grid: the momentum added and its first moment --------------------------------------------------------------

def test_the_grid_gains_the_impulse_and_its_first_moment_is_the_position_times_it():
    dt = DTF / 2.0
    p = _at(1.2e-3, -0.6e-3, 5.0e-4)
    out = _launch([p], [(0.0, 0.0, 0.0)], dt=dt)
    grid = out["grid"][0]  # (nx, ny, nz, 3): the momentum added to each node
    assert grid.reshape(-1, 3).sum(axis=0) == pytest.approx(out["impulse"], rel=1e-5, abs=1e-18)
    idx = np.stack(np.meshgrid(np.arange(GRID), np.arange(GRID), np.arange(GRID), indexing="ij"), axis=-1) * DX
    first = np.einsum("ijkd,ijke->de", idx, grid)  # sum over nodes of x_n outer dp_n
    expected = np.outer(np.asarray(p, dtype=float), out["impulse"])  # x_p outer impulse
    assert first == pytest.approx(expected, rel=1e-4, abs=1e-15)


# -- the Cundall-Strack friction ---------------------------------------------------------------------------------------

def test_the_slip_integrates_the_partial_substep_and_the_spring_and_damper_are_k_t_and_c_t():
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    ct = ETA * math.sqrt(kt * MASS)
    vplate = 1.0e-4  # the plate moves at 0.1 mm/s along +x; the particle is at rest
    out = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(vplate, 0.0, 0.0), mu=0.5)
    vrel = -vplate
    xs = vrel * dt  # xi starts at zero: the slip is the relative velocity times the partial substep
    ft = -kt * xs - ct * vrel
    assert abs(ft) < 0.5 * kn * delta  # not at the Coulomb cap, so no clamp
    assert out["xi"][0, 0] == pytest.approx(xs, rel=1e-4)
    assert out["xi"][0, 1] == pytest.approx(0.0, abs=1e-12)
    assert out["ft_acc"][0] == pytest.approx(ft * dt, rel=1e-4)
    assert out["impulse"][0] == pytest.approx(ft * dt, rel=1e-4)
    assert out["ft_acc"][0] > 0.0  # the particle is dragged along +x with the plate
    assert out["clamped"] == 0
    assert out["slip"] == pytest.approx(0.0, abs=1e-18)
    assert out["ximax"] == pytest.approx(abs(xs), rel=1e-4)


def test_at_the_cap_the_force_is_mu_f_n_and_the_slip_follows_the_clamped_force():
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    ct = ETA * math.sqrt(kt * MASS)
    mu = 0.01
    vplate = 0.1  # fast enough to reach the cap
    out = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(vplate, 0.0, 0.0), mu=mu)
    fn = kn * delta
    vrel = -vplate
    xs0 = vrel * dt
    ft = -kt * xs0 - ct * vrel
    assert abs(ft) > mu * fn  # past the cap, so the clamp acts
    ft_c = ft * (mu * fn / abs(ft))
    xs_c = -(ft_c + ct * vrel) / kt  # the slip that matches the clamped force
    assert abs(ft_c) == pytest.approx(mu * fn, rel=1e-6)
    assert out["xi"][0, 0] == pytest.approx(xs_c, rel=1e-4)
    assert -kt * out["xi"][0, 0] - ct * vrel == pytest.approx(ft_c, rel=1e-4)  # the slip and the force agree
    assert out["ft_acc"][0] == pytest.approx(ft_c * dt, rel=1e-4)
    assert out["clamped"] == 1
    assert out["slip"] == pytest.approx(abs(vrel) * dt, rel=1e-4)
    assert out["ximax"] == pytest.approx(abs(xs_c), rel=1e-4)


def test_the_slip_is_forgotten_out_of_contact_on_both_branches():
    """A particle outside the footprint (w = 0) and one below the underside (delta <= 0) both lose their slip."""
    xs = [_at(6.0e-3, 0.0, 5.0e-4), _at(0.0, 0.0, -1.0e-4)]
    xi0 = [[1.0e-5, 2.0e-5], [3.0e-5, -4.0e-5]]
    out = _launch(xs, [(0.0, 0.0, 0.0)] * 2, dt=DTF / 2.0, plate_v=(1e-4, 0.0, 0.0), mu=0.5, xi0=xi0)
    assert out["xi"] == pytest.approx(np.zeros((2, 2)), abs=1e-30)


def test_with_mu_zero_no_friction_code_runs():
    out = _launch([_at(0.0, 0.0, 5.0e-4)], [(0.0, 0.0, 0.0)], dt=DTF / 2.0, plate_v=(0.1, 0.0, 0.0), mu=0.0,
                  xi0=[[7.0e-6, 0.0]])
    assert out["ft_acc"] == pytest.approx([0.0, 0.0], abs=1e-30)
    assert out["clamped"] == 0
    assert out["ximax"] == 0.0
    assert out["impulse"][0] == pytest.approx(0.0, abs=1e-30)


def test_the_slip_accumulates_over_two_substeps_when_not_clamped():
    dt = DTF / 2.0
    vplate = 1.0e-4
    first = _launch([_at(0.0, 0.0, 5.0e-4)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(vplate, 0.0, 0.0), mu=0.5)
    second = _launch([_at(0.0, 0.0, 5.0e-4)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(vplate, 0.0, 0.0), mu=0.5,
                     xi0=first["xi"])
    assert second["xi"][0, 0] == pytest.approx(2.0 * (-vplate) * dt, rel=1e-4)


# -- the solver's accumulators across two advance calls --------------------------------------------------------------

def test_the_accumulators_of_one_advance_do_not_leak_into_the_next():
    sim = MPMCuttingSim(FIRM_TOFU, (0.032, 0.024, 0.016), config=SimConfig(dx=DX, side_margin=0.03, top_margin=0.03),
                        device="cpu")
    sim.advance(0.3)
    top = float(sim.positions()[:, 2].max()) + 0.5 * DX / 2
    c = 0.5 * (sim.block_min + sim.block_max)[:2]
    sim.set_press_plate(PressPlateState(np.array([c[0], c[1], top - 0.001]), 0.0, HU, HV, friction=0.0,
                                        footprint="penalty", penalty=PenaltyParams(kappa=KAPPA, eta=ETA, mu=0.5)))
    sim.advance(sim.time + 0.1)
    assert sim.press_penetration > 0.0 and sim.press_capped >= 0
    # the plate moved far above the material: the second advance must report nothing of the first
    sim._press.centre = np.array([c[0], c[1], top + 0.02])
    sim.advance(sim.time + 2.0 / 120.0)
    assert sim.press_penetration == 0.0
    assert sim.press_penetration_wmean == 0.0
    assert sim.press_capped == 0
    assert sim.press_contacts == 0
    assert sim.press_clamped == 0
    assert sim.press_xi_max == 0.0
    assert sim.press_slip == 0.0
    assert np.all(sim.press_force == 0.0)
    assert np.all(sim.press_moment == 0.0)
    assert np.all(sim.press_tangential == 0.0)
    assert sim.press_work == 0.0
    assert sim.press_area == 0.0


# -- the work, the footprint's edge and the unaligned plate ------------------------------------------------------------

def test_the_work_is_the_impulse_dotted_with_the_plate_velocity():
    """The plate pressing down on material at rest does positive work: load[3] = sum imp . v_plate, not the normal impulse."""
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    c = _c_normal(kn)
    out = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(0.0, 0.0, -0.5))
    imp_z = -(kn * delta + c * 0.5) * dt  # the damping term: the penetration grows at 0.5 m/s
    assert out["load"][3] == pytest.approx(imp_z * (-0.5), rel=1e-5)
    assert out["load"][3] > 0.0


def test_a_particle_outside_the_footprint_never_counts_even_when_it_is_deep():
    """Outside the outline (w = 0) a particle is not in contact, however far below the underside it lies."""
    dt = DTF / 2.0
    out = _launch([_at(6.0e-3, 0.0, 4.0e-3), _at(0.0, 0.0, 5.0e-4)], [(0.0, 0.0, 0.0)] * 2, dt=dt)
    assert out["contacts"] == 1
    assert out["capped"] == 0
    assert out["maxpen"] == pytest.approx(5.0e-4, abs=1e-7)
    assert out["pen_acc"] == pytest.approx([5.0e-4, 1.0], rel=1e-5)
    assert out["area"] == pytest.approx(S * S, rel=1e-5)
    assert out["impulse"][2] == pytest.approx(-_kn() * 5.0e-4 * dt, rel=1e-5)


def test_a_lattice_offset_by_half_a_cell_in_both_directions_weighs_to_the_plate_area():
    """The plate's edges fall in the middle of the particle cells in u and in v: the weights still add to the plate's area."""
    xs, vs = [], []
    for i in range(-6, 6):
        for j in range(-8, 8):
            xs.append(_at(1.0e-3 + i * S, 1.0e-3 + j * S, 5.0e-4))
            vs.append((0.0, 0.0, 0.0))
    out = _launch(xs, vs, dt=DTF / 2.0)
    assert out["area"] == pytest.approx(4.0 * HU * HV, rel=1e-5)


def test_an_edge_particle_slips_with_an_unweighted_spring_and_a_weighted_cap():
    """Friction note of this module, pinned (design 4, ratified by the lead 2026-11-15): with w_p = 0.5 at the edge, the
    spring k_t xi is NOT weighted by w_p, the cap mu w_p f_n is. Below the cap the sideways force is k_t xi in full; the
    alternative k_t w_p xi was not adopted."""
    dt = DTF / 2.0
    kn = _kn()
    kt = KT_RATIO * kn
    xi0 = 1.0e-5  # the spring force kt xi0 is far below the cap, so no clamp
    out = _launch([_at(3.0e-3, 0.0, 5.0e-4)], [(0.0, 0.0, 0.0)], dt=dt, mu=0.5, xi0=[[xi0, 0.0]])
    assert out["clamped"] == 0
    assert out["ft_acc"][0] == pytest.approx(-kt * xi0 * dt, rel=1e-4)  # unweighted: full k_t xi, not 0.5 k_t xi


def test_an_edge_particle_sits_at_its_weighted_cap_while_the_material_is_at_rest():
    """With a large stored slip the spring would pull harder than the cap allows; the particle is held at mu w_p f_n and its
    slip follows the clamped force. So a stationary edge particle does not relax to the stick region."""
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    mu, w = 0.5, 0.5
    fn = kn * delta
    cap = mu * w * fn
    xi0 = 1.0e-3  # k_t xi0 = 0.058 N, past the cap 0.0144 N
    out = _launch([_at(3.0e-3, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, mu=mu, xi0=[[xi0, 0.0]])
    assert out["clamped"] == 1
    assert out["ft_acc"][0] / dt == pytest.approx(-cap, rel=1e-4)  # the sideways force is the weighted cap
    assert out["xi"][0, 0] == pytest.approx(cap / kt, rel=1e-4)  # the slip follows the clamped force


# -- the sideways force in y, on the diagonal and on a yawed plate (world components) ----------------------------------

def test_a_drag_along_y_gives_a_y_impulse_on_the_particle_the_grid_and_the_slip():
    """The drag is along +y, so the material is pushed along +y: the y components of the impulse, the grid momentum, the
    first moment, the slip and the friction accumulator are all live, not only x."""
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    ct = ETA * math.sqrt(kt * MASS)
    vplate = 1.0e-4
    p = _at(0.0, 0.0, delta)
    out = _launch([p], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(0.0, vplate, 0.0), mu=0.5)
    vrel_y = -vplate
    xs_y = vrel_y * dt
    ft_y = -kt * xs_y - ct * vrel_y
    assert abs(ft_y) < 0.5 * kn * delta  # not at the cap, so no clamp
    assert ft_y > 0.0  # the material is dragged along +y
    assert out["clamped"] == 0
    assert out["impulse"][1] == pytest.approx(ft_y * dt, rel=1e-4)
    assert out["impulse"][0] == pytest.approx(0.0, abs=1e-18)
    assert out["xi"][0, 1] == pytest.approx(xs_y, rel=1e-4)
    assert out["xi"][0, 0] == pytest.approx(0.0, abs=1e-12)
    assert out["ft_acc"][1] == pytest.approx(ft_y * dt, rel=1e-4)
    assert out["ft_acc"][0] == pytest.approx(0.0, abs=1e-18)
    grid = out["grid"][0].reshape(-1, 3).sum(axis=0)
    assert grid[1] == pytest.approx(out["impulse"][1], rel=1e-5, abs=1e-18)
    idx = np.stack(np.meshgrid(np.arange(GRID), np.arange(GRID), np.arange(GRID), indexing="ij"), axis=-1) * DX
    first = np.einsum("ijkd,ijke->de", idx, out["grid"][0])
    assert first == pytest.approx(np.outer(np.asarray(p, dtype=float), out["impulse"]), rel=1e-4, abs=1e-15)


def test_a_diagonal_drag_pushes_the_material_back_along_the_relative_velocity_in_both_components():
    """Unclamped, with no stored slip: the force is -(k_t dt + c_t) v_rel, so the impulse is parallel to the plate's
    velocity, component by component (x and y both checked)."""
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    ct = ETA * math.sqrt(kt * MASS)
    va, vb = 1.0e-4, 2.0e-4
    out = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(va, vb, 0.0), mu=0.5)
    coef = (kt * dt + ct) * dt  # impulse = -(k_t dt + c_t) v_rel dt, with v_rel = -v
    assert out["clamped"] == 0
    assert out["impulse"][0] == pytest.approx(coef * va, rel=1e-4)
    assert out["impulse"][1] == pytest.approx(coef * vb, rel=1e-4)
    assert out["impulse"][1] / out["impulse"][0] == pytest.approx(vb / va, rel=1e-4)
    assert out["ft_acc"] == pytest.approx(out["impulse"][:2], rel=1e-4)


def test_at_the_cap_a_diagonal_drag_is_clamped_along_the_velocity_direction():
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    ct = ETA * math.sqrt(kt * MASS)
    mu = 0.01
    v = np.array([0.1, 0.2])  # fast enough to reach the cap
    out = _launch([_at(0.0, 0.0, delta)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(v[0], v[1], 0.0), mu=mu)
    cap = mu * kn * delta
    vhat = v / np.linalg.norm(v)
    ft = cap * vhat  # the clamped force points along -v_rel = +v
    assert out["clamped"] == 1
    assert out["impulse"][:2] == pytest.approx(ft * dt, rel=1e-4)
    assert out["impulse"][1] / out["impulse"][0] == pytest.approx(v[1] / v[0], rel=1e-4)
    xs = -(ft + ct * (-v)) / kt  # the slip follows the clamped force
    assert out["xi"][0] == pytest.approx(xs, rel=1e-4)


def test_with_a_yawed_plate_the_drag_and_the_slip_are_in_the_world_frame_and_the_footprint_in_the_plate_frame():
    """The friction vector and the slip are world x, y (the velocity is world); only the footprint is in the plate's frame."""
    dt = DTF / 2.0
    delta = 5.0e-4
    kn = _kn()
    kt = KT_RATIO * kn
    ct = ETA * math.sqrt(kt * MASS)
    yaw = math.radians(30.0)
    du, dv = 1.0e-3, 0.5e-3  # inside the footprint in the plate's frame
    va, vb = 1.0e-4, -2.0e-4  # world velocity of the plate
    out = _launch([_at(du, dv, delta, yaw)], [(0.0, 0.0, 0.0)], dt=dt, plate_v=(va, vb, 0.0), yaw=yaw, mu=0.5)
    coef = (kt * dt + ct) * dt
    assert out["clamped"] == 0
    assert out["contacts"] == 1
    assert out["impulse"][0] == pytest.approx(coef * va, rel=1e-4)
    assert out["impulse"][1] == pytest.approx(coef * vb, rel=1e-4)
    assert out["xi"][0] == pytest.approx(np.array([va, vb]) * (-dt), rel=1e-4)
