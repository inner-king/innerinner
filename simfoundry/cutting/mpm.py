# SPDX-License-Identifier: Apache-2.0
"""Knife cutting of a soft solid (tofu) with a multi-field MLS-MPM solver in NVIDIA Warp.

How a cut works here, and why:

* The material is a set of MPM particles (moving least squares MPM, Hu et al., SIGGRAPH
  2018) with a fixed-corotated elastic law and a small Kelvin-Voigt viscosity.
* A blade is far thinner than a grid cell. On one shared grid the material on both sides
  of the blade shares nodes, so the two sides stay glued however far the blade goes - the
  problem Hu et al.'s CPIC solves. Here every piece of material owns its own grid field
  instead. When a stroke starts, each piece under the blade's plane is split by side into
  two pieces.
* Below the crack front the two sides are still one material: their nodal velocities are
  merged there, which is exactly single-field MPM. Above the front they are two bodies with
  frictional contact between them (Bardenhagen et al., 2000), so a finished cut never
  heals. CPIC heals once the blade leaves, which BladeMaster (arXiv 2609.27342) fixes with
  permanent per-particle side labels; the piece split here is the same idea.
* The crack front advances by an energy balance, the one Atkins and Williams & Patel
  (Interface Focus 6, 2016) write for cutting: it runs as far as the work of the knife's push
  on the intact material pays for, at G_c per unit of new crack area. Steady cutting then
  takes a push of G_c times the length of edge in the food, whatever the grid. A local
  criterion, the strain energy density under the edge reaching G_c / dx (a crack band),
  cannot do this: under a blade dilated to the grid that density levels off at a value that
  does not depend on dx, so on a fine grid the knife only ploughs.
* Before a stroke's first crack the push must pay for an initiation length of crack
  (``SoftSolidMaterial.initiation_length``), so a straight press dents the food before it
  gives way. The last layer pinched between the edge and the board parts as well.
* Slicing helps: where the edge also slides along itself, the energy per area is divided by
  1 + xi^2, xi being the ratio of the edge's sliding to its pushing speed (Atkins, Xu and
  Jeronimidis 2004: the work of the sliding force goes into the cut too). A blade pressed
  straight down cuts with the full G_c; a cook's press-and-slide stroke, or a tilted blade
  coming down, with less push and less denting. The sliding speed follows its envelope: it
  rises at once and decays over a fraction of a second. Taken instant by instant, every
  reversal of a sawing stroke would stop the slicing and reload the edge from rest, and
  sawing would cut worse than pressing. xi counts up to ``SimConfig.slice_push_max``; past
  it the push hardly changes (the Chef'd stroke takes the same force with a cap of 10).
* A partly cut piece can tear on its own, knife or no knife. The front of every unfinished cut
  drops a cell at a time wherever its uncut ligament is pulled open harder than the tofu holds:
  the opening stress at the crack tip, by beam theory from the tension and bending the bond
  carries across the cut, reaches the tensile strength, or the faces next to the tip have
  opened further than a cohesive crack with that strength and G_c can bridge (2 G_c /
  sigma_t). Tofu fails at about 10 % stretch, which puts E G_c / sigma_t^2 near a centimetre,
  the size of what a cut leaves: there the ligament's strength decides, not the stress
  concentration at the tip. A slit left alone carries nothing open across it and stays.
* The knife pushes on each field from that field's own side of the blade. Where the
  material is still intact the blade is dilated to most of a grid cell, because a 0.3 mm
  edge falls between nodes and would push on nothing.

The force of the material on the knife is the momentum the knife boundary condition
removes, summed over nodes, so a robot simulator can apply it to the tool.
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
import warp as wp

from simfoundry.cutting.knife import KnifeGeometry, KnifePose
from simfoundry.cutting.materials import SoftSolidMaterial
from simfoundry.cutting.press_plate import (
    FACE_NONE,
    FOOTPRINT_RULES,
    KT_RATIO,
    press_contact,
    press_face_scatter,
    press_penalty_scatter,
)

NO_CRACK = wp.constant(1.0e3)
MASS_EPS = wp.constant(1.0e-14)
# The columns of MPMCuttingSim.ledger (instrumentation; see _settle_crack_work). Energies in J, the rest counts or ratios.
LEDGER_NAMES = (
    "spent",  # the crack's charged work: spent_init + spent_prop
    "discarded",  # work beyond the need, in every step with a crack
    "need_shortfall_stepsum",  # DIAGNOSTIC, not an energy: the whole need left over, summed over steps after the first crack
    "discarded_idle",  # work while nothing was to be cut
    "initiation_work",  # all the work done before and at the first crack
    "spent_init",  # the need the first crack charged (the over-charge is spent_init - G_c * initiation_area)
    "spent_prop",  # the charged work after the first crack
    "need_steps",  # steps with a need above zero (a count)
    "short_steps",  # of those, the steps whose work fell short of the need (a count)
    "pay_ratio_sum",  # sum over those steps of min(work / need, 1); divide by need_steps for the mean
    "need_last",  # the need of the latest step (read when the edge first reaches the board's pinch threshold)
    "initiation_area",  # the crack area the knife's energy balance opened at the first crack [m^2]
)
# The contact and bonding bookkeeping keeps one bit per piece in an int32.
MAX_PIECES = 30
# Pressing the top of a block: the pressure is HOLD_KAPPA times the fast-load Young's modulus. HOLD_KAPPA is rho g H / E
# of firm tofu, a 4 x 2.5 x 1.5 cm block under its own weight: 1060 kg/m^3 * 9.81 m/s^2 * 0.015 m / 26400 Pa = 0.0059
# (design_ko.md 7-1). It is a stand-in for a hand or a plate, not a measured grip force.
HOLD_KAPPA = 0.0059
HOLD_MODES = ("none", "top_pressure")
# Names for setups still to be decided (a plate on the top, a jig on the sides, glue to the board).
HOLD_RESERVED = ("plate", "side_jig", "board_adhesion")
# Limits of the setting warnings (design_ko.md 5-7 and the materials report). They warn; the physics is the same either way.
PI_LIMIT = 0.157  # G_c / (E dx) above which the blade's side push can stop a crack before it opens
SIDE_MARGIN_CELLS = 5.0
TOP_MARGIN_CELLS = 7.0
WALL_BAND_CELLS = 3.0 + 1.5  # the walls act on the outer 3 cells, and a particle feels them 1.5 cells further in


class SolverWarning(UserWarning):
    """A run the solver does perform, but whose result the design does not trust as set up (MPMCuttingSim.warnings)."""

# Subgrid contact (SimConfig.face_contact): a face value of FACE_OPEN means no particle of that side is in the node's
# support, so nothing touches that node.
FACE_OPEN = 1.0e30
FACE_CONTACT_MODES = ("node", "subgrid")


@wp.struct
class KnifeState:
    origin: wp.vec3
    e_u: wp.vec3
    e_v: wp.vec3
    e_w: wp.vec3
    lin_vel: wp.vec3
    ang_vel: wp.vec3
    half_length: float
    height: float
    edge_thickness: float
    spine_thickness: float
    bevel_height: float
    friction: float
    dilation: float
    enabled: int
    tip_rise: float
    belly_length: float
    spine_taper: float
    pinch: float  # [pinch overlay] 바닥 가르기 문턱(날 끝 높이) [m]


@wp.func
def _bspline(fx: float, i: int):
    if i == 0:
        return 0.5 * (1.5 - fx) * (1.5 - fx)
    if i == 1:
        return 0.75 - (fx - 1.0) * (fx - 1.0)
    return 0.5 * (fx - 0.5) * (fx - 0.5)


@wp.func
def _bspline_grad(fx: float, i: int):
    if i == 0:
        return fx - 1.5
    if i == 1:
        return -2.0 * (fx - 1.0)
    return fx - 0.5


@wp.func
def _edge_w(k: KnifeState, u: float):
    """Height of the edge above its straight part at u along the blade (the belly)."""
    if k.belly_length <= 0.0:
        return 0.0
    s = wp.clamp((u - (k.half_length - k.belly_length)) / k.belly_length, 0.0, 1.0)
    return k.tip_rise * s * s


@wp.func
def _edge_slope(k: KnifeState, u: float):
    """d(edge height)/du at u."""
    if k.belly_length <= 0.0:
        return 0.0
    s = wp.clamp((u - (k.half_length - k.belly_length)) / k.belly_length, 0.0, 1.0)
    return 2.0 * k.tip_rise * s / k.belly_length


@wp.func
def _spine_w(k: KnifeState, u: float):
    """Height of the spine above the edge's straight part at u."""
    if k.spine_taper <= 0.0:
        return k.height
    s = wp.clamp((u - (k.half_length - k.spine_taper)) / k.spine_taper, 0.0, 1.0)
    return k.tip_rise + (k.height - k.tip_rise) * (1.0 - s * s)


@wp.func
def _half_thickness(k: KnifeState, w: float):
    s = wp.clamp(w / k.bevel_height, 0.0, 1.0)
    return 0.5 * (k.edge_thickness + (k.spine_thickness - k.edge_thickness) * s)


@wp.func
def _stress(F: wp.mat33, C: wp.mat33, mu: float, lam: float, eta: float):
    """Kirchhoff stress and strain energy density of fixed-corotated elasticity plus viscosity."""
    U = wp.mat33()
    sig = wp.vec3()
    V = wp.mat33()
    wp.svd3(F, U, sig, V)
    # Keep U and V proper rotations so that R = U V^T is the polar rotation even for an
    # inverted element; flipping a column together with sig[2] leaves U diag(sig) V^T intact.
    if wp.determinant(U) < 0.0:
        U = wp.mat33(U[0, 0], U[0, 1], -U[0, 2], U[1, 0], U[1, 1], -U[1, 2], U[2, 0], U[2, 1], -U[2, 2])
        sig = wp.vec3(sig[0], sig[1], -sig[2])
    if wp.determinant(V) < 0.0:
        V = wp.mat33(V[0, 0], V[0, 1], -V[0, 2], V[1, 0], V[1, 1], -V[1, 2], V[2, 0], V[2, 1], -V[2, 2])
        sig = wp.vec3(sig[0], sig[1], -sig[2])
    R = U @ wp.transpose(V)
    J = wp.determinant(F)
    tau = 2.0 * mu * (F - R) @ wp.transpose(F) + wp.identity(n=3, dtype=float) * (lam * J * (J - 1.0))
    tau = tau + eta * J * (C + wp.transpose(C))
    d0 = sig[0] - 1.0
    d1 = sig[1] - 1.0
    d2 = sig[2] - 1.0
    psi = mu * (d0 * d0 + d1 * d1 + d2 * d2) + 0.5 * lam * (J - 1.0) * (J - 1.0)
    return tau, psi


@wp.func
def _maxwell_stress(Fn: wp.mat33, mu_n: float):
    """Kirchhoff stress and energy density of the deviatoric Hencky spring of the Maxwell branch."""
    U = wp.mat33()
    sig = wp.vec3()
    V = wp.mat33()
    wp.svd3(Fn, U, sig, V)
    e0 = wp.log(wp.max(wp.abs(sig[0]), 1.0e-4))
    e1 = wp.log(wp.max(wp.abs(sig[1]), 1.0e-4))
    e2 = wp.log(wp.max(wp.abs(sig[2]), 1.0e-4))
    m = (e0 + e1 + e2) / 3.0
    d = wp.vec3(e0 - m, e1 - m, e2 - m)
    tau = U @ wp.diag(2.0 * mu_n * d) @ wp.transpose(U)
    return tau, mu_n * wp.dot(d, d)


@wp.kernel
def _clear_grid(
    grid_m: wp.array4d(dtype=float), grid_v: wp.array4d(dtype=wp.vec3), grid_g: wp.array4d(dtype=wp.vec3)
):
    f, i, j, k = wp.tid()
    grid_m[f, i, j, k] = 0.0
    grid_v[f, i, j, k] = wp.vec3(0.0)
    grid_g[f, i, j, k] = wp.vec3(0.0)


@wp.kernel
def _p2g(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    C: wp.array(dtype=wp.mat33),
    F: wp.array(dtype=wp.mat33),
    piece: wp.array(dtype=int),
    Fn: wp.array(dtype=wp.mat33),
    pmass: float,
    pvol: float,
    mu: float,
    lam: float,
    eta: float,
    mu_n: float,
    dx: float,
    dt: float,
    grid_m: wp.array4d(dtype=float),
    grid_v: wp.array4d(dtype=wp.vec3),
    grid_g: wp.array4d(dtype=wp.vec3),
    psi_out: wp.array(dtype=float),
    mscale: wp.array(dtype=float),
):  # [mod_scale overlay]
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    f = piece[p]
    ms = mscale[p]
    tau, psi = _stress(F[p], C[p], mu * ms, lam * ms, eta)
    if mu_n > 0.0:
        tau_n, psi_n = _maxwell_stress(Fn[p], mu_n * ms)
        tau = tau + tau_n
        psi = psi + psi_n
    psi_out[p] = psi
    affine = (-dt * pvol * 4.0 * inv_dx * inv_dx) * tau + pmass * C[p]
    mv = pmass * v[p]
    gx = xp * inv_dx
    bx = int(wp.floor(gx[0] - 0.5))
    by = int(wp.floor(gx[1] - 0.5))
    bz = int(wp.floor(gx[2] - 0.5))
    fx = gx[0] - float(bx)
    fy = gx[1] - float(by)
    fz = gx[2] - float(bz)
    for i in range(3):
        wx = _bspline(fx, i)
        gwx = _bspline_grad(fx, i)
        for j in range(3):
            wy = _bspline(fy, j)
            gwy = _bspline_grad(fy, j)
            for kk in range(3):
                wz = _bspline(fz, kk)
                gwz = _bspline_grad(fz, kk)
                weight = wx * wy * wz
                dpos = wp.vec3(float(i) - fx, float(j) - fy, float(kk) - fz) * dx
                wp.atomic_add(grid_m, f, bx + i, by + j, bz + kk, weight * pmass)
                wp.atomic_add(grid_v, f, bx + i, by + j, bz + kk, weight * (mv + affine @ dpos))
                # Sum of m_p grad N_i(x_p): points out of the body, used as the contact normal.
                grad = wp.vec3(gwx * wy * wz, wx * gwy * wz, wx * wy * gwz) * (pmass * inv_dx)
                wp.atomic_add(grid_g, f, bx + i, by + j, bz + kk, grad)


@wp.kernel
def _face_p2g(
    x: wp.array(dtype=wp.vec3),
    piece: wp.array(dtype=int),
    field_side: wp.array(dtype=int),
    knife: KnifeState,
    reach_bound: float,
    half_spacing: float,
    dx: float,
    face_min: wp.array4d(dtype=float),
):
    """Subgrid contact: how far each side's material has come inside the blade, at every node.

    A particle p of side s (the side of its piece, ``field_side``) is compared with the blade's real half-thickness at its
    own height kw_p: its shortfall is δ_p = h(kw_p) − (s·(x_p − o)·e_v − half_spacing). The node keeps the largest δ_p over
    the particles of side s in its support. The least of −δ_p is stored, so the fill value FACE_OPEN means no particle,
    and ``_grid_update`` adds the node's own half-thickness back. A min is exact and does not depend on the order of the
    threads. A particle farther than ``reach_bound`` from the plane cannot be in the support of a node that the blade
    reaches (see ``_grid_update``), so it is skipped and no node that uses the value changes.
    """
    p = wp.tid()
    s = field_side[piece[p]]
    xp = x[p]
    d = wp.dot(xp - knife.origin, knife.e_v)
    if s != 0:
        if wp.abs(d) <= reach_bound:
            side = int(0)
            if s > 0:
                side = 1
            # The shortfall is taken at the particle's own height. A thinner part of the blade lower down must not raise
            # the node's shortfall above the one the particle has where it is.
            r = xp - knife.origin
            kw_p = wp.dot(r, knife.e_w) - _edge_w(knife, wp.dot(r, knife.e_u))
            value = float(s) * d - half_spacing - _half_thickness(knife, kw_p)
            gx = xp * (1.0 / dx)
            bx = int(wp.floor(gx[0] - 0.5))
            by = int(wp.floor(gx[1] - 0.5))
            bz = int(wp.floor(gx[2] - 0.5))
            for i in range(3):
                for j in range(3):
                    for kk in range(3):
                        wp.atomic_min(face_min, side, bx + i, by + j, bz + kk, value)


@wp.func
def _face_slope(knife: KnifeState, kw: float):
    """h′ = dh/dkw at height kw: (spine − edge)/(2·bevel) on the bevel, 0 above it (where _half_thickness is clamped)."""
    slope = float(0.0)
    if kw >= 0.0:
        if kw < knife.bevel_height:
            slope = 0.5 * (knife.spine_thickness - knife.edge_thickness) / knife.bevel_height
    return slope


@wp.func
def _face_normal(knife: KnifeState, s: float, kw: float):
    """Unit normal of the blade's face on side s at height kw, pointing into that side's material:
    (s·e_v − h′·e_w)/√(1 + h′²). On the bevel the face leans towards the spine, so the normal has a part along the
    blade's back e_w; that part is the wedge."""
    slope = _face_slope(knife, kw)
    return (s * knife.e_v - slope * knife.e_w) / wp.sqrt(1.0 + slope * slope)


@wp.func
def _face_touch(knife: KnifeState, kv: float, kw: float, d: float, reach: float):
    """1 if the blade touches a material face: the node is above the edge (kw >= 0) and within reach of the blade's plane
    (|kv| < h + reach), and the face has come inside the blade's real half-thickness, d < h(kw). The dilation is not in h:
    a face inside the dilated blade but outside h does not touch."""
    touch = int(0)
    if kw >= 0.0:
        h = _half_thickness(knife, kw)
        if wp.abs(kv) < h + reach:
            if d < h:
                touch = 1
    return touch


@wp.func
def _face_required_at(knife: KnifeState, r: wp.vec3, h: float, d: float, dx: float):
    """Speed the face must gain away from the blade at a node at offset r from the knife's origin: (h − d)·|v|/dx, with v
    the knife's velocity there, lin_vel + ang_vel × r. It closes the gap h − d in the time the blade takes to cross one
    cell, so the face is not pushed at once. It is 0 at the blade's surface, and wherever the blade stands still."""
    speed = wp.length(knife.lin_vel + wp.cross(knife.ang_vel, r))
    return (h - d) * speed / dx


@wp.func
def _face_push(vel: wp.vec3, kvel: wp.vec3, nrm: wp.vec3, req: float, friction: float):
    """The node velocity after the face push: where the relative normal velocity vn is below req, it becomes req (away
    from the blade), and the tangential part is cut by Coulomb friction with the normal impulse (req − vn). The existing
    contact does the same with req = 0 and −vn. Nothing changes when vn ≥ req."""
    rel = vel - kvel
    vn = wp.dot(rel, nrm)
    out = vel
    if vn < req:
        relt = rel - vn * nrm
        rtl = wp.length(relt)
        if rtl > 1.0e-12:
            relt = relt * wp.max(0.0, 1.0 - friction * (req - vn) / rtl)
        out = kvel + relt + req * nrm
    return out


# The strip beside the blade is an option, not part of the press: with the default band of 0 the whole top is pressed.
# A strip of 1.5 dx removed part of the top that presses in research 2's runs (zucchini: force ratio 0.8407 with it,
# 0.9446 without), and a strip in cells would move with the grid. See SimConfig.hold_band.
@wp.func
def _in_hold_band(knife: KnifeState, x: wp.vec3, band: float):
    """Whether a particle is beside the blade and so left unpressed: the knife-on rule, and the only place that reads it.

    A particle is left out only while a knife is set (``set_knife``, hovering included) and only within ``band`` of the
    blade's plane. At the default band of 0 nothing is left out. The worry that a press over the cut would jolt the
    material at the first crack did not show at band 0: the pre-board crack fraction is higher there than with the
    strip (research 2's setP runs, final_veg/solver/runs/setP, 2026-11-02). Change the rule here, and nowhere else.
    """
    blocked = int(0)
    if knife.enabled == 1:
        if wp.abs(wp.dot(x - knife.origin, knife.e_v)) < band:
            blocked = 1
    return blocked == 1


@wp.kernel
def _hold_p2g(
    x: wp.array(dtype=wp.vec3),
    piece: wp.array(dtype=int),
    hold: wp.array(dtype=int),
    force: float,
    band: float,
    knife: KnifeState,
    dx: float,
    dt: float,
    grid_v: wp.array4d(dtype=wp.vec3),
    totals: wp.array(dtype=wp.float64),
):
    """Adds the pressing force of each pressed particle to the grid as momentum, with the weights of P2G.

    Particles beside the blade are left out by ``_in_hold_band`` (the knife-on rule). ``totals`` collects the number
    of particles pressed and their total force [N], in float64 on the device; ``_hold_accumulate`` adds them up.
    """
    p = wp.tid()
    active = int(0)
    if hold[p] != 0:
        active = 1
    if _in_hold_band(knife, x[p], band):
        active = 0
    if active == 1:
        xp = x[p]
        f = piece[p]
        gx = xp * (1.0 / dx)
        bx = int(wp.floor(gx[0] - 0.5))
        by = int(wp.floor(gx[1] - 0.5))
        bz = int(wp.floor(gx[2] - 0.5))
        fx = gx[0] - float(bx)
        fy = gx[1] - float(by)
        fz = gx[2] - float(bz)
        mom = wp.vec3(0.0, 0.0, -force * dt)
        for i in range(3):
            wx = _bspline(fx, i)
            for j in range(3):
                wy = _bspline(fy, j)
                for kk in range(3):
                    wz = _bspline(fz, kk)
                    wp.atomic_add(grid_v, f, bx + i, by + j, bz + kk, wx * wy * wz * mom)
        wp.atomic_add(totals, 0, wp.float64(1.0))
        wp.atomic_add(totals, 1, wp.float64(force))


@wp.kernel
def _hold_accumulate(totals: wp.array(dtype=wp.float64), cum: wp.array(dtype=wp.float64)):
    """Adds one substep's pressed count and force to the running totals, on the device, so no step waits for the host.

    ``cum`` holds [sum of the forces over all steps, number of steps, pressed count of the last step, force of the last
    step]. One thread: the substep's totals are complete when it runs, and there is nothing to race.
    """
    cum[0] = cum[0] + totals[1]
    cum[1] = cum[1] + wp.float64(1.0)
    cum[2] = totals[0]
    cum[3] = totals[1]


@wp.func
def _edge_at_bin(knife: KnifeState, o: wp.vec3, u: wp.vec3, ub: float):
    """Where the edge crosses ``u = ub`` in a cut's frame (o: knife origin from the cut's origin).

    Returns the distance along the blade from the origin, huge for an edge across the plane,
    and the edge point relative to the knife origin (on the belly, raised above the straight
    edge's line).
    """
    denom = wp.dot(knife.e_u, u)
    if wp.abs(denom) < 1.0e-6:
        return 1.0e9, wp.vec3(0.0)
    goal = ub - wp.dot(o, u)
    s = goal / denom
    # On the belly the edge is raised along e_w, which a pitched blade tilts along the cut: up to
    # 1 cm at the tip of a 30-degree blade. The straight edge's crossing would put the bins under
    # the tip beyond the blade, never cracked while the tip presses on them. Newton steps find
    # where the curved edge itself crosses the bin.
    lift = wp.dot(knife.e_w, u)
    for _ in range(4):
        slope = denom + _edge_slope(knife, s) * lift
        if wp.abs(slope) < 1.0e-6:
            break
        s = s - (s * denom + _edge_w(knife, s) * lift - goal) / slope
    return s, s * knife.e_u + _edge_w(knife, s) * knife.e_w


@wp.func
def _edge_normal(knife: KnifeState, s: float):
    """Unit normal of the edge within the blade's plane at s, pointing from the edge into the blade."""
    return wp.normalize(knife.e_w - _edge_slope(knife, s) * knife.e_u)


@wp.func
def _crack_reach(knife: KnifeState, s: float, u: wp.vec3, w: wp.vec3, dx: float, lead: float):
    """How far below the edge, in a bin one cell wide at s, the crack may run.

    Past the dilated edge, a rounded nose that is taller in the cut's plane where the edge
    slopes (a pitched blade, the belly), by ``lead``: a crack held behind the nose would leave
    the nose pressing on intact material however fast the crack runs, and that push would
    set the force instead of G_c.
    """
    t = knife.e_u + _edge_slope(knife, s) * knife.e_w
    slope = wp.abs(wp.dot(t, w)) / wp.max(wp.abs(wp.dot(t, u)), 1.0e-6)
    r0 = 0.5 * knife.edge_thickness + knife.dilation
    return r0 * wp.sqrt(1.0 + slope * slope) + 0.5 * dx * slope + lead


@wp.func
def _bin_area(width: float, top: float, front_b: float, board_w: float):
    """One bin's crack area [m^2]: its width times the crack's height above the board (see crack_area).

    Instrumentation only: the kernels that move a front add the change of this to the area of their path.
    """
    eff = wp.max(wp.min(front_b, top), board_w)
    return width * wp.max(0.0, top - eff)


@wp.kernel
def _slice_factors(
    knife: KnifeState,
    c: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    umin: float,
    dx: float,
    slice_push: int,
    slide: wp.array(dtype=float),
    slide_alpha: float,
    xi_max: float,
    factor: wp.array(dtype=float),
):
    """Energy per area of each bin's crack, as a fraction of G_c.

    1 / (1 + xi^2) where the edge pushes into the material; 0 where it lifts or holds still,
    which cuts nothing, however much work was done before.
    """
    b = wp.tid()
    o = knife.origin - cut_o[c]
    s, arm = _edge_at_bin(knife, o, cut_u[c], umin + (float(b) + 0.5) * dx)
    factor[b] = 0.0
    if wp.abs(s) > knife.half_length:
        return
    tangent = wp.normalize(knife.e_u + _edge_slope(knife, s) * knife.e_w)
    vel = knife.lin_vel + wp.cross(knife.ang_vel, arm)
    # The sliding speed's envelope: it rises at once and decays over SimConfig.slice_averaging.
    along = wp.abs(wp.dot(vel, tangent))
    if along >= slide[b]:
        slide[b] = along
    else:
        slide[b] = slide[b] + slide_alpha * (along - slide[b])
    push = -wp.dot(vel, _edge_normal(knife, s))
    if push <= 0.0:
        return
    f = 1.0
    if slice_push == 1:
        xi = wp.min(slide[b] / push, xi_max)
        f = 1.0 / (1.0 + xi * xi)
    factor[b] = f


@wp.kernel
def _crack_need(
    front: wp.array2d(dtype=float),
    top: wp.array(dtype=float),
    width: wp.array(dtype=float),
    knife: KnifeState,
    c: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    umin: float,
    dx: float,
    lead: float,
    board_z: float,
    factor: wp.array(dtype=float),
    fracture_energy: float,
    initiation_length: float,
    initiated: wp.array(dtype=int),
    need: wp.array(dtype=float),
    shell_t: float,
    shell_mul: float,
    shell_mode: int,
    sh_top_lo: wp.array(dtype=float),
    sh_bot_hi: wp.array(dtype=float),
    sh_bot_lo: wp.array(dtype=float),
):  # [shell toughness overlay] # [shell toughness 2 overlay]
    """Sums the fracture energy of the crack that would run from the front to its reach.

    Before the stroke's first crack, that of an initiation length of crack instead.
    """
    b = wp.tid()
    o = knife.origin - cut_o[c]
    s, arm = _edge_at_bin(knife, o, cut_u[c], umin + (float(b) + 0.5) * dx)
    if wp.abs(s) > knife.half_length or width[b] <= 0.0 or factor[b] <= 0.0:
        return
    if knife.origin[2] + arm[2] - board_z <= knife.pinch:  # [pinch overlay]
        return  # pinched against the board: parts for nothing (see _advance_crack)
    target = wp.dot(o + arm, cut_w[c]) - _crack_reach(knife, s, cut_u[c], cut_w[c], dx, lead)
    front_eff = wp.min(front[c, b], top[b])
    if target < front_eff:
        depth = front_eff - target
        if initiated[c] == 0:
            depth = initiation_length
        ov = float(0.0)  # [shell toughness overlay]
        if shell_t > 0.0:
            if shell_mode == 1:  # [shell toughness 2 overlay] 칸마다 껍질 입자가 차지한 높이 구간(윗 껍질 + 아래 껍질)
                lo = front_eff - depth
                ov = wp.max(0.0, wp.min(front_eff, top[b]) - wp.max(lo, sh_top_lo[b]))
                ov = ov + wp.max(0.0, wp.min(front_eff, sh_bot_hi[b]) - wp.max(lo, sh_bot_lo[b]))
            else:
                ov = wp.max(0.0, wp.min(front_eff, top[b]) - wp.max(front_eff - depth, top[b] - shell_t))
        wp.atomic_add(need, 0, fracture_energy * width[b] * (depth + (shell_mul - 1.0) * ov) * factor[b])


@wp.kernel
def _advance_crack(
    front: wp.array2d(dtype=float),
    top: wp.array(dtype=float),
    width: wp.array(dtype=float),
    knife: KnifeState,
    c: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    umin: float,
    dx: float,
    lead: float,
    board_z: float,
    factor: wp.array(dtype=float),
    initiation_length: float,
    work: wp.array(dtype=float),
    need: wp.array(dtype=float),
    initiated: wp.array(dtype=int),
    first_crack: wp.array(dtype=float),
    area_path: wp.array2d(dtype=float),
    saw_h: float,  # [saw-sever overlay]
    saw_need: wp.array2d(dtype=float),
    saw_travel: wp.array2d(dtype=float),
    dt: float,
):
    """Runs the crack as far as this step's work on the intact material pays for.

    ``area_path`` (instrumentation) gets the crack area each front move adds: column 0 for the energy
    balance (initiation included), column 1 for the pinch branch below the board.
    """
    b = wp.tid()
    o = knife.origin - cut_o[c]
    s, arm = _edge_at_bin(knife, o, cut_u[c], umin + (float(b) + 0.5) * dx)
    if wp.abs(s) > knife.half_length:
        return
    w_edge = wp.dot(o + arm, cut_w[c])
    # The last layer pinched between the edge and the board parts as well.
    gap = knife.origin[2] + arm[2] - board_z
    if gap <= knife.pinch:  # [pinch overlay]
        if w_edge < front[c, b]:
            # Well below the board: the nodes just under it still carry mass from the bottom
            # layer, and a front level with them would leave the pieces bonded there.
            area_before = _bin_area(width[b], top[b], front[c, b], board_z - cut_o[c][2])
            if saw_h > 0.0 and saw_need[c, b] > 0.0:  # [saw-sever overlay] 도마 위 saw_h 층은 날이 그 안에서 날 방향으로 saw_need 미끄러진 뒤에야 갈림
                bw = board_z - cut_o[c][2]
                front[c, b] = wp.min(front[c, b], bw + saw_h)
                wp.atomic_add(area_path, c, 1, _bin_area(width[b], top[b], front[c, b], bw) - area_before)
                if gap < saw_h:
                    tangent = wp.normalize(knife.e_u + _edge_slope(knife, s) * knife.e_w)
                    vel = knife.lin_vel + wp.cross(knife.ang_vel, arm)
                    saw_travel[c, b] = saw_travel[c, b] + wp.abs(wp.dot(vel, tangent)) * dt
                if saw_travel[c, b] >= saw_need[c, b] and w_edge < front[c, b]:
                    area_before = _bin_area(width[b], top[b], front[c, b], bw)
                    front[c, b] = wp.min(front[c, b], w_edge - gap - 3.0 * dx)
                    wp.atomic_add(area_path, c, 3, _bin_area(width[b], top[b], front[c, b], bw) - area_before)
                return
            front[c, b] = wp.min(front[c, b], w_edge - gap - 3.0 * dx)
            wp.atomic_add(area_path, c, 1, _bin_area(width[b], top[b], front[c, b], board_z - cut_o[c][2]) - area_before)
        return
    if width[b] <= 0.0 or factor[b] <= 0.0 or need[0] <= 0.0:
        return
    target = w_edge - _crack_reach(knife, s, cut_u[c], cut_w[c], dx, lead)
    front_eff = wp.min(front[c, b], top[b])
    if target >= front_eff:
        return
    if initiated[c] == 0:
        # The material first gives way once the push has paid for an initiation length of
        # crack, which opens at once; until then the knife only presses.
        if work[0] < need[0]:
            return
        # How deep the edge's lowest point in the material had pressed when it gave way.
        wp.atomic_min(first_crack, c, w_edge)
        area_before = _bin_area(width[b], top[b], front[c, b], board_z - cut_o[c][2])
        front[c, b] = wp.max(target, front_eff - initiation_length)
        wp.atomic_add(area_path, c, 0, _bin_area(width[b], top[b], front[c, b], board_z - cut_o[c][2]) - area_before)
        return
    # Every bin the edge presses into goes the same fraction of its way: the edge is one blade.
    f = wp.min(1.0, work[0] / need[0])
    area_before = _bin_area(width[b], top[b], front[c, b], board_z - cut_o[c][2])
    front[c, b] = front_eff - f * (front_eff - target)
    wp.atomic_add(area_path, c, 0, _bin_area(width[b], top[b], front[c, b], board_z - cut_o[c][2]) - area_before)


@wp.kernel
def _settle_crack_work(
    work: wp.array(dtype=float), need: wp.array(dtype=float), initiated: wp.array(dtype=int), c: int,
    ledger: wp.array2d(dtype=float), area_path: wp.array2d(dtype=float),
):
    """Settles the knife's work against the crack's need, and keeps the ledger of a cut (instrumentation).

    The columns of ``ledger[c]`` are named by ``LEDGER_NAMES``. The charge at the first crack (``spent_init``) is the
    need that crack was given, though where the blade is shallow the knife opens less than that: a side effect of the
    existing initiation rule (_crack_need charges the full initiation length in every bin), not a design choice. It
    is kept as it is here; the solver request's R9 is where it gets fixed. ``need_shortfall_stepsum`` adds up, step by
    step, the whole need left over, so it counts the same unfinished crack again at every step: a diagnostic, not an
    energy.
    """
    if need[0] > 0.0:
        ledger[c, 7] = ledger[c, 7] + 1.0
        ledger[c, 9] = ledger[c, 9] + wp.min(work[0] / need[0], 1.0)
        if work[0] < need[0]:
            ledger[c, 8] = ledger[c, 8] + 1.0
    ledger[c, 10] = need[0]
    if need[0] > 0.0 and (initiated[c] == 1 or work[0] >= need[0]):
        # Spent on the crack. Work beyond what it needed went into pressing and is not kept:
        # banked, it would let the knife cut on later with no push at all.
        if initiated[c] == 0:
            # The first crack pays its need; the push beyond that is discarded like any other. The knife's
            # area before the first crack is zero, so the area now is the area the first crack opened.
            ledger[c, 0] = ledger[c, 0] + need[0]
            ledger[c, 5] = ledger[c, 5] + need[0]
            ledger[c, 1] = ledger[c, 1] + wp.max(work[0] - need[0], 0.0)
            ledger[c, 4] = ledger[c, 4] + work[0]
            ledger[c, 11] = area_path[c, 0]
        else:
            ledger[c, 0] = ledger[c, 0] + wp.min(work[0], need[0])
            ledger[c, 6] = ledger[c, 6] + wp.min(work[0], need[0])
            ledger[c, 1] = ledger[c, 1] + wp.max(work[0] - need[0], 0.0)
            ledger[c, 2] = ledger[c, 2] + wp.max(need[0] - work[0], 0.0)
        initiated[c] = 1
        work[0] = 0.0
    elif need[0] <= 0.0:
        # Nothing to cut (the edge is off the material, or lifting): this pressing pays for nothing.
        ledger[c, 3] = ledger[c, 3] + work[0]
        work[0] = 0.0
    need[0] = 0.0


@wp.kernel
def _ligament_load(
    grid_m: wp.array4d(dtype=float),
    grid_v: wp.array4d(dtype=wp.vec3),
    pair_a: wp.array(dtype=int),
    pair_b: wp.array(dtype=int),
    pair_cut: wp.array(dtype=int),
    pair_side: wp.array(dtype=int),
    n_pairs: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_v: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    front: wp.array2d(dtype=float),
    umin: float,
    nbins: int,
    dx: float,
    dt: float,
    lig_n: wp.array2d(dtype=float),
    lig_nw: wp.array2d(dtype=float),
    lig_top: wp.array2d(dtype=float),
):
    """Sums, per crack-front bin, the force the bond below each front carries across its cut.

    It is the impulse _grid_update's merge is about to give the two fields at each bonded node,
    over dt, along the cut's normal: positive where the bond holds the sides together. Summed
    with its moment, it is the tension and bending that the uncut ligament transmits.
    """
    i, j, k = wp.tid()
    xi = wp.vec3(float(i), float(j), float(k)) * dx
    for q in range(n_pairs):
        a = pair_a[q]
        b = pair_b[q]
        ma = grid_m[a, i, j, k]
        mb = grid_m[b, i, j, k]
        if ma > MASS_EPS and mb > MASS_EPS:
            c = pair_cut[q]
            rc = xi - cut_o[c]
            bb = int(wp.floor((wp.dot(rc, cut_u[c]) - umin) / dx))
            if bb >= 0 and bb < nbins:
                w = wp.dot(rc, cut_w[c])
                if w < front[c, bb]:
                    # Gravity reaches both fields alike and drops out of the difference.
                    rel = grid_v[a, i, j, k] / ma - grid_v[b, i, j, k] / mb
                    f = -float(pair_side[q]) * wp.dot(rel, cut_v[c]) * (ma * mb / (ma + mb)) / dt
                    wp.atomic_add(lig_n, c, bb, f)
                    wp.atomic_add(lig_nw, c, bb, f * w)
                    wp.atomic_max(lig_top, c, bb, w)


@wp.kernel
def _tip_opening(
    x: wp.array(dtype=wp.vec3),
    x0: wp.array(dtype=wp.vec3),
    piece: wp.array(dtype=int),
    field_cut_side: wp.array2d(dtype=int),
    cut_live: wp.array(dtype=int),
    n_cuts: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_v: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    front: wp.array2d(dtype=float),
    umin: float,
    nbins: int,
    dx: float,
    layer: float,
    open_sum: wp.array3d(dtype=float),
    open_cnt: wp.array3d(dtype=float),
):
    """Sums, per bin, how far each face of an unfinished cut moved along its normal just above the front.

    The faces are the particles that started within ``layer`` of the plane, one particle layer
    on each side; the difference of the two sides' mean displacements is the crack's opening
    next to its tip.
    """
    p = wp.tid()
    f = piece[p]
    xp = x[p]
    for c in range(n_cuts):
        s = field_cut_side[f, c]
        if s == 0 or cut_live[c] == 0:
            continue
        if wp.abs(wp.dot(x0[p] - cut_o[c], cut_v[c])) >= layer:
            continue
        rel = xp - cut_o[c]
        b = int(wp.floor((wp.dot(rel, cut_u[c]) - umin) / dx))
        if b < 0 or b >= nbins:
            continue
        fr = front[c, b]
        w = wp.dot(rel, cut_w[c])
        if fr < 0.5 * NO_CRACK and w >= fr and w < fr + dx:
            k = 0
            if s > 0:
                k = 1
            wp.atomic_add(open_sum, c, b, k, wp.dot(xp - x0[p], cut_v[c]))
            wp.atomic_add(open_cnt, c, b, k, 1.0)


@wp.func
def _knife_cutting_bin(
    knife: KnifeState,
    active_cut: int,
    c: int,
    b: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    umin: float,
    dx: float,
    fr: float,
):
    """Whether the knife's edge is at bin b's crack tip and moving into the material."""
    if knife.enabled == 0 or c != active_cut:
        return False
    denom = wp.dot(knife.e_u, cut_u[c])
    if wp.abs(denom) < 1.0e-6:
        return False
    o = knife.origin - cut_o[c]
    s = (umin + (float(b) + 0.5) * dx - wp.dot(o, cut_u[c])) / denom
    if wp.abs(s) > knife.half_length:
        return False
    arm = s * knife.e_u + _edge_w(knife, s) * knife.e_w
    if wp.dot(o + arm, cut_w[c]) - fr > knife.dilation + 2.0 * dx:
        return False  # the edge is up in the open slit, clear of the tip
    vel = knife.lin_vel + wp.cross(knife.ang_vel, arm)
    normal = wp.normalize(knife.e_w - _edge_slope(knife, s) * knife.e_u)
    return -wp.dot(vel, normal) > 0.0


@wp.kernel
def _tear(
    front: wp.array2d(dtype=float),
    front_prev: wp.array2d(dtype=float),
    lig_n: wp.array2d(dtype=float),
    lig_nw: wp.array2d(dtype=float),
    lig_top: wp.array2d(dtype=float),
    open_sum: wp.array3d(dtype=float),
    open_cnt: wp.array3d(dtype=float),
    cut_live: wp.array(dtype=int),
    cut_board: wp.array(dtype=float),
    nbins: int,
    dx: float,
    dt: float,
    strength: float,
    critical_opening: float,
    hold: float,
    clock: wp.array2d(dtype=float),
    front_seen: wp.array2d(dtype=float),
    open_ref: wp.array2d(dtype=float),
    knife: KnifeState,
    active_cut: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    umin: float,
    area_path: wp.array2d(dtype=float),
    cut_bin_top: wp.array2d(dtype=float),
    cut_bin_width: wp.array2d(dtype=float),
    board_z: float,
):
    """Tears the uncut ligament down by one cell where it is pulled open harder than the tofu holds.

    Two ways, as a cohesive crack with a linear softening law fails: the opening stress at the
    crack tip reaches the tensile strength, or the crack faces next to the tip have opened
    further than the opening at which that law carries nothing. The stress is the ligament's
    tension and bending (``_ligament_load``) by beam theory, over a ligament from the board to
    half a cell above its highest bonded node. The opening is ``_tip_opening``'s; it is needed
    because a multi-field crack tip gives too easily: the faces in the cell above it open with
    little strain in the bonded cell below, so a blade levering the faces apart right over the
    tip opens them by millimetres while the ligament's stress stays low. It counts from the
    narrowest the faces have been since the front reached its cell: a blade dilated to the grid
    leaves a kerf behind it (around a millimetre at 4 mm cells) that a real edge does not.

    A bin more than a cell behind every neighbour that has material is a bridge one cell wide,
    which takes its neighbours' load as well, and tears too. Without this, bins left behind by
    the scatter of a coarse grid's per-bin loads stood as columns between torn-through bins and
    held the pieces together.

    Where the knife's edge is pushing into the material at the crack tip, the knife's own
    criterion runs the crack (_advance_crack), and the ligament waits: the push of a blade
    dilated to the grid wedges the tip open far more than a real edge does, and with tougher
    tofu that tore the ligament a cell ahead of the knife and took the cutting force with it.

    A crack runs no faster than about the Rayleigh wave speed, so the front drops only after the
    tip has been overloaded for ``hold``, the time such a crack takes to cross a cell.
    """
    c, b = wp.tid()
    if cut_live[c] == 0:
        return
    top = lig_top[c, b]
    wb = cut_board[c]
    if front[c, b] >= 0.5 * NO_CRACK:
        # No crack here to extend: tearing runs a slit deeper, it does not start one.
        clock[c, b] = 0.0
        return
    if _knife_cutting_bin(knife, active_cut, c, b, cut_o, cut_u, cut_w, umin, dx, front[c, b]):
        clock[c, b] = 0.0
        return
    if top < -0.5 * NO_CRACK:
        clock[c, b] = 0.0
        if open_cnt[c, b, 0] + open_cnt[c, b, 1] > 0.0 and front[c, b] > wb - 1.5 * dx:
            # Material at the crack front but no node below it shared by both sides: the sides
            # have already come apart here. Record it, so that cut_complete agrees.
            area_before = _bin_area(cut_bin_width[c, b], cut_bin_top[c, b], front[c, b], board_z - cut_o[c][2])
            front[c, b] = wb - 3.0 * dx
            wp.atomic_add(area_path, c, 2, _bin_area(cut_bin_width[c, b], cut_bin_top[c, b], front[c, b], board_z - cut_o[c][2]) - area_before)
        return
    t = wp.max(top + 0.5 * dx - wb, 0.5 * dx)
    n = lig_n[c, b]
    m = lig_nw[c, b] - n * (wb + 0.5 * t)
    sigma = n / (dx * t) + 6.0 * m / (dx * t * t)
    if front[c, b] != front_seen[c, b]:
        # The front moved here (the knife, or a tear): the faces next to it are new.
        front_seen[c, b] = front[c, b]
        open_ref[c, b] = NO_CRACK
    opening = float(0.0)
    if open_cnt[c, b, 0] > 0.0 and open_cnt[c, b, 1] > 0.0:
        now = open_sum[c, b, 1] / open_cnt[c, b, 1] - open_sum[c, b, 0] / open_cnt[c, b, 0]
        open_ref[c, b] = wp.min(open_ref[c, b], now)
        opening = now - open_ref[c, b]
    # Neighbours with material: still bonded, or torn through (front under the board).
    neighbours = int(0)
    lower = int(0)
    for k in range(2):
        nb = b - 1 + 2 * k
        if nb >= 0 and nb < nbins:
            fn = front_prev[c, nb]
            if lig_top[c, nb] > -0.5 * NO_CRACK or fn < wb - 1.5 * dx:
                neighbours = neighbours + 1
                if fn < front_prev[c, b] - 1.5 * dx:
                    lower = lower + 1
    bridge = neighbours > 0 and lower == neighbours
    if sigma < strength and opening < critical_opening and not bridge:
        clock[c, b] = 0.0
        return
    clock[c, b] = clock[c, b] + dt
    if clock[c, b] < hold:
        return
    clock[c, b] = 0.0
    # Unbond the highest bonded row (bonding is strictly below the front).
    new_front = wp.min(front[c, b] - dx, top)
    if top - dx < wb - 0.25 * dx:
        # What was left is the row under the board, which holds the bottom layer: that parts as
        # well, with the front well below the board as the knife leaves it (_advance_crack).
        new_front = wb - 3.0 * dx
    area_before = _bin_area(cut_bin_width[c, b], cut_bin_top[c, b], front[c, b], board_z - cut_o[c][2])
    front[c, b] = new_front
    wp.atomic_add(area_path, c, 2, _bin_area(cut_bin_width[c, b], cut_bin_top[c, b], front[c, b], board_z - cut_o[c][2]) - area_before)


@wp.kernel
def _board_touch(x: wp.array(dtype=wp.vec3), piece: wp.array(dtype=int), inv_dx: float, zmax: float,
                 minz: wp.array3d(dtype=float), nx: int, ny: int):
    # [board-contact overlay] 조각(field)·격자 열(i, j)마다 그 열에 이어진(이차 B-스플라인 3칸) 입자 중 가장 낮은 높이
    p = wp.tid()
    xp = x[p]
    if xp[2] < zmax:
        bx = int(wp.floor(xp[0] * inv_dx - 0.5))
        by = int(wp.floor(xp[1] * inv_dx - 0.5))
        f = piece[p]
        for di in range(3):
            for dj in range(3):
                ii = bx + di
                jj = by + dj
                if ii >= 0 and ii < nx and jj >= 0 and jj < ny:
                    wp.atomic_min(minz, f, ii, jj, xp[2])


@wp.func
def _blade_side(g: wp.vec3, e_v: wp.vec3):
    # [blade-split overlay] 조각 면이 칼 면 법선 쪽을 확실히 향하면 +1/−1, 아니면 0
    gl = wp.length(g)
    c = float(0.0)
    if gl > 1.0e-12:
        c = wp.dot(g, e_v) / gl
    side = int(0)
    if c > 0.5:
        side = 1
    if c < -0.5:
        side = -1
    return side


@wp.kernel
def _knife_side_p2g(x: wp.array(dtype=wp.vec3), piece: wp.array(dtype=int), field_side: wp.array(dtype=int), knife: KnifeState,
                    reach: float, inv_dx: float, side_acc: wp.array4d(dtype=float), side_w: wp.array4d(dtype=float)):
    # [knife-side overlay] 조각·격자점마다 그 점에 질량을 준 입자(칼 면에서 reach 안)가 칼 면 어느 쪽인지(가중치 합).
    # 칼날 두께 밖 입자는 실제 쪽, 칼날 속 입자는 그 조각의 쪽(field_side)으로 센다 — 칼날 속 입자가 중심면을 조금 넘었다고 쪽이 뒤집혀
    # 칼이 그 질량을 반대쪽으로 더 밀어 얇은 조각이 칼날을 통과한 것 막기(11-13 reports/36 normal_3_4_6_10 첫 판).
    p = wp.tid()
    xp = x[p]
    r = xp - knife.origin
    d = wp.dot(r, knife.e_v)
    if wp.abs(d) <= reach:
        f = piece[p]
        sgn = float(1.0)
        if d < 0.0:
            sgn = -1.0
        ku_p = wp.dot(r, knife.e_u)
        ep_ = _edge_w(knife, ku_p)
        kw_p = wp.dot(r, knife.e_w) - ep_
        if kw_p >= 0.0 and kw_p <= _spine_w(knife, ku_p) - ep_ and wp.abs(ku_p) <= knife.half_length and field_side[f] != 0:
            sgn = float(field_side[f])
        gx = xp * inv_dx
        bx = int(wp.floor(gx[0] - 0.5))
        by = int(wp.floor(gx[1] - 0.5))
        bz = int(wp.floor(gx[2] - 0.5))
        fx = gx[0] - float(bx)
        fy = gx[1] - float(by)
        fz = gx[2] - float(bz)
        for i in range(3):
            wx = _bspline(fx, i)
            for j in range(3):
                wy = _bspline(fy, j)
                for kk in range(3):
                    w = wx * wy * _bspline(fz, kk)
                    wp.atomic_add(side_acc, f, bx + i, by + j, bz + kk, w * sgn)
                    wp.atomic_add(side_w, f, bx + i, by + j, bz + kk, w)


@wp.kernel
def _clear_side(side_acc: wp.array4d(dtype=float), side_w: wp.array4d(dtype=float)):
    f, i, j, k = wp.tid()
    side_acc[f, i, j, k] = 0.0
    side_w[f, i, j, k] = 0.0


@wp.func
def _node_side(acc: float, w: float, fallback: int):
    # [knife-side overlay] 모은 쪽 평균이 ±0.5 를 넘으면 그 쪽, 아니면 fallback
    side = fallback
    if w > 1.0e-6:
        m = acc / w
        if m > 0.5:
            side = 1
        if m < -0.5:
            side = -1
    return side


@wp.kernel
def _clear_xm(grid_xm: wp.array4d(dtype=wp.vec3)):  # [gap-contact overlay]
    f, i, j, k = wp.tid()
    grid_xm[f, i, j, k] = wp.vec3(0.0)


@wp.kernel
def _xm_p2g(x: wp.array(dtype=wp.vec3), piece: wp.array(dtype=int), pmass: float, dx: float,
            grid_xm: wp.array4d(dtype=wp.vec3)):  # [gap-contact overlay] 합 w m (x_p − x_i): 질량으로 나누면 격자점에서 그 조각 질량 중심까지
    p = wp.tid()
    inv_dx = 1.0 / dx
    xp = x[p]
    f = piece[p]
    gx = xp * inv_dx
    bx = int(wp.floor(gx[0] - 0.5))
    by = int(wp.floor(gx[1] - 0.5))
    bz = int(wp.floor(gx[2] - 0.5))
    fx = gx[0] - float(bx)
    fy = gx[1] - float(by)
    fz = gx[2] - float(bz)
    for i in range(3):
        wx = _bspline(fx, i)
        for j in range(3):
            wy = _bspline(fy, j)
            for kk in range(3):
                wz = _bspline(fz, kk)
                rel = wp.vec3(fx - float(i), fy - float(j), fz - float(kk)) * dx
                wp.atomic_add(grid_xm, f, bx + i, by + j, bz + kk, (wx * wy * wz * pmass) * rel)


@wp.kernel
def _reside(x: wp.array(dtype=wp.vec3), piece: wp.array(dtype=int), pminus: wp.array(dtype=int), pplus: wp.array(dtype=int),
            c: int, cut_o: wp.array(dtype=wp.vec3), cut_u: wp.array(dtype=wp.vec3), cut_v: wp.array(dtype=wp.vec3),
            cut_w: wp.array(dtype=wp.vec3), front: wp.array2d(dtype=float), umin: float, nbins: int, dx: float):  # [reside overlay]
    p = wp.tid()
    f = piece[p]
    mi = pminus[f]
    pl = pplus[f]
    if mi < 0:
        return
    rc = x[p] - cut_o[c]
    bb = int(wp.floor((wp.dot(rc, cut_u[c]) - umin) / dx))
    if bb < 0 or bb >= nbins:
        return
    if wp.dot(rc, cut_w[c]) >= front[c, bb]:
        return
    if wp.dot(rc, cut_v[c]) >= 0.0:
        piece[p] = pl
    else:
        piece[p] = mi


@wp.kernel
def _grid_update(
    grid_m: wp.array4d(dtype=float),
    grid_v: wp.array4d(dtype=wp.vec3),
    grid_g: wp.array4d(dtype=wp.vec3),
    n_fields: int,
    dx: float,
    dt: float,
    gravity: wp.vec3,
    pair_a: wp.array(dtype=int),
    pair_b: wp.array(dtype=int),
    pair_cut: wp.array(dtype=int),
    n_pairs: int,
    cut_o: wp.array(dtype=wp.vec3),
    cut_u: wp.array(dtype=wp.vec3),
    cut_w: wp.array(dtype=wp.vec3),
    front: wp.array2d(dtype=float),
    umin: float,
    nbins: int,
    knife: KnifeState,
    active_cut: int,
    field_side: wp.array(dtype=int),
    contact_mu: float,
    board_k: int,
    board_mu: float,
    nx: int,
    ny: int,
    nz: int,
    knife_impulse: wp.array(dtype=wp.vec3),
    knife_moment: wp.array(dtype=wp.vec3),
    crack_work: wp.array(dtype=float),
    kind_work: wp.array(dtype=float),
    kind_impulse: wp.array(dtype=wp.vec3),
    kind_side: wp.array(dtype=float),
    face_min: wp.array4d(dtype=float),
    face_on: int,
    board_minz: wp.array3d(dtype=float),  # [board-contact overlay]
    board_z: float,
    board_tol: float,
    blade_split: int,  # [blade-split overlay]
    side_acc: wp.array4d(dtype=float),  # [knife-side overlay]
    side_w: wp.array4d(dtype=float),
    knife_side: int,
    field_member: wp.array(dtype=int),
    gap_on: int,  # [gap-contact overlay]
    grid_xm: wp.array4d(dtype=wp.vec3),
    gap_c: float,
    face_tan: int,  # [face-tangent overlay]
    face_zone: float,
    face_cos: float,
    kerf_slip: int,  # [kerf-slip overlay]
    kerf_depth: float,
    kerf_w: float,
):
    """Instrumentation: ``kind_*`` take, per node kind, the knife's work sum(dp . v_knife), impulse sum(dp) and
    side impulse sum(|dp . e_v|). Kind 0: the edge's nose (separated == 0, kw < 0), 1: its belly
    (separated == 0, kw >= 0), 2: a face of a crack (separated == 1). They only read the physics."""
    i, j, k = wp.tid()
    m_total = float(0.0)
    p_total = wp.vec3(0.0)
    present = int(0)
    for f in range(n_fields):
        m = grid_m[f, i, j, k]
        if m > MASS_EPS:
            vel = grid_v[f, i, j, k] / m + dt * gravity
            grid_v[f, i, j, k] = vel
            m_total = m_total + m
            p_total = p_total + m * vel
            present = present + 1
    if present == 0:
        return
    xi = wp.vec3(float(i), float(j), float(k)) * dx

    if present > 1:
        # Pieces split by a cut are still one material below that cut's crack front.
        bonded = int(0)
        for q in range(n_pairs):
            a = pair_a[q]
            b = pair_b[q]
            ma = grid_m[a, i, j, k]
            mb = grid_m[b, i, j, k]
            if ma > MASS_EPS and mb > MASS_EPS:
                c = pair_cut[q]
                rc = xi - cut_o[c]
                bb = int(wp.floor((wp.dot(rc, cut_u[c]) - umin) / dx))
                fr = NO_CRACK
                if bb >= 0 and bb < nbins:
                    fr = front[c, bb]
                if wp.dot(rc, cut_w[c]) < fr:
                    vcm = (ma * grid_v[a, i, j, k] + mb * grid_v[b, i, j, k]) / (ma + mb)
                    grid_v[a, i, j, k] = vcm
                    grid_v[b, i, j, k] = vcm
                    bonded = bonded | (1 << a) | (1 << b)
        # Everything else touching here is in frictional, separable contact.
        vcm_all = p_total / m_total
        # [blade-split overlay] 칼날 판 안이고 칼 양쪽에 조각이 다 있으면 쪽마다 따로 맞닿음(칼 너머 조각끼리는 안 밀음)
        slab = int(0)
        m_pos = float(0.0)
        p_pos = wp.vec3(0.0)
        m_neg = float(0.0)
        p_neg = wp.vec3(0.0)
        n_pos = int(0)
        n_neg = int(0)
        g_all = wp.vec3(0.0)  # [gap-contact overlay]
        xm_all = wp.vec3(0.0)
        g_pos = wp.vec3(0.0)
        xm_pos = wp.vec3(0.0)
        g_neg = wp.vec3(0.0)
        xm_neg = wp.vec3(0.0)
        if gap_on == 1:
            for f in range(n_fields):
                if grid_m[f, i, j, k] > MASS_EPS:
                    g_all = g_all + grid_g[f, i, j, k]
                    xm_all = xm_all + grid_xm[f, i, j, k]
        face_t = int(0)  # [face-tangent overlay] 이 격자점이 칼 날 면 face_zone 안인가
        if gap_on == 1 and face_tan == 1 and knife.enabled == 1:
            rf = xi - knife.origin
            kuf = wp.dot(rf, knife.e_u)
            ef = _edge_w(knife, kuf)
            kwf = wp.dot(rf, knife.e_w) - ef
            kvf = wp.dot(rf, knife.e_v)
            if wp.abs(kuf) <= knife.half_length and kwf >= 0.0 and kwf <= _spine_w(knife, kuf) - ef:
                if wp.abs(kvf) - _half_thickness(knife, kwf) <= face_zone:
                    face_t = 1
        mu_c = contact_mu  # [kerf-slip overlay] 날 끝 바로 아래 틈이면 조각끼리 미끄럼 마찰 0, 법선은 칼 평면 법선
        kerf_n = int(0)
        if kerf_slip == 1 and knife.enabled == 1:
            rk = xi - knife.origin
            kuk = wp.dot(rk, knife.e_u)
            kwk = wp.dot(rk, knife.e_w) - _edge_w(knife, kuk)
            if wp.abs(kuk) <= knife.half_length and kwk < 0.0 and kwk >= -kerf_depth:
                if wp.abs(wp.dot(rk, knife.e_v)) <= 0.5 * knife.edge_thickness + kerf_w:
                    mu_c = 0.0
                    kerf_n = 1
        if blade_split == 1 and knife.enabled == 1:
            rb = xi - knife.origin
            kub = wp.dot(rb, knife.e_u)
            eb = _edge_w(knife, kub)
            kwb = wp.dot(rb, knife.e_w) - eb
            kvb = wp.dot(rb, knife.e_v)
            if wp.abs(kub) <= knife.half_length and kwb >= 0.0 and kwb <= _spine_w(knife, kub) - eb:
                if wp.abs(kvb) <= _half_thickness(knife, kwb) + 2.0 * dx:
                    for f in range(n_fields):
                        m = grid_m[f, i, j, k]
                        if m > MASS_EPS:
                            gs = _blade_side(grid_g[f, i, j, k], knife.e_v)
                            if knife_side == 1:  # [knife-side overlay]
                                gs = _node_side(side_acc[f, i, j, k], side_w[f, i, j, k], 0)
                            if gs >= 0:
                                m_pos = m_pos + m
                                p_pos = p_pos + m * grid_v[f, i, j, k]
                                if gap_on == 1:  # [gap-contact overlay]
                                    g_pos = g_pos + grid_g[f, i, j, k]
                                    xm_pos = xm_pos + grid_xm[f, i, j, k]
                            if gs <= 0:
                                m_neg = m_neg + m
                                p_neg = p_neg + m * grid_v[f, i, j, k]
                                if gap_on == 1:  # [gap-contact overlay]
                                    g_neg = g_neg + grid_g[f, i, j, k]
                                    xm_neg = xm_neg + grid_xm[f, i, j, k]
                            if gs == 1:
                                n_pos = n_pos + 1
                            if gs == -1:
                                n_neg = n_neg + 1
                    if n_pos > 0 and n_neg > 0:
                        slab = 1
        for f in range(n_fields):
            m = grid_m[f, i, j, k]
            if m > MASS_EPS and (bonded & (1 << f)) == 0:
                g = grid_g[f, i, j, k]
                gl = wp.length(g)
                if gl > 1.0e-12:
                    nrm = g / gl
                    vel = grid_v[f, i, j, k]
                    dv = vel - vcm_all
                    gs_f = int(0)  # [gap-contact overlay]
                    if slab == 1:  # [blade-split overlay]
                        gs = _blade_side(g, knife.e_v)
                        if knife_side == 1:  # [knife-side overlay]
                            gs = _node_side(side_acc[f, i, j, k], side_w[f, i, j, k], 0)
                        if gs == 1:
                            dv = vel - p_pos / m_pos
                        if gs == -1:
                            dv = vel - p_neg / m_neg
                        gs_f = gs
                    if gap_on == 1:  # [gap-contact overlay] 나머지 조각들(칼날 판 안이면 칼 같은 쪽만)과의 법선·틈
                        xf = grid_xm[f, i, j, k]
                        go = g_all - g
                        xo = xm_all - xf
                        mo = m_total - m
                        if gs_f == 1:
                            go = g_pos - g
                            xo = xm_pos - xf
                            mo = m_pos - m
                        if gs_f == -1:
                            go = g_neg - g
                            xo = xm_neg - xf
                            mo = m_neg - m
                        if mo > MASS_EPS:
                            gd = g - go
                            gdl = wp.length(gd)
                            if gdl > 1.0e-12:
                                nrm = gd / gdl
                            if wp.dot(xo / mo - xf / m, nrm) > gap_c * dx:
                                nrm = wp.vec3(0.0)
                            if face_t == 1:  # [face-tangent overlay] 칼 면 가까이: 칼 면을 따라서만 민다
                                nve = wp.dot(nrm, knife.e_v)
                                if wp.abs(nve) < face_cos:
                                    nt = nrm - nve * knife.e_v
                                    ntl = wp.length(nt)
                                    if ntl > 1.0e-6:
                                        nrm = nt / ntl
                        else:
                            nrm = wp.vec3(0.0)
                    if kerf_n == 1:  # [kerf-slip overlay] 날 끝 아래 틈: 칼 평면을 가로지르는 맞닿음은 법선을 ±e_v 로
                        nve_k = wp.dot(nrm, knife.e_v)
                        if nve_k > 0.3:
                            nrm = knife.e_v
                        if nve_k < -0.3:
                            nrm = -knife.e_v
                    vn = wp.dot(dv, nrm)
                    if vn > 0.0:
                        vt = dv - vn * nrm
                        vtl = wp.length(vt)
                        vel = vel - vn * nrm
                        if vtl > 1.0e-12:
                            vel = vel - wp.min(1.0, mu_c * vn / vtl) * vt  # [kerf-slip overlay]
                        grid_v[f, i, j, k] = vel

    if knife.enabled == 1:
        r = xi - knife.origin
        ku = wp.dot(r, knife.e_u)
        kv = wp.dot(r, knife.e_v)
        edge = _edge_w(knife, ku)
        kw = wp.dot(r, knife.e_w) - edge  # height above the local edge
        reach = knife.dilation + dx
        near = wp.abs(ku) <= knife.half_length + dx and kw <= _spine_w(knife, ku) - edge + dx and kw >= -reach
        if near and wp.abs(kv) <= knife.spine_thickness + reach:
            kvel = knife.lin_vel + wp.cross(knife.ang_vel, r)
            separated = int(0)
            if active_cut >= 0:
                rc = xi - cut_o[active_cut]
                bb = int(wp.floor((wp.dot(rc, cut_u[active_cut]) - umin) / dx))
                if bb >= 0 and bb < nbins:
                    if wp.dot(rc, cut_w[active_cut]) > front[active_cut, bb]:
                        separated = 1
            for f in range(n_fields):
                m = grid_m[f, i, j, k]
                if m > MASS_EPS:
                    s = int(0)
                    if active_cut >= 0:
                        s = field_side[f]
                        if knife_side == 1:  # [knife-side overlay] 이 격자점에서 이 조각 입자가 있는 쪽(애매하면 격자점의 쪽)
                            node_s = int(1)
                            if kv < 0.0:
                                node_s = -1
                            s = _node_side(side_acc[f, i, j, k], side_w[f, i, j, k], node_s)
                    hit = int(0)
                    nrm = wp.vec3(0.0)
                    req = float(0.0)
                    sep_f = separated
                    if knife_side == 1 and field_member[f] == 0 and kw >= 0.0:  # [knife-side overlay] 이번 칼질이 안 가르는 조각
                        sep_f = 1
                    if sep_f == 1 and s != 0:
                        # Cracked here: each side meets the blade's face on its own side.
                        if face_on == 1:
                            # Subgrid: the face is the material's own (face_min, from _face_p2g), so the blade's real
                            # half-thickness meets it, not the node's position (see _face_touch).
                            side_idx = int(0)
                            if s > 0:
                                side_idx = 1
                            d_face = face_min[side_idx, i, j, k]
                            if d_face < 0.5e30:
                                # The stored value is the least of −δ_p (see _face_p2g). The node's own half-thickness
                                # turns it into the face distance that _face_touch and _face_required_at compare with h.
                                d_face = d_face + _half_thickness(knife, kw)
                            if _face_touch(knife, kv, kw, d_face, reach) == 1:
                                hit = 2
                                nrm = _face_normal(knife, float(s), kw)
                                req = _face_required_at(knife, r, _half_thickness(knife, kw), d_face, dx)
                        elif kw >= 0.0:
                            if float(s) * kv < _half_thickness(knife, kw):
                                hit = 1
                                nrm = float(s) * knife.e_v
                    else:
                        # Intact here: the blade is a dilated wedge with a rounded edge, and it
                        # pushes every field at a node the same way - by the node's side, not the
                        # field's. Pushing the two fields of one node apart would split intact
                        # tofu without the crack criterion ever being met.
                        side = 1.0
                        if kv < 0.0:
                            side = -1.0
                        if kw >= 0.0:
                            if wp.abs(kv) < _half_thickness(knife, kw) + knife.dilation:
                                hit = 1
                                nrm = side * knife.e_v
                        else:
                            d = wp.sqrt(kv * kv + kw * kw)
                            if d < 0.5 * knife.edge_thickness + knife.dilation:
                                hit = 1
                                nrm = (kv * knife.e_v + kw * knife.e_w) / wp.max(d, 1.0e-9)
                    if hit == 1:
                        vel = grid_v[f, i, j, k]
                        rel = vel - kvel
                        vn = wp.dot(rel, nrm)
                        if vn < 0.0:
                            relt = rel - vn * nrm
                            rtl = wp.length(relt)
                            if rtl > 1.0e-12:
                                relt = relt * wp.max(0.0, 1.0 - knife.friction * (-vn) / rtl)
                            nv = kvel + relt
                            dp = m * (nv - vel)
                            grid_v[f, i, j, k] = nv
                            wp.atomic_add(knife_impulse, 0, dp)
                            wp.atomic_add(knife_moment, 0, wp.cross(r, dp))
                            # Instrumentation: the same dp, sorted by kind of node (see _grid_update's docstring).
                            kind = 2
                            if separated == 0:
                                kind = 0
                                if kw >= 0.0:
                                    kind = 1
                            wp.atomic_add(kind_work, kind, wp.dot(dp, kvel))
                            wp.atomic_add(kind_impulse, kind, dp)
                            wp.atomic_add(kind_side, kind, wp.abs(wp.dot(dp, knife.e_v)))
                            if active_cut >= 0 and separated == 0:
                                # Work of the knife's push on material the crack has not reached:
                                # only along the edge's normal, as slicing is counted by xi.
                                en = _edge_normal(knife, ku)
                                wp.atomic_add(crack_work, 0, wp.dot(dp, en) * wp.dot(kvel, en))
                    if hit == 2:
                        # Subgrid push: the relative normal velocity goes to req, and friction acts on the impulse
                        # (req − vn). Kind 2 (a face of a crack), like the node push on a cracked face.
                        vel = grid_v[f, i, j, k]
                        nv = _face_push(vel, kvel, nrm, req, knife.friction)
                        dp = m * (nv - vel)
                        grid_v[f, i, j, k] = nv
                        wp.atomic_add(knife_impulse, 0, dp)
                        wp.atomic_add(knife_moment, 0, wp.cross(r, dp))
                        wp.atomic_add(kind_work, 2, wp.dot(dp, kvel))
                        wp.atomic_add(kind_impulse, 2, dp)
                        wp.atomic_add(kind_side, 2, wp.abs(wp.dot(dp, knife.e_v)))

    for f in range(n_fields):
        m = grid_m[f, i, j, k]
        if m > MASS_EPS:
            vel = grid_v[f, i, j, k]
            if k <= board_k and vel[2] < 0.0 and board_minz[f, i, j] < board_z + board_tol:  # [board-contact overlay]
                vn = -vel[2]
                vt = wp.vec3(vel[0], vel[1], 0.0)
                vtl = wp.length(vt)
                if vtl > 1.0e-12:
                    vt = vt * wp.max(0.0, 1.0 - board_mu * vn / vtl)
                vel = vt
            # Slip walls on the domain boundary, which the food should never reach.
            vx = vel[0]
            vy = vel[1]
            vz = vel[2]
            if i < 3:
                vx = wp.max(vx, 0.0)
            if i > nx - 4:
                vx = wp.min(vx, 0.0)
            if j < 3:
                vy = wp.max(vy, 0.0)
            if j > ny - 4:
                vy = wp.min(vy, 0.0)
            if k > nz - 4:
                vz = wp.min(vz, 0.0)
            grid_v[f, i, j, k] = wp.vec3(vx, vy, vz)


@wp.kernel
def _g2p(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    C: wp.array(dtype=wp.mat33),
    F: wp.array(dtype=wp.mat33),
    piece: wp.array(dtype=int),
    grid_v: wp.array4d(dtype=wp.vec3),
    dx: float,
    dt: float,
    lo: float,
    hi: wp.vec3,
    Fn: wp.array(dtype=wp.mat33),
    relax: float,
    viscoelastic: int,
):
    p = wp.tid()
    inv_dx = 1.0 / dx
    f = piece[p]
    xp = x[p]
    gx = xp * inv_dx
    bx = int(wp.floor(gx[0] - 0.5))
    by = int(wp.floor(gx[1] - 0.5))
    bz = int(wp.floor(gx[2] - 0.5))
    fx = gx[0] - float(bx)
    fy = gx[1] - float(by)
    fz = gx[2] - float(bz)
    nv = wp.vec3(0.0)
    nC = wp.mat33()
    for i in range(3):
        wx = _bspline(fx, i)
        for j in range(3):
            wy = _bspline(fy, j)
            for kk in range(3):
                weight = wx * wy * _bspline(fz, kk)
                gv = grid_v[f, bx + i, by + j, bz + kk]
                dpos = wp.vec3(float(i) - fx, float(j) - fy, float(kk) - fz) * dx
                nv = nv + weight * gv
                nC = nC + (4.0 * inv_dx * inv_dx * weight) * wp.outer(gv, dpos)
    v[p] = nv
    C[p] = nC
    xn = xp + dt * nv
    x[p] = wp.vec3(wp.clamp(xn[0], lo, hi[0]), wp.clamp(xn[1], lo, hi[1]), wp.clamp(xn[2], lo, hi[2]))
    step = wp.identity(n=3, dtype=float) + dt * nC
    F[p] = step @ F[p]
    if viscoelastic == 1:
        # Maxwell branch: deform with the material, then let the deviatoric log strain relax by
        # exp(-dt / tau), the exact decay of a linear Maxwell element over the step (as in
        # Fang et al., "Silly Rubber", SIGGRAPH 2019).
        U = wp.mat33()
        sig = wp.vec3()
        V = wp.mat33()
        wp.svd3(step @ Fn[p], U, sig, V)
        e0 = wp.log(wp.max(wp.abs(sig[0]), 1.0e-4))
        e1 = wp.log(wp.max(wp.abs(sig[1]), 1.0e-4))
        e2 = wp.log(wp.max(wp.abs(sig[2]), 1.0e-4))
        m = (e0 + e1 + e2) / 3.0
        s = wp.vec3(wp.exp((e0 - m) * relax), wp.exp((e1 - m) * relax), wp.exp((e2 - m) * relax))
        Fn[p] = U @ wp.diag(s) @ wp.transpose(V)


@wp.kernel
def _wall_band(x: wp.array(dtype=wp.vec3), lo: wp.vec3, hi: wp.vec3, flag: wp.array(dtype=int)):
    """Sets flag[0] when a particle lies in the wall band: within WALL_BAND_CELLS of a side or top face (not the board)."""
    p = wp.tid()
    xp = x[p]
    if xp[0] < lo[0] or xp[0] > hi[0] or xp[1] < lo[1] or xp[1] > hi[1] or xp[2] > hi[2]:
        wp.atomic_max(flag, 0, 1)


def crack_area_from_bins(front, top, width, board_w):
    """Crack area [m^2] of one cut from its bins: each bin's width times the crack's height above the board.

    Args:
        front: Crack-front height per bin, in the cut's frame (1000 where not cracked).
        top: Top of the material per bin, in the same frame.
        width: Material width per bin; a bin of zero width counts nothing.
        board_w: The board's height in the cut's frame, board_z - o_z.

    Returns:
        The area [m^2].
    """
    front = np.asarray(front, dtype=float)
    top = np.asarray(top, dtype=float)
    width = np.asarray(width, dtype=float)
    eff = np.maximum(np.minimum(front, top), board_w)
    height = np.maximum(top - eff, 0.0)
    return float(np.sum(np.where(width > 0.0, width * height, 0.0)))


@dataclass(frozen=True)
class SimConfig:
    """Discretisation settings.

    Attributes:
        dx: Grid spacing [m]. The cut face and the knife's dilated edge are about this coarse.
        particles_per_axis: Particles per cell along each axis.
        cfl: Fraction of the elastic wave crossing time used as the time step.
        side_margin: Empty space around the block in x and y [m].
        top_margin: Empty space above the block [m]; the knife hovers there.
        board_cells: Height of the cutting board above the grid floor, in cells.
        max_pieces: Most pieces the solver can track (at most 30).
        max_cuts: Most strokes the solver can track.
        max_pairs: Most bonded piece pairs.
        crack_lead: How far past the dilated edge the crack may run ahead of the knife, in cells.
        dilation: How far the blade is dilated where the material is intact, in cells.
        gravity: Gravitational acceleration [m/s^2].
        jitter: Random offset of the initial particles, as a fraction of their spacing.
        seed: Seed for that jitter.
        slice_push: Cut with less energy per area where the edge slides along itself (see the
            module docstring); False cuts every stroke with the full G_c.
        slice_averaging: Decay time of the edge's sliding-speed envelope [s]; longer than half
            a sawing stroke.
        slice_push_max: Largest slice-to-push ratio that counts (see the module docstring).
        tearing: Let the uncut ligament of a partly cut piece tear down where it is pulled open
            harder than ``SoftSolidMaterial.tensile_strength`` (see the module docstring); False
            grows cracks only under the knife.
        hold: How the block is held down. "none" presses nothing; "top_pressure" pushes the top skin
            down with ``hold_pressure``. "plate", "side_jig" and "board_adhesion" are reserved names
            for setups still to be decided: choosing one raises NotImplementedError.
        hold_pressure: Pressure on the top skin [Pa] for "top_pressure". None takes HOLD_KAPPA times
            the material's fast-load Young's modulus (HOLD_KAPPA: see the module constants).
        hold_band: Half-width [m] of the strip either side of the blade's plane that is not pressed while
            a knife is set (``set_knife``, hovering included); a metre value, not cells, so the strip does
            not move when the grid does. 0 (the default) presses the whole top skin. Research 2's runs
            (final_veg/solver/runs/setP, 2026-11-02) chose 0: zucchini's force ratio is 0.9446 at band 0 and
            0.8407 with a 1.5 dx strip. Negative values are refused.
        face_contact: How a cracked face meets the blade. "node" (the default) pushes a grid node that lies inside the
            blade's thickness, as before, byte for byte. "subgrid" meets the material instead: each side's face is the
            nearest particle surface of that side (see ``_face_p2g``), pushed out to the blade's real half-thickness
            along the blade's face normal (see ``_grid_update``).

            Known limit (R3, 2026-11-02): with the faces held laterally (domain walls at 2·dx on all four
            sides), the face force is not grid-converged once the blade opens the faces by about a millimetre
            per side: a 2 mm blade gave +83% from dx 2.5 to 1.25 mm and a 10 mm wedge +43% (with the particle
            layers next to the blade crushed at 1.25 mm). The 0.95 mm blade converged (−12% with walls, −19%
            pressed only), at about half of a confined elastic estimate. Pressed only, the 10 mm wedge gave
            +39% from how the halves tip late in the cut. Pressed only, a 2 mm blade converged as well (+16%
            face force, +0.8% mean Fz). Against rigid side walls the coarse grids are too soft: with the
            walls' inner edge held 1.25 mm inside the block at every grid (x walls only; the y walls 20 mm
            away, which needs a separate y margin the repository does not have), the 2 mm blade gave 3.8 /
            5.8 / 14.0 N at dx 2.5 / 1.67 / 1.25 mm, the last within a confined elastic estimate (12.9–14.6
            N), and the faces sit at the blade's half-thickness only at 1.25 mm (1.6× it at 2.5 mm).
    """

    dx: float = 2.5e-3
    particles_per_axis: int = 2
    cfl: float = 0.35
    side_margin: float = 0.02
    top_margin: float = 0.03
    board_cells: int = 4
    max_pieces: int = MAX_PIECES
    max_cuts: int = 16
    max_pairs: int = 512
    crack_lead: float = 0.25
    dilation: float = 0.75
    gravity: float = 9.81
    jitter: float = 0.1
    seed: int = 0
    slice_push: bool = True
    slice_averaging: float = 0.25
    slice_push_max: float = 2.0
    tearing: bool = True
    hold: str = "none"
    hold_pressure: float | None = None
    hold_band: float = 0.0
    face_contact: str = "node"


def _check_hold(hold: str, band: float) -> None:
    """Refuses a hold that the solver cannot build: the reserved names wait for the robot setup, others are typos,
    and a negative strip beside the blade has no meaning.

    Raises:
        NotImplementedError: For a reserved name.
        ValueError: For a name that is neither a mode nor reserved, or for a negative band.
    """
    if hold in HOLD_RESERVED:
        raise NotImplementedError("reserved: waiting for the robot setup decision")
    if hold not in HOLD_MODES:
        raise ValueError(f"unknown hold {hold!r}; use one of {', '.join(HOLD_MODES)}")
    if band < 0.0:
        raise ValueError(f"hold_band must not be negative, got {band!r} m")


def _check_face_contact(mode: str) -> None:
    """Refuses an unknown face contact mode (the choices are FACE_CONTACT_MODES).

    Raises:
        ValueError: For a mode that is not in FACE_CONTACT_MODES.
    """
    if mode not in FACE_CONTACT_MODES:
        raise ValueError(f"unknown face_contact {mode!r}; use one of {', '.join(FACE_CONTACT_MODES)}")


class MPMCuttingSim:
    """A block of soft solid on a cutting board, cut by a rigid knife.

    The block is axis-aligned and rests on a board at ``board_z``; the domain spans
    [0, domain_size] in each axis. Drive the knife with ``set_knife`` and ``begin_cut``, or
    hand ``advance`` a ``KnifeTrajectory``.

    Args:
        material: The solid.
        block_size: Size of the block, or of the box around ``inside`` [m].
        knife: Blade geometry.
        config: Discretisation settings.
        device: Warp device.
        inside: Optional shape within that box, for food that is not a box (a reconstructed
            mesh, say): a function taking points relative to the box's lower corner, shape
            (N, 3), and returning which lie in the solid. Its lowest point should touch the
            box's floor, which rests on the board. None fills the box.
    """

    def __init__(
        self,
        material: SoftSolidMaterial,
        block_size,
        *,
        knife: KnifeGeometry = KnifeGeometry(),
        config: SimConfig = SimConfig(),
        device: str = "cpu",
        inside=None,
    ):
        if config.max_pieces > MAX_PIECES:
            raise ValueError(f"max_pieces is limited to {MAX_PIECES}")
        _check_hold(config.hold, config.hold_band)
        _check_face_contact(config.face_contact)
        wp.init()
        self.material = material
        self.knife_geometry = knife
        self.config = config
        self.device = device
        dx = config.dx
        self.dx = dx
        block_size = np.asarray(block_size, dtype=float)
        self.board_z = config.board_cells * dx
        self.domain_size = np.array(
            [
                block_size[0] + 2.0 * config.side_margin,
                block_size[1] + 2.0 * config.side_margin,
                self.board_z + block_size[2] + config.top_margin,
            ]
        )
        self.grid_shape = tuple(int(math.ceil(d / dx)) + 1 for d in self.domain_size)
        self.block_min = np.array([config.side_margin, config.side_margin, self.board_z])
        self.block_max = self.block_min + block_size

        # Particles: a lattice that fills the block exactly, lightly jittered.
        h = dx / config.particles_per_axis
        counts = [max(1, int(round(s / h))) for s in block_size]
        axes = [(np.arange(c) + 0.5) * (s / c) for c, s in zip(counts, block_size)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        rng = np.random.default_rng(config.seed)
        spacing = block_size / np.array(counts)
        if inside is None:
            # The pressed skin of a box is its top layer: lattice points one spacing below the top, read before the jitter.
            hold_top = pts[:, 2] + spacing[2] > block_size[2]
            pts = pts + rng.uniform(-config.jitter, config.jitter, pts.shape) * spacing + self.block_min
            depth = np.minimum(pts - self.block_min, self.block_max - pts).min(axis=1)
            skin = depth < float(spacing.max())
            self.particle_volume = float(np.prod(block_size)) / len(pts)
        else:
            # A lattice point is skin when a neighbour along some axis lies outside the solid.
            keep = np.asarray(inside(pts), dtype=bool)
            skin = np.zeros(len(pts), dtype=bool)
            for a in range(3):
                for s in (-1.0, 1.0):
                    q = pts.copy()
                    q[:, a] += s * spacing[a]
                    skin |= (q[:, a] < 0.0) | (q[:, a] > block_size[a]) | ~np.asarray(inside(q), dtype=bool)
            # The pressed skin of a shape: a skin point whose neighbour one spacing up lies outside the solid.
            q = pts.copy()
            q[:, 2] += spacing[2]
            hold_top = skin & ((q[:, 2] > block_size[2]) | ~np.asarray(inside(q), dtype=bool))
            pts, skin, hold_top = pts[keep], skin[keep], hold_top[keep]
            if not len(pts):
                raise ValueError("the shape holds no lattice point; is it given in the box's frame?")
            pts = pts + rng.uniform(-config.jitter, config.jitter, pts.shape) * spacing + self.block_min
            self.particle_volume = float(np.prod(spacing))
        if config.hold != "top_pressure":
            hold_top = np.zeros(len(pts), dtype=bool)  # nothing is pressed unless asked for
        self.hold_top_count = int(hold_top.sum())
        self.n_particles = len(pts)
        # Where each particle started, and whether it was on the solid's outer skin: a cut face
        # is whatever surface shows later that was not skin (used for drawing).
        self.x0 = pts.copy()
        self.skin = skin
        self.particle_mass = material.density * self.particle_volume
        # Pressure on the top skin, and the force each pressed particle carries: its footprint h^2 times that pressure.
        self.hold_pressure = 0.0
        if config.hold == "top_pressure":
            self.hold_pressure = (
                config.hold_pressure if config.hold_pressure is not None else HOLD_KAPPA * material.youngs_modulus
            )
        self.hold_particle_force = self.hold_pressure * (dx / config.particles_per_axis) ** 2
        self.hold_band = config.hold_band
        self._hold_on = config.hold == "top_pressure"
        self._face_on = int(config.face_contact == "subgrid")

        # Time step: elastic waves (CFL) and explicit viscosity, both with margin.
        self.dt = config.cfl * dx / material.wave_speed
        if material.viscosity > 0.0:
            self.dt = min(self.dt, 0.5 * material.density * dx * dx / (6.0 * material.viscosity))

        dev = device
        n = self.n_particles
        self.x = wp.array(pts.astype(np.float32), dtype=wp.vec3, device=dev)
        self.v = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.C = wp.zeros(n, dtype=wp.mat33, device=dev)
        self.F = wp.array(np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), dtype=wp.mat33, device=dev)
        # Elastic deformation of the Maxwell (non-equilibrium) branch; unused for an elastic material.
        self.Fn = wp.array(np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), dtype=wp.mat33, device=dev)
        self.piece = wp.zeros(n, dtype=int, device=dev)
        self.psi = wp.zeros(n, dtype=float, device=dev)
        self.shell_t, self.shell_mul = 0.0, 1.0  # [shell toughness overlay]
        self.saw_h, self.saw_len = 0.0, 0.0  # [saw-sever overlay]
        self.saw_tag = None  # 입자마다 '질긴 조직'(None = 모든 칸)
        self.shell_mode, self._ms_sub = 0, None  # [shell toughness 2 overlay]
        self.mscale = wp.full(n, 1.0, dtype=float, device=dev)  # [mod_scale overlay]
        self._hold_flag = wp.array(hold_top.astype(np.int32), dtype=int, device=dev)
        # One substep's pressed count and total force [N], and the running totals over all steps: [sum of the forces,
        # number of steps, last count, last force]. Both are float64 on the device and are read back only when a
        # hold_* property is asked for, so a substep never waits for the host.
        self.hold_totals = wp.zeros(2, dtype=wp.float64, device=dev)
        self.hold_cum = wp.zeros(4, dtype=wp.float64, device=dev)
        # Subgrid contact: each side's material face at every node, refilled every substep. The node path never reads
        # it, so it is a placeholder there.
        face_shape = (2,) + self.grid_shape if self._face_on == 1 else (2, 1, 1, 1)
        self.face_min = wp.zeros(face_shape, dtype=float, device=dev)

        # [board-contact overlay] 조각·격자 열마다 가장 낮은 입자 높이와 '닿음' 문턱(기본 입자 간격 1개; 아주 크게 주면 원래 솔버와 같음)
        self.board_minz = wp.zeros((config.max_pieces, self.grid_shape[0], self.grid_shape[1]), dtype=float, device=dev)
        self.board_tol = 1.0e30  # 기본 꺼짐(원래 솔버와 같음). 켜려면 입자 간격 1개 정도(dx / particles_per_axis) — scripts/cutting/food/warp_fixes.py 가 정함
        self.blade_split = 0  # [blade-split overlay] 1 = 칼날 너머 조각끼리 안 맞닿음
        gshape = (config.max_pieces,) + self.grid_shape
        self.grid_m = wp.zeros(gshape, dtype=float, device=dev)
        self.grid_v = wp.zeros(gshape, dtype=wp.vec3, device=dev)
        self.grid_g = wp.zeros(gshape, dtype=wp.vec3, device=dev)
        # [knife-side overlay] 격자점·조각별 칼 면 쪽(가중치 합·가중치), 기본 꺼짐
        self.side_acc = wp.zeros(gshape, dtype=float, device=dev)
        self.side_w = wp.zeros(gshape, dtype=float, device=dev)
        self.knife_side = 0
        self.field_member = wp.zeros(config.max_pieces, dtype=int, device=dev)
        self.reside = 0  # [reside overlay] 1 = 균열 앞 입자는 칼 평면의 실제 쪽으로 짝 사이를 다시 고름
        self.reside_minus = wp.array(np.full(config.max_pieces, -1, dtype=np.int32), dtype=int, device=dev)
        self.reside_plus = wp.array(np.full(config.max_pieces, -1, dtype=np.int32), dtype=int, device=dev)
        self.gap_contact = 0  # [gap-contact overlay] 1 = 조각끼리 실제로 닿은 곳만 맞닿음(enable_gap_contact)
        self.face_tan = 0  # [face-tangent overlay] 1 = 칼 면 가까이 조각끼리는 칼 면을 따라서만 민다
        self.kerf_slip = 0  # [kerf-slip overlay] 1 = 날 끝 바로 아래 틈에서 조각끼리 미끄럼 마찰 0
        self.kerf_depth_cells = 3.0
        self.kerf_w_cells = 2.0
        self.face_zone = 0.0025
        self.face_cos = 0.8
        self.gap_c = 1.0
        self.grid_xm = wp.zeros((1, 1, 1, 1), dtype=wp.vec3, device=dev)

        # Crack fronts live on bins along each cut's edge direction, one cell wide.
        diag = float(np.linalg.norm(self.domain_size))
        self.n_bins = int(math.ceil(2.0 * diag / dx)) + 2
        self.bin_umin = -0.5 * self.n_bins * dx
        mc = config.max_cuts
        self.cut_o = wp.zeros(mc, dtype=wp.vec3, device=dev)
        self.cut_u = wp.zeros(mc, dtype=wp.vec3, device=dev)
        self.cut_v = wp.zeros(mc, dtype=wp.vec3, device=dev)
        self.cut_w = wp.zeros(mc, dtype=wp.vec3, device=dev)
        self.front = wp.array(np.full((mc, self.n_bins), 1.0e3, dtype=np.float32), dtype=float, device=dev)
        self.slide = wp.zeros(self.n_bins, dtype=float, device=dev)  # averaged sliding speed per bin
        self.first_crack = wp.array(np.full(mc, 1.0e3, dtype=np.float32), dtype=float, device=dev)
        # The active cut's material, per bin: the top of the material in the cut's plane and how
        # much of the bin's width it fills; each bin's energy per area as a fraction of G_c; and
        # the work done and the fracture energy needed this step.
        self.bin_top = wp.zeros(self.n_bins, dtype=float, device=dev)
        self.sh_top_lo = wp.full(self.n_bins, 1.0e3, dtype=float, device=dev)  # [shell toughness 2 overlay]
        self.sh_bot_hi = wp.full(self.n_bins, -1.0e3, dtype=float, device=dev)
        self.sh_bot_lo = wp.full(self.n_bins, -1.0e3, dtype=float, device=dev)
        self.bin_width = wp.zeros(self.n_bins, dtype=float, device=dev)
        self.bin_factor = wp.zeros(self.n_bins, dtype=float, device=dev)
        self.crack_work = wp.zeros(1, dtype=float, device=dev)
        self.crack_need = wp.zeros(1, dtype=float, device=dev)
        self.crack_initiated = wp.zeros(mc, dtype=int, device=dev)
        self.pair_a = wp.zeros(config.max_pairs, dtype=int, device=dev)
        self.pair_b = wp.zeros(config.max_pairs, dtype=int, device=dev)
        self.pair_cut = wp.zeros(config.max_pairs, dtype=int, device=dev)
        self.field_side = wp.zeros(config.max_pieces, dtype=int, device=dev)
        self.knife_impulse = wp.zeros(1, dtype=wp.vec3, device=dev)
        self.knife_moment = wp.zeros(1, dtype=wp.vec3, device=dev)
        # The wall band (see _wall_band): the flag is set on the device in every substep and read once per advance().
        # The board side is not a wall, so the band has no lower z bound.
        band = WALL_BAND_CELLS * dx
        hi_band = self.domain_size - band
        self._band_lo = wp.vec3(band, band, 0.0)
        self._band_hi = wp.vec3(float(hi_band[0]), float(hi_band[1]), float(hi_band[2]))
        self.wall_band = wp.zeros(1, dtype=int, device=dev)
        # Instrumentation (read by the queries, never by the physics): the knife's work, impulse and
        # side impulse per node kind, cumulative over the solver's life; per cut, the crack area each
        # kind of front move adds (energy balance, pinch, tear), the ledger of the work settled against
        # the crack, and the material of each cut's bins (the tear needs the bins of cuts that are no
        # longer the active one).
        self.kind_work = wp.zeros(3, dtype=float, device=dev)
        self.kind_impulse = wp.zeros(3, dtype=wp.vec3, device=dev)
        self.kind_side = wp.zeros(3, dtype=float, device=dev)
        self.area_path = wp.zeros((mc, 4), dtype=float, device=dev)  # [saw-sever overlay] 넷째 칸 = 톱질로 가른 아래층
        self.saw_travel = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self.saw_need = wp.zeros((mc, self.n_bins), dtype=float, device=dev)  # 칸마다 필요한 미끄러짐 거리(0 = 질긴 층 없음)
        self.crack_ledger = wp.zeros((mc, len(LEDGER_NAMES)), dtype=float, device=dev)
        self.cut_bin_top = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self.cut_bin_width = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self._pre_board = {}  # per cut: the crack state when the edge first came within reach of the board
        self._kind_work_at_start = {}  # per cut: the knife's total work when the cut began
        # Tearing: per bonded pair, the side of the cut's plane its second field lies on; per cut,
        # whether anything is still bonded across it and the board's height in its frame; per
        # bin, the ligament's tension, its moment and highest bonded node, and how long the
        # crack tip has been overloaded.
        self.pair_side = wp.zeros(config.max_pairs, dtype=int, device=dev)
        self.cut_live = wp.zeros(mc, dtype=int, device=dev)
        self.cut_board = wp.zeros(mc, dtype=float, device=dev)
        self.lig_n = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self.lig_nw = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self.lig_top = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self.tear_clock = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        self.front_prev = wp.zeros((mc, self.n_bins), dtype=float, device=dev)
        # The front each bin's opening reference belongs to, and that reference: how far apart the
        # faces next to the front were at their narrowest since it got there.
        self.front_seen = wp.array(np.full((mc, self.n_bins), 1.0e3, dtype=np.float32), dtype=float, device=dev)
        self.open_ref = wp.array(np.full((mc, self.n_bins), 1.0e3, dtype=np.float32), dtype=float, device=dev)
        # Side (+1 or -1 along e_v) of each field relative to each cut, for fields split by it,
        # and the crack faces' displacement next to each front, summed per side.
        self._sides = np.zeros((config.max_pieces, mc), dtype=np.int32)
        self.field_cut_side = wp.zeros((config.max_pieces, mc), dtype=int, device=dev)
        self.x0_dev = wp.array(self.x0.astype(np.float32), dtype=wp.vec3, device=dev)
        self.open_sum = wp.zeros((mc, self.n_bins, 2), dtype=float, device=dev)
        self.open_cnt = wp.zeros((mc, self.n_bins, 2), dtype=float, device=dev)

        self.time = 0.0
        self.n_pieces = 1
        self.n_cuts = 0
        self.active_cut = -1
        self._pairs = []  # (piece_a, piece_b, cut)
        self._cut_frames = []  # (origin, e_u, e_v, e_w) per cut, numpy
        self._started_cuts = set()  # start times of trajectory strokes already cut
        self.knife_pose = None
        self._knife = KnifeState()
        self._knife.enabled = 0
        # The press plate (press_plate.py) is off until set_press_plate, so the solver's arrays and steps stay as they were.
        self._press = None
        self.press_force = np.zeros(3)
        self.press_moment = np.zeros(3)
        self.press_load = np.zeros(3)
        self.press_load_centre = np.zeros(2)
        self.press_work = 0.0
        self.press_contacts = 0
        self.press_penetration = 0.0  # m: the largest particle penetration of the penalty contact over the last advance
        self.press_penetration_wmean = 0.0  # m: sum w_p delta_p / sum w_p over the last advance (the S0 metric P)
        self.press_capped = 0  # particles at the penetration cap (delta_max) in the last advance; must be 0 in W1
        self.press_tangential = np.zeros(2)  # N: the sideways force on the plate over the last advance (friction, mu > 0)
        self.press_clamped = 0  # particle-substeps at the friction limit mu f_n in the last advance
        self.press_xi_max = 0.0  # m: the largest slip magnitude over the particles, the last advance
        self.press_slip = 0.0  # m: the sum of |v_rel| dt over the clamped particle-substeps (the slip distance)
        self.press_area = 0.0  # m^2: the weights of the contacted node-field pairs, times dx^2, per substep on average
        self.press_area_col = 0.0  # m^2: the same, once per grid column (the topmost contacted node), per substep on average
        self._press_substeps = 0
        # A tearing crack runs no faster than the Rayleigh wave (Viktorov's approximation), so it
        # takes at least this long to cross a cell.
        nu = material.poisson_ratio
        c_s = math.sqrt(material.shear_modulus / material.density)
        self.tear_hold = dx / ((0.862 + 1.14 * nu) / (1.0 + nu) * c_s)
        self.warnings = []  # the messages emitted, as strings, for the JSON records
        self._warned = set()  # the kinds emitted: each kind once per simulation
        self._warn_settings(block_size)

    def _warn_settings(self, block_size):
        """Warns about the settings the design rules out (see the module constants). Reads the setup only."""
        dx = self.dx
        cfg = self.config
        mat = self.material
        pi = mat.fracture_energy / (mat.youngs_modulus * dx)
        if pi > PI_LIMIT:
            self._warn_once("pi", f"Pi = G_c / (E dx) = {pi:.3f} is above {PI_LIMIT}: the blade's side push can stop the "
                                  "crack before it opens (E is the fast-load value)")
        kappa = mat.density * cfg.gravity * float(block_size[2]) / mat.youngs_modulus
        if cfg.hold == "none" and kappa < HOLD_KAPPA:
            self._warn_once("no_hold", f"no hold: rho g H / E = {kappa:.5f} is below HOLD_KAPPA = {HOLD_KAPPA}; the block "
                                       "lifts off the board and the force ratio falls to 0.12-0.25")
        short = []
        if cfg.side_margin < SIDE_MARGIN_CELLS * dx:
            short.append(f"side margin {1e3 * cfg.side_margin:.2f} mm < {SIDE_MARGIN_CELLS:g} dx = "
                         f"{1e3 * SIDE_MARGIN_CELLS * dx:.2f} mm")
        if cfg.top_margin < TOP_MARGIN_CELLS * dx:
            short.append(f"top margin {1e3 * cfg.top_margin:.2f} mm < {TOP_MARGIN_CELLS:g} dx = "
                         f"{1e3 * TOP_MARGIN_CELLS * dx:.2f} mm")
        if short:
            self._warn_once("margin", "the empty space is too narrow (" + "; ".join(short) + "): the walls act as a jig "
                                      "on the food")

    def _warn_once(self, kind, message):
        """Records a warning and emits it the first time its kind occurs in this simulation.

        A set decides, not the warnings module's filter, which repeats or hides a message by its location.
        """
        if kind in self._warned:
            return
        self._warned.add(kind)
        self.warnings.append(message)
        warnings.warn(message, SolverWarning, stacklevel=3)

    # -- knife -------------------------------------------------------------------------

    def set_press_plate(self, plate):
        """Puts a press plate on the material's top face (press_plate.py), or takes it off with None.

        Args:
            plate: the plate's state (a PressPlateState), or None to leave the solver as it is.

        Raises:
            ValueError: if ``config.hold`` is not "none": the top would then be pressed twice.
        """
        if plate is None:
            self._press = None
            return
        if self.config.hold != "none":
            raise ValueError(
                f"a press plate cannot be on while hold={self.config.hold!r} presses the top: the two would press it twice"
            )
        nx, ny, nz = self.grid_shape
        dev = self.device
        self._press = plate
        self._press_top = wp.zeros((nx, ny, nz), dtype=float, device=dev)
        self._press_impulse = wp.zeros(1, dtype=wp.vec3d, device=dev)
        self._press_moment = wp.zeros(1, dtype=wp.vec3d, device=dev)
        self._press_load = wp.zeros(4, dtype=wp.float64, device=dev)
        self._press_count = wp.zeros(1, dtype=int, device=dev)
        self._press_area = wp.zeros(1, dtype=wp.float64, device=dev)
        self._press_area_col = wp.zeros(1, dtype=wp.float64, device=dev)
        self._press_maxpen = wp.zeros(1, dtype=float, device=dev)
        self._press_pen_acc = wp.zeros(2, dtype=wp.float64, device=dev)
        self._press_capped = wp.zeros(1, dtype=int, device=dev)
        self._press_xi = wp.zeros(self.n_particles, dtype=wp.vec2, device=dev)
        self._press_ft_acc = wp.zeros(2, dtype=wp.float64, device=dev)
        self._press_clamped = wp.zeros(1, dtype=int, device=dev)
        self._press_ximax = wp.zeros(1, dtype=float, device=dev)
        self._press_slip = wp.zeros(1, dtype=wp.float64, device=dev)

    def _press_penalty_step(self, dt: float):
        """One substep of the penalty contact, before the grid update: the particle forces go into the grid's momentum."""
        plate = self._press
        dev = self.device
        pen = plate.penalty
        cx, cy, zb = (float(c) for c in plate.centre)
        e_u, e_v = plate.axes()
        spacing = self.dx / self.config.particles_per_axis
        self._press_substeps += 1
        wp.launch(
            press_penalty_scatter,
            dim=self.n_particles,
            inputs=[self.x, self.v, self.piece, wp.vec3(cx, cy, zb), wp.vec2(*e_u), wp.vec2(*e_v),
                    plate.half_u, plate.half_v, wp.vec3(*plate.velocity), spacing,
                    self.particle_mass, pen.kappa, pen.eta, dt, self.dt, self.dx, self.grid_v,
                    self._press_impulse, self._press_moment, self._press_load, self._press_count,
                    self._press_area, self._press_maxpen, self._press_pen_acc, pen.delta_max, self._press_capped,
                    self._press_xi, pen.mu, KT_RATIO, self._press_ft_acc, self._press_clamped, self._press_ximax,
                    self._press_slip],
            device=dev,
        )

    def _press_step(self, dt: float):
        """One substep of the press plate's contact, after the grid update: the face of the footprint, then the push."""
        plate = self._press
        dev = self.device
        nx, ny, nz = self.grid_shape
        if plate.footprint == "area" and abs(plate.yaw) > 1e-12:
            raise ValueError("the area footprint rule is written for a plate that is not yawed")
        self._press_substeps += 1
        cx, cy, zb = (float(c) for c in plate.centre)
        e_u, e_v = plate.axes()
        half_spacing = 0.5 * self.dx / self.config.particles_per_axis
        self._press_top.fill_(FACE_NONE)
        wp.launch(
            press_face_scatter,
            dim=self.n_particles,
            inputs=[self.x, wp.vec2(cx, cy), wp.vec2(*e_u), wp.vec2(*e_v), plate.half_u, plate.half_v,
                    half_spacing, self.dx, self._press_top],
            device=dev,
        )
        k = self._knife
        if k.enabled == 1:
            band = (k.origin, k.e_u, k.e_v, k.half_length + self.dx, k.spine_thickness + k.dilation + self.dx)
        else:
            band = (wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), 0.0, 0.0)
        wp.launch(
            press_contact,
            dim=(nx, ny, nz),
            inputs=[self.grid_m, self.grid_v, self._press_top, self.n_pieces, self.dx, zb,
                    wp.vec3(*plate.velocity), wp.vec3(cx, cy, zb), wp.vec2(*e_u), wp.vec2(*e_v),
                    plate.friction, self.config.board_cells, self.material.board_friction,
                    1 if k.enabled == 1 else 0, band[0], band[1], band[2], band[3], band[4],
                    FOOTPRINT_RULES[plate.footprint], plate.half_u, plate.half_v,
                    self._press_impulse, self._press_moment, self._press_load, self._press_count, self._press_area,
                    self._press_area_col],
            device=dev,
        )

    def enable_gap_contact(self, c: float = 1.0):  # [gap-contact overlay]
        """조각끼리 맞닿음을 '질량 중심 차가 c 칸 이하인 격자점'에서만, 법선은 두 쪽 질량 기울기 차로."""
        self.grid_xm = wp.zeros((self.config.max_pieces,) + self.grid_shape, dtype=wp.vec3, device=self.device)
        self.gap_contact = 1
        self.gap_c = float(c)

    def set_knife(self, pose: KnifePose, lin_vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0)):
        """Places the knife. Velocities are world-frame, about the edge midpoint."""
        e_u, e_v, e_w = pose.axes()
        g = self.knife_geometry
        k = KnifeState()
        k.origin = wp.vec3(*pose.origin)
        k.e_u = wp.vec3(*e_u)
        k.e_v = wp.vec3(*e_v)
        k.e_w = wp.vec3(*e_w)
        k.lin_vel = wp.vec3(*lin_vel)
        k.ang_vel = wp.vec3(*ang_vel)
        k.half_length = g.half_length
        k.height = g.height
        k.edge_thickness = g.edge_thickness
        k.spine_thickness = g.spine_thickness
        k.bevel_height = g.bevel_height
        k.friction = self.material.knife_friction
        k.dilation = self.config.dilation * self.dx
        k.pinch = k.dilation + float(getattr(self, "pinch_extra", 0.0))  # [pinch overlay]
        k.enabled = 1
        k.tip_rise = g.tip_rise
        k.belly_length = g.belly_length
        k.spine_taper = g.taper
        self._knife = k
        self.knife_pose = pose

    def begin_cut(self) -> int:
        """Starts a stroke in the knife's current plane.

        Every piece the plane passes through is split by side into two pieces, bonded to
        each other below the new crack front (which starts above everything, i.e. intact).

        Returns:
            Index of the new cut.
        """
        if self.knife_pose is None:
            raise RuntimeError("set_knife before begin_cut")
        if self.n_cuts >= self.config.max_cuts:
            raise RuntimeError("too many cuts")
        c = self.n_cuts
        o = np.asarray(self.knife_pose.origin, dtype=float)
        # The cut's frame lies in the blade's plane but stays level: a rocking blade turns in
        # that plane, and the board check (cut_complete) wants e_w to be "up" within it.
        e_v = np.asarray(self.knife_pose.axes()[1], dtype=float)
        up = np.array([0.0, 0.0, 1.0])
        e_w = up - (up @ e_v) * e_v
        if np.linalg.norm(e_w) < 1e-6:
            raise ValueError("a horizontal blade cannot start a cut")
        e_w = e_w / np.linalg.norm(e_w)
        e_u = np.cross(e_v, e_w)
        k = int(np.argmax(np.abs(e_u)))
        if abs(e_u[k]) > 1.0 - 1e-6:
            # A cut along a grid axis: slide the frame's origin along the edge so that the grid's
            # node columns fall on the bins' centres. Nodes are bonded by their bin's front, and a
            # column on a bin's boundary lands in one bin or its neighbour by rounding, which
            # leaves bins with two columns and bins with none, whose ligament cannot be measured.
            q = (e_u @ o + self.bin_umin) / self.dx
            o = o + (((0.5 - q) + 0.5) % 1.0 - 0.5) * self.dx * e_u
        x = self.x.numpy().astype(float)
        piece = self.piece.numpy()

        # Drop pairs of earlier cuts that went all the way through: nothing bonds there.
        self._pairs = [p for p in self._pairs if not self.cut_complete(p[2], x=x, piece=piece)]

        side = np.where((x - o) @ e_v >= 0.0, 1, -1)
        split = {}
        new_pairs = []
        cut_only = getattr(self, "cut_only", None)  # [cut-only overlay] 이번 칼질이 가를 수 있는 조각(None 이면 모두)
        for p in range(self.n_pieces):
            mask = piece == p
            if not mask.any():
                continue
            sp = side[mask]
            if cut_only is not None and p not in cut_only:  # [cut-only overlay] 칼 면에 붙어 들려 온 조각 등: 가르지 않고 많은 쪽으로
                side[mask] = 1 if int((sp > 0).sum()) >= int((sp < 0).sum()) else -1
                sp = side[mask]
            if self.knife_side == 1:  # [knife-side overlay] 칼 면에 붙어 몇 입자만 칼 너머에 든 조각은 가르지 않고 많은 쪽으로
                n_pos, n_neg = int((sp > 0).sum()), int((sp < 0).sum())
                if 0 < min(n_pos, n_neg) <= 30:
                    side[mask] = 1 if n_pos >= n_neg else -1
                    sp = side[mask]
            if (sp > 0).any() and (sp < 0).any():
                if self.n_pieces + len(split) >= self.config.max_pieces:
                    raise RuntimeError("too many pieces")
                q = self.n_pieces + len(split)
                piece[mask & (side > 0)] = q
                split[p] = q
                new_pairs.append((p, q, c))
        # A piece bonded across an earlier, unfinished cut stays bonded on both sides of this one.
        derived = []
        for a, b, cc in self._pairs:
            if a in split and b in split:
                derived.append((split[a], split[b], cc))
            if a in split:
                derived.append((split[a], b, cc))
            if b in split:
                derived.append((a, split[b], cc))
        self._pairs = self._pairs + derived + new_pairs
        if len(self._pairs) > self.config.max_pairs:
            raise RuntimeError("too many bonded pairs")
        self.n_pieces += len(split)
        for p, q in split.items():
            # The new field lies where its parent did relative to the earlier cuts.
            self._sides[q] = self._sides[p]
            self._sides[p, c], self._sides[q, c] = -1, 1

        sides = np.zeros(self.config.max_pieces, dtype=np.int32)
        for p in range(self.n_pieces):
            mask = piece == p
            if mask.any():
                sides[p] = 1 if side[mask].mean() >= 0.0 else -1

        self.piece = wp.array(piece.astype(np.int32), dtype=int, device=self.device)
        self.field_side = wp.array(sides, dtype=int, device=self.device)
        self._upload_pairs()
        frames = [self.cut_o, self.cut_u, self.cut_v, self.cut_w]
        host = [f.numpy() for f in frames]
        for arr, val in zip(host, (o, e_u, e_v, e_w)):
            arr[c] = val
        for dev_arr, arr in zip(frames, host):
            dev_arr.assign(arr)
        front = self.front.numpy()
        front[c] = 1.0e3
        self.front.assign(front)
        self.slide.zero_()  # its bins belong to the previous cut's frame
        member = np.zeros(self.config.max_pieces, dtype=np.int32)  # [knife-side overlay] 이번 칼질이 가르는 조각
        for p_, q_ in split.items():
            member[p_] = member[q_] = 1
        self.field_member = wp.array(member, dtype=int, device=self.device)
        xm = x
        self._ms_sub = self.mscale.numpy() if self.shell_mode == 1 else None  # [shell toughness 2 overlay]
        if self.knife_side == 1 and split:  # [knife-side overlay] 재료 높이는 이번 칼질이 가르는 조각 입자로만(칼에 붙어 온 조각 빼기)
            _sel = np.isin(piece, list(split.keys()) + list(split.values()))
            xm = x[_sel]
            if self._ms_sub is not None:
                self._ms_sub = self._ms_sub[_sel]
        self._set_bin_material(xm, o, e_u, e_v, e_w)
        self._set_saw_need(c, x, o, e_u, e_v)  # [saw-sever overlay]
        self.crack_work.zero_()
        self.crack_need.zero_()
        # Instrumentation: this cut's bins, kept for the tear (the bin arrays hold only the active cut).
        cut_top = self.cut_bin_top.numpy()
        cut_top[c] = self.bin_top.numpy()
        self.cut_bin_top.assign(cut_top)
        cut_width = self.cut_bin_width.numpy()
        cut_width[c] = self.bin_width.numpy()
        self.cut_bin_width.assign(cut_width)
        self._kind_work_at_start[c] = float(self.kind_work.numpy().sum())
        self._cut_frames.append((o, e_u, e_v, e_w))
        board = self.cut_board.numpy()
        board[c] = self._board_w(c)
        self.cut_board.assign(board)
        self.n_cuts += 1
        self.active_cut = c
        if self.reside == 1:  # [reside overlay] 이번 칼질의 짝: 조각 → (안쪽 a, 바깥쪽 b)
            mi = np.full(self.config.max_pieces, -1, dtype=np.int32)
            pl = np.full(self.config.max_pieces, -1, dtype=np.int32)
            for a_, b_, cc_ in self._pairs:
                if cc_ == c:
                    mi[a_] = mi[b_] = a_
                    pl[a_] = pl[b_] = b_
            self.reside_minus = wp.array(mi, dtype=int, device=self.device)
            self.reside_plus = wp.array(pl, dtype=int, device=self.device)
        return c

    def _set_saw_need(self, c, x, o, e_u, e_v):  # [saw-sever overlay]
        """이번 칼질(c)의 칸마다 질긴 아래층에 필요한 미끄러짐 거리. saw_tag 가 없으면 모든 칸, 있으면 자르는 면 근처
        입자 가운데 질긴 조직이 절반 이상인 칸만."""
        row = np.zeros(self.n_bins)
        if self.saw_h > 0.0:
            if self.saw_tag is None:
                row[:] = self.saw_len
            else:
                h = self.dx / self.config.particles_per_axis
                rel = x - o
                near = np.abs(rel @ e_v) < h
                b = np.floor((rel[near] @ e_u - self.bin_umin) / self.dx).astype(int)
                ok = (b >= 0) & (b < self.n_bins)
                n_all = np.bincount(b[ok], minlength=self.n_bins)[:self.n_bins]
                n_tag = np.bincount(b[ok], weights=np.asarray(self.saw_tag)[near][ok].astype(float), minlength=self.n_bins)[:self.n_bins]
                row[(n_all > 0) & (n_tag >= 0.5 * n_all)] = self.saw_len
        need = self.saw_need.numpy()
        need[c] = row
        self.saw_need.assign(need)

    def _set_bin_material(self, x, o, e_u, e_v, e_w):
        """Top and width of the material in each crack-front bin of a new cut's plane.

        The crack's fracture energy is G_c times the new area within the material, so a bin at the
        food's side face, which the material only partly fills, costs only that part.
        """
        h = self.dx / self.config.particles_per_axis
        rel = x - o
        near = np.abs(rel @ e_v) < h
        top = np.full(self.n_bins, -1.0e3)
        width = np.zeros(self.n_bins)
        if near.any():
            u = rel[near] @ e_u
            w = rel[near] @ e_w
            b = np.floor((u - self.bin_umin) / self.dx).astype(int)
            ok = (b >= 0) & (b < self.n_bins)
            b, u, w = b[ok], u[ok], w[ok]
            np.maximum.at(top, b, w + 0.5 * h)
            lo = np.full(self.n_bins, np.inf)
            hi = np.full(self.n_bins, -np.inf)
            np.minimum.at(lo, b, u)
            np.maximum.at(hi, b, u)
            has = np.isfinite(lo)
            width[has] = np.clip(hi[has] - lo[has] + h, 0.0, self.dx)
            if self._ms_sub is not None:  # [shell toughness 2 overlay]
                shell = self._ms_sub[near][ok] > 1.0001
                core = ~shell
                lo_all = np.full(self.n_bins, 1.0e3)
                np.minimum.at(lo_all, b, w - 0.5 * h)
                ctop = np.full(self.n_bins, -1.0e3)
                np.maximum.at(ctop, b[core], w[core] + 0.5 * h)
                cbot = np.full(self.n_bins, 1.0e3)
                np.minimum.at(cbot, b[core], w[core] - 0.5 * h)
                has_core = ctop > -1.0e2
                st_lo = np.where(has_core, ctop, lo_all)  # 속이 없는 칸 = 기둥 전체가 껍질
                sb_hi = np.where(has_core, cbot, -1.0e3)
                sb_lo = np.where(has_core, lo_all, -1.0e3)
                has_sh = np.zeros(self.n_bins, bool)
                has_sh[np.unique(b[shell])] = True
                st_lo = np.where(has_sh, st_lo, 1.0e3)  # 껍질 입자가 없는 칸은 구간 없음
                sb_hi = np.where(has_sh, sb_hi, -1.0e3)
                self.sh_top_lo.assign(st_lo.astype(np.float32))
                self.sh_bot_hi.assign(sb_hi.astype(np.float32))
                self.sh_bot_lo.assign(sb_lo.astype(np.float32))
                self.shell_bins = dict(top_len=(np.where(has_sh & has_core, top - ctop, 0.0)), bot_len=np.where(has_sh & has_core, cbot - lo_all, 0.0), width=width.copy())
        self.bin_top.assign(top.astype(np.float32))
        self.bin_width.assign(width.astype(np.float32))

    def _board_w(self, c: int) -> float:
        """Height of the board in cut c's frame, along e_w (which tilts with a rolled blade)."""
        o, _, _, e_w = self._cut_frames[c]
        return float((self.board_z - o[2]) / e_w[2])

    def _drop_finished_pairs(self):
        """Stops bonding across a cut as soon as it has gone all the way through.

        Waiting for the next stroke would keep the two sides joined at the board until then,
        a hinge that holds a cut slab upright. Any unfinished cut may finish, not only the
        active one: a ligament can tear through long after its stroke.
        """
        cuts = {pc for _, _, pc in self._pairs}
        if not cuts:
            return
        x = self.positions()
        done = {c for c in cuts if self.cut_complete(c, x=x)}
        if done:
            self._pairs = [p for p in self._pairs if p[2] not in done]
            self._upload_pairs()

    def _upload_pairs(self):
        a = np.zeros(self.config.max_pairs, dtype=np.int32)
        b = np.zeros_like(a)
        cc = np.zeros_like(a)
        side = np.zeros_like(a)
        live = np.zeros(self.config.max_cuts, dtype=np.int32)
        for idx, (pa, pb, pc) in enumerate(self._pairs):
            a[idx], b[idx], cc[idx] = pa, pb, pc
            side[idx] = self._sides[pb, pc]
            live[pc] = 1
        self.pair_a.assign(a)
        self.pair_b.assign(b)
        self.pair_cut.assign(cc)
        self.pair_side.assign(side)
        self.cut_live.assign(live)
        self.field_cut_side.assign(self._sides)

    # -- stepping ----------------------------------------------------------------------

    def substep(self, dt: float):
        """Advances the simulation by one explicit step of length dt (at most ``self.dt``)."""
        cfg = self.config
        mat = self.material
        dev = self.device
        nx, ny, nz = self.grid_shape
        if self.reside == 1 and self.active_cut >= 0:  # [reside overlay]
            wp.launch(_reside, dim=self.n_particles, inputs=[self.x, self.piece, self.reside_minus, self.reside_plus, self.active_cut,
                      self.cut_o, self.cut_u, self.cut_v, self.cut_w, self.front, self.bin_umin, self.n_bins, self.dx], device=dev)
        wp.launch(_clear_grid, dim=(self.n_pieces, nx, ny, nz), inputs=[self.grid_m, self.grid_v, self.grid_g], device=dev)
        wp.launch(
            _p2g,
            dim=self.n_particles,
            inputs=[
                self.x, self.v, self.C, self.F, self.piece, self.Fn,
                self.particle_mass, self.particle_volume,
                mat.equilibrium_shear_modulus, mat.lame_lambda, mat.viscosity, mat.maxwell_shear_modulus,
                self.dx, dt,
                self.grid_m, self.grid_v, self.grid_g, self.psi, self.mscale,  # [mod_scale overlay]
            ],
            device=dev,
        )
        if self._face_on == 1 and self._knife.enabled == 1 and self.active_cut >= 0:
            # Subgrid contact reads this step's material faces: refill with FACE_OPEN, then scatter the particles' faces.
            # The bound is the largest half-thickness, the reach of the blade (dilation + dx) and a 3 dx margin for the
            # support of a node.
            k = self._knife
            reach_bound = 0.5 * max(k.edge_thickness, k.spine_thickness) + k.dilation + 4.0 * self.dx
            self.face_min.fill_(FACE_OPEN)
            wp.launch(
                _face_p2g,
                dim=self.n_particles,
                inputs=[self.x, self.piece, self.field_side, k, reach_bound, self.dx / (2.0 * cfg.particles_per_axis),
                        self.dx, self.face_min],
                device=dev,
            )
        if cfg.tearing and mat.tensile_strength > 0.0 and self._pairs:
            # Before _grid_update merges the bonded fields: what the merge transmits is the load.
            self.lig_n.zero_()
            self.lig_nw.zero_()
            self.lig_top.fill_(-NO_CRACK)
            wp.launch(
                _ligament_load,
                dim=(nx, ny, nz),
                inputs=[
                    self.grid_m, self.grid_v, self.pair_a, self.pair_b, self.pair_cut, self.pair_side,
                    len(self._pairs), self.cut_o, self.cut_u, self.cut_v, self.cut_w, self.front,
                    self.bin_umin, self.n_bins, self.dx, dt, self.lig_n, self.lig_nw, self.lig_top,
                ],
                device=dev,
            )
            self.open_sum.zero_()
            self.open_cnt.zero_()
            wp.launch(
                _tip_opening,
                dim=self.n_particles,
                inputs=[
                    self.x, self.x0_dev, self.piece, self.field_cut_side, self.cut_live, self.n_cuts,
                    self.cut_o, self.cut_u, self.cut_v, self.cut_w, self.front, self.bin_umin, self.n_bins,
                    self.dx, self.dx / cfg.particles_per_axis, self.open_sum, self.open_cnt,
                ],
                device=dev,
            )
            wp.copy(self.front_prev, self.front)  # neighbours' fronts, unaffected by launch order
            wp.launch(
                _tear,
                dim=(self.n_cuts, self.n_bins),
                inputs=[
                    self.front, self.front_prev, self.lig_n, self.lig_nw, self.lig_top, self.open_sum,
                    self.open_cnt, self.cut_live, self.cut_board, self.n_bins, self.dx, dt,
                    mat.tensile_strength, mat.critical_opening, self.tear_hold, self.tear_clock,
                    self.front_seen, self.open_ref, self._knife, self.active_cut,
                    self.cut_o, self.cut_u, self.cut_w, self.bin_umin,
                    self.area_path, self.cut_bin_top, self.cut_bin_width, self.board_z,
                ],
                device=dev,
            )
        if self.knife_side == 1 and self._knife.enabled == 1:  # [knife-side overlay]
            k = self._knife
            reach_side = 0.5 * max(k.edge_thickness, k.spine_thickness) + k.dilation + 4.0 * self.dx
            wp.launch(_clear_side, dim=(self.n_pieces, nx, ny, nz), inputs=[self.side_acc, self.side_w], device=dev)
            wp.launch(_knife_side_p2g, dim=self.n_particles, inputs=[self.x, self.piece, self.field_side, k, reach_side, 1.0 / self.dx,
                      self.side_acc, self.side_w], device=dev)
        if self.gap_contact == 1:  # [gap-contact overlay]
            wp.launch(_clear_xm, dim=(self.n_pieces, nx, ny, nz), inputs=[self.grid_xm], device=dev)
            wp.launch(_xm_p2g, dim=self.n_particles, inputs=[self.x, self.piece, self.particle_mass, self.dx, self.grid_xm],
                      device=dev)
        # [board-contact overlay] 도마에 닿은 조각·열 찾기(격자 단계의 도마 조건이 읽음)
        self.board_minz.fill_(1.0e9)
        wp.launch(_board_touch, dim=self.n_particles, inputs=[self.x, self.piece, 1.0 / self.dx,
                  self.board_z + 2.0 * self.dx, self.board_minz, nx, ny], device=dev)
        if self._hold_on:  # the press goes in where gravity does, after the tearing load has been read (_apply_hold)
            self._apply_hold(dt)
        if self._press is not None and self._press.footprint == "penalty":
            # the penalty contact acts on the particles before the grid update, where the hold and gravity enter (its
            # forces go into the grid's momentum with the P2G weights, so the grid gains exactly sum f_p dt)
            self._press_penalty_step(dt)
        wp.launch(
            _grid_update,
            dim=(nx, ny, nz),
            inputs=[
                self.grid_m, self.grid_v, self.grid_g, self.n_pieces,
                self.dx, dt, wp.vec3(0.0, 0.0, -cfg.gravity),
                self.pair_a, self.pair_b, self.pair_cut, len(self._pairs),
                self.cut_o, self.cut_u, self.cut_w, self.front,
                self.bin_umin, self.n_bins,
                self._knife, self.active_cut, self.field_side,
                mat.contact_friction, cfg.board_cells, mat.board_friction,
                nx, ny, nz, self.knife_impulse, self.knife_moment, self.crack_work,
                self.kind_work, self.kind_impulse, self.kind_side, self.face_min, self._face_on,
                self.board_minz, self.board_z, self.board_tol, self.blade_split,  # [blade-split overlay]
                self.side_acc, self.side_w, self.knife_side, self.field_member,  # [knife-side overlay]
                self.gap_contact, self.grid_xm, self.gap_c,  # [gap-contact overlay]
                self.face_tan, self.face_zone, self.face_cos,  # [face-tangent overlay]
                self.kerf_slip, self.kerf_depth_cells * self.dx, self.kerf_w_cells * self.dx,  # [kerf-slip overlay]
            ],
            device=dev,
        )
        if self._press is not None and self._press.footprint != "penalty":
            self._press_step(dt)
        if self.active_cut >= 0 and self._knife.enabled == 1:
            # The crack runs as far as this step's push on the intact material pays for.
            c = self.active_cut
            wp.launch(
                _slice_factors, dim=self.n_bins, device=dev,
                inputs=[
                    self._knife, c, self.cut_o, self.cut_u, self.bin_umin, self.dx,
                    1 if cfg.slice_push else 0, self.slide,
                    min(1.0, dt / cfg.slice_averaging) if cfg.slice_averaging > 0.0 else 1.0,
                    cfg.slice_push_max, self.bin_factor,
                ],
            )
            common = [
                self.front, self.bin_top, self.bin_width, self._knife, c, self.cut_o, self.cut_u, self.cut_w,
                self.bin_umin, self.dx, cfg.crack_lead * self.dx, self.board_z, self.bin_factor,
            ]
            wp.launch(
                _crack_need, dim=self.n_bins, device=dev,
                inputs=common + [
                    mat.fracture_energy, mat.initiation_length, self.crack_initiated, self.crack_need,
                    float(self.shell_t), float(self.shell_mul),  # [shell toughness overlay]
                    int(self.shell_mode), self.sh_top_lo, self.sh_bot_hi, self.sh_bot_lo,  # [shell toughness 2 overlay]
                ],
            )
            wp.launch(
                _advance_crack, dim=self.n_bins, device=dev,
                inputs=common + [
                    mat.initiation_length, self.crack_work, self.crack_need, self.crack_initiated,
                    self.first_crack, self.area_path,
                    float(self.saw_h), self.saw_need, self.saw_travel, float(dt),  # [saw-sever overlay]
                ],
            )
            wp.launch(
                _settle_crack_work, dim=1, device=dev,
                inputs=[self.crack_work, self.crack_need, self.crack_initiated, c, self.crack_ledger, self.area_path],
            )
        hi = wp.vec3(*((np.array(self.grid_shape) - 3) * self.dx))
        wp.launch(
            _g2p,
            dim=self.n_particles,
            inputs=[
                self.x, self.v, self.C, self.F, self.piece, self.grid_v, self.dx, dt, 2.0 * self.dx, hi,
                self.Fn, math.exp(-dt / mat.relaxation_time) if mat.relaxation_time > 0.0 else 1.0,
                1 if mat.maxwell_shear_modulus > 0.0 else 0,
            ],
            device=dev,
        )
        wp.launch(_wall_band, dim=self.n_particles, inputs=[self.x, self._band_lo, self._band_hi, self.wall_band], device=dev)
        self.time += dt

    def _apply_hold(self, dt: float):
        """Pushes the pressed skin down: the pressing force goes into the grid's momentum just before the grid update.

        It enters where gravity does, after the ligament load of the tearing step has been read, so the load stays the
        same as it is without a press. The step's totals are accumulated on the device; the ``hold_*`` properties read
        them back when asked.
        """
        self.hold_totals.zero_()
        wp.launch(
            _hold_p2g,
            dim=self.n_particles,
            inputs=[
                self.x, self.piece, self._hold_flag, self.hold_particle_force, self.hold_band, self._knife,
                self.dx, dt, self.grid_v, self.hold_totals,
            ],
            device=self.device,
        )
        wp.launch(_hold_accumulate, dim=1, inputs=[self.hold_totals, self.hold_cum], device=self.device)

    @property
    def hold_count_last(self) -> int:
        """Particles pressed in the last substep (read back from the device when asked)."""
        return int(round(float(self.hold_cum.numpy()[2])))

    @property
    def hold_force_last(self) -> float:
        """Total pressing force [N] of the last substep."""
        return float(self.hold_cum.numpy()[3])

    @property
    def hold_force_sum(self) -> float:
        """Pressing force [N] summed over all substeps so far (float64 on the device)."""
        return float(self.hold_cum.numpy()[0])

    @property
    def hold_steps(self) -> int:
        """Number of substeps that applied the press so far."""
        return int(round(float(self.hold_cum.numpy()[1])))

    def advance(self, t_end: float, trajectory=None, press_trajectory=None):
        """Steps until ``t_end``, moving the knife along ``trajectory`` if given.

        Strokes in the trajectory start their cut (``begin_cut``) when they begin.

        Returns:
            (force, moment): mean force [N] and moment [N m] of the material on the knife
            over the interval, the moment about the knife's edge midpoint.
        """
        if press_trajectory is not None and self._press is None:
            raise ValueError("press_trajectory needs a press plate: call set_press_plate first")
        self.knife_impulse.zero_()
        self.knife_moment.zero_()
        if self._press is not None:
            self._press_impulse.zero_()
            self._press_moment.zero_()
            self._press_load.zero_()
            self._press_count.zero_()
            self._press_area.zero_()
            self._press_area_col.zero_()
            self._press_maxpen.zero_()
            self._press_pen_acc.zero_()
            self._press_capped.zero_()
            self._press_ft_acc.zero_()
            self._press_clamped.zero_()
            self._press_ximax.zero_()
            self._press_slip.zero_()
            self._press_substeps = 0
        t_start = self.time
        cut_times = trajectory.cut_times if trajectory is not None else []
        fired = 0
        while self.time < t_end - 1e-12:
            dt = min(self.dt, t_end - self.time)
            if trajectory is not None:
                # A trajectory's strokes start their cut once, when the stroke begins.
                while fired < len(cut_times) and cut_times[fired] <= self.time + 1e-12:
                    if cut_times[fired] not in self._started_cuts:
                        pose, lin, ang = trajectory.state(cut_times[fired])
                        self.set_knife(pose, lin, ang)
                        self.begin_cut()
                        self._started_cuts.add(cut_times[fired])
                    fired += 1
                pose, lin, ang = trajectory.state(self.time + 0.5 * dt)
                self.set_knife(pose, lin, ang)
            if self._press is not None:
                # the plate's pose at the end of the partial substep; a plate that is not moved stays where it is (zero velocity)
                if press_trajectory is not None:
                    # the pose at the END of the partial substep: the straight line's velocity then holds on every partial
                    # substep, the last one included (the middle pose would make the last one's velocity (1 + f)/(2 f) times too large)
                    centre, yaw = press_trajectory.state(self.time + dt)
                    self._press.move(centre, yaw, dt)
                else:
                    self._press.move(self._press.centre, self._press.yaw, dt)
            self.substep(dt)
            self._track_pre_board()
        self._drop_finished_pairs()
        span = max(self.time - t_start, 1e-12)
        hit = int(self.wall_band.numpy()[0])  # read once per call, like the impulse, then cleared for the next call
        self.wall_band.zero_()
        if hit:
            self._warn_once("wall_band", "particles reached the wall band (within "
                                         f"{WALL_BAND_CELLS:g} dx of a side or top face of the domain): the walls act on the food")
        imp = self.knife_impulse.numpy()[0].astype(float)
        mom = self.knife_moment.numpy()[0].astype(float)
        if self._press is not None:
            load = self._press_load.numpy().astype(float)
            self.press_force = -self._press_impulse.numpy()[0].astype(float) / span
            self.press_moment = -self._press_moment.numpy()[0].astype(float) / span
            self.press_load = load[:3]  # over the interval: sum dp_n u, sum dp_n v, sum dp_n
            self.press_load_centre = load[:2] / load[2] if abs(load[2]) > 0.0 else np.zeros(2)
            self.press_work = float(load[3])  # over the interval: sum dp . v_plate, the work the plate did on the material
            self.press_contacts = int(self._press_count.numpy()[0])
            self.press_penetration = float(self._press_maxpen.numpy()[0])
            acc = self._press_pen_acc.numpy().astype(float)
            self.press_capped = int(self._press_capped.numpy()[0])
            ft = self._press_ft_acc.numpy().astype(float)
            self.press_tangential = -ft / span  # the force on the plate, sideways [N]; zero with mu = 0
            self.press_clamped = int(self._press_clamped.numpy()[0])
            self.press_xi_max = float(self._press_ximax.numpy()[0])
            self.press_slip = float(self._press_slip.numpy()[0])
            self.press_penetration_wmean = float(acc[0] / acc[1]) if acc[1] > 0.0 else 0.0
            if self._press.footprint == "penalty":
                self.press_area_col = self.press_area  # the penalty weights are per particle column: one count per particle
            self.press_area = float(self._press_area.numpy()[0]) * self.dx * self.dx / max(self._press_substeps, 1)
            self.press_area_col = float(self._press_area_col.numpy()[0]) * self.dx * self.dx / max(self._press_substeps, 1)
        return -imp / span, -mom / span

    # -- queries -----------------------------------------------------------------------

    def positions(self) -> np.ndarray:
        """Particle positions, shape (N, 3)."""
        return self.x.numpy().astype(float)

    def pieces(self) -> np.ndarray:
        """Piece index of each particle, shape (N,)."""
        return self.piece.numpy().astype(int)

    def strain_energy(self) -> np.ndarray:
        """Strain energy density of each particle at the last step [J/m^3]."""
        return self.psi.numpy().astype(float)

    def crack_onset_height(self, c: int) -> float:
        """World height of the edge's lowest point in the food when cut c first cracked (NaN if not)."""
        w = float(self.first_crack.numpy()[c])
        if w > 999.0:
            return float("nan")
        o, _, _, e_w = self._cut_frames[c]
        return float(o[2] + w * e_w[2])

    def crack_front(self, c: int) -> np.ndarray:
        """Crack-front height of cut c per bin, in the cut's frame (1000 = not cracked)."""
        return self.front.numpy()[c].astype(float)

    def crack_area(self, c: int) -> float:
        """Crack area of cut c [m^2]: the bins' widths times the crack's height above the board.

        The board's height is taken in the cut's frame as board_z - o_z, the design's definition.
        """
        o = self._cut_frames[c][0]
        return crack_area_from_bins(
            self.front.numpy()[c], self.cut_bin_top.numpy()[c], self.cut_bin_width.numpy()[c], self.board_z - o[2]
        )

    def crack_area_paths(self, c: int) -> np.ndarray:
        """Crack area of cut c by the path that made it [m^2]: energy balance, pinch below the board, tear."""
        return self.area_path.numpy()[c].astype(float)

    def ledger(self, c: int) -> np.ndarray:
        """The work ledger of cut c, one entry per name in LEDGER_NAMES (energies in J)."""
        return self.crack_ledger.numpy()[c].astype(float)

    def knife_work_by_kind(self) -> np.ndarray:
        """The knife's work on the material by node kind [J], cumulative: edge nose, belly, crack face."""
        return self.kind_work.numpy().astype(float)

    def knife_impulse_by_kind(self) -> np.ndarray:
        """Impulse sum(dp) by node kind, shape (3, 3) [kg m/s], cumulative."""
        return self.kind_impulse.numpy().astype(float)

    def knife_side_impulse_by_kind(self) -> np.ndarray:
        """Side impulse sum(|dp . e_v|) by node kind [kg m/s], cumulative."""
        return self.kind_side.numpy().astype(float)

    def strain_energy_total(self) -> float:
        """Strain energy of the material, U = sum psi_p V_p [J]."""
        return float(self.psi.numpy().astype(float).sum() * self.particle_volume)

    def kinetic_energy(self) -> float:
        """Kinetic energy of the material, K = 1/2 sum m_p |v_p|^2 [J]."""
        v = self.v.numpy().astype(float)
        return float(0.5 * self.particle_mass * np.sum(v * v))

    def floating_count(self) -> int:
        """Particles of the bottom layer that now sit more than half a particle spacing above their start.

        The bottom layer is what started less than one spacing above the block's floor (the lattice's first
        layer sits at half a spacing, jittered by a tenth of one).
        """
        h = self.dx / self.config.particles_per_axis
        bottom = self.x0[:, 2] - self.block_min[2] < h
        lift = self.x.numpy().astype(float)[:, 2] - self.x0[:, 2]
        return int(np.count_nonzero(bottom & (lift > 0.5 * h)))

    def pre_board(self, c: int):
        """Cut c's crack state at the edge's first approach to the board, or None if it has not come.

        Keys: ``area`` (crack area [m^2]), ``height`` (the edge's lowest point above the board [m]),
        ``width_sum`` (sum of the bins' widths [m]), ``H`` (the block's height [m]), ``W`` (the knife's work
        on the material since the cut began [J]) and ``need_at_pinch`` (the crack's need at that step [J]).
        """
        return self._pre_board.get(c)

    def pre_board_ratio(self, c: int):
        """The design's pre-board crack ratio of cut c: area / (sum of bin widths * (H - height)), or None.

        The threshold is ``dilation * dx + 0.5 mm`` (see _track_pre_board). The legacy field
        ``cut_by_crack_before_board`` of solver_sweep.py uses a 1 mm threshold and the block's full width times H;
        the two differ, which is why both are reported.
        """
        p = self._pre_board.get(c)
        if p is None:
            return None
        return p["area"] / (p["width_sum"] * (p["H"] - p["height"]))

    def _track_pre_board(self):
        """Stores cut c's crack state the first time the blade's lowest edge point comes within
        ``dilation * dx + 0.5 mm`` of the board. Reads only; the physics never sees it.
        """
        c = self.active_cut
        if c < 0 or self._knife.enabled != 1 or c in self._pre_board:
            return
        low = self.knife_geometry.lowest_edge_point(self.knife_pose)
        height = float(low[2] - self.board_z)
        if height >= self.config.dilation * self.dx + 0.5e-3:
            return
        self._pre_board[c] = dict(
            area=self.crack_area(c),
            height=height,
            width_sum=float(self.cut_bin_width.numpy()[c].sum()),
            H=float(self.block_max[2] - self.block_min[2]),
            W=float(self.knife_work_by_kind().sum() - self._kind_work_at_start[c]),
            # The need of this very step (settled just before this read): what the crack asked for at the pinch
            # threshold, before any of it was paid.
            need_at_pinch=float(self.crack_ledger.numpy()[c, LEDGER_NAMES.index("need_last")]),
        )

    def piece_groups(self) -> np.ndarray:
        """Physical piece of each grid field, numbered from 0.

        ``n_pieces`` counts grid fields; two fields joined below an unfinished cut (a slit)
        are still one piece of tofu, so they share a group.
        """
        x, pc = self.positions(), self.pieces()
        parent = list(range(self.n_pieces))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        complete = [self.cut_complete(c, x=x, piece=pc) for c in range(self.n_cuts)]
        for a, b, c in self._pairs:
            if not complete[c]:
                parent[find(a)] = find(b)
        roots = [find(f) for f in range(self.n_pieces)]
        index = {r: i for i, r in enumerate(dict.fromkeys(roots))}
        return np.array([index[r] for r in roots], dtype=int)

    def connected_pieces(self) -> int:
        """Number of pieces that are physically apart (see ``piece_groups``)."""
        return len(np.unique(self.piece_groups()[np.unique(self.pieces())]))

    def crack_faces(self, x=None) -> np.ndarray:
        """Particles on the faces of an unfinished cut: near its plane and above its front.

        For drawing a slit: the split into fields runs across the whole plane from the start
        of a stroke, but the tofu is only open where the crack has run. A finished cut parts
        the tofu into separate pieces, which are drawn by their outlines instead.
        """
        if x is None:
            x = self.positions()
        mask = np.zeros(len(x), dtype=bool)
        fronts = self.front.numpy()
        for c in range(self.n_cuts):
            if self.cut_complete(c, x=x):
                continue
            o, e_u, e_v, e_w = self._cut_frames[c]
            rel = x - o
            near = np.abs(rel @ e_v) < 0.6 * self.dx
            if not near.any():
                continue
            bins = np.clip(np.floor((rel @ e_u - self.bin_umin) / self.dx).astype(int), 0, self.n_bins - 1)
            mask |= near & (rel @ e_w > fronts[c][bins])
        return mask

    def cut_complete(self, c: int, x=None, piece=None) -> bool:
        """Whether cut c's crack front reached the board everywhere the material crosses its plane.

        It counts as through once the front is inside the bottom layer of particles: what is
        left is thinner than one particle spacing, which the particles cannot tell from nothing,
        and the knife's crack often ends a fraction of a millimetre short of the board. A front
        that stops higher leaves a ligament, however thin, which holds until it tears; within 1.5
        cells, as it used to be, a 4.5 mm ligament left on purpose on a 4 mm grid parted by
        bookkeeping.
        """
        if c >= self.n_cuts:
            return False
        front = self._material_fronts(c, x)
        return bool(np.all(front < self._board_w(c) + self.dx / self.config.particles_per_axis))

    def ligament_height(self, c: int, x=None) -> float:
        """Height of the uncut material left under cut c's crack front, where most is left [m].

        0 once the cut counts as through (``cut_complete``); the material's whole height where
        the crack never started.
        """
        if c >= self.n_cuts or self.cut_complete(c, x):
            return 0.0
        front, top = self._material_fronts(c, x, with_top=True)
        return max(0.0, float(np.minimum(front, top).max()) - self._board_w(c))

    def _material_fronts(self, c: int, x=None, with_top=False):
        """Crack front of cut c in the bins the material crosses (within two cells of its plane).

        With ``with_top``, also the top of the material in each of those bins.
        """
        if x is None:
            x = self.positions()
        o, e_u, e_v, e_w = self._cut_frames[c]
        rel = x - o
        near = np.abs(rel @ e_v) < 2.0 * self.dx
        bins = np.floor((rel[near] @ e_u - self.bin_umin) / self.dx).astype(int)
        bins = np.clip(bins, 0, self.n_bins - 1)
        used, index = np.unique(bins, return_inverse=True)
        front = self.crack_front(c)[used]
        if not with_top:
            return front
        top = np.full(len(used), -np.inf)
        np.maximum.at(top, index, rel[near] @ e_w)
        return front, top
