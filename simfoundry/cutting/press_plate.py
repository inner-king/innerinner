# SPDX-License-Identifier: Apache-2.0
"""A press plate: a flat, rigid plate that presses the solver's material from above (design 0.3, section 4, route B).

The contact is judged on the material's top face, which comes from the particles, and not on the grid nodes. Each node
takes the highest particle top (z_p plus half a particle spacing) among the particles of the plate's footprint in its
support, so the footprint follows the particles and not the grid. A node whose face lies above the plate's underside
is pushed the way the blade's face is pushed in subgrid contact (``mpm._face_push``): its relative velocity along the
plate's underside normal cannot point up into the plate, and the tangential part is cut by Coulomb friction. The push
closes the gap in the time the plate takes to cross one cell (``mpm._face_required_at``), so a fast plate pushes harder.

Which nodes the push acts on is the footprint rule, chosen per plate (``PressPlateState.footprint``):

* ``"halo"`` (the default): every node whose support holds a footprint particle and whose face is above the underside.
  Those nodes reach one cell beyond the outline (the quadratic B-spline support), so the contact area is larger than
  the plate.
* ``"inside"``: only the nodes whose own position lies inside the outline.
* ``"area"``: every such node, weighted by w, the share of its cell (dx by dx, centred on the node) that lies under the
  plate. The push is scaled by w: v <- v + w (v_target - v), so dp = m w (v_target - v), and friction is scaled the same
  way. The weights sum to the plate's area, and they change continuously as the plate moves across a cell boundary.
  The area rule is written for a plate that is not yawed.

The plate does not read ``field_side`` or any piece number: the rule depends only on the node's position and its
velocity, so pieces that a cut has merged stay merged. The plate never adds to ``crack_work``, which counts the blade's
push on intact material only. A node in the blade's band is left to the blade's contact (a conservative rectangle around
the blade, as in ``mpm._grid_update``). After the plate pushes a node, the board condition is applied again there.

This module does not import ``mpm`` (``mpm`` imports it); the few lines copied from ``mpm`` say so where they are.
"""

from dataclasses import dataclass, field

import numpy as np
import warp as wp

FACE_NONE = -1.0e30  # the fill value of a node no footprint particle reaches
KT_RATIO = 0.5  # k_t : k_n, frozen by the 1-DOF check (design 4, 2026-11-15 01:20:47 and 01:24:53)
FOOTPRINT_RULES = {"halo": 0, "inside": 1, "area": 2, "penalty": 3}


@dataclass(frozen=True)
class PenaltyParams:
    """The particle-level penalty contact (footprint "penalty"; design 0.3 section 4, approved 2026-11-15 01:08:49).

    Attributes:
        kappa: stiffness factor, k_n = kappa m_p / dt^2 with dt the solver's full substep (not the partial last one).
        eta: damping ratio, c = eta sqrt(k_n m_p); the damping acts only while the penetration grows.
    The penetration used is capped at ``delta_max`` (2.0 mm, design 4, 2026-11-15 01:2x); the number of particles at the cap is
    recorded and must be 0 in the wall-free runs. The plate is horizontal, so its normal is z (a tilted plate is not supported
    yet; the tilt is recorded as 0). The moment arm's z is 0: the contact point is the plate's underside.
    The friction is the Cundall-Strack spring-slider on each particle. Its slip xi integrates the tangential relative
    velocity in the world x and y axes, not the plate's (u, v) axes: the spring and the damper are isotropic, so while
    the plate does not turn, the force is the same in either frame. Not modelled: a plate that turns (yaw) during
    contact should carry xi round with it; the error is about |xi| times the change of yaw (at most 0.05 mm of slip
    and under 1 degree of drift in the T2 runs, so about 1e-3 mm). A tilted plate (a pad tilt) must define xi in the
    plate's tangent plane. The spring is k_t = KT_RATIO k_n, the damper c_t = eta sqrt(k_t m_p), and the force is
    clamped at mu f_n (the slip state follows the clamp). mu = 0 is the normal contact only, with no friction code
    run. The plate's own ``friction`` must be 0 for this rule: the penalty's friction is ``mu`` here (design 4,
    2026-11-15 02:0x). The particle's top face is z_p + half a spacing; the penetration is measured from that face to
    the plate's underside.
    """

    kappa: float
    eta: float
    delta_max: float = 2.0e-3
    mu: float = 0.0

    def __post_init__(self):
        if not self.kappa > 0.0:
            raise ValueError("kappa must be positive")
        if not self.eta >= 0.0:
            raise ValueError("eta must not be negative")
        if not self.delta_max > 0.0:
            raise ValueError("delta_max must be positive")
        if not self.mu >= 0.0:
            raise ValueError("mu must not be negative")


@dataclass
class PressPlateState:
    """The plate's geometry and motion in the solver's world frame (m, s).

    Attributes:
        centre: (x, y, z) of the centre of the plate's underside; z is the underside height [m].
        yaw: rotation of the plate about z [rad]; its u axis is (cos yaw, sin yaw), its v axis (-sin yaw, cos yaw).
        half_u: half the plate's length along u [m].
        half_v: half its width along v [m].
        friction: Coulomb friction between the plate and the material. Provisional: 0.5 is the value of the earlier R4
            tests, and the friction of the gripper pad on tofu has not been measured.
        velocity: the plate's velocity over the last move [m/s]; zero until it moves.
        footprint: which nodes the push acts on: "halo" (the default), "inside", "area" or "penalty" (see the module docstring).
        penalty: the penalty parameters, required for footprint "penalty" and not used otherwise.
    """

    centre: np.ndarray
    yaw: float
    half_u: float
    half_v: float
    friction: float = 0.5
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    footprint: str = "halo"
    penalty: PenaltyParams | None = None

    def __post_init__(self):
        self.centre = np.asarray(self.centre, dtype=float).reshape(3)
        self.velocity = np.asarray(self.velocity, dtype=float).reshape(3)
        if not (self.half_u > 0.0 and self.half_v > 0.0):
            raise ValueError("the plate's half sizes must be positive")
        if self.friction < 0.0:
            raise ValueError("the plate's friction must not be negative")
        if self.footprint not in FOOTPRINT_RULES:
            raise ValueError(f"footprint must be one of {sorted(FOOTPRINT_RULES)}, not {self.footprint!r}")
        if self.footprint == "penalty" and self.penalty is None:
            raise ValueError('footprint "penalty" needs PenaltyParams (kappa, eta)')
        if self.footprint == "penalty" and self.friction != 0.0:
            raise ValueError('footprint "penalty" has no friction yet: its friction must be 0 (design 4, 2026-11-15 01:19:33)')

    def axes(self):
        """The plate's u and v axes, as 2-vectors in x and y."""
        c, s = float(np.cos(self.yaw)), float(np.sin(self.yaw))
        return np.array([c, s]), np.array([-s, c])

    def move(self, centre, yaw, dt):
        """Puts the plate at ``centre`` and ``yaw`` after a step of ``dt``; its velocity is the straight-line one.

        A plate that stays where it is has zero velocity, and the next move starts from where this one left it.
        """
        centre = np.asarray(centre, dtype=float).reshape(3)
        self.velocity = (centre - self.centre) / dt
        self.centre = centre
        self.yaw = float(yaw)


@wp.func
def _face_push(vel: wp.vec3, kvel: wp.vec3, nrm: wp.vec3, req: float, friction: float):
    """Copy of ``mpm._face_push``: the node velocity after a face push (the relative normal velocity becomes req if it
    is below req, and the tangential part is cut by friction with the normal impulse req - vn)."""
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


@wp.kernel
def press_face_scatter(
    x: wp.array(dtype=wp.vec3),
    centre_xy: wp.vec2,
    e_u: wp.vec2,
    e_v: wp.vec2,
    half_u: float,
    half_v: float,
    half_spacing: float,
    dx: float,
    top: wp.array3d(dtype=float),
):
    """Each particle inside the plate's footprint gives its top face (z_p plus half a spacing) to the nodes of its quadratic
    B-spline support (3 x 3 x 3), keeping the highest. A maximum does not depend on the order of the threads."""
    p = wp.tid()
    xp = x[p]
    d = wp.vec2(xp[0] - centre_xy[0], xp[1] - centre_xy[1])
    if wp.abs(wp.dot(d, e_u)) <= half_u and wp.abs(wp.dot(d, e_v)) <= half_v:
        gx = xp * (1.0 / dx)
        bx = int(wp.floor(gx[0] - 0.5))
        by = int(wp.floor(gx[1] - 0.5))
        bz = int(wp.floor(gx[2] - 0.5))
        face = xp[2] + half_spacing
        for i in range(3):
            for j in range(3):
                for kk in range(3):
                    wp.atomic_max(top, bx + i, by + j, bz + kk, face)


@wp.kernel
def press_contact(
    grid_m: wp.array4d(dtype=float),
    grid_v: wp.array4d(dtype=wp.vec3),
    top: wp.array3d(dtype=float),
    n_fields: int,
    dx: float,
    bottom: float,
    plate_v: wp.vec3,
    centre: wp.vec3,
    e_u: wp.vec2,
    e_v: wp.vec2,
    friction: float,
    board_k: int,
    board_mu: float,
    knife_on: int,
    knife_origin: wp.vec3,
    knife_e_u: wp.vec3,
    knife_e_v: wp.vec3,
    knife_band_u: float,
    knife_band_v: float,
    rule: int,
    half_u: float,
    half_v: float,
    impulse: wp.array(dtype=wp.vec3d),
    moment: wp.array(dtype=wp.vec3d),
    load: wp.array(dtype=wp.float64),
    contacts: wp.array(dtype=int),
    area: wp.array(dtype=wp.float64),
    area_col: wp.array(dtype=wp.float64),
):
    """The plate's push on the nodes whose face lies above its underside, after the grid update.

    ``rule`` is the footprint rule (0 halo, 1 inside, 2 area; see the module docstring). The accumulators are the momentum
    the nodes gain from the plate (``impulse``, ``moment`` about ``centre``), the sums of dp_n u, dp_n v and dp_n over the
    nodes (``load``, entries 0-2; dp_n is the normal impulse, u and v the node's offset in the plate's frame) and the work
    sum(dp . v_plate) (``load``, entry 3). ``contacts`` counts the node-field pairs in contact, that is whose face lies
    above the underside (and, for the inside and area rules, that count under the plate), pushed or not. ``area`` sums the
    weight of those pairs in cells: the halo and inside rules weigh 1, the area rule the share of the cell under the plate.
    ``area_col`` sums the same weight once per grid column: only the topmost contacted node of a column counts, so it is
    the contact area as seen from above (the push itself still acts on every contacted node).
    """
    i, j, k = wp.tid()
    face = top[i, j, k]
    if face < -1.0e29:  # FACE_NONE: no footprint particle in this node's support
        return
    if face <= bottom:  # the plate's underside is at or above the material's face here: no contact
        return
    xi = wp.vec3(float(i), float(j), float(k)) * dx
    if knife_on == 1:
        r = xi - knife_origin
        if wp.abs(wp.dot(r, knife_e_u)) <= knife_band_u and wp.abs(wp.dot(r, knife_e_v)) <= knife_band_v:
            return  # the blade's band: its own contact decides there
    rel_x = xi[0] - centre[0]
    rel_y = xi[1] - centre[1]
    off_u = wp.dot(wp.vec2(rel_x, rel_y), e_u)
    off_v = wp.dot(wp.vec2(rel_x, rel_y), e_v)
    w = float(1.0)
    top_layer = int(1)  # 0 when the node above is also in contact: the column is counted once, at its top
    if k + 1 < top.shape[2]:
        if top[i, j, k + 1] > bottom:
            top_layer = 0
    if rule == 1:  # inside: the node's own position must lie in the outline
        if wp.abs(off_u) > half_u or wp.abs(off_v) > half_v:
            return
    if rule == 2:  # area: the share of the node's cell under the plate, in the plate's frame (yaw 0 is checked in python)
        ov_u = wp.max(0.0, wp.min(off_u + 0.5 * dx, half_u) - wp.max(off_u - 0.5 * dx, -half_u))
        ov_v = wp.max(0.0, wp.min(off_v + 0.5 * dx, half_v) - wp.max(off_v - 0.5 * dx, -half_v))
        w = ov_u * ov_v / (dx * dx)
        if w <= 0.0:
            return
    # the required speed away from the plate closes the gap (face - bottom) in the time the plate takes to cross one cell
    req = (face - bottom) * wp.length(plate_v) / dx
    nrm = wp.vec3(0.0, 0.0, -1.0)  # the plate's underside normal, into the material
    for f in range(n_fields):
        m = grid_m[f, i, j, k]
        if m > 1.0e-14:
            wp.atomic_add(contacts, 0, 1)  # in contact: the face is above the underside, pushed or not
            wp.atomic_add(area, 0, wp.float64(w))
            if top_layer == 1:
                wp.atomic_add(area_col, 0, wp.float64(w))
            vel = grid_v[f, i, j, k]
            nv = _face_push(vel, plate_v, nrm, req, friction)
            if rule == 2:
                nv = vel + w * (nv - vel)
            if wp.length(nv - vel) > 0.0:
                if k <= board_k and nv[2] < 0.0:
                    # the board again, as in mpm._grid_update, since the plate may have pushed the node into it
                    vn = -nv[2]
                    vt = wp.vec3(nv[0], nv[1], 0.0)
                    vtl = wp.length(vt)
                    if vtl > 1.0e-12:
                        vt = vt * wp.max(0.0, 1.0 - board_mu * vn / vtl)
                    nv = vt
                dp = m * (nv - vel)
                grid_v[f, i, j, k] = nv
                dp64 = wp.vec3d(wp.float64(dp[0]), wp.float64(dp[1]), wp.float64(dp[2]))
                rc = wp.vec3d(wp.float64(rel_x), wp.float64(rel_y), wp.float64(xi[2] - centre[2]))
                wp.atomic_add(impulse, 0, dp64)
                wp.atomic_add(moment, 0, wp.cross(rc, dp64))
                dpn = wp.float64(-dp[2])  # dp . nrm
                wp.atomic_add(load, 0, dpn * wp.float64(off_u))
                wp.atomic_add(load, 1, dpn * wp.float64(off_v))
                wp.atomic_add(load, 2, dpn)
                wp.atomic_add(load, 3, wp.float64(wp.dot(dp, plate_v)))


@wp.func
def _bspline_w(fx: float, i: int):
    """Copy of ``mpm._bspline``: the quadratic B-spline weight of the three nodes around a particle (they sum to 1)."""
    if i == 0:
        return 0.5 * (1.5 - fx) * (1.5 - fx)
    if i == 1:
        return 0.75 - (fx - 1.0) * (fx - 1.0)
    return 0.5 * (fx - 0.5) * (fx - 0.5)


@wp.kernel
def press_penalty_scatter(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    piece: wp.array(dtype=int),
    centre: wp.vec3,
    e_u: wp.vec2,
    e_v: wp.vec2,
    half_u: float,
    half_v: float,
    plate_v: wp.vec3,
    spacing: float,
    particle_mass: float,
    kappa: float,
    eta: float,
    dt: float,
    dt_full: float,
    dx: float,
    grid_v: wp.array4d(dtype=wp.vec3),
    impulse: wp.array(dtype=wp.vec3d),
    moment: wp.array(dtype=wp.vec3d),
    load: wp.array(dtype=wp.float64),
    contacts: wp.array(dtype=int),
    area: wp.array(dtype=wp.float64),
    maxpen: wp.array(dtype=float),
    pen_acc: wp.array(dtype=wp.float64),
    delta_max: float,
    capped: wp.array(dtype=int),
    xi: wp.array(dtype=wp.vec2),
    mu: float,
    kt_ratio: float,
    ft_acc: wp.array(dtype=wp.float64),
    clamped: wp.array(dtype=int),
    ximax: wp.array(dtype=float),
    slip_acc: wp.array(dtype=wp.float64),
):
    """The penalty force on each particle, scattered to the grid as momentum before the grid update.

    Per particle p, in the plate's frame: the overlap share w_p of its spacing-by-spacing cell with the footprint (a product
    of the two 1-D shares, continuous in the plate's position); the penetration delta_p = (z_p + s/2) - underside, capped at
    delta_max; the normal force f_n = w_p (k_n delta_p + c max(d delta/dt, 0)) pushes the material down, out of the plate,
    with k_n = kappa m_p / dt_full^2 and c = eta sqrt(k_n m_p). The tangential part (friction, mu > 0 only): the slip xi_p
    integrates the particle's tangential velocity relative to the plate, xi += v_rel dt (the partial substep); the force
    f_t = -k_t xi - c_t v_rel with k_t = kt_ratio k_n and c_t = eta sqrt(k_t m_p); if |f_t| > mu f_n the force is clamped to
    mu f_n and xi is set so that it matches the clamped force. A particle out of contact has xi = 0. The impulse of this
    substep is (f_n n + f_t) dt with the partial substep ``dt``; the reaction on the plate is minus the sum of these impulses.
    The momentum added to the grid is that impulse spread with the particle's B-spline weights, so the grid gains exactly
    sum_p f_p dt. ``area`` sums w_p (s/dx)^2 (multiply by dx^2 for w_p s^2); ``maxpen`` keeps the largest penetration;
    ``pen_acc`` holds sum w_p delta_p and sum w_p; ``capped`` counts the particles at the penetration cap; ``ft_acc`` sums the
    tangential force times dt (x, y); ``clamped`` counts the particle-substeps at the friction limit; ``ximax`` keeps the
    largest slip magnitude; ``slip_acc`` sums |v_rel| dt over the clamped particle-substeps (the slip distance).
    """
    p = wp.tid()
    xp = x[p]
    rel = wp.vec2(xp[0] - centre[0], xp[1] - centre[1])
    cu = wp.dot(rel, e_u)
    cv = wp.dot(rel, e_v)
    ou = wp.max(0.0, wp.min(cu + 0.5 * spacing, half_u) - wp.max(cu - 0.5 * spacing, -half_u)) / spacing
    ov = wp.max(0.0, wp.min(cv + 0.5 * spacing, half_v) - wp.max(cv - 0.5 * spacing, -half_v)) / spacing
    w = ou * ov
    if w <= 0.0:
        xi[p] = wp.vec2(0.0, 0.0)
        return
    delta_raw = (xp[2] + 0.5 * spacing) - centre[2]
    if delta_raw <= 0.0:
        xi[p] = wp.vec2(0.0, 0.0)
        return
    delta = wp.min(delta_raw, delta_max)  # the penetration used, capped (the capped count is recorded)
    if delta_raw > delta_max:
        wp.atomic_add(capped, 0, 1)
    kn = kappa * particle_mass / (dt_full * dt_full)
    c = eta * wp.sqrt(kn * particle_mass)
    vp = v[p]
    rate = vp[2] - plate_v[2]  # d delta / dt
    fn = w * (kn * delta + c * wp.max(rate, 0.0))
    ft = wp.vec2(0.0, 0.0)
    if mu > 0.0:
        kt = kt_ratio * kn
        ct = eta * wp.sqrt(kt * particle_mass)
        vrel = wp.vec2(vp[0] - plate_v[0], vp[1] - plate_v[1])
        xs = xi[p] + vrel * dt  # the slip integrates the tangential relative velocity over the partial substep
        ft = -(kt * xs) - ct * vrel
        cap = mu * fn
        ftn = wp.length(ft)
        if ftn > cap:
            if ftn > 0.0:
                ft = ft * (cap / ftn)
            xs = -(ft + ct * vrel) / kt  # the slip follows the clamped force
            wp.atomic_add(clamped, 0, 1)
            wp.atomic_add(slip_acc, 0, wp.float64(wp.length(vrel) * dt))
        wp.atomic_max(ximax, 0, wp.length(xs))
        xi[p] = xs
        wp.atomic_add(ft_acc, 0, wp.float64(ft[0]) * wp.float64(dt))
        wp.atomic_add(ft_acc, 1, wp.float64(ft[1]) * wp.float64(dt))
    f = wp.vec3(ft[0], ft[1], -fn)
    imp = f * dt
    f_id = piece[p]
    gx = xp * (1.0 / dx)
    bx = int(wp.floor(gx[0] - 0.5))
    by = int(wp.floor(gx[1] - 0.5))
    bz = int(wp.floor(gx[2] - 0.5))
    fx = gx[0] - float(bx)
    fy = gx[1] - float(by)
    fz = gx[2] - float(bz)
    for i in range(3):
        wx = _bspline_w(fx, i)
        for j in range(3):
            wy = _bspline_w(fy, j)
            for kk in range(3):
                wz = _bspline_w(fz, kk)
                wp.atomic_add(grid_v, f_id, bx + i, by + j, bz + kk, wx * wy * wz * imp)
    imp64 = wp.vec3d(wp.float64(imp[0]), wp.float64(imp[1]), wp.float64(imp[2]))
    r64 = wp.vec3d(wp.float64(rel[0]), wp.float64(rel[1]), 0.0)  # the contact point is the underside: moment arm z = 0
    wp.atomic_add(impulse, 0, imp64)
    wp.atomic_add(moment, 0, wp.cross(r64, imp64))
    dpn = wp.float64(fn * dt)
    wp.atomic_add(load, 0, dpn * wp.float64(cu))
    wp.atomic_add(load, 1, dpn * wp.float64(cv))
    wp.atomic_add(load, 2, dpn)
    wp.atomic_add(load, 3, wp.float64(wp.dot(imp, plate_v)))
    wp.atomic_add(contacts, 0, 1)
    wp.atomic_add(area, 0, wp.float64(w) * wp.float64((spacing / dx) * (spacing / dx)))
    wp.atomic_max(maxpen, 0, delta)
    wp.atomic_add(pen_acc, 0, wp.float64(w) * wp.float64(delta))
    wp.atomic_add(pen_acc, 1, wp.float64(w))
