# SPDX-License-Identifier: Apache-2.0
"""Background placement for the one-arm dicing scenes: the rule of BG_PLACEMENT_RULE_coder1_ko.md (v1.2, md5 d306da43...).

The measurement is the inventory's method (bg_inventory_20261128/surface_and_topcam_v2.py), in the same order of random
draws, so the inventory's numbers come out again (positive_control). On top of it, the rule's conditions are checked for
a candidate board centre, in the background's own frame:

- S: the board footprint, and the support's region that must lie on the top, are on the flat region.
- V: no background surface stands more than 5 mm above the surface inside the work volume.
- C1: at most 5 % of the top camera's rays meet no mesh.
- C2: no top camera ray first meets an arm box (empty where no arm was scanned).
- C3: no top camera ray whose floor point lies under the bundle first meets a surface more than 5 mm above the surface.

The bundle (board, support, top camera) is fixed in the scene and the background is moved (background_pose). The board
footprint turns by psi in the background's frame, because the inventory rotated the rig by psi; its angle is
BOARD_YAW + psi. The support's shape comes from the base JSON's counter_support (base_counter_support, BG_PLACEMENT_RULE v1.3 §0).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation as Rot

CELL = 0.01  # the rule's cell (m)
LAYER_TOL = 0.005  # surface layer half-thickness (m), as the inventory
RAY_STEP_PX = 8  # pixel grid of the rays, as the inventory
MARCH_STEP = 0.002  # ray marching step (m)
HEIGHT_CELL = 0.005  # height map cell (m)
SAMPLES_PER_CELL = 16  # the inventory's density (the control's v2 sampler only)
SCORING_SAMPLER = "exact"  # the scoring method: exact triangle-cell clipping (v1.3 §2, §3); "grid" and "v2" are the checks
SCORING_SPACING = 0.001  # the scoring grid's spacing (m): 1 mm; the double-density check uses 0.5 mm
RAISED = 0.005  # V and C3: above the surface by more than this is raised (m)
W_MARGIN = 0.10  # work volume, horizontal margin (m) [hand]
W_HEIGHT = 0.40  # work volume, height above the surface (m) [hand]: the least W_top (BG_PLACEMENT_RULE v1.4 §3)
W_ARM_MARGIN = 0.05  # W_top over the arm's and knife's highest point above the counter (m) [hand] (v1.4)
W_ARM_LIMIT = 1.0  # the base's arm_top_z_above_counter_m from here on is refused (m) [hand] (v1.4)
ARM_TOP_KEY = "arm_top_z_above_counter_m"
W_TOP_FROM_ARM, W_TOP_DEFAULT = f"{ARM_TOP_KEY} + 0.05", "기본값(키 없음)"
C1_MAX = 0.05  # no-mesh share of the rays [BG_PLAN §2 rule 1]
GRID = 0.05  # candidate grid (m) [reduced]
BOARD_LONG, BOARD_SHORT = 0.3292, 0.2272  # boardfit footprint (round2.json)
BOARD_YAW = 0.0326  # angle of the boardfit footprint's long side from the scene x axis (rad)
KITCHEN_BOARD = (-0.1447, 0.0453)  # reference of the inventory camera's offsets (scene JSON, iter_1)


def quat_xyzw_to_mat(q):
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_triangles(usd, pose=None):
    """Triangles of a background USD, faces listed in holeIndices dropped, posed by (x y z qx qy qz qw) if given."""
    from pxr import Usd, UsdGeom  # only needed to read a background

    st = Usd.Stage.Open(usd)
    holes_total = 0
    out_pts = []
    cache = UsdGeom.XformCache()
    out = []
    for p in st.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts = np.array(m.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.array(m.GetFaceVertexCountsAttr().Get())
        idx = np.array(m.GetFaceVertexIndicesAttr().Get())
        hole = m.GetHoleIndicesAttr().Get()
        keep_face = np.ones(len(counts), dtype=bool)
        if hole is not None and len(hole):
            keep_face[np.array(hole)] = False
            holes_total += len(hole)
        rel, _ = cache.ComputeRelativeTransform(p, st.GetDefaultPrim())
        w = (np.c_[pts, np.ones(len(pts))] @ np.array(rel))[:, :3]
        if pose is not None:
            w = w @ quat_xyzw_to_mat(pose[3:]).T + np.asarray(pose[:3])
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        tl = []
        for k in np.unique(counts):
            s = starts[(counts == k) & keep_face]
            for j in range(1, k - 1):
                tl.append(np.stack([idx[s], idx[s + j], idx[s + j + 1]], 1))
        out.append(w[np.concatenate(tl)])
        out_pts.append(w[np.unique(idx[np.repeat(keep_face, counts)])])
    return np.concatenate(out), np.concatenate(out_pts), holes_total


def area_samples(T, spacing, rng):
    """Points on every triangle, about one per spacing^2 / 4 of area (at least the centroid)."""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    n = np.clip(np.ceil(area / (spacing * spacing / 16.0)).astype(int), 1, 1000000)
    rep = np.repeat(np.arange(len(T)), n)
    r1, r2 = rng.random(len(rep)), rng.random(len(rep))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    pts = T[rep, 0] + r1[:, None] * e1[rep] + r2[:, None] * e2[rep]
    return np.concatenate([pts, T.mean(1)]), np.r_[np.repeat(area / n, n), np.zeros(len(T))]


def max_rectangle(mask):
    """Largest axis-aligned all-True rectangle: (area_cells, r0, r1, c0, c1) inclusive, rows = x, cols = y."""
    best = (0, 0, -1, 0, -1)
    h = np.zeros(mask.shape[1], dtype=int)
    for r in range(mask.shape[0]):
        h = np.where(mask[r], h + 1, 0)
        stack = []
        for c in range(len(h) + 1):
            cur = h[c] if c < len(h) else 0
            start = c
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                if hh * (c - s) > best[0]:
                    best = (hh * (c - s), r - hh + 1, r, s, c - 1)
                start = s
            stack.append((start, cur))
    return best


def convex_inside(points, quad, tol=0.0):
    """Points (N, 2) inside the convex polygon quad (corners in order, either sense).

    tol (m): a point up to this far outside an edge still counts as inside (0: exactly on the edge counts).
    """
    pts = np.asarray(points, float).reshape(-1, 2)
    quad = np.asarray(quad, float)
    area2 = np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - np.roll(quad[:, 0], -1) * quad[:, 1])
    sense = 1.0 if area2 >= 0 else -1.0  # the polygon's orientation, from its signed area
    inside = np.ones(len(pts), dtype=bool)
    for i in range(len(quad)):
        a, b = quad[i], quad[(i + 1) % len(quad)]
        cr = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])  # the distance times the edge's length
        inside &= sense * cr >= -tol * np.hypot(b[0] - a[0], b[1] - a[1])
    return inside


def board_corners(centre, psi_deg):
    """The boardfit footprint in the background frame: its long side at BOARD_YAW + psi from the x axis.

    BOARD_YAW is in radians (the round2 yaw); psi is in degrees. Only psi is converted.
    """
    a = BOARD_YAW + np.radians(psi_deg)
    u = np.array([np.cos(a), np.sin(a)])
    v = np.array([-np.sin(a), np.cos(a)])
    c = np.asarray(centre, float)
    return np.array([c + sx * BOARD_LONG / 2 * u + sy * BOARD_SHORT / 2 * v for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


@dataclass
class Support:
    """The pedestal in the background frame, and the region of it that must lie on the top (from the base JSON)."""

    pedestal: np.ndarray  # 4 corners, background frame (V and C3 use it)
    on_top: np.ndarray  # convex polygon, background frame (S uses it)
    edge_estimated: object = None  # recorded with each score (research 3 to say what it means)
    share: float = None
    r: float = None


BOARDFIT_SCENE_SHA = "b9173cb056106e9a35c0f31db1f185b7c34e12034e6748e311898c60d4b82d9b"  # reconstructed_og_scene.json
BOARDFIT_C_G = (-0.1986, 0.0099)  # the boardfit board's footprint centre in the scene (round2.json centre_xy)
BASE_TOL = 0.001  # the base -> world transform must reproduce check_world within this (m) [hand]
EDGE_TOL = 1e-6  # the on-counter polygon may touch the footprint's edges; this far outside still counts (m) [hand]
SHARE_TOL = 0.005  # the re-measured on-counter share against the declared one [hand]


class BaseRejected(ValueError):
    """The base JSON is not usable: its counter support fails a check (BG_PLACEMENT_RULE v1.3 §0)."""


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _convex_ccw(poly):
    """True for a convex polygon listed counter-clockwise: no clockwise turn, positive area. A straight vertex (three points
    on one line, as a point on an edge) is allowed; a repeated vertex is not."""
    n = len(poly)
    if n < 3 or _area(poly) <= 0:
        return False
    for i in range(n):
        a, b, c = poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
        u, v = b - a, c - b
        lens = np.hypot(*u) * np.hypot(*v)
        if lens <= 0:
            return False
        if (u[0] * v[1] - u[1] * v[0]) / lens < -1e-9:  # the sine of the turn: negative is clockwise
            return False
    return True


def _world_of(base_xy, pos_xy, yaw):
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.asarray(base_xy, float) @ R.T + np.asarray(pos_xy, float)


def work_top(base):
    """The work volume's top above the counter for a base file's content (BG_PLACEMENT_RULE v1.4 §3):
    W_top = max(W_HEIGHT, arm_top_z_above_counter_m + W_ARM_MARGIN), W_HEIGHT without the key. Returns (W_top, its source,
    the key's value or None).

    Raises:
        BaseRejected: the key is there and not a finite positive number under W_ARM_LIMIT.
    """
    if ARM_TOP_KEY not in base:
        return W_HEIGHT, W_TOP_DEFAULT, None
    value = base[ARM_TOP_KEY]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 < value < W_ARM_LIMIT):
        raise BaseRejected(f"{ARM_TOP_KEY} must be a number in (0, {W_ARM_LIMIT}) m, not {value!r}")
    return max(W_HEIGHT, float(value) + W_ARM_MARGIN), W_TOP_FROM_ARM, float(value)


def base_counter_support(path, centre, psi_deg, c_g=BOARDFIT_C_G, scene_json=None):
    """Reads the base JSON's counter_support (agreed with research 3, BG_PLACEMENT_RULE v1.3 §0) and returns the support
    in the background frame. Raises BaseRejected when a check fails.

    Keys (RULE_v6 §3): pos_m, yaw_rad (the robot base in the scene world); counter_support: frame "robot_base",
    footprint_xy_m (4 points, counter-clockwise, the pedestal in the base frame), on_counter_xy_m (a convex polygon,
    counter-clockwise, inside the footprint), r, on_counter_share, edge_estimated, rule, check_world {scene_json_sha256,
    footprint_xy_m, on_counter_xy_m} (the same points in the world, in the same order).

    Checks, and only these (the lead's list): convex and counter-clockwise polygons; the on-counter polygon inside the
    footprint; the re-measured area ratio equal to on_counter_share within SHARE_TOL and at least r; the base -> world
    transform reproduces check_world within BASE_TOL; the scene is the boardfit scene (its hash, and the file's when
    scene_json is given). The on-counter polygon is not assumed to lie on any side: a rotated robot gives a diagonal one.
    """
    j = json.loads(Path(path).read_text())
    cs = j["counter_support"]
    if cs.get("frame") != "robot_base":
        raise BaseRejected(f"frame must be robot_base, got {cs.get('frame')!r}")
    foot = np.asarray(cs["footprint_xy_m"], float)
    on = np.asarray(cs["on_counter_xy_m"], float)
    if foot.shape != (4, 2) or not _convex_ccw(foot):
        raise BaseRejected("footprint_xy_m must be 4 points, counter-clockwise, convex")
    if on.ndim != 2 or len(on) < 3 or not _convex_ccw(on):
        raise BaseRejected("on_counter_xy_m must be a convex polygon of 3 or more points, counter-clockwise")
    if not np.all(convex_inside(on, foot, tol=EDGE_TOL)):
        raise BaseRejected("on_counter_xy_m lies outside the footprint")
    share = _area(on) / _area(foot)
    declared = float(cs["on_counter_share"])
    if abs(share - declared) > SHARE_TOL:
        raise BaseRejected(f"re-measured on-counter share {share:.4f} differs from declared {declared:.4f} by more than {SHARE_TOL}")
    if share < float(cs["r"]):
        raise BaseRejected(f"on-counter share {share:.4f} is below r = {cs['r']}")
    chk = cs["check_world"]
    if chk["scene_json_sha256"] != BOARDFIT_SCENE_SHA:
        raise BaseRejected("check_world's scene is not the boardfit scene")
    if scene_json is not None:
        import hashlib
        if hashlib.sha256(Path(scene_json).read_bytes()).hexdigest() != BOARDFIT_SCENE_SHA:
            raise BaseRejected("the scene JSON's sha256 is not the boardfit scene's")
    pos = np.asarray(j["pos_m"], float)[:2]
    yaw = float(j["yaw_rad"])
    for name, base_pts in (("footprint_xy_m", foot), ("on_counter_xy_m", on)):
        mine = _world_of(base_pts, pos, yaw)
        theirs = np.asarray(chk[name], float)
        if theirs.shape != mine.shape:
            raise BaseRejected(f"check_world {name} has {len(theirs)} points, the base gives {len(mine)}")
        err = float(np.max(np.linalg.norm(mine - theirs, axis=1)))
        if err > BASE_TOL:
            raise BaseRejected(f"base -> world transform misses check_world {name} by {err * 1000:.2f} mm (more than 1 mm)")
    # the support in the background frame: p_bg = c* + Rz(psi)(p_world - c_g)
    fw = _world_of(foot, pos, yaw) - np.asarray(c_g, float)
    ow = _world_of(on, pos, yaw) - np.asarray(c_g, float)
    a = np.radians(psi_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return Support(pedestal=fw @ R.T + np.asarray(centre, float), on_top=ow @ R.T + np.asarray(centre, float),
                   edge_estimated=cs.get("edge_estimated"), share=share, r=float(cs["r"]))


def background_pose(psi_deg, R_bg, t_bg, cstar, cg, dz):
    """New pose (rotation matrix, translation) of the background, so that the bundle at c_g sits over c* (background frame).

    p_world = c_g3 + Rz(-psi)(T_bg p - c*3) + dz e_z, with T_bg p = R_bg p + t_bg, c*3 = (c*, 0), c_g3 = (c_g, 0)
    (BG_PLACEMENT_RULE §1). Written as p_world = R_new p + t_new, the translation includes the background's own offset t_bg.
    """
    Rz = Rot.from_euler("z", -np.radians(psi_deg))
    cstar3 = np.r_[np.asarray(cstar, float), 0.0]
    cg3 = np.r_[np.asarray(cg, float), 0.0]
    R_new = (Rz * Rot.from_matrix(R_bg)).as_matrix()
    t_new = Rz.apply(np.asarray(t_bg, float) - cstar3) + cg3 + np.array([0.0, 0.0, dz])
    return R_new, t_new


@dataclass
class Background:
    """A measured background, with its surface, and the top camera set up for a board centre."""

    usd: str
    surf: object = None
    hm: np.ndarray = None  # the surface below the eye: the first hits
    vm: np.ndarray = None  # the surface at or below the work volume's top (h + w_top): V reads this, the raised cells above h + RAISED
    w_top: float = W_HEIGHT
    hx0: float = 0.0
    hy0: float = 0.0
    rect: tuple = None
    holes: int = 0
    camera: dict = field(default_factory=dict)
    yaw_deg: float = 0.0
    ref_centre: tuple = None  # the centre the height map is built around (the default board centre)
    eye_off: np.ndarray = None
    R_cam: np.ndarray = None
    rays: np.ndarray = None
    rays_shape: tuple = None
    sampler: str = SCORING_SAMPLER

    @classmethod
    def measure(cls, usd, camera_json, *, pose=None, zband=None, close_cells=0, ref_xy, yaw_deg=0.0,
                board=None, sampler=SCORING_SAMPLER, spacing=SCORING_SPACING, seed=0,
                samples_per_cell=SAMPLES_PER_CELL, height_samples_per_cell=SAMPLES_PER_CELL, w_top=W_HEIGHT):
        """Steps (a) and (b) of the inventory's method, in their order: the surface, then the height map around the
        reference centre. sampler "grid" (the scoring method) is deterministic; "v2" is the inventory's random sampler
        (seed, samples_per_cell and height_samples_per_cell as the inventory used), for the positive control only."""
        with open(camera_json) as fh:
            camera = json.load(fh)
        T, VIS, holes = load_triangles(usd, pose)
        rng = np.random.default_rng(seed)
        lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
        self = cls(usd=usd, holes=holes, camera=camera, yaw_deg=yaw_deg, sampler=sampler, w_top=float(w_top))
        self.surf = _surface(T, lo, hi, rng, zband, close_cells, sampler, spacing, samples_per_cell)
        self.rect = self.surf.rect
        centre = (board if board is not None else ((self.rect[0] + self.rect[1]) / 2, (self.rect[2] + self.rect[3]) / 2))
        self.ref_centre = tuple(centre)
        self.eye_off, self.R_cam = camera_offset(camera, ref_xy, yaw_deg)
        eye_z = self.surf.h + self.eye_off[2]
        self.hm, self.hx0, self.hy0 = _height_map(self.surf, centre, eye_z, rng, sampler, spacing, height_samples_per_cell)
        # V's map: the surface cut at the work volume's top, so a face above the top is cut off rather than dropped whole
        self.vm, _, _ = _height_map(self.surf, centre, self.surf.h + self.w_top, rng, sampler, spacing, height_samples_per_cell)
        self.rays, self.rays_shape = pixel_directions(camera, self.R_cam)
        return self

    def eye(self, centre):
        return np.array([centre[0], centre[1], self.surf.h]) + self.eye_off

    def first_hits(self, centre):
        return _first_hits(self.surf, self.hm, self.hx0, self.hy0, self.eye(centre), self.rays)

    def classes(self, centre):
        return classify(self.surf, self.first_hits(centre))


def grid_chunks(T, spacing, max_points=2_000_000):
    """Deterministic points on triangles, as (points, weights) chunks: in each triangle a regular grid with
    m = ceil(longest edge / spacing) subdivisions, at barycentric ((i + 1/3)/m, (j + 1/3)/m) for i + j < m. Each point
    carries an equal share of the triangle's area. No random draws: the same input gives the same points."""
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    ok = np.nonzero(area > 0)[0]
    longest = np.maximum(np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)),
                         np.linalg.norm(e2 - e1, axis=1))
    m_all = np.maximum(1, np.ceil(longest / spacing).astype(int))
    for m in np.unique(m_all[ok]):
        idx = ok[m_all[ok] == m]
        bi, bj = np.nonzero(np.add.outer(np.arange(m), np.arange(m)) < m)
        K = len(bi)
        u = (bi + 1.0 / 3.0) / m
        v = (bj + 1.0 / 3.0) / m
        per = max(1, max_points // K)
        for s in range(0, len(idx), per):
            sub = idx[s:s + per]
            pts = (T[sub, 0][:, None, :] + u[None, :, None] * e1[sub][:, None, :] + v[None, :, None] * e2[sub][:, None, :])
            w = np.repeat((area[sub] / K)[:, None], K, axis=1)
            yield pts.reshape(-1, 3), w.reshape(-1)


def clip_below(T, zlimit):
    """The triangles (N, 3, 3) cut at the plane z = zlimit, keeping their part at or below it, exactly.

    A triangle below the plane stays, one above it goes, and one across it becomes one or two triangles whose new vertices
    lie on the plane. Each edge contributes its start vertex when that is at or below the plane, and its crossing when the
    edge changes side; the resulting convex polygon (at most four vertices) is fanned into triangles.
    """
    T = np.asarray(T, float).reshape(-1, 3, 3)
    n = len(T)
    if n == 0:
        return T
    inside = T[:, :, 2] <= zlimit  # (N, 3)
    pts = np.zeros((n, 6, 3))
    ok = np.zeros((n, 6), dtype=bool)
    for i in range(3):
        j = (i + 1) % 3
        Pi, Pj = T[:, i], T[:, j]
        pts[:, 2 * i] = Pi
        ok[:, 2 * i] = inside[:, i]
        cross = inside[:, i] != inside[:, j]  # one end at or below the plane, the other above: dz is not zero
        dz = Pj[:, 2] - Pi[:, 2]
        t = np.divide(zlimit - Pi[:, 2], dz, out=np.zeros(n), where=cross)
        X = Pi + t[:, None] * (Pj - Pi)
        X[:, 2] = zlimit
        pts[:, 2 * i + 1] = X
        ok[:, 2 * i + 1] = cross
    order = np.argsort(~ok, axis=1, kind="stable")  # the valid vertices first, in their order
    poly = np.take_along_axis(pts, order[:, :, None], axis=1)
    m = ok.sum(1)
    out = [np.stack([poly[:, 0], poly[:, k], poly[:, k + 1]], axis=1)[(k + 1) < m] for k in range(1, 5)]
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def exact_cell_fields(T, cell, x0, y0, nx, ny, zlimit=np.inf, need_area=True, chunk=150_000):
    """Exact per-cell fields of a set of triangles, with no sampling (BG_PLACEMENT_RULE v1.3 §2, §3).

    The triangles are first cut at zlimit (clip_below), so the fields describe the surface at or below it.
    zmax[ix, iy]: the highest surface z over the cell (-inf where there is no surface at or below zlimit).
    area[ix, iy]: the area of the surface's projection onto xy inside the cell (m^2), summed over the triangles.

    A triangle meets a cell in a convex polygon whose vertices are candidates: the triangle's vertices inside the cell,
    the crossings of its edges with the cell's four sides, and the cell's corners inside the triangle (z interpolated
    there). The highest z is the largest valid candidate's; the area is the polygon's, walked around the centroid of its
    candidates. Only points of the triangles inside the cell are candidates, so nothing is invented.
    """
    zmax = np.full((nx, ny), -np.inf)
    area = np.zeros((nx, ny)) if need_area else None
    if np.isfinite(zlimit):
        T = clip_below(T, zlimit)
    if len(T) == 0:
        return zmax, area
    lo = T[:, :, :2].min(1)
    hi = T[:, :, :2].max(1)
    ix0 = np.clip(np.floor((lo[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    ix1 = np.clip(np.floor((hi[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy0 = np.clip(np.floor((lo[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    iy1 = np.clip(np.floor((hi[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    sx, sy = ix1 - ix0 + 1, iy1 - iy0 + 1
    counts = sx * sy
    cum = np.cumsum(counts)
    eps = 1e-12
    start = 0
    while start < len(T):
        base = int(cum[start - 1]) if start > 0 else 0
        end = max(int(np.searchsorted(cum, base + chunk, side="right")), start + 1)
        tri = np.arange(start, min(end, len(T)))
        start = end
        c = counts[tri]
        total = int(c.sum())
        rep = np.repeat(tri, c)
        k = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        syr = np.repeat(sy[tri], c)
        ix = np.repeat(ix0[tri], c) + k // syr
        iy = np.repeat(iy0[tri], c) + k % syr
        xa, ya = x0 + ix * cell, y0 + iy * cell
        xb, yb = xa + cell, ya + cell
        A, B, C = T[rep, 0], T[rep, 1], T[rep, 2]
        X, Y, Z, M = [], [], [], []
        for V in (A, B, C):  # (a) the triangle's vertices inside the cell
            X.append(V[:, 0]); Y.append(V[:, 1]); Z.append(V[:, 2])
            M.append((V[:, 0] >= xa - eps) & (V[:, 0] <= xb + eps) & (V[:, 1] >= ya - eps) & (V[:, 1] <= yb + eps))
        for P_, Q_ in ((A, B), (B, C), (C, A)):  # (b) the edges' crossings with the cell's sides
            dx, dy = Q_[:, 0] - P_[:, 0], Q_[:, 1] - P_[:, 1]
            for axis, side in ((0, xa), (0, xb), (1, ya), (1, yb)):
                d = dx if axis == 0 else dy
                ok = np.abs(d) > 1e-15
                t = np.divide(side - P_[:, axis], d, out=np.zeros(total), where=ok)
                px = P_[:, 0] + t * dx
                py = P_[:, 1] + t * dy
                if axis == 0:
                    px = np.full(total, 0.0) + side
                else:
                    py = np.full(total, 0.0) + side
                other = py if axis == 0 else px
                lo_b, hi_b = (ya, yb) if axis == 0 else (xa, xb)
                within = (other >= lo_b - eps) & (other <= hi_b + eps)
                X.append(px); Y.append(py); Z.append(P_[:, 2] + t * (Q_[:, 2] - P_[:, 2]))
                M.append(ok & (t >= -eps) & (t <= 1 + eps) & within)
        det = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1])
        okd = np.abs(det) > 1e-18
        dd = np.where(okd, det, 1.0)
        for cx, cy in ((xa, ya), (xb, ya), (xb, yb), (xa, yb)):  # (c) the cell's corners inside the triangle
            u = ((cx - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (cy - A[:, 1])) / dd
            v = ((B[:, 0] - A[:, 0]) * (cy - A[:, 1]) - (cx - A[:, 0]) * (B[:, 1] - A[:, 1])) / dd
            X.append(cx); Y.append(cy)
            Z.append(A[:, 2] + u * (B[:, 2] - A[:, 2]) + v * (C[:, 2] - A[:, 2]))
            M.append(okd & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps))
        Xs = np.stack([np.broadcast_to(x, (total,)) for x in X], 1)
        Ys = np.stack([np.broadcast_to(y, (total,)) for y in Y], 1)
        Zs = np.stack([np.broadcast_to(z, (total,)) for z in Z], 1)
        Ms = np.stack(M, 1)  # the triangles are already cut at zlimit: every candidate is at or below it
        has = Ms.any(1)
        zpair = np.where(Ms, Zs, -np.inf).max(1)
        if has.any():
            np.maximum.at(zmax, (ix[has], iy[has]), zpair[has])
        if need_area:
            cnt = Ms.sum(1)
            rows = np.arange(total)
            first = np.argmax(Ms, axis=1)
            Xv = np.where(Ms, Xs, Xs[rows, first][:, None])
            Yv = np.where(Ms, Ys, Ys[rows, first][:, None])
            w = np.maximum(cnt, 1)
            mx = (Xv * Ms).sum(1) / w
            my = (Yv * Ms).sum(1) / w
            dxv, dyv = Xv - mx[:, None], Yv - my[:, None]
            order = np.argsort(np.arctan2(dyv, dxv), axis=1)
            dxs = np.take_along_axis(dxv, order, axis=1)
            dys = np.take_along_axis(dyv, order, axis=1)
            cross = dxs * np.roll(dys, -1, axis=1) - np.roll(dxs, -1, axis=1) * dys
            a = np.where(cnt >= 3, 0.5 * np.abs(cross.sum(1)), 0.0)
            np.add.at(area, (ix, iy), a)
    return zmax, area


def _iter_samples(T, cell, sampler, rng, spacing, density):
    """(points, weights) chunks of the layer or the triangles: the inventory's random area samples in one chunk ("v2"),
    or the deterministic grid ("grid")."""
    if sampler == "v2":
        yield area_samples(T, cell * np.sqrt(16.0 / density), rng)
    elif sampler == "grid":
        yield from grid_chunks(T, spacing)
    else:
        raise ValueError(f"unknown sampler {sampler!r}")


def _surface(T, lo, hi, rng, zband, close_cells, sampler, spacing, samples_per_cell):
    from types import SimpleNamespace

    c = T.mean(1)
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    cr = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ok = area > 0
    nz = np.zeros(len(T))
    nz[ok] = cr[ok, 2] / (2 * area[ok])
    hor = ok & (np.abs(nz) > 0.95)
    if zband is not None:
        hor &= np.abs(c[:, 2]) <= zband
    z = c[hor, 2]
    bins = np.arange(np.floor(z.min() / 0.002) * 0.002, z.max() + 0.004, 0.002)
    hist, edges = np.histogram(z, bins=bins, weights=area[hor])
    i = int(np.argmax(hist))
    h0 = 0.5 * (edges[i] + edges[i + 1])
    lay = hor & (np.abs(c[:, 2] - h0) <= LAYER_TOL)
    h = float(np.average(c[lay, 2], weights=area[lay]))
    x0, y0 = lo[0] - 2 * CELL, lo[1] - 2 * CELL
    nx, ny = int(np.ceil((hi[0] - x0) / CELL)) + 3, int(np.ceil((hi[1] - y0) / CELL)) + 3
    if sampler == "exact":
        _, cov = exact_cell_fields(T[lay], CELL, x0, y0, nx, ny, need_area=True)
    else:
        cov = np.zeros((nx, ny))
        for P, A in _iter_samples(T[lay], CELL, sampler, rng, spacing, samples_per_cell):
            ix, iy = ((P[:, 0] - x0) / CELL).astype(int), ((P[:, 1] - y0) / CELL).astype(int)
            np.add.at(cov, (ix, iy), A)
    flat = cov >= 0.5 * CELL * CELL
    if close_cells > 0:
        flat = ndimage.binary_closing(flat, structure=np.ones((2 * close_cells + 1,) * 2, dtype=bool))
    lab, nlab = ndimage.label(flat)
    sizes = ndimage.sum(flat, lab, range(1, nlab + 1))
    main = lab == (int(np.argmax(sizes)) + 1)
    filled = ndimage.binary_fill_holes(main)
    _, r0, r1, c0, c1 = max_rectangle(main)
    rect = (x0 + r0 * CELL, x0 + (r1 + 1) * CELL, y0 + c0 * CELL, y0 + (c1 + 1) * CELL)
    return SimpleNamespace(T=T, lo=lo, hi=hi, h=h, x0=x0, y0=y0, nx=nx, ny=ny, main=main, filled=filled, rect=rect)


def _height_map(surf, centre, eye_z, rng, sampler, spacing, density):
    """The highest surface z per height cell, of the surface below eye_z (the eye's height for the first hits; the work
    volume's top for V)."""
    T = surf.T
    c = T.mean(1)
    # <= and not <: V's band is closed at the top, so a flat face lying on the limit is kept
    keep_t = (T[:, :, 2].min(1) <= eye_z) & (np.hypot(c[:, 0] - centre[0], c[:, 1] - centre[1]) <= 2.0)
    hx0, hy0 = surf.lo[0] - HEIGHT_CELL, surf.lo[1] - HEIGHT_CELL
    hnx = int(np.ceil((surf.hi[0] - hx0) / HEIGHT_CELL)) + 2
    hny = int(np.ceil((surf.hi[1] - hy0) / HEIGHT_CELL)) + 2
    if sampler == "exact":
        hm, _ = exact_cell_fields(T[keep_t], HEIGHT_CELL, hx0, hy0, hnx, hny, zlimit=eye_z, need_area=False)
        return hm, hx0, hy0
    hm = np.full((hnx, hny), -np.inf)
    for Q, _ in _iter_samples(T[keep_t], HEIGHT_CELL, sampler, rng, spacing, density):
        Q = Q[Q[:, 2] <= eye_z]
        qx, qy = ((Q[:, 0] - hx0) / HEIGHT_CELL).astype(int), ((Q[:, 1] - hy0) / HEIGHT_CELL).astype(int)
        np.maximum.at(hm, (qx, qy), Q[:, 2])
    return hm, hx0, hy0


def camera_offset(cam, ref_xy, yaw_deg):
    """The top camera relative to (centre, surface) and its rotation, rigged by yaw (the inventory's psi)."""
    eye_k = np.array(cam["position"], dtype=float)
    R = quat_xyzw_to_mat(cam["orientation"])
    off = eye_k - np.array([ref_xy[0], ref_xy[1], 0.0])
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ off, Rz @ R


def pixel_directions(cam, R, step_px=RAY_STEP_PX):
    W, H, f = cam["image_width"], cam["image_height"], cam["focal_length_px"]
    us = np.arange(step_px / 2, W, step_px)
    vs = np.arange(step_px / 2, H, step_px)
    U, V = np.meshgrid(us, vs)
    d_cam = np.stack([(U - W / 2) / f, -(V - H / 2) / f, -np.ones_like(U)], -1).reshape(-1, 3)
    d = d_cam @ R.T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d, (len(vs), len(us))


def _first_hits(surf, hm, hx0, hy0, eye, d):
    """Marches each ray down to h - 1 m; the first hit point, NaN where the ray meets no mesh."""
    n = len(d)
    t_end = (surf.h - 1.0 - eye[2]) / d[:, 2]
    hit_pt = np.full((n, 3), np.nan)
    active = np.ones(n, dtype=bool)
    t = np.zeros(n)
    hnx, hny = hm.shape
    while active.any():
        t[active] += MARCH_STEP
        p = eye + t[:, None] * d
        cx = ((p[:, 0] - hx0) / HEIGHT_CELL).astype(int)
        cy = ((p[:, 1] - hy0) / HEIGHT_CELL).astype(int)
        inside = (cx >= 0) & (cx < hnx) & (cy >= 0) & (cy < hny)
        hz = np.full(n, -np.inf)
        hz[inside] = hm[cx[inside], cy[inside]]
        newhit = active & (p[:, 2] <= hz)
        hit_pt[newhit] = p[newhit]
        active &= ~newhit
        active &= t < t_end
    return hit_pt


def classify(surf, hit_pt):
    """The inventory's classes of the first hits: surface, other_h, raised_1-5cm, raised_>5cm, lower_1-5cm, lower_>5cm, no_mesh."""
    h = surf.h
    m = ~np.isnan(hit_pt[:, 0])
    hz = hit_pt[:, 2]
    n = len(hit_pt)
    cls = np.full(n, "no_mesh", dtype=object)
    near = m & (np.abs(hz - h) <= 0.01)
    gx = np.zeros(n, dtype=int)
    gy = np.zeros(n, dtype=int)
    gx[m] = np.clip(((hit_pt[m, 0] - surf.x0) / CELL).astype(int), 0, surf.nx - 1)
    gy[m] = np.clip(((hit_pt[m, 1] - surf.y0) / CELL).astype(int), 0, surf.ny - 1)
    on_main = np.zeros(n, dtype=bool)
    on_main[m] = surf.filled[gx[m], gy[m]]
    cls[near & on_main] = "surface"
    cls[near & ~on_main] = "other_h"
    cls[m & (hz > h + 0.01) & (hz <= h + 0.05)] = "raised_1-5cm"
    cls[m & (hz > h + 0.05)] = "raised_>5cm"
    cls[m & (hz < h - 0.01) & (hz >= h - 0.05)] = "lower_1-5cm"
    cls[m & (hz < h - 0.05)] = "lower_>5cm"
    return cls


def five_classes(cls):
    """The BG_PLAN table's five columns, per cent: 상판 = surface + other_h, 1–5 cm = raised + lower, 벽 = raised > 5 cm,
    낮음 = lower > 5 cm, 메시 없음 = no_mesh (the sum is 100)."""
    tot = len(cls)

    def share(*ks):
        return 100.0 * sum(int(np.sum(cls == k)) for k in ks) / tot

    return {"counter": share("surface", "other_h"), "off_1to5cm": share("raised_1-5cm", "lower_1-5cm"),
            "wall_over5cm": share("raised_>5cm"), "low_over5cm": share("lower_>5cm"), "no_mesh": share("no_mesh")}


def arm_boxes_from_clusters(clusters, expand=0.01):
    """Boxes (x0, x1, y0, y1, z0, z1) from robotbox clusters: the xy range and the height, each grown by expand (BG_PLAN §2)."""
    out = []
    for c in clusters:
        out.append((c["x"][0] - expand, c["x"][1] + expand, c["y"][0] - expand, c["y"][1] + expand,
                    -expand, c["height"] + expand))
    return out


def arm_ray_count(hit, boxes, h):
    """Rays whose first hit lies in one of the boxes (x0, x1, y0, y1, z0, z1; z relative to the surface h)."""
    m = ~np.isnan(hit[:, 0])
    p = hit[m]
    n = 0
    for x0, x1, y0, y1, z0, z1 in boxes:
        n += int(np.sum((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
                        & (p[:, 2] >= z0 + h) & (p[:, 2] <= z1 + h)))
    return n


def raised_cells(vmap, h):
    """V's count: the height-map cells whose highest surface, at or below the work volume's top, is above h + RAISED.

    vmap is the surface cut at the top (h + W_top) by exact_cell_fields, so a surface above the top is not counted and a
    face in (h + RAISED, h + W_top] always is, however large the block beyond it.
    """
    return int(np.sum(np.asarray(vmap) > h + RAISED))


def conditions(bg, centre, psi_deg, support=None, boxes=()):
    """The rule's conditions at one board centre; returns a dict of counts and pass flags (S, V, C1, C2, C3)."""
    surf = bg.surf
    h = surf.h
    board = board_corners(centre, psi_deg)
    ped = support.pedestal if support is not None else np.zeros((0, 2))
    on_top = support.on_top if support is not None else np.zeros((0, 2))
    # S: cells whose centres lie under the board (and under the on-top region of the support) are flat cells
    ii, jj = np.meshgrid(np.arange(surf.nx), np.arange(surf.ny), indexing="ij")
    cc = np.c_[surf.x0 + (ii.ravel() + 0.5) * CELL, surf.y0 + (jj.ravel() + 0.5) * CELL]
    under_board = convex_inside(cc, board)
    s_bad = int(np.sum(under_board & ~surf.main.ravel()))
    if support is not None and len(on_top) >= 3:
        under_on_top = convex_inside(cc, on_top)
        s_bad += int(np.sum(under_on_top & ~surf.main.ravel()))
    # V: the work volume (board and pedestal, plus the margin) carries no raised surface within the height
    xy = np.vstack([board] + ([ped] if len(ped) else []))
    xmin, ymin = xy.min(0) - W_MARGIN
    xmax, ymax = xy.max(0) + W_MARGIN
    hx = bg.hx0 + (np.arange(bg.hm.shape[0]) + 0.5) * HEIGHT_CELL
    hy = bg.hy0 + (np.arange(bg.hm.shape[1]) + 0.5) * HEIGHT_CELL
    xi = (hx >= xmin) & (hx <= xmax)
    yi = (hy >= ymin) & (hy <= ymax)
    v_bad = raised_cells(bg.vm[np.ix_(xi, yi)], h)
    # C1, C2, C3 from the rays of this board centre
    hit = bg.first_hits(centre)
    cls = classify(surf, hit)
    no_mesh_share = float(np.mean(cls == "no_mesh"))
    c2 = arm_ray_count(hit, boxes, h) if len(boxes) else 0
    eye = bg.eye(centre)
    d = bg.rays
    tz = (h - eye[2]) / d[:, 2]
    foot = eye[None, :2] + tz[:, None] * d[:, :2]
    on_floor = convex_inside(foot, board)
    if len(ped) >= 3:
        on_floor |= convex_inside(foot, ped)
    raised_first = (~np.isnan(hit[:, 0])) & (hit[:, 2] > h + RAISED)
    c3_bad = int(np.sum(on_floor & raised_first))
    return {"S_bad_cells": s_bad, "V_bad_cells": v_bad, "C1_no_mesh_share": no_mesh_share,
            "C2_arm_rays": c2, "C3_blocked_rays": c3_bad,
            "pass": bool(s_bad == 0 and v_bad == 0 and no_mesh_share <= C1_MAX and c2 == 0 and c3_bad == 0)}


def candidates(rect, c0):
    """Candidate board centres: the usable rectangle on the GRID, and the rectangle's centre c0 itself."""
    x0, x1, y0, y1 = rect
    xs = np.arange(np.ceil(x0 / GRID) * GRID, x1 + 1e-9, GRID)
    ys = np.arange(np.ceil(y0 / GRID) * GRID, y1 + 1e-9, GRID)
    pts = [(x, y) for x in xs for y in ys]
    pts.append(tuple(c0))
    return pts


def choose(bg, psi_deg, support_at=None, boxes=(), c0=None):
    """The rule's choice: the candidate that meets every condition and lies nearest c0 (ties: smaller x, then smaller y).

    support_at(centre) gives the support for a board centre: the pedestal travels with the board in the background frame, so
    one Support, which belongs to one centre, is refused.

    Returns (chosen centre or None, the table of candidates with their counts)."""
    if isinstance(support_at, Support):
        raise TypeError("choose() needs support_at(centre): a Support belongs to one board centre")
    rect = bg.rect
    c0 = c0 if c0 is not None else ((rect[0] + rect[1]) / 2, (rect[2] + rect[3]) / 2)
    table = []
    for c in candidates(rect, c0):
        r = conditions(bg, c, psi_deg, None if support_at is None else support_at(c), boxes)
        r["centre"] = [float(c[0]), float(c[1])]
        r["distance_to_c0"] = float(np.hypot(c[0] - c0[0], c[1] - c0[1]))
        table.append(r)
    ok = [r for r in table if r["pass"]]
    if not ok:
        return None, table
    best = min(ok, key=lambda r: (round(r["distance_to_c0"], 9), r["centre"][0], r["centre"][1]))
    return tuple(best["centre"]), table
