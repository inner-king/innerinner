# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's hand for the dicing clearance, as plain arrays: numpy at import, no simulator and no kinematics library.

Ported from research 3's tools/dice_path.py (hand_points and install_hand, md5 db530adf…, 2026-11-28). There the hand is
the ElRobot's links that ride rigidly with the knife, found by forward kinematics at two random postures, as their collider
points in the knife frame, plus the knife's handle and bolster; the clearance of a press's bottom pose is the blade's edge
and spine, and the hand points, against the scene's object boxes. The generator's dice_clearance (tofu_policy_episodes.py)
is the same function with a ball round the handle in place of these points; it is not changed here: coder 2 connects it.

The inputs the source reads from the simulator and the kinematics come in as arrays and dicts: the link transforms at two
postures, the links' points in their own frames, the knife's parts, and the knife geometry (half_length, edge_height(u),
spine_height(u)) with the board's height. Nothing here imports a simulator or the reconstruction.

The hand points research 3 stored (data/elrobot_hand_points.npz, sha256-checked on load) are the surface samples of each
hand part at its forward-kinematics pose. regenerate_hand_points() draws those samples as research 3's Geometry does (one
rng(1) stream: background, kept props, then the collider hulls in file order) and places each part's block by the rigid
transform in data/elrobot_hand_blocks.json. The transforms are fitted to the stored points, not recomputed from kinematics:
this module reproduces the sampling, not the poses.
"""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from simfoundry.cutting.knife import KnifePose  # numpy only (knife.py imports nothing else of the simulator)

DATA_DIR = Path(__file__).resolve().parent / "data"
POINTS_FILE = DATA_DIR / "elrobot_hand_points.npz"  # research 3's file, kept as it is
POINTS_SHA256 = "7f33f4b065b65b1b6f4c5a66ef42cb6bec860f4adcccdcedba2ece0d5af9d4d3"
BLOCKS_FILE = DATA_DIR / "elrobot_hand_blocks.json"

RIGID_TOL = 1e-9  # two postures agree when the link's pose relative to the knife differs by less than this (the source's 1e-9)
BLADE = "knife_blade"  # the blade is the clearance's own edge-to-spine samples, not a hand point (the source's rule)
EDGE_SAMPLES = 41  # the blade's samples along the edge (the source's np.linspace count)
SHARE_MARGIN_M = 0.005  # the blade and an obstacle share a height range within this margin (the source's 5 mm)

# The sampling of research 3's path_check_v3.Geometry (md5 9cc22043…). The background's points above the counter are dropped
# after the draws and draw nothing, so only the crop and the draws are replayed.
SAMPLE_SEED = 1
BG_SPACING_M = 0.002  # SAMPLE_BG_M
HULL_SPACING_M = 0.005  # SAMPLE_HULL_M
CROP_M = 0.75  # the background and props kept within this of the cut centre
CUT_CENTRE_XY = (-0.2002, 0.0128)  # S.c of the reference run (x, y): the crop centre
KEEP_PROPS = ("iter_2", "iter_3", "iter_5", "iter_6", "iter_7")
HAND_PARTS = (  # the stored order: the rigid links, then the knife's handle and bolster
    "Gripper_Base_v1_1", "Gripper_Gear_v1_1", "Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1", "ST3215_8_v1_1",
    "knife_bolster", "knife_handle",
)


def rigid_links(names, T_a, T_b, K_a, K_b, tol=RIGID_TOL):
    """The links whose pose relative to the knife's frame is the same at two postures.

    Args:
        names: the link names to test, in order.
        T_a, T_b: link name -> 4x4 link pose in the world at posture a and posture b.
        K_a, K_b: the knife's frame (the gripper link's pose times the tool offset) at each posture, 4x4.
        tol: the largest entry of the difference of the two relative poses that still counts as the same.

    Returns:
        The names of the rigid links, in the order given.
    """
    out = []
    for n in names:
        ra = np.linalg.inv(K_a) @ T_a[n]
        rb = np.linalg.inv(K_b) @ T_b[n]
        if np.abs(ra - rb).max() < tol:
            out.append(n)
    return out


def relative_poses(names, T_a, K_a):
    """Each link's pose in the knife frame at posture a (the source's ra), name -> 4x4."""
    return {n: np.linalg.inv(K_a) @ T_a[n] for n in names}


def hand_points(parts, rigid, relative, knife_parts, body_to_solver):
    """The hand's points in the solver's knife frame.

    Args:
        parts: link name -> (N, 3) points of that link's collider, in the link's own frame. Used for the rigid links and the
            knife's parts.
        rigid: the rigid links (rigid_links), in order.
        relative: link name -> 4x4 pose of that link in the knife frame (relative_poses).
        knife_parts: the knife's part names, in order; the blade (BLADE) is left out.
        body_to_solver: 4x4 from the knife body's frame to the solver's knife frame.

    Returns:
        (points (M, 3), names): the rigid links' points first, then the knife's parts.
    """
    pts, names = [], []
    for n in rigid:
        ra = relative[n]
        pts.append(np.asarray(parts[n]) @ ra[:3, :3].T + ra[:3, 3])
        names.append(n)
    for n in knife_parts:
        if n == BLADE:
            continue
        pts.append(np.asarray(parts[n]) @ body_to_solver[:3, :3].T + body_to_solver[:3, 3])
        names.append(n)
    return np.vstack(pts), names


def hand_centre(points):
    """The hand's centre: the mean of its points (the tie-break 'the hand nearer the robot' reads it)."""
    return np.asarray(points, float).mean(axis=0)


def clearance_with_hand(W, knife, board_z, c, yaw, u_t, obstacles, hand):
    """The knife's clearance at the bottom of a press through c, with the hand points in place of a ball (install_hand).

    The blade (its edge and spine, for every obstacle whose height range it shares within SHARE_MARGIN_M) and the hand's
    points (against every obstacle) are measured to each obstacle's box; the result is the smallest distance, or -1 when
    the blade or a hand point is inside an obstacle.

    Args:
        W: 4x4, the solver frame to the world.
        knife: the knife geometry: half_length, edge_height(u), spine_height(u) (the simulator's knife_geometry).
        board_z: the board's top height (the simulator's board_z).
        c: (x, y) of the press in the solver frame.
        yaw: the blade's yaw [rad].
        u_t: the food's middle along the blade from the edge's midpoint [m].
        obstacles: a list of (name, lo, hi) world boxes (lo, hi: 3-vectors).
        hand: (M, 3) hand points in the solver's knife frame (hand_points).

    Returns:
        The clearance [m]; negative when they overlap; +inf with no obstacle.
    """
    e_u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    o = np.array([c[0], c[1], board_z]) - u_t * e_u
    us = np.linspace(-knife.half_length, knife.half_length, EDGE_SAMPLES)
    up = np.array([0.0, 0.0, 1.0])
    lo_s = o + us[:, None] * e_u + knife.edge_height(us)[:, None] * up
    hi_s = o + us[:, None] * e_u + knife.spine_height(us)[:, None] * up
    Rk = np.stack(KnifePose(origin=o, yaw=yaw, pitch=0.0, roll=0.0).axes(), axis=1)
    hand_s = o + np.asarray(hand, float) @ Rk.T
    to_w = lambda p: p @ W[:3, :3].T + W[:3, 3]  # noqa: E731
    lo_w, hi_w, hand_w = to_w(lo_s), to_w(hi_s), to_w(hand_s)
    best = np.inf
    for _, a, b in obstacles:
        a, b = np.asarray(a, float), np.asarray(b, float)
        gap_xy = np.maximum(np.maximum(a[None, :2] - lo_w[:, :2], lo_w[:, :2] - b[None, :2]), 0.0)
        d = np.linalg.norm(gap_xy, axis=1)
        shares = (lo_w[:, 2] < b[2] + SHARE_MARGIN_M) & (hi_w[:, 2] > a[2] - SHARE_MARGIN_M)
        if shares.any():
            best = min(best, float(d[shares].min()) if (d[shares] > 0).all() else -1.0)
        gh = np.linalg.norm(np.maximum(np.maximum(a[None, :] - hand_w, hand_w - b[None, :]), 0.0), axis=1)
        best = min(best, float(gh.min()) if (gh > 0).all() else -1.0)
    return float(best)


def make_dice_clearance(hand):
    """A dice_clearance(W, sim, c, yaw, u_t, obstacles) with the hand points ``hand``, the signature the generator calls
    (sim gives knife_geometry and board_z). The generator is not changed; coder 2 connects this."""

    def dice_clearance(W, sim, c, yaw, u_t, obstacles):
        return clearance_with_hand(W, sim.knife_geometry, sim.board_z, c, yaw, u_t, obstacles, hand)

    return dice_clearance


# ------------------------------------------------------------------------------------------- the stored points and blocks
def load_points(path=POINTS_FILE, sha256=POINTS_SHA256):
    """Research 3's hand points and their centroid, read as the file holds them.

    Raises:
        ValueError: when the file's bytes do not hash to ``sha256`` (the points then are not research 3's).
    """
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: sha256 {digest} is not {sha256}")
    z = np.load(io.BytesIO(raw))
    return z["hand_points_knife_frame"], z["hand_centroid"]


def load_blocks(path=BLOCKS_FILE):
    """The hand parts' rigid transforms: a list of {part, start, count, rotation (3x3), translation (3,)} in stored order."""
    blocks = json.loads(Path(path).read_text())["blocks"]
    return [
        {"part": b["part"], "start": b["start"], "count": b["count"],
         "rotation": np.asarray(b["rotation"], float), "translation": np.asarray(b["translation"], float)}
        for b in blocks
    ]


def sample_triangles(V, F, spacing, rng):
    """Points on triangles about ``spacing`` apart (area-proportional, at least the vertices); the source's function."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(0, np.round(area / (0.5 * spacing ** 2))).astype(int)
    tri = np.repeat(np.arange(len(F)), n)
    r1, r2 = rng.random(len(tri)), rng.random(len(tri))
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[tri] + (s * (1 - r2))[:, None] * b[tri] + (s * r2)[:, None] * c[tri]
    return np.vstack([pts, V[np.unique(F)]])


def hull_surface(points, spacing, rng):
    """The surface samples of a point set's convex hull; a set of fewer than four points, or one the hull rejects, keeps its
    points and draws nothing (the source's rule)."""
    from scipy.spatial import ConvexHull  # imported here, so that importing this module needs no scipy

    if len(points) < 4:
        return np.asarray(points, float)
    try:
        h = ConvexHull(points)
    except Exception:  # noqa: BLE001 - a flat set keeps its points, as in the source
        return np.asarray(points, float)
    return sample_triangles(h.points, h.simplices, spacing, rng)


def sample_hand_parts(background, props, hull_parts):
    """The surface samples of the hand parts, drawn in research 3's order from one rng(SAMPLE_SEED).

    The background and the props are drawn first. Their samples are not hand points, but they advance the stream, so every
    hull after them starts where research 3's did. The hulls are then drawn in the file's part order, and that order must
    include the parts that are not hand parts: they draw too.

    Args:
        background: (verts, faces) of the background mesh (placement/geom/background_mesh.npz).
        props: (verts, faces) of each KEEP_PROPS mesh, in that order.
        hull_parts: (name, points) of every collider part, in the collider file's part order.

    Returns:
        name -> (K, 3) samples in each part's own frame, for the hand parts that have points.
    """
    rng = np.random.default_rng(SAMPLE_SEED)
    V, F = np.asarray(background[0]), np.asarray(background[1])
    keep = np.linalg.norm(V[F].mean(axis=1)[:, :2] - np.asarray(CUT_CENTRE_XY), axis=1) < CROP_M
    sample_triangles(V, F[keep], BG_SPACING_M, rng)
    for pv, pf in props:
        sample_triangles(np.asarray(pv), np.asarray(pf), BG_SPACING_M, rng)
    out = {}
    for name, pts in hull_parts:
        if len(pts) == 0:
            continue
        s = hull_surface(np.asarray(pts, float), HULL_SPACING_M, rng)
        if name in HAND_PARTS:
            out[name] = s
    return out


def place_blocks(samples, blocks):
    """The hand points: each block's samples moved by its part's rigid transform, in the stored order."""
    return np.vstack([samples[b["part"]] @ b["rotation"].T + b["translation"] for b in blocks])


def regenerate_hand_points(background, props, hull_parts, blocks):
    """Research 3's hand points, regenerated: the sampled hand parts placed by the blocks (see the module docstring)."""
    return place_blocks(sample_hand_parts(background, props, hull_parts), blocks)
