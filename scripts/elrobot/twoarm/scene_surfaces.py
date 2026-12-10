# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scene's static surfaces, read from the USD stage in metres (coder 1, 2026-11-14): the input of the camera guard
(camera_clearance).

read_surfaces walks the stage under a root and follows instance proxies, since OmniGibson's assets are instanceable and
a plain traversal does not see inside them. It keeps the visible gprims whose purpose is among the given ones and
returns their triangles in world metres, with a record of what was read and what was skipped. That record is the
evidence that the surfaces came from the scene.

A camera keeps 20 mm from every surface except its own mount body (the coordinator, 11-14): the runner leaves the
robots' and the knife's paths out of the static surfaces here, and its arm callback leaves out the camera's own parts.

The round primitives are approximated from outside, so that a clearance is never read smaller than the real one. A
circle is a regular 32-gon with circumradius r / cos(pi / 32), whose edges lie at distance r. A sphere is a lat-long
grid scaled by the factor that puts every triangle's plane at distance r from the centre: about 1.0097, a little more
than 1 / cos(pi / 32) = 1.0048, because a triangle's circumcircle spans more than one azimuth step.

pxr is imported inside read_surfaces, since in some environments it is importable only once Kit is running. The module-
level imports are numpy, trimesh (used for is_watertight alone) and the standard library."""

import math
from functools import lru_cache

import numpy as np
import trimesh

SEGMENTS = 32  # the sides of a circle's outside polygon, and the azimuth divisions of a sphere
POLAR = 16  # the divisions from pole to pole of a sphere
CLOSED_TYPES = ("Cube", "Sphere", "Cylinder", "Capsule", "Cone")  # solids, closed by construction
SUPPORTED_TYPES = ("Mesh", "Plane") + CLOSED_TYPES
_CUBE_QUADS = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
_AXIS_MAP = {  # the local z axis of a primitive becomes its USD axis
    "Z": np.eye(3),
    "X": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
}


@lru_cache(maxsize=1)
def _unit_sphere():
    """The unit sphere's lat-long triangles, SEGMENTS by POLAR, as (n, 3, 3), and the factor that puts every triangle's plane at distance
    1 from the centre once the sphere is scaled by it."""

    def point(theta, phi):
        return np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])

    thetas = [math.pi * k / POLAR for k in range(POLAR + 1)]
    tris = []
    for k in range(POLAR):
        for j in range(SEGMENTS):
            phi0, phi1 = 2.0 * math.pi * j / SEGMENTS, 2.0 * math.pi * (j + 1) / SEGMENTS
            a, b = point(thetas[k], phi0), point(thetas[k], phi1)
            c, d = point(thetas[k + 1], phi1), point(thetas[k + 1], phi0)
            for t in ((a, b, c), (a, c, d)):
                if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-12:  # the poles' degenerate half quads are dropped
                    tris.append(t)
    T = np.array(tris)
    normal = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    plane_distance = np.abs(np.einsum("ij,ij->i", normal, T[:, 0]))
    return T, 1.0 / float(plane_distance.min())


def _outside_radius(radius):
    """The circumradius of the regular SEGMENTS-gon whose edges lie at distance radius from its centre."""
    return radius / math.cos(math.pi / SEGMENTS)


def _ring(radius, z):
    phi = 2.0 * math.pi * np.arange(SEGMENTS) / SEGMENTS
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), np.full(SEGMENTS, float(z))], axis=1)


def _prism_side(radius, z0, z1):
    lo, hi = _ring(radius, z0), _ring(radius, z1)
    tris = []
    for j in range(SEGMENTS):
        k = (j + 1) % SEGMENTS
        tris += [[lo[j], lo[k], hi[k]], [lo[j], hi[k], hi[j]]]
    return tris


def _cap(radius, z):
    """A flat cap at height z, fanned from its centre on the axis."""
    ring = _ring(radius, z)
    centre = np.array([0.0, 0.0, float(z)])
    return [[centre, ring[j], ring[(j + 1) % SEGMENTS]] for j in range(SEGMENTS)]


def _cube(size):
    h = size / 2.0
    v = np.array([[sx * h, sy * h, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    tris = []
    for a, b, c, d in _CUBE_QUADS:
        tris += [[v[a], v[b], v[c]], [v[a], v[c], v[d]]]
    return tris


def _plane(width, length):
    x, y = width / 2.0, length / 2.0
    v = np.array([[-x, -y, 0.0], [x, -y, 0.0], [x, y, 0.0], [-x, y, 0.0]])
    return [[v[0], v[1], v[2]], [v[0], v[2], v[3]]]


def _sphere(radius, half=None, shift=0.0):
    """The sphere's triangles, or one hemisphere of them ('upper' or 'lower'), moved along z by shift."""
    T, factor = _unit_sphere()
    if half == "upper":
        keep = np.all(T[:, :, 2] >= -1e-12, axis=1)
    elif half == "lower":
        keep = np.all(T[:, :, 2] <= 1e-12, axis=1)
    else:
        keep = np.ones(len(T), dtype=bool)
    out = T[keep] * (radius * factor)
    out[:, :, 2] += shift
    return out


def _cylinder(radius, height):
    R, h = _outside_radius(radius), height / 2.0
    return _prism_side(R, -h, h) + _cap(R, -h) + _cap(R, h)


def _cone(radius, height):
    R, h = _outside_radius(radius), height / 2.0
    ring, apex = _ring(R, -h), np.array([0.0, 0.0, h])
    return [[ring[j], ring[(j + 1) % SEGMENTS], apex] for j in range(SEGMENTS)] + _cap(R, -h)


def _capsule(radius, height):
    """A cylinder of the given height, capped by two hemispheres.

    The caps' equators sit at radius factor * r, which the prism's rings share, so the two meet exactly. The prism's edges lie at
    distance factor * r * cos(pi / 32), at least r, so it stays outside the cylinder."""
    _, factor = _unit_sphere()
    R, h = radius * factor, height / 2.0
    return _prism_side(R, -h, h) + [*_sphere(radius, "upper", +h), *_sphere(radius, "lower", -h)]


def _along(axis, tris):
    """Triangles built along z, turned so that z becomes the USD axis (a rotation: the shape is unchanged)."""
    arr = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
    return arr @ _AXIS_MAP[axis].T


def _mesh_triangles(mesh):
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if points is None or counts is None or indices is None:
        return np.zeros((0, 3, 3))
    P = np.asarray([tuple(p) for p in points], dtype=float).reshape(-1, 3)
    I = np.asarray([int(i) for i in indices], dtype=int)
    counts = [int(c) for c in counts]
    if all(c == 3 for c in counts):  # the common case: a triangle mesh
        return P[I.reshape(-1, 3)]
    tris, cursor = [], 0
    for c in counts:  # a face with more than three vertices is fanned from its first vertex
        face = I[cursor:cursor + c]
        cursor += c
        for i in range(1, c - 1):
            tris.append((face[0], face[i], face[i + 1]))
    return P[np.asarray(tris, dtype=int).reshape(-1, 3)] if tris else np.zeros((0, 3, 3))


def _local_triangles(UsdGeom, prim, typ):
    if typ == "Mesh":
        return _mesh_triangles(UsdGeom.Mesh(prim))
    if typ == "Cube":
        return _along("Z", _cube(float(UsdGeom.Cube(prim).GetSizeAttr().Get())))
    if typ == "Sphere":
        return _sphere(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()))
    if typ == "Plane":
        g = UsdGeom.Plane(prim)
        return _along(str(g.GetAxisAttr().Get()), _plane(float(g.GetWidthAttr().Get()), float(g.GetLengthAttr().Get())))
    g = {"Cylinder": UsdGeom.Cylinder, "Capsule": UsdGeom.Capsule, "Cone": UsdGeom.Cone}[typ](prim)
    build = {"Cylinder": _cylinder, "Capsule": _capsule, "Cone": _cone}[typ]
    return _along(str(g.GetAxisAttr().Get()), build(float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get())))


def _matrix(gf_matrix):
    return np.array([[gf_matrix[i][j] for j in range(4)] for i in range(4)], dtype=float)


def _to_world_metres(tris, M, metres_per_unit):
    flat = np.concatenate([tris.reshape(-1, 3), np.ones((len(tris) * 3, 1))], axis=1) @ M
    xyz = flat[:, :3] / flat[:, 3:4]
    return (xyz * metres_per_unit).reshape(-1, 3, 3)


def _watertight(tris):
    if not len(tris):
        return False
    verts = tris.reshape(-1, 3)
    return bool(trimesh.Trimesh(vertices=verts, faces=np.arange(len(verts)).reshape(-1, 3), process=True).is_watertight)


def _excluded(path, prefixes):
    """True when the path is one of the prefixes or lies under one (a sibling that merely starts the same way is not excluded)."""
    return any(path == p or path.startswith(p.rstrip("/") + "/") for p in prefixes)


def read_surfaces(stage, root_path="/World", exclude_prefixes=(), purposes=("default", "render")):
    """The triangles of the scene's visible gprims under root_path, in world metres, and the record of what was read.

    Args:
        stage: a pxr Usd.Stage (the runner passes og.sim.stage).
        root_path: the prim to walk from.
        exclude_prefixes: paths whose subtrees are left out (the runner passes the robots' and the knife's paths).
        purposes: the gprim purposes to read; a gprim whose effective purpose is not among them is not read.

    Returns:
        (soups, record). soups is {prim path: (n, 3, 3) float64 triangles in metres}. record is {"read": [{"path", "type", "triangles",
        "closed", "aabb_m"}], "skipped": [{"path", "reason"}], "meters_per_unit", "root_path", "exclude_prefixes"}. A read entry's closed
        is True for the solids (their outside approximations are closed) and for a mesh that is watertight; a plane is open. aabb_m is
        [[min x, y, z], [max x, y, z]] over the entry's triangles, in metres.

    Raises:
        ValueError: when there is no prim at root_path.
    """
    from pxr import Usd, UsdGeom

    exclude = [str(p) for p in exclude_prefixes]
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise ValueError(f"no prim at {root_path}")
    metres = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.XformCache()
    soups, read, skipped = {}, [], []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Gprim) or _excluded(path, exclude):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() not in purposes:
            continue
        typ = str(prim.GetTypeName())
        if typ not in SUPPORTED_TYPES:
            skipped.append({"path": path, "reason": f"unsupported gprim type {typ}"})
            continue
        local = _local_triangles(UsdGeom, prim, typ)
        if not len(local):
            skipped.append({"path": path, "reason": "no triangles"})
            continue
        world = _to_world_metres(local, _matrix(cache.GetLocalToWorldTransform(prim)), metres)
        soups[path] = world
        closed = _watertight(world) if typ == "Mesh" else typ in CLOSED_TYPES
        flat = world.reshape(-1, 3)
        read.append({"path": path, "type": typ, "triangles": int(len(world)), "closed": bool(closed),
                     "aabb_m": [flat.min(axis=0).tolist(), flat.max(axis=0).tolist()]})
    record = {"read": read, "skipped": skipped, "meters_per_unit": metres, "root_path": str(root_path), "exclude_prefixes": exclude}
    return soups, record
