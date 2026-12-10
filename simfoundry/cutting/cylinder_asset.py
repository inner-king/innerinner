# SPDX-License-Identifier: Apache-2.0
"""
A plain cylinder as a USD asset OmniGibson's ``USDObject`` loads, for the cutting rule to cut (coder 2, 2026-11-13).

The stand-in for a cucumber in the two-arm cutting test: one rigid link, a smooth visual mesh and one convex collider,
which is what usd_io.read_source() reads. The axis is the local z; the centre of mass is the origin. The collider is the
convex hull of the same polygon, so it matches the visual to the facet.

Needs ``pxr``: Isaac Sim's own, or a standalone usd-core (the simfoundry-editor env has the latter).
"""

from pathlib import Path

import numpy as np

CUCUMBER_RADIUS, CUCUMBER_LENGTH, CUCUMBER_MASS = 0.02, 0.20, 0.24
SEGMENTS = 24

#: The ``cutting`` entry of a cuttable cylinder: its section width times force_per_mm_n is the threshold (N).
CUTTING_SPEC = {"role": "cuttable", "force_per_mm_n": 0.5}


def cylinder_mesh(radius=CUCUMBER_RADIUS, length=CUCUMBER_LENGTH, segments=SEGMENTS):
    """Vertices and outward-wound triangles of a cylinder along z, centred at the origin.

    Returns:
        tuple: (V (n, 3), F (m, 3)) with every triangle's normal pointing away from the centre.
    """
    ang = 2 * np.pi * np.arange(segments) / segments
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], 1)
    h = length / 2
    bottom = np.column_stack([ring, np.full(segments, -h)])
    top = np.column_stack([ring, np.full(segments, h)])
    V = np.vstack([bottom, top, [[0, 0, -h], [0, 0, h]]])
    cb, ct = 2 * segments, 2 * segments + 1
    F = []
    for i in range(segments):
        j = (i + 1) % segments
        F += [[i, j, segments + j], [i, segments + j, segments + i]]  # side quad, split in two
        F += [[cb, j, i]]  # bottom cap, fanned from its centre
        F += [[ct, segments + i, segments + j]]  # top cap
    F = np.array(F)
    tri = V[F]
    outward = np.einsum("ij,ij->i", np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), tri.mean(1)) < 0
    F[outward] = F[outward][:, ::-1]
    return V, F


def write_cylinder_usd(path, radius=CUCUMBER_RADIUS, length=CUCUMBER_LENGTH, mass=CUCUMBER_MASS, category="cucumber"):
    """Write the cylinder asset.

    Args:
        path (str or Path): file to (over)write
        radius (float): m
        length (float): m, along z
        mass (float): kg
        category (str): the object category recorded in the file (``ig:category``)

    Returns:
        str: the absolute path written
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial import ConvexHull

    from simfoundry.cutting.usd_io import _author_mesh, _define_flat_material, _identity_ops

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{category}")
    stage.SetDefaultPrim(root.GetPrim())
    _identity_ops(root)
    root.GetPrim().CreateAttribute("ig:category", Sdf.ValueTypeNames.String).Set(category)
    UsdGeom.Scope.Define(stage, f"/{category}/Looks")
    skin = _define_flat_material(stage, f"/{category}/Looks/skin", (0.12, 0.35, 0.12), roughness=0.5)
    link = UsdGeom.Xform.Define(stage, f"/{category}/base_link")
    _identity_ops(link)
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(float(mass))
    UsdGeom.Xform.Define(stage, f"/{category}/base_link/visuals")
    UsdGeom.Xform.Define(stage, f"/{category}/base_link/collisions")
    V, F = cylinder_mesh(radius, length)
    mesh = _author_mesh(stage, f"/{category}/base_link/visuals/body", V, F)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(skin)
    hull = ConvexHull(V)
    Vh = V[hull.vertices]
    remap = np.full(len(V), -1)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    Fh = remap[hull.simplices]
    inner = Vh.mean(0)
    tri = Vh[Fh]
    flip = np.einsum("ij,ij->i", np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), tri[:, 0] - inner) < 0
    Fh[flip] = Fh[flip][:, ::-1]
    coll = _author_mesh(stage, f"/{category}/base_link/collisions/body", Vh, Fh, purpose=UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(coll.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(coll.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().Save()
    return str(path.resolve())
