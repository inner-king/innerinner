# SPDX-License-Identifier: Apache-2.0
"""
A tofu box as a rigid USD asset for the cutting rule: '두부 상자(강체)', not a tofu mesh (coder 2, 2026-11-13).

The brief for the two-arm tofu dataset (T1) cuts a rigid block of the same size and mass as the P3 tofu: 96.3 × 91.8 × 30 mm,
0.281 kg (density 1060 kg/m³, firm_tofu; the setup.json food_params of runs_p3/twin_a). The geometry is a box, so the convex
collider is its eight corners: the cut rule reads one visual mesh and one convex collider, as usd_io.read_source() requires.

Two looks share that geometry (the code lead, 2026-11-14). 'flat', the default, is one OmniPBR colour: the P3 tofu's skin colour
(render.SKIN_RGB) at the P3 block's roughness, 0.6. 'texture' is the earlier look: the diffuse map tofu_block_Kd.png of research 3's
scene, copied beside the asset, at roughness 0.8. A cut piece references the skin material of its parent file by path, so a piece
has its parent's look; its cut faces take the rule's interior colour, which the runner sets to render.CUT_RGB.

The pure part (box_mesh, box_collider_points, look_material) needs no pxr and tests on the CPU; write_box_usd needs pxr (Isaac's,
or the standalone usd-core of the simfoundry-editor env).
"""

import shutil
from pathlib import Path

import numpy as np

from simfoundry.cutting.render import SKIN_RGB  # the skin colour is render's constant, not a copy (the code lead, 2026-11-14)

#: The P3 tofu block as a rigid box: x, y and z sizes in metres (96.3 × 91.8 × 30 mm).
TOFU_SIZE_M = (0.09631534906748102, 0.09183567831794304, 0.030)
#: The P3 tofu's mass [kg]: density 1060 kg/m³ times the box volume (food_params.mass_kg is 0.2812768961665223).
TOFU_MASS_KG = 0.2812768961665223
TOFU_DENSITY = 1060.0
#: The file name the texture gets beside the asset. The source path is the caller's (scripts/elrobot/twoarm/build_tofu_box.py).
TOFU_TEXTURE_NAME = "tofu_block_Kd.png"
#: The name every record and report uses for this object.
TOFU_BOX_NAME = "두부 상자(강체)"
#: The looks the asset comes in: 'flat' (one colour, the default) and 'texture' (research 3's block map, kept for comparison).
LOOKS = ("flat", "texture")
#: The flat look's roughness: the P3 tofu block's value in research 3's scene (the code lead, 2026-11-14).
FLAT_ROUGHNESS = 0.6
#: The texture look's roughness: the value the textured asset has always had.
TEXTURE_ROUGHNESS = 0.8


def box_mesh(size=TOFU_SIZE_M):
    """A box centred at the origin: 24 corners (four per face, so each face maps the whole texture), 12 outward triangles,
    and the (0, 1) texture coordinates of each corner.

    Args:
        size: (3,) the box's x, y, z sizes [m].

    Returns:
        tuple: (V (24, 3), F (12, 3), st (24, 2)).
    """
    h = np.asarray(size, dtype=np.float64) / 2.0
    V, st, F = [], [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1.0, 1.0):
            centre = np.zeros(3)
            centre[axis] = sign * h[axis]
            # the four corners of this face, counter-clockwise seen from outside (checked below)
            corners = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = centre.copy()
                p[u], p[v] = su * h[u], sv * h[v]
                corners.append(p)
            uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            base = len(V)
            V.extend(corners)
            st.extend(uvs)
            tris = [(base, base + 1, base + 2), (base, base + 2, base + 3)]
            for t in tris:
                a, b, c = (np.array(V[i]) for i in t)
                normal = np.cross(b - a, c - a)
                if normal @ centre < 0:  # the winding points inward: swap two corners
                    t = (t[0], t[2], t[1])
                F.append(t)
    return np.array(V), np.array(F, dtype=np.int64), np.array(st)


def box_collider_points(size=TOFU_SIZE_M):
    """The eight corners of the box: its convex collider (the box is convex)."""
    h = np.asarray(size, dtype=np.float64) / 2.0
    return np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def check_look(look):
    """The look's name, or ValueError: the asset comes in the looks of LOOKS and no others."""
    if look not in LOOKS:
        raise ValueError(f"unknown tofu box look {look!r}; known: {LOOKS}")
    return look


def look_material(look="flat", diffuse_rgb=None, roughness=None):
    """The material a look's asset carries, as plain values (the runner's json records it; the tests check the file against it).

    The flat look is one OmniPBR colour: the skin colour (render.SKIN_RGB) unless diffuse_rgb says otherwise, at FLAT_ROUGHNESS, with
    no texture. The texture look is the map beside the asset, at TEXTURE_ROUGHNESS; the map carries its own colour, so diffuse_rgb is
    refused for it.

    Args:
        look (str): 'flat' or 'texture'.
        diffuse_rgb (sequence of 3 floats in [0, 1]): the flat look's colour; None is the skin colour.
        roughness (float): None is the look's own roughness.

    Returns:
        dict: look, diffuse_rgb (a list for flat, None for texture), roughness (float) and texture (the file beside the asset, or None).
    """
    check_look(look)
    if look == "texture":
        if diffuse_rgb is not None:
            raise ValueError("the texture look takes its colour from the map: diffuse_rgb is for the flat look")
        return {"look": look, "diffuse_rgb": None, "roughness": float(TEXTURE_ROUGHNESS if roughness is None else roughness),
                "texture": TOFU_TEXTURE_NAME}
    rgb = SKIN_RGB if diffuse_rgb is None else diffuse_rgb
    return {"look": look, "diffuse_rgb": [float(v) for v in rgb],
            "roughness": float(FLAT_ROUGHNESS if roughness is None else roughness), "texture": None}


def write_box_usd(path, texture_src=None, size=TOFU_SIZE_M, mass=TOFU_MASS_KG, category="tofu", look="flat", diffuse_rgb=None,
                  roughness=None):
    """Write the tofu box asset in one of its looks (see look_material).

    Args:
        path (str or Path): the .usda file to (over)write
        texture_src (str or Path): the texture look's diffuse map (the existing tofu block's), copied beside the asset; required for
            'texture' and not used by 'flat'
        size: (3,) the box's sizes [m]
        mass (float): kg, written to the rigid body's mass attribute
        category (str): recorded in the file (``ig:category``)
        look (str): 'flat' (the default) or 'texture'
        diffuse_rgb (sequence): the flat look's colour in [0, 1]; None is the skin colour, render.SKIN_RGB
        roughness (float): None is the look's own roughness

    Returns:
        str: the absolute path written
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    from scipy.spatial import ConvexHull

    from simfoundry.cutting.usd_io import _author_mesh, _define_flat_material, _identity_ops

    material = look_material(look, diffuse_rgb, roughness)  # before the file is touched: an unknown look leaves an old asset as it was
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    if material["look"] == "texture":
        if texture_src is None:
            raise ValueError("the textured tofu box needs its texture (the existing tofu block's diffuse map): pass texture_src")
        shutil.copyfile(texture_src, path.parent / TOFU_TEXTURE_NAME)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/tofu_box")
    stage.SetDefaultPrim(root.GetPrim())
    _identity_ops(root)
    root.GetPrim().CreateAttribute("ig:category", Sdf.ValueTypeNames.String).Set(category)
    UsdGeom.Scope.Define(stage, "/tofu_box/Looks")
    if material["look"] == "texture":
        looks = _define_textured_material(stage, "/tofu_box/Looks/tofu", TOFU_TEXTURE_NAME, material["roughness"])
    else:
        looks = _define_flat_material(stage, "/tofu_box/Looks/tofu", material["diffuse_rgb"], material["roughness"])
    link = UsdGeom.Xform.Define(stage, "/tofu_box/base_link")
    _identity_ops(link)
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(float(mass))
    UsdGeom.Xform.Define(stage, "/tofu_box/base_link/visuals")
    UsdGeom.Xform.Define(stage, "/tofu_box/base_link/collisions")
    V, F, st = box_mesh(size)
    mesh = _author_mesh(stage, "/tofu_box/base_link/visuals/block", V, F)
    pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks)
    hull_pts = box_collider_points(size)
    hull = ConvexHull(hull_pts)
    Vh = hull_pts[hull.vertices]
    remap = np.full(len(hull_pts), -1)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    Fh = remap[hull.simplices]
    inner = Vh.mean(0)
    tri = Vh[Fh]
    flip = np.einsum("ij,ij->i", np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), tri[:, 0] - inner) < 0
    Fh[flip] = Fh[flip][:, ::-1]
    coll = _author_mesh(stage, "/tofu_box/base_link/collisions/block", Vh, Fh, purpose=UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(coll.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(coll.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().Save()
    return str(path.resolve())


def _define_textured_material(stage, path, texture_name, roughness=0.8):
    """An OmniPBR material whose diffuse colour is the texture beside the asset (relative path)."""
    from pxr import Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"./{texture_name}"))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(out)
    material.CreateDisplacementOutput("mdl").ConnectToSource(out)
    material.CreateVolumeOutput("mdl").ConnectToSource(out)
    return material
