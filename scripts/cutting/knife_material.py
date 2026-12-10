# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in runtime visual material overrides for the ElRobot knife and arm on the in-memory USD stage (pure Python; pxr imported lazily).

- Knife (``apply_knife_material``): rebinds only ``<knife_prim_path>/knife_wrist_link/visuals/{blade,bolster,handle}``.
- Robot (``apply_robot_material``): discovers visual ``Mesh`` prims strictly under ``<robot_prim_path>`` by USD structure
  and API (excluding ``UsdPhysics.CollisionAPI``, ``collisions``/``colliders`` scopes, and ``guide``/``proxy`` purposes) and
  rebinds only those visual meshes.

Both author local OmniPBR + UsdPreviewSurface materials on the live stage in memory, never modify USD files on disk,
collision meshes, rigid-body mass, physics materials, or transforms, and verify every binding and shader input via
read-back (raising ``KnifeMaterialError`` on any missing prim, non-finite value, or mismatch).
"""

import math

#: Visual meshes required on the knife asset (same contract as knife_visual_check.REQUIRED_VISUALS).
PARTS = ("blade", "bolster", "handle")
TOLERANCE = 1e-6

#: Hand-picked PBR presets [hand] for visual-only runtime overrides. No external textures or network downloads.
#: realistic_stainless:
#:   - blade: bright neutral stainless steel (metallic=1.0, low roughness=0.12 well under RTX /rtx/reflections/maxRoughness 0.3)
#:   - bolster: satin stainless steel collar (metallic=1.0, roughness=0.20)
#:   - handle: neutral black non-metallic polymer-wood finish (metallic=0.0, roughness=0.52, subtle dielectric specular=0.45)
PRESETS = {
    "realistic_stainless": {
        "blade": {
            "diffuse_color_constant": (0.86, 0.87, 0.89),  # [hand] neutral bright stainless steel F0 reflectance
            "metallic_constant": 1.0,  # [hand] full metal
            "reflection_roughness_constant": 0.12,  # [hand] crisp metallic specular/traced reflections (< 0.3 RTX maxRoughness)
            "specular_level": 0.5,  # [hand] standard OmniPBR specular level
        },
        "bolster": {
            "diffuse_color_constant": (0.78, 0.79, 0.81),  # [hand] satin stainless steel collar
            "metallic_constant": 1.0,  # [hand] full metal
            "reflection_roughness_constant": 0.20,  # [hand] satin finish (< 0.3 RTX maxRoughness)
            "specular_level": 0.5,  # [hand] standard OmniPBR specular level
        },
        "handle": {
            "diffuse_color_constant": (0.01, 0.01, 0.01),  # [hand] neutral black non-metallic handle
            "metallic_constant": 0.0,  # [hand] non-metallic
            "reflection_roughness_constant": 0.52,  # [hand] matte/satin non-metallic finish
            "specular_level": 0.45,  # [hand] subtle dielectric sheen
        },
    },
}

CHOICES = tuple(PRESETS)

#: Hand-picked PBR presets [hand] for visual-only runtime overrides of the ElRobot arm.
#: white_painted: neutral linear white (0..1, no emission), non-metallic satin/semi-gloss paint finish.
ROBOT_PRESETS = {
    "white_painted": {
        "diffuse_color_constant": (0.88, 0.88, 0.88),  # [hand] neutral linear white paint (0..1, no emission)
        "metallic_constant": 0.0,  # [hand] non-metallic paint
        "reflection_roughness_constant": 0.28,  # [hand] satin/semi-gloss paint highlights, distinct from matte grey plastic
        "specular_level": 0.5,  # [hand] standard dielectric specular level
    },
}

ROBOT_CHOICES = tuple(ROBOT_PRESETS)


class KnifeMaterialError(RuntimeError):
    """Unknown preset, missing visual mesh prim, or a stage read-back that disagrees with the applied material."""


def get_preset(name):
    """Return the parameter dict for ``name``, or raise ``KnifeMaterialError``."""
    if name not in PRESETS:
        raise KnifeMaterialError(f"unknown knife material preset {name!r} (choices: {', '.join(CHOICES)})")
    return PRESETS[name]


def get_robot_preset(name):
    """Return the robot parameter dict for ``name``, or raise ``KnifeMaterialError``."""
    if name not in ROBOT_PRESETS:
        raise KnifeMaterialError(f"unknown robot material preset {name!r} (choices: {', '.join(ROBOT_CHOICES)})")
    return ROBOT_PRESETS[name]


def _finite(label, values):
    if not all(math.isfinite(float(v)) for v in values):
        raise KnifeMaterialError(f"{label} is not finite after apply: {values!r}")


def _check_scalar(label, want, got):
    if got is None:
        raise KnifeMaterialError(f"{label}: read back None (expected {want!r})")
    got_f = float(got)
    _finite(label, [got_f])
    if abs(got_f - float(want)) > TOLERANCE:
        raise KnifeMaterialError(f"{label}: set {want!r}, stage shows {got_f!r}")
    return got_f


def _check_vec3(label, want, got):
    if got is None or len(got) != 3:
        raise KnifeMaterialError(f"{label}: read back {got!r} (expected 3 floats {want!r})")
    got_v = [float(v) for v in got]
    _finite(label, got_v)
    if any(abs(a - float(b)) > TOLERANCE for a, b in zip(got_v, want)):
        raise KnifeMaterialError(f"{label}: set {list(want)!r}, stage shows {got_v!r}")
    return got_v


def _load_pxr(pxr_modules):
    if pxr_modules is not None:
        return pxr_modules["Gf"], pxr_modules["Sdf"], pxr_modules["UsdShade"]
    from pxr import Gf, Sdf, UsdShade

    return Gf, Sdf, UsdShade


def _define_part_material(stage, mat_path, params, Gf, Sdf, UsdShade):
    """Author a local OmniPBR + UsdPreviewSurface material on the in-memory stage."""
    material = UsdShade.Material.Define(stage, mat_path)

    mdl = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    mdl.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    color = Gf.Vec3f(*map(float, params["diffuse_color_constant"]))
    mdl.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(color)
    mdl.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(params["metallic_constant"]))
    mdl.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(params["reflection_roughness_constant"]))
    mdl.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(float(params["specular_level"]))
    # Force constant PBR values without any inherited texture influence.
    mdl.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    mdl.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    mdl_out = mdl.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for out in (material.CreateSurfaceOutput("mdl"), material.CreateDisplacementOutput("mdl"),
                material.CreateVolumeOutput("mdl")):
        out.ConnectToSource(mdl_out)

    preview = UsdShade.Shader.Define(stage, f"{mat_path}/Preview")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(params["metallic_constant"]))
    preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(params["reflection_roughness_constant"]))
    material.CreateSurfaceOutput().ConnectToSource(preview.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material, mdl


def apply_knife_material(stage, knife_prim_path, preset, *, pxr_modules=None):
    """Bind ``preset`` to the knife's visual meshes on ``stage`` in memory, read back, and return a JSON-serializable record.

    Args:
        stage: Live USD stage (``og.sim.stage``) supporting ``GetPrimAtPath`` and material definition.
        knife_prim_path: Prim path of the knife object on the stage (e.g. ``/World/scene_0/knife``).
        preset: Key in ``PRESETS`` (e.g. ``"realistic_stainless"``).
        pxr_modules: Optional dict ``{"Gf", "Sdf", "UsdShade"}`` for CPU unit tests without Isaac Sim's ``pxr``.

    Returns:
        dict: Record with ``preset``, ``mode``, ``gpu_verified``, ``knife_prim_path``, and per-part params + read-back.
    """
    spec = get_preset(preset)
    Gf, Sdf, UsdShade = _load_pxr(pxr_modules)
    root = str(knife_prim_path).rstrip("/")
    looks_root = f"{root}/Looks/RuntimeOverride_{preset}"

    parts_rec = {}
    for part in PARTS:
        mesh_path = f"{root}/knife_wrist_link/visuals/{part}"
        mesh_prim = stage.GetPrimAtPath(mesh_path)
        if mesh_prim is None or (hasattr(mesh_prim, "IsValid") and not mesh_prim.IsValid()):
            raise KnifeMaterialError(f"knife visual mesh prim not found on stage: {mesh_path}")
        params = spec[part]
        mat_path = f"{looks_root}/{part}"
        material, mdl = _define_part_material(stage, mat_path, params, Gf, Sdf, UsdShade)
        binding = UsdShade.MaterialBindingAPI.Apply(mesh_prim)
        binding.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

        bound_mat, _ = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()
        bound_path = str(bound_mat.GetPath()) if bound_mat is not None else ""
        if bound_path != mat_path:
            raise KnifeMaterialError(f"{mesh_path}: bound material reads back as {bound_path!r}, expected {mat_path!r}")

        read_back = {
            "bound_material": bound_path,
            "diffuse_color_constant": _check_vec3(
                f"{mat_path} diffuse_color_constant", params["diffuse_color_constant"],
                mdl.GetInput("diffuse_color_constant").Get(),
            ),
            "metallic_constant": _check_scalar(
                f"{mat_path} metallic_constant", params["metallic_constant"],
                mdl.GetInput("metallic_constant").Get(),
            ),
            "reflection_roughness_constant": _check_scalar(
                f"{mat_path} reflection_roughness_constant", params["reflection_roughness_constant"],
                mdl.GetInput("reflection_roughness_constant").Get(),
            ),
            "specular_level": _check_scalar(
                f"{mat_path} specular_level", params["specular_level"],
                mdl.GetInput("specular_level").Get(),
            ),
        }
        parts_rec[part] = {
            "mesh": mesh_path,
            "material": mat_path,
            "params": {
                "diffuse_color_constant": list(params["diffuse_color_constant"]),
                "metallic_constant": float(params["metallic_constant"]),
                "reflection_roughness_constant": float(params["reflection_roughness_constant"]),
                "specular_level": float(params["specular_level"]),
            },
            "read_back": read_back,
        }

    return {
        "preset": preset,
        "mode": "runtime_usd_override",
        "gpu_verified": False,
        "knife_prim_path": root,
        "parts": parts_rec,
    }


def _load_pxr_robot(pxr_modules):
    if pxr_modules is not None:
        return (
            pxr_modules["Gf"],
            pxr_modules["Sdf"],
            pxr_modules["Usd"],
            pxr_modules["UsdGeom"],
            pxr_modules["UsdPhysics"],
            pxr_modules["UsdShade"],
        )
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    return Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def _is_robot_visual_mesh(prim, root, UsdGeom, UsdPhysics):
    """True when ``prim`` is a visual Mesh strictly under ``root`` (excluding collisions and guide/proxy purposes)."""
    if not prim.IsA(UsdGeom.Mesh):
        return False
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        return False
    path_str = str(prim.GetPath())
    if path_str != root and not path_str.startswith(root + "/"):
        return False
    rel_parts = path_str[len(root):].strip("/").split("/")
    if any(seg in ("collisions", "colliders") for seg in rel_parts):
        return False
    purpose = UsdGeom.Imageable(prim).ComputePurpose()
    if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
        return False
    return True


def apply_robot_material(stage, robot_prim_path, preset, *, pxr_modules=None):
    """Bind ``preset`` to all visual meshes strictly under ``robot_prim_path`` on ``stage``, read back, and return a record.

    Args:
        stage: Live USD stage (``og.sim.stage``).
        robot_prim_path: Prim path of the robot object on the stage (e.g. ``/World/scene_0/robot0``).
        preset: Key in ``ROBOT_PRESETS`` (e.g. ``"white_painted"``).
        pxr_modules: Optional dict ``{"Gf", "Sdf", "Usd", "UsdGeom", "UsdPhysics", "UsdShade"}`` for CPU tests.

    Returns:
        dict: JSON-serializable record with ``preset``, ``mode``, ``gpu_verified``, ``robot_prim_path``,
            ``material``, ``mesh_count``, ``meshes``, ``params``, and ``read_back``.
    """
    params = get_robot_preset(preset)
    Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade = _load_pxr_robot(pxr_modules)
    root = str(robot_prim_path).rstrip("/")
    root_prim = stage.GetPrimAtPath(root)
    if root_prim is None or (hasattr(root_prim, "IsValid") and not root_prim.IsValid()):
        raise KnifeMaterialError(f"robot prim not found on stage: {root}")

    visual_prims = [
        p for p in Usd.PrimRange(root_prim)
        if _is_robot_visual_mesh(p, root, UsdGeom, UsdPhysics)
    ]
    if not visual_prims:
        raise KnifeMaterialError(f"no visual mesh prims found under robot prim: {root}")

    mat_path = f"{root}/Looks/RuntimeOverride_{preset}/body"
    material, mdl = _define_part_material(stage, mat_path, params, Gf, Sdf, UsdShade)

    bound_meshes = []
    for mesh_prim in visual_prims:
        mesh_path = str(mesh_prim.GetPath())
        binding = UsdShade.MaterialBindingAPI.Apply(mesh_prim)
        binding.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        bound_mat, _ = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()
        bound_path = str(bound_mat.GetPath()) if bound_mat is not None else ""
        if bound_path != mat_path:
            raise KnifeMaterialError(f"{mesh_path}: bound material reads back as {bound_path!r}, expected {mat_path!r}")
        bound_meshes.append(mesh_path)

    read_back = {
        "bound_material": mat_path,
        "bound_mesh_count": len(bound_meshes),
        "diffuse_color_constant": _check_vec3(
            f"{mat_path} diffuse_color_constant", params["diffuse_color_constant"],
            mdl.GetInput("diffuse_color_constant").Get(),
        ),
        "metallic_constant": _check_scalar(
            f"{mat_path} metallic_constant", params["metallic_constant"],
            mdl.GetInput("metallic_constant").Get(),
        ),
        "reflection_roughness_constant": _check_scalar(
            f"{mat_path} reflection_roughness_constant", params["reflection_roughness_constant"],
            mdl.GetInput("reflection_roughness_constant").Get(),
        ),
        "specular_level": _check_scalar(
            f"{mat_path} specular_level", params["specular_level"],
            mdl.GetInput("specular_level").Get(),
        ),
        "metallic_texture_influence": _check_scalar(
            f"{mat_path} metallic_texture_influence", 0.0,
            mdl.GetInput("metallic_texture_influence").Get(),
        ),
        "reflection_roughness_texture_influence": _check_scalar(
            f"{mat_path} reflection_roughness_texture_influence", 0.0,
            mdl.GetInput("reflection_roughness_texture_influence").Get(),
        ),
    }

    return {
        "preset": preset,
        "mode": "runtime_usd_override",
        "gpu_verified": False,
        "robot_prim_path": root,
        "material": mat_path,
        "mesh_count": len(bound_meshes),
        "meshes": bound_meshes,
        "params": {
            "diffuse_color_constant": list(params["diffuse_color_constant"]),
            "metallic_constant": float(params["metallic_constant"]),
            "reflection_roughness_constant": float(params["reflection_roughness_constant"]),
            "specular_level": float(params["specular_level"]),
        },
        "read_back": read_back,
    }
