# SPDX-License-Identifier: Apache-2.0
"""Applies one episode's background draw (backgrounds.draw_background) to the simulator, reads each value back, and checks it.

Every apply sets a value, reads it back from the object the simulator renders with, and fails when the read value is not finite or is
not the value that was set (a value the simulator clipped or ignored is the same failure: the record holds what is shown, not what was
asked). The objects are duck-typed: the skybox is OmniGibson's ``og.sim.skybox`` (intensity, color); the 5c mesh and the plate are USD
prims (``GetAttribute``, ``GetPath``, ``GetTypeName``, ``GetConnections``), the stage's ``Traverse`` and ``GetPrimAtPath``.

The 5c mesh is tinted through its texture readers, not by a new material: each UsdPreviewSurface's diffuseColor is fed by a UsdUVTexture
whose ``inputs:file`` is replaced by a PNG of the original texture times the tint (written under the run's folder; the USD is not saved).
A constant diffuseColor is multiplied directly. The kitchen splat replaces the mesh, so for it the tint is not applicable.

The GPU check of each part is separate (the record's gpu_verified). The CPU tests use fakes, and the real scene's mesh_background_0.usd
(opened read-only, under the editor env with pxr).
"""

import math
from pathlib import Path

from backgrounds import file_md5

SKYBOX_TOLERANCE = {"intensity_rel": 1e-6, "colour_abs": 1e-6}
TEXTURE_ATTRIBUTE = "inputs:diffuse_texture"
SURFACE_TYPE = "UsdPreviewSurface"
MESH_NAME = "mesh_background_0"
#: reader path -> the texture file it had before the first tint of this process. Every episode tints the original, not the last tinted
#: PNG (which the reader shows after the first episode). The tests clear it.
ORIGINAL_TEXTURES = {}


class BackgroundApplyError(RuntimeError):
    """A background value the simulator does not show as set (or not finite), or a part with nothing to apply it to."""


def _finite(name, values):
    if not all(math.isfinite(v) for v in values):
        raise BackgroundApplyError(f"{name} is not finite after the apply: {values}")


def _same_scalar(name, want, got, rel):
    _finite(name, [got])
    if not math.isclose(got, want, rel_tol=rel, abs_tol=0.0):
        raise BackgroundApplyError(f"{name}: set {want!r}, the simulator shows {got!r}")


def _same_vector(name, want, got, abs_tol):
    _finite(name, got)
    if len(got) != len(want) or any(abs(a - b) > abs_tol for a, b in zip(want, got)):
        raise BackgroundApplyError(f"{name}: set {list(want)!r}, the simulator shows {list(got)!r}")


def _asset_path_text(value):
    """The path an asset-valued attribute shows: a pxr AssetPath's ``path``, or the string itself."""
    return str(getattr(value, "path", value))


def apply_skybox(skybox, lighting):
    """The dome light's intensity and colour (og.sim.skybox), set, then read back and compared with the draw."""
    skybox.intensity = float(lighting["intensity"])
    skybox.color = [float(v) for v in lighting["colour_rgb"]]
    got_intensity = float(skybox.intensity)
    got_colour = [float(v) for v in skybox.color]
    _same_scalar("skybox intensity", float(lighting["intensity"]), got_intensity, SKYBOX_TOLERANCE["intensity_rel"])
    _same_vector("skybox colour", lighting["colour_rgb"], got_colour, SKYBOX_TOLERANCE["colour_abs"])
    return {"intensity": got_intensity, "colour_rgb": got_colour}


def mesh_root(scene, background_id):
    """The prim path of the 5c mesh in the simulator (its object's prim, from the scene registry); None when the background has no mesh
    (the kitchen splat removes it). ``scene`` is env.scene."""
    if background_id != "kitchen_mesh":
        return None
    return str(scene.object_registry("name", MESH_NAME).prim_path)


def mesh_surfaces(stage, root):
    """The UsdPreviewSurface shaders under the 5c mesh's root prim. For each: the texture reader that feeds its diffuseColor (its prim
    path), or None when the colour is a constant (then ``constant`` holds it). An empty result is an error: the mesh must be there."""
    root = str(root)
    out = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith(root) or prim.GetTypeName() != "Shader":
            continue
        ident = prim.GetAttribute("info:id")
        if ident is None or ident.Get() != SURFACE_TYPE:
            continue
        diffuse = prim.GetAttribute("inputs:diffuseColor")
        if diffuse is None:
            raise BackgroundApplyError(f"{path} has no inputs:diffuseColor to tint")
        connections = diffuse.GetConnections()
        texture = str(connections[0]).split(".outputs:")[0] if connections else None
        constant = None
        if not texture:
            value = diffuse.Get()
            if value is None:
                raise BackgroundApplyError(f"{path}: the diffuse colour is neither a texture nor a value")
            constant = [float(v) for v in value]
        out.append({"surface": path, "texture": texture, "constant": constant})
    if not out:
        raise BackgroundApplyError(f"no {SURFACE_TYPE} shader under {root}: the 5c mesh's material is not where the tint looks")
    return out


def _texture_file(value, layer_dir):
    """The file an asset value names: its resolved path when the stage resolved it, else the path under ``layer_dir``."""
    resolved = getattr(value, "resolvedPath", "") or ""
    if resolved:
        return Path(resolved)
    raw = _asset_path_text(value).strip("@")
    if layer_dir is None:
        raise BackgroundApplyError(f"the texture {raw!r} is not resolved and no layer folder was given")
    p = Path(raw)
    return p if p.is_absolute() else Path(layer_dir) / raw


def tinted_texture(source, tint_rgb, out_path):
    """Writes the texture at ``source`` multiplied by ``tint_rgb`` (the colour channels; the alpha is kept) to ``out_path``. Returns its md5."""
    import numpy as np
    from PIL import Image

    img = Image.open(source)
    arr = np.asarray(img.convert("RGBA" if "A" in img.getbands() else "RGB")).astype(np.float64)
    scale = np.asarray(tint_rgb, dtype=np.float64)
    arr[..., :3] = np.clip(np.round(arr[..., :3] * scale), 0, 255)
    Image.fromarray(arr.astype(np.uint8)).save(out_path)
    return file_md5(out_path)


def apply_mesh_tint(stage, root, tint_rgb, out_dir, tag, layer_dir=None):
    """The 5c mesh's tint, through its surfaces: each texture reader's file is replaced by the tinted PNG (written to out_dir) and read
    back; a constant diffuse colour is multiplied and read back. Returns one record per surface, with the md5 of what was written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = []
    for index, surface in enumerate(mesh_surfaces(stage, root)):
        if surface["texture"] is not None:
            reader = stage.GetPrimAtPath(surface["texture"])
            file_attr = reader.GetAttribute("inputs:file")
            if file_attr is None:
                raise BackgroundApplyError(f"{surface['texture']} has no inputs:file to tint")
            source = ORIGINAL_TEXTURES.setdefault(surface["texture"], _texture_file(file_attr.Get(), layer_dir))
            if not source.is_file():
                raise BackgroundApplyError(f"the texture {source} is not on disk")
            tinted = out_dir / f"mesh_tint_{tag}_{index}.png"
            md5 = tinted_texture(source, tint_rgb, tinted)
            file_attr.Set(str(tinted))
            shown = _asset_path_text(file_attr.Get())
            if shown != str(tinted):
                raise BackgroundApplyError(f"texture {surface['texture']}: set {str(tinted)!r}, the reader shows {shown!r}")
            record.append({"surface": surface["surface"], "mode": "texture", "texture": surface["texture"], "source": str(source),
                           "tinted_png": str(tinted), "md5": md5})
        else:
            diffuse = stage.GetPrimAtPath(surface["surface"]).GetAttribute("inputs:diffuseColor")
            new = [c * t for c, t in zip(surface["constant"], tint_rgb)]
            diffuse.Set(tuple(new))
            got = [float(v) for v in diffuse.Get()]
            _same_vector(f"diffuse colour of {surface['surface']}", new, got, abs_tol=1e-6)
            record.append({"surface": surface["surface"], "mode": "constant", "colour": got})
    if not record:
        raise BackgroundApplyError("no surface was tinted")
    return record


def plate_applies(prim, png_path, png_md5):
    """The plate's diffuse texture: the PNG path set on the material, read back, and the file's md5 checked against the one written."""
    path = str(Path(png_path))
    attr = prim.GetAttribute(TEXTURE_ATTRIBUTE)
    attr.Set(path)
    shown = _asset_path_text(attr.Get())
    if shown != path:
        raise BackgroundApplyError(f"plate texture: set {path!r}, the material shows {shown!r}")
    md5 = file_md5(path)
    if md5 != png_md5:
        raise BackgroundApplyError(f"plate texture file changed after it was written: md5 {md5} against {png_md5}")
    return {"path": shown, "md5": md5}


def apply_background(draw, skybox, stage=None, mesh_root_path=None, out_dir=None, layer_dir=None, plate_prim=None, plate_png=None,
                     plate_md5=None):
    """Applies one episode's draw and returns what was read back, per part. The parts:

    - the skybox (always);
    - the 5c mesh's tint, when ``mesh_root_path`` is given (the kitchen mesh); None otherwise (the kitchen splat has no mesh: not applicable);
    - the plate, when ``plate_prim`` is given (the plate is not placed in the scene yet: None otherwise).

    ``draw["applied"]`` is set from what was read back. Raises BackgroundApplyError on any failure.
    """
    lighting = apply_skybox(skybox, draw["lighting"])
    tint = None
    if mesh_root_path is not None:
        if stage is None or out_dir is None:
            raise BackgroundApplyError("a 5c mesh tint needs the stage and the folder to write the tinted textures to")
        tint = apply_mesh_tint(stage, mesh_root_path, draw["mesh_tint_rgb"], out_dir, tag=f"seed{draw['seed']}", layer_dir=layer_dir)
    plate = None
    if plate_prim is not None:
        if plate_png is None or plate_md5 is None:
            raise BackgroundApplyError("a plate prim needs its texture file and its md5")
        plate = plate_applies(plate_prim, plate_png, plate_md5)
    draw["applied"] = {"lighting": True, "mesh_hue": tint is not None, "plate": plate is not None}
    return {"lighting": lighting, "mesh_tint": tint, "plate": plate}
