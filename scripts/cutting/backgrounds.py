# SPDX-License-Identifier: Apache-2.0
"""The one-arm dice's backgrounds (research 3's BG_PLAN): the six scenes, what each one takes, and the per-run record.

Pure numpy and hashlib: nothing here runs the simulator, so the seeded draws, the removal list and the record are checked on the CPU.
What the simulator does with them (the skybox, the 5c mesh's colour, the plate's material, the mesh's replacement) is checked on the GPU.

Three things are not decided here and are marked [hand]: the ranges of the lighting and of the mesh's hue (the coordinator and the
lead set them before the data). A replaced background runs only with its placement file (bg_placement/write_placement.py, coder 1's
rule v1.3; the generator's --background-placement); its "waiting" status says it has no place of its own.
"""

import colorsys
import hashlib
from dataclasses import dataclass

import numpy as np

from simfoundry.domain_randomization.lighting import color_temperature_to_rgb

#: The lighting draw, confirmed by the lead and research 3 (the brief's addendum of 21:52): the colour temperature is drawn uniformly in
#: mired (10^6 / T) over this range in K, the skybox intensity is SKYBOX_INTENSITY_BASE times U(LIGHT_INTENSITY), and the colour is
#: rgb(T) scaled so its luminance is LUMA_TARGET. The range is a constant in this one place.
COLOUR_TEMPERATURE_RANGE_K = (2700.0, 6500.0)
LIGHT_INTENSITY = (0.7, 1.3)  # the skybox intensity multiplier
LUMA_TARGET = 0.879  # the colour's luminance Y = 0.2126 R + 0.7152 G + 0.0722 B, after scaling (brightness is the intensity's job)
#: the skybox intensity the multiplier scales: the run's default dome light [hand: from the recorded ACES reference render]
SKYBOX_INTENSITY_BASE = 2500.0
#: the 5c mesh's hue shift, +- [deg] [hand]
MESH_HUE_DEG = 12.0
#: the saturation of the colour tint that carries the mesh's hue shift (a faint cast; the GPU check shows whether it reads) [hand]
MESH_TINT_SATURATION = 0.15
#: the plate's texture is a procedural stripe-and-dot pattern; its size in texels
PLATE_TEXELS = 256

#: what the kitchen scene's objects are taken out for, by their category (the bundle rule: a replaced background has none of them)
KITCHEN_REMOVED = {
    "blue_sink_stopper": "sink stopper of the kitchen scan",
    "pot_with_liquid": "pot of the kitchen scan",
    "beige_tray": "tray of the kitchen scan",
    "onion": "vegetable of the kitchen scan",
    "zucchini": "vegetable of the kitchen scan",
}
REMOVAL_RULE = "a replaced background takes out the kitchen objects (coordinator: the bundle is the board, tofu, base and cameras)"


@dataclass(frozen=True)
class Background:
    """One background of the plan: where it is, whether it trains, the yaw of the bundle on it, the background's z offset, and whether
    the generator can run it yet ("open") or is waiting for the placement rule ("waiting")."""

    id: str
    label: str
    place: str
    learn: bool
    source: str  # "kitchen_mesh" | "kitchen_splat" | "replaced"
    yaw_deg: int
    z_offset_m: float
    status: str


BACKGROUNDS = {
    b.id: b for b in (
        Background("kitchen_mesh", "lidar kitchen, 5c mesh", "kitchen (the user's)", True, "kitchen_mesh", 0, 0.0, "open"),
        Background("kitchen_p1", "lidar kitchen, P1 splat", "kitchen (the same room)", True, "kitchen_splat", 0, 0.0, "open"),
        Background("mailbox", "B mailbox_xv2_r1", "office [estimated]", True, "replaced", 0, 0.0, "waiting"),
        # C: the scanned surface sits 0.020 m low; the background mesh is raised by that (visual only; the bundle and floor stay)
        Background("droid1_norobot", "C droid_v1_norobot", "DROID Station 1", True, "replaced", 270, 0.020, "waiting"),
        Background("throwaway", "E throwaway_xv2_r1", "white booth", True, "replaced", 0, 0.0, "waiting"),
        # D is held out: never trained on, never used to choose a run, a demo or a hyperparameter
        Background("droid2", "D droid_v2 (held out)", "DROID Station 4", False, "replaced", 90, 0.0, "waiting"),
        # D' candidates (DPRIME_SELECTION_RULE): the same scan as D turned 0 or 270 deg; evaluation only, never trained on
        Background("droid2_0", "D' droid_v2 0 deg (evaluation only)", "DROID Station 4", False, "replaced", 0, 0.0, "waiting"),
        Background("droid2_270", "D' droid_v2 270 deg (evaluation only)", "DROID Station 4", False, "replaced", 270, 0.0, "waiting"),
    )
}


def background(background_id):
    """The Background named ``background_id``; KeyError names the choices."""
    try:
        return BACKGROUNDS[background_id]
    except KeyError:
        raise KeyError(f"unknown background {background_id!r} (choices: {', '.join(BACKGROUNDS)})") from None


def z_offset_m(background_id):
    """The background mesh's raise [m] (C: +0.020; the others 0)."""
    return background(background_id).z_offset_m


def removed_objects(init_info, background_id):
    """The scene's objects a background takes out, by name, with their category and the reason. Kitchen backgrounds take none.

    ``init_info`` is the scene JSON's ``objects_info.init_info`` (the category is each entry's ``args.category``).
    """
    if background(background_id).source != "replaced":
        return []
    out = []
    for name, entry in init_info.items():
        category = (entry.get("args") or {}).get("category")
        if category in KITCHEN_REMOVED:
            out.append({"name": name, "category": category, "reason": KITCHEN_REMOVED[category] + ": " + REMOVAL_RULE})
    return sorted(out, key=lambda r: r["name"])


def _rng(seed, stream):
    return np.random.default_rng([int(seed), int(stream)])


def lighting_colour(temperature_k):
    """The skybox colour for a colour temperature: rgb(T) (simfoundry's color_temperature_to_rgb) scaled so that its luminance Y is
    LUMA_TARGET, Y = 0.2126 R + 0.7152 G + 0.0722 B. The brightness is left to the intensity."""
    r, g, b = (float(v) for v in color_temperature_to_rgb(temperature_k))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return [r * LUMA_TARGET / y, g * LUMA_TARGET / y, b * LUMA_TARGET / y]


def sample_lighting(seed):
    """The seed's lighting. The colour temperature is drawn uniformly in mired (10^6 / T) over COLOUR_TEMPERATURE_RANGE_K, then the intensity
    multiplier is drawn; the intensity is SKYBOX_INTENSITY_BASE times it. Deterministic in the seed."""
    rng = _rng(seed, 1)
    t_lo, t_hi = COLOUR_TEMPERATURE_RANGE_K
    mired = float(rng.uniform(1.0e6 / t_hi, 1.0e6 / t_lo))
    temperature = 1.0e6 / mired
    multiplier = float(rng.uniform(*LIGHT_INTENSITY))
    return {"intensity": SKYBOX_INTENSITY_BASE * multiplier, "intensity_multiplier": multiplier, "colour_temperature_k": temperature,
            "mired": mired, "colour_rgb": lighting_colour(temperature)}


def sample_mesh_hue(seed):
    """The seed's hue shift of the 5c mesh [deg], within +- MESH_HUE_DEG. Deterministic in the seed."""
    return float(_rng(seed, 2).uniform(-MESH_HUE_DEG, MESH_HUE_DEG))


def mesh_tint_rgb(hue_deg):
    """The colour tint that carries a hue shift onto the 5c mesh's materials: a faint cast of that hue (MESH_TINT_SATURATION), full value."""
    return [float(v) for v in colorsys.hsv_to_rgb((float(hue_deg) % 360.0) / 360.0, MESH_TINT_SATURATION, 1.0)]


def write_plate_png(params, path, texels=PLATE_TEXELS):
    """Writes the plate's texture PNG (the seed's own pattern, see plate_texture) and returns its md5. PIL: it is in every env that runs this."""
    from PIL import Image

    Image.fromarray(plate_texture(params, texels)).save(path)
    return file_md5(path)


def plate_texture_params(seed):
    """The seed's texture of the plate: a stripe period and phase, a dot spacing, and two colours (RGB 0-255). Deterministic in the seed."""
    rng = _rng(seed, 3)
    return {"stripe_period_texels": int(rng.integers(12, 40)), "stripe_phase_texels": int(rng.integers(0, 40)),
            "dot_spacing_texels": int(rng.integers(20, 48)),
            "colour_a": [int(v) for v in rng.integers(60, 200, size=3)], "colour_b": [int(v) for v in rng.integers(60, 200, size=3)]}


def plate_texture(params, texels=PLATE_TEXELS):
    """The plate's texture (texels x texels x 3, uint8) from its parameters: stripes of colour A on B, with a dot of B every spacing."""
    y, x = np.mgrid[0:texels, 0:texels]
    stripes = ((x + params["stripe_phase_texels"]) // params["stripe_period_texels"]) % 2 == 0
    dots = ((x % params["dot_spacing_texels"]) < 3) & ((y % params["dot_spacing_texels"]) < 3)
    a = np.asarray(params["colour_a"], dtype=np.uint8)
    b = np.asarray(params["colour_b"], dtype=np.uint8)
    img = np.where(stripes[..., None], a, b).astype(np.uint8)
    img[dots] = b
    return img


def file_md5(path):
    """The md5 of a file's bytes (the record names the files a run reads)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def background_static(background_id, files=(), removed=None):
    """The part of a background's record that does not change between episodes: its id and place, its yaw and z offset, the md5 of each
    file the run reads (``files``: (role, path) pairs), and the objects it takes out (``removed``: removed_objects' result). Computed once
    per run, because a splat's md5 reads the whole file."""
    bg = background(background_id)
    return {
        "id": bg.id, "label": bg.label, "place": bg.place, "learn": bg.learn, "yaw_deg": bg.yaw_deg,
        "background_z_offset_m": bg.z_offset_m,
        "files": [{"role": role, "path": str(path), "md5": file_md5(path)} for role, path in files],
        "removed": list(removed or []),
        "gpu_verified": False,  # the skybox, the mesh's tint and the plate's material are checked on the GPU; the record says so until then
        "lighting_distribution": {"temperature_range_k": list(COLOUR_TEMPERATURE_RANGE_K), "drawn_in": "mired (1e6 / T), uniform",
                                  "intensity_base": SKYBOX_INTENSITY_BASE, "intensity_multiplier_range": list(LIGHT_INTENSITY),
                                  "colour": "rgb(T) scaled so that its luminance 0.2126 R + 0.7152 G + 0.0722 B is LUMA_TARGET",
                                  "luma_target": LUMA_TARGET},
    }


def draw_background(static, seed):
    """One episode's record of a background: ``static`` (background_static) with the seed's draws (lighting, mesh hue, plate texture).

    ``applied`` says what the simulator has been shown to take: nothing until the GPU check of each part has been run.
    """
    hue = sample_mesh_hue(seed)
    return dict(static, seed=int(seed), lighting=sample_lighting(seed), mesh_hue_deg=hue, mesh_tint_rgb=mesh_tint_rgb(hue),
                plate_texture=plate_texture_params(seed), applied={"lighting": False, "mesh_hue": False, "plate": False})
