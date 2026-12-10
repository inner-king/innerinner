# SPDX-License-Identifier: Apache-2.0
"""Particle colours of a food from its material, for ``--food-albedo material``.

The runner draws every food in the tofu's colours (``render.tofu_look``). A policy that learns from the camera
images sees that, so a cucumber that is cut as a cucumber but looks like tofu is the wrong picture. This module
gives each particle the colours of the food: skin particles the skin's colour, the inside a blend from the outer
flesh at the surface to the inner flesh at the centre.

The values are not chosen here. They come from the team's food-cutting branch (``origin/research4/food-cutting``,
commit ff9a420a, ``scripts/cutting/food/og_veg_cut.py``, md5 214c4d34f1bd370a8f8b8001f3a18c61):

* cucumber, zucchini, carrot, potato and tofu: its ``VEG`` table (``skin``, ``flesh_in``, ``flesh_out``, lines 34-59).
* garlic, onion and luncheon: that table gives them one shared near-white placeholder (``_NEW``, lines 52-56), and
  says their colours are in the shape's json. ``make_food_shapes.py`` ``FOODS`` holds them (``garlic_clove``,
  ``onion_half``, ``luncheon_block``: a ``skin`` and a ``flesh`` colour). The flesh colour is both ``flesh_in`` and
  ``flesh_out`` there, because the source records one.

A material this table does not name is refused: a food that quietly came out tofu-white is the picture this option
exists to remove.
"""
from __future__ import annotations

import numpy as np

# food -> (skin, flesh_in, flesh_out), linear RGB in 0-1
FOOD_COLORS = {
    "cucumber": ((0.10, 0.24, 0.08), (0.92, 0.92, 0.80), (0.80, 0.86, 0.55)),
    "zucchini": ((0.34, 0.50, 0.20), (0.95, 0.94, 0.82), (0.86, 0.90, 0.66)),
    "carrot": ((0.85, 0.42, 0.10), (0.98, 0.70, 0.35), (0.95, 0.52, 0.12)),
    "potato": ((0.66, 0.50, 0.32), (0.96, 0.90, 0.66), (0.94, 0.86, 0.60)),
    "tofu": ((0.92, 0.89, 0.78), (0.96, 0.94, 0.86), (0.95, 0.93, 0.84)),
    "garlic": ((0.93, 0.89, 0.78), (0.98, 0.95, 0.84), (0.98, 0.95, 0.84)),
    "onion": ((0.93, 0.88, 0.70), (0.96, 0.94, 0.86), (0.96, 0.94, 0.86)),
    "luncheon": ((0.86, 0.56, 0.52), (0.90, 0.62, 0.58), (0.90, 0.62, 0.58)),
}
# the runner's --material name -> the food above
MATERIAL_FOOD = {
    "cucumber": "cucumber", "zucchini": "zucchini", "carrot": "carrot", "potato": "potato",
    "garlic": "garlic", "onion": "onion", "luncheon": "luncheon",
    "firm_tofu": "tofu", "silken_tofu": "tofu", "extra_firm_tofu": "tofu", "pressed_tofu": "tofu",
}


def food_colors(material_name: str):
    """The (skin, flesh_in, flesh_out) colours of a material; ValueError when the table does not name it."""
    if material_name not in MATERIAL_FOOD:
        raise ValueError(f"--food-albedo material has no colours for the material {material_name!r}; "
                         f"it knows {sorted(MATERIAL_FOOD)}")
    return FOOD_COLORS[MATERIAL_FOOD[material_name]]


def material_albedo(x0, skin, material_name: str):
    """Albedo of each particle from its material.

    Args:
        x0: Initial particle positions, shape (N, 3).
        skin: Whether each particle started on the solid's outer skin, shape (N,).
        material_name: The runner's --material name.

    Returns:
        Albedo, shape (N, 3). Skin particles carry the skin colour. The others blend from ``flesh_out`` at the skin
        to ``flesh_in`` at the deepest particle, by their distance to the nearest skin particle.
    """
    from scipy.spatial import cKDTree

    skin_rgb, flesh_in, flesh_out = (np.asarray(c, dtype=float) for c in food_colors(material_name))
    x0 = np.asarray(x0, dtype=float)
    s = np.asarray(skin, dtype=bool)
    albedo = np.empty((len(x0), 3))
    albedo[:] = skin_rgb
    if s.any() and not s.all():
        depth = cKDTree(x0[s]).query(x0[~s])[0]
        rr = 1.0 - depth / max(float(depth.max()), 1e-12)  # 1 at the skin, 0 at the deepest particle
        albedo[~s] = flesh_in[None] * (1.0 - rr[:, None]) + flesh_out[None] * rr[:, None]
    elif not s.any():
        albedo[:] = 0.5 * (flesh_in + flesh_out)
    return albedo
