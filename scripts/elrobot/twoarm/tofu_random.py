# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The T1 episode's randomisation draws (coder 2, 2026-11-14; design section 4 and 5.0; the code lead's C4a review). Pure: numpy,
press_checks and tofu_layout.

One seed gives one episode's draws, from a fixed generator tag, so a re-run with the same seed draws the same values. Every draw is uniform in
an interval that the layout's validated bands give (research 1's layout, definition B: du along the blade axis, which the blade does not
follow; dv along the blade normal, which it does; both are components in the knife frame turned by the yaw, drawn with the yaw first):
  slice_mm           the cut's slice thickness, continuous: uniform in slice_t_mm, whose ends are the two slices the poses interpolate between
                     (tofu_layout.interpolation_slices).
  yaw_deg            the tofu's yaw, uniform in yaw_deg (absolute degrees).
  place_axis_mm      du, the shift along the blade axis, uniform in du_mm.
  place_normal_mm    dv, the shift along the blade normal, uniform in dv_mm.
  press_d_mm         the press point's distance from the near end, uniform in press_d_mm.
  press_lateral_mm   the press point's u along the blade, uniform in press_lateral_mm.
  force_per_mm_n     the cutting threshold per millimetre of blade contact (press_checks.draw_force_per_mm: 0.079–0.144 N/mm).

The bands are read from the layout by bands_from_layout, and the runner records them in the episode's json as the file gives them. A layout with
other bands changes the draws without a code change. No band value is written in this module: the layout is the only source.
"""

import numpy as np

import press_checks as pc
import tofu_layout

DRAW_TAG = 0x7A11  # the generator's tag for these draws, distinct from the other seed tags of the runner
DRAWN_INTERVALS = ("press_d_mm", "press_lateral_mm", "du_mm", "dv_mm", "yaw_deg")  # the validated bands the draws take, besides the slice


def bands_from_layout(layout):
    """The draw bands, read from the layout's validated bands and its right poses.

    Args:
        layout: the layout's data, as tofu_layout.load_layout returns it (or the raw json: the same keys).

    Returns:
        dict: slice_t_mm (the interpolation ends [t_lo, t_hi], which the layout's band must reach), press_d_mm, press_lateral_mm, du_mm, dv_mm
        and yaw_deg (each the layout's [lo, hi] interval), and pose_slices_mm (the slices with all five poses, ascending). Plain numbers and
        lists, so the dict goes into the json as it is.

    Raises:
        tofu_layout.LayoutError: when a band is missing or not an interval, or the slice band does not end at two complete slices.
    """
    try:
        v = layout["randomisation"]["validated_bands"]
    except (KeyError, TypeError) as err:
        raise tofu_layout.LayoutError("the layout has no randomisation.validated_bands") from err
    by_slice = tofu_layout.right_poses_by_slice(layout)
    t_lo, t_hi = tofu_layout.interpolation_slices(by_slice, tofu_layout.band_interval(v, "slice_t_mm"))
    complete = [t for t in by_slice if all(s in by_slice[t] for s in tofu_layout.POSE_STEPS)]
    out = {"slice_t_mm": [t_lo, t_hi]}
    for key in DRAWN_INTERVALS:
        out[key] = list(tofu_layout.band_interval(v, key))
    out["pose_slices_mm"] = complete
    return out


def draw_episode(seed, bands):
    """The randomisation draws of one episode, as a dict of plain floats.

    The generator's order is fixed: slice, yaw, du, dv, press d, press lateral (then the force, from press_checks).

    Args:
        seed: the episode's seed (the runner's SEED).
        bands: bands_from_layout's dict for the layout the batch uses.

    Returns:
        dict: slice_mm, yaw_deg, place_axis_mm, place_normal_mm, press_d_mm, press_lateral_mm, force_per_mm_n.
    """
    rng = np.random.default_rng([int(seed), DRAW_TAG])
    slice_mm = float(rng.uniform(*bands["slice_t_mm"]))
    yaw_deg = float(rng.uniform(*bands["yaw_deg"]))
    place_axis_mm = float(rng.uniform(*bands["du_mm"]))
    place_normal_mm = float(rng.uniform(*bands["dv_mm"]))
    press_d_mm = float(rng.uniform(*bands["press_d_mm"]))
    press_lateral_mm = float(rng.uniform(*bands["press_lateral_mm"]))
    return {"slice_mm": slice_mm, "yaw_deg": yaw_deg, "place_axis_mm": place_axis_mm, "place_normal_mm": place_normal_mm,
            "press_d_mm": press_d_mm, "press_lateral_mm": press_lateral_mm, "force_per_mm_n": pc.draw_force_per_mm(seed)}
