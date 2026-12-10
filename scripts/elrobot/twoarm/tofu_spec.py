# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two-arm tofu episodes' specification (T1, coder 2, 2026-11-14). Pure: no Isaac, no OmniGibson.

SPEC holds only what the tofu box and research 2 fix: the asset, the mass, the press force range, the force per millimetre, and
the task sentence. What research 1's layout gives (the placement on the board, the asset's yaw, the press point's offset, the
section width) is not written here. from_layout() reads it from layout_tofu.json and records the file's sha256, so a moved layout
cannot leave an old number behind (the code lead, 2026-11-14). The press depth is not set here either: it is F_target / K, with K
measured in the first episode, so the runner refuses to press while overpress_m is None.
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import press_checks as pc  # noqa: E402

#: The box asset of each look (the code lead, 2026-11-14): 'flat' is the default; 'texture' is research 3's block map, kept for comparison.
ASSET_DIR = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/assets')
LOOK_ASSETS = {"flat": f"{ASSET_DIR}/tofu_box_flat/tofu_box.usda", "texture": f"{ASSET_DIR}/tofu_box/tofu_box.usda"}
DEFAULT_LOOK = "flat"

SPEC = {
    "object": "두부 상자(강체)",
    "asset_usd": LOOK_ASSETS[DEFAULT_LOOK],
    "size_m": [0.09631534906748102, 0.09183567831794304, 0.030],  # the P3 tofu: 96.3 mm along local x, 91.8 mm along local y
    "mass_kg": 0.2812768961665223,  # density 1060 × the box volume (food_params of runs_p3/twin_a)
    "density_kg_m3": 1060.0,
    "board_top_z_m": -0.06,
    "press": {
        # the press depth is F_target / K, with K (press stiffness, N/mm) measured in the first episode; research 1's K-based depths
        # are in its README and are not used here. None refuses the press.
        "overpress_m": None,
        "force_range_N": [0.2, 0.5],
        "force_target_N": 0.35,
        "force_source": ("연구 2 tofu/CUTTING_ko.md ac32ead9a7cf §2: the closed jaws' contact area 0.88–1.05 cm² (research 1), "
                         "pressure at most 5 kPa. The first 0.5–2 N assumed 4 cm² and is not used."),
        "approach_speed_max_mm_s": 20.0,  # placeholder: the jaws' speed at the first contact (to be measured)
        "in_range_fraction": pc.IN_RANGE_FRACTION,
        "max_move_mm": pc.MAX_MOVE_MM,
    },
    "force_per_mm_range_N_mm": list(pc.FORCE_PER_MM_RANGE),  # research 2 confirms this range (0.079–0.144 N/mm)
    # the layout file is read by from_layout(); its path is passed by the runner, and its sha256 goes into each episode's json
    "layout": "research 1's layout_tofu.json; the runner passes its path to tofu_layout.load_layout, then from_layout",
    "task": "cut the tofu box into two pieces with the right arm, while the left arm presses its top end",
}

# the keys from_layout() adds: the layout's values and the file's hash
DERIVED_KEYS = ("placement", "section_width_mm", "layout_sha256")


def asset_usd(look=DEFAULT_LOOK):
    """The .usda of a box look. Raises ValueError for a look the asset does not come in."""
    if look not in LOOK_ASSETS:
        raise ValueError(f"unknown tofu box look {look!r}; known: {sorted(LOOK_ASSETS)}")
    return LOOK_ASSETS[look]


def from_layout(layout, layout_sha256, spec=SPEC):
    """The spec with what research 1's layout gives: the placement, the asset's yaw, the press point's offset, the section width,
    and the layout file's sha256 (which the episode's json records).

    Args:
        layout (dict): the layout as tofu_layout.load_layout returns it
        layout_sha256 (str): the sha256 of the layout file's bytes
        spec (dict): the static spec (SPEC by default); it is not changed

    Returns:
        dict: a copy of spec with the derived keys set
    """
    sv = layout["spec_values_for_tofu_spec"]
    out = copy.deepcopy(spec)
    out["placement"] = {"centre_xy_m": [float(v) for v in sv["placement_centre_xy_m"]],
                        "yaw_deg": float(layout["tofu"]["yaw_deg"]),
                        "asset_yaw_deg": float(sv["asset_yaw_deg"])}
    out["press"]["point_xy_offset_from_centre_m"] = [float(v) for v in sv["press_point_xy_offset_from_centre_m"]]
    out["section_width_mm"] = float(sv["section_width_mm"])
    out["layout_sha256"] = str(layout_sha256)
    return out


def episode_spec(seed, spec):
    """The spec of one episode: the spec with the seed's cutting threshold per millimetre of blade contact drawn in. The threshold
    range is the force per millimetre range times the layout's section width."""
    s = dict(spec)
    s["force_per_mm_n"] = pc.draw_force_per_mm(seed)
    width = float(spec["section_width_mm"])
    s["threshold_range_N"] = list(pc.threshold_range_N((width, width)))
    return s


def check_spec(spec=SPEC):
    """The consistency checks of the static part of the spec.

    Returns:
        list of str: the problems found (empty when the static part is usable for a press)
    """
    problems = []
    sx, sy, sz = spec["size_m"]
    volume = sx * sy * sz
    if abs(spec["mass_kg"] / volume - spec["density_kg_m3"]) > 0.002 * spec["density_kg_m3"]:
        problems.append("mass / volume is not the density")
    press = spec["press"]
    if press["force_range_N"] is None:
        problems.append("the press force range is None")
    else:
        lo, hi = press["force_range_N"]
        if not 0.0 < lo < press["force_target_N"] < hi:
            problems.append("the press force target is not inside the force range")
    if press["overpress_m"] is None:
        problems.append("overpress_m is None: the press depth is F_target / K, from K measured in the first episode")
    lo, hi = spec["force_per_mm_range_N_mm"]
    if not 0.0 < lo < hi:
        problems.append("the force per mm range is not an interval")
    return problems


def check_derived(spec):
    """The layout-derived keys: the runner refuses a spec that has not been through from_layout().

    Returns:
        list of str: one message per missing key (empty when all are there)
    """
    problems = [f"{key} is not in the spec: call from_layout() with the layout file" for key in DERIVED_KEYS if key not in spec]
    if "placement" in spec and len(spec["placement"]["centre_xy_m"]) != 2:
        problems.append("placement centre is not an (x, y) pair")
    if "point_xy_offset_from_centre_m" not in spec.get("press", {}):
        problems.append("the press point offset is not in the spec: call from_layout() with the layout file")
    return problems
