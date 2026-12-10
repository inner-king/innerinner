# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The knife's blade samples and the lowest blade point above the board (coder 2, 2026-11-14; C2, design section 3: knife_not_down).

Pure: numpy only. The samples are the dense knife_blade points of research 1's clearance archive, in the knife's own frame (x from the
handle to the tip, y the blade normal, z up to the spine, the edge at z = 0: knife_asset.py's frame). Each physics step the runner
takes the knife's world pose and asks for the lowest sample above the board top. The R3b verdict is the lowest of those over the
window, the 3-tick hold included: knife_not_down when it stays above KNIFE_NOT_DOWN_MM.
"""

import numpy as np

KNIFE_NOT_DOWN_MM = 2.0  # design section 3 (cut_complete): the lowest blade sample must reach this height above the board in R3b
PART_BLADE = "knife_blade"  # the archive's part name for the blade samples (the bolster and the handle are other parts)


def load_blade_samples(archive_path):
    """The dense blade samples in the knife's frame, (N, 3) [m], from research 1's clearance archive.

    Raises:
        ValueError: when the archive holds no blade samples of the expected shape.
    """
    z = np.load(archive_path, allow_pickle=False)
    parts = np.array([str(s) for s in z["dense__knife_parts"]])
    pts = np.asarray(z["dense__knife_kframe"], dtype=float)
    blade = pts[parts == PART_BLADE]
    if blade.ndim != 2 or blade.shape[1] != 3 or len(blade) == 0:
        raise ValueError(f"the archive holds no {PART_BLADE} samples of shape (N, 3)")
    return blade


def lowest_above_board_mm(blade_kframe, T_knife_world, board_top_z_m):
    """The lowest blade sample above the board top [mm] for the knife at the world pose T_knife_world.

    Args:
        blade_kframe: (N, 3) the blade samples in the knife's frame [m] (load_blade_samples).
        T_knife_world: the knife's 4x4 world pose.
        board_top_z_m: the board's top face height [m].

    Returns:
        float: the lowest sample's height above the board top, in mm (zero when the edge touches the board).
    """
    T = np.asarray(T_knife_world, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"the knife pose must be 4x4, not {T.shape}")
    world_z = np.asarray(blade_kframe, dtype=float) @ T[2, :3] + T[2, 3]  # the z row of T applied to every sample
    return float((world_z.min() - float(board_top_z_m)) * 1000.0)


def knife_not_down(lowest_mm_per_tick, threshold_mm=KNIFE_NOT_DOWN_MM):
    """The R3b verdict: the lowest blade point over the window must reach threshold_mm above the board.

    The minimum over the physics steps equals the minimum over the ticks' own minima, so the runner passes one value per tick.

    Args:
        lowest_mm_per_tick: the lowest blade point above the board [mm] for each tick of the window (R3b, the hold included).
        threshold_mm: the height the lowest point must reach (design section 3: 2.0 mm).

    Returns:
        dict: threshold_mm, min_mm (the window's lowest point), reached (min_mm <= threshold_mm), knife_not_down (its negation), ticks.

    Raises:
        ValueError: when the window has no ticks.
    """
    v = np.asarray(lowest_mm_per_tick, dtype=float).reshape(-1)
    if v.size == 0:
        raise ValueError("the R3b window has no ticks")
    low = float(v.min())
    reached = bool(low <= float(threshold_mm))
    return {"threshold_mm": float(threshold_mm), "min_mm": low, "reached": reached, "knife_not_down": not reached,
            "ticks": int(v.size)}
