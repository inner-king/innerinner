# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""A piece count for the report that does not depend on the solver's bonded pairs (pure numpy): the dice outcome's ``pieces_report``.

``MPMCuttingSim.piece_groups`` joins the grid fields bonded across an unfinished cut. begin_cut also bonds both halves of a later cut to the
piece across the slit, which is right for a crossing cut and wrong for a parallel one: the far piece is bonded to a slit it no longer touches.
After one unfinished cut every complete parallel cut that follows leaves the pieces in one group (research 2's replay: 1 group for a strip
that is physically 3; the Franka's dicing evals ended with '1 piece' in 16 of 22 episodes whose first cut was unfinished). ``dice_basic``
already needs every cut complete, so the verdict is unaffected; ``pieces``, ``pieces_over_tenth`` and the mass ratios in the dice block are not
physical after an unfinished cut. The solver is not changed here, and this count is reported next to them, never read by a verdict.

The count: a complete cut parts the tofu along its whole plane, an unfinished one does not part it. So the physical pieces are the cells the
complete cuts' planes make, and a particle's cell is the side it is on of each complete cut's plane (the cut's frame, fixed at begin_cut).
"""

import numpy as np


def piece_cells(positions, cut_frames, complete):
    """The cell of each particle: one integer per distinct combination of sides of the complete cuts' planes.

    Args:
        positions: (n, 3) the particles' world positions in the solver's frame.
        cut_frames: for each cut the solver made, its frame (origin, e_u, e_v, e_w); e_v is the plane's normal.
        complete: for each of those cuts, whether it is through.

    Returns:
        (n,) integers numbered from 0 in the order the cells are first met; all 0 when no cut is complete.
    """
    x = np.asarray(positions, float)
    done = [c for c, ok in enumerate(complete) if ok]
    if not done:
        return np.zeros(len(x), dtype=int)
    signs = np.stack([((x - np.asarray(cut_frames[c][0], float)) @ np.asarray(cut_frames[c][2], float)) >= 0.0 for c in done], axis=1)
    _, first, inverse = np.unique(signs, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[np.asarray(inverse).reshape(-1)]


def pieces_report(positions, cut_frames, complete, expected_pieces, tenth=0.1):
    """The dice outcome's ``pieces_report``: the cells' particle counts, and how many are a piece (at least ``tenth`` of an ideal piece).

    ``expected_pieces``: the grid's count, as dice_outcome has it; the ideal piece is the particles over it.
    """
    cells = piece_cells(positions, cut_frames, complete)
    n = np.bincount(cells)
    n = n[n > 0]
    ideal = n.sum() / max(1, int(expected_pieces))
    ratio = np.sort(n / ideal)[::-1]
    real = ratio[ratio >= tenth]
    return {"pieces": int(len(n)), "pieces_over_tenth": int(len(real)), "mass_ratio_to_ideal": [round(float(r), 3) for r in ratio],
            "complete_cuts": int(sum(bool(c) for c in complete)), "method": "cells of the complete cuts' planes (dice_pieces_report.py)"}
