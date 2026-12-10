# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""dice_box_obstacle's distances against hand-derived values (research 1, 2026-11-30; rule v9b's unit test): a box yawed by -0.184 rad
(the pedestal's yaw) and moved, points inside, near a face's middle, near an edge and near a corner. Run: python -m pytest -q this_file

A copy of the placement tools' test_dice_box_obstacle.py with only the import path changed (coordinator, 11-30)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cutting"))  # copied from the placement tools (11-30)
import dice_box_obstacle as DB  # noqa: E402

YAW = -0.18364014726046474
LO, HI = np.array([-0.05, -0.0107, -0.0853]), np.array([0.05, 0.0566, 0.0])


def _T():
    c, s = math.cos(YAW), math.sin(YAW)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = [-0.2759613, -0.1795745, 0.0853]
    return T


def _world(p_local):
    T = _T()
    return np.asarray(p_local, float) @ T[:3, :3].T + T[:3, 3]


BOX = DB.box_entry("pedestal_onearm", _T(), LO, HI)[3]


@pytest.mark.parametrize("p_local, want", [
    ([0.0, 0.02, -0.04], 0.0),                                   # inside
    ([0.05, 0.02, -0.04], 0.0),                                  # on a face
    ([0.05 + 0.013, 0.02, -0.04], 0.013),                         # 13 mm off the +x face's middle
    ([0.0, -0.0107 - 0.004, -0.04], 0.004),                      # 4 mm off the -y face
    ([0.0, 0.02, 0.007], 0.007),                                 # 7 mm above the top
    ([0.05 + 0.003, 0.0566 + 0.004, -0.04], 0.005),             # off the vertical edge: (3, 4) mm -> 5 mm
    ([-0.05 - 0.002, -0.0107 - 0.003, 0.006], math.sqrt(0.002 ** 2 + 0.003 ** 2 + 0.006 ** 2)),  # off a top corner: 7 mm
])
def test_box_distance_is_the_hand_derived_value(p_local, want):
    assert DB.box_distance(BOX, _world([p_local]))[0] == pytest.approx(want, abs=1e-12)


def test_the_footprint_distance_ignores_height():
    p = [0.05 + 0.003, 0.0566 + 0.004, 0.5]  # far above the box: the plane distance is the edge's 5 mm
    assert DB.box_distance_xy(BOX, _world([p]))[0] == pytest.approx(0.005, abs=1e-12)
    assert DB.box_distance(BOX, _world([p]))[0] == pytest.approx(math.sqrt(0.003 ** 2 + 0.004 ** 2 + 0.5 ** 2), abs=1e-12)


def test_the_aabb_holds_the_box_and_is_larger_when_yawed():
    name, lo, hi, box = DB.box_entry("pedestal_onearm", _T(), LO, HI)
    size = HI - LO
    ext = hi - lo
    assert np.all(ext[:2] > size[:2]) and ext[2] == pytest.approx(size[2])
    assert ext[0] == pytest.approx(abs(math.cos(YAW)) * size[0] + abs(math.sin(YAW)) * size[1])
    assert ext[1] == pytest.approx(abs(math.sin(YAW)) * size[0] + abs(math.cos(YAW)) * size[1])
    assert DB.box_z_range(box) == pytest.approx((0.0, 0.0853))
