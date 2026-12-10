# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the knife's blade samples and the R3b verdict (scripts/elrobot/twoarm/knife_blade.py, coder 2, 2026-11-14; C2, design
section 3, knife_not_down): the archive's blade samples run from the edge (z = 0) to the spine (z = 45 mm); a knife whose edge rests on the
board's top face is at zero; rising and turning about the spine change the lowest point as they should; and the 2.0 mm threshold is
inclusive over the window."""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import knife_blade as kb  # noqa: E402

ARCHIVE = TWOARM / "clearance_points.npz"
BOARD_TOP_Z = -0.06  # the runner's BOARD_TOP_Z


def _pose(translation, yaw_deg=0.0):
    """A 4x4 knife pose: a rotation about the spine (z) by yaw_deg, then the translation."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = translation
    return T


@pytest.fixture(scope="module")
def blade():
    return kb.load_blade_samples(ARCHIVE)


def test_the_archive_blade_samples_run_from_the_edge_to_the_spine(blade):
    assert blade.ndim == 2 and blade.shape[1] == 3 and blade.shape[0] > 1000
    assert abs(float(blade[:, 2].min())) < 1e-6  # the edge
    assert float(blade[:, 2].max()) == pytest.approx(0.045, abs=1e-3)  # the spine


def test_a_knife_whose_edge_rests_on_the_board_is_at_zero_millimetres(blade):
    assert kb.lowest_above_board_mm(blade, _pose([0.0, 0.18, BOARD_TOP_Z]), BOARD_TOP_Z) == pytest.approx(0.0, abs=1e-3)


def test_raising_the_knife_by_five_millimetres_raises_the_lowest_point_by_five(blade):
    low = kb.lowest_above_board_mm(blade, _pose([0.0, 0.18, BOARD_TOP_Z + 0.005]), BOARD_TOP_Z)
    assert low == pytest.approx(5.0, abs=1e-3)


def test_turning_about_the_spine_leaves_the_lowest_point_where_it_was(blade):
    flat = kb.lowest_above_board_mm(blade, _pose([0.0, 0.18, BOARD_TOP_Z + 0.002]), BOARD_TOP_Z)
    turned = kb.lowest_above_board_mm(blade, _pose([0.0, 0.18, BOARD_TOP_Z + 0.002], yaw_deg=37.0), BOARD_TOP_Z)
    assert turned == pytest.approx(flat, abs=1e-9)


def test_a_pose_that_is_not_4x4_is_refused(blade):
    with pytest.raises(ValueError):
        kb.lowest_above_board_mm(blade, np.eye(3), BOARD_TOP_Z)


def test_an_archive_without_blade_samples_is_refused(tmp_path):
    path = tmp_path / "no_blade.npz"
    np.savez(path, dense__knife_parts=np.array(["knife_bolster", "knife_handle"]),
             dense__knife_kframe=np.zeros((2, 3)))
    with pytest.raises(ValueError):
        kb.load_blade_samples(path)


def test_the_r3b_window_passes_when_its_lowest_point_reaches_two_millimetres():
    v = kb.knife_not_down([5.0, 3.0, 1.9, 4.0])
    assert v["reached"] and not v["knife_not_down"] and v["min_mm"] == pytest.approx(1.9) and v["ticks"] == 4


def test_the_threshold_is_inclusive_at_two_millimetres_and_a_higher_window_is_knife_not_down():
    assert not kb.knife_not_down([2.0])["knife_not_down"]
    high = kb.knife_not_down([5.0, 3.0, 2.1])
    assert high["knife_not_down"] and not high["reached"] and high["threshold_mm"] == 2.0


def test_an_empty_window_is_refused():
    with pytest.raises(ValueError):
        kb.knife_not_down([])
