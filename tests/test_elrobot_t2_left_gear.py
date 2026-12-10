# SPDX-License-Identifier: Apache-2.0
"""The left jaws' gear of a T2 plan (scripts/elrobot/twoarm/t2_layout.left_gear_of_rows): the one value of column 7 on every tick of the pinned
plan (corner 64, top), refused when the rows disagree, with the row named. On CPU: the plan file is read; a missing plan skips the real checks.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_layout as L  # noqa: E402


def _plan():
    try:
        return L.load_plan_rows(64, "top")
    except (OSError, FileNotFoundError) as exc:  # the pinned plan file is not on this machine
        pytest.skip(f"the pinned plan is not on this machine: {exc}")


def test_the_real_plan_has_one_left_gear_on_every_tick_and_it_is_column_seven():
    rows, names = _plan()
    gear = L.left_gear_of_rows(rows)
    assert gear == float(rows[0, L.LEFT_GEAR_COLUMN])
    assert np.all(rows[:, L.LEFT_GEAR_COLUMN] == gear)  # exact, on all the ticks, not only up to rounding
    assert len(names) == rows.shape[0]


def test_one_row_with_another_left_gear_is_refused_and_the_tick_is_named():
    rows, _names = _plan()
    bad = rows.copy()
    bad[37, L.LEFT_GEAR_COLUMN] = bad[37, L.LEFT_GEAR_COLUMN] + 1e-6
    with pytest.raises(ValueError, match="tick 37"):
        L.left_gear_of_rows(bad)


def test_a_non_finite_left_gear_is_refused_and_named():
    rows = np.tile(np.arange(16, dtype=float), (4, 1))
    rows[2, L.LEFT_GEAR_COLUMN] = np.nan
    with pytest.raises(ValueError, match=r"\[2\]"):
        L.left_gear_of_rows(rows)


def test_the_rows_must_be_a_table_of_sixteen_entries():
    with pytest.raises(ValueError, match="must be"):
        L.left_gear_of_rows(np.zeros((3, 15)))
    with pytest.raises(ValueError, match="must be"):
        L.left_gear_of_rows(np.zeros((0, 16)))


def test_a_constant_fake_plan_gives_its_gear_and_the_column_is_the_left_gear_column():
    rows = np.zeros((5, 16))
    rows[:, L.LEFT_GEAR_COLUMN] = 0.7
    rows[:, 15] = 9.0  # the right gear is not the left one
    assert L.left_gear_of_rows(rows) == 0.7
    assert L.LEFT_GEAR_COLUMN == 7
