# SPDX-License-Identifier: Apache-2.0
"""The press-plan locals the T2 copy's outside lines read (scripts/elrobot/twoarm/t2_episode_loop.press_locals_from_plan): hold0 (the first row of
the S0 phase, 16 entries, split as the copy splits it), and clean, exe, dart as the plan's per-phase dicts with the shapes the outside lines use. On
CPU with the pinned plan (corner 64, top, no press); a fake plan checks the shapes without the file.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_episode_loop as EL  # noqa: E402


def _real_plan():
    import elrobot_kin as ek
    import t2_knife_path as K
    try:
        return EL.v1_plan(ek.Robot(), K.load_t_knife())
    except (OSError, FileNotFoundError) as exc:
        pytest.skip(f"the pinned plan or the knife frame is not on this machine: {exc}")


def test_the_real_plan_gives_hold0_as_its_first_s0_row_with_sixteen_entries():
    phases, rows = _real_plan()
    hold0, clean, exe, dart = EL.press_locals_from_plan(phases, rows)
    names = [name for _c, name, _n in phases]
    assert names[0] == "S0"
    assert hold0.shape == (16,)
    assert np.array_equal(hold0, rows[0][0][0])
    assert np.array_equal(hold0[:7], rows[0][0][0][:7]) and hold0[7] == rows[0][0][0][7] and hold0[15] == rows[0][0][0][15]


def test_the_real_plan_gives_clean_exe_dart_per_phase_with_the_plan_s_shapes_and_zero_darts():
    phases, rows = _real_plan()
    hold0, clean, exe, dart = EL.press_locals_from_plan(phases, rows)
    assert set(clean) == set(exe) == set(dart) == {code for code, _n, _c in ((c, nm, n) for c, nm, n in phases)}
    for code, name, n in phases:
        assert clean[code].shape == exe[code].shape == dart[code].shape == (n, 16), name
        assert np.array_equal(clean[code], exe[code])  # clean = exec in the plan
        assert not np.any(dart[code])  # a press-free plan has no dart offset


def test_a_fake_plan_gives_the_same_locals_by_its_phase_codes():
    phases = ((0, "S0", 2), (1, "R1", 3))
    rows = {0: (np.arange(32, dtype=float).reshape(2, 16), np.arange(32, dtype=float).reshape(2, 16) + 1, np.zeros((2, 16))),
            1: (np.ones((3, 16)), np.ones((3, 16)) * 2, np.zeros((3, 16)))}
    hold0, clean, exe, dart = EL.press_locals_from_plan(phases, rows)
    assert np.array_equal(hold0, np.arange(16, dtype=float))  # the first row of S0
    assert clean[1].shape == (3, 16) and np.all(exe[1] == 2) and np.all(clean[0] == np.arange(32).reshape(2, 16))
    assert dart[0].shape == (2, 16) and not dart[0].any()


def test_a_plan_without_an_s0_phase_is_refused():
    with pytest.raises(ValueError, match="S0"):
        EL.press_locals_from_plan(((0, "R1", 2),), {0: (np.zeros((2, 16)),) * 3})
