# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press's own stiffness and its flat-stretch second column (scripts/elrobot/twoarm/press_control.py, coder 2, 2026-11-14; the
code lead's C10, design 6 and 5.16–5.17). The least-squares slope is over the (depth, force) samples with 0 < F <= F_hi, with an intercept; the
flat slope is between the press's flat stretches (the command held after contact, then the P4 hold), each a mean of its last three ticks. The
numbers of crash check 3 are the reference: its eight kept samples give 6.4983 N/mm, and its flats give a slope of 6.96 N/mm from the per-tick
depths (the records' 6.99 uses the depths rounded to 0.0074 mm)."""

import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_control as pc  # noqa: E402

# crash check 3's kept samples (depth = -h, force), from tofu_crashchecks/_crashcheck_3/episode.json; the first is the one pre-contact tick with
# a force, the rest are the flat A stretch's and the P3 ticks
CHECK3_KEPT = [(-0.1977, 0.1995), (-0.1834, 0.2784), (-0.1834, 0.2886), (-0.1834, 0.289), (-0.1834, 0.2889), (-0.1834, 0.2898),
               (-0.1791, 0.3181), (-0.1768, 0.3385)]
CHECK3_EXCLUDED = [(-1.0, 0.0), (-0.2120, 0.0), (-0.1, 0.6)]  # no contact (F = 0), and a force above F_hi (0.5 N)

# crash check 3's press ticks 86–99: (stage, command height h [mm], press force [N]); the flats are P2b 88–92 (A, the last three: 90–92) and P4
# 95–99 (B, the last three: 97–99)
CHECK3_TICKS = [("P2b", 0.21203, 0.0), ("P2b", 0.19771, 0.199525), ("P2b", 0.18338, 0.278397), ("P2b", 0.18338, 0.288573),
                ("P2b", 0.18338, 0.288986), ("P2b", 0.18338, 0.288908), ("P2b", 0.18338, 0.28976), ("P3", 0.17907, 0.318071),
                ("P3", 0.17678, 0.338463), ("P4", 0.17595, 0.340463), ("P4", 0.17595, 0.342531), ("P4", 0.17595, 0.340977),
                ("P4", 0.17595, 0.340589), ("P4", 0.17595, 0.341245)]


def _press_run(ticks, before=86):
    """Full-length per-tick arrays: the window's ticks after `before` idle ticks (stage P1, no height, no press force of note)."""
    stages = ["P1"] * before + [s for s, _, _ in ticks]
    h = [float("nan")] * before + [hh for _, hh, _ in ticks]
    f = [0.0] * before + [ff for _, _, ff in ticks]
    return stages, h, f


def test_a_straight_line_of_stiffness_6_5_is_recovered_exactly_and_the_excluded_samples_do_not_move_it():
    line = [(f / 6.5, f) for f in (0.2, 0.25, 0.3, 0.35, 0.4)]
    assert pc.stiffness_ls_N_per_mm(line, pc.F_HI_N) == pytest.approx(6.5, rel=1e-12)
    junk = [(-0.5, 0.0), (0.1, 0.6), (0.2, -0.1)]  # no contact, above F_hi, and a negative force: none of these is fitted
    assert pc.stiffness_ls_N_per_mm(line + junk, pc.F_HI_N) == pytest.approx(6.5, rel=1e-12)


def test_an_intercept_does_not_change_the_slope_of_a_straight_line():
    line = [(d, 6.5 * d + 0.05) for d in (0.02, 0.03, 0.04, 0.05, 0.06)]
    assert pc.stiffness_ls_N_per_mm(line, pc.F_HI_N) == pytest.approx(6.5, rel=1e-12)


def test_the_crashcheck3_kept_samples_give_6_4983_and_its_excluded_samples_do_not_change_it():
    assert pc.stiffness_ls_N_per_mm(CHECK3_KEPT, pc.F_HI_N) == pytest.approx(6.4983, abs=1e-4)
    assert pc.stiffness_ls_N_per_mm(CHECK3_KEPT + CHECK3_EXCLUDED, pc.F_HI_N) == pytest.approx(6.4983, abs=1e-4)
    assert len(pc._ls_samples(CHECK3_KEPT + CHECK3_EXCLUDED, pc.F_HI_N)) == 8


def test_fewer_than_two_pairs_or_one_depth_give_no_slope():
    assert pc.stiffness_ls_N_per_mm([], pc.F_HI_N) is None
    assert pc.stiffness_ls_N_per_mm([(0.1, 0.3)], pc.F_HI_N) is None
    assert pc.stiffness_ls_N_per_mm([(0.1, 0.3), (0.1, 0.4)], pc.F_HI_N) is None  # two forces at one depth: no slope


def test_the_crashcheck3_flats_give_a_slope_of_6_96_from_their_last_three_ticks():
    stages, h, f = _press_run(CHECK3_TICKS)
    rec = pc.flat_slope_record(stages, h, f, pc.F_LO_N)
    assert rec["reason"] is None
    assert rec["flat_A"]["ticks"] == [90, 91, 92] and rec["flat_B"]["ticks"] == [97, 98, 99]
    assert rec["flat_A"]["force_N"] == pytest.approx(0.289218, abs=1e-5)
    assert rec["flat_B"]["force_N"] == pytest.approx(0.340937, abs=1e-5)
    assert rec["flat_A"]["depth_mm"] == pytest.approx(-0.18338, abs=1e-6)  # depth = -h, the samples' convention
    assert rec["depth_difference_mm"] == pytest.approx(0.00743, abs=1e-5)
    assert rec["slope_N_mm"] == pytest.approx(6.96, abs=0.02)


def test_two_flats_closer_than_3_micrometres_give_no_slope_and_say_why():
    ticks = [("P2b", 0.2, 0.25), ("P2b", 0.2, 0.26), ("P2b", 0.2, 0.26), ("P2b", 0.2, 0.26), ("P4", 0.2000015, 0.4), ("P4", 0.2000015, 0.4),
             ("P4", 0.2000015, 0.4)]
    rec = pc.flat_slope_record(*_press_run(ticks, before=0), pc.F_LO_N)
    assert rec["slope_N_mm"] is None and "below 3 um" in rec["reason"]
    assert rec["depth_difference_mm"] == pytest.approx(-0.0000015)


def test_a_press_without_a_p4_hold_has_no_flat_b_and_says_so():
    rec = pc.flat_slope_record(*_press_run(CHECK3_TICKS[:7], before=0), pc.F_LO_N)
    assert rec["slope_N_mm"] is None and "no flat B" in rec["reason"]


def test_a_command_that_keeps_moving_after_contact_has_no_flat_a():
    ticks = [("P2b", 0.20, 0.25), ("P2b", 0.19, 0.27), ("P2b", 0.18, 0.29), ("P4", 0.17, 0.4), ("P4", 0.17, 0.4), ("P4", 0.17, 0.4)]
    rec = pc.flat_slope_record(*_press_run(ticks, before=0), pc.F_LO_N)
    assert rec["slope_N_mm"] is None and "fewer than 3" in rec["reason"]


def test_no_contact_means_no_flat_a():
    ticks = [("P2b", 0.2, 0.0), ("P2b", 0.19, 0.1), ("P4", 0.17, 0.4), ("P4", 0.17, 0.4), ("P4", 0.17, 0.4)]
    rec = pc.flat_slope_record(*_press_run(ticks, before=0), pc.F_LO_N)
    assert rec["slope_N_mm"] is None and "no P2b tick with a force at F_lo or more" in rec["reason"]


def test_mismatched_per_tick_arrays_are_refused():
    with pytest.raises(ValueError):
        pc.flat_slope_record(["P2b"], [0.2, 0.2], [0.3], pc.F_LO_N)
