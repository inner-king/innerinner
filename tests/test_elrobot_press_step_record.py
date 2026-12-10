# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press's step record (scripts/elrobot/twoarm/tofu_record.py, press_step_record; research 3's conditions 2 to 4, design
5.30, as press_kp20_analysis/press_table.py and v2_accept.py read them): a hand-countable episode (every number worked out on paper), the
rules of which rows count (the two fingers, a positive impulse, the last row of a step gives its position), the cases the window cannot be
read, and the real episodes' golden values from research 3. The real episodes are outside the repo and the tests skip where they are absent.
"""

import json, os
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_record as tr  # noqa: E402

EPISODES = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_episodes'))
COLUMNS = list(tr.PRESS_CONTACT_COLUMNS)
LINKS = {"Gripper_Jaw_01_v1_1": 18, "Gripper_Jaw_02_v1_1": 17, "base_link": 0}


def _row(tick, step_in_tick, link, pos_m, impulse_normal, dt=0.01):
    """One contact row: the impulse_norm is the normal impulse's magnitude here (the runner's rows have it at least as large)."""
    px, py, pz = pos_m
    return [tick, step_in_tick, LINKS[link], px, py, pz, 0.0, 0.0, 1.0, impulse_normal, abs(impulse_normal), dt]


def _episode(stages, rows):
    return np.asarray(stages), np.asarray(rows, dtype=float).reshape(-1, len(COLUMNS))  # reshape: no rows is an (0, 9) array


# The hand-countable episode: 12 ticks, the press in P4 at ticks 4 and 5, so the window is steps 47 to 106 (60 steps). Steps (tick*12 +
# step_in_tick - 1): a contact at step 30 (before the window), the window's contacts at steps 50, 51 and 52 at 0.5 N each (|impulse| 0.005 Ns
# over 0.01 s), and three rows that must not count: a base_link contact at step 53 one metre away, a zero-impulse finger row at 54, and a
# finger contact at step 120 after the window's end.
STAGES = ["", "", "", "", "P4", "P4", "", "", "", "", "", ""]
ORIGIN = (0.0, 0.0, 0.0)
MOVED_MM = 0.05123456  # not a round number: a rounded jump or drift would not match it
MOVED = (MOVED_MM / 1000.0, 0.0, 0.0)  # along x from the origin
ROWS = [
    _row(2, 7, "Gripper_Jaw_01_v1_1", ORIGIN, 0.005),  # step 30
    _row(4, 3, "Gripper_Jaw_01_v1_1", ORIGIN, 0.005),  # step 50
    _row(4, 4, "Gripper_Jaw_02_v1_1", MOVED, 0.005),  # step 51
    _row(4, 5, "Gripper_Jaw_01_v1_1", MOVED, 0.005),  # step 52
    _row(4, 6, "base_link", (1.0, 0.0, 0.0), 0.005),  # step 53: not a finger
    _row(4, 7, "Gripper_Jaw_02_v1_1", (1.0, 0.0, 0.0), 0.0),  # step 54: zero impulse
    _row(10, 1, "Gripper_Jaw_01_v1_1", (0.5, 0.0, 0.0), 0.005),  # step 120: after the window
]


def _hand(stages=STAGES, rows=ROWS, columns=COLUMNS, links=LINKS, **kw):
    s, C = _episode(stages, rows)
    return tr.press_step_record(s, C, columns, links, **kw)


# --------------------------------------------------------------------------------------------------------------- the hand-countable case
def test_the_hand_countable_episode_gives_the_numbers_worked_out_on_paper():
    r = _hand()
    assert r["available"] is True and r["window_first_step"] == 47 and r["window_steps"] == 60
    assert r["first_contact_step"] == 30  # the first step with a force, before the window
    assert r["contact_steps_in_span"] == 4  # steps 30, 50, 51, 52: the span ends at the window's last step (106)
    assert r["hops_gt_0p02mm"] == 1  # the jumps are 0, 0.0512 and 0 mm; only the middle one is above 0.02
    assert r["hop_max_mm"] == pytest.approx(MOVED_MM, abs=1e-9)
    assert r["drift_planar_mm"] == pytest.approx(MOVED_MM, abs=1e-9)  # from step 30 (the origin) to step 52


def test_the_window_force_counts_only_the_window_and_matches_the_hand_count():
    fw = _hand()["force_window"]
    # 60 window steps: three at 0.5 N (steps 50 to 52) and fifty-seven at 0 (the rows at 53, 54 and 120 are not in the window's force)
    assert fw["mean"] == pytest.approx(1.5 / 60)
    assert fw["std"] == pytest.approx(math.sqrt(3 * 0.25 / 60 - (1.5 / 60) ** 2))
    assert fw["min"] == 0.0 and fw["max"] == pytest.approx(0.5)
    assert fw["in_range"] == pytest.approx(3 / 60)  # 0.5 is inside [0.2, 0.5]: the band includes its top
    assert fw["steps_gt_0p8"] == 0 and fw["steps_lt_0p05"] == 57


def test_the_numbers_are_not_rounded():
    r = _hand()
    assert r["force_window"]["std"] == pytest.approx(math.sqrt(3 * 0.25 / 60 - (1.5 / 60) ** 2), rel=1e-12)  # not to four places
    assert r["drift_planar_mm"] == pytest.approx(MOVED_MM, rel=1e-9)  # to four places it would be 0.0512
    assert r["definition"] == "v2_accept.py conditions 2-4 (design 5.30), steps s = 12 tick + step - 1"


def test_a_row_is_a_contact_only_with_a_positive_impulse_on_one_of_the_two_fingers():
    base = _hand()
    # a base_link contact one metre away and a zero-impulse finger row must not change the span, the hops, the drift or the window force
    rows = ROWS + [_row(4, 9, "base_link", (1.0, 0.0, 0.0), 0.005), _row(4, 10, "Gripper_Jaw_01_v1_1", (2.0, 0.0, 0.0), 0.0)]
    assert _hand(rows=rows) == base


def test_the_last_row_of_a_step_gives_its_position_in_row_order():
    rows = ROWS + [_row(4, 5, "Gripper_Jaw_02_v1_1", ORIGIN, 0.005)]  # a second finger row at step 52, after the first, at the origin
    r = _hand(rows=rows)
    assert r["hops_gt_0p02mm"] == 2  # the position of step 52 is the origin now: the jump 51 -> 52 is as large as 50 -> 51
    assert r["drift_planar_mm"] == pytest.approx(0.0, abs=1e-12)  # from the origin (30) back to the origin (52)
    assert r["hop_max_mm"] == pytest.approx(MOVED_MM, abs=1e-9)


def test_the_columns_are_read_by_name_whatever_their_order():
    order = list(reversed(COLUMNS))
    C = np.asarray(ROWS, dtype=float)[:, [COLUMNS.index(c) for c in order]]
    s, _ = _episode(STAGES, ROWS)
    assert tr.press_step_record(s, C, order, LINKS) == _hand()


# ------------------------------------------------------------------------------------------------ the cases the window cannot be read
def test_a_press_that_never_reached_p4_has_no_window_and_says_so():
    r = _hand(stages=["", "P1", "P2a", "P2b", "P3", "P3"])
    assert r["available"] is False and "no tick is in stage P4" in r["reason"]


def test_a_window_that_starts_before_the_record_is_unavailable():
    r = _hand(stages=["P4", "P4", "", "", "", "", "", "", "", "", "", ""])  # P4 at tick 0: the window would start at step -1
    assert r["available"] is False and "starts before the record" in r["reason"]


def test_a_window_that_runs_past_the_last_step_is_unavailable():
    r = _hand(stages=["", "", "", "", "P4", "P4"], rows=[])  # 72 steps: the window (47 to 106) does not fit
    assert r["available"] is False and "past the record's last step 71" in r["reason"]


def test_no_contact_at_all_gives_no_first_step_no_span_and_an_all_zero_window():
    r = _hand(rows=[])
    assert r["first_contact_step"] is None and r["contact_steps_in_span"] == 0
    assert r["hops_gt_0p02mm"] == 0 and r["hop_max_mm"] is None and r["drift_planar_mm"] is None
    fw = r["force_window"]
    assert fw["mean"] == 0.0 and fw["std"] == 0.0 and fw["in_range"] == 0.0 and fw["steps_lt_0p05"] == 60


def test_a_single_contact_step_has_no_jump_and_no_drift():
    r = _hand(rows=[_row(4, 3, "Gripper_Jaw_01_v1_1", ORIGIN, 0.005)])
    assert r["first_contact_step"] == 50 and r["contact_steps_in_span"] == 1
    assert r["hops_gt_0p02mm"] == 0 and r["hop_max_mm"] is None and r["drift_planar_mm"] == 0.0


def test_a_missing_column_or_a_missing_finger_is_refused():
    s, C = _episode(STAGES, ROWS)
    with pytest.raises(ValueError, match="lack"):
        tr.press_step_record(s, C[:, :-1], COLUMNS[:-1], LINKS)  # no dt_s
    with pytest.raises(ValueError, match="not in link_index"):
        tr.press_step_record(s, C, COLUMNS, {"base_link": 0})


def test_a_contact_row_outside_the_record_is_refused_not_dropped():
    with pytest.raises(ValueError, match="outside the record"):
        _hand(rows=[_row(99, 1, "Gripper_Jaw_01_v1_1", ORIGIN, 0.005)])


# --------------------------------------------------------------------------------- research 3's numbers on the real episodes (golden)
GOLDEN = [  # research 3's v2_accept.py output on these episodes (press_kp20_analysis): the window's std, hops and planar drift, and the counts
    ("T1_batch20/s3", {"std": 0.0024, "hops": 0, "drift": 0.0007}),
    ("T1_batch20/s7", {"std": 0.1316, "hops": 9, "drift": 1.1543, "lt005": 5}),
    ("T1_batch20/s15", {"std": 0.1067, "hops": 8, "drift": 0.9563}),
    ("T1_batch20/s1", {"std": 0.3381, "hops": 3, "drift": 0.2551, "gt08": 12, "lt005": 12}),
    ("T1_batch20/s13", {"std": 0.2836, "hops": 2, "drift": 0.2001, "gt08": 8, "lt005": 11}),
    ("T1_kp80_diag/s13", {"std": 0.0043, "hops": 0, "drift": 0.0015}),
    ("T1_kp80_diag/s7", {"std": 0.0033, "hops": 0, "drift": 0.0001}),
]


@pytest.mark.parametrize("episode, want", GOLDEN, ids=[e for e, _ in GOLDEN])
def test_the_real_episodes_give_research_3s_numbers(episode, want):
    folder = EPISODES / episode
    if not (folder / "episode.npz").exists():
        pytest.skip(f"{folder}/episode.npz is not on this machine")
    J = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    z = np.load(folder / "episode.npz")
    pc = J["press_contacts"]
    r = tr.press_step_record(z["press_stage"], z["press_contacts"], pc["columns"], pc["link_index"])
    fw = r["force_window"]
    assert round(fw["std"], 4) == want["std"]
    assert r["hops_gt_0p02mm"] == want["hops"]
    assert round(r["drift_planar_mm"], 4) == want["drift"]
    if "gt08" in want:
        assert fw["steps_gt_0p8"] == want["gt08"]
    if "lt005" in want:
        assert fw["steps_lt_0p05"] == want["lt005"]


# -------------------------------------------------------------- the boundaries of each rule (exact in binary, so each one is hit exactly)
def _forces(step_forces, dt=1.0, **kw):
    """A window episode whose finger rows give the given steps the given forces: each row's normal impulse is its force times dt."""
    rows = []
    for step, force in step_forces:
        tick, rem = divmod(step, 12)
        rows.append(_row(tick, rem + 1, "Gripper_Jaw_01_v1_1", ORIGIN, force * dt, dt=dt))
    return _hand(rows=rows, **kw)


def test_a_force_at_the_high_level_is_not_above_it_and_just_above_it_is():
    assert _forces([(50, 0.8)])["force_window"]["steps_gt_0p8"] == 0
    assert _forces([(50, 0.81)])["force_window"]["steps_gt_0p8"] == 1


def test_a_force_at_the_low_level_is_not_below_it_and_just_below_it_is():
    assert _forces([(50, 0.05)])["force_window"]["steps_lt_0p05"] == 59  # only the 59 empty window steps are below it
    assert _forces([(50, 0.0499)])["force_window"]["steps_lt_0p05"] == 60


def test_the_force_band_of_in_range_includes_both_its_edges():
    assert _forces([(50, 0.25)], f_lo_n=0.25, f_hi_n=0.5)["force_window"]["in_range"] == pytest.approx(1 / 60)  # the lower edge
    assert _forces([(50, 0.5)], f_lo_n=0.25, f_hi_n=0.5)["force_window"]["in_range"] == pytest.approx(1 / 60)  # the upper edge


def test_a_jump_equal_to_the_hop_limit_is_not_a_hop_and_one_just_above_it_is():
    exact = 2.0 ** -14 * 1000.0  # 0.06103515625 mm: a binary fraction, so the jump and the limit are the same number
    rows = [_row(4, 3, "Gripper_Jaw_01_v1_1", ORIGIN, 0.005), _row(4, 4, "Gripper_Jaw_01_v1_1", (2.0 ** -14, 0.0, 0.0), 0.005)]
    assert _hand(rows=rows, hop_mm=exact)["hops_gt_0p02mm"] == 0
    assert _hand(rows=rows, hop_mm=exact)["hop_max_mm"] == exact
    assert _hand(rows=rows, hop_mm=0.061)["hops_gt_0p02mm"] == 1


def test_a_contact_force_is_the_normal_impulse_over_dt_not_the_full_impulse():
    row = _row(4, 3, "Gripper_Jaw_01_v1_1", ORIGIN, 0.005)
    row[10] = 0.01  # impulse_norm_Ns: the full impulse is twice the normal part (the rest is tangential)
    assert _hand(rows=[row])["force_window"]["max"] == pytest.approx(0.5)  # |impulse_normal| / dt, not |impulse_norm| / dt


def test_a_negative_normal_impulse_counts_by_its_magnitude():
    row = _row(4, 3, "Gripper_Jaw_01_v1_1", ORIGIN, -0.005)  # the normal impulse is negative; its magnitude is the force, as per_step reads it
    r = _hand(rows=[row])
    assert r["first_contact_step"] == 50
    assert r["force_window"]["max"] == pytest.approx(0.5)


def test_a_window_that_ends_on_the_last_step_is_available_and_one_step_more_is_not():
    stages = ["", "", "", "", "P4", "P4"]  # 72 steps; the window starts at step 47
    assert _hand(stages=stages, rows=[], window_steps=25)["available"] is True  # ends at step 71, the record's last
    r = _hand(stages=stages, rows=[], window_steps=26)  # ends at step 72, one past it
    assert r["available"] is False and "past the record's last step 71" in r["reason"]
