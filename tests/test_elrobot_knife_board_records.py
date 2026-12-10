# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the knife's and the board's contact records (scripts/elrobot/twoarm/tofu_record.py, coder 2, 2026-11-14; the code lead's (a2)):
the board's normal force split into the knife's and the tofu's shares, the board's reaction over the active ticks, the knife's first push on the
tofu and the knife bodies it names, the knife's drift from its mount in millimetres and degrees, and the bolster record at the first touch."""

import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_record as tr  # noqa: E402

RAW = namedtuple("RawBodyData", ["time", "dt", "body0", "body1", "position", "normal", "impulse"])
BOARD = "/World/scene_0/board/base_link"
KNIFE = "/World/scene_0/knife/base_link"
BLADE = "/World/scene_0/knife/blade"
TOFU = "/World/scene_0/tofu_box/base_link"
PIECE = "/World/scene_0/half_tofu_box_0/base_link"
TABLE = "/World/scene_0/table/base_link"
DT = 1.0 / 120.0
SIZE = (0.0963, 0.0918, 0.030)  # the tofu box's full extents (m): x is the 96.3 mm side


def _rep(body0, body1, normal, impulse):
    """One contact report as the record keeps it (tr.contact_dicts of one raw row)."""
    return tr.contact_dicts([RAW(0.0, DT, body0, body1, [0.0, 0.0, 0.0], list(normal), list(impulse))])[0]


def _pose(pos, rot_vec):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(rot_vec).as_matrix()
    T[:3, 3] = pos
    return T


def _knife_identity():
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # position, then quaternion (xyzw)


def _tofu_at(x):
    return np.array([x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def test_the_contact_dicts_keep_the_fields_as_plain_numbers_and_strings():
    d = _rep(BOARD, KNIFE, (0, 0, 1), (0.0, 0.0, 0.5))
    assert d["body0"] == BOARD and d["body1"] == KNIFE and d["dt"] == pytest.approx(DT)
    assert d["normal"] == [0.0, 0.0, 1.0] and d["impulse"] == [0.0, 0.0, 0.5]


def test_the_board_force_is_split_into_the_knife_and_tofu_shares_and_other_contacts_count_in_the_total_only():
    steps = [[_rep(BOARD, KNIFE, (0, 0, 1), (0, 0, 0.5)), _rep(BOARD, PIECE, (0, 0, 1), (0, 0, 0.25)),
              _rep(BOARD, TABLE, (0, 0, 1), (0, 0, 0.1))],
             [_rep(KNIFE, BOARD, (0, 0, 1), (0, 0, 0.5))],  # the board as body1 counts the same
             []]
    f = tr.board_forces_by_step(steps)
    assert f[0] == pytest.approx([(0.5 + 0.25 + 0.1) / DT, 0.5 / DT, 0.25 / DT])
    assert f[1] == pytest.approx([0.5 / DT, 0.5 / DT, 0.0])
    assert f[2] == pytest.approx([0.0, 0.0, 0.0])


def test_the_board_reaction_covers_only_the_active_ticks_and_takes_the_mean_and_the_maximum_of_each_tick():
    steps_per_tick = 4
    forces = np.zeros((3 * steps_per_tick, 3))
    forces[0:4, 0] = [1.0, 2.0, 3.0, 4.0]  # tick 0 (not active)
    forces[4:8, 0] = [5.0, 5.0, 5.0, 5.0]  # tick 1
    forces[8:12, 0] = [9.0, 0.0, 0.0, 0.0]  # tick 2
    per_step, per_tick = tr.board_reaction_record(forces, steps_per_tick, [False, True, True])
    assert np.all(np.isnan(per_step[0])) and np.all(np.isnan(per_tick[0]))
    assert per_tick[1] == pytest.approx([5.0, 5.0]) and per_tick[2] == pytest.approx([2.25, 9.0])
    assert per_step[2, :, 0] == pytest.approx([9.0, 0.0, 0.0, 0.0])


def test_the_board_reaction_leaves_a_missing_step_nan_and_keeps_the_rest_of_the_tick():
    forces = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])  # two steps where a tick has four
    per_step, per_tick = tr.board_reaction_record(forces, 4, [True])
    assert per_step[0, :2, 0] == pytest.approx([1.0, 3.0]) and np.all(np.isnan(per_step[0, 2:]))
    assert per_tick[0] == pytest.approx([2.0, 3.0])


def test_the_first_push_of_a_knife_body_on_the_tofu_is_the_first_positive_impulse_and_it_names_the_knife_bodies():
    steps = [[_rep(KNIFE, PIECE, (0, 0, 1), (0, 0, 0.0))],  # a zero impulse is no push
             [_rep(BLADE, TOFU, (0, 0, 1), (0, 0, 0.2))],  # the blade pushes the box
             [_rep(BOARD, KNIFE, (0, 0, 1), (0, 0, 0.3))]]  # the knife on the board is not a push on the tofu
    rec = tr.knife_touch_record(steps)
    assert rec["first_step"] == 1
    assert rec["touch_bodies"] == [BLADE] and set(rec["knife_bodies"]) == {BLADE, KNIFE}


def test_no_knife_push_on_the_tofu_gives_no_first_step():
    rec = tr.knife_touch_record([[_rep(KNIFE, TOFU, (0, 0, 1), (0, 0, 0.0))], []])
    assert rec["first_step"] is None and rec["touch_bodies"] == []


def test_the_knife_on_its_mount_has_no_drift_and_a_shifted_or_turned_knife_shows_in_millimetres_and_degrees():
    mount = _pose([0.01, 0.0, -0.02], [0.1, 0.0, 0.0])
    grip = [_pose([0.1, 0.2, 0.3], [0.0, 0.2, 0.0])] * 3
    knife0 = grip[0] @ mount  # exactly at the mount: no drift
    knife1 = grip[1] @ mount @ _pose([0.0003, 0.0, 0.0], [0.0, 0.0, 0.0])  # 0.3 mm off along the knife's own x
    knife2 = grip[2] @ mount @ _pose([0.0, 0.0, 0.0], [0.0, 0.0, np.radians(0.4)])  # 0.4 degrees about its own z
    rec = tr.knife_mount_drift_record([knife0, knife1, knife2], grip, mount, [5, 5, 6], ["P2b", "R3b", "R4"])
    assert rec["max_mm"] == pytest.approx(0.3, abs=1e-3) and rec["step"] == 1 and rec["tick"] == 5 and rec["phase"] == "R3b"
    assert rec["max_deg"] == pytest.approx(0.4, abs=1e-3) and rec["deg_step"] == 2 and rec["deg_tick"] == 6 and rec["deg_phase"] == "R4"
    assert rec["steps"] == 3


def test_a_drift_record_without_any_known_step_is_null_and_skips_the_unknown_ones():
    rec = tr.knife_mount_drift_record([None], [None], np.eye(4), [0], ["P2b"])
    assert rec["max_mm"] is None and rec["max_deg"] is None and rec["step"] is None and rec["steps"] == 0
    mount = np.eye(4)
    rec = tr.knife_mount_drift_record([None, mount], [None, mount], mount, [0, 0], ["P2b", "P2b"])
    assert rec["steps"] == 1 and rec["max_mm"] == pytest.approx(0.0, abs=1e-9)


def test_a_touch_by_the_blade_alone_is_no_bolster_touch_and_no_touch_is_clean():
    rec = tr.bolster_record(None, 12, None, None, SIZE, 0.0, 0.02, [BLADE, KNIFE], [])
    assert rec["other_shape_touch"] is False and rec["clearance_mm"] is None and rec["first_touch_tick"] is None
    rec = tr.bolster_record(14, 12, _knife_identity(), _tofu_at(0.05), SIZE, 0.0, 0.02, [BLADE, KNIFE], [BLADE])
    assert rec["other_shape_touch"] is False and rec["first_touch_step"] == 14 and rec["first_touch_tick"] == 1


def test_a_non_blade_knife_body_on_the_tofu_is_the_other_shape_touch_and_none_when_the_blade_is_no_separate_body():
    rec = tr.bolster_record(14, 12, _knife_identity(), _tofu_at(0.05), SIZE, 0.0, 0.02, [BLADE, KNIFE], [KNIFE])
    assert rec["other_shape_touch"] is True
    rec = tr.bolster_record(14, 12, _knife_identity(), _tofu_at(0.05), SIZE, 0.0, 0.02, [KNIFE], [KNIFE])
    assert rec["other_shape_touch"] is None  # no blade body: the contact names cannot tell the blade from the rest


def test_the_clearance_and_the_axis_offset_at_the_first_touch_come_from_the_tofu_and_knife_poses():
    rec = tr.bolster_record(14, 12, _knife_identity(), _tofu_at(0.05), SIZE, 0.0, 0.02, [BLADE, KNIFE], [BLADE])
    assert rec["clearance_mm"] == pytest.approx(1.85, abs=1e-3)  # the near corner at knife x 0.00185 m, the bolster face at x 0
    assert rec["axis_offset_mm"] == pytest.approx(30.0, abs=1e-3)  # the centre at knife x 0.05 m, the cut point at 0.02 m
    rec = tr.bolster_record(14, 12, _knife_identity(), [np.nan] * 7, SIZE, 0.0, 0.02, [BLADE], [BLADE])
    assert rec["clearance_mm"] is None and rec["axis_offset_mm"] is None and rec["first_touch_tick"] == 1
