# SPDX-License-Identifier: Apache-2.0
"""CPU stub tests for the knife's collider-level contacts (scripts/elrobot/twoarm/knife_contacts.py, coder 2, 2026-11-14; the code lead's (a2)
review). The PhysX contact-report callback is driven with fake headers and data, and the rows go through the knife's touch record and the bolster
record. The cases: a blade contact (no other_shape_touch), a bolster or handle contact (other_shape_touch True), a zero-impulse report (no touch),
a lost contact (skipped), a knife with no blade mesh (other_shape_touch None), a body id the log cannot name, a failing callback (named, not raised),
and a closed log (ignores its callbacks)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import knife_contacts as kc  # noqa: E402
import tofu_record as tr  # noqa: E402

KNIFE = {1: "/World/scene_0/knife/knife_wrist_link/blade", 2: "/World/scene_0/knife/knife_wrist_link/bolster",
         3: "/World/scene_0/knife/knife_wrist_link/handle"}
BOX_ID, BOX_PATH = 10, "/World/scene_0/tofu_box/base_link"
BOARD_ID, BOARD_PATH = 20, "/World/scene_0/board/base_link"
DT = 1.0 / 120.0
LOST = "lost"
SIZE = (0.0963, 0.0918, 0.030)


def _hdr(c0, c1, a0, a1, offset=0, count=1, typ=0):
    return SimpleNamespace(collider0=c0, collider1=c1, actor0=a0, actor1=a1, type=typ, contact_data_offset=offset, num_contact_data=count)


def _data(normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.2), position=(0.05, 0.0, 0.0)):
    return SimpleNamespace(normal=list(normal), impulse=list(impulse), position=list(position), separation=0.0)


def _per_step(rows, n):
    """The rows as a list over n physics steps (empty where a step has none)."""
    return [rows.get(s, []) for s in range(n)]


def _identity_knife():
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _tofu_at_x(x):
    return [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_a_blade_contact_with_the_box_is_a_touch_by_the_blade_and_not_a_bolster_touch():
    log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=BOX_ID)], [_data()], step=7)
    rows = log.rows({BOX_ID: BOX_PATH})
    assert rows[7][0]["body0"] == KNIFE[1] and rows[7][0]["body1"] == BOX_PATH and rows[7][0]["dt"] == pytest.approx(DT)
    touch = tr.knife_touch_record(_per_step(rows, 8))
    assert touch["first_step"] == 7 and touch["touch_bodies"] == [KNIFE[1]]
    bolster = tr.bolster_record(touch["first_step"], 12, _identity_knife(), _tofu_at_x(0.05), SIZE, 0.0, 0.02,
                                list(KNIFE.values()), touch["touch_bodies"])
    assert bolster["other_shape_touch"] is False and bolster["first_touch_tick"] == 0 and bolster["clearance_mm"] == pytest.approx(1.85, abs=1e-3)


def test_a_bolster_or_handle_contact_with_the_box_is_the_other_shape_touch():
    for collider in (2, 3):  # the bolster's and the handle's meshes
        log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
        log.on_events([_hdr(c0=100, c1=collider, a0=BOX_ID, a1=5)], [_data()], step=3)  # the knife on the second side this time
        touch = tr.knife_touch_record(_per_step(log.rows({BOX_ID: BOX_PATH}), 4))
        bolster = tr.bolster_record(touch["first_step"], 12, _identity_knife(), _tofu_at_x(0.05), SIZE, 0.0, 0.02,
                                    list(KNIFE.values()), touch["touch_bodies"])
        assert bolster["other_shape_touch"] is True and touch["touch_bodies"] == [KNIFE[collider]]


def test_a_zero_impulse_report_is_no_touch_and_a_lost_contact_is_skipped():
    log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
    log.on_events([_hdr(c0=2, c1=100, a0=5, a1=BOX_ID)], [_data(impulse=(0.0, 0.0, 0.0))], step=4)
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=BOX_ID, typ=LOST)], [_data()], step=5)
    touch = tr.knife_touch_record(_per_step(log.rows({BOX_ID: BOX_PATH}), 6))
    assert touch["first_step"] is None and touch["touch_bodies"] == []


def test_a_knife_with_no_blade_mesh_gives_none_for_the_other_shape_touch():
    no_blade = {2: KNIFE[2], 3: KNIFE[3]}
    log = kc.KnifeContactLog(no_blade, DT, lost_type=LOST)
    log.on_events([_hdr(c0=2, c1=100, a0=5, a1=BOX_ID)], [_data()], step=2)
    touch = tr.knife_touch_record(_per_step(log.rows({BOX_ID: BOX_PATH}), 3))
    bolster = tr.bolster_record(touch["first_step"], 12, _identity_knife(), _tofu_at_x(0.05), SIZE, 0.0, 0.02,
                                list(no_blade.values()), touch["touch_bodies"])
    assert bolster["other_shape_touch"] is None and bolster["blade_bodies"] == []


def test_a_body_id_the_log_cannot_name_is_no_tofu_touch():
    log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=999)], [_data()], step=1)  # actor 999 is not the box, the board or a piece
    rows = log.rows({BOX_ID: BOX_PATH, BOARD_ID: BOARD_PATH})
    assert rows[1][0]["body1"] == "999"
    assert tr.knife_touch_record(_per_step(rows, 2))["first_step"] is None


def test_a_failing_callback_is_named_and_does_not_raise_into_the_simulator():
    log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=BOX_ID, offset=0, count=3)], [_data()], step=9)  # the data has one row, the header names three
    assert log.errors["knife_contacts_callback"]["count"] == 1
    assert log.errors["knife_contacts_callback"]["first_error"].startswith("IndexError")
    log.note_error("knife_pose_callback", RuntimeError("no physx interface"))
    assert log.errors["knife_pose_callback"] == {"first_error": "RuntimeError: no physx interface", "count": 1}


def test_the_other_side_ids_are_listed_once_each_for_decoding_after_the_run():
    log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=BOX_ID), _hdr(c0=2, c1=100, a0=5, a1=BOARD_ID)], [_data(), _data()], step=3)
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=BOX_ID)], [_data()], step=4)
    assert log.other_actor_ids() == {BOX_ID, BOARD_ID}
    log.closed = True
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=77)], [_data()], step=5)
    assert log.other_actor_ids() == {BOX_ID, BOARD_ID}  # a closed log takes no more contacts


def test_a_closed_log_ignores_its_callbacks_after_the_episode():
    log = kc.KnifeContactLog(KNIFE, DT, lost_type=LOST)
    log.closed = True
    log.on_events([_hdr(c0=1, c1=100, a0=5, a1=BOX_ID)], [_data()], step=0)
    assert log.by_step == {} and log.rows({}) == {}
