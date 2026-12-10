# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the contacts of one physics step (scripts/elrobot/twoarm/press_contact.py, coder 2, 2026-11-14; the code lead's diagnosis of the
first crash check). A box report with zero impulse is not a contact, however close its pair is; a positive impulse is one. Only the positive
reports feed the press flag, the force, the normals, the points and the other-link touch, while every box report is a row of the contact
record. Reports that are not between a left link and the box are ignored."""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_checks  # noqa: E402
import press_contact as pc  # noqa: E402

DT = 1.0 / 120.0
JAWS = ("Gripper_Jaw_01_v1_1", "Gripper_Jaw_02_v1_1")
OTHER_LINK = "Gripper_Base_test_link"  # a left link that is not a jaw: the test names it, the runner's names are not needed here
BOX = "tofu_box/base_link"
TABLE = "table/top"


def _report(link=JAWS[0], box=True, normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), dt=DT, position=(0.0, 0.0, -0.03), swap=False):
    """One report between a left link and the box (or the table, when box is False); swap puts the other body first."""
    left_body, other = f"left_arm/{link}", (BOX if box else TABLE)
    body0, body1 = (other, left_body) if swap else (left_body, other)
    return {"link": link, "body0": body0, "body1": body1, "normal": list(normal), "impulse": list(impulse), "dt": dt,
            "position": list(position)}


def test_the_columns_are_the_twelve_the_record_names_in_order():
    assert pc.ROW_COLUMNS == ("tick", "step_in_tick", "link_index", "px", "py", "pz", "nx", "ny", "nz", "impulse_normal_Ns",
                              "impulse_norm_Ns", "dt_s")


def test_no_report_is_no_contact():
    c = pc.step_contacts([], JAWS)
    assert c == {"report_seen": False, "unloaded": 0, "contact": False, "force": 0.0, "force_1b": 0.0, "normals": [], "points": [],
                 "links": [], "forces": [], "other": False}


def test_a_zero_impulse_box_report_on_a_jaw_is_not_a_contact():
    """The first run's stop: a jaw pair inside the contact offset, reported with zero impulse, 1.9 mm above the top face."""
    c = pc.step_contacts([_report(impulse=(0.0, 0.0, 0.0))], JAWS)
    assert c["report_seen"] is True and c["unloaded"] == 1
    assert c["contact"] is False and c["force"] == 0.0 and c["force_1b"] == 0.0
    assert c["normals"] == [] and c["points"] == [] and c["other"] is False


def test_a_zero_impulse_box_report_on_another_link_is_not_a_touch():
    c = pc.step_contacts([_report(link=OTHER_LINK, impulse=(0.0, 0.0, 0.0))], JAWS)
    assert c["report_seen"] is True and c["other"] is False and c["contact"] is False


def test_a_positive_impulse_on_a_jaw_is_a_contact_with_its_force_normal_and_point():
    n = (0.0, 0.6, 0.8)
    J = (0.0, 0.3, 0.4)  # |J| = 0.5 N·s and n . J = 0.5
    c = pc.step_contacts([_report(normal=n, impulse=J, position=(0.001, 0.002, -0.0299))], JAWS)
    assert c["contact"] is True and c["unloaded"] == 0
    assert c["force"] == pytest.approx(0.5 / DT)
    assert c["force_1b"] == pytest.approx(0.5 / DT)
    assert c["normals"] == [list(n)] and c["points"] == [[0.001, 0.002, -0.0299]]


def test_any_positive_impulse_is_a_contact_however_small():
    """The rule is 'positive', with no floor: a tiny impulse is a contact, and its force shows how small it is."""
    c = pc.step_contacts([_report(impulse=(0.0, 0.0, 1e-12))], JAWS)
    assert c["contact"] is True and c["force"] == pytest.approx(1e-12 / DT)


def test_the_force_is_the_normal_force_over_the_loaded_jaw_reports():
    reports = [_report(normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.2)),
               _report(link=JAWS[1], normal=(0.6, 0.0, 0.8), impulse=(0.1, 0.0, 0.3)),
               _report(impulse=(0.0, 0.0, 0.0))]
    c = pc.step_contacts(reports, JAWS)
    expected = press_checks.normal_force_N([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]], [[0.0, 0.0, 0.2], [0.1, 0.0, 0.3]], DT)
    assert c["force"] == pytest.approx(expected)
    assert c["unloaded"] == 1 and c["contact"] is True and len(c["normals"]) == 2


def test_an_unloaded_report_adds_no_normal_or_point():
    c = pc.step_contacts([_report(impulse=(0.0, 0.0, 0.2)),
                          _report(position=(0.5, 0.5, 0.5), impulse=(0.0, 0.0, 0.0))], JAWS)
    assert c["normals"] == [[0.0, 0.0, 1.0]]
    assert c["points"] == [[0.0, 0.0, -0.03]]  # the zero-impulse report's point (0.5, 0.5, 0.5) is not listed


def test_a_positive_impulse_on_another_link_is_the_other_link_touch_and_not_a_jaw_contact():
    c = pc.step_contacts([_report(link=OTHER_LINK, impulse=(0.0, 0.0, 0.1))], JAWS)
    assert c["other"] is True and c["contact"] is False and c["force"] == 0.0 and c["normals"] == []


def test_a_tangential_only_positive_impulse_is_a_contact_with_no_normal_force():
    """The corner of the rule: the impulse lies in the contact plane, so its normal component is zero. The flag follows the impulse, the force
    (the normal component) is zero, and the 1b measure counts the whole impulse."""
    c = pc.step_contacts([_report(normal=(0.0, 0.0, 1.0), impulse=(0.2, 0.0, 0.0))], JAWS)
    assert c["contact"] is True and c["force"] == pytest.approx(0.0, abs=1e-12) and c["force_1b"] == pytest.approx(0.2 / DT)


def test_reports_that_are_not_between_a_left_link_and_the_box_are_ignored():
    table_only = [_report(box=False, impulse=(0.0, 0.0, 0.5))]
    c = pc.step_contacts(table_only, JAWS)
    assert c["report_seen"] is False and c["contact"] is False and c["other"] is False and c["force"] == 0.0
    assert pc.report_rows(table_only, {JAWS[0]: 0}, 0, 0) == []
    assert pc.counterparts(table_only) == set()


def test_a_mixed_step_counts_only_the_positive_box_reports():
    reports = [_report(impulse=(0.0, 0.0, 0.0)),            # a jaw, zero impulse: unloaded
               _report(impulse=(0.0, 0.0, 0.2)),            # a jaw, positive: the contact
               _report(link=OTHER_LINK, impulse=(0.0, 0.0, 0.1)),  # another link, positive: the other-link touch
               _report(link=OTHER_LINK, impulse=(0.0, 0.0, 0.0)),  # another link, zero: nothing
               _report(box=False, impulse=(0.0, 0.0, 0.9))]        # the table: ignored
    c = pc.step_contacts(reports, JAWS)
    assert c["report_seen"] is True and c["unloaded"] == 2
    assert c["contact"] is True and c["other"] is True
    assert c["force"] == pytest.approx(0.2 / DT) and len(c["normals"]) == 1


def test_the_box_may_be_on_either_side_of_the_pair():
    c = pc.step_contacts([_report(impulse=(0.0, 0.0, 0.2), swap=True)], JAWS)
    assert c["contact"] is True
    assert pc.counterparts([_report(swap=True), _report()]) == {BOX}


def test_report_rows_keep_zero_impulse_rows_with_the_signed_normal_impulse():
    link_index = {JAWS[0]: 3, OTHER_LINK: 9}
    reports = [_report(link=JAWS[0], normal=(0.0, 0.0, -1.0), impulse=(0.0, 0.0, 0.2), position=(0.01, 0.02, -0.03)),
               _report(link=OTHER_LINK, impulse=(0.0, 0.0, 0.0), position=(0.1, 0.2, 0.3)),  # zero impulse: still a row
               _report(box=False, impulse=(0.0, 0.0, 0.5))]
    rows = pc.report_rows(reports, link_index, tick=7, step_in_tick=4)
    assert len(rows) == 2  # the table's report is not a row
    assert rows[0] == pytest.approx([7, 4, 3, 0.01, 0.02, -0.03, 0.0, 0.0, -1.0, -0.2, 0.2, DT])  # n . J is signed: -1 * 0.2
    assert rows[1] == pytest.approx([7, 4, 9, 0.1, 0.2, 0.3, 0.0, 0.0, 1.0, 0.0, 0.0, DT])
    assert all(len(row) == len(pc.ROW_COLUMNS) for row in rows)


def test_the_counterparts_are_the_box_side_names_over_the_box_reports():
    reports = [_report(), _report(link=OTHER_LINK, swap=True), _report(box=False)]
    assert pc.counterparts(reports) == {BOX}


def test_the_contact_array_keeps_rows_up_to_the_cap_and_says_so():
    rows = [[float(t), 0.0, 0.0] + [0.0] * 9 for t in range(5)]
    arr, info = pc.contact_array(rows, cap=3)
    assert arr.shape == (3, 12) and arr.dtype == np.float32
    assert info == {"columns": list(pc.ROW_COLUMNS), "rows": 5, "kept": 3, "cap": 3, "truncated": True}
    assert arr[:, 0].tolist() == [0.0, 1.0, 2.0]  # the first rows are the ones kept
    arr, info = pc.contact_array(rows, cap=5)
    assert arr.shape == (5, 12) and info["truncated"] is False and info["kept"] == 5


def test_an_episode_with_no_box_report_has_an_empty_array_and_no_truncation():
    arr, info = pc.contact_array([], cap=pc.ROW_CAP)
    assert arr.shape == (0, 12) and arr.dtype == np.float32
    assert info["rows"] == 0 and info["kept"] == 0 and info["truncated"] is False and info["cap"] == 20000


def test_a_loaded_jaw_contact_carries_its_link_and_its_normal_force_aligned_with_its_point():
    """The per-contact link names and normal forces are listed beside the normals and points (the gate's contact-point table reads them)."""
    n = (0.0, 0.6, 0.8)
    J = (0.0, 0.3, 0.4)  # n . J = 0.5 N·s
    c = pc.step_contacts([_report(normal=n, impulse=J, position=(0.001, 0.002, -0.0299))], JAWS)
    assert c["links"] == [JAWS[0]]
    assert c["forces"] == pytest.approx([0.5 / DT])
    assert len(c["normals"]) == len(c["points"]) == len(c["links"]) == len(c["forces"]) == 1
