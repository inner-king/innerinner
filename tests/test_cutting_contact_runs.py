# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the contact runs of the cut rule (cut_checks.ContactRuns, coder 2, 2026-11-13).

The monitor in rule.py reports each physics step's contact with the step counter; these tests pin the rule for which steps
belong to one contact: consecutive counter values continue a contact, a gap ends it, and two reports for one step add up.
"""

import numpy as np

from simfoundry.cutting import cut_checks


def test_consecutive_steps_are_one_contact():
    runs = cut_checks.ContactRuns()
    for step in range(5, 9):
        runs.record("pair", step, 20.0 + step, 0.0, None)
    assert list(runs.current) == ["pair"]
    assert runs.current["pair"]["last"] == 8
    assert [f for f, _, _ in runs.current["pair"]["steps"]] == [25.0, 26.0, 27.0, 28.0]


def test_a_missing_step_ends_the_contact():
    runs = cut_checks.ContactRuns()
    runs.record("pair", 1, 10.0, 0.0, None)
    runs.record("pair", 2, 11.0, 0.0, None)
    runs.record("pair", 4, 12.0, 0.0, None)  # step 3 had no report
    (key, steps), = runs.take_ended()
    assert key == "pair" and [f for f, _, _ in steps] == [10.0, 11.0]
    assert [f for f, _, _ in runs.current["pair"]["steps"]] == [12.0]


def test_two_reports_for_one_step_add_their_impulses():
    runs = cut_checks.ContactRuns()
    runs.record("pair", 3, 4.0, 0.002, "p")
    runs.record("pair", 3, 6.0, 0.001, "q")
    steps = runs.current["pair"]["steps"]
    assert len(steps) == 1 and steps[0][0] == 10.0 and steps[0][1] == 0.001 and steps[0][2] == "p"


def test_close_stale_ends_only_contacts_without_a_report_this_step():
    runs = cut_checks.ContactRuns()
    runs.record("a", 7, 1.0, 0.0, None)
    runs.record("b", 6, 1.0, 0.0, None)
    runs.close_stale(7)
    assert list(runs.current) == ["a"]
    assert [k for k, _ in runs.take_ended()] == ["b"]
    assert runs.take_ended() == []


def test_forget_drops_contacts_of_removed_objects():
    runs = cut_checks.ContactRuns()
    runs.record(("knife", "cut"), 1, 1.0, 0.0, None)
    runs.record(("knife", "other"), 1, 1.0, 0.0, None)
    runs.forget(lambda k: k[1] == "cut")
    assert list(runs.current) == [("knife", "other")]


def test_a_sustained_run_cuts_across_the_steps_it_was_split_into_in_time():
    # Forces from a contact that is on every step of a 240-step pose: one run, and the decision reads all of it
    runs = cut_checks.ContactRuns()
    dt = 1.0 / 120.0
    forces = [5.0, 12.0, 21.0, 22.0, 21.5, 19.0]
    for step, f in enumerate(forces, start=10):
        runs.record("pair", step, f, 0.0005, None)
    steps = [(f, s) for f, s, _ in runs.current["pair"]["steps"]]
    decision = cut_checks.cut_decision(steps, threshold_n=20.0, dt=dt, sustain_s=0.02)
    assert decision["cut"] and decision["step"] == 4
    assert np.isclose(steps[decision["step"]][0], 21.5)
