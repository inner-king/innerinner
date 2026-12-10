# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the press's tick guard (scripts/elrobot/twoarm/press_control.py guard_ticks, coder 2, 2026-11-14; the code lead's request for
the run without PRESS_TICKS_CAP). The guard is the controller's own longest press plus two ticks, so the controller ends first. The environment's
PRESS_TICKS_CAP replaces it only when it is set: an empty value is no override, as the runner has always read it. The runner's closure calls
this function, so the guard a run uses is the one these tests check."""

import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_control as pcn  # noqa: E402


def test_the_guard_is_the_controllers_longest_press_plus_two_ticks():
    plan = pcn.PressPlan.first_episode()
    for hover in (0.5, 1.0, 1.5):
        assert pcn.guard_ticks(plan, hover) == pcn.max_press_ticks(plan, hover) + 2


def test_the_guard_is_above_the_controllers_own_longest_press():
    plan = pcn.PressPlan.first_episode()
    assert pcn.guard_ticks(plan, 1.0) > pcn.max_press_ticks(plan, 1.0)


def test_a_cap_in_the_environment_replaces_the_guard_and_an_empty_one_does_not():
    plan = pcn.PressPlan.first_episode()
    assert pcn.guard_ticks(plan, 1.0, "5") == 5
    assert pcn.guard_ticks(plan, 1.0, None) == pcn.max_press_ticks(plan, 1.0) + 2
    assert pcn.guard_ticks(plan, 1.0, "") == pcn.max_press_ticks(plan, 1.0) + 2


def test_the_runner_takes_its_guard_from_press_control():
    src = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert 'press_control.guard_ticks(press["plan"], press["state"].hover_mm, PRESS_TICKS_CAP_OVERRIDE)' in src
    assert 'press_control.max_press_ticks(press["plan"], press["state"].hover_mm) + 2' not in src
