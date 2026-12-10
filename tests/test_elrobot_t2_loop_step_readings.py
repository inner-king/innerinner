# SPDX-License-Identifier: Apache-2.0
"""The optional per-step readings port of the episode loop (scripts/elrobot/twoarm/t2_episode_loop.py, Ports.step_readings).

Without the port the loop is the same as before (no readings, the physics calls in the same order). With it, the readings run right after each
physics step's result, in step order, and the loop keeps one dict per step (None where the step was not read: a skipped step, or a call that
raised). A raising call does not stop the run: it is counted, its first error goes to the record's errors, and the run continues.
"""

import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_episode_loop as EL  # noqa: E402
from test_elrobot_t2_loop_probe import N, PHASES, World  # noqa: E402


def _run(world, step_readings=None, probe_step=None):
    import numpy as np
    ports = world.ports(probe_step=probe_step)
    if step_readings is not None:
        ports = EL.Ports(**{**ports.__dict__, "step_readings": step_readings})
    rows = {}
    for code, name, n in PHASES:
        rows[code] = (np.zeros((n, 16)), np.zeros((n, 16)), np.zeros((n, 16)))
    return EL.run_episode_loop(PHASES, rows, ports, None, start_target=np.zeros(16))


def test_without_the_port_the_loop_reads_nothing_and_makes_the_same_physics_calls():
    w1, w2 = World(), World()
    plain = _run(w1)
    read = _run(w2, step_readings=lambda step, result: {"step": step})
    assert plain.step_readings == [] and plain.step_read_errors == 0
    assert w1.log == w2.log  # the readings make no physics call of their own
    assert plain.ticks == read.ticks == len(PHASES) * 2


def test_the_readings_run_once_per_physics_step_after_its_result_in_step_order():
    w = World()
    seen = []

    def readings(step, result):
        w.log.append(("read", step))
        seen.append(step)
        return {"step": step, "arm": False}

    out = _run(w, step_readings=readings)
    assert seen == list(range(1, N + 1))
    assert len(out.step_readings) == N
    assert out.step_readings[0] == {"step": 1, "arm": False} and out.step_readings[-1]["step"] == N
    # each reading comes right after its own physics call
    for i in range(1, N + 1):
        assert w.log.index(("read", i)) == w.log.index(("physics", i)) + 1


def test_a_skipped_step_is_not_read_and_is_none():
    w = World(skip_steps=(7,))
    seen = []

    def readings(step, result):
        seen.append(step)
        return {"step": step}

    out = _run(w, step_readings=readings)
    assert 7 not in seen
    assert out.step_readings[6] is None
    assert out.step_readings[0] == {"step": 1}


def test_a_reading_that_raises_leaves_its_step_none_is_counted_and_the_run_goes_on():
    w = World()

    def readings(step, result):
        if step in (5, 9):
            raise ValueError(f"no contact reports at {step}")
        return {"step": step}

    out = _run(w, step_readings=readings)
    assert out.step_readings[4] is None and out.step_readings[8] is None
    assert out.step_readings[5] == {"step": 6}
    assert out.step_read_errors == 2
    first = out.record_errors["step_readings"]
    assert "physics step 5" in first and "no contact reports at 5" in first  # the first error only
    assert out.ticks == len(PHASES) * 2  # the run went on through every tick
    assert len(w.log) == len([e for e in w.log if e[0] == "physics"]) == N


def test_the_readings_and_the_probe_both_run_after_each_step_in_that_order():
    w = World()
    order = []

    def readings(step, result):
        order.append(("read", step))
        return {"step": step}

    def probe(step, result):
        order.append(("probe", step))
        return (0.5, 1, 0)

    out = _run(w, step_readings=readings, probe_step=probe)
    for i in range(1, N + 1):  # the probe, then the readings, for each step
        assert order.index(("probe", i)) < order.index(("read", i))
    assert len(out.probes) == N and len(out.step_readings) == N


@pytest.mark.parametrize("bad", [None, [1, 2], 3.0, [("a", 1)]])
def test_a_reading_that_is_not_a_dict_is_a_counted_none_step_and_the_run_goes_on(bad):
    """A value that is not a mapping (None, a list, a number; a list of pairs too) is a failed reading like a raise: the step is None, counted, its
    first error recorded, and the run goes to the end. The conversion to a dict is inside the guard, so it cannot stop the run."""
    w = World()

    def readings(step, result):
        return bad if step == 5 else {"step": step}

    out = _run(w, step_readings=readings)
    assert out.step_readings[4] is None and out.step_readings[5] == {"step": 6}
    assert len(out.step_readings) == N and out.step_read_errors == 1
    first = out.record_errors["step_readings"]
    assert "physics step 5" in first and "TypeError" in first
    assert out.ticks == len(PHASES) * 2
