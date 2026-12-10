# SPDX-License-Identifier: Apache-2.0
"""The T2 particle reads (scripts/elrobot/twoarm/t2_particles.py): the window from the first P2b tick to the start of L5, the step read
at each tick's end (12t + 12), the copies, and the solver's own positions() shape on CPU.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_layout as L  # noqa: E402
import t2_particles as PT  # noqa: E402


def _plan_names():
    if not Path(L.PLAN_BOTH).exists():
        pytest.skip("plan_both is not here")
    return [c["variants"]["top"]["names"] for c in json.loads(Path(L.PLAN_BOTH).read_text())]


def _fake(n=4):
    return lambda step: np.full((n, 3), float(step))


def test_the_window_is_the_first_p2b_tick_through_the_tick_before_l5_on_every_corner():
    for corner, names in enumerate(_plan_names()):
        log = PT.read_run(names, _fake())
        first_p2b = names.index("P2b")
        first_l5 = names.index("L5")
        assert log.ticks == list(range(first_p2b, first_l5)), corner
        assert log.steps == [12 * (t + 1) for t in log.ticks], corner


def test_a_press_seven_ticks_longer_moves_the_window_with_it():
    names = _plan_names()[0]
    i = names.index("P4")
    longer = names[:i] + ["P2b"] * 7 + names[i:]
    log = PT.read_run(longer, _fake())
    assert log.ticks == list(range(names.index("P2b"), longer.index("L5")))
    assert log.steps[0] == 12 * (names.index("P2b") + 1)


def test_a_run_that_stops_before_l5_reads_to_its_last_tick():
    names = ["S0"] * 3 + ["P1"] * 15 + ["P2a"] * 10 + ["P2s"] * 3 + ["P2b"] * 50  # the contact never comes; no R, no L5
    log = PT.read_run(names, _fake())
    assert log.ticks == list(range(len(names) - 50, len(names)))


def test_a_run_without_p2b_reads_nothing():
    assert PT.read_run(["S0", "P1", "P2a"], _fake()).ticks == []


def test_the_tick_named_l5_is_not_read_and_nothing_after_it_is():
    assert PT.should_read(["P2b"], "L5") is False
    assert PT.should_read(["P2b", "L5"], "R3b") is False
    assert PT.should_read(["S0", "P1"], "P2b") is True  # the first P2b tick is in
    assert PT.should_read(["S0", "P1"], "P2a") is False


def test_the_step_read_is_the_last_physics_step_of_the_tick():
    assert PT.read_step(0) == 12 and PT.read_step(9) == 120  # counted from 1, the tick's last step
    assert PT.read_step(5, steps_per_tick=10) == 60


def test_the_log_keeps_copies_and_checks_its_shape():
    log = PT.ParticleLog()
    p = np.zeros((5, 3))
    log.record(0, 12, p)
    p[:] = 9.0  # the solver's array changes later; the copy must not
    assert np.all(log.arrays()["positions"] == 0.0)
    with pytest.raises(ValueError):
        log.record(1, 24, np.zeros((5, 2)))
    with pytest.raises(ValueError):
        log.record(1, 24, np.zeros((4, 3)))  # the particle count changed


def test_the_solver_positions_have_one_row_per_particle_and_the_log_takes_them():
    import t2_knife_geometry as G
    import t2_mpm_tofu as M
    solver = M.make_solver(G.T2_KNIFE, "cpu")
    pos = solver.positions()
    assert pos.shape == (solver.n_particles, 3)
    log = PT.ParticleLog()
    log.record(0, 12, pos)
    assert log.arrays()["positions"].shape == (1, solver.n_particles, 3)


def test_the_board_row_is_seven_values_and_nan_when_the_read_fails():
    errors = {}
    row = PT.board_row(lambda: ([0.1, 0.2, 0.3], [0.0, 0.0, 0.0, 1.0]), errors)
    assert np.allclose(row, [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]) and errors == {}
    bad = PT.board_row(lambda: (_ for _ in ()).throw(RuntimeError("no board")), errors)
    assert np.all(np.isnan(bad)) and bad.shape == (7,)
    assert errors["board_pose"]["count"] == 1 and "no board" in errors["board_pose"]["first_error"]
    absent = PT.board_row(lambda: (None, [0.0, 0.0, 0.0, 1.0]), errors)
    assert np.all(np.isnan(absent))  # an object not in the scene: NaN, as the T1 record


# ---- the reference (the particles at the end of the last P2s tick) and the streaming sink

def _steps_fake(step):
    """Positions that depend on the step, so a read can be told from another."""
    return np.full((4, 3), float(step))


def test_the_reference_is_the_last_p2s_tick_end_on_every_corner():
    for corner, names in enumerate(_plan_names()):
        log = PT.read_run(names, _steps_fake)
        ref = log.reference()
        last_p2s = max(i for i, n in enumerate(names) if n == "P2s")
        assert ref["ref_tick"] == last_p2s == 30 and ref["ref_step"] == 372, corner
        assert np.allclose(ref["ref_positions"], 372.0), corner


def test_the_reference_follows_a_p2s_longer_or_shorter_run():
    names = _plan_names()[0]
    i = names.index("P2b")
    longer = names[:i] + ["P2s"] * 2 + names[i:]
    ref = PT.read_run(longer, _steps_fake).reference()
    assert ref["ref_tick"] == 32 and ref["ref_step"] == 12 * 33
    shorter = names[:i - 1] + names[i:]  # the last P2s tick is gone
    ref = PT.read_run(shorter, _steps_fake).reference()
    assert ref["ref_tick"] == 29 and ref["ref_step"] == 12 * 30


def test_a_run_without_p2s_has_no_reference_and_the_window_still_reads():
    names = ["S0"] * 3 + ["P1"] * 15 + ["P2a"] * 10 + ["P2b"] * 4 + ["R1"] * 2
    log = PT.read_run(names, _steps_fake)
    assert log.reference() == {"ref_tick": None, "ref_step": None, "ref_positions": None}
    assert log.ticks == list(range(28, 34))  # no L5: the window runs to the run's last tick


def test_a_run_that_stops_in_p2s_has_no_reference():
    names = ["S0"] * 3 + ["P1"] * 15 + ["P2a"] * 10 + ["P2s"] * 3
    assert PT.read_run(names, _steps_fake).reference()["ref_step"] is None


def test_the_reference_is_a_copy_and_fixed_at_the_first_p2b_tick():
    log = PT.ParticleLog()
    p = np.zeros((4, 3))
    log.note_reference(30, 372, p)
    p[:] = 9.0
    log.lock_reference()
    assert np.all(log.reference()["ref_positions"] == 0.0)
    with pytest.raises(ValueError):
        log.note_reference(31, 384, np.ones((4, 3)))  # after the lock


def test_a_p2s_tick_after_the_window_started_is_an_error():
    with pytest.raises(ValueError):
        PT.read_run(["S0", "P2b", "P2s"], _steps_fake)


def test_the_sink_gets_every_window_read_and_the_log_keeps_none():
    got = []
    names = _plan_names()[0]
    log = PT.read_run(names, _steps_fake, sink=lambda t, s, p: got.append((t, s, p.shape)))
    assert [g[0] for g in got] == list(range(names.index("P2b"), names.index("L5")))
    assert all(g[2] == (4, 3) for g in got) and log.arrays()["positions"] is None
    assert log.arrays()["ticks"].tolist() == [g[0] for g in got]


def test_the_shape_is_checked_for_a_window_read_and_for_the_reference():
    for bad in (np.zeros((5, 2)), np.zeros(5), np.zeros((5, 3, 1))):
        log = PT.ParticleLog()
        with pytest.raises(ValueError):
            log.record(0, 12, bad)
        log2 = PT.ParticleLog()
        with pytest.raises(ValueError):
            log2.note_reference(0, 12, bad)
