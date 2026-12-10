# SPDX-License-Identifier: Apache-2.0
"""The optional particle probe port of the episode loop (scripts/elrobot/twoarm/t2_episode_loop.py, Ports.probe_step): without it the loop is the
same as before (the physics steps, their targets, their order); with it the probe runs right after each physics step, before the next one, and
its result is kept per step. A probe that raises leaves its step unmeasured (NaN, part -1), counts its time and keeps the first error's sentence;
it does not stop the run. A skipped step is not probed.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_episode_loop as EL  # noqa: E402
import t2_physics_step as PS  # noqa: E402

PHASES = [("P2b", "P2b", 2), ("R3b", "R3b", 2)]  # 4 ticks, 48 physics steps
N = 48


class World:
    """The ports with one log of every call, in order: ("physics", step), ("probe", step). The physics step gives a result with a knife force
    that depends on the step, so a result can be told from another."""

    def __init__(self, skip_steps=()):
        self.log = []
        self.step_log = []
        self.skip_steps = set(skip_steps)

    def ports(self, probe_step=None):
        return EL.Ports(capture=self.capture, read_joints=self.read_joints, tool_pose=self.tool_pose, knife_pose=self.knife_pose,
                        board_pose=self.board_pose, physics_step=self.physics_step, particle_positions=self.particle_positions,
                        probe_step=probe_step)

    def capture(self, with_convergence=False):
        cams = {"front": 0, "wrist_left": 0, "wrist_right": 0}
        return cams, dict(cams), {k: 0.0 for k in cams}

    def read_joints(self):
        return EL.JointRead(np.zeros(7), np.zeros(7), 0.0, 0.0)

    def tool_pose(self, side):
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def knife_pose(self):
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def board_pose(self):
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def particle_positions(self):
        return np.zeros((2, 3))

    def physics_step(self, target, step, begin_cut):
        self.log.append(("physics", step))
        self.step_log.append((step, np.array(target, dtype=float), bool(begin_cut)))
        if step in self.skip_steps:
            return PS.SkippedStep(pose_error=dict(tool="knife", tools=["knife"], t=0.0, after_steps=step - 1), count=1)
        return SimpleNamespace(force=np.array([0.0, 0.0, 0.01 * step]), rest_reason="", skipped=False, plate_pose=None,
                               cut=0 if begin_cut else None)


def _rows():
    rows = {}
    for code, _name, n in PHASES:
        clean = np.array([np.full(16, i + 1.0) for i in range(n)])
        rows[code] = (clean, clean.copy(), np.zeros((n, 16)))
    return rows


def _steps_of(world):
    """The step log with the targets as lists (arrays do not compare with ==)."""
    return [(step, target.tolist(), flag) for step, target, flag in world.step_log]


def _run(world, probe_step=None):
    return EL.run_episode_loop(PHASES, _rows(), world.ports(probe_step), None, start_target=np.zeros(16))


def _recording_probe(world, value=lambda step: (0.001 * step, step % 5, 7)):
    def probe_step(step, result):
        world.log.append(("probe", step))
        return value(step)
    return probe_step


def test_without_a_probe_port_the_steps_are_the_same_as_with_the_port_set_to_none():
    a, b = World(), World()
    ra = _run(a)
    rb = EL.run_episode_loop(PHASES, _rows(), b.ports(None), None, start_target=np.zeros(16))
    assert _steps_of(a) == _steps_of(b) and a.log == b.log
    assert ra.probes == [] and rb.probes == []
    assert len(ra.steps) == N


def test_with_a_probe_port_the_physics_steps_are_the_same_and_in_the_same_order():
    plain, probed = World(), World()
    _run(plain)
    _run(probed, probe_step=_recording_probe(probed))
    assert _steps_of(probed) == _steps_of(plain)  # the targets, the step numbers and the begin_cut flags are the loop's own
    assert [e for e in probed.log if e[0] == "physics"] == plain.log


def test_the_probe_runs_after_each_physics_step_and_before_the_next_one():
    world = World()
    _run(world, probe_step=_recording_probe(world))
    expected = []
    for step in range(1, N + 1):
        expected += [("physics", step), ("probe", step)]
    assert world.log == expected


def test_the_probe_collects_one_entry_per_step_with_its_value_part_time_and_rebuilds():
    world = World()
    loop = _run(world, probe_step=_recording_probe(world))
    assert len(loop.probes) == N
    for i, row in enumerate(loop.probes, start=1):
        assert row.min_m == 0.001 * i and row.part == i % 5 and row.rebuilds == 7
        assert row.seconds is not None and row.seconds >= 0.0


def test_a_probe_that_raises_leaves_its_step_unmeasured_and_the_run_goes_on():
    world = World()

    def probe_step(step, result):
        world.log.append(("probe", step))
        if step == 5:
            raise RuntimeError("the solver's positions are gone")
        return (0.002, 0, 3)

    loop = _run(world, probe_step=probe_step)
    assert len(loop.steps) == N and loop.stopped is None  # the run was not stopped by the probe
    row = loop.probes[4]
    assert np.isnan(row.min_m) and row.part == -1 and row.seconds is not None and row.rebuilds == 3  # counts the time, not a value
    assert loop.record_errors == {"particle_probe": "physics step 5: RuntimeError: the solver's positions are gone"}
    assert loop.probes[5].min_m == 0.002  # the next step is measured as usual


def test_a_skipped_step_is_not_probed_and_has_no_time():
    world = World(skip_steps=(3,))
    loop = _run(world, probe_step=_recording_probe(world))
    assert ("probe", 3) not in world.log and ("physics", 3) in world.log
    row = loop.probes[2]
    assert np.isnan(row.min_m) and row.part == -1 and row.seconds is None
    assert loop.probes[3].min_m == 0.004  # the step after the skipped one is probed


def test_two_probe_failures_in_a_row_keep_the_first_sentence():
    world = World()

    def probe_step(step, result):
        world.log.append(("probe", step))
        if step in (5, 6):
            raise RuntimeError(f"failure at {step}")
        return (0.002, 0, 3)

    loop = _run(world, probe_step=probe_step)
    assert loop.record_errors == {"particle_probe": "physics step 5: RuntimeError: failure at 5"}  # the first, not the last
    assert np.isnan(loop.probes[4].min_m) and np.isnan(loop.probes[5].min_m)


def test_a_skipped_step_after_several_builds_carries_the_latest_build_count():
    world = World(skip_steps=(3,))
    builds = {1: 1, 2: 4, 4: 9}  # the probe's build count at each call: it grew over the run

    def probe_step(step, result):
        world.log.append(("probe", step))
        return (0.001 * step, 0, builds.get(step, 9))

    loop = _run(world, probe_step=probe_step)
    assert loop.probes[0].rebuilds == 1 and loop.probes[1].rebuilds == 4
    assert loop.probes[2].seconds is None and loop.probes[2].rebuilds == 4  # the latest count before the skipped step, not the first
    assert loop.probes[3].rebuilds == 9
