# SPDX-License-Identifier: Apache-2.0
"""The T2 episode's tick loop (scripts/elrobot/twoarm/t2_episode_loop.py) on CPU, with fake ports and a scripted press.

E1: the loop's calls per tick follow the order of T1's tick body (episode_tofu.py 1767-1883), read from its source with ast; the calls
that T2 does not make are listed with their reasons. E2: T1's recorded targets (the S0, P1 and P2a rows of the pinned T1 episode) come
back from the loop tick by tick, and each tick's last physics step lands on its target. E3: the five stop paths of T1 give the same
stopped and stop_source values; the words are read from the T1 source. The T2-specific checks: the press's length (+7 and -3 ticks) moves
the single cut flag to the first R3b step, a press that never reaches contact stops at its cap, the particle log equals t2_particles.read_run,
the observation reads the poses the coupling was given, and the real press controller runs on the pinned layout.
"""

import ast, os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import press_control_mpm as pcm  # noqa: E402
import t2_episode_loop as EL  # noqa: E402
import t2_knife_path as K  # noqa: E402
import t2_particles as PT  # noqa: E402
import t2_physics_step as PS  # noqa: E402
import t2_press_loop as P  # noqa: E402

T1_SOURCE = TWOARM / "episode_tofu.py"
T1_RECORD = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_episodes/T1_v2_batch20/s0'))
T1_TICK_BODY = (1767, 1883)  # the tick loop's lines in episode_tofu.py: the phase loop's head through the press phase end

needs_t1 = pytest.mark.skipif(not (T1_SOURCE.exists() and (T1_RECORD / "episode.npz").exists()),
                              reason="the T1 source or the pinned T1 record is not on this machine")


def _layout():
    import t2_layout as L
    if not L.LAYOUT.exists():
        pytest.skip("the pinned kitchen layout is not on this machine")
    layout, _ = L.load_pinned_layout()
    return layout


# ---- fakes: the ports, the scripted press, the planned rows

class FakeWorld:
    """The ports: each call is logged; a physics step returns the reactions the controller reads (no contact), the cut index the coupling
    reports when the step begins the cut, and the plate pose the coupling received after the step. That pose depends on the step, so a
    pose read from before the step (a different number) would be caught. The particle positions depend on the last step, so a read
    identifies its step."""

    def __init__(self, plate_centre=(0.0, 0.0, 0.05), skip_steps=()):
        self.log = []
        self.step_log = []  # (step, target, begin_cut, plate_pose) per physics step
        self.last_step = 0
        self.plate_centre = np.asarray(plate_centre, dtype=float)
        self.skip_steps = set(skip_steps)  # the steps the coupler skips (a pose that is not finite): the physics step gives no result

    def ports(self):
        return EL.Ports(capture=self.capture, read_joints=self.read_joints, tool_pose=self.tool_pose, knife_pose=self.knife_pose,
                        board_pose=self.board_pose, physics_step=self.physics_step, particle_positions=self.particle_positions)

    def capture(self, with_convergence=False):
        self.log.append("capture")
        cams = {"front": 0, "wrist_left": 0, "wrist_right": 0}
        return cams, dict(cams), {k: 0.0 for k in cams}

    def read_joints(self):
        self.log.append("read_joints")
        return EL.JointRead(np.zeros(7), np.zeros(7), 0.0, 0.0)

    def tool_pose(self, side):
        self.log.append("tool_pose")
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def knife_pose(self):
        self.log.append("knife_pose")
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def board_pose(self):
        self.log.append("board_pose")
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def physics_step(self, target, step, begin_cut):
        self.log.append("physics_step")
        self.last_step = step
        plate = SimpleNamespace(centre=self.plate_centre + np.array([0.0, 0.0, 1e-6 * step]), yaw=0.0)  # one micron a step
        self.step_log.append((step, np.array(target, dtype=float), bool(begin_cut), plate))
        if step in self.skip_steps:
            return PS.SkippedStep(pose_error=dict(tool="knife", tools=["knife"], t=0.0, after_steps=step - 1), count=1)
        return SimpleNamespace(rest_reason="not_near", press_force=np.array([0.0, 0.0, np.nan]), cut=0 if begin_cut else None,
                               plate_pose=plate, skipped=False)

    def particle_positions(self):
        self.log.append("particle_positions")
        return np.full((2, 3), float(self.last_step))


class ScriptedPress:
    """A press double with the PressDriver's methods. The stage in press tick k is stages[k] (the last stage repeats); the controller
    observes once per press tick. A failure is set by the observation after index fail_at; a command misses at command miss_at."""

    def __init__(self, stages, *, fail_at=None, failure=None, miss_at=None):
        self.stages = list(stages)
        self.index = 0
        self.ticks = 0
        self.fail_at, self.failure_value, self.miss_at = fail_at, failure, miss_at
        self._failure = None
        self.started_from = None
        self.observed_plates = []

    @property
    def stage(self):
        return self.stages[min(self.index, len(self.stages) - 1)]

    @property
    def failure(self):
        return self._failure

    @property
    def failed(self):
        return self._failure is not None

    @property
    def done(self):
        return self._failure is not None or self.stage == "GATE"

    def start(self, q_left):
        self.started_from = np.asarray(q_left, dtype=float).copy()

    def observe(self, steps, plate_poses, frame):
        self.observed_plates.append(list(plate_poses))
        if self.fail_at is not None and self.index == self.fail_at:
            self._failure = self.failure_value
        self.index += 1

    def command(self):
        k = self.ticks
        self.ticks += 1
        return np.full(7, float(k)), (self.miss_at is not None and k == self.miss_at)

    def end(self):
        q = np.zeros(7) if self.started_from is None else self.started_from
        if self._failure is not None:
            source = "gate" if self.stage == "GATE" else "controller"
            return P.PressEnd(ended=True, stopped=self._failure, source=source, gate=None, q_hold=q.copy())
        return P.PressEnd(ended=True, stopped=None, source=None, gate={"passed": True}, q_hold=q.copy())


def _rows(phases, width=16):
    """A planned row set per code: tick i's command is i + 1 on every entry, so each tick has its own target."""
    rows = {}
    for code, _name, n in phases:
        if n is None:
            continue
        clean = np.array([np.full(width, i + 1.0) for i in range(n)])
        rows[code] = (clean, clean.copy(), np.zeros((n, width)))
    return rows


def _bundle(driver, *, guard_ticks=50, observe_names=(), post_rows=None):
    return EL.PressBundle(driver=driver, frame="kitchen", left_gear=0.7, right_gear=2.2028, guard_ticks=guard_ticks,
                          observe_names=observe_names, post_rows=post_rows)


def _run(phases, press, rows=None, world=None, **kw):
    world = FakeWorld() if world is None else world
    rows = _rows(phases) if rows is None else rows
    result = EL.run_episode_loop(phases, rows, world.ports(), press, start_target=np.zeros(16), **kw)
    return result, world


def _press_stages(n_press_ticks, mid="P2b"):
    """The stages of a press that takes n_press_ticks ticks and ends at GATE: the stage list is one longer than the ticks."""
    return ["P2s"] + [mid] * (n_press_ticks - 1) + ["GATE"]


# ---- E1: the call order is T1's

def _t1_tick_name_calls():
    tree = ast.parse(T1_SOURCE.read_text(encoding="utf-8"))
    calls = [(n.lineno, n.col_offset, n.func.id) for n in ast.walk(tree)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and T1_TICK_BODY[0] <= n.lineno <= T1_TICK_BODY[1]]
    return [name for _line, _col, name in sorted(calls)]


PORT_NAMES = {"capture", "read_joints", "tool_pose", "knife_pose", "board_pose", "physics_step", "particle_positions"}
# T1's calls in the tick body that T2 makes differently, or not at all: each has its reason. The check below fails when T1's body
# gains a call that is neither a port nor listed here, so the table cannot go stale in silence.
T2_EXCEPTIONS = {
    "press_command": "the controller's command is PressDriver.command (the left arm's IK is in the driver)",
    "press_after_tick": "the controller's observation is PressDriver.observe, called by the loop after the tick's steps",
    "press_guard_ticks": "the tick cap is PressBundle.guard_ticks (set by the caller from press_control)",
    "evaluate_press_gate": "the gate is PressDriver.end (t2_press_loop.press_end)",
    "jaw_touch_cuc": "T2 has no jaw-touch record in the loop (the T2 record has no jaw_touch key)",
    "pose7": "the board's pose is read by t2_particles.board_row (pose7 in its module), not inline",
}
T1_BUILTINS = {"float", "max", "min", "range", "len", "int", "abs", "sorted", "list", "dict", "tuple", "print", "enumerate", "any", "all", "sum"}


@needs_t1
def test_the_tick_calls_follow_t1_source_order():
    t1_seq = [n for n in _t1_tick_name_calls() if n in {"capture", "tool_pose", "knife_pose", "physics_step"}]
    world = FakeWorld()
    press = _bundle(ScriptedPress(["P2b", "GATE"]))
    result, world = _run(((0, "S0", 1),), press, world=world)
    seq = [c for c in world.log if c in {"capture", "tool_pose", "knife_pose", "physics_step"}]
    collapsed = [c for i, c in enumerate(seq) if not (c == "physics_step" and i and seq[i - 1] == "physics_step")]
    assert collapsed == t1_seq == ["capture", "tool_pose", "tool_pose", "knife_pose", "physics_step"]
    assert result.ticks == 1 and world.log.count("physics_step") == 12


@needs_t1
def test_every_name_the_tick_body_calls_is_a_port_or_a_listed_exception():
    names = set(_t1_tick_name_calls()) - T1_BUILTINS
    assert names - PORT_NAMES == set(T2_EXCEPTIONS), (names - PORT_NAMES) ^ set(T2_EXCEPTIONS)
    assert all(reason for reason in T2_EXCEPTIONS.values())


# ---- E2: T1's recorded targets come back, tick by tick

@needs_t1
def test_the_planned_ticks_take_the_recorded_t1_targets_and_end_their_steps_on_them():
    z = np.load(T1_RECORD / "episode.npz")
    phase, action, exe = z["phase"], z["action"], z["action_exec"]
    codes = [(0, "S0"), (1, "P1"), (2, "P2a")]
    idx = [i for i in range(len(phase)) if phase[i] in (0, 1, 2)]
    assert idx == list(range(len(idx)))  # the three planned phases are the record's first ticks, in order
    phases = tuple((code, name, int(np.sum(phase[idx] == code))) for code, name in codes)
    rows = {code: (action[phase == code], exe[phase == code], np.zeros((int(np.sum(phase == code)), 16))) for code, _n in codes}
    press = _bundle(ScriptedPress(["P2s", "GATE"]), observe_names=("P1", "P2a"))  # the controller observes P1 and P2a, as in T1
    world = FakeWorld()
    result, world = _run(phases, press, rows=rows, world=world, steps_per_tick=12)
    n = len(idx)
    assert result.ticks == n and result.stopped is None
    targets = np.array([r["action_exec"] for r in result.records])
    assert np.array_equal(targets, exe[:n])  # the command of each tick is T1's recorded target
    last_steps = {step: tgt for step, tgt, _b, _p in world.step_log}
    for t in range(n):
        assert np.allclose(last_steps[12 * (t + 1)], exe[t], atol=1e-12, rtol=0.0)  # the tick's last step reaches its target
        assert np.array_equal(result.records[t]["action"], action[t])  # the clean row is kept as T1 kept it


# ---- E3: the stop paths and their words

@needs_t1
def test_the_stop_words_are_the_ones_t1_uses():
    tree = ast.parse(T1_SOURCE.read_text(encoding="utf-8"))
    sources, stopped = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and T1_TICK_BODY[0] <= node.lineno <= T1_TICK_BODY[1] and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "stop_source":
                    sources.add(node.value.value)
                if isinstance(target, ast.Name) and target.id == "stopped":
                    stopped.add(node.value.value)
    assert sources == set(EL.T1_STOP_SOURCES) == {"guard", "runner_ik", "controller", "gate"}
    assert EL.ENDED_BY_POSE_ERROR not in sources  # the pose error ends the episode with no stop word: it is not one of T1's words
    assert stopped == {EL.PRESS_GUARD_STOP} == {"press_tick_cap"}
    assert EL.RUNNER_IK_STOP == __import__("press_control").FAIL_IK_RESIDUAL


PHASES_PRESS = ((0, "S0", 2), (1, "P1", 1), (2, "P2a", 1), (12, "PRESS", None), (8, "R3b", 3), (11, "L5", 2))


def test_the_guard_stops_a_press_that_never_ends_at_its_cap_and_names_the_cap():
    press = _bundle(ScriptedPress(["P2b"]), guard_ticks=5)  # never reaches GATE
    result, _ = _run(PHASES_PRESS, press)
    assert (result.stopped, result.stop_source) == (EL.PRESS_GUARD_STOP, EL.STOP_GUARD) == ("press_tick_cap", "guard")
    assert result.tick_names == ["S0"] * 2 + ["P1"] + ["P2a"] + ["P2b"] * 5 and result.ticks == 9
    assert result.phases_run == ["S0", "P1", "P2a", "PRESS"]


def test_a_runner_ik_miss_stops_before_the_tick_it_would_have_run():
    press = _bundle(ScriptedPress(_press_stages(6), miss_at=2), guard_ticks=50)
    result, _ = _run(PHASES_PRESS, press)
    assert (result.stopped, result.stop_source) == (EL.RUNNER_IK_STOP, EL.STOP_RUNNER_IK)
    assert result.tick_names == ["S0"] * 2 + ["P1", "P2a", "P2s", "P2b"]  # the command that misses is tick 2's: no tick runs for it
    assert "R3b" not in result.tick_names and result.phases_run == ["S0", "P1", "P2a", "PRESS"]


def test_a_controller_failure_before_the_gate_stops_after_its_own_tick():
    press = _bundle(ScriptedPress(_press_stages(6), fail_at=2, failure=pcm.FAIL_TIME_OUT), guard_ticks=50)
    result, _ = _run(PHASES_PRESS, press)
    assert (result.stopped, result.stop_source) == (pcm.FAIL_TIME_OUT, EL.STOP_CONTROLLER)
    assert result.tick_names.count("P2s") + result.tick_names.count("P2b") == 3  # three press ticks ran, the failure came after the third
    assert "R3b" not in result.tick_names


def test_a_gate_failure_stops_the_episode_before_the_right_arm_moves():
    stages = _press_stages(4)
    press = _bundle(ScriptedPress(stages, fail_at=len(stages) - 2, failure=pcm.FAIL_OUT_OF_RANGE), guard_ticks=50)
    result, _ = _run(PHASES_PRESS, press)
    assert (result.stopped, result.stop_source) == (pcm.FAIL_OUT_OF_RANGE, EL.STOP_GATE)
    assert result.phases_run == ["S0", "P1", "P2a", "PRESS"] and "R3b" not in result.tick_names


def test_a_press_that_passes_its_gate_goes_on_and_its_post_press_rows_are_used():
    post = {8: (np.full((3, 16), 7.0), np.full((3, 16), 7.5), np.zeros((3, 16))), 11: (np.full((2, 16), 8.0), np.full((2, 16), 8.5),
                                                                                      np.zeros((2, 16)))}
    seen = []
    press = _bundle(ScriptedPress(_press_stages(3)), post_rows=lambda q: (seen.append(q.copy()), post)[1])
    result, _ = _run(PHASES_PRESS, press)
    assert result.stopped is None and result.stop_source is None
    assert result.phases_run == ["S0", "P1", "P2a", "PRESS", "R3b", "L5"] and result.ticks == 2 + 1 + 1 + 3 + 3 + 2  # the press: 3 ticks
    assert result.gate == {"passed": True} and len(seen) == 1
    assert np.all(result.records[-3]["action_exec"] == 7.5)  # the R3b rows are the caller's post-press rows, not the planned ones


def test_a_skipped_physics_step_records_its_tick_and_ends_the_episode_with_no_stop_word():
    world = FakeWorld(skip_steps=(5,))  # the coupler skips step 5, in the first tick: its tick is recorded in full, then the episode ends
    press = _bundle(ScriptedPress(["P2b", "GATE"]))
    result, _ = _run(((0, "S0", 3), (1, "P1", 2)), press, world=world)
    assert (result.stopped, result.stop_source) == (None, None)  # no stop word: the outcome judges the pose error, not a stop
    assert result.ended_by == EL.ENDED_BY_POSE_ERROR == "pose_error"
    assert result.pose_error == dict(tool="knife", tools=["knife"], t=0.0, after_steps=4)
    assert result.pose_error_steps == 1  # the coupler's count of skipped steps, as the SkippedStep gave it
    assert result.ticks == 1 and result.tick_names == ["S0"] and result.phases_run == ["S0"]
    assert len(result.steps) == 12 and result.steps[4].skipped and not result.steps[0].skipped
    assert len(result.plate_poses) == 12 and result.plate_poses[4] is None


def test_the_pose_error_reaches_the_outcome_as_sim_blown_and_the_mpm_kinds_are_unchecked():
    import t2_runtime as R
    import tofu_outcome_t2 as OT
    world = FakeWorld(skip_steps=(5,))
    result, _ = _run(((0, "S0", 3), (1, "P1", 2)), _bundle(ScriptedPress(["P2b", "GATE"])), world=world)
    visual = dict(shell_min_mm=4.0, particle_min_mm=5.0, part="food", phase="R3b", tick=3, steps=12, window_ended_by="L5",
                  unmeasured_steps=0, steps_not_reached=0)  # a judgeable MPM kind, so the sim_blown gate has something to unchecked
    facts = R.assemble_facts({"stopped": result.stopped, "stop_source": result.stop_source, "visual_penetration": visual},
                             pose_error=result.pose_error, pose_error_steps=result.pose_error_steps)
    out = OT.evaluate_outcome_t2(facts)
    assert out["failure"] == "sim_blown" and out["failures"] == ["sim_blown"]  # the head failure is the blow-up
    assert out["unchecked"]["visual_penetration"] == "sim_blown: the MPM result is not trusted after the solve broke"
    assert not any("unmapped" in str(v) for v in out["unchecked"].values())  # no stop word, so no unknown stop name


# ---- T2-specific

@pytest.mark.parametrize("delta", [0, 7, -3], ids=["base", "press_7_ticks_longer", "press_3_ticks_shorter"])
def test_the_cut_flag_is_true_once_at_the_first_r3b_step_whatever_the_press_length(delta):
    n_press = 4 + delta
    press = _bundle(ScriptedPress(_press_stages(n_press)), observe_names=())
    result, _ = _run(PHASES_PRESS, press)
    before = 2 + 1 + 1 + n_press  # the ticks before R3b: S0, P1, P2a and the press
    first = 12 * before + 1
    assert result.begin_cut_flags.count(True) == 1 and result.begin_cut_commanded_step == first
    assert result.begin_cut_observed_steps == [first]  # the coupling reports the cut where the flag was set
    assert K.r3b_cut_window(result.tick_names, 0.030).first == first == K.r3b_first_step(result.tick_names)
    assert all(type(f) is bool for f in result.begin_cut_flags)


def test_the_tick_names_are_the_planned_names_with_the_controller_stages_for_the_press():
    press = _bundle(ScriptedPress(_press_stages(3, mid="P2b")), observe_names=())
    result, _ = _run(PHASES_PRESS, press)
    assert result.tick_names == ["S0"] * 2 + ["P1"] + ["P2a"] + ["P2s", "P2b", "P2b"] + ["R3b"] * 3 + ["L5"] * 2


def test_the_particle_log_is_the_one_t2_particles_reads_from_the_same_names():
    stages = ["P2s", "P2b", "P2b", "P3", "P4", "GATE"]  # the reference at P2s, the window from the first P2b
    phases = ((0, "S0", 1), (2, "P2a", 2), (12, "PRESS", None), (11, "L5", 2))
    press = _bundle(ScriptedPress(stages), observe_names=())
    result, world = _run(phases, press)
    expected = PT.read_run(result.tick_names, lambda step: np.full((2, 3), float(step)))
    got = result.particles.arrays()
    want = expected.arrays()
    assert np.array_equal(got["ticks"], want["ticks"]) and np.array_equal(got["steps"], want["steps"])
    assert np.array_equal(got["positions"], want["positions"])
    assert result.particles.reference()["ref_step"] == expected.reference()["ref_step"]
    assert result.tick_names.index("P2b") > 0 and got["ticks"][0] == result.tick_names.index("P2b")  # the window starts at P2b


def test_the_controller_observes_the_pose_the_coupling_received_after_each_step():
    press = _bundle(ScriptedPress(_press_stages(3)), observe_names=("P1",))
    result, world = _run(((1, "P1", 2), (12, "PRESS", None)), press)
    given = [p for _step, _tgt, _b, p in world.step_log]  # the pose each step's coupling received, after the step
    assert len(result.plate_poses) == len(given) == result.ticks * 12
    assert all(a is b for a, b in zip(result.plate_poses, given))  # the same objects, in step order
    observed = [p for tick in press.driver.observed_plates for p in tick]
    assert len(observed) == len(given) and all(a is b for a, b in zip(observed, given))  # the depth reads what the coupling got
    # a pose read from before its step would carry the previous step's number; each one carries its own step's
    assert all(np.isclose(p.centre[2] - 0.05, 1e-6 * s) for s, p in enumerate(given, start=1))


def test_each_physics_step_gets_its_interpolated_target_and_the_step_numbers_are_global():
    rows = {0: (np.zeros((2, 16)), np.array([np.full(16, 1.0), np.full(16, 2.0)]), np.zeros((2, 16)))}
    press = _bundle(ScriptedPress(["GATE"]))
    result, world = _run(((0, "S0", 2),), press, rows=rows)
    assert [s for s, *_ in world.step_log] == list(range(1, 25))
    first = world.step_log[0][1]
    assert np.allclose(first, 1.0 / 12.0 * np.ones(16)) and np.allclose(world.step_log[11][1], 1.0)
    assert np.allclose(world.step_log[12][1], 1.0 + 1.0 / 12.0) and np.allclose(world.step_log[23][1], 2.0)


def test_the_planned_phase_hands_its_last_left_command_to_the_press():
    exe = np.array([np.full(16, 3.0), np.full(16, 4.0), np.full(16, 5.0)])  # a different row per tick: the press takes the last one
    rows = {0: (np.zeros((3, 16)), exe, np.zeros((3, 16)))}
    press = _bundle(ScriptedPress(["GATE"]))
    _run(((0, "P2a", 3),), press, rows=rows)
    assert np.array_equal(press.driver.started_from, np.full(7, 5.0))  # the approach's last left joints start the press


def test_the_real_press_controller_runs_its_first_ticks_on_the_pinned_layout_and_stops_at_the_cap():
    import elrobot_kin as ek
    layout = _layout()
    rig = P.make_press_rig(ek.Robot(), layout)
    driver = EL.PressDriver(rig, pcm.Plan())
    world = FakeWorld(plate_centre=rig.press_point_m)  # the plate at the press pose: no depth, no contact
    world_ports = world.ports()
    press = EL.PressBundle(driver=driver, frame="rig", left_gear=float(layout["left_press"]["gear"]), right_gear=2.2028, guard_ticks=3,
                           observe_names=())
    driver.start(layout["left_press"]["q_left_press"])
    result = EL.run_episode_loop(((12, "PRESS", None),), {}, world_ports, press, start_target=np.zeros(16))
    assert (result.stopped, result.stop_source) == (EL.PRESS_GUARD_STOP, EL.STOP_GUARD)
    assert result.ticks == 3 and result.tick_names == ["P2a"] * 3  # the controller stays in its approach with no contact
    for rec in result.records:
        assert np.all(np.isfinite(rec["action_exec"]))
        assert rec["action_exec"][7] == float(layout["left_press"]["gear"])  # the left gear is the press pose's
        assert np.array_equal(rec["action_exec"][8:15], np.zeros(7))  # the right arm rests at zero through the press
        assert rec["action_exec"][15] == 2.2028


# ---- the ports the T2 run builds (make_ports): T1's reads, the side mapping, the board, the particles, the physics step

class _Tensor:
    """A joint array with the OG tensor's ``float()`` and indexing, enough for T1's reads."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def float(self):
        return self

    def __getitem__(self, i):
        return self.values[i]


class _Arm:
    def __init__(self, values):
        self.values = values

    def get_joint_positions(self):
        return _Tensor(self.values)


class _Board:
    def get_position_orientation(self):
        return _Tensor([0.1, 0.2, 0.3]), _Tensor([0.0, 0.0, 0.0, 1.0])


class _Solver:
    def positions(self):
        return np.full((4, 3), 0.5)


def _ports_for_test(seen, apply_log):
    # seven joints and a gear per arm, at the command's indices: the left arm's 0-6 and gear 7, the right arm's 8-14 and gear 15
    left = _Arm([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.46 * 0.0115])  # the jaw in metres: gear 0.46 rad
    right = _Arm([0.0] * 8 + [0.31, 0.41, 0.51, 0.61, 0.71, 0.81, 0.91, 0.92 * 0.0115])  # gear 0.92 rad
    names = [f"j{i}" for i in range(1, 8)]
    dL = {**{n: i for i, n in enumerate(names)}, "jaw": 7}
    dR = {**{n: 8 + i for i, n in enumerate(names)}, "jaw": 15}

    class Coupler:
        begin_cut = None
        steps = []
        records = []
        pose_error = None
        pose_error_steps = 0

    coupler = Coupler()

    def sim_step():
        coupler.steps.append(SimpleNamespace(skipped=False))
        coupler.records.append(dict(plate_centre=None, plate_yaw=None))

    def tool_pose(robot):
        seen.append(robot)
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def apply_targets(target):
        apply_log.append(np.array(target, dtype=float))

    def capture(with_convergence=False):
        return {}, {}, {}

    def knife_pose():
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    ports = EL.make_ports(capture=capture, knife_pose=knife_pose, tool_pose=tool_pose, apply_targets=apply_targets, sim_step=sim_step,
                          coupler=coupler, solver=_Solver(), board=_Board(), left=left, right=right,
                          joint_map=(dL, dR, names, "jaw", 0.0115))
    return ports, left, right


def test_the_joint_reads_are_t1_s_expressions_in_the_loop_s_joint_read():
    ports, _l, _r = _ports_for_test([], [])
    got = ports.read_joints()
    assert np.allclose(got.qL, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]) and np.allclose(got.qR, [0.31, 0.41, 0.51, 0.61, 0.71, 0.81, 0.91])
    assert got.gL == pytest.approx(0.46) and got.gR == pytest.approx(0.92)  # gears in radians


def test_the_tool_pose_is_asked_by_side_and_gets_that_arm():
    seen = []
    ports, left, right = _ports_for_test(seen, [])
    ports.tool_pose("left")
    ports.tool_pose("right")
    assert seen[0] is left and seen[1] is right


def test_the_board_pose_is_two_float_arrays_and_the_particles_are_the_solver_s():
    ports, _l, _r = _ports_for_test([], [])
    pos, quat = ports.board_pose()
    assert pos.dtype == float and np.allclose(pos, [0.1, 0.2, 0.3]) and np.allclose(quat, [0.0, 0.0, 0.0, 1.0])
    assert np.allclose(ports.particle_positions(), np.full((4, 3), 0.5))


def test_the_physics_step_of_the_ports_applies_the_targets_then_takes_the_step():
    apply_log = []
    ports, _l, _r = _ports_for_test([], apply_log)
    out = ports.physics_step(np.full(16, 2.0), 1, False)
    assert out.skipped is False and np.array_equal(apply_log[0], np.full(16, 2.0))


def test_the_capture_and_the_knife_pose_are_the_t1_closures_passed_through():
    ports, _l, _r = _ports_for_test([], [])
    assert ports.capture(with_convergence=False) == ({}, {}, {})
    assert np.allclose(ports.knife_pose()[0], np.zeros(3))


# ---- the press-off mode (V1, the first GPU run): the planned names run with no press, controller, gate or particle reads

V1_PHASES = ((0, "S0", 3), (1, "P1", 2), (2, "P2a", 2), (5, "R1", 2), (6, "R2", 2), (7, "R3", 3), (8, "R3b", 13), (9, "R4", 2),
             (11, "L5", 2))


def test_press_off_the_planned_names_run_and_the_cut_begins_once_at_the_first_r3b_step():
    result, _ = _run(V1_PHASES, None)
    names = result.tick_names
    assert names == ["S0"] * 3 + ["P1"] * 2 + ["P2a"] * 2 + ["R1"] * 2 + ["R2"] * 2 + ["R3"] * 3 + ["R3b"] * 13 + ["R4"] * 2 + ["L5"] * 2
    first = K.r3b_first_step(names)
    assert result.begin_cut_flags.count(True) == 1 and result.begin_cut_commanded_step == first
    assert result.begin_cut_observed_steps == [first]  # the coupling reports the one cut
    assert K.r3b_cut_window(names, 0.030) == (first, first + 120 - 1, True)  # 10 descent ticks at 30 mm/s
    assert K.r3b_cut_window(names, 0.075).last == first + 48 - 1  # 4 descent ticks at 75 mm/s


def test_press_off_nothing_stops_the_run_and_no_press_is_observed_or_gated():
    result, _ = _run(V1_PHASES, None)
    assert (result.stopped, result.stop_source, result.ended_by) == (None, None, None)
    assert result.press_end is None and result.gate is None
    assert result.phases_run == [name for _code, name, _n in V1_PHASES]
    assert result.ticks == sum(n for _c, _nm, n in V1_PHASES)


def test_press_off_reads_no_particles_and_takes_no_reference():
    result, _ = _run(V1_PHASES, None)
    assert result.particles.arrays()["ticks"].size == 0  # no P2b, so no window
    assert result.particles.reference()["ref_tick"] is None  # no P2s, so no reference


def test_a_bundle_with_no_driver_is_the_same_as_no_press():
    bundle = EL.PressBundle(driver=None, frame="kitchen", left_gear=0.7, right_gear=2.2028, guard_ticks=5)
    result, _ = _run(V1_PHASES, bundle)
    assert result.stopped is None and result.tick_names[0] == "S0" and result.ticks == 31


def test_a_press_phase_with_no_press_is_refused():
    with pytest.raises(EL.LoopError, match="PRESS"):
        _run(((12, "PRESS", None),), None)


# ---- the V1 plan: every planned phase runs as planned (the press leg too: P2s, P2b, P4 are whole phases), with no press

def _plan_v1():
    import t2_layout as L
    if not Path(L.PLAN_BOTH).exists():
        pytest.skip("plan_both is not here")
    return L.load_plan_rows(64, "top")


def test_the_plan_phases_are_the_plan_s_names_as_runs_and_their_rows_are_the_plan_s():
    rows, names = _plan_v1()
    phases = EL.plan_phases(names)
    assert [name for _c, name, _n in phases] == ["S0", "P1", "P2a", "P2s", "P2b", "P4", "R1", "R2", "R3", "R3b", "R4", "L5"]
    assert sum(n for _c, _nm, n in phases) == len(names) == 158
    prow = EL.plan_rows(rows, names)
    assert np.array_equal(np.vstack([prow[c][1] for c, _nm, _n in phases]), rows)  # the phases' rows, in order, are the plan's
    assert all(np.array_equal(prow[c][0], prow[c][1]) and not prow[c][2].any() for c, _nm, _n in phases)  # clean = exec, dart zero


def test_the_v1_plan_runs_with_no_press_and_its_tick_names_and_targets_are_the_plan_s():
    rows, names = _plan_v1()
    phases = EL.plan_phases(names)
    result, _ = _run(phases, None, rows=EL.plan_rows(rows, names))
    assert result.stopped is None and result.ended_by is None
    assert result.phases_run == [name for _c, name, _n in phases]
    assert result.tick_names == list(names)
    assert np.array_equal(np.array([r["action_exec"] for r in result.records]), rows)
    first = K.r3b_first_step(names)
    assert first == 1105 and result.begin_cut_commanded_step == first
    assert K.r3b_cut_window(result.tick_names, 0.030) == (1105, 1224, True)


def test_the_ports_put_the_joints_read_after_each_step_on_its_result():
    ports, _l, _r = _ports_for_test([], [])
    out = ports.physics_step(np.zeros(16), 1, False)
    expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.46, 0.31, 0.41, 0.51, 0.61, 0.71, 0.81, 0.91, 0.92])
    assert np.allclose(out.q16, expected, rtol=0.0, atol=1e-12)  # the command's layout: left 7, left gear, right 7, right gear


def test_v1_plan_gives_the_plan_s_phases_and_rows_at_30_mm_per_s_and_a_rebuilt_r3b_at_75():
    import elrobot_kin as ek
    import t2_knife_path as KP
    import t2_layout as L
    if not Path(L.PLAN_BOTH).exists() or not Path(KP.KNIFE_FRAME).exists():
        pytest.skip("the plan or the knife frame is not on this machine")
    robot, T = ek.Robot(), KP.load_t_knife()
    rows, names = L.load_plan_rows(64, "top")
    phases, prow = EL.v1_plan(robot, T)
    assert phases == EL.plan_phases(names) and np.array_equal(np.vstack([prow[c][1] for c, _n, _k in phases]), rows)
    phases75, prow75 = EL.v1_plan(robot, T, v_cut_m_s=0.075)
    assert [n for _c, n, _k in phases75].count("R3b") == 1 and dict((n, k) for _c, n, k in phases75)["R3b"] == 7  # 4 descent + 3 hold
    assert sum(k for _c, _n, k in phases75) == 152


def test_v1_rows_are_the_rows_v1_plan_takes_its_phases_from():
    import elrobot_kin as ek
    import t2_knife_path as KP
    import t2_layout as L
    if not Path(L.PLAN_BOTH).exists() or not Path(KP.KNIFE_FRAME).exists():
        pytest.skip("the plan or the knife frame is not on this machine")
    robot, T = ek.Robot(), KP.load_t_knife()
    rows, names = EL.v1_rows(robot, T)
    phases, prow = EL.v1_plan(robot, T)
    assert phases == EL.plan_phases(names) and np.array_equal(np.vstack([prow[c][1] for c, _n, _k in phases]), rows)
    assert len(names) == rows.shape[0] == 158 and rows.shape[1] == 16
