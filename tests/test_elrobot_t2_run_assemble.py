# SPDX-License-Identifier: Apache-2.0
"""The CPU path from the episode loop to a verdict (scripts/elrobot/twoarm/t2_run_assemble.py): fake ports drive run_episode_loop, the
loop's result becomes a RunState (t2_run_assemble.assemble_run_state), the record is built (t2_record.build_episode_record) and the V1 verdict
is read from it (t2_v1_judge.episode_verdict, expected_steps = the planned ticks times 12). No GPU, no OmniGibson.

The runner's facts that only the simulator gives (the cameras, the sha256s, the solver's end state, the probe's times) are the synthetic run's
(tests/t2_synthetic_run.py, coder 1's builder); the loop's values are the loop's. The verdict is PASS or FAIL, never INCONCLUSIVE, for the clean
run, and FAIL with the sim_blown item for a run whose coupler skipped a step.
"""

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_episode_loop as EL  # noqa: E402
import t2_physics_step as PS  # noqa: E402
import t2_record as R  # noqa: E402
import t2_run_assemble as A  # noqa: E402
import t2_run_state as RS  # noqa: E402
import t2_v1_judge as J  # noqa: E402
from t2_synthetic_run import synthetic  # noqa: E402

PHASES = [("P2b", "P2b", 3), ("R3b", "R3b", 7), ("L5", "L5", 2)]  # 12 ticks, the synthetic run's tick names
EXPECTED_STEPS = 144  # the planned physics steps: 12 ticks of 12
R3B_FIRST, R3B_LAST = 37, 120  # 1-based physics steps of the R3b phase (ticks 3..9)
CUT_FORCE_N = 0.12


class LoopWorld:
    """The loop's ports with a knife force of CUT_FORCE_N along z in the R3b steps, zero elsewhere. A step in ``skip_steps`` gives the coupler's
    skipped result instead (a pose that is not finite)."""

    def __init__(self, scale=1.0, skip_steps=()):
        self.scale = scale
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
        if step in self.skip_steps:
            return PS.SkippedStep(pose_error=dict(tool="knife", tools=["knife"], t=0.0, after_steps=step - 1), count=1)
        in_cut = R3B_FIRST <= step <= R3B_LAST
        force = np.array([0.0, 0.0, self.scale * CUT_FORCE_N if in_cut else 0.0])
        plate = SimpleNamespace(centre=np.array([0.0, 0.0, 0.0105 + 1e-6 * step]), yaw=0.0)
        return SimpleNamespace(force=force, force_applied=force.copy(), moment=np.zeros(3), moment_applied=np.zeros(3), capped=False,
                               advanced=True, wall_s=0.002, rest_reason="", press_force=np.array([0.0, 0.0, 0.5]), press_moment=np.zeros(3),
                               press_load_centre=np.zeros(2), plate_pose=plate, cut=0 if begin_cut else None, skipped=False)


def _rows():
    rows = {}
    for code, _name, n in PHASES:
        clean = np.array([np.full(16, i + 1.0) for i in range(n)])
        rows[code] = (clean, clean.copy(), np.zeros((n, 16)))
    return rows


def stand_in_probe(step, result):
    """A probe stand-in with the bolster value V1's 7a needs (the V1 runner gives the real closed probe the bolster names): a clearance of 3 mm
    at every measured step, so the bolster item is checked and passes. Its particle minimum is the step's own."""
    return (0.002, 0, 1, 0.003)


def run_loop(**world_kw):
    world = LoopWorld(**world_kw)
    return EL.run_episode_loop(PHASES, _rows(), world.ports(probe_step=stand_in_probe), None, start_target=np.zeros(16))


def runner_facts():
    """The runner's facts: every RunState field of the synthetic run that the loop does not give, with the values coder 1's passing episodes
    set (the blade's low over the board 0.5 mm; the small piece as thick as the slice, 5 mm, along its thinnest axis too; a 50 mm block, the
    height the finish reads for the same clean block in test_elrobot_t2_piece_8g_finish). They are stand-ins for the simulator's."""
    base = synthetic(blade_min_z_mm=np.full(EXPECTED_STEPS, 0.5), small_piece_thickness_mm=5.0, small_piece_pca_thickness_mm=5.0,
                     block_height_mm=50.0)
    return {f.name: getattr(base, f.name) for f in dataclasses.fields(RS.RunState)
            if getattr(base, f.name) is not RS.UNSET and f.name not in A.LOOP_FIELDS}


def build(loop, facts=None):
    run = A.assemble_run_state(loop, runner_facts() if facts is None else facts)
    ep, arr = R.build_episode_record(run)
    return run, ep, arr


def references(arr, speed=0.03):
    med = J.window_median_force(arr["knife_force_meas_N"], R3B_FIRST - 1, R3B_LAST - 1)
    # the reference is run on the episode's cut plane (4.3판 §2b): the synthetic run's plane, 0.1223 m
    return {J.speed_key(speed): {"ref_med": med, "ref_max": float(np.max(np.abs(arr["knife_force_meas_N"]))),
                                  "window_steps": [R3B_FIRST, R3B_LAST], "speed_m_s": J.speed_key(speed), "plane_y_arg_m": 0.1223}}


def expected_of(ep):
    return {key: ep["solver"][key] for key in ("knife", "config", "coupling", "plate")}


def _item(out, name):
    return next(row for row in out["items"] if row["item"] == name)


def test_a_clean_loop_run_gives_a_record_and_a_pass_verdict():
    loop = run_loop()
    run, ep, arr = build(loop)
    assert run.n_steps == EXPECTED_STEPS and run.tick_names == [name for _c, name, n in PHASES for _ in range(n)]
    assert run.begin_cut_commanded_step == R3B_FIRST and run.begin_cut_observed_step == R3B_FIRST
    assert run.stopped is None and run.coupling_blown is False
    force = arr["knife_force_meas_N"]
    assert np.allclose(force[R3B_FIRST - 1:R3B_LAST, 2], CUT_FORCE_N) and np.allclose(force[:R3B_FIRST - 1], 0.0)
    out = J.episode_verdict(ep, arr, references(arr), expected_of(ep), EXPECTED_STEPS)
    assert out["verdict"] == J.PASS, out["reason"]


def test_a_pose_error_in_the_loop_reaches_the_record_as_sim_blown_and_fails_item_2():
    loop = run_loop(skip_steps=(140,))  # in the last tick: the run still has its 144 steps, so the runner's fixed windows fit
    assert loop.ended_by == "pose_error" and loop.pose_error is not None and loop.stopped is None
    assert len(loop.steps) == EXPECTED_STEPS
    run, ep, arr = build(loop)
    assert run.coupling_blown is True and run.ended_by == "pose_error"
    clean_arr = build(run_loop())[2]
    out = J.episode_verdict(ep, arr, references(clean_arr), expected_of(ep), EXPECTED_STEPS)
    assert out["verdict"] == J.FAIL
    assert _item(out, "2")["status"] == J.FAIL


def test_a_knife_force_ten_times_the_reference_fails_the_force_item():
    clean_arr = build(run_loop())[2]
    run, ep, arr = build(run_loop(scale=10.0))
    out = J.episode_verdict(ep, arr, references(clean_arr), expected_of(ep), EXPECTED_STEPS)
    assert out["verdict"] == J.FAIL
    assert _item(out, "3")["status"] == J.FAIL


def test_a_fact_that_the_loop_gives_is_refused():
    loop = run_loop()
    facts = runner_facts()
    facts["stopped"] = "gate"  # the loop's own field: the facts must not set it
    with pytest.raises(ValueError, match="the loop gives these fields"):
        A.assemble_run_state(loop, facts)


def test_a_skipped_step_is_nan_in_its_arrays_and_has_no_rest_reason():
    loop = run_loop(skip_steps=(50,))
    arrays = A.step_arrays(loop.steps)
    assert np.isnan(arrays["knife_force_meas_N"][49]).all() and arrays["step_rest_reason"][49] == ""
    assert np.isfinite(arrays["knife_force_meas_N"][48]).all()


def fit_facts(facts, n_steps):
    """The runner's facts trimmed to a run of n_steps physics steps: the per-step and per-tick arrays cut to the run's length, and any window
    or list that reaches past it dropped (the run never reached it). The edge sag is one group: if its window goes past the run, its reference
    and rows go too. The runner gives the same for a run that stopped early."""
    t = n_steps // 12
    edge_group = {"edge_sag_ref", "edge_sag_z_tick", "edge_sag_window_ticks", "edge_sag_gate_rows"}
    edge_past = facts.get("edge_sag_window_ticks") is not None and facts["edge_sag_window_ticks"][1] >= t
    out = {}
    for f in dataclasses.fields(RS.RunState):
        if f.name not in facts or f.name in A.LOOP_FIELDS or (edge_past and f.name in edge_group):
            continue
        v = facts[f.name]
        axis, dtype = f.metadata.get("axis"), f.metadata.get("dtype")
        if axis == "step" and isinstance(v, np.ndarray):
            v = v[:n_steps]
        elif axis == "tick" and isinstance(v, np.ndarray):
            v = v[:t]
        elif dtype == "pair" and v is not None and v[1] > n_steps:
            continue
        elif dtype == "tickpair" and v is not None and v[1] >= t:
            continue
        elif f.name == "edge_sag_gate_rows":
            v = [row for row in v if row < t]
        elif f.name == "camera_stats":  # one frame and one bad flag per tick, as the cameras ran
            v = {cam: dict(d, frames=t, bad_tick_flags=np.asarray(d["bad_tick_flags"])[:t]) for cam, d in v.items()}
        out[f.name] = v
    if "visual_window" not in out:
        out.pop("visual_window_end", None)
    return out


def assemble_truncated(loop, v_cut=0.075):
    facts = fit_facts(runner_facts(), loop.ticks * 12)
    facts["v_cut_m_s"] = v_cut
    return A.assemble_run_state(loop, facts)


def test_a_pose_error_in_the_last_tick_leaves_the_windows_of_the_full_run():
    full = assemble_truncated(run_loop())  # the same cut speed for both: the descent's length follows from it
    last = assemble_truncated(run_loop(skip_steps=(140,)))
    assert last.n_steps == full.n_steps == EXPECTED_STEPS
    assert last.r3b_phase_window == full.r3b_phase_window == (R3B_FIRST, R3B_LAST)
    assert last.r3b_descent_window == full.r3b_descent_window and last.r3b_descent_complete == full.r3b_descent_complete
    assert last.pre_cut_window == full.pre_cut_window == (1, R3B_FIRST - 1)


def test_a_pose_error_inside_r3b_ends_the_windows_at_the_last_executed_step():
    run = assemble_truncated(run_loop(skip_steps=(50,)))  # the loop stops after tick 4: R3b ran in ticks 3 and 4 (steps 37 to 60)
    assert run.n_steps == 60
    assert run.r3b_phase_window == (R3B_FIRST, 60)
    assert run.r3b_descent_window == (R3B_FIRST, 60) and run.r3b_descent_complete is False  # the descent is not complete
    assert run.pre_cut_window == (1, R3B_FIRST - 1)


def test_a_run_that_never_reaches_r3b_has_no_r3b_windows():
    run = assemble_truncated(run_loop(skip_steps=(20,)))  # the loop stops in tick 2 (P2b): no R3b tick
    assert run.n_steps == 24
    assert run.r3b_phase_window is RS.UNSET and run.r3b_descent_window is RS.UNSET
    assert run.r3b_descent_complete is RS.UNSET and run.pre_cut_window is RS.UNSET


def test_the_windows_are_not_taken_from_the_runner_s_facts():
    facts = runner_facts()
    facts["r3b_phase_window"] = (1, 2)
    with pytest.raises(ValueError, match="the loop gives these fields"):
        A.assemble_run_state(run_loop(), facts)
