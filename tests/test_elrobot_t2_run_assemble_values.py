# SPDX-License-Identifier: Apache-2.0
"""The RunState that t2_run_assemble.assemble_run_state makes from a loop result, checked element by element: every per-step array against the
values its steps were given, with distinct known values (a force that is not the applied force, capped and not capped, advanced and not, three
rest reasons, press load centres in metres, plate yaws, several cut steps, and skipped steps between the measured ones).

The expected arrays are written from the formulas that gave the steps their values, not from the assembly's own functions, so an assembly that
swaps, scales or drops a value fails here. The loop is built by hand (the LoopResult the assembly reads), so the stop is a known one.
"""

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_episode_loop as EL  # noqa: E402
import t2_physics_step as PS  # noqa: E402
import t2_run_assemble as A  # noqa: E402
import t2_run_state as RS  # noqa: E402
from t2_synthetic_run import synthetic  # noqa: E402

N = 144  # 12 ticks of 12 physics steps; the synthetic run's tick names
TICK_NAMES = ["P2b"] * 3 + ["R3b"] * 7 + ["L5"] * 2
SKIPPED = (10, 11, 40)  # 1-based steps the coupler skipped (no wrench, no reaction)
CUT_STEPS = (37, 45)  # 1-based steps where the coupling reports the cut (several: the first one is the observed begin)
REST = ("", "not_near", "near")  # three rest reasons, one per step by its index
STOPPED = "gate"


def _step(s):
    """The step's values, from its 1-based number s. Every value is distinct for distinct s."""
    if s in SKIPPED:
        return PS.SkippedStep(pose_error=dict(tool="knife", tools=["knife"], t=0.0, after_steps=s - 1), count=1)
    force = np.array([0.1 * s, -0.01 * s, 1.0 + 0.001 * s])
    return SimpleNamespace(
        force=force, force_applied=np.array([0.5 * force[0] + 0.25, -0.5 * force[1], 2.0 + force[2]]),
        moment=np.array([0.2 * s, 0.3, -0.4]), moment_applied=np.array([-0.2 * s, 0.7, 0.9]),
        capped=s % 3 == 0, advanced=s % 4 != 0, wall_s=0.001 * s, rest_reason=REST[s % 3],
        press_force=np.array([0.0, 0.0, 0.5 + 0.01 * s]), press_moment=np.array([s, 2.0 * s, 3.0 * s]),
        press_load_centre=np.array([0.001 * s, -0.002 * s]), plate_pose=None, cut=0 if s in CUT_STEPS else None, skipped=False)


def _plate(s):
    return SimpleNamespace(centre=np.array([0.01 * s, 0.02, 0.03]), yaw=0.1 * s)


def _probe_row(s):
    """The probe's record of step s: measured (its minimum 0.3 mm times s, the part s mod 5, a time of 1 ms times s, the builds s // 10), skipped
    (no call, no time), or raised (NaN, part -1, a time)."""
    if s in SKIPPED:
        return EL.ParticleProbeStep(min_m=float("nan"), part=-1, seconds=None, rebuilds=s // 10, bolster_m=None)
    if s == RAISED:
        return EL.ParticleProbeStep(min_m=float("nan"), part=-1, seconds=0.002, rebuilds=s // 10, bolster_m=float("nan"))
    return EL.ParticleProbeStep(min_m=0.0003 * s, part=s % 5, seconds=0.001 * s, rebuilds=s // 10, bolster_m=0.0005 * s)


RAISED = 20  # the 1-based step whose probe call raised
R3B_LO, R3B_HI = 37, 120  # the R3b phase of the fake plan (ticks 3 to 9)


def _loop(probes=True):
    steps = [_step(s) for s in range(1, N + 1)]
    plates = [None if s in SKIPPED else _plate(s) for s in range(1, N + 1)]
    records = [{"board": np.array([0.1 * t, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])} for t in range(N // 12)]
    cut_steps = [i for i, r in enumerate(steps, start=1) if getattr(r, "cut", None) is not None]
    return EL.LoopResult(stopped=STOPPED, stop_source="gate", phases_run=["P2b", "R3b", "L5"], ticks=N // 12, tick_names=list(TICK_NAMES),
                         records=records, steps=steps, plate_poses=plates, begin_cut_flags=[], begin_cut_commanded_step=CUT_STEPS[0],
                         begin_cut_observed_steps=cut_steps, record_errors={},
                         probes=[_probe_row(s) for s in range(1, N + 1)] if probes else [])


def _facts():
    base = synthetic()
    return {f.name: getattr(base, f.name) for f in dataclasses.fields(RS.RunState)
            if getattr(base, f.name) is not RS.UNSET and f.name not in A.LOOP_FIELDS}


def _measured(s):
    return s not in SKIPPED


def _nan_row(n):
    return np.full(n, np.nan)


def test_the_force_and_the_moment_arrays_are_the_measured_values_not_the_applied_ones_element_by_element():
    run = A.assemble_run_state(_loop(), _facts())
    force = np.array([[0.1 * s, -0.01 * s, 1.0 + 0.001 * s] if _measured(s) else [np.nan] * 3 for s in range(1, N + 1)])
    applied = np.array([[0.5 * 0.1 * s + 0.25, 0.5 * 0.01 * s, 2.0 + 1.0 + 0.001 * s] if _measured(s) else [np.nan] * 3
                        for s in range(1, N + 1)])
    moment = np.array([[0.2 * s, 0.3, -0.4] if _measured(s) else [np.nan] * 3 for s in range(1, N + 1)])
    moment_applied = np.array([[-0.2 * s, 0.7, 0.9] if _measured(s) else [np.nan] * 3 for s in range(1, N + 1)])
    np.testing.assert_allclose(run.knife_force_meas_N, force, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(run.knife_force_applied_N, applied, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(run.knife_moment_meas_Nm, moment, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(run.knife_moment_applied_Nm, moment_applied, rtol=0, atol=1e-12, equal_nan=True)
    assert not np.allclose(run.knife_force_meas_N[~np.isnan(run.knife_force_meas_N[:, 0])],
                           run.knife_force_applied_N[~np.isnan(run.knife_force_applied_N[:, 0])])  # the two are not the same numbers


def test_capped_and_advanced_flags_are_the_steps_own_flags_element_by_element():
    run = A.assemble_run_state(_loop(), _facts())
    capped = np.array([(1.0 if s % 3 == 0 else 0.0) if _measured(s) else np.nan for s in range(1, N + 1)])
    advanced = np.array([(1.0 if s % 4 != 0 else 0.0) if _measured(s) else np.nan for s in range(1, N + 1)])
    np.testing.assert_array_equal(run.knife_capped, capped)
    np.testing.assert_array_equal(run.step_advanced, advanced)
    assert set(np.unique(run.knife_capped[~np.isnan(run.knife_capped)])) == {0.0, 1.0}  # both values occur


def test_the_rest_reason_of_each_step_is_its_own_string_and_a_skipped_step_has_none():
    run = A.assemble_run_state(_loop(), _facts())
    expected = [REST[s % 3] if _measured(s) else "" for s in range(1, N + 1)]
    assert list(run.step_rest_reason) == expected
    assert len(set(expected)) == 3


def test_the_press_load_centre_is_in_millimetres_of_the_metres_the_step_gave():
    run = A.assemble_run_state(_loop(), _facts())
    expect = np.array([[s, -2.0 * s] if _measured(s) else [np.nan, np.nan] for s in range(1, N + 1)])  # 0.001 m a step is 1 mm
    np.testing.assert_allclose(run.press_load_centre_step_mm, expect, rtol=0, atol=1e-9, equal_nan=True)


def test_the_press_force_and_moment_are_the_steps_values():
    run = A.assemble_run_state(_loop(), _facts())
    pf = np.array([[0.0, 0.0, 0.5 + 0.01 * s] if _measured(s) else [np.nan] * 3 for s in range(1, N + 1)])
    pm = np.array([[s, 2.0 * s, 3.0 * s] if _measured(s) else [np.nan] * 3 for s in range(1, N + 1)])
    np.testing.assert_allclose(run.press_force_step_N, pf, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(run.press_moment_step_Nm, pm, rtol=0, atol=1e-12, equal_nan=True)


def test_the_plate_centre_and_yaw_are_per_step_and_a_plate_less_step_is_nan():
    run = A.assemble_run_state(_loop(), _facts())
    yaw = np.array([0.1 * s if _measured(s) else np.nan for s in range(1, N + 1)])
    centre = np.array([[0.01 * s, 0.02, 0.03] if _measured(s) else [np.nan] * 3 for s in range(1, N + 1)])
    np.testing.assert_allclose(run.plate_yaw_rad, yaw, rtol=0, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(run.plate_centre_m, centre, rtol=0, atol=1e-12, equal_nan=True)
    assert np.nanmax(np.abs(run.plate_yaw_rad)) > 1.0  # the yaws are not zero


def test_the_stop_and_the_first_observed_cut_come_from_the_loop():
    run = A.assemble_run_state(_loop(), _facts())
    assert run.stopped == STOPPED and run.stop_source == "gate"
    assert run.begin_cut_observed_step == CUT_STEPS[0]  # the first of the cut steps, not the last
    assert run.begin_cut_commanded_step == CUT_STEPS[0]


def test_the_board_pose_of_each_tick_is_the_loop_s_board_row():
    run = A.assemble_run_state(_loop(), _facts())
    expect = np.array([[0.1 * t, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for t in range(N // 12)])
    np.testing.assert_allclose(run.board_pose_tick, expect, rtol=0, atol=1e-12)


def test_the_particle_minimum_is_in_mm_per_step_and_nan_where_the_step_is_unmeasured():
    run = A.assemble_run_state(_loop(), _facts())
    expect = np.array([1000.0 * 0.0003 * s if (_measured(s) and s != RAISED) else np.nan for s in range(1, N + 1)])
    np.testing.assert_allclose(run.vis_particle_min_step_mm, expect, rtol=0, atol=1e-9, equal_nan=True)
    assert np.isnan(run.vis_particle_min_step_mm[RAISED - 1])  # a raised probe is not a value


def test_the_probe_times_are_the_calls_times_and_a_skipped_step_adds_none_and_the_builds_are_the_last_count():
    run = A.assemble_run_state(_loop(), _facts())
    expect_seconds = [0.001 * s if s != RAISED else 0.002 for s in range(1, N + 1) if s not in SKIPPED]
    assert run.vis_particle_probe_seconds == expect_seconds
    assert len(run.vis_particle_probe_seconds) == N - len(SKIPPED)
    assert run.vis_particle_probe_rebuilds == N // 10  # the cumulative count of the last call


def test_without_a_probe_the_particle_keys_are_left_out():
    run = A.assemble_run_state(_loop(probes=False), _facts())
    assert run.vis_particle_min_step_mm is RS.UNSET and run.vis_particle_probe_seconds is RS.UNSET
    assert run.vis_particle_probe_rebuilds is RS.UNSET
    assert run.bolster_clearance_step_mm is RS.UNSET  # no probe, no bolster clearance: V1's 7a is then INCONCLUSIVE


def test_a_run_that_starts_in_r3b_has_no_pre_cut_window():
    """The pre-cut window is the steps before the R3b phase: a plan whose first phase is R3b has none, so the key is absent (not an empty window)."""
    import t2_run_assemble as AS
    windows = AS.run_windows(["R3b"] * 3, 0.075)
    assert "pre_cut_window" not in windows
    assert windows["r3b_phase_window"] == (1, 36)


def test_the_mpm_step_time_is_the_solver_clock_of_each_advanced_step_and_nan_otherwise():
    """V1 6a reads the solver's own step time (the coupling's wall_s, which times the MPM advance only). A step the solver did not advance has no
    MPM time (NaN); a skipped step has none; the probe's time is not in it (the probe runs after the physics step)."""
    run = A.assemble_run_state(_loop(), _facts())
    expect = np.array([1000.0 * 0.001 * s if (_measured(s) and s % 4 != 0) else np.nan for s in range(1, N + 1)])
    np.testing.assert_allclose(run.mpm_step_wall_ms, expect, rtol=0, atol=1e-9, equal_nan=True)
    probe_seconds = np.array([0.001 * s for s in range(1, N + 1) if s not in SKIPPED])
    assert not np.allclose(np.nanmedian(run.mpm_step_wall_ms), np.median(probe_seconds) * 1000.0)  # not the probe's time


def test_the_bolster_clearance_is_the_probe_s_bolster_value_in_mm_at_every_measured_step():
    """The bolster clearance per step [mm] is the probe's bolster value at every loop step: 7a judges the episode's minimum, so the R3b window is not
    a mask here. Only the steps the loop could not measure (a skipped step, a raised probe) are NaN. Values outside R3b are finite: a mask that
    kept R3b alone would make every episode unmeasured for 7a."""
    run = A.assemble_run_state(_loop(), _facts())
    expect = np.array([1000.0 * 0.0005 * s if (_measured(s) and s != RAISED) else np.nan for s in range(1, N + 1)])
    np.testing.assert_allclose(run.bolster_clearance_step_mm, expect, rtol=0, atol=1e-9, equal_nan=True)
    assert np.isfinite(run.bolster_clearance_step_mm[0]) and np.isfinite(run.bolster_clearance_step_mm[R3B_HI])  # outside R3b too
    assert np.isnan(run.bolster_clearance_step_mm[RAISED - 1]) and np.isnan(run.bolster_clearance_step_mm[SKIPPED[0] - 1])
