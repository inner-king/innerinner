# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The V1 force verdict (scripts/elrobot/twoarm/t2_v1_judge.py; V1_JUDGE_PREREG_ko.md 4판, sha256 앞 16자 7342211722b40c64, §5; coder 1,
2026-11-15).

The reference numbers are checked against a copy of the reference file's window (tests/fixtures/t2_ref/, its SOURCE.md names the original
and its hash): always, with no skip. The skippable check reads the original when it is on this machine, to see that the copy is still its
copy. The verdict tests use synthetic records with known numbers.
"""

import functools, os
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_knife_geometry as K  # noqa: E402
import t2_v1_judge as J  # noqa: E402
import t2_record as R  # noqa: E402
import tofu_outcome_t2 as judge  # noqa: E402
import tofu_thresholds_t2 as TT  # noqa: E402
from t2_synthetic_run import N as RUN_N, T as RUN_T, synthetic  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "t2_ref" / "t2_ref_1_window.json"
ORIGINAL = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/knife_ratio_research2/runs_b8e7413/t2_ref_1.json'))
REF_MED = 0.12651480020046102
REF_MAX = 1.3044405600019018
N = 130
CONFIG = {"dx": 0.004, "particles_per_axis": 2, "side_margin": 0.02}  # a stand-in for SIM_CONFIG (the merged constants are tested later)
COUPLING = {"auto_cut": False, "cut_height": 0.003}
PLATE = {"half_u_m": 0.003, "half_v_m": 0.0094, "footprint": 1.0, "kappa": 2.0, "eta": 3.0, "mu": 0.5}


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _expected(plate=PLATE):
    return {"knife": K.as_record(), "config": CONFIG, "coupling": COUPLING, "plate": plate}


def _solver(expected, **changes):
    solver = {key: expected[key] for key in ("knife", "config", "coupling", "plate")}
    solver.update(changes)
    return solver


REF_PLANE = 0.1223  # the cut plane the reference run was made on (4.3판 §2b): the episodes here are cut on it
EXPECTED_STEPS = 144  # the plan's physics steps (12 ticks of 12 steps) in these synthetic episodes


def _episode(magnitudes, first, last, speed=0.075, gap=None, **solver_changes):
    """A record's episode.json and arrays for a force whose magnitude is ``magnitudes`` (one per physics step, along z). The two-arm gap is
    a passing one unless ``gap`` says otherwise."""
    mags = np.asarray(magnitudes, dtype=float)
    force = np.zeros((mags.size, 3))
    force[:, 2] = mags
    ep = {"r3b": {"first_step": first, "last_step": last}, "v_cut_m_s": speed, "cut_plane_solver_y_m": REF_PLANE,
          "solver": _solver(_expected(), **solver_changes),
          "two_arm_gap": gap if gap is not None else dict(min_mm=12.0, step=50, tick=4, phase="R3b", steps_measured=144,
                                                          steps_failed=0)}
    return ep, {"knife_force_meas_N": force}


def _refs(ref_med=1.0, speed=0.075):
    return {J.speed_key(speed): {"ref_med": ref_med, "ref_max": 2.0, "window_steps": [1, N], "speed_m_s": J.speed_key(speed),
                                 "plane_y_arg_m": REF_PLANE}}


# -- the reference: the pinned values, read from the copy --------------------------------------------------------


def test_the_reference_median_and_max_from_the_copy_are_the_pinned_values():
    ref = J.reference_from_result(_fixture(), 0.075)
    assert ref["ref_med"] == pytest.approx(REF_MED, abs=1e-9)
    assert ref["ref_max"] == pytest.approx(REF_MAX, abs=1e-9)
    assert ref["window_steps"] == [47, 94]


def test_the_copy_names_the_pinned_file_and_its_window_is_counted_from_one():
    fix = _fixture()
    assert fix["source_sha256"][:16] == J.REFERENCE_PINS_T22_RECORD[0.075]["sha256"][:16]
    assert fix["window_steps"] == [47, 94] and fix["window_max_step"] == 84 and fix["speed_m_s"] == 0.075
    assert len(fix["force_N"]) == N and all(len(row) == 3 for row in fix["force_N"])


@pytest.mark.skipif(not ORIGINAL.exists(), reason="the original reference file is not on this machine (the copy is checked by its hash)")
def test_the_copy_is_still_the_original_reference_when_the_original_is_here():
    raw = ORIGINAL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == J.REFERENCE_PINS_T22_RECORD[0.075]["sha256"]
    original = json.loads(raw)
    assert np.array_equal(np.asarray(original["force_N"], float), np.asarray(_fixture()["force_N"], float))


def test_a_reference_file_with_another_hash_is_an_error_not_a_verdict(tmp_path):
    copy = tmp_path / "t2_ref_1.json"
    copy.write_text(json.dumps(_fixture()), encoding="utf-8")  # the same numbers, a different file: not the pinned bytes
    with pytest.raises(J.ReferenceError, match="is not the pinned"):
        J.load_reference(copy, 0.075, J.REFERENCE_PINS_T22_RECORD[0.075]["sha256"])


def test_a_window_one_step_off_fails_the_reference_check():
    fix = dict(_fixture(), window_max_step=83)  # the maximum is at step 84 (1-based): a 0-based reading would say 83
    with pytest.raises(J.ReferenceError, match="maximum is at step 84"):
        J.reference_from_result(fix, 0.075)


def test_a_reference_for_another_speed_is_refused():
    with pytest.raises(J.ReferenceError, match="not 0.03"):
        J.reference_from_result(_fixture(), 0.03)


def test_a_one_step_off_reading_gives_another_median_than_the_pinned_one():
    mags = np.linalg.norm(np.asarray(_fixture()["force_N"], float), axis=1)
    assert float(np.median(mags[47:94])) != pytest.approx(REF_MED, abs=1e-9)  # 0-based: steps 48..94
    assert float(np.median(mags[46:95])) != pytest.approx(REF_MED, abs=1e-9)  # [first:last+1] of 0-based indices


# -- the window ------------------------------------------------------------------------------------------------


def test_the_median_is_over_the_window_counted_from_one_with_both_ends():
    mags = np.arange(1.0, N + 1)  # step s has |F| = s
    ep, arr = _episode(mags, 47, 94)
    assert J.window_median_force(arr["knife_force_meas_N"], 47, 94) == pytest.approx(np.median(np.arange(47.0, 95.0)))


def test_a_spike_outside_the_window_does_not_change_the_median():
    mags = np.full(N, 0.6)
    mags[94] = 50.0  # step 95, just after the window
    mags[46] = 50.0  # step 47 is inside: it must count (the window includes its first step)
    med = J.window_median_force(_episode(mags, 47, 94)[1]["knife_force_meas_N"], 47, 94)
    assert med == pytest.approx(0.6)  # one spike of 50 at the window's first step (counted), the spike after it ignored


def test_the_window_must_lie_inside_the_steps():
    with pytest.raises(ValueError, match="not inside"):
        J.window_median_force(np.zeros((N, 3)), 1, N + 1)


def test_a_nan_step_in_the_window_leaves_the_median_unknown_and_outside_it_does_not():
    mags = np.full(N, 1.0)
    mags[60] = np.nan
    arr = _episode(mags, 47, 94)[1]["knife_force_meas_N"]
    assert J.window_median_force(arr, 47, 94) is None
    assert J.window_median_force(arr, 1, 46) == pytest.approx(1.0)


# -- the verdict -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ratio, verdict", [(0.5, J.PASS), (2.0, J.PASS), (1.0, J.PASS), (0.49999, J.FAIL), (2.00001, J.FAIL),
                                            (0.1, J.FAIL), (10.0, J.FAIL)])
def test_the_pass_band_is_0_5_to_2_with_both_ends_in(ratio, verdict):
    ep, arr = _episode(np.full(N, ratio * 1.0), 47, 94)
    out = J.force_part(ep, arr, _refs(ref_med=1.0), _expected())
    assert out["verdict"] == verdict, out
    assert (out["reason"] is None) == (verdict == J.PASS)


def test_the_median_decides_not_the_mean():
    mags = np.full(N, 1.0)
    mags[80:82] = 100.0  # two spikes: the median is 1.0 (in the band), the mean is about 4 (outside it)
    ep, arr = _episode(mags, 47, 94)
    out = J.force_part(ep, arr, _refs(ref_med=1.0), _expected())
    assert out["verdict"] == J.PASS and out["F_med_N"] == pytest.approx(1.0)
    assert out["ratio"] == pytest.approx(1.0)


def test_an_unmeasured_median_is_inconclusive_not_measured():
    mags = np.full(N, 1.0)
    mags[50] = np.nan
    out = J.force_part(*_episode(mags, 47, 94), _refs(), _expected())
    assert out == {"verdict": J.INCONCLUSIVE, "reason": J.R_NOT_MEASURED, "window": [47, 94]}


def test_a_speed_without_a_reference_is_inconclusive_no_reference():
    out = J.force_part(*_episode(np.full(N, 1.0), 47, 94, speed=0.03), _refs(speed=0.075), _expected())
    assert out["verdict"] == J.INCONCLUSIVE and out["reason"] == J.R_NO_REFERENCE


def test_the_reference_is_looked_up_by_its_own_speed():
    refs = {**_refs(ref_med=1.0, speed=0.075), **_refs(ref_med=4.0, speed=0.03)}
    out = J.force_part(*_episode(np.full(N, 1.0), 47, 94, speed=0.03), refs, _expected())
    assert out["ratio"] == pytest.approx(0.25) and out["verdict"] == J.FAIL  # the 0.03 reference (4.0), not the 0.075 one (1.0)


def test_a_wrong_knife_is_a_fail_before_the_force_is_read_even_with_no_force():
    expected = _expected()
    wrong = dict(expected["knife"], half_length=0.09)
    ep, arr = _episode(np.full(N, np.nan), 47, 94, knife=wrong)
    out = J.force_part(ep, arr, _refs(), expected)
    assert out == {"verdict": J.FAIL, "reason": J.R_WRONG_KNIFE}


def test_a_wrong_knife_in_link_is_a_wrong_knife():
    expected = _expected()
    wrong = dict(expected["knife"], knife_in_link=[[1, 0, 0, 0.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    out = J.force_part(*_episode(np.full(N, np.nan), 47, 94, knife=wrong), _refs(), expected)
    assert out["reason"] == J.R_WRONG_KNIFE


@pytest.mark.parametrize("key, changes", [("config", {"dx": 0.0025}), ("coupling", {"auto_cut": True}), ("plate", None)])
def test_a_wrong_solver_setting_is_a_fail_before_the_force_is_read(key, changes):
    expected = _expected()
    if key == "plate":
        solver_changes = {"plate": None}
    else:
        solver_changes = {key: dict(expected[key], **changes)}
    out = J.force_part(*_episode(np.full(N, np.nan), 47, 94, **solver_changes), _refs(), expected)
    assert out["verdict"] == J.FAIL and out["reason"] == J.R_WRONG_CONFIG
    assert out["differing"] == [key]


def test_a_plate_that_should_be_there_and_is_not_is_a_wrong_solver_config():
    expected = _expected(plate=PLATE)
    out = J.force_part(*_episode(np.full(N, 1.0), 47, 94, plate=None), _refs(), expected)
    assert out["reason"] == J.R_WRONG_CONFIG and out["differing"] == ["plate"]


# -- the pair ----------------------------------------------------------------------------------------------------


def _good(**changes):
    """A full synthetic episode record that passes every item (its solver block is the expected one; the R3b force is its own reference), with
    its arrays. ``changes`` replace RunState fields by name."""
    values = {"blade_min_z_mm": np.full(RUN_N, 0.5), "small_piece_thickness_mm": 5.0, "small_piece_pca_thickness_mm": 5.0,
              "block_height_mm": 30.0}
    values.update(changes)
    return R.build_episode_record(synthetic(**values))


def _expected_of(ep):
    return {key: ep["solver"][key] for key in ("knife", "config", "coupling", "plate")}


@functools.lru_cache(maxsize=None)
def _baseline_refs():
    """The reference of the 0.03 m/s speed: the R3b median of the good episode's force (the same synthetic run, so it passes)."""
    _ep, arr = _good()
    med = J.window_median_force(arr["knife_force_meas_N"], 37, 120)
    return {J.speed_key(0.03): {"ref_med": med, "ref_max": 1.0, "window_steps": [37, 120], "speed_m_s": J.speed_key(0.03),
                                "plane_y_arg_m": REF_PLANE}}


def _pair_ep(kind):
    """A full episode of a pair: 'pass' (its force is the reference), 'fail' (ten times it) or 'inc' (one R3b step not measured)."""
    ep, arr = _good()
    force = arr["knife_force_meas_N"].copy()
    if kind == "fail":
        force = force * 10.0
    elif kind == "inc":
        force[49] = np.nan
    return ep, {**arr, "knife_force_meas_N": force}


def _gap_ep(value):
    """A full episode whose two-arm gap is ``value`` at every step."""
    return _good(two_arm_gap_step_mm=np.full(RUN_N, value))


@pytest.mark.parametrize("kinds, verdict", [
    (("pass", "pass"), J.PASS),
    (("pass", "inc"), J.INCONCLUSIVE),
    (("pass", "fail"), J.FAIL),
    (("inc", "fail"), J.FAIL),
    (("inc", "pass"), J.INCONCLUSIVE),
])
def test_the_pair_is_fail_then_inconclusive_then_pass(kinds, verdict):
    episodes = [_pair_ep(k) for k in kinds]
    out = J.v1_verdict(episodes, _baseline_refs(), _expected_of(episodes[0][0]), RUN_N)
    assert out["verdict"] == verdict
    assert (out["reason"] is None) == (verdict == J.PASS)


def test_a_pair_needs_at_least_one_episode():
    with pytest.raises(ValueError, match="at least one"):
        J.v1_verdict([], _baseline_refs(), {}, RUN_N)


def test_a_pair_reports_each_episode_and_the_reason_of_the_decisive_one():
    episodes = [_pair_ep("pass"), _pair_ep("fail")]
    out = J.v1_verdict(episodes, _baseline_refs(), _expected_of(episodes[0][0]), RUN_N)
    assert [row["verdict"] for row in out["episodes"]] == [J.PASS, J.FAIL]
    assert out["reason"] == J.R_RATIO and out["item"] == "3"


def test_a_pair_fails_when_one_episodes_gap_fails_though_its_force_passes():
    episodes = [_pair_ep("pass"), _gap_ep(9.0)]
    out = J.v1_verdict(episodes, _baseline_refs(), _expected_of(episodes[0][0]), RUN_N)
    assert out["verdict"] == J.FAIL and out["item"] == "5a" and out["reason"] == J.R_GAP_BELOW


def test_the_reference_of_the_copy_gives_a_pass_for_its_own_force():
    fix = _fixture()
    ref = dict(J.reference_from_result(fix, 0.075), plane_y_arg_m=REF_PLANE)  # the 22 mm copy, as a reference on the episode's plane
    force = np.asarray(fix["force_N"], float)
    full = np.zeros((N, 3))
    full[:, :] = force
    ep = {"r3b": {"first_step": 47, "last_step": 94}, "v_cut_m_s": 0.075, "cut_plane_solver_y_m": REF_PLANE, "solver": _solver(_expected())}
    out = J.force_part(ep, {"knife_force_meas_N": full}, {J.speed_key(0.075): ref}, _expected())
    assert out["verdict"] == J.PASS and out["ratio"] == pytest.approx(1.0, abs=1e-9)


# -- the recorded values (they do not decide) ---------------------------------------------------------------------


def _quat_x(deg):
    half = math.radians(deg) / 2
    return [math.sin(half), 0.0, 0.0, math.cos(half)]


def _quat_y(deg):
    half = math.radians(deg) / 2
    return [0.0, math.sin(half), 0.0, math.cos(half)]


def _rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0, 0.1], [math.sin(a), math.cos(a), 0, -0.2], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def test_an_unturned_knife_is_horizontal_and_its_plane_is_vertical():
    out = J.edge_tilt_record(np.tile([0.0, 0.0, 0.0, 1.0], (N, 1)), np.eye(4), 47, 94)
    assert out["edge_pitch_deg"]["median"] == pytest.approx(0.0, abs=1e-9)
    assert out["plane_tilt_deg"]["median"] == pytest.approx(0.0, abs=1e-9)


def test_a_knife_turned_about_x_tilts_its_plane_and_about_y_pitches_its_edge():
    rot_x = J.edge_tilt_record(np.tile(_quat_x(30.0), (N, 1)), np.eye(4), 47, 94)
    assert rot_x["plane_tilt_deg"]["median"] == pytest.approx(30.0, abs=1e-9)
    assert rot_x["edge_pitch_deg"]["median"] == pytest.approx(0.0, abs=1e-9)
    rot_y = J.edge_tilt_record(np.tile(_quat_y(20.0), (N, 1)), np.eye(4), 47, 94)
    assert rot_y["edge_pitch_deg"]["median"] == pytest.approx(20.0, abs=1e-9)
    assert rot_y["plane_tilt_deg"]["median"] == pytest.approx(0.0, abs=1e-9)


def test_the_tilt_does_not_change_when_the_solver_frame_turns_about_z():
    base = J.edge_tilt_record(np.tile(_quat_y(20.0), (N, 1)), np.eye(4), 47, 94)
    turned = J.edge_tilt_record(np.tile(_quat_y(20.0), (N, 1)), _rot_z(40.0), 47, 94)
    assert turned["edge_pitch_deg"]["median"] == pytest.approx(base["edge_pitch_deg"]["median"], abs=1e-9)


def test_a_frame_that_tilts_about_x_or_y_is_refused_for_the_tilt():
    bad = np.eye(4)
    bad[:3, :3] = [[1, 0, 0], [0, 0.9, -0.43], [0, 0.43, 0.9]]
    with pytest.raises(ValueError, match="about z only"):
        J.edge_tilt_record(np.tile([0.0, 0.0, 0.0, 1.0], (N, 1)), bad, 47, 94)


def test_an_unmeasured_quaternion_gives_a_none_statistic():
    quats = np.tile([0.0, 0.0, 0.0, 1.0], (N, 1))
    quats[60] = np.nan
    out = J.edge_tilt_record(quats, np.eye(4), 47, 94)
    assert out["edge_pitch_deg"] is None and out["plane_tilt_deg"] is None


def test_the_commanded_depth_is_h30_less_the_descent_so_far_at_the_end_of_each_step():
    assert J.commanded_depth_mm(47, 47, 0.075) == pytest.approx(30.0 - 0.075 * 1 / 120 * 1000)  # 29.375 mm, the first window step
    assert J.commanded_depth_mm(94, 47, 0.075) == pytest.approx(30.0 - 0.075 * 48 / 120 * 1000)
    assert J.commanded_depth_mm(60, 47, 0.03) == pytest.approx(30.0 - 0.03 * 14 / 120 * 1000)


def test_the_reference_files_descent_starts_where_the_depth_formula_starts():
    # the file's meta: its descent begins at t = 46/120 s, the start of step 47 (the window's first step): the same origin as the formula
    descent_start_s = _fixture()["meta_times_s"]["descent"][0]
    assert descent_start_s * 120 == pytest.approx(46.0)
    assert J.commanded_depth_mm(47, 47, 0.075) == pytest.approx(30.0 - 0.075 * (47 - 46) / 120 * 1000)


def test_a_tip_depth_peak_is_the_commanded_depth_at_its_step():
    mags = np.full(N, 0.1)
    mags[59] = 2.0  # step 60: a peak of at least half the window maximum
    force = np.stack([np.zeros(N), np.zeros(N), mags], axis=1)
    peaks = J.tip_depth_peaks(force, 47, 94, speed_m_s=0.03)
    assert [p["step"] for p in peaks] == [60]
    assert peaks[0]["depth_mm"] == pytest.approx(30.0 - 0.03 * 14 / 120 * 1000)


def test_the_reference_and_a_v1_record_with_the_same_window_and_speed_get_the_same_depths():
    fix = _fixture()
    ref_peaks = J.tip_depth_peaks(np.asarray(fix["force_N"], float), 47, 94, 0.075)
    v1_peaks = J.tip_depth_peaks(_episode(np.linalg.norm(np.asarray(fix["force_N"], float), axis=1), 47, 94)[1]["knife_force_meas_N"],
                                 47, 94, 0.075)
    assert ref_peaks == v1_peaks and ref_peaks  # one formula for both: the same peaks, the same depths


def test_the_old_p3_band_is_recorded_and_is_not_a_limit():
    assert J.P3_BAND_N == (0.028, 0.235)
    assert not hasattr(J, "P3_LIMIT_N") and not hasattr(J, "N3_HIGH_N")


def test_the_constants_are_the_prereg_ones():
    assert (J.PASS_LOW, J.PASS_HIGH) == (0.5, 2.0)
    assert J.PREREG_SHA256_16 == "415190d0f88a3797"  # 4.3판 (final)
    assert set(J.REFERENCE_PINS_T22_RECORD) == {0.075, 0.03}


# -- the expected constants: the real solver and coupling (after the merge with the coder 2 runner) ----------------


def test_the_expected_constants_are_the_t2_knife_and_the_solver_and_coupling_constants_without_a_plate():
    import dataclasses

    import t2_mpm_tofu as M

    exp = J.expected_constants(None)
    assert exp["knife"] == K.as_record()
    assert exp["config"] == dataclasses.asdict(M.SIM_CONFIG)
    assert exp["coupling"] == dict(M.COUPLING_PARAMS)
    assert exp["plate"] is None  # V1 has its press off: no plate is the expected value (the V2 plate comes later)


def test_a_real_cpu_solver_and_coupling_built_as_the_runner_builds_them_match_the_expected_constants():
    import t2_mpm_tofu as M

    sim = M.make_solver(K.T2_KNIFE, device="cpu")
    coupling = M.build_coupling(sim, np.eye(4), K.KNIFE_IN_LINK, plate=None)
    rec = M.solver_record(sim, coupling)
    solver = {"knife": {**rec["knife"], "knife_in_link": rec["knife_in_link"], "usd_sha256": K.USD_SHA256}, "config": rec["config"],
              "coupling": rec["coupling"], "plate": rec["plate"]}
    assert J.solver_mismatches(solver, J.expected_constants(None)) == []
    assert J.force_part({"solver": solver, "r3b": {"first_step": 47, "last_step": 94}, "v_cut_m_s": 0.075},
                             {"knife_force_meas_N": np.full((N, 3), np.nan)}, _refs(), J.expected_constants(None))["reason"] == \
        J.R_NOT_MEASURED  # the real knife, config, coupling and plate pass; the (unmeasured) force is then read


def test_a_solver_whose_config_differs_from_the_expected_one_is_named_in_the_mismatch():
    import t2_mpm_tofu as M

    sim = M.make_solver(K.T2_KNIFE, device="cpu")
    coupling = M.build_coupling(sim, np.eye(4), K.KNIFE_IN_LINK, plate=None)
    rec = M.solver_record(sim, coupling)
    config = dict(rec["config"], dx=0.0025)  # a solver at another grid spacing
    solver = {"knife": {**rec["knife"], "knife_in_link": rec["knife_in_link"], "usd_sha256": K.USD_SHA256}, "config": config,
              "coupling": rec["coupling"], "plate": rec["plate"]}
    assert J.solver_mismatches(solver, J.expected_constants(None)) == ["config"]


# -- the 30 mm/s reference (prereg 4.1판, §2) ----------------------------------------------------------------------

FIXTURE_30 = Path(__file__).resolve().parent / "fixtures" / "t2_ref" / "t2_ref_v030_window.json"
ORIGINAL_30 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/knife_ratio_research2/runs_b8e7413/t2_ref_v030.json'))
REF_30_MED = 0.09005843697822757
REF_30_MAX = 1.658163767100044


def _fixture30():
    return json.loads(FIXTURE_30.read_text(encoding="utf-8"))


def test_the_30mm_reference_median_and_max_from_the_copy_are_the_pinned_values():
    ref = J.reference_from_result(_fixture30(), 0.03)
    assert ref["ref_med"] == pytest.approx(REF_30_MED, abs=1e-9)
    assert ref["ref_max"] == pytest.approx(REF_30_MAX, abs=1e-9)
    assert ref["window_steps"] == [47, 166]


def test_the_30mm_copy_names_its_pinned_file_and_counts_its_window_from_one():
    fix = _fixture30()
    assert fix["source_sha256"] == J.REFERENCE_PINS_T22_RECORD[0.03]["sha256"]
    assert fix["window_steps"] == [47, 166] and fix["window_max_step"] == 125 and fix["speed_m_s"] == 0.03


def test_a_30mm_window_read_from_zero_or_one_step_off_is_not_the_pinned_median():
    mags = np.linalg.norm(np.asarray(_fixture30()["force_N"], float), axis=1)
    assert float(np.median(mags[46:166])) == pytest.approx(REF_30_MED, abs=1e-9)  # steps 47..166, counted from one
    assert float(np.median(mags[47:167])) == pytest.approx(0.08924195129274204, abs=1e-12)  # counted from zero: steps 48..167
    assert float(np.median(mags[46:167])) != pytest.approx(REF_30_MED, abs=1e-9)  # [first:last+1]


def test_a_30mm_window_one_step_off_fails_the_reference_check():
    with pytest.raises(J.ReferenceError, match="maximum is at step 125"):
        J.reference_from_result(dict(_fixture30(), window_max_step=124), 0.03)


def test_a_30mm_episode_is_judged_by_the_30mm_reference_and_passes_for_its_own_force():
    fix = _fixture30()
    refs = {J.speed_key(0.03): dict(J.reference_from_result(fix, 0.03), plane_y_arg_m=REF_PLANE)}
    force = np.asarray(fix["force_N"], float)
    ep = {"r3b": {"first_step": 47, "last_step": 166}, "v_cut_m_s": 0.03, "cut_plane_solver_y_m": REF_PLANE, "solver": _solver(_expected())}
    out = J.force_part(ep, {"knife_force_meas_N": force}, refs, _expected())
    assert out["verdict"] == J.PASS and out["ratio"] == pytest.approx(1.0, abs=1e-9)


def test_a_30mm_episode_three_times_the_reference_fails_on_its_own_reference():
    fix = _fixture30()
    refs = {J.speed_key(0.03): dict(J.reference_from_result(fix, 0.03), plane_y_arg_m=REF_PLANE)}
    force = 3.0 * np.asarray(fix["force_N"], float)
    ep = {"r3b": {"first_step": 47, "last_step": 166}, "v_cut_m_s": 0.03, "cut_plane_solver_y_m": REF_PLANE, "solver": _solver(_expected())}
    out = J.force_part(ep, {"knife_force_meas_N": force}, refs, _expected())
    assert out["verdict"] == J.FAIL and out["reason"] == J.R_RATIO and out["ratio"] == pytest.approx(3.0, abs=1e-9)


def test_a_reference_file_that_is_missing_is_an_error_not_no_reference(tmp_path):
    with pytest.raises(OSError):
        J.load_reference(tmp_path / "missing.json", 0.075, "0" * 64)


@pytest.mark.skipif(not ORIGINAL_30.exists(), reason="the original 30 mm/s reference is not on this machine (the copy is checked by its hash)")
def test_the_30mm_copy_is_still_the_original_when_the_original_is_here():
    raw = ORIGINAL_30.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == J.REFERENCE_PINS_T22_RECORD[0.03]["sha256"]
    assert np.array_equal(np.asarray(json.loads(raw)["force_N"], float), np.asarray(_fixture30()["force_N"], float))


# -- the tip-depth peaks: the threshold 0.5 x the window maximum, with its tie -------------------------------------


def test_only_the_peaks_at_or_above_half_the_window_maximum_are_listed_the_tie_included():
    mags = np.full(N, 0.1)
    mags[49] = 1.0    # step 50: the window maximum (itself a peak)
    mags[69] = 0.6    # step 70: 0.6 x the maximum, listed
    mags[79] = 0.5    # step 80: exactly half, listed (the threshold is at or above)
    mags[89] = 0.4    # step 90: 0.4 x the maximum, not listed
    force = np.stack([np.zeros(N), np.zeros(N), mags], axis=1)
    peaks = J.tip_depth_peaks(force, 47, 94, speed_m_s=0.03)
    assert [p["step"] for p in peaks] == [50, 70, 80]


def test_a_peak_just_below_half_the_window_maximum_is_not_listed():
    mags = np.full(N, 0.1)
    mags[49] = 1.0
    mags[69] = 0.4999999
    force = np.stack([np.zeros(N), np.zeros(N), mags], axis=1)
    assert [p["step"] for p in J.tip_depth_peaks(force, 47, 94, speed_m_s=0.03)] == [50]


# -- the two-arm gap verdict (V1_GAP_RULE_PREREG_ko.md) -----------------------------------------------------------


def _gap(min_mm, measured, failed, **extra):
    return dict(min_mm=min_mm, step=50, tick=4, phase="R3b", steps_measured=measured, steps_failed=failed, **extra)


def test_a_gap_of_12_mm_with_every_step_counted_passes():
    assert J.v1_gap_verdict(_gap(12.0, 144, 0), 144) == {"verdict": J.PASS, "reason": None, "min_mm": 12.0}


def test_the_limit_10_mm_passes_and_just_below_it_fails():
    assert J.v1_gap_verdict(_gap(10.0, 144, 0), 144)["verdict"] == J.PASS
    below = J.v1_gap_verdict(_gap(9.999, 144, 0), 144)
    assert below["verdict"] == J.FAIL and below["reason"] == J.R_GAP_BELOW


def test_a_failed_step_with_the_minimum_at_the_limit_is_inconclusive_and_below_it_fails():
    out = J.v1_gap_verdict(_gap(10.0, 143, 1), 144)
    assert out["verdict"] == J.INCONCLUSIVE and out["reason"] == J.R_STEPS_FAILED
    out = J.v1_gap_verdict(_gap(9.0, 143, 1), 144)
    assert out["verdict"] == J.FAIL and out["reason"] == J.R_GAP_BELOW


@pytest.mark.parametrize("gap", [None, {}, {"steps_measured": 144, "steps_failed": 0}, _gap(math.nan, 144, 0)])
def test_no_measured_minimum_is_inconclusive_not_measured(gap):
    out = J.v1_gap_verdict(gap, 144)
    assert out["verdict"] == J.INCONCLUSIVE and out["reason"] == J.R_NOT_MEASURED


def test_fewer_steps_than_the_plan_is_inconclusive_steps_missing():
    out = J.v1_gap_verdict(_gap(12.0, 100, 0), 144)  # an episode that ended early: 100 counted, the plan has 144
    assert out["verdict"] == J.INCONCLUSIVE and out["reason"] == J.R_STEPS_MISSING


def test_expected_steps_is_required_and_must_be_a_non_negative_int():
    with pytest.raises(TypeError):
        J.v1_gap_verdict(_gap(12.0, 144, 0))  # no default
    for bad in (True, 144.0, "144", -1):
        with pytest.raises(ValueError, match="expected_steps"):
            J.v1_gap_verdict(_gap(12.0, 144, 0), bad)


def test_the_planned_minimum_is_not_read_as_the_minimum():
    out = J.v1_gap_verdict(_gap(12.0, 144, 0, planned_min_mm=9.0, planned_step_min=20), 144)
    assert out["verdict"] == J.PASS  # the planned 9.0 is a record for the plan, not the judged value


def test_the_planned_limit_is_a_limit_on_the_measured_value_only():
    out = J.v1_gap_verdict(_gap(10.5, 144, 0, planned_min_mm=9.5), 144)
    assert out["verdict"] == J.PASS


# -- the episode: the force part and the gap part, both always given, and the pair (V1 scope item 5) ------------------


# -- the scope verdict on a full record (3판: items 1–7 and 8a–8h; the judge reads the record, the items read it too) -----------------

PREREG_SCOPE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/V1_SCOPE_VERDICT_PREREG_ko.md'))
PINNED_THRESHOLDS = {
    "knife_not_down_mm": 2.0, "board_dig_mm": -1.0, "board_moved_mm": 2.0, "knife_mount_drift_mm": 0.5, "knife_mount_drift_deg": 0.5,
    "press_slip_centroid_mm": 1.0, "press_slip_turn_deg": 1.0, "piece_fraction_min": 0.20, "thickness_tol_mm": 2.0,
    "ligament_max_mm": 0.0, "n_cuts_required": 1, "connected_pieces_required": 2, "visual_shell_mm": 0.0, "visual_particle_mm": 0.0,
    "bolster_clearance_mm": 0.0, "torque_at_cap_run_steps": 12, "camera_bad_frames_max": 0,
}
PRESS_KINDS = {"press_early_contact", "press_no_contact", "press_force_out_of_range", "press_off_face", "press_slip"}


def _scope(ep, arr, expected=None, steps=RUN_N):
    expected = _expected_of(ep) if expected is None else expected
    return J.episode_verdict(ep, arr, _baseline_refs(), expected, steps)


def _row(out, item):
    return next(row for row in out["items"] if row["item"] == item)


def _run_of(n):
    """A torque-at-cap run of ``n`` steps, starting at step 21 (index 20), as the synthetic run's own run starts."""
    return np.array([1.0 if 20 <= i < 20 + n else 0.0 for i in range(RUN_N)])


def _pose(x):
    """The board's pose per tick, with the board moved ``x`` metres along x at tick 5 (the first tick is the reference)."""
    pose = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (RUN_T, 1))
    pose[5, 0] = x
    return pose


def test_the_scope_has_26_items_in_order():
    assert J.ITEM_ORDER == ("1", "2", "3", "4a", "4b", "4c", "4d", "4e", "5a", "5b", "5c", "5d", "5e", "6a", "6b", "6c", "7a", "7b",
                            "8a", "8b", "8c", "8d", "8e", "8f", "8g", "8h")


def test_the_scope_prereg_hash_is_the_10pan_one_and_the_file_agrees_when_it_is_here():
    """The attempt-1 pin is the 10판 (16cf8c6e0f43c061). The live file must be one of the accepted editions (10판 or 11판, the table in
    t2_v1_judge.SCOPE_PREREG_EDITIONS); the exact editions and their copies are in test_elrobot_t2_scope_prereg_editions.py."""
    assert J.SCOPE_PREREG_SHA256_16 == "16cf8c6e0f43c061"
    accepted = {entry["sha16"] for entry in J.SCOPE_PREREG_EDITIONS.values()}
    assert J.SCOPE_PREREG_SHA256_16 in accepted
    if not PREREG_SCOPE.exists():
        pytest.skip("the scope prereg is not on this machine: the constants are checked alone")
    digest = hashlib.sha256(PREREG_SCOPE.read_bytes()).hexdigest()[:16]
    assert digest in accepted, f"the live scope prereg ({digest}) is not an accepted edition"


def test_the_9pan_scope_prereg_is_kept_as_a_record_with_its_own_hash():
    """The 9판 (2d3f21841dd475c2) is the previous pin: its copy stays on the review folder, and the 10판 only adds 3g."""
    record = PREREG_SCOPE.with_name("V1_SCOPE_VERDICT_PREREG_ko.v9_2d3f2184.md")
    if not record.exists():
        pytest.skip("the 9판 record is not on this machine")
    assert hashlib.sha256(record.read_bytes()).hexdigest()[:16] == "2d3f21841dd475c2"


def test_the_8pan_scope_prereg_is_kept_as_a_record_with_its_own_hash():
    """The 8판 (d511ddedd0efd331) is not the pin any more, but its copy stays on the review folder: the 9판 only adds 3f."""
    record = PREREG_SCOPE.with_name("V1_SCOPE_VERDICT_PREREG_ko.v8_d511dded.md")
    if not record.exists():
        pytest.skip("the 8판 record is not on this machine")
    assert hashlib.sha256(record.read_bytes()).hexdigest()[:16] == "d511ddedd0efd331"


def test_the_judge_numbers_are_the_3pan_values_pinned_here():
    assert J.V1_THRESHOLDS == PINNED_THRESHOLDS


def test_the_pinned_numbers_still_equal_the_judge_table_at_3pan():
    assert {k: TT.THRESHOLDS_T2[k] for k in PINNED_THRESHOLDS} == PINNED_THRESHOLDS


def test_the_out_of_scope_kinds_are_the_five_press_kinds_and_the_v1_kinds_are_the_rest():
    assert set(J.OUT_OF_SCOPE_KINDS) == PRESS_KINDS
    assert len(J.V1_KINDS) == 17 and not set(J.V1_KINDS) & PRESS_KINDS
    assert set(J.V1_KINDS) | PRESS_KINDS | {"visual_penetration"} == set(judge.KINDS_T2)


def test_a_good_episode_passes_every_item_and_the_two_stop_rows_say_they_cannot_fire():
    out = _scope(*_good())
    assert out["verdict"] == J.PASS and out["reason"] is None and out["item"] is None
    assert [row["item"] for row in out["items"]] == list(J.ITEM_ORDER)
    assert all(row["status"] == J.PASS for row in out["items"])
    assert _row(out, "8d")["reason"] == J.NO_CONTROLLER_NOTE and _row(out, "8e")["reason"] == J.NO_CONTROLLER_NOTE
    assert out["out_of_scope"] == []


BOUNDARY = [
    ("8a", dict(knife_drift_tick_mm=np.full(RUN_T, 0.5), knife_drift_tick_deg=np.zeros(RUN_T)),
     dict(knife_drift_tick_mm=np.full(RUN_T, 0.5000001), knife_drift_tick_deg=np.zeros(RUN_T))),
    ("8a", dict(knife_drift_tick_mm=np.zeros(RUN_T), knife_drift_tick_deg=np.full(RUN_T, 0.5)),
     dict(knife_drift_tick_mm=np.zeros(RUN_T), knife_drift_tick_deg=np.full(RUN_T, 0.5000001))),
    ("8b", dict(torque_cap_steps=_run_of(12)), dict(torque_cap_steps=_run_of(13))),
    ("8c", dict(joint_limit_failed={"left": False, "right": False}), dict(joint_limit_failed={"left": True, "right": False})),
    ("8f", dict(board_pose_tick=_pose(0.002)), dict(board_pose_tick=_pose(0.0020001))),
    ("8g", dict(small_piece_pca_thickness_mm=7.0), dict(small_piece_pca_thickness_mm=7.001)),
    ("8h", dict(blade_min_z_mm=np.full(RUN_N, -1.0)), dict(blade_min_z_mm=np.full(RUN_N, -1.001))),
]


@pytest.mark.parametrize("item, at_limit, past_limit", BOUNDARY)
def test_each_kind_passes_at_its_limit_and_fails_just_past_it(item, at_limit, past_limit):
    assert _row(_scope(*_good(**at_limit)), item)["status"] == J.PASS
    out = _scope(*_good(**past_limit))
    assert _row(out, item)["status"] == J.FAIL
    assert out["verdict"] == J.FAIL and out["item"] == item


def test_a_fired_knife_mount_drift_reports_its_phase_and_tick():
    row = _row(_scope(*_good(knife_drift_tick_mm=np.array([0.0] * 11 + [0.7]))), "8a")
    assert row["status"] == J.FAIL and "mm 0.7 at L5, tick 11" in row["reason"]


def test_a_stop_kind_row_names_its_place_and_says_it_cannot_fire_in_v1():
    row = _row(_scope(*_good(stopped="ik_residual", stop_source="controller", press_stage_reached="P2a")), "8d")
    assert row["status"] == J.FAIL
    assert "P2a_lateral" in row["reason"] and "틱 기록 없음" in row["reason"] and J.NO_CONTROLLER_NOTE in row["reason"]
    row = _row(_scope(*_good(stopped="time_out", stop_source="controller", press_stage_reached="P2b")), "8e")
    assert row["status"] == J.FAIL and "P2b_cap" in row["reason"] and J.NO_CONTROLLER_NOTE in row["reason"]


def test_a_press_stop_leaves_the_stop_and_after_press_rows_inconclusive_and_the_cut_fail_decides():
    out = _scope(*_good(stopped="press_force_out_of_range", stop_source="controller", press_stage_reached="P2b", n_cuts=0))
    for item in ("8d", "8e", "8g", "8h"):
        assert _row(out, item)["status"] == J.INCONCLUSIVE
    assert _row(out, "4b")["status"] == J.FAIL
    assert out["verdict"] == J.FAIL and out["item"] == "4b" and out["reason"] == "no_cut"


def test_an_unmeasured_blade_is_inconclusive_and_never_a_pass():
    out = _scope(*_good(blade_min_z_mm=np.full(RUN_N, np.nan)))
    assert _row(out, "8h")["status"] == J.INCONCLUSIVE
    assert out["verdict"] != J.PASS


def test_a_fired_joint_limit_without_a_first_step_key_says_no_tick():
    row = _row(_scope(*_good(joint_limit_failed={"left": True, "right": False})), "8c")
    assert row["status"] == J.FAIL and row["reason"] == "left 틱 기록 없음"


def test_the_thickness_and_the_board_dig_say_no_tick_and_when_they_are_measured():
    row = _row(_scope(*_good(small_piece_pca_thickness_mm=7.5)), "8g")
    assert row["status"] == J.FAIL and "틱 없음, 자른 뒤 측정" in row["reason"]
    row = _row(_scope(*_good(blade_min_z_mm=np.full(RUN_N, -2.0))), "8h")
    assert row["status"] == J.FAIL and "틱 없음, 전체 실행의 최솟값" in row["reason"]


def test_a_particle_only_fault_is_out_of_scope_and_the_shell_alone_is_read():
    out = _scope(*_good(vis_particle_min_step_mm=np.full(RUN_N, -1.0)))
    assert out["verdict"] == J.PASS and _row(out, "5e")["status"] == J.PASS
    assert any(r["kind"] == "visual_penetration (particle)" and r["state"] == "FAIL" for r in out["out_of_scope"])
    out = _scope(*_good(vis_shell_min_step_mm=np.zeros(RUN_N)))
    assert _row(out, "5e")["status"] == J.FAIL and out["verdict"] == J.FAIL and out["item"] == "5e"


@pytest.mark.parametrize("change, item, status", [
    (("n_cuts", 2), "4b", J.FAIL),
    (("ligament_mm", 0.1), "4a", J.FAIL),
    (("wall_region_hits", 1), "4e", J.FAIL),
])
def test_the_cut_and_wall_items_fail_on_a_count_that_is_not_the_one_they_want(change, item, status):
    assert _row(_scope(*_good(**{change[0]: change[1]})), item)["status"] == status


def test_the_cut_and_wall_items_pass_at_their_one_and_zero():
    out = _scope(*_good())
    assert _row(out, "4a")["status"] == J.PASS and _row(out, "4b")["status"] == J.PASS and _row(out, "4e")["status"] == J.PASS


def test_the_rule_items_at_their_limits():
    ep, arr = _good()
    ep["mpm_step_ms"] = {**ep["mpm_step_ms"], "mean": 72.0}
    assert _row(_scope(ep, arr), "6a")["status"] == J.PASS
    ep["mpm_step_ms"] = {**ep["mpm_step_ms"], "mean": 72.001}
    assert _row(_scope(ep, arr), "6a")["status"] == J.FAIL
    ep, arr = _good()
    ep["board"] = {**ep["board"], "collider_above_plane_under_path_max_mm": 0.0}
    assert _row(_scope(ep, arr), "6c")["status"] == J.PASS
    ep["board"] = {**ep["board"], "collider_above_plane_under_path_max_mm": 0.001}
    assert _row(_scope(ep, arr), "6c")["status"] == J.FAIL


def test_a_missing_value_is_inconclusive_and_never_a_pass():
    for key, item in (("wall_region_hits", "4e"), ("ligament_mm", "4a")):
        ep, arr = _good()
        ep.pop(key)
        out = _scope(ep, arr)
        assert _row(out, item)["status"] == J.INCONCLUSIVE and out["verdict"] != J.PASS


def test_a_fail_outranks_an_inconclusive_and_the_first_fail_by_number_gives_the_reason():
    out = _scope(*_good(blade_min_z_mm=np.full(RUN_N, np.nan), n_cuts=2))
    assert out["verdict"] == J.FAIL and out["item"] == "4b" and out["reason"] == "extra_cut"
    out = _scope(*_good(n_cuts=2, ligament_mm=0.5))
    assert out["item"] == "4a" and out["reason"] == "ligament"


def test_a_gap_at_the_limit_passes_and_just_below_fails_in_the_scope():
    assert _row(_scope(*_gap_ep(10.0)), "5a")["status"] == J.PASS
    out = _scope(*_gap_ep(9.999))
    assert _row(out, "5a")["status"] == J.FAIL and out["item"] == "5a" and out["reason"] == J.R_GAP_BELOW


def test_a_failed_gap_step_is_inconclusive_in_the_scope():
    gap = np.full(RUN_N, 12.0)
    gap[49] = np.nan
    out = _scope(*_good(two_arm_gap_step_mm=gap))
    assert _row(out, "5a")["status"] == J.INCONCLUSIVE and out["verdict"] == J.INCONCLUSIVE


def test_the_expected_steps_are_required_and_a_wrong_count_is_steps_missing():
    ep, arr = _good()
    with pytest.raises(TypeError):
        J.episode_verdict(ep, arr, _baseline_refs(), _expected_of(ep))
    out = _scope(ep, arr, steps=RUN_N + 1)
    assert _row(out, "5a")["status"] == J.INCONCLUSIVE and _row(out, "5a")["reason"] == J.R_STEPS_MISSING


def test_a_wrong_knife_fails_the_episode_with_item_1_first():
    ep, arr = _good()
    expected = _expected_of(ep)
    expected["knife"] = {**expected["knife"], "usd_sha256": "not-the-knife"}
    out = _scope(ep, arr, expected=expected)
    assert _row(out, "1")["status"] == J.FAIL and _row(out, "1")["reason"] == J.R_WRONG_KNIFE
    assert _row(out, "3")["status"] == J.FAIL and _row(out, "3")["reason"] == f"not read: {J.R_WRONG_KNIFE}"
    assert _row(out, "3")["value"] is None
    assert out["verdict"] == J.FAIL and out["item"] == "1"


def test_an_episode_without_a_two_arm_gap_is_inconclusive_not_measured_in_the_scope():
    ep, arr = _good()
    ep.pop("two_arm_gap", None)
    out = _scope(ep, arr)
    assert _row(out, "5a")["status"] == J.INCONCLUSIVE and _row(out, "5a")["reason"] == J.R_NOT_MEASURED


def test_a_zero_minimum_is_a_measured_value_that_fails_not_a_missing_one():
    out = J.v1_gap_verdict(_gap(0.0, 144, 0), 144)  # the arms touch: 0.0 mm is a value, not "not measured"
    assert out["verdict"] == J.FAIL and out["reason"] == J.R_GAP_BELOW and out["min_mm"] == 0.0


@pytest.mark.parametrize("counts", [
    {"steps_failed": 0},  # steps_measured missing
    {"steps_measured": 144},  # steps_failed missing
    {},  # both missing
])
def test_a_record_with_a_minimum_but_no_step_count_is_inconclusive_steps_missing_without_an_error(counts):
    gap = {"min_mm": 12.0, "step": 50, "tick": 4, "phase": "R3b", **counts}
    out = J.v1_gap_verdict(gap, 144)
    assert out == {"verdict": J.INCONCLUSIVE, "reason": J.R_STEPS_MISSING, "min_mm": 12.0}


@pytest.mark.parametrize("step, place", [(37, "R3b, tick 3"), (36, "P2b, tick 2")])
def test_a_joint_row_names_the_phase_and_tick_of_its_first_step_and_the_tick_edge_is_exact(step, place):
    ep, arr = _good()
    ep["joint_limit"] = {"left": {"failed": True, "longest_run_first_step": step}, "right": {"failed": False}}
    row = _row(_scope(ep, arr), "8c")
    assert row["status"] == J.FAIL and row["reason"] == f"left {place}"


def test_a_board_row_names_the_phase_and_tick_of_its_max_move():
    ep, arr = _good()
    ep["board"] = {**ep["board"], "max_move_mm": 3.0, "max_move_step": 37}
    row = _row(_scope(ep, arr), "8f")
    assert row["status"] == J.FAIL and row["reason"] == "max move 3.0 mm at R3b, tick 3"


@pytest.mark.parametrize("count, status", [(0, J.PASS), (1, J.FAIL), (None, J.INCONCLUSIVE)])
def test_the_knife_background_count_passes_at_zero_and_fails_at_one(count, status):
    ep, arr = _good()
    ep["knife_background_contact"] = {"count": count}
    assert _row(_scope(ep, arr), "5d")["status"] == status


@pytest.mark.parametrize("wall, status", [(0, J.PASS), (1, J.FAIL), (None, J.INCONCLUSIVE)])
def test_the_wall_region_passes_at_zero_and_fails_at_one(wall, status):
    ep, arr = _good()
    ep["wall_region_hits"] = wall
    assert _row(_scope(ep, arr), "4e")["status"] == status


@pytest.mark.parametrize("touch, status", [(False, J.PASS), (True, J.FAIL), (None, J.INCONCLUSIVE)])
def test_the_arm_touching_the_scene_fails_and_no_value_is_inconclusive(touch, status):
    ep, arr = _good()
    ep["arm_scene_contact"] = touch
    assert _row(_scope(ep, arr), "5c")["status"] == status


@pytest.mark.parametrize("unmeasured, status", [(0, J.PASS), (1, J.INCONCLUSIVE)])
def test_one_unmeasured_shell_step_makes_the_shell_inconclusive(unmeasured, status):
    ep, arr = _good()
    ep["visual_penetration"] = {**ep["visual_penetration"], "shell_unmeasured_steps": unmeasured}
    row = _row(_scope(ep, arr), "5e")
    assert row["status"] == status
    if status == J.INCONCLUSIVE:
        assert row["reason"] == "shell unmeasured steps: 1"


def _stopped_ep():
    """A press-stopped episode whose stop source is missing: the press stop it names is FAIL, and the other press kinds are UNCHECKED."""
    ep, arr = _good(stopped="press_early_contact", stop_source="controller", press_stage_reached="P2a")
    ep.pop("stop_source")
    return ep, arr


def test_a_record_only_kind_that_is_unchecked_is_listed_and_does_not_decide():
    out = _scope(*_stopped_ep())
    rows = {r["kind"]: r for r in out["out_of_scope"]}
    assert rows["press_no_contact"]["state"] == "UNCHECKED"
    assert rows["press_early_contact"]["state"] == "FAIL"
    assert "press_no_contact" in {r["kind"] for r in out["out_of_scope"]}


def test_the_out_of_scope_row_names_the_episode_it_came_from():
    episodes = [_pair_ep("pass"), _stopped_ep()]
    out = J.v1_verdict(episodes, _baseline_refs(), _expected_of(episodes[0][0]), RUN_N)
    rows = [r for r in out["out_of_scope"] if r["kind"] == "press_early_contact"]
    assert rows and all(r["episode"] == 1 for r in rows)


@pytest.mark.parametrize("thick, status, value", [(3.0, J.PASS, 2.0), (2.0, J.FAIL, 3.0), (7.5, J.FAIL, 2.5)])
def test_the_thickness_error_is_the_size_of_the_difference_on_either_side(thick, status, value):
    ep, arr = _good(small_piece_pca_thickness_mm=thick)  # the slice is 5.0 mm: a thin piece is under it, a thick one over it
    row = _row(_scope(ep, arr), "8g")
    assert row["status"] == status and row["value"] == pytest.approx(value)


def test_without_the_after_gate_block_the_verdict_is_unchanged_and_press_slip_is_listed_unchecked():
    ep, arr = _good()
    ep.pop("after_gate", None)  # the V2 block is absent in V1
    out = _scope(ep, arr)
    assert out["verdict"] == J.PASS and out["reason"] is None
    assert any(r["kind"] == "press_slip" and r["state"] == "UNCHECKED" and r["reason"] == "after_gate missing" for r in out["out_of_scope"])


def _bolster_row(**changes):
    return _row(_scope(*_good(**changes)), "7a")


def test_7a_passes_at_zero_and_fails_just_below_it():
    assert _bolster_row(bolster_clearance_step_mm=np.zeros(RUN_N))["status"] == J.PASS
    row = _bolster_row(bolster_clearance_step_mm=np.where(np.arange(RUN_N) == 4, -0.001, 16.0))
    assert row["status"] == J.FAIL and row["reason"] == "clearance"


def test_7a_fails_on_a_negative_minimum_outside_the_r3b_window():
    clear = np.full(RUN_N, 16.0)
    clear[4] = -0.5  # step 5: the P2b phase, outside R3b
    out = _scope(*_good(bolster_clearance_step_mm=clear))
    assert _row(out, "7a")["status"] == J.FAIL and out["verdict"] == J.FAIL and out["item"] == "7a"


def test_7a_unmeasured_steps_make_it_inconclusive_unless_the_minimum_is_negative():
    clear = np.full(RUN_N, 3.0)
    clear[10:13] = np.nan
    row = _bolster_row(bolster_clearance_step_mm=clear)
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "bolster_unmeasured: 3 steps"
    clear[4] = -0.5
    assert _bolster_row(bolster_clearance_step_mm=clear)["status"] == J.FAIL


def test_7a_without_a_clearance_is_not_measured_and_the_r3b_minimum_is_not_read():
    ep, arr = _good()
    ep.pop("bolster")
    row = _row(_scope(ep, arr), "7a")
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == J.R_NOT_MEASURED
    ep, arr = _good()
    ep["bolster"] = {**ep["bolster"], "r3b_min_mm": -5.0}
    assert _row(_scope(ep, arr), "7a")["status"] == J.PASS


def test_7a_without_the_unmeasured_count_is_inconclusive():
    ep, arr = _good()
    ep["bolster"] = {"clearance_mm": 3.0}
    row = _row(_scope(ep, arr), "7a")
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "unmeasured steps not recorded"


def test_one_unmeasured_step_is_enough_for_inconclusive():
    clear = np.full(RUN_N, 3.0)
    clear[10] = np.nan
    row = _bolster_row(bolster_clearance_step_mm=clear)
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "bolster_unmeasured: 1 steps"


FORCE_PREREG = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/V1_JUDGE_PREREG_ko.md'))


def test_the_force_prereg_file_agrees_with_its_pin_when_it_is_here():
    """The live prereg is one of the accepted editions (its bodies and copies: tests/test_elrobot_t2_prereg_editions.py)."""
    if not FORCE_PREREG.exists():
        pytest.skip("the force prereg is not on this machine: the constant is checked alone")
    digest = hashlib.sha256(FORCE_PREREG.read_bytes()).hexdigest()[:16]
    assert digest in {entry["sha16"] for entry in J.PREREG_EDITIONS.values()}, digest


@pytest.mark.parametrize("median, mean, status", [(50.0, 72.5, J.FAIL), (80.0, 60.0, J.PASS), (50.0, 60.0, J.PASS)])
def test_6a_reads_the_mean_not_the_median(median, mean, status):
    ep, arr = _good()
    ep["mpm_step_ms"] = {"median": median, "mean": mean, "p90": 90.0}
    row = _row(_scope(ep, arr), "6a")
    assert row["status"] == status and row["key"] == "mpm_step_ms.mean"


# -- the force reference: the plane and the speed of the reference are the episode's, exactly (4.3판 §2b; no tolerance) ---------------------

T24_DIR = Path(__file__).resolve().parent / "fixtures" / "t2_ref"


def _plane_episode(plane, speed=0.075, drop=False):
    ep, arr = _episode(np.full(N, 1.0), 47, 94, speed=speed)
    if drop:
        ep.pop("cut_plane_solver_y_m")
    else:
        ep["cut_plane_solver_y_m"] = plane
    return ep, arr


def _plane_refs(plane=REF_PLANE, speed=0.075, ref_med=1.0, plane_key=True):
    ref = {"ref_med": ref_med, "ref_max": 2.0, "window_steps": [47, 94], "speed_m_s": J.speed_key(speed)}
    if plane_key:
        ref["plane_y_arg_m"] = plane
    return {J.speed_key(speed): ref}


def test_a_reference_on_the_episodes_plane_and_speed_decides_the_force():
    ep, arr = _plane_episode(REF_PLANE)
    assert J.force_part(ep, arr, _plane_refs(), _expected())["verdict"] == J.PASS


@pytest.mark.parametrize("plane", [float(np.nextafter(REF_PLANE, np.inf)), float(np.nextafter(REF_PLANE, -np.inf)),
                                   REF_PLANE + 1e-9, REF_PLANE + 0.0001, REF_PLANE - 0.0001])
def test_a_reference_on_another_plane_is_pending_with_no_tolerance(plane):
    ep, arr = _plane_episode(plane)
    out = J.force_part(ep, arr, _plane_refs(plane=REF_PLANE), _expected())
    assert out["verdict"] == J.INCONCLUSIVE and out["reason"] == J.R_REFERENCE_PLANE_PENDING


def test_a_reference_on_another_speed_is_pending():
    ep, arr = _plane_episode(REF_PLANE, speed=0.075)
    refs = {J.speed_key(0.075): {"ref_med": 1.0, "ref_max": 2.0, "window_steps": [47, 94], "speed_m_s": J.speed_key(0.03),
                                 "plane_y_arg_m": REF_PLANE}}
    assert J.force_part(ep, arr, refs, _expected())["reason"] == J.R_REFERENCE_PLANE_PENDING


def test_a_reference_without_a_plane_argument_is_pending():
    ep, arr = _plane_episode(REF_PLANE)
    out = J.force_part(ep, arr, _plane_refs(plane_key=False), _expected())
    assert out["verdict"] == J.INCONCLUSIVE and out["reason"] == J.R_REFERENCE_PLANE_PENDING


def test_a_missing_or_non_finite_cut_plane_is_not_measured():
    ep, arr = _plane_episode(REF_PLANE, drop=True)
    assert J.force_part(ep, arr, _plane_refs(), _expected())["reason"] == J.R_NOT_MEASURED
    ep, arr = _plane_episode(float("nan"))
    assert J.force_part(ep, arr, _plane_refs(), _expected())["reason"] == J.R_NOT_MEASURED


T24 = {0.075: ("t2_ref_t24_v075_window.json", "fa96fa580aebfdb9ca96f5a762ac4704bf9d87a3283c9876d44d87eda9efd452", 0.08781954036545278, 72),
       0.03: ("t2_ref_t24_v030_window.json", "b02f1fc5963febcc914c812532764b44fac774b563d6aed538618502f05bc7cf", 0.04858222729467517, 143)}


@pytest.mark.parametrize("speed", [0.075, 0.03])
def test_the_24mm_fixture_has_its_original_hash_its_median_and_its_one_based_window_maximum(speed):
    name, source, med, max_step = T24[speed]
    fix = json.loads((T24_DIR / name).read_text(encoding="utf-8"))
    assert fix["source_sha256"] == source
    ref = J.reference_from_result(fix, speed)
    assert ref["ref_med"] == pytest.approx(med, abs=1e-9)
    assert fix["window_max_step"] == max_step


@pytest.mark.parametrize("speed, last", [(0.075, 94), (0.03, 166)])
def test_the_24mm_window_read_from_zero_or_one_step_off_is_not_the_median(speed, last):
    name, _source, med, _max_step = T24[speed]
    mags = np.linalg.norm(np.asarray(json.loads((T24_DIR / name).read_text(encoding="utf-8"))["force_N"], dtype=float), axis=1)
    assert float(np.median(mags[47:last])) != pytest.approx(med, abs=1e-9)  # 0-based: steps 48..last
    assert float(np.median(mags[46:last + 1])) != pytest.approx(med, abs=1e-9)  # [first:last+1] of 0-based indices


def test_a_24mm_window_maximum_one_step_off_is_refused():
    fix = json.loads((T24_DIR / "t2_ref_t24_v075_window.json").read_text(encoding="utf-8"))
    with pytest.raises(J.ReferenceError):
        J.reference_from_result(dict(fix, window_max_step=73), 0.075)


# -- 5d and 5c (6판 3d절) ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bc, count, status, reason", [
    (None, 0, J.INCONCLUSIVE, "background_not_read"),
    ({"visual_only": True, "collision_prims": None}, 0, J.INCONCLUSIVE, "background_not_read"),
    ({"visual_only": True, "collision_prims": 1}, 0, J.FAIL, "background_collidable"),
    ({"visual_only": False, "collision_prims": 0}, 0, J.FAIL, "background_not_visual_only"),
    ({"visual_only": None, "collision_prims": 0}, 0, J.FAIL, "background_not_visual_only"),
    ({"visual_only": True, "collision_prims": 0}, None, J.INCONCLUSIVE, "not_measured"),
    ({"visual_only": True, "collision_prims": 0}, 1, J.FAIL, "knife_background_contact"),
    ({"visual_only": True, "collision_prims": 0}, 0, J.PASS, None),
])
def test_the_5d_table_row_by_row(bc, count, status, reason):
    ep, arr = _good()
    if bc is None:
        ep.pop("background_collider", None)
    else:
        ep["background_collider"] = bc
    ep["knife_background_contact"] = {"count": count}
    row = _row(_scope(ep, arr), "5d")
    assert row["status"] == status
    assert reason is None or row["reason"] == reason


@pytest.mark.parametrize("touch, status", [(True, J.FAIL), (False, J.PASS), (None, J.INCONCLUSIVE)])
def test_5c_is_the_physx_contact_flag_for_both_arms(touch, status):
    ep, arr = _good()
    ep["arm_scene_contact"] = touch
    assert _row(_scope(ep, arr), "5c")["status"] == status


def test_5c_does_not_read_the_geometric_distance():
    ep, arr = _good()
    ep["arm_scene_contact"] = False
    ep["arm_kitchen_clearance_mm"] = -4.0  # provisional name of the geometric minimum research 1 computes after the run: recorded, never judged
    row = _row(_scope(ep, arr), "5c")
    assert row["status"] == J.PASS


# -- 6c (7판 3e절): the collider's largest height above the plane over the path, one direction -------------------------------------------------


@pytest.mark.parametrize("value, status, reason", [
    (None, J.INCONCLUSIVE, "board_collider_not_read"),
    (0.001, J.FAIL, "board_above_plane_under_path"),
    (0.0, J.PASS, None),
    (-0.4, J.PASS, None),
])
def test_6c_is_one_directional_on_the_collider_value(value, status, reason):
    ep, arr = _good()
    if value is None:
        ep["board"].pop("collider_above_plane_under_path_max_mm", None)
    else:
        ep["board"] = {**ep["board"], "collider_above_plane_under_path_max_mm": value}
    row = _row(_scope(ep, arr), "6c")
    assert row["status"] == status
    assert reason is None or row["reason"] == reason


def test_the_live_path_value_is_record_only_and_6c_reads_the_judged_key_alone():
    """The live-path twin (record-only) never decides 6c: a live +5 mm beside a judged pass is still a pass, a live −5 mm beside a judged fail
    is still a fail, and the record without the live key decides the same way."""
    ep, arr = _good()
    ep["board"] = {**ep["board"], "collider_above_plane_under_path_max_mm": -0.4, "collider_above_plane_under_live_path_max_mm": 5.0}
    row = _row(_scope(ep, arr), "6c")
    assert row["status"] == J.PASS and row["key"] == "board.collider_above_plane_under_path_max_mm"
    ep["board"] = {**ep["board"], "collider_above_plane_under_path_max_mm": 0.1, "collider_above_plane_under_live_path_max_mm": -5.0}
    row = _row(_scope(ep, arr), "6c")
    assert row["status"] == J.FAIL and row["reason"] == "board_above_plane_under_path"
    ep["board"].pop("collider_above_plane_under_live_path_max_mm")
    assert _row(_scope(ep, arr), "6c")["status"] == J.FAIL


def test_the_aabb_highest_point_does_not_decide_6c():
    ep, arr = _good()
    ep["board"] = {**ep["board"], "highest_point_mm": 5.0, "collider_above_plane_under_path_max_mm": -0.2}
    assert _row(_scope(ep, arr), "6c")["status"] == J.PASS
    ep["board"] = {**ep["board"], "highest_point_mm": -5.0, "collider_above_plane_under_path_max_mm": 0.1}
    assert _row(_scope(ep, arr), "6c")["status"] == J.FAIL


def test_the_pair_takes_each_episodes_expected_steps_from_its_own_speed():
    fast = _episode(np.full(N, 1.0), 47, 94, speed=0.075)
    slow = _episode(np.full(N, 1.0), 47, 94, speed=0.03)
    refs = {J.speed_key(0.075): _refs(ref_med=1.0, speed=0.075)[J.speed_key(0.075)],
            J.speed_key(0.03): _refs(ref_med=1.0, speed=0.03)[J.speed_key(0.03)]}
    out = J.v1_verdict([fast, slow], refs, _expected(), {0.075: EXPECTED_STEPS, 0.03: EXPECTED_STEPS + 1})
    gap = [{r["item"]: r for r in row["items"]}["5a"] for row in out["episodes"]]
    assert gap[0]["status"] == J.PASS  # 144 steps, its own speed's count
    assert gap[1]["status"] == J.INCONCLUSIVE and gap[1]["reason"] == J.R_STEPS_MISSING  # 144 steps against 145


def test_a_speed_missing_from_the_expected_steps_mapping_is_an_error():
    ep = _episode(np.full(N, 1.0), 47, 94, speed=0.03)
    refs = {J.speed_key(0.075): _refs(ref_med=1.0, speed=0.075)[J.speed_key(0.075)]}
    with pytest.raises(ValueError, match="no expected steps for the cut speed 0.03"):
        J.v1_verdict([ep], refs, _expected(), {0.075: EXPECTED_STEPS})


# -- 11판 3h: item 8g judges the principal-axis thickness; the e_v extent and the angle are recorded only --------------------------------


def _thick(**changes):
    return _row(_scope(*_good(**changes)), "8g")


def test_8g_reads_the_principal_axis_value_and_not_the_e_v_extent():
    """The e_v extent is 2.5 mm off the slice and the principal-axis value is on it: PASS (the e_v extent is recorded, not judged)."""
    row = _thick(small_piece_thickness_mm=7.5, small_piece_pca_thickness_mm=5.0)
    assert row["status"] == J.PASS and row["value"] == pytest.approx(0.0)


def test_8g_fails_on_the_principal_axis_value_when_the_e_v_extent_is_on_the_slice():
    row = _thick(small_piece_thickness_mm=5.0, small_piece_pca_thickness_mm=7.5)
    assert row["status"] == J.FAIL and row["value"] == pytest.approx(2.5)


def test_8g_is_inconclusive_without_the_principal_axis_value_and_the_e_v_extent_does_not_stand_in():
    row = _thick(small_piece_thickness_mm=5.0, small_piece_pca_thickness_mm=None)
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "pca_thickness_not_measured"


def test_8g_is_inconclusive_without_a_block_height_and_no_constant_stands_in():
    row = _thick(block_height_mm=None)
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "block_height_not_measured"


@pytest.mark.parametrize("slice_mm, status, reason", [(30.0, J.INCONCLUSIVE, "thickness_axis_ambiguous"),
                                                      (30.001, J.INCONCLUSIVE, "thickness_axis_ambiguous"),
                                                      (29.999, J.PASS, None)])
def test_8g_is_inconclusive_when_the_slice_is_as_thick_as_the_block_and_read_just_below_it(slice_mm, status, reason):
    """The block is 30 mm high: a slice at or above it has no thinnest axis of its own (the block's height is the thinnest), so 8g is
    inconclusive; just below it the principal-axis value is read."""
    row = _thick(slice_thickness_mm=slice_mm, small_piece_pca_thickness_mm=slice_mm)
    assert row["status"] == status
    assert row["reason"] == reason


def test_8g_does_not_read_the_angle_of_the_principal_axis_to_e_v():
    assert _thick(small_piece_pca_axis_vs_ev_deg=88.9)["status"] == J.PASS
    assert _thick(small_piece_pca_axis_vs_ev_deg=0.1)["status"] == J.PASS


def test_8g_names_the_recorded_e_v_extent_and_angle_beside_the_judged_value():
    row = _thick(small_piece_thickness_mm=7.5, small_piece_pca_thickness_mm=5.0, small_piece_pca_axis_vs_ev_deg=88.892)
    assert "e_v 폭 7.500 mm" in row["key"] and "주축과 e_v 사이 88.892°" in row["key"]
    assert "small_piece_pca_thickness_mm vs slice_thickness_mm" in row["key"]
