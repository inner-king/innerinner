# SPDX-License-Identifier: Apache-2.0
"""The torque cap (V1 item 8b) of a T2 run: the drive model's demand per physics step, through the finish into the record and the judge
(scripts/elrobot/twoarm: t2_run_readings.torque_cap_cells, apply_then_model; episode_t2.py).

The torque is a model value: the drive demand from the command target, q, qdot, gravity and the knife feedforward, compared with the cap of 2.94
N·m. It is not a force the simulator measured. The rule is T1's (tofu_checks.torque_at_cap_runs): the longest run of consecutive steps in which one
joint's demand is at the cap. The judge fails 8b when that run is longer than 12 steps (V1_THRESHOLDS): the pair 12 (passes) and 13 (fails) is
pinned here, through the finish and the verdict, so a change of the constant is caught.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_finish as FT  # noqa: E402
import t2_physics_step as PS  # noqa: E402
import t2_run_readings as R  # noqa: E402
import t2_v1_judge as J  # noqa: E402
from test_elrobot_t2_finish import inputs, run_loop, setup_fields  # noqa: E402
from test_elrobot_t2_physics_step import FakeCoupler, _physics  # noqa: E402
from test_elrobot_t2_run_assemble import EXPECTED_STEPS, PHASES  # noqa: E402
from test_elrobot_t2_v1_judge import _baseline_refs, _expected_of  # noqa: E402

COPY = TWOARM / "episode_t2.py"
TICK_NAMES = [name for _code, name, n in PHASES for _ in range(n)]  # 12 ticks: the tick of each 12-step block
N = EXPECTED_STEPS
ABOVE_CAP = 3.0  # N·m, above the 2.94 cap
SKIP_NONE = [False] * N


def _demand(run_len, col=0, start=0, value=ABOVE_CAP):
    """The demand of one joint (column ``col``) at the cap for ``run_len`` steps from step ``start`` (0-based), elsewhere zero."""
    D = np.zeros((N, 14))
    D[start:start + run_len, col] = value
    return D


def _longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f == 1 else 0
        best = max(best, cur)
    return best


# --- the cells: the rule, the joint, the skipped steps, the lengths ---

def test_a_run_of_12_at_the_cap_on_one_joint_gives_12_flags_on_that_joint():
    cells = R.torque_cap_cells(_demand(12), SKIP_NONE, TICK_NAMES)
    assert _longest_run(cells["torque_cap_steps"]) == 12 and cells["torque_cap_steps"].sum() == 12
    assert cells["torque_cap_arm"] == "left" and cells["torque_cap_joint"] == "1"


def test_the_joint_column_maps_to_its_arm_and_joint_number():
    cells = R.torque_cap_cells(_demand(5, col=7 + 2), SKIP_NONE, TICK_NAMES)  # right arm, joint 3
    assert cells["torque_cap_arm"] == "right" and cells["torque_cap_joint"] == "3"


def test_no_joint_at_the_cap_gives_zero_flags_and_names_no_joint():
    cells = R.torque_cap_cells(np.zeros((N, 14)), SKIP_NONE, TICK_NAMES)
    assert cells["torque_cap_steps"].shape == (N,) and not cells["torque_cap_steps"].any()
    assert "torque_cap_arm" not in cells and "torque_cap_joint" not in cells


def test_a_demand_just_under_the_cap_is_not_at_it_and_the_tolerance_is_the_tofu_one():
    under = np.full((N, 14), 2.9)
    assert not R.torque_cap_cells(under, SKIP_NONE, TICK_NAMES)["torque_cap_steps"].any()
    at_tolerance = np.zeros((N, 14))
    at_tolerance[:12, 0] = R.TORQUE_CAP_NM - R.TORQUE_CAP_EPS_NM  # |demand| = cap - eps: at the cap, as T1's rule says
    assert _longest_run(R.torque_cap_cells(at_tolerance, SKIP_NONE, TICK_NAMES)["torque_cap_steps"]) == 12


def test_a_skipped_step_is_nan_and_breaks_the_run_there():
    skipped = [i == 5 for i in range(N)]  # step 6 is skipped; its demand is NaN, which is not at the cap
    cells = R.torque_cap_cells(_demand(12), skipped, TICK_NAMES)
    flags = cells["torque_cap_steps"]
    assert flags[5] == 0 and flags[:5].sum() == 5 and flags[6:12].sum() == 6
    assert _longest_run(flags) == 6  # the run of 12 is cut at step 6, into 5 and 6


def test_a_rows_count_or_flags_count_that_is_not_one_per_step_raises_and_nothing_is_trimmed():
    with pytest.raises(R.TorqueCapError, match="144"):
        R.torque_cap_cells(np.zeros((N - 1, 14)), SKIP_NONE, TICK_NAMES)
    with pytest.raises(R.TorqueCapError, match="skip flags"):
        R.torque_cap_cells(np.zeros((N, 14)), [False] * (N - 1), TICK_NAMES)
    with pytest.raises(R.TorqueCapError):
        R.torque_cap_cells(np.zeros((N, 13)), SKIP_NONE, TICK_NAMES)


def test_a_non_finite_demand_is_refused_by_the_rule_not_read_as_at_the_cap():
    bad = _demand(12)
    bad[3, 0] = float("inf")
    with pytest.raises(ValueError):
        R.torque_cap_cells(bad, SKIP_NONE, TICK_NAMES)


def test_the_source_of_the_torque_is_stated_in_the_function_it_comes_from():
    doc = R.torque_cap_cells.__doc__
    assert "T2의 토크는 T1의 드라이브 모델(model_step)이 만든 모델 값이다" in doc
    assert "시뮬레이터가 측정한 힘이 아니다" in doc


# --- the wrapper: the order, and once per physics step ---

def _drive(apply_fn, steps):
    """The loop's physics port over ``steps`` physics steps, with the wrapper as its apply_targets: one call of each per step, in the log."""
    coupler = FakeCoupler()
    physics_step = PS.make_physics_step(apply_fn, _physics(coupler), coupler)
    return [physics_step(np.zeros(16), step, False) for step in range(1, steps + 1)]


def test_each_physics_step_applies_the_targets_then_the_model_once_in_that_order():
    order = []
    _drive(R.apply_then_model(lambda t: order.append("apply"), lambda t: order.append("model")), 12)
    assert order == ["apply", "model"] * 12  # one apply and one model per physics step, the targets first


def test_a_skipped_step_still_gets_its_targets_and_model_before_the_step():
    order = []
    coupler = FakeCoupler()
    physics_step = PS.make_physics_step(R.apply_then_model(lambda t: order.append("apply"), lambda t: order.append("model")),
                                        _physics(coupler, skip=True), coupler)
    result = physics_step(np.zeros(16), 1, False)
    assert order == ["apply", "model"] and getattr(result, "skipped", False) is True


def test_the_order_test_fails_for_the_model_first_mutant():
    order = []

    def model_first(target):  # the mutant: the drive model before the targets
        order.append("model")
        order.append("apply")

    _drive(model_first, 12)
    assert order != ["apply", "model"] * 12  # the expected order above would fail for this wrapper


# --- the verdict: the finish, the record, and the judge's 8b ---

def _verdict_for(tmp_path, demand, **kw):
    cells = R.torque_cap_cells(demand, SKIP_NONE, TICK_NAMES)
    setup = {**setup_fields(), **cells}
    paths = FT.finish(inputs(run_loop(), setup=setup, **kw), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    arr = dict(np.load(paths["episode_npz"]))
    verdict = J.episode_verdict(ep, arr, _baseline_refs(), _expected_of(ep), N)
    row = next(item for item in verdict["items"] if item["item"] == "8b")
    return ep, row


def test_the_judge_constant_is_12_so_the_pair_below_pins_the_boundary():
    assert J.V1_THRESHOLDS["torque_at_cap_run_steps"] == 12


def test_a_run_of_13_at_the_cap_is_8b_fail_through_the_finish_and_the_verdict(tmp_path):
    ep, row = _verdict_for(tmp_path, _demand(13))
    assert ep["torque_at_cap"]["max_run_steps"] == 13
    assert row["status"] == J.FAIL


def test_a_run_of_12_at_the_cap_is_8b_pass_through_the_finish_and_the_verdict(tmp_path):
    ep, row = _verdict_for(tmp_path, _demand(12))
    assert ep["torque_at_cap"]["max_run_steps"] == 12
    assert row["status"] == J.PASS


def test_without_the_cells_8b_is_inconclusive_and_the_named_error_is_in_the_record(tmp_path):
    own = {"torque_at_cap": {"first_error": "TorqueCapError: demand rows (143, 14) for 144 physics steps", "count": 1}}
    cells = ("torque_cap_steps", "torque_cap_arm", "torque_cap_joint")
    setup = {k: v for k, v in setup_fields().items() if k not in cells}  # the fixture's own setup carries these cells; this run has none
    paths = FT.finish(inputs(run_loop(), setup=setup, record_errors=own), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    assert "torque_at_cap" not in ep and ep["record_errors"]["torque_at_cap"]["first_error"].startswith("TorqueCapError")
    arr = dict(np.load(paths["episode_npz"]))
    row = next(item for item in J.episode_verdict(ep, arr, _baseline_refs(), _expected_of(ep), N)["items"] if item["item"] == "8b")
    assert row["status"] == J.INCONCLUSIVE


# --- the copy's wiring (its text) ---

def test_the_copy_wraps_the_loop_s_targets_with_the_model_and_resets_its_per_tick_lists():
    text = COPY.read_text(encoding="utf-8")
    assert "cur.update(clipped=[], demand=[])" in text
    assert "apply_targets_model = t2_run_readings.apply_then_model(apply_targets, model_step)" in text
    assert "apply_targets=apply_targets_model," in text
    # the settle's closure keeps applying the targets itself (not through the wrapper), so a settle step is not counted twice
    assert "def physics_step(tgt, sink=None):\n        apply_targets(tgt)\n        model_step(tgt, sink)" in text


def test_the_copy_computes_the_cells_from_the_per_step_demand_and_names_a_failure():
    text = COPY.read_text(encoding="utf-8")
    assert '"torque_at_cap", lambda: t2_run_readings.torque_cap_cells(' in text
    assert "steps_demand_all, [getattr(s, \"skipped\", False) for s in ticks_result.steps], ticks_result.tick_names))" in text
    assert "run_setup.update(t2_run_readings.run_setup_values(gap_run, visual_run, joint_limit_failed, torque_cells))" in text


def test_the_run_s_wall_clock_is_timed_around_the_tick_loop_only():
    text = COPY.read_text(encoding="utf-8")
    i0 = text.index("wall_t0 = wall_clock.perf_counter()")
    i1 = text.index("gpu_wall_s = wall_clock.perf_counter() - wall_t0")
    between = text[i0:i1]
    assert "run_episode_loop(" in between and "settle" not in between


def test_the_cells_reach_run_setup_through_run_setup_values_and_a_missing_result_leaves_them_out():
    cells = R.torque_cap_cells(_demand(13), SKIP_NONE, TICK_NAMES)
    out = R.run_setup_values(None, None, None, cells)
    assert set(out) == {"torque_cap_steps", "torque_cap_arm", "torque_cap_joint"}
    assert out["torque_cap_arm"] == "left" and out["torque_cap_joint"] == "1" and out["torque_cap_steps"].sum() == 13
    none_out = R.run_setup_values(None, None, None, None)
    assert not any(k.startswith("torque_cap") for k in none_out)
    zero_out = R.run_setup_values(None, None, None, R.torque_cap_cells(np.zeros((N, 14)), SKIP_NONE, TICK_NAMES))
    assert set(zero_out) == {"torque_cap_steps"}  # no joint at the cap names none
