# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the tofu batch driver (scripts/elrobot/twoarm/tofu_batch.py and run_tofu_batch.sh; coder 1, 2026-11-14): the schedule, each
episode's environment (every variable the runner reads must be classified), the stop rules (the press stops, the immediate stops, the
exit status), each episode's status, the batch folder's rules and the result table. No episode runs here: the wrapper is checked for its
source and its syntax, and run only with --help, or with an input missing or refused, which stops before any folder is made."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
WRAPPER = TWOARM / "run_tofu_batch.sh"
sys.path.insert(0, str(TWOARM))
import plan_gap  # noqa: E402
import press_control  # noqa: E402
import tofu_batch as tb  # noqa: E402

PIN = "7eea44c9b732184bf48760206e7469b18f1cdef1912f40f9a123953858e7fb1d"  # layout_tofu.json's sha256, the pin the crash checks used
PASS = {"passed": True, "failure": None}
FAIL = {"passed": False, "failure": "1_force"}
_RUNNER_ENV = re.compile(r'os\.environ(?:\.get|\.setdefault|\.pop)?\(\s*"([A-Z][A-Z0-9_]*)"|os\.environ\[\s*"([A-Z][A-Z0-9_]*)"\s*\]')


def _record(gate, **fields):
    """A made episode's record with the cells the batch reads, at their clean values; the keyword fields override them."""
    record = {"layout_pinned": True, "stopped": None, "stop_source": None, "failure": None, "failures": [], "success": False,
              "cut_occurred": False, "record_errors": {},
              "outcome": {"failures": [], "not_reached": {}, "unchecked": {}, "success": False},
              "press": {"plan_source": "first_episode", "gate": gate}}
    record.update(fields)
    return record


def _failed(*names):
    """A made episode's fields when the evaluator judged the named kinds failed: its failure cells and its outcome."""
    return {"failure": names[0] if names else None, "failures": list(names),
            "outcome": {"failures": list(names), "not_reached": {}, "unchecked": {}, "success": False}}


def _assigned(args):
    return {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if "=" in a}


def _unset(args):
    return [args[i + 1] for i, a in enumerate(args) if a == "-u"]


GUARD_SWITCHES = ("CAMERA_GUARD_ONLY", "WRIST_MOUNTS_JSON")  # the runner's guard diagnostics (B6)


def _inherited_env(**extra):
    """This process's environment without the guard switches, plus extra: a switch in the shell cannot change a wrapper test."""
    env = {name: value for name, value in os.environ.items() if name not in GUARD_SWITCHES}
    env.update(extra)
    return env


def _batch(outcomes, first_pinned=True):
    """The batch state after the given episodes, in order. An outcome is ("made", gate[, fields]), ("refused",), ("crash", rc) or ("gpu",).
    Returns (config, notes, records, refusals), the arguments of the batch functions."""
    config = tb.make_config(PIN)
    notes, records, refusals = {}, {}, {}
    for index, outcome in enumerate(outcomes):
        entry = config["schedule"][index]
        seed, kind = entry["seed"], outcome[0]
        rc = {"made": 0, "refused": 1, "gpu": 75}.get(kind)
        if kind == "made":
            fields = outcome[2] if len(outcome) > 2 else {}
            records[seed] = _record(outcome[1], layout_pinned=(first_pinned if index == 0 else True), **fields)
        elif kind == "refused":
            refusals[seed] = {"seed": seed, "reason": "plan_gap", "draws": {}, "detail": {}}
        elif kind == "crash":
            rc = outcome[1]
        notes[index] = {"index": index, "seed": seed, "sigma_mm": entry["sigma_mm"], "rc": rc, "seconds": 1}
    return config, notes, records, refusals


def _result(config, notes, records, refusals):
    return tb.batch_result(config, notes, records, refusals, plan_gap.summarize_skips([]))


# ------------------------------------------------------------------------------------------------------------------------- the schedule
def test_the_schedule_is_seeds_0_to_9_at_sigma_0_then_10_to_19_at_10_mm():
    episodes = tb.schedule()
    assert [e["index"] for e in episodes] == list(range(20))
    assert [e["seed"] for e in episodes] == list(range(20))
    assert {e["sigma_mm"] for e in episodes[:10]} == {0.0}
    assert {e["sigma_mm"] for e in episodes[10:]} == {10.0}


def test_a_schedule_that_repeats_a_seed_is_refused():
    with pytest.raises(ValueError, match="repeats a seed"):
        tb.schedule(clean_seeds=(0, 1), noisy_seeds=(1, 2))


def test_the_pin_must_be_64_lowercase_hex_digits():
    for bad in ("ABC", PIN.upper(), PIN[:-1], None, 12):
        with pytest.raises(ValueError, match="layout pin"):
            tb.make_config(bad)
    assert tb.make_config(PIN)["layout_sha256"] == PIN


def test_a_stiffness_must_be_a_positive_finite_number_and_is_kept_as_a_float():
    for bad in (0, -1.0, "nan", "inf", "abc"):
        with pytest.raises(ValueError, match="PRESS_K_NMM"):
            tb.make_config(PIN, press_k_nmm=bad)
    assert tb.make_config(PIN, press_k_nmm="1.9")["press_k_nmm"] == 1.9
    assert tb.make_config(PIN)["press_k_nmm"] is None


def test_the_left_kp_value_is_one_token_and_is_unset_by_default():
    for bad in ("", "a b", "0.5\n1"):
        with pytest.raises(ValueError, match="TOFU_LEFT_KP"):
            tb.make_config(PIN, tofu_left_kp=bad)
    assert tb.make_config(PIN, tofu_left_kp="0.5")["tofu_left_kp"] == "0.5"
    assert tb.make_config(PIN)["tofu_left_kp"] is None


# --------------------------------------------------------------------------------------------------------- each episode's environment
def test_every_episode_sets_its_seed_sigma_pin_log_and_the_compat_libraries():
    config = tb.make_config(PIN)
    assigned = _assigned(tb.episode_env_args(config, tb.schedule()[12], "/logs/s12.log", {"layout_pinned": True}))
    assert assigned["SEED"] == "12" and assigned["SIGMA_MM"] == "10" and assigned["DIAG"] == "0"
    assert assigned["LAYOUT_SHA256"] == PIN and assigned["RUN_LOG"] == "/logs/s12.log"
    assert assigned["LD_LIBRARY_PATH"] == tb.COMPAT_LIB
    assert _assigned(tb.episode_env_args(config, tb.schedule()[0], "/logs/s0.log"))["SIGMA_MM"] == "0"


def test_the_one_off_overrides_are_unset_so_a_value_exported_in_the_shell_cannot_reach_the_batch():
    args = tb.episode_env_args(tb.make_config(PIN), tb.schedule()[0], "/logs/s0.log")
    unset = _unset(args)
    for name in ("CUT_MM", "FORCE_PER_MM_N", "PRESS_TICKS_CAP", "TOFU_LOOK", "PRESS_K_NMM", "TOFU_LEFT_KP"):
        assert name in unset
    assert not set(unset) & set(_assigned(args))


def test_the_guard_switches_are_unset_for_every_episode_whatever_the_optional_settings_are():
    configs = (tb.make_config(PIN), tb.make_config(PIN, press_k_nmm=1.9, tofu_left_kp="0.5"))
    for config in configs:
        for entry in tb.schedule():
            args = tb.episode_env_args(config, entry, "/l.log", {"layout_pinned": True})
            assert set(GUARD_SWITCHES) <= set(_unset(args)), entry
            assert not set(GUARD_SWITCHES) & set(_assigned(args)), entry


def test_the_frozen_stiffness_reaches_every_episode_episode_0_included():
    config = tb.make_config(PIN, press_k_nmm=1.9)
    args0 = tb.episode_env_args(config, tb.schedule()[0], "/l.log")  # episode 0 needs no first record
    assert _assigned(args0)["PRESS_K_NMM"] == "1.9" and "PRESS_K_NMM" not in _unset(args0)
    args1 = tb.episode_env_args(config, tb.schedule()[1], "/l.log", {"layout_pinned": True})
    assert _assigned(args1)["PRESS_K_NMM"] == "1.9" and "PRESS_K_NMM" not in _unset(args1)


def test_without_a_stiffness_every_episode_takes_the_first_episode_plan():
    config = tb.make_config(PIN)
    for index in (0, 5):
        args = tb.episode_env_args(config, tb.schedule()[index], "/l.log", {"layout_pinned": True})
        assert "PRESS_K_NMM" in _unset(args) and "PRESS_K_NMM" not in _assigned(args)


def test_the_frozen_stiffness_changes_only_its_own_variable_in_every_episode():
    plain, frozen = tb.make_config(PIN), tb.make_config(PIN, press_k_nmm=1.9)
    for entry in tb.schedule():
        first = {"layout_pinned": True}
        without = tb.episode_env_args(plain, entry, "/l.log", first)
        with_k = tb.episode_env_args(frozen, entry, "/l.log", first)
        assert set(_unset(with_k)) == set(_unset(without)) - {"PRESS_K_NMM"}, entry
        assert {k: v for k, v in _assigned(with_k).items() if k != "PRESS_K_NMM"} == _assigned(without), entry
        assert _assigned(with_k)["PRESS_K_NMM"] == "1.9", entry


def test_the_left_kp_is_set_only_when_the_batch_names_it():
    args = tb.episode_env_args(tb.make_config(PIN), tb.schedule()[3], "/l.log", {"layout_pinned": True})
    assert "TOFU_LEFT_KP" in _unset(args) and "TOFU_LEFT_KP" not in _assigned(args)
    args = tb.episode_env_args(tb.make_config(PIN, tofu_left_kp="0.5"), tb.schedule()[3], "/l.log", {"layout_pinned": True})
    assert _assigned(args)["TOFU_LEFT_KP"] == "0.5"


def test_a_later_episode_is_refused_when_the_first_record_does_not_say_layout_pinned_true():
    config = tb.make_config(PIN)
    for first in (None, {"layout_pinned": False}, {}):
        with pytest.raises(ValueError, match="layout_pinned"):
            tb.episode_env_args(config, tb.schedule()[1], "/l.log", first)
    tb.episode_env_args(config, tb.schedule()[0], "/l.log")  # episode 0 needs no first record


def test_the_batch_classifies_every_variable_the_runner_reads_and_no_name_twice():
    source = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    read = {a or b for a, b in _RUNNER_ENV.findall(source)}
    read = {n for n in read if not n.startswith("SIMFOUNDRY_")}  # scrub-induced: the runner's path defaults (docs/ENVIRONMENT_PATHS.md) pass through as they are
    assert read, "found no os.environ reads in episode_tofu.py: the pattern is out of date"
    names = [name for group in (tb.OWNED, tb.OPTIONAL, tb.UNSET, tb.LEFT_TO_RUNNER) for name in group]
    assert len(names) == len(set(names)), "a name is in two groups"
    assert read - set(names) == set(), f"the runner reads names the batch does not classify: {sorted(read - set(names))}"


# -------------------------------------------------------------------------------------------------------------------------- the press stops
def test_the_stop_limit_is_the_coordinators_three():
    assert press_control.STOP_GATE_FAILURES == 3


def test_a_gate_failure_is_a_press_gate_that_ran_and_did_not_pass():
    assert tb.gate_failed(_record(FAIL))
    assert not tb.gate_failed(_record(PASS))
    assert not tb.gate_failed(_record(None))
    assert not tb.gate_failed({})


def test_a_press_stop_is_a_stopped_record_or_a_failed_gate():
    assert tb.press_stop(_record(None, stopped="press_no_contact"))
    assert tb.press_stop(_record(FAIL))  # a failed gate counts even without a stopped value
    assert not tb.press_stop(_record(PASS))
    assert not tb.press_stop(_record(None))


def test_three_press_stops_go_on_and_four_stop_the_batch():
    config, notes, records, refusals = _batch([("made", FAIL)] * 3)
    assert tb.stop_reason(config, notes, records, refusals) is None
    config, notes, records, refusals = _batch([("made", FAIL)] * 4)
    assert tb.stop_reason(config, notes, records, refusals) == (
        "4 press stops (controller stops and failed gates), more than 3")


def test_four_controller_stops_with_no_gate_failure_stop_the_batch():
    controller = ("made", PASS, {"stopped": "press_no_contact", "stop_source": "controller"})
    config, notes, records, refusals = _batch([controller] * 4)
    assert tb.stop_reason(config, notes, records, refusals).startswith("4 press stops")
    counts = _result(config, notes, records, refusals)["counts"]
    assert counts["gate_failures"] == 0 and counts["press_stops"] == 4


def test_up_to_three_mixed_press_stops_go_on_and_the_gate_failure_is_reported_beside_them():
    outcomes = [("made", PASS, {"stopped": "press_no_contact", "stop_source": "controller"}),
                ("made", PASS, {"stopped": "press_tick_cap", "stop_source": "guard"}),
                ("made", FAIL, {"stopped": "1_force", "stop_source": "gate"})]
    config, notes, records, refusals = _batch(outcomes)
    assert tb.stop_reason(config, notes, records, refusals) is None
    counts = _result(config, notes, records, refusals)["counts"]
    assert counts["press_stops"] == 3 and counts["gate_failures"] == 1
    assert counts["press_stops_by_source"] == {"controller": 1, "gate": 1, "guard": 1}


def test_a_press_stop_without_a_stop_source_is_counted_as_unrecorded():
    outcomes = [("made", PASS, {"stopped": "time_out"}),
                ("made", PASS, {"stopped": "press_no_contact", "stop_source": "controller"})]
    config, notes, records, refusals = _batch(outcomes)
    assert tb.stop_reason(config, notes, records, refusals) is None
    assert _result(config, notes, records, refusals)["counts"]["press_stops_by_source"] == {"controller": 1, "unrecorded": 1}


def test_a_press_stop_whose_outcome_has_only_not_reached_is_not_stopped_by_the_unchecked_rule():
    fields = {"stopped": "press_no_contact", "stop_source": "controller",
              "outcome": {"failures": ["press_no_contact"], "not_reached": {"P3": "the press ended in P2b"}, "unchecked": {},
                          "success": False}}
    config, notes, records, refusals = _batch([("made", PASS, fields)])
    assert tb.stop_reason(config, notes, records, refusals) is None


def test_a_named_failure_is_neither_counted_nor_a_stop():
    fields = {"failure": "arm_collision", "failures": ["arm_collision"], "success": False}
    config, notes, records, refusals = _batch([("made", PASS, fields)])
    assert tb.stop_reason(config, notes, records, refusals) is None
    counts = _result(config, notes, records, refusals)["counts"]
    assert counts["press_stops"] == 0 and counts["gate_failures"] == 0


# ---------------------------------------------------------------------------------------------------------------- the camera stop
@pytest.mark.parametrize("position", [0, 2, 5])
def test_a_camera_invalid_episode_stops_the_batch_at_once_wherever_it_is(position):
    outcomes = [("made", PASS)] * 6
    outcomes[position] = ("made", PASS, _failed("camera_invalid"))
    config, notes, records, refusals = _batch(outcomes)
    reason = f"camera_invalid: s{position} (episode {position})"
    assert tb.stop_reason(config, notes, records, refusals) == reason
    assert _result(config, notes, records, refusals)["stop"] == {"stopped": True, "reason": reason}


@pytest.mark.parametrize("failures", [("camera_invalid",), ("knife_not_down", "camera_invalid")])
def test_a_camera_invalid_failure_stops_the_batch_whatever_else_the_episode_failed_on(failures):
    config, notes, records, refusals = _batch([("made", PASS), ("made", PASS, _failed(*failures))])
    assert tb.stop_reason(config, notes, records, refusals) == "camera_invalid: s1 (episode 1)"


def test_the_first_camera_invalid_episode_gives_the_reason_when_later_ones_fail_too():
    outcomes = [("made", PASS), ("made", PASS, _failed("camera_invalid")), ("made", PASS, _failed("camera_invalid"))]
    config, notes, records, refusals = _batch(outcomes)
    assert tb.stop_reason(config, notes, records, refusals) == "camera_invalid: s1 (episode 1)"


def test_the_camera_rule_reads_the_outcome_cell_not_only_the_top_level_failures():
    config, notes, records, refusals = _batch([("made", PASS, {"failures": ["camera_invalid"], "failure": "camera_invalid"})])
    assert tb.stop_reason(config, notes, records, refusals) is None


def test_other_failure_names_and_clean_episodes_do_not_stop_the_batch():
    outcomes = [("made", PASS, _failed("knife_not_down")), ("made", PASS, _failed("arm_collision", "1_force"))]
    outcomes += [("made", PASS)] * 18  # the whole plan of 20 episodes
    config, notes, records, refusals = _batch(outcomes)
    assert tb.stop_reason(config, notes, records, refusals) is None
    assert _result(config, notes, records, refusals)["stop"] == {"stopped": False, "reason": None}


@pytest.mark.parametrize("earlier, reason", [
    (("crash", 1), "crashed: s0 (episode 0, exit 1)"),
    (("gpu",), "gpu_refused: s0 (episode 0, exit 75)"),
])
def test_a_crash_or_a_gpu_refusal_before_a_camera_failure_is_the_reason(earlier, reason):
    config, notes, records, refusals = _batch([earlier, ("made", PASS, _failed("camera_invalid"))])
    assert tb.stop_reason(config, notes, records, refusals) == reason


def test_an_exception_after_a_camera_invalid_record_is_the_reason():
    config, notes, records, refusals = _batch([("made", PASS, _failed("camera_invalid"))])
    notes[0]["rc"] = 1
    assert tb.stop_reason(config, notes, records, refusals) == (
        "s0 (episode 0) exited 1 after its record was written (an exception)")


def test_a_record_problem_comes_before_the_camera_failure_in_the_same_or_an_earlier_episode():
    problem = {"record_errors": {"board_pose": {"first_error": "IndexError: index 3", "count": 2}}}
    reason = "s0 (episode 0): record_errors board_pose: IndexError: index 3"
    config, notes, records, refusals = _batch([("made", PASS, problem), ("made", PASS, _failed("camera_invalid"))])
    assert tb.stop_reason(config, notes, records, refusals) == reason
    config, notes, records, refusals = _batch([("made", PASS, {**_failed("camera_invalid"), **problem})])
    assert tb.stop_reason(config, notes, records, refusals) == reason


# ------------------------------------------------------------------------------------------------------------------ the immediate stops
def test_an_exception_after_the_record_stops_at_once():
    config, notes, records, refusals = _batch([("made", PASS)])
    notes[0]["rc"] = 1
    assert tb.stop_reason(config, notes, records, refusals) == "s0 (episode 0) exited 1 after its record was written (an exception)"


def test_record_errors_stop_at_once_and_the_reason_names_the_seed_cell_and_first_line():
    fields = {"record_errors": {"board_pose": {"first_error": "IndexError: index 3", "count": 2}}}
    config, notes, records, refusals = _batch([("made", PASS, fields), ("made", PASS)])
    assert tb.stop_reason(config, notes, records, refusals) == "s0 (episode 0): record_errors board_pose: IndexError: index 3"


def test_an_unchecked_outcome_stops_at_once_and_the_reason_names_the_kind_and_its_reason():
    fields = {"outcome": {"failures": [], "not_reached": {}, "unchecked": {"board_contacts": "the contact subscription failed"},
                          "success": False}}
    config, notes, records, refusals = _batch([("made", PASS, fields)])
    assert tb.stop_reason(config, notes, records, refusals) == (
        "s0 (episode 0): outcome.unchecked board_contacts: the contact subscription failed")


@pytest.mark.parametrize("mutate, expected", [
    (lambda r: r.pop("record_errors"), "has no record_errors cell"),
    (lambda r: r.__setitem__("record_errors", None), "has no record_errors cell"),
    (lambda r: r.pop("outcome"), "has no outcome dict"),
    (lambda r: r.__setitem__("outcome", "ok"), "has no outcome dict"),
    (lambda r: r["outcome"].pop("unchecked"), "has no unchecked cell"),
], ids=["no-record_errors", "record_errors-None", "no-outcome", "outcome-not-dict", "no-unchecked"])
def test_a_missing_or_malformed_cell_stops_at_once(mutate, expected):
    config, notes, records, refusals = _batch([("made", PASS)])
    mutate(records[0])
    reason = tb.stop_reason(config, notes, records, refusals)
    assert reason is not None and expected in reason


def test_the_status_of_an_episode():
    assert tb.episode_status(None, None, None) == "not_run"
    assert tb.episode_status({"rc": 1}, {"layout_pinned": True}, None) == "made"
    assert tb.episode_status({"rc": 1}, None, {"reason": "plan_gap"}) == "refused"
    assert tb.episode_status({"rc": 75}, None, None) == "gpu_refused"
    assert tb.episode_status({"rc": 0}, None, None) == "crashed"
    assert tb.episode_status({"rc": 139}, None, None) == "crashed"


def test_a_crashed_episode_stops_the_batch_and_the_reason_names_it():
    config, notes, records, refusals = _batch([("made", PASS), ("crash", 1)])
    assert tb.stop_reason(config, notes, records, refusals) == "crashed: s1 (episode 1, exit 1)"


def test_a_gpu_refusal_stops_the_batch():
    config, notes, records, refusals = _batch([("made", PASS), ("gpu",)])
    assert tb.stop_reason(config, notes, records, refusals) == "gpu_refused: s1 (episode 1, exit 75)"


def test_a_first_episode_without_a_pin_stops_the_batch():
    config, notes, records, refusals = _batch([("made", PASS)], first_pinned=False)
    assert "layout pin" in tb.stop_reason(config, notes, records, refusals)


def test_a_first_episode_refused_by_the_seed_rule_stops_the_batch():
    config, notes, records, refusals = _batch([("refused",)])
    assert "layout pin" in tb.stop_reason(config, notes, records, refusals)


def test_a_refused_seed_is_a_row_and_neither_a_press_stop_nor_a_stop():
    config, notes, records, refusals = _batch([("made", FAIL), ("refused",), ("made", FAIL)])
    assert tb.stop_reason(config, notes, records, refusals) is None
    statuses = [row["status"] for row in tb.result_rows(config, notes, records, refusals)]
    assert statuses[:3] == ["made", "refused", "made"] and statuses[3:] == ["not_run"] * 17


# ----------------------------------------------------------------------------------------------------------------------- the result table
def test_the_result_table_keeps_the_failure_names_of_a_made_episode_and_the_reason_of_a_refusal():
    outcome = ("made", FAIL, {"success": False, "failure": "1_force", "failures": ["1_force", "4_face_spot"], "cut_occurred": True,
                              "stopped": "1_force", "stop_source": "gate"})
    config, notes, records, refusals = _batch([outcome, ("refused",), ("crash", 1)])
    rows = tb.result_rows(config, notes, records, refusals)
    made = rows[0]
    assert made["status"] == "made" and made["failures"] == ["1_force", "4_face_spot"] and made["failure"] == "1_force"
    assert made["success"] is False and made["gate_failed"] is True and made["press_stop"] is True and made["stop_source"] == "gate"
    assert made["cut_occurred"] is True and made["plan_source"] == "first_episode"
    assert rows[1]["status"] == "refused" and rows[1]["refusal"] == "plan_gap"
    assert rows[2]["status"] == "crashed" and rows[2]["rc"] == 1 and rows[2]["seconds"] == 1
    assert rows[3]["status"] == "not_run" and rows[3]["rc"] is None


def test_the_totals_and_the_stop_of_a_batch_that_crashed():
    config, notes, records, refusals = _batch([("made", PASS, {"success": True}), ("refused",),
                                               ("made", FAIL, {"success": True}), ("crash", 1)])
    result = tb.batch_result(config, notes, records, refusals, plan_gap.summarize_skips([{"reason": "plan_gap"}]))
    counts = result["counts"]
    assert counts["planned"] == 20 and counts["made"] == 2 and counts["refused"] == 1 and counts["crashed"] == 1 and counts["not_run"] == 16
    assert counts["success"] == 2 and counts["failed"] == 0 and counts["gate_failures"] == 1
    assert counts["press_stops"] == 1 and counts["press_stops_by_source"] == {"unrecorded": 1}
    assert result["stop"] == {"stopped": True, "reason": "crashed: s3 (episode 3, exit 1)"}
    assert result["skipped"] == {"n_skipped": 1, "counts_by_reason": {"plan_gap": 1}}
    assert json.loads(json.dumps(result))["counts"] == counts


def test_a_row_carries_the_generator_commit_its_record_names():
    config, notes, records, refusals = _batch([("made", PASS, {"generator_commit": "3f1a2b4c"})])
    assert tb.result_rows(config, notes, records, refusals)[0]["generator_commit"] == "3f1a2b4c"


def test_the_batch_lists_one_generator_commit_when_every_episode_ran_on_it():
    config, notes, records, refusals = _batch([("made", PASS, {"generator_commit": "3f1a2b4c"})] * 3)
    assert _result(config, notes, records, refusals)["generator_commits"] == ["3f1a2b4c"]


def test_a_record_without_a_commit_is_none_and_is_left_out_of_the_list():
    config, notes, records, refusals = _batch([("made", PASS, {"generator_commit": "3f1a2b4c"}), ("made", PASS), ("refused",)])
    rows = tb.result_rows(config, notes, records, refusals)
    assert rows[1]["generator_commit"] is None and rows[2]["generator_commit"] is None
    assert _result(config, notes, records, refusals)["generator_commits"] == ["3f1a2b4c"]


def test_episodes_on_two_commits_list_two_commits():
    outcomes = [("made", PASS, {"generator_commit": "3f1a2b4c"}), ("made", PASS, {"generator_commit": "9e8d7c6b"}),
                ("made", PASS, {"generator_commit": "3f1a2b4c"})]
    config, notes, records, refusals = _batch(outcomes)
    assert _result(config, notes, records, refusals)["generator_commits"] == ["3f1a2b4c", "9e8d7c6b"]


def test_a_batch_that_ran_every_episode_within_the_limit_is_not_stopped():
    config, notes, records, refusals = _batch([("made", PASS)] * 20)
    result = _result(config, notes, records, refusals)
    assert result["stop"] == {"stopped": False, "reason": None}
    assert result["counts"]["made"] == 20 and result["counts"]["not_run"] == 0


# ------------------------------------------------------------------------------------------------- the batch folder and the command line
def test_a_batch_folder_must_be_new(tmp_path):
    batch = tmp_path / "batch"
    tb.start(str(batch), PIN)
    with pytest.raises(ValueError, match="not new"):
        tb.start(str(batch), PIN)


def test_a_malformed_pin_is_refused_before_the_folder_is_made(tmp_path, capsys):
    batch = tmp_path / "batch"
    assert tb.main(["start", "--batch", str(batch), "--layout-sha256", "xyz"]) == 2
    assert not batch.exists()
    assert "layout pin" in capsys.readouterr().err


def test_the_command_line_runs_a_batch_folder_from_start_to_result(tmp_path, capsys):
    batch = tmp_path / "batch"
    assert tb.main(["start", "--batch", str(batch), "--layout-sha256", PIN, "--press-k-nmm", "1.9"]) == 0
    assert tb.main(["plan", "--batch", str(batch)]) == 0
    plan = capsys.readouterr().out.splitlines()
    assert len(plan) == 20 and plan[0] == "0 0 0" and plan[10] == "10 10 10"
    assert tb.main(["next", "--batch", str(batch)]) == 0  # no episode has run yet
    assert capsys.readouterr().out.strip() == "go"
    assert tb.main(["env", "--batch", str(batch), "--index", "0", "--run-log", "/logs/s0.log"]) == 0
    env0 = capsys.readouterr().out.splitlines()
    assert "-u" in env0 and "SEED=0" in env0 and "PRESS_K_NMM=1.9" in env0  # the frozen stiffness reaches episode 0 too
    # episode 0 ran: its folder's record says layout_pinned true
    (batch / "s0").mkdir()
    (batch / "s0" / "episode.json").write_text(json.dumps(_record(PASS)), encoding="utf-8")
    assert tb.main(["note", "--batch", str(batch), "--index", "0", "--rc", "0", "--seconds", "12"]) == 0
    assert tb.main(["note", "--batch", str(batch), "--index", "0", "--rc", "0", "--seconds", "12"]) == 2  # one note per episode
    capsys.readouterr()
    assert tb.main(["env", "--batch", str(batch), "--index", "1", "--run-log", "/logs/s1.log"]) == 0
    assert "PRESS_K_NMM=1.9" in capsys.readouterr().out.splitlines()
    # episode 1 is refused by the runner's seed rule: its refusal goes to skipped_seeds.json
    plan_gap.record_refusal(str(batch), 1, {}, "plan_gap", {"phase": "P1"})
    assert tb.main(["note", "--batch", str(batch), "--index", "1", "--rc", "1", "--seconds", "3"]) == 0
    assert tb.main(["next", "--batch", str(batch)]) == 0
    assert tb.main(["finish", "--batch", str(batch)]) == 3  # stopped: the batch ended before episode 2
    result = json.loads((batch / "batch_result.json").read_text(encoding="utf-8"))
    assert result["counts"]["made"] == 1 and result["counts"]["refused"] == 1 and result["skipped"]["n_skipped"] == 1
    assert result["stop"]["stopped"] is True and "before episode 2" in result["stop"]["reason"]


def test_a_batch_that_ran_its_whole_plan_finishes_with_exit_0(tmp_path):
    batch = tmp_path / "batch"
    assert tb.main(["start", "--batch", str(batch), "--layout-sha256", PIN]) == 0
    for entry in tb.schedule():
        folder = batch / tb.episode_name(entry["seed"])
        folder.mkdir()
        (folder / "episode.json").write_text(json.dumps(_record(PASS, generator_commit="3f1a2b4c")), encoding="utf-8")
        assert tb.main(["note", "--batch", str(batch), "--index", str(entry["index"]), "--rc", "0", "--seconds", "1"]) == 0
    assert tb.main(["finish", "--batch", str(batch)]) == 0
    result = json.loads((batch / "batch_result.json").read_text(encoding="utf-8"))
    assert result["stop"] == {"stopped": False, "reason": None} and result["counts"]["made"] == 20
    assert result["generator_commits"] == ["3f1a2b4c"]
    assert {row["generator_commit"] for row in result["rows"]} == {"3f1a2b4c"}


def test_next_prints_stop_and_exits_3_after_a_crash(tmp_path, capsys):
    batch = tmp_path / "batch"
    tb.start(str(batch), PIN)
    tb.note(str(batch), 0, 1, 5)
    assert tb.main(["next", "--batch", str(batch)]) == 3
    assert capsys.readouterr().out.startswith("stop: crashed: s0")


def test_the_camera_stop_reaches_next_and_the_batch_result_from_the_command_line(tmp_path, capsys):
    batch = tmp_path / "batch"
    assert tb.main(["start", "--batch", str(batch), "--layout-sha256", PIN]) == 0
    for index in (0, 1):
        folder = batch / f"s{index}"
        folder.mkdir()
        fields = _failed("camera_invalid") if index == 1 else {}
        (folder / "episode.json").write_text(json.dumps(_record(PASS, **fields)), encoding="utf-8")
        assert tb.main(["note", "--batch", str(batch), "--index", str(index), "--rc", "0", "--seconds", "1"]) == 0
    capsys.readouterr()
    assert tb.main(["next", "--batch", str(batch)]) == 3
    assert capsys.readouterr().out.strip() == "stop: camera_invalid: s1 (episode 1)"
    assert tb.main(["finish", "--batch", str(batch)]) == 3
    result = json.loads((batch / "batch_result.json").read_text(encoding="utf-8"))
    assert result["stop"] == {"stopped": True, "reason": "camera_invalid: s1 (episode 1)"}
    assert result["rows"][1]["status"] == "made" and result["rows"][1]["failures"] == ["camera_invalid"]


def test_the_press_k_help_names_the_formal_first_episode_value(capsys):
    with pytest.raises(SystemExit):
        tb.main(["start", "--help"])
    assert "press.summary.k_measured_N_mm" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------------------- the wrapper and the driver
def test_the_wrapper_parses():
    subprocess.run(["bash", "-n", str(WRAPPER)], check=True)


def test_the_wrapper_help_names_the_executor_and_the_source_of_the_stiffness():
    proc = subprocess.run(["bash", str(WRAPPER), "--help"], capture_output=True, text=True, check=True)
    assert "BATCH_GPU_WHO" in proc.stdout and "press.summary.k_measured_N_mm" in proc.stdout and "camera_invalid" in proc.stdout


def test_the_wrapper_requires_the_gpu_executor_name_and_passes_it_to_the_lock():
    text = WRAPPER.read_text(encoding="utf-8")
    assert "${BATCH_GPU_WHO:?" in text
    assert "BATCH_GPU_WHO:-" not in text and "WHO_ARGS" not in text
    assert 'gpu_run.sh" --who "$GPU_WHO"' in text


def test_without_the_executor_name_the_wrapper_stops_before_any_folder(tmp_path):
    env = {k: v for k, v in _inherited_env().items() if k != "BATCH_GPU_WHO"}
    env.update({"BATCH_DIR": str(tmp_path / "batch"), "BATCH_LAYOUT_SHA256": PIN})
    proc = subprocess.run(["bash", str(WRAPPER)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0 and "BATCH_GPU_WHO" in proc.stderr
    assert not (tmp_path / "batch").exists()


def test_an_executor_name_with_a_pipe_is_refused_before_any_folder(tmp_path):
    env = _inherited_env(BATCH_DIR=str(tmp_path / "batch"), BATCH_LAYOUT_SHA256=PIN, BATCH_GPU_WHO="a|b")
    proc = subprocess.run(["bash", str(WRAPPER)], env=env, capture_output=True, text=True)
    assert proc.returncode == 2 and "'|'" in proc.stderr
    assert not (tmp_path / "batch").exists()


@pytest.mark.parametrize("name", GUARD_SWITCHES)
def test_the_wrapper_refuses_a_shell_that_exports_a_guard_switch_before_any_folder(tmp_path, name):
    env = _inherited_env(BATCH_DIR=str(tmp_path / "batch"), BATCH_LAYOUT_SHA256=PIN, BATCH_GPU_WHO="coder1", **{name: "1"})
    proc = subprocess.run(["bash", str(WRAPPER)], env=env, capture_output=True, text=True)
    assert proc.returncode == 2 and f"refused: {name} is set in this shell" in proc.stderr
    assert not (tmp_path / "batch").exists()


def test_the_wrapper_exits_with_the_drivers_finish_status():
    lines = [line for line in WRAPPER.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[-1].rstrip() == '"$PY" "$DRIVER" finish --batch "$BATCH"'


def test_the_wrapper_reads_only_its_own_prefixed_inputs_so_a_shell_export_cannot_set_a_batch_knob():
    text = WRAPPER.read_text(encoding="utf-8")
    for name in ("PRESS_K_NMM", "TOFU_LEFT_KP", "CUT_MM", "FORCE_PER_MM_N", "PRESS_TICKS_CAP"):
        assert "$" + name not in text and "${" + name not in text


def test_the_driver_reads_no_undefined_name_and_binds_its_calls():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_elrobot_static_checks as static  # the lead's checks: undefined names and the call binder
    source = (TWOARM / "tofu_batch.py").read_text(encoding="utf-8")
    assert static.undefined_names(source) == []
    problems, checked = static.call_problems(source, "tofu_batch.py")
    assert problems == [] and checked > 0
