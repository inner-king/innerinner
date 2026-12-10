# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's outcome (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's GO 12, OUTCOME spec 4
and 8). The runner builds one facts dict from its records, gives it to tofu_outcome.evaluate_outcome, and writes the whole verdict for every
episode, a stopped one too. Each fact is guarded on its own. The runner needs the GPU; the facts themselves are checked on the CPU in
tests/test_elrobot_outcome_facts.py."""

import re
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _code_lines(src):
    return [line for line in src.splitlines() if not line.lstrip().startswith("#")]


def test_the_runner_gives_one_facts_dict_to_the_evaluator_and_no_longer_labels_by_the_old_function():
    src = _src()
    assert "import tofu_outcome" in src
    assert "facts = tofu_record.outcome_facts(" in src
    assert "outcome = tofu_outcome.evaluate_outcome(facts)" in src
    assert "episode_outcome(" not in "\n".join(_code_lines(src))  # the old labels are not computed any more (the function stays for its own tests)


def test_every_fact_the_runner_makes_itself_is_guarded_on_its_own_and_named_for_record_errors():
    src = _src()
    assert 'tofu_record.guarded_record(record_errors, "after_gate", after_gate_block, default=None)' in src
    assert 'tofu_record.guarded_record(record_errors, "torque_at_cap", torque_block, default=None)' in src
    assert 'tofu_record.guarded_record(record_errors, "board", lambda: tofu_record.board_record(rec["board_pose"]), default=None)' in src
    assert 'tofu_record.guarded_record(record_errors, "blade_edge_min_mm",' in src
    assert 'tofu_record.after_gate_record(rec["ee_left"], rec["stand_in"], first)' in src
    assert "tofu_record.torque_at_cap_record(steps_demand_all, [tick_stage[t] for t in step_ticks], first_step=0)" in src
    assert "tofu_record.lowest_blade_sample_mm(rec[\"knife_edge_step_mm\"])" in src


def test_the_stop_sources_are_the_four_of_spec_3_and_each_stop_names_its_source():
    src = _src()
    sources = set(re.findall(r'stop_source = "([a-z_]+)"', src))
    assert sources == {"controller", "runner_ik", "guard", "gate"}


def test_the_verdict_is_written_at_the_top_level_so_a_stopped_episode_writes_it_too():
    src = _src()
    lines = src.splitlines()
    assert any(line.startswith('    meta["outcome"] = outcome') for line in lines)  # not under a condition: every episode
    for key in ('meta["failure_where"] = outcome["failure_where"]', 'meta["press_slip_stage"] = outcome["press_slip_stage"]',
                'meta["thresholds"] = outcome["thresholds"]', 'meta["outcome_incomplete"] = outcome["outcome_incomplete"]',
                'meta["failure_kinds"] = list(tofu_outcome.KINDS)'):
        assert key in src, key
    assert '"success": outcome["success"]' in src
    assert '    failure, failures = outcome["failure"], outcome["failures"]' in src
    assert 'meta["failures"] = failures' in src and '"failure": failure' in src


def test_the_success_literal_is_wrapped_in_its_own_block_as_the_copy_table_requires():
    src = _src()
    begin = src.index("# --- 두부 전용 begin: success from the outcome ---")
    end = src.index("# --- 두부 전용 end: success from the outcome ---")
    assert begin < src.index('"success": outcome["success"]') < end
