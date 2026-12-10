# SPDX-License-Identifier: Apache-2.0
"""The table of what the draft reaches after its crash (scripts/elrobot/twoarm/T2_AFTER_1521.md) is the analysis's own rendering.

The analysis is tests/t2_after_crash_list.py: it reads the slot-2 draft (commit 5f03c6d, whose run stopped at line 1521) and the draft in
the working tree, and proves by AST which callables the slot-2 run executed. The test regenerates the table and requires the file to match
it exactly, so a change to the draft that moves a row must come with the table. The counts and the lead-named closures are held here too.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "scripts" / "elrobot" / "twoarm" / "T2_AFTER_1521.md"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_after_crash_list as L  # noqa: E402


def test_the_table_file_is_exactly_the_rendering_of_the_analysis():
    # scrub-induced: the committed table says /path/to/simfoundry_logs where the analysis reads the draft's log path (SIMFOUNDRY_LOGS or its default)
    import os
    shown = L.render().replace(os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs"), "/path/to/simfoundry_logs")
    assert TABLE.read_text(encoding="utf-8") == shown, "run: python tests/t2_after_crash_list.py --write"


def test_the_failing_call_and_the_crash_statement_are_where_the_table_says():
    """The slot-2 draft's failing call is background_names_of at 1521 (the traceback's line); the draft under test has it at 1548."""
    old = subprocess.run(["git", "show", f"{L.SLOT2_REF}:scripts/elrobot/twoarm/{L.DRAFT}.py"], cwd=REPO, check=True,
                         capture_output=True).stdout.decode("utf-8").splitlines()
    assert "background_names_of(scene)" in old[L.OLD_CRASH - 1], old[L.OLD_CRASH - 1]
    assert L.RESULT["old_crash"] == L.OLD_CRASH
    assert L.RESULT["new_crash_line"] == 1561, L.RESULT["new_crash_line"]  # one line above it was added (the knife's USD hash)


def test_the_slot_2_draft_against_itself_gives_its_own_run_set():
    """Regression: with the slot-2 draft as both drafts, the proof is the same as before the lambda bodies were counted: 78 RUN.

    The 28 extra callables (264 - 236) are reached only through lambda bodies, which the earlier list did not read. Skipping lambda bodies
    gives back the earlier 236 rows and 78 RUN (checked when the change was made)."""
    old = subprocess.run(["git", "show", f"{L.SLOT2_REF}:scripts/elrobot/twoarm/{L.DRAFT}.py"], cwd=REPO, check=True,
                         capture_output=True).stdout.decode("utf-8")
    run = L.analyze(old, old, set(), new_ref=L.SLOT2_REF)  # both drafts as the slot 2 run had them, modules included
    assert run["counts"] == {"RUN": 78, "NOT_RUN": 186}, run["counts"]


def test_each_run_row_cites_a_log_line_and_each_not_run_row_states_no_proof():
    for item in L.ITEMS + L.ADDED_ITEMS:
        if item["status"] == "RUN":
            assert item["evidence"]["log_line"] is not None, (item["qualname"], item["evidence"])
        else:
            assert item["evidence"] is None and item["chain"] is None, item["qualname"]


def test_the_counts_are_the_ones_the_table_states():
    assert L.COUNTS == {"RUN": 71, "NOT_RUN": 191}, L.COUNTS  # the record code's validate calls two new helpers after the crash point; the bundle adds four more (f, c, e)
    assert L.ADDED_COUNTS == {"RUN": 0, "NOT_RUN": 8}, L.ADDED_COUNTS


def test_the_added_callables_are_the_ones_the_new_code_before_the_crash_reaches():
    """Section B: callables reached only by code the draft adds before its crash (the early notes, the knife's start readings, the G1 start
    block). None of them ran in the slot 2 run, so each is NOT_RUN."""
    names = sorted((i["module"], i["qualname"]) for i in L.ADDED_ITEMS)
    assert names == [("t2_asset_guard", "knife_usd_sha256"), ("t2_early_notes", "merge"), ("t2_knife_start", "fk_residual_mm"), ("t2_knife_start", "joint_error_deg"),
                     ("t2_knife_start", "read_at_start"), ("t2_knife_start", "value_of"), ("t2_mpm_tofu", "run_knife_record"), ("t2_run_readings", "g1_record")], names
    assert all(i["status"] == "NOT_RUN" for i in L.ADDED_ITEMS)


@pytest.mark.parametrize("qualname, ran, path", [
    ("main.capture", "아니오", "루프 포트 인자"),                # the loop's observation closure: only as a port, never called in main
    ("main.knife_pose", "아니오", "루프 포트 인자"),             # the knife closure: no live call before the loop (its two calls are in dead code)
    ("main.gravity", "예", "루프 포트 인자"),                    # the settle start's gravity term (the effort route, the default)
    ("main.apply_targets", "예", "루프 포트 인자"),              # the settle start's drive targets
    ("main.set_wrist_cameras", "예", "main 직접 호출"),          # the warm-up read
    ("main.read_all", "예", "main 직접 호출"),                   # the warm-up read
    ("background_names_of", "예", "main 직접 호출"),             # the failing call: it raised on its first line
    ("edited_scene", "예", "main 직접 호출"),                    # make_env calls it at slot-2 line 685 (t2_scene_apply.py:72)
    ("make_ports", "아니오", "main 직접 호출"),                  # the loop's port factory: first called after the crash
    ("run_episode_loop", "아니오", "main 직접 호출"),            # the loop itself: after the crash
    ("make_step_readings", "아니오", "main 직접 호출"),          # the readings factory: after the crash
    ("make_probe_step.probe_step", "아니오", "루프 포트 인자"),  # the probe closure (main's probe): only through the port
    ("make_step_readings.readings", "아니오", "루프 포트 인자"),  # the step readings closure: only through the port
    ("apply_then_model.apply", "아니오", "루프 포트 인자"),      # apply_targets_model: only through the port
])
def test_the_lead_named_closures_have_the_status_and_path_the_analysis_gives(qualname, ran, path):
    matches = [i for i in L.ITEMS if i["qualname"] == qualname or i["qualname"].endswith("." + qualname)]
    assert matches, f"no row for {qualname}"
    item = matches[0]
    assert ("예" if item["status"] == "RUN" else "아니오") == ran, (qualname, item["status"])
    assert item["path"] == path, (qualname, item["path"])
