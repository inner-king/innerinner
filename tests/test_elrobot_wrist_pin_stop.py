# SPDX-License-Identifier: Apache-2.0
"""The batch driver's reading of the wrist mount pin's refusal (scripts/elrobot/twoarm/tofu_batch.py; coder 2, 2026-11-14; B7).

The runner refuses a wrist mount file that is not the pinned one with a plain SystemExit, before any folder is made: the episode has no
episode.json and no row in skipped_seeds.json. The driver must read that exit as a crash, so the batch stops (stop_reason, the coordinator's stop
rules). The gpu_run.sh lock refusal (exit 75) is the control: it stops the batch too, under its own name."""

import sys
from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_batch as tb  # noqa: E402

CONFIG = {"schedule": [{"index": 0, "seed": 11}, {"index": 1, "seed": 2}]}


def test_an_exit_of_one_with_no_record_and_no_skipped_row_stops_the_batch_as_a_crash():
    reason = tb.stop_reason(CONFIG, {0: {"rc": 1, "seconds": 3}}, {}, {})
    assert reason is not None and reason.startswith("crashed: ") and "exit 1" in reason


def test_the_gpu_lock_refusal_stops_the_batch_under_its_own_name():
    reason = tb.stop_reason(CONFIG, {0: {"rc": 75, "seconds": 0}}, {}, {})
    assert reason is not None and reason.startswith("gpu_refused: ")
