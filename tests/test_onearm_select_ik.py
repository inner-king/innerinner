# SPDX-License-Identifier: Apache-2.0
"""select_demos.py's rule for the ElRobot's IK: an episode whose IK is over the limit is not accepted; an episode with no such key (the Franka's)
is judged exactly as before. The rule reads outcome.ik_over_limit (written by the generator for the ElRobot only).

The mutant deletes the rule: an over-limit episode with the same numbers is then accepted, so this test catches it.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SELECT = REPO / "scripts" / "cutting" / "policy" / "select_demos.py"


def _load(path, name="select_demos_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _episode(folder, name, ik_over=None):
    """A good episode's JSON and arrays: cut through, two pieces, the knife held, no force, the tracking inside its limit. ``ik_over`` is
    written as outcome.ik_over_limit when given; left out (None) for an episode with no such key (the Franka's)."""
    folder.mkdir(parents=True, exist_ok=True)
    outcome = {"cut_complete": True, "connected_pieces": 2, "second_piece_frac": 0.5, "edge_min_above_board_mm": 6.0,
               "board_moved_mm": 0.0, "held": True, "hand_drift_deg": 0.0}
    if ik_over is not None:
        outcome["ik_over_limit"] = ik_over
    info = {"seed": 0, "draw": {}, "outcome": outcome}
    steps = np.zeros((10, 10), dtype=np.float32)
    steps[:, 5] = 0.5  # pos_err_mm, under the 5 mm limit
    state = np.zeros((10, 16), dtype=np.float32)
    np.savez(folder / f"{name}.npz", steps=steps, state=state, t=np.arange(10) * 0.01)
    (folder / f"{name}.json").write_text(json.dumps(info), encoding="utf-8")
    return folder / f"{name}.json"


def test_an_episode_over_the_ik_limit_is_rejected_and_the_others_are_judged_as_before(tmp_path):
    sel = _load(SELECT)
    over = sel.judge(_episode(tmp_path / "over", "ep_00000", ik_over=True))
    within = sel.judge(_episode(tmp_path / "within", "ep_00000", ik_over=False))
    franka = sel.judge(_episode(tmp_path / "franka", "ep_00000", ik_over=None))
    assert over["accepted"] is False and "IK over limit" in over["why"], over
    assert within["accepted"] is True and within["why"] == [], within
    assert franka["accepted"] is True and franka["why"] == [], franka  # no key: no rule, as before


def test_the_mutant_that_deletes_the_rule_accepts_the_over_limit_episode(tmp_path):
    src = SELECT.read_text(encoding="utf-8")
    old = '    if o.get("ik_over_limit"):  # an ElRobot episode whose IK missed the hand target by more than the limit (elrobot_onearm); no key: no rule\n        why.append("IK over limit")\n'
    assert src.count(old) == 1, "the rule's lines are not unique in select_demos.py"
    mutant_dir = tmp_path / "mutant"
    mutant_dir.mkdir()
    mutant = mutant_dir / "select_demos.py"
    mutant.write_text(src.replace(old, ""), encoding="utf-8")
    sel = _load(mutant, name="select_demos_mutant")
    assert sel.judge(_episode(tmp_path / "over", "ep_00000", ik_over=True))["accepted"] is True  # the mutant lets it through
