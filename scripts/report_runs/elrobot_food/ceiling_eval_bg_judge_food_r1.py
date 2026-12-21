# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""FOOD MATRIX r1 (teammate, 12-10; FOOD_MATRIX_PILOT_r2): the box stand-in judge (veg_pilot_r1/ceiling_eval_bg_judge_veg_box_standin_r1.py, ab566abd) with
the pinned pattern changed from [2, 0] to the food rows' [0, 2] (the long axis x cut across); nothing else.
(was: VEG box stand-in r1 (teammate, 12-10; teammate 14:3x): ceiling_eval_bg_judge.py for the cucumber-material 30 x 60 x 15 mm BOX STAND-IN ceiling.
The one change: the cut count is not the tofu's 6 but computed from the run's own arguments (setup.json args.dice [k0, k1] -> k0 + k1 cuts, (k0+1)(k1+1) pieces)
and the record must agree (outcome.dice.planned_cuts and expected_pieces), so a wrong record cannot pass. The tofu judge is untouched.

Judging step of ceiling_eval_bg_r1.sh (EVAL_RULE r14: B mailbox b=2 and D' droid2_270 b=4).

Reads demo_selection, d3_smoke_judge, and safety_verdict from the dprime_eval worktree (override with CEILING_POLICY_DIR
for tests only) so b=4 (droid2_270) is recognized without modifying the running chain's ceiling_b_judge.py.

  demo DIR B     the demonstration to feed back must be ACCEPTED per EVAL_RULE section 3 / demo_selection.judge
                 (recomputed basic agreeing with recorded dice_basic, held, no sim_blown, clean safety, cameras):
                 prints ``accepted`` (exit 0) or ``<state>: <reason>`` (exit 1).
  run DIR        the policy-mode ceiling run's episode: recomputed_basic True (agreeing with recorded dice_basic),
                 held True, sim_blown False, safety clean, joint_clipped_ticks 0, n_cuts 6: prints one line
                 PASS or FAIL with every number (exit 0 / 1).
"""

import json
import os
import sys
from pathlib import Path

POLICY = os.environ.get(
    "CEILING_POLICY_DIR",
    "<REPO>/scripts/cutting/policy",
)
sys.path[:0] = [POLICY, str(Path(POLICY).parent)]
import d3_smoke_judge as J  # noqa: E402
import demo_selection as DS  # noqa: E402
import safety_verdict as SV  # noqa: E402



def judge_demo(d, b):
    """Judge one demonstration directory against background index b via demo_selection."""
    recs = DS.collect([d], b)
    if len(recs) != 1:
        return False, f"{len(recs)} records in {d}, not one"
    row = DS.judge(next(iter(recs.values())))
    ok = row["state"] == "accepted"
    return ok, "accepted" if ok else f"{row['state']}: {row['reason']}"


def judge_run(d):
    """Judge one policy-mode ceiling replay directory against the six ceiling checks."""
    d = Path(d)
    eps = sorted(p for p in d.glob("ep_*.json") if not p.name.endswith("_track.json"))
    if len(eps) != 1:
        return False, f"FAIL: {len(eps)} episode records in {d}, not one"
    ep = eps[0]
    info = json.loads(ep.read_text(encoding="utf-8"))
    setup = json.loads((d / "setup.json").read_text(encoding="utf-8"))
    o = info.get("outcome") or {}
    blown = o.get("sim_blown") is not False
    defect = None
    basic = None
    if not blown:  # a blown solver has no dice verdict (the runner writes None), so nothing is compared
        try:
            basic, missing = J.recomputed_basic(setup, info)
        except (KeyError, TypeError, ValueError, IndexError) as err:
            basic, defect = None, f"dice_basic cannot be recomputed ({type(err).__name__}: {err})"
        else:
            if missing is not None:
                basic, defect = None, f"dice_basic cannot be recomputed ({missing[1]})"
            else:
                basic = bool(basic)
                if bool(o.get("dice_basic")) != basic:
                    defect = (
                        f"the record says dice_basic {o.get('dice_basic')} and the recomputed value is {basic}: "
                        "a defect of the code that wrote it"
                    )
    safety, _ = SV.verdict(ep, info)
    k = (setup.get("args") or {}).get("dice")
    if not (isinstance(k, list) and len(k) == 2 and all(isinstance(v, int) for v in k)):
        return False, f"FAIL: setup.json args.dice is {k!r}, not two whole numbers"
    if k != [0, 2]:  # the food matrix pattern (across the long axis x: 2 cuts, 3 pieces); arguments and record agreeing is not enough
        return False, f"FAIL: args.dice {k} is not the food matrix's [0, 2]"
    N_CUTS = k[0] + k[1]
    want_pieces = (k[0] + 1) * (k[1] + 1)
    dice = o.get("dice") or {}
    n_cuts = dice.get("n_cuts")
    record_agrees = dice.get("planned_cuts") == N_CUTS and dice.get("expected_pieces") == want_pieces
    clipped = o.get("joint_clipped_ticks")
    checks = {
        "basic": basic is True,
        "held": o.get("held") is True,
        "sim_blown": not blown,
        "safety": safety == SV.CLEAN,
        "joint_clipped_ticks": clipped == 0,
        "n_cuts": n_cuts == N_CUTS,
        "recorded_dice_basic_agrees": defect is None,
        "record_cut_plan_agrees_with_args": record_agrees,
    }
    ok = all(checks.values())
    line = (
        f"{'PASS' if ok else 'FAIL'} seed {info.get('seed')} basic={basic} held={o.get('held')} "
        f"sim_blown={o.get('sim_blown')} safety={safety} joint_clipped_ticks={clipped} "
        f"n_cuts={n_cuts} (needs {N_CUTS} from args.dice {k}; record planned_cuts {dice.get('planned_cuts')} expected_pieces {dice.get('expected_pieces')})"
        + ("" if ok else " failed: " + ",".join(k for k, v in checks.items() if not v))
        + (f" [{defect}]" if defect else "")
    )
    return ok, line


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    if kind == "demo" and len(sys.argv) == 4:
        ok, text = judge_demo(sys.argv[2], int(sys.argv[3]))
    elif kind == "run" and len(sys.argv) == 3:
        ok, text = judge_run(sys.argv[2])
    else:
        sys.exit(__doc__)
    print(text)
    sys.exit(0 if ok else 1)
