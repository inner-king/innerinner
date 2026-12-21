# SPDX-License-Identifier: Apache-2.0
"""Dicing demonstrations to keep: every episode the expert dice-judged strict (dice_strict, which already requires a
clear knife plan), none of the seeds skipped for an unclear plan. Writes <out>/accepted.txt (npz paths) and
<out>/summary.json, and prints the counts and the wall time per episode.

An ElRobot episode counts (basic and strict) only with a safety record that saw no contact (safety_posthoc.py): without
one it has no verdict, and one with a contact is not kept either; the two are counted apart.

ElRobot episodes read together carry one draw_range record, from the base file unless --trial (draw_gate.py).

ElRobot dice episodes need --board-gap-mm X (no default): each one's dice_board_gap_mm must be X (draw_gate.py).
ElRobot episodes need --knife KEY (no default): each one's knife (an old record: v4_handmade) must be KEY.

ElRobot episodes are picked as the evaluation rule says (demo_selection.py, EVAL_RULE r10 section 3): per background, in seed order, the first
75 accepted for training and the next 3 as holdout, and --background-index 0-3 is required (and refused for any other robot).

Usage: dice_select.py [--trial] [--board-gap-mm X] [--knife KEY] [--background-index B] <out dir> <run dir> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw_gate as DG  # noqa: E402
import safety_verdict as SV  # noqa: E402


def take_background_index(argv):
    """(the arguments without ``--background-index N``, N or None)."""
    if "--background-index" not in argv:
        return argv, None
    i = argv.index("--background-index")
    try:
        value = int(argv[i + 1])
    except (IndexError, ValueError):
        raise SystemExit("refused: --background-index takes an integer 0-3") from None
    return argv[:i] + argv[i + 2:], value


def take_quota(argv):
    """(the arguments without ``--quota-train T --quota-holdout H``, (T, H) or None). Both or neither; only for the ElRobot's pick."""
    found = {}
    for flag in ("--quota-train", "--quota-holdout"):
        if flag in argv:
            i = argv.index(flag)
            try:
                found[flag] = int(argv[i + 1])
            except (IndexError, ValueError):
                raise SystemExit(f"refused: {flag} takes an integer") from None
            argv = argv[:i] + argv[i + 2:]
    if len(found) == 1:
        raise SystemExit("refused: --quota-train and --quota-holdout go together")
    return argv, (found["--quota-train"], found["--quota-holdout"]) if found else None


def main():
    argv, trial = DG.take_trial_flag(sys.argv[1:])
    argv, quota = take_quota(argv)
    argv, board_gap = DG.take_option(argv, "--board-gap-mm")
    argv, knife = DG.take_str_option(argv, "--knife")
    argv, index = take_background_index(argv)
    out, runs = Path(argv[0]), [Path(a) for a in argv[1:]]
    episodes = [j for d in runs for j in sorted(d.glob("ep_*.json"))]
    DG.require(episodes, trial, board_gap, knife)  # before anything is written
    robots = {json.loads(j.read_text()).get("robot") for j in episodes}
    others = robots - {"elrobot"}
    if index is not None:
        if others:
            raise SystemExit("refused: --background-index is the ElRobot's demonstrations' (found other robots' episodes)")
        import demo_selection as DS  # the ElRobot's picking: the evaluation rule's order, quota and holdout

        try:
            DS.run(out, runs, index, trial, board_gap, knife=knife, quota=quota)
        except DS.SelectionError as err:
            raise SystemExit(f"refused: {err}") from None
        return
    if quota is not None:
        raise SystemExit("refused: --quota-train / --quota-holdout are the ElRobot's pick's (--background-index)")
    if "elrobot" in robots:
        raise SystemExit("refused: ElRobot demonstrations are picked per background: --background-index 0-3 (EVAL_RULE r10 section 3)")
    out.mkdir(parents=True, exist_ok=True)
    keep, rows, skipped = [], [], []
    for d in runs:
        skipped += [json.loads(p.read_text())["seed"] for p in sorted(d.glob("skipped_*.json"))]
        for j in sorted(d.glob("ep_*.json")):
            info = json.loads(j.read_text())
            o = info["outcome"]
            safety, reason = SV.verdict(j, info)
            dz = o.get("dice", {})
            r = {"npz": str(j.with_suffix(".npz")), "seed": json.loads(j.read_text())["seed"], "basic": o.get("dice_basic"),
                 "strict": o.get("dice_strict"), "pieces": dz.get("pieces_over_tenth"), "cv": dz.get("mass_cv"),
                 "wall_s": o.get("wall_s"), "sim_s": o.get("sim_time_s"), "fmax": o.get("max_force_n"),
                 "others_max_mm": max((o.get("other_objects_moved_mm") or {"-": 0.0}).values())}
            if safety != SV.NOT_APPLICABLE:
                r.update(safety=safety, safety_reason=reason)
            r["counts"] = SV.counts_as_pass(safety)
            rows.append(r)
            if r["strict"] and r["counts"]:
                keep.append(r["npz"])
    (out / "accepted.txt").write_text("\n".join(keep) + "\n")
    (out / "summary.json").write_text(json.dumps({"episodes": rows, "skipped_unclear": skipped}, indent=1))
    w = np.array([r["wall_s"] for r in rows], float)
    for state, words in ((SV.CONTACT, "safety contact"), (SV.NO_VERDICT, "no safety verdict")):
        n = sum(r.get("safety") == state for r in rows)
        if n:
            print(f"{words}: {n} episode(s), not kept and not counted")
    print(f"episodes {len(rows)}, strict {len(keep)}, basic {sum(bool(r['basic']) and r['counts'] for r in rows)}, skipped (unclear plan) "
          f"{len(skipped)}; wall per episode median {np.median(w) if len(w) else float('nan'):.0f} s "
          f"(min {w.min() if len(w) else float('nan'):.0f}, max {w.max() if len(w) else float('nan'):.0f})")
    for r in rows:
        if not (r["strict"] and r["counts"]):
            print("  not kept:", r)


if __name__ == "__main__":
    main()
