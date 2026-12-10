# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The evaluation's episode length E from the training backgrounds' (0 and 1, training_backgrounds.py) final demonstration selections (EVAL_READINESS spec 1; EVAL_RULE r8).

E_s = the longest accepted train demonstration of the two selections + 5 s [hand, r8]; ticks = round(E_s x 10). Written once, to e.json,
with the longest episode (background, seed, length, npz and its sha256), each selection's sha256, and the holdout episodes longer than E_s
(their handling is the coordinator's decision 3, TRAIN_MAIN_PLAN section 6; listed here, not decided). The converter's --pad-end-s and
the evaluation's --episode-s are meant to read this one file and record its sha256.

Refused (exit 2, the reason printed), each a sign that the selections were not made as one set:
  - not two files (the four of before 12-03 are refused, not read as two), or not backgrounds 0 and 1 once each;
  - a selection that is not final or final_short;
  - their picking rule (eval_rule_r10_md5) or their code commit differ, or a pick was made from a dirty tree;
  - the runs of their train and holdout episodes (each chunk's setup.json) differ in the knife key, the knife target depth
    (dice_board_gap_mm) or the base file's sha256;
  - a train npz is not the bytes the selection recorded, or a selection's max_episode_s is not the longest of its train npz measured
    again here (every train row is measured: the recorded value is checked, never taken);
  - the output exists.

usage: python eval_episode_s.py --selection <b0> <b1> --out e.json
"""

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import demo_selection as DS  # noqa: E402
from training_backgrounds import TRAINING_BACKGROUNDS  # noqa: E402
from elrobot_knife_keys import key_of  # noqa: E402  (scripts/cutting: the knife key a setup.json names; none = the v4 knife)

PAD_S = 5.0  # [hand] EVAL_RULE r8: the evaluation episode is the longest demonstration plus 5 s
FPS = 10
SCHEMA = "eval_episode_s/v1"


class EError(SystemExit):
    def __init__(self, text):
        super().__init__(2)
        self.text = text

    def __str__(self):
        return self.text


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_facts(setup, where="setup.json"):
    """(knife key, board gap mm, base sha256) of a run's setup.json document. The runner writes the gap as {"value": mm, "source": ...}
    (tofu_policy_episodes.py, setup_doc["dice_board_gap_mm"]); anything else is refused, never read as it comes.

    Raises:
        EError: the gap is not that record with a number, or the base sha256 is missing.
    """
    gap = setup.get("dice_board_gap_mm")
    value = gap.get("value") if isinstance(gap, dict) else None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise EError(f"{where}: dice_board_gap_mm is {gap!r}, not the runner's record {{'value': mm, 'source': ...}}")
    base = ((setup.get("robot_files") or {}).get("robot_base") or {}).get("sha256")
    if not isinstance(base, str) or len(base) != 64:
        raise EError(f"{where}: robot_files.robot_base.sha256 is {base!r}")
    return key_of(setup), float(value), base


def _run_facts(episode_json):
    """run_facts of the run an episode belongs to: its chunk folder's setup.json."""
    path = Path(episode_json).parent / "setup.json"
    try:
        setup = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise EError(f"{path}: unreadable ({err})") from None
    return run_facts(setup, str(path))


def compute(selection_paths, length_fn=DS.episode_length_s, facts_fn=_run_facts):
    """The e.json document of the training backgrounds' selections (``length_fn`` and ``facts_fn`` are the tests' way in).

    Raises:
        EError: any of the refusals of the module's docstring.
    """
    paths = [Path(p) for p in selection_paths]
    if len(paths) != len(TRAINING_BACKGROUNDS):
        raise EError(f"{len(paths)} selection(s): E is taken over the training backgrounds {list(TRAINING_BACKGROUNDS)}, one selection each")
    docs = []
    for p in paths:
        try:
            doc = json.loads(p.read_text())
            doc["rows"], doc["status"], doc["background_index"]
        except (OSError, ValueError, KeyError, TypeError) as err:
            raise EError(f"{p}: not a selection file ({err})") from None
        if doc["status"] not in (DS.STATUS_FINAL, DS.STATUS_SHORT):
            raise EError(f"{p}: status {doc['status']!r}: E is taken from final or final_short selections only")
        docs.append(doc)
    bs = sorted(d["background_index"] for d in docs)
    if bs != sorted(TRAINING_BACKGROUNDS):
        raise EError(f"the selections are of backgrounds {bs}, not {sorted(TRAINING_BACKGROUNDS)} once each")
    for key, what in (("eval_rule_r10_md5", "picking rule"), ("commit", "code commit")):
        vals = {(d.get("code") or {}).get("commit") if key == "commit" else d.get(key) for d in docs}
        if len(vals) != 1 or None in vals:
            raise EError(f"the selections' {what} differ or is missing: {sorted(map(str, vals))}")
    dirty = [str(p) for p, d in zip(paths, docs) if (d.get("code") or {}).get("dirty")]
    if dirty:
        raise EError(f"picked from a dirty tree: {dirty}")
    facts = {}
    for p, doc in zip(paths, docs):
        for r in doc["rows"]:
            if r.get("role") in ("train", "holdout"):
                run = str(Path(r["episode_json"]).parent)
                if run not in facts:
                    facts[run] = facts_fn(r["episode_json"])
    seen = sorted({f for f in facts.values()}, key=str)
    if len(seen) != 1:
        raise EError(f"the demonstrations' runs differ in (knife, board gap mm, base sha256): {seen}")
    knife, gap, base = seen[0]
    # every train row measured again from its npz (its bytes the selection's): the recorded max_episode_s is checked, never taken as it is
    longest = None
    for p, doc in zip(paths, docs):
        m = doc.get("max_episode_s")
        if not m:
            raise EError(f"{p}: no max_episode_s (a final selection has one)")
        train = [r for r in doc["rows"] if r.get("role") == "train"]
        if not train:
            raise EError(f"{p}: no train rows")
        best = None
        for r in train:
            if sha256(r["npz"]) != r["npz_sha256"]:
                raise EError(f"{r['npz']}: not the bytes the selection recorded")
            s = length_fn(r["npz"])
            if best is None or s > best[0]:
                best = (s, r)
        if abs(best[0] - m["s"]) > 1e-9 or best[1]["seed"] != m.get("seed") or best[1]["npz_sha256"] != m.get("npz_sha256"):
            raise EError(f"{p}: max_episode_s says {m.get('s')} s (seed {m.get('seed')}), the train npz measure {best[0]} s (seed "
                         f"{best[1]['seed']}): its length is not what the selection recorded")
        if longest is None or best[0] > longest["s"]:
            longest = {"s": best[0], "seed": best[1]["seed"], "npz_sha256": best[1]["npz_sha256"], "npz": best[1]["npz"],
                       "background_index": doc["background_index"]}
    row = {"npz": longest["npz"], "npz_sha256": longest["npz_sha256"]}
    e_s = round(longest["s"] + PAD_S, 6)
    longer = []
    for doc in docs:
        for r in doc["rows"]:
            if r.get("role") == "holdout":
                h = length_fn(r["npz"])
                if h > e_s:
                    longer.append({"background_index": doc["background_index"], "seed": r["seed"], "s": h, "npz": r["npz"]})
    return {"schema": SCHEMA, "E_s": e_s, "ticks": int(round(e_s * FPS)), "pad_s": PAD_S, "fps": FPS,
            "rule": "the longest accepted train demonstration of the training backgrounds + pad_s (EVAL_RULE r8) [hand]",
            "longest": {"background_index": longest["background_index"], "seed": longest["seed"], "s": longest["s"], "npz": row["npz"],
                        "npz_sha256": row["npz_sha256"]},
            "selections": [{"path": str(p), "sha256": sha256(p), "background_index": d["background_index"], "status": d["status"],
                            "max_episode_s": d["max_episode_s"]["s"]} for p, d in zip(paths, docs)],
            "common": {"knife": knife, "dice_board_gap_mm": gap, "base_sha256": base, "eval_rule_r10_md5": docs[0]["eval_rule_r10_md5"],
                       "commit": docs[0]["code"]["commit"]},
            "holdout_longer_than_E": longer,
            "written": datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selection", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    try:
        if args.out.exists():
            raise EError(f"{args.out} exists: e.json is written once")
        doc = compute(args.selection)
    except EError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(doc, indent=1))
    print(f"E_s {doc['E_s']} ({doc['ticks']} ticks): longest background {doc['longest']['background_index']} seed {doc['longest']['seed']} "
          f"{doc['longest']['s']} s; holdout longer than E: {len(doc['holdout_longer_than_E'])}; sha256 {sha256(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
