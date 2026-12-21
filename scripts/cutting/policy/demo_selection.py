# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's demonstrations picked as the evaluation rule says (onearm_dice_policy/EVAL_RULE_r10_ko.md, section 3), so that
no person picks among finished episodes.

One run of the tool = one background b (0-4: A mesh, A P1, B, C, D' droid2_270). Its seeds are 1000 b + 0 ... 1000 b + 499, looked at one by one in
that order, each in one state:

  accepted   every one of: dice_success basic recomputed from the record (d3_smoke_judge.recomputed_basic, item 2.1's own function; the
             recorded dice_basic must agree, else the tool stops: a code defect, not a failed episode), held, no sim_blown, no safety
             contact (safety_verdict), and no bad frame in the top and the wrist camera (d3_smoke_judge.item3, 3.top and 3.wrist: a camera
             without frames counts as bad)
  rejected   with the first reason of: basic, held, sim_blown, safety_contact, camera_top, camera_wrist, camera_missing; or
             skipped_unclear_plan (skipped_<seed>.json), self_eye_refused (the unit gate refused it: rule_self_eye.ok False), plan_budget
             (outcome.refused: the plan budget ran out). A reason that does not depend on the safety record wins over the safety record:
             an episode that is not basic is rejected whatever the record says
  pending    nothing else rejects it and its safety record is not there (or not of its arrays): no verdict yet. It is not accepted, does
             not count towards the quota, and is not a skip
  missing    no record for this seed, though a later seed has one
  not_run    no record, and no later seed has one either (the run has not got there)
  after_quota  past the cut (below), not looked at

The picked set is the first 78 accepted seeds in that order: the first 75 are ``train`` and the next 3 ``holdout`` (EVAL_RULE r10: the
holdout is kept out of the training data). The cut is the 78th accepted seed, or the end of the range if there are fewer.

status of the pick:
  final        78 accepted, and no pending, missing or not_run seed before the cut
  final_short  the whole range was looked at (no pending, missing or not_run) and fewer than 78 are accepted: the training 75 are filled
               first and the holdout is what follows them (the range is never lent from another)
  provisional  any pending, missing or not_run seed before the cut. Run again when they are measured or recorded: a pending episode that
               becomes accepted brings the cut forward, and a later accepted one falls to after_quota

Written beside each other, never over a file: selection_<time>.json (every seed looked at, its state, reason, role, npz path and sha256,
n_cuts and over_cuts, the counts and the acceptance ratio, the cuts past the plan, max_episode_s, the evaluation rule's md5 and this code's
commit), and for final and final_short only accepted_<time>.txt (the train npz paths) and holdout_<time>.txt.

max_episode_s: the longest accepted train episode, {"s", "seed", "npz_sha256"}, where an episode's length is the npz's last tick time less
its first plus one tick (the first interval of t); the evaluation's --episode-s is that plus 5 s (EVAL_RULE r8). max_episode_s_holdout is the
same over the holdout. Both are null for a provisional pick.

n_cuts is the record's outcome.dice.n_cuts and over_cuts is max(0, n_cuts less the planned cuts): the strokes past the plan, recorded and
never a verdict (basic already fails an episode with a different number of cuts).
"""

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import draw_gate as DG  # noqa: E402
import safety_verdict as SV  # noqa: E402

R10_MD5 = "609c7cca7fc310a58788af185a0df996"  # EVAL_RULE_r10_ko.md: the picking rule (section 3), its numbers below
QUOTA_TRAIN = 75  # accepted demonstrations that train a background [hand, r6]
QUOTA_HOLDOUT = 3  # the accepted ones after them, kept out of the training [hand, r10]
STOP = QUOTA_TRAIN + QUOTA_HOLDOUT
RANGE_LEN = 500  # seeds 1000 b ... 1000 b + 499
#: the runner's --background of each background (EVAL_RULE r10 section 3: b = 0-3; EVAL_RULE r14: b = 4 D' droid2_270, evaluation only)
BACKGROUNDS = {"kitchen_mesh": 0, "kitchen_p1": 1, "mailbox": 2, "droid1_norobot": 3, "droid2_270": 4}
STATUS_FINAL, STATUS_SHORT, STATUS_PROVISIONAL = "final", "final_short", "provisional"
COUNTED = ("accepted", "rejected", "pending", "missing", "not_run", "after_quota")


class SelectionError(SystemExit):
    """The tool stops, with nothing written. The message is what is printed."""

    def __init__(self, message):
        super().__init__(f"refused: {message}")


def seed_range(b):
    return range(1000 * b, 1000 * b + RANGE_LEN)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------ reading the runs

def _is_episode(p):
    return not p.name.endswith("_track.json")


def collect(run_dirs, b):
    """Every record of the runs, by seed: ``{seed: {"kind": "episode" | "skipped", "path": ..., "info": ..., "setup": ...}}``.

    Raises:
        SelectionError: a run is not an ElRobot dice run on background b, ran with the unit gate in record mode (a plumbing run: it writes
            dice_basic False on purpose), a seed is out of the range, or a seed is recorded twice.
    """
    if b not in range(len(BACKGROUNDS)):
        raise SelectionError(f"--background-index is 0-{len(BACKGROUNDS) - 1}, not {b!r}")
    lo, hi = seed_range(b).start, seed_range(b).stop
    out = {}
    for d in map(Path, run_dirs):
        setup_path = d / "setup.json"
        if not setup_path.is_file():
            raise SelectionError(f"{d}: no setup.json (a run folder of tofu_policy_episodes.py)")
        setup = json.loads(setup_path.read_text(encoding="utf-8"))
        args = setup.get("args") or {}
        if args.get("robot") != "elrobot" or args.get("mode") != "dice":
            raise SelectionError(f"{setup_path}: not an ElRobot dice run (robot {args.get('robot')!r}, mode {args.get('mode')!r})")
        if BACKGROUNDS.get(args.get("background")) != b:
            raise SelectionError(f"{setup_path}: its background is {args.get('background')!r}, not the one of --background-index {b} "
                                 f"({[k for k, v in BACKGROUNDS.items() if v == b][0]})")
        gate = (setup.get("self_eye") or {}).get("gate")
        if gate != "stop":
            raise SelectionError(f"{setup_path}: the unit gate was {gate!r}, not 'stop': a run with the gate in record mode is a plumbing "
                                 f"run (it writes dice_basic False on purpose) and picks nothing")
        found = [("episode", p) for p in sorted(d.glob("ep_*.json")) if _is_episode(p)] + [("skipped", p) for p in sorted(d.glob("skipped_*.json"))]
        for kind, p in found:
            info = json.loads(p.read_text(encoding="utf-8"))
            seed = info.get("seed")
            if not isinstance(seed, int) or isinstance(seed, bool) or not lo <= seed < hi:
                raise SelectionError(f"{p}: seed {seed!r} is not in {lo}..{hi - 1} (background {b})")
            if kind == "episode" and info.get("robot") != "elrobot":
                raise SelectionError(f"{p}: not an ElRobot episode")
            if seed in out:
                raise SelectionError(f"seed {seed} is recorded twice: {out[seed]['path']} and {p}")
            out[seed] = {"kind": kind, "path": p, "info": info, "setup": setup}
    return out


# ------------------------------------------------------------ one episode

def camera_states(npz_path):
    """{"top": state, "wrist": state} of d3_smoke_judge.item3: its PASS, FAIL or NA (no such frames)."""
    import d3_smoke_judge as J

    return {r["code"][2:]: r["state"] for r in J.item3(npz_path)}


def judge(rec):
    """The row of one record: its state, reason and numbers (see the module's text). May raise SelectionError."""
    path, info, setup = rec["path"], rec["info"], rec["setup"]
    seed = info["seed"]
    row = {"seed": seed, "state": None, "reason": None, "role": None, "episode_json": str(path), "npz": None, "npz_sha256": None,
           "n_cuts": None, "over_cuts": None, "safety": None}
    if rec["kind"] == "skipped":
        row.update(state="rejected", reason="skipped_unclear_plan")
        return row
    npz = path.with_suffix(".npz")
    if npz.is_file():
        row.update(npz=str(npz), npz_sha256=sha256_of(npz))
    o = info.get("outcome") or {}
    dz = o.get("dice")
    if isinstance(dz, dict) and dz.get("n_cuts") is not None and dz.get("planned_cuts") is not None:
        row["n_cuts"] = int(dz["n_cuts"])
        row["over_cuts"] = max(0, int(dz["n_cuts"]) - int(dz["planned_cuts"]))
    refused = o.get("refused")
    if isinstance(refused, dict) and refused.get("reason") == "plan_budget":
        row.update(state="rejected", reason="plan_budget")
        return row
    if (o.get("rule_self_eye") or {}).get("ok") is False:  # the gate's own refusal fails the episode; its readings may say otherwise
        row.update(state="rejected", reason="self_eye_refused")
        return row
    if dz is None:
        raise SelectionError(f"{path}: seed {seed} has no outcome.dice (and no refusal that explains it): the record is not a dice episode's")
    import d3_smoke_judge as J

    if o.get("sim_blown") is True:  # the runner writes no dice verdict for a blown solver (dice_basic None): rejected for it, compared with nothing
        row.update(state="rejected", reason="sim_blown", safety=SV.verdict(path, info)[0])
        return row
    basic, missing = J.recomputed_basic(setup, info)
    if missing is not None:
        raise SelectionError(f"{path}: seed {seed}: dice_success cannot be recomputed ({missing[1]})")
    if bool(o["dice_basic"]) != bool(basic):
        raise SelectionError(f"{path}: seed {seed}: the record says dice_basic {o['dice_basic']} and the recomputed value is {basic}: a defect "
                             f"in the code that wrote it, not a failed episode. Nothing is written")
    safety, safety_reason = SV.verdict(path, info)
    row["safety"] = safety
    if not basic:
        row.update(state="rejected", reason="basic")
    elif o.get("held") is not True:
        row.update(state="rejected", reason="held")
    elif o.get("sim_blown") is not False:
        row.update(state="rejected", reason="sim_blown")
    elif safety == SV.CONTACT:
        row.update(state="rejected", reason="safety_contact", detail=safety_reason)
    else:
        cams = camera_states(npz) if npz.is_file() else {"top": J.NA, "wrist": J.NA}
        bad = [c for c in ("top", "wrist") if cams.get(c) != J.PASS]
        if bad:
            first = bad[0]
            row.update(state="rejected", reason="camera_missing" if cams.get(first) == J.NA else f"camera_{first}")
        elif safety != SV.CLEAN:  # no record, or one that is not of these arrays: no verdict yet
            row.update(state="pending", reason=safety_reason or "no safety record")
        else:
            row.update(state="accepted")
    return row


def episode_length_s(npz_path):
    """An episode's length: its npz's last tick time less the first, plus one tick (the first interval of t)."""
    t = np.asarray(np.load(npz_path)["t"], dtype=float)
    if len(t) < 2:
        raise SelectionError(f"{npz_path}: fewer than two ticks, so no tick length")
    return float(t[-1] - t[0] + (t[1] - t[0]))


# ------------------------------------------------------------ the pick

def check_quota(quota):
    """(train, holdout) as two ints, train >= 1 and holdout >= 0, at most the rule's 75 and 3; SelectionError otherwise."""
    try:
        q_train, q_hold = (int(x) for x in quota)
    except (TypeError, ValueError):
        raise SelectionError(f"quota {quota!r}: two integers (train, holdout)") from None
    if not (1 <= q_train <= QUOTA_TRAIN and 0 <= q_hold <= QUOTA_HOLDOUT):
        raise SelectionError(f"quota {q_train} + {q_hold}: train 1-{QUOTA_TRAIN}, holdout 0-{QUOTA_HOLDOUT}")
    return q_train, q_hold


def select(records, b, judge_fn=judge, length_fn=episode_length_s, quota=None):
    """The pick of background b from ``collect``'s records: the selection document (without its time and code).

    ``quota`` (train, holdout) replaces QUOTA_TRAIN and QUOTA_HOLDOUT for this pick only (a smaller set, e.g. the all-vegetable
    demonstrations' 23 + 2); None keeps the rule's 75 + 3, and then the document is the one this function always wrote."""
    q_train, q_hold = (QUOTA_TRAIN, QUOTA_HOLDOUT) if quota is None else check_quota(quota)
    stop = q_train + q_hold
    seeds = list(seed_range(b))
    last = max(records) if records else None
    rows, accepted = [], 0
    reached = False
    for seed in seeds:
        if reached:
            if seed in records:
                rows.append({"seed": seed, "state": "after_quota", "reason": None, "role": None, "episode_json": str(records[seed]["path"]),
                             "npz": None, "npz_sha256": None, "n_cuts": None, "over_cuts": None, "safety": None})
            continue
        if seed not in records:
            rows.append({"seed": seed, "state": "missing" if last is not None and seed < last else "not_run", "reason": None,
                         "role": None, "episode_json": None, "npz": None, "npz_sha256": None, "n_cuts": None, "over_cuts": None,
                         "safety": None})
            continue
        row = judge_fn(records[seed])
        if row["state"] == "accepted":
            accepted += 1
            row["role"] = "train" if accepted <= q_train else "holdout"
            reached = accepted == stop
        rows.append(row)
    counts = {k: sum(r["state"] == k for r in rows) for k in COUNTED}
    open_before_cut = counts["pending"] + counts["missing"] + counts["not_run"]
    if open_before_cut:
        status = STATUS_PROVISIONAL
    else:
        status = STATUS_FINAL if accepted == stop else STATUS_SHORT
    train = [r for r in rows if r["role"] == "train"]
    hold = [r for r in rows if r["role"] == "holdout"]

    def longest(group):
        if status == STATUS_PROVISIONAL or not group:
            return None
        lengths = [(length_fn(r["npz"]), r) for r in group]
        s, r = max(lengths, key=lambda x: x[0])
        return {"s": s, "seed": r["seed"], "npz_sha256": r["npz_sha256"]}

    judged = [r for r in rows if r["state"] in ("accepted", "rejected", "pending")]
    denominator = counts["accepted"] + counts["rejected"]
    return {
        "status": status, "background_index": b, "seed_range": [seeds[0], seeds[-1]],
        "quota": {"train": q_train, "holdout": q_hold, "stop": stop}, "eval_rule_r10_md5": R10_MD5,
        "counts": counts, "acceptance_ratio": None if denominator == 0 else counts["accepted"] / denominator,
        "over_cut_episodes": sum(bool(r["over_cuts"]) for r in judged),
        "train_count": len(train), "holdout_count": len(hold),
        "max_episode_s": longest(train), "max_episode_s_holdout": longest(hold), "rows": rows,
    }


# ------------------------------------------------------------ writing

def write_selection(out, doc, code, when=None):
    """selection_<time>.json, and for a final or final_short pick accepted_<time>.txt (train) and holdout_<time>.txt, never over a file.
    ``code`` is run_record.runner_record's answer for this module. Returns the selection's path."""
    out = Path(out)
    stamp = (when or datetime.datetime.now()).strftime("%Y%m%d_%H%M%S")
    targets = {"json": out / f"selection_{stamp}.json"}
    if doc["status"] != STATUS_PROVISIONAL:
        targets["train"] = out / f"accepted_{stamp}.txt"
        targets["holdout"] = out / f"holdout_{stamp}.txt"
    for p in targets.values():
        if p.exists():
            raise SelectionError(f"{p} exists: a selection is not written over a file")
    out.mkdir(parents=True, exist_ok=True)
    doc = {**doc, "code": code, "written": stamp}
    with open(targets["json"], "x", encoding="utf-8") as fh:
        fh.write(json.dumps(doc, indent=1) + "\n")
    for role in ("train", "holdout"):
        if role in targets:
            with open(targets[role], "x", encoding="utf-8") as fh:
                fh.write("".join(r["npz"] + "\n" for r in doc["rows"] if r["role"] == role))
    return targets["json"]


def run(out, run_dirs, b, trial=False, board_gap=None, when=None, knife=None, quota=None):
    """The whole of one pick: the second door (draw_gate), the records, the pick and its files. Prints the counts. Returns the selection's
    path. Raises SelectionError (nothing written) on anything the module's text says stops the tool."""
    records = collect(run_dirs, b)
    DG.require([r["path"] for r in records.values() if r["kind"] == "episode"], trial, board_gap, knife)
    doc = select(records, b, quota=quota)
    import run_record as RR

    path = write_selection(out, doc, RR.runner_record(Path(__file__)), when)
    c = doc["counts"]
    print(f"background {b}: {doc['status']}; accepted {c['accepted']} (train {doc['train_count']}, holdout {doc['holdout_count']}), "
          f"rejected {c['rejected']}, pending {c['pending']}, missing {c['missing']}, not run {c['not_run']}, after the cut {c['after_quota']}; "
          f"episodes with more cuts than planned {doc['over_cut_episodes']}; max_episode_s "
          f"{None if doc['max_episode_s'] is None else round(doc['max_episode_s']['s'], 2)}")
    print(path)
    return path


# ------------------------------------------------------------ the converter's check

def _read_selection(selection_path):
    try:
        doc = json.loads(Path(selection_path).read_text(encoding="utf-8"))
        doc["rows"], doc["status"]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise SelectionError(f"{selection_path}: not a selection file ({err})") from None
    return doc


def check_list_against_selections(selection_paths, list_paths, smoke=False, role="train"):
    """dice_to_lerobot's door for ElRobot episodes: the --list is exactly the train npz files of the selections (one per background, each with
    the sha256 it recorded), and every selection is final or final_short. A holdout episode in the list is refused by name.
    ``role="holdout"`` (dice_to_lerobot --holdout, EVAL_READINESS spec 3): the same door the other way round, the list exactly the union of
    the holdout rows and a train episode refused by name; never with ``smoke``.

    Several selections must be of different backgrounds (background_index) and of seeds that do not overlap (the rows' seeds and seed_range).
    ``smoke`` (a short training, never the real one): a provisional selection is read too, and the list need only be a subset of the train
    rows (every listed episode must be one of them, with the sha256 the selection recorded; train rows may be left out).

    Returns:
        The selections' documents, in the order given.

    Raises:
        SelectionError: anything else.
    """
    if role not in ("train", "holdout") or (role == "holdout" and smoke):
        raise SelectionError(f"the list is checked as train or holdout (holdout never with smoke), not {role!r}")
    other_role = "holdout" if role == "train" else "train"
    paths = [Path(p) for p in selection_paths]
    docs = [_read_selection(p) for p in paths]
    for p, doc in zip(paths, docs):
        ok = (STATUS_FINAL, STATUS_SHORT) + ((STATUS_PROVISIONAL,) if smoke else ())
        if doc["status"] not in ok:
            raise SelectionError(f"{p}: its status is {doc['status']!r}: only a final or final_short selection feeds a dataset"
                                 + (" (a provisional one only with --smoke)" if not smoke else ""))
    if len(docs) > 1:
        seen = {}
        for p, doc in zip(paths, docs):
            b = doc.get("background_index")
            if b in seen:
                raise SelectionError(f"{p} and {seen[b]} are both of background {b}: one selection per background")
            seen[b] = p
        owner = {}
        for p, doc in zip(paths, docs):
            seeds = {int(r["seed"]) for r in doc["rows"]}
            lo, hi = doc.get("seed_range", [None, None])
            if lo is not None:
                seeds |= {lo, hi}
            for s in seeds:
                if s in owner and owner[s] != p:
                    raise SelectionError(f"seed {s} is in both {owner[s]} and {p}: selections of one dataset do not share seeds")
                owner[s] = p
            if lo is not None:
                for q, other in zip(paths, docs):
                    if q != p and other.get("seed_range") and not (hi < other["seed_range"][0] or other["seed_range"][1] < lo):
                        raise SelectionError(f"the seed ranges of {p} and {q} overlap")
    train, hold = {}, set()  # train: the role's rows (npz -> recorded sha256); hold: the other role's
    for doc in docs:
        train.update({str(Path(r["npz"]).resolve()): r["npz_sha256"] for r in doc["rows"] if r["role"] == role})
        hold |= {str(Path(r["npz"]).resolve()) for r in doc["rows"] if r["role"] == other_role}
    listed = [str(Path(p).resolve()) for p in list_paths]
    mixed = sorted(set(listed) & hold)
    if mixed:
        raise SelectionError(f"--list holds {len(mixed)} holdout episode(s), which stay out of the training data: {mixed[:3]}" if role == "train"
                             else f"--list holds {len(mixed)} train episode(s): a holdout dataset is the holdout rows only: {mixed[:3]}")
    extra, short = sorted(set(listed) - set(train)), sorted(set(train) - set(listed))
    noun = "selection's" if len(docs) == 1 else "selections'"
    if extra or (short and not smoke):
        raise SelectionError(f"--list is not the {noun} {role} set ({len(extra)} not in it, e.g. {extra[:2]}; {len(short)} left out, "
                             f"e.g. {short[:2]})" if not smoke else
                             f"--list has {len(extra)} episode(s) that are not in the {noun} train rows, e.g. {extra[:2]}")
    if len(listed) != len(set(listed)):
        raise SelectionError("--list names an episode twice")
    for p in listed:
        if sha256_of(p) != train[p]:
            raise SelectionError(f"{p}: its sha256 is not the one the selection recorded: the episode changed since it was picked")
    return docs


def check_list_against_selection(selection_path, list_paths):
    """One selection: check_list_against_selections with a single file. Returns its document."""
    return check_list_against_selections([selection_path], list_paths)[0]
