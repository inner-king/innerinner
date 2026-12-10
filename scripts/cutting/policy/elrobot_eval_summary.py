# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dicing policy's evaluation, summed up as EVAL_RULE r12 sections 2 and 4 say (EVAL_READINESS spec 7). The Franka's runs stay
with dice_eval/dice_eval_summary.py.

An episode succeeds when all four hold (the demonstration selection's acceptance without its camera item, demo_selection.judge):
  basic        d3_smoke_judge.recomputed_basic; a recorded dice_basic that differs stops the summary (a defect of the code that wrote it);
               a blown solver has no dice verdict (the runner writes None) and is a failure for sim_blown, compared with nothing
  held         outcome.held is True
  no blow-up   outcome.sim_blown is False
  safe         safety_verdict clean (safety_posthoc.py's record of the episode's own arrays saw no contact)
An episode without a safety verdict counts in the denominator and never as a success; its number is printed on its own (section 2.3).
``outcome.success`` is not used: it is the runner's old single-cut success() (two or more pieces, one cut through), not EVAL_RULE's
dicing success above (coordinator 12-03).

The bundle is refused (exit 2) unless it is one evaluation:
  - draw_gate.require: one draw range, one knife (--knife, no default);
  - each run folder has eval_run.json (run_eval.sh writes it): its e.json sha256 is the --e-file's, and one checkpoint md5 for all;
  - every episode's setup.args.episode_s is the e.json's E_s;
  - each background's seeds are exactly 1000 b + 900 ... + N - 1 (N = 20, EVAL_RULE r12 section 4), none missing, none twice, no skipped record.

Printed per background (each marked train or eval_only), then for the training backgrounds together (TRAINING_BACKGROUNDS = 0 and 1,
training_backgrounds.py; an evaluation-only background is counted on its own line and is in no training sum and no C6): success k / N with the Wilson 95 %
interval; safety contacts, no verdicts and episodes under 10 mm (knife_self, eye, h_ped each); the piece count and stroke count
distributions and the episodes with more cuts than planned; each failure's first reason (basic / held / sim_blown / safety_contact /
safety_no_verdict) and for basic the first planned cut not through; the z cap (steps commanded over, the largest over), the joint ticks cut
to the limits, the largest target change per tick; the camera items (top and wrist bad frames, apart from success); C5 from
outcome.knife_strokes over the first planned strokes (FRANKA_DIAG 2.2: the first stroke whose cut is not through, the share whose bottom is
more than 3 mm above the block's bottom face, the share within 8 mm of the block's edge or outside it, the share within 3 mm of the stroke
before); and with --c3 the C6 line: C3 passed (the open loop, judged by whoever ran it) and C5 shallow -> a closed-loop depth failure.

usage: elrobot_eval_summary.py --knife KEY --e-file e.json [--c3 pass|fail --c3-report report.json] [--out summary.json]
                               <label>=<run dir> [<label>=<run dir> ...]
"""

import argparse
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import demo_selection as DS  # noqa: E402
import draw_gate as DG  # noqa: E402
from training_backgrounds import TRAINING_BACKGROUNDS  # noqa: E402
import safety_verdict as SV  # noqa: E402

N_EVAL = 20  # [hand] EVAL_RULE r12 section 4
EVAL_SEED_OFFSET = 900  # EVAL_RULE section 3: background b's evaluation seeds 1000 b + 900 ...
RUN_SCHEMA = "elrobot_eval_run/v1"
SHALLOW_MM = 3.0  # FRANKA_DIAG 2.2: a stroke whose bottom is more than this above the block's bottom face is shallow
EDGE_MM = 8.0  # FRANKA_DIAG 2.2: a stroke within this of the block's edge, or outside the block
REPEAT_MM = 3.0  # FRANKA_DIAG 2.2: a stroke within this of the one before (the same axis) repeats it
BAR_MM = "10"  # the safety record's under_mm key counted (section 2.3, a report only)
MEASURES = ("knife_self", "eye", "h_ped")


class SummaryError(SystemExit):
    def __init__(self, text):
        super().__init__(2)
        self.text = text

    def __str__(self):
        return self.text


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d, 4), round((c + h) / d, 4))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def c5(strokes, planned, size_mm):
    """FRANKA_DIAG 2.2 over the first ``planned`` strokes: (first stroke whose cut is not through or None, shallow, edge, repeat, n)."""
    s = list(strokes or [])[:planned]
    first_failed = next((k for k, r in enumerate(s) if not r.get("complete")), None)
    shallow = sum(1 for r in s if r.get("bottom_mm") is not None and r["bottom_mm"] > SHALLOW_MM)
    edge = 0
    for r in s:
        at, ax = r.get("at_mm"), r.get("axis")
        if at is None or ax is None or not np.isfinite(at):
            continue
        edge += int(at < EDGE_MM or at > size_mm[ax] - EDGE_MM)
    repeat = sum(1 for a, b in zip(s, s[1:]) if a.get("axis") == b.get("axis") and a.get("at_mm") is not None
                 and b.get("at_mm") is not None and abs(a["at_mm"] - b["at_mm"]) <= REPEAT_MM)
    return first_failed, shallow, edge, repeat, len(s)


def episode_row(ep_path, setup, camera_fn=None):
    """One evaluation episode's row (see the module's text)."""
    import d3_smoke_judge as J

    info = json.loads(Path(ep_path).read_text())
    o = info.get("outcome") or {}
    dz = o.get("dice")
    if dz is None:
        raise SummaryError(f"{ep_path}: no outcome.dice: not a dice evaluation episode")
    blown = o.get("sim_blown") is not False
    if blown:  # the runner writes no dice verdict for a blown solver (dice_basic None: its particles say nothing), so none is compared
        basic = False
    else:
        basic, missing = J.recomputed_basic(setup, info)
        if missing is not None:
            raise SummaryError(f"{ep_path}: dice_success cannot be recomputed ({missing[1]})")
        if bool(o.get("dice_basic")) != bool(basic):
            raise SummaryError(f"{ep_path}: the record says dice_basic {o.get('dice_basic')} and the recomputed value is {basic}: a defect in "
                               f"the code that wrote it, not a failed episode. Nothing is summed")
    safety, _ = SV.verdict(ep_path, info)
    planned = int(dz["planned_cuts"])
    cc = list(dz.get("cut_complete") or [])
    if blown:  # first: a blow-up is the episode's reason (EVAL_RULE section 2.2), whatever the particles' pieces say
        reason = "sim_blown"
    elif not basic:
        reason = "basic"
    elif o.get("held") is not True:
        reason = "held"
    elif safety == SV.CONTACT:
        reason = "safety_contact"
    elif safety != SV.CLEAN:
        reason = "safety_no_verdict"
    else:
        reason = None
    first_open = next((k for k in range(planned) if k >= len(cc) or not cc[k]), None)
    rec = SV.record_path(ep_path)
    under = {}
    if safety in (SV.CLEAN, SV.CONTACT) and rec.is_file():
        doc = json.loads(rec.read_text())
        under = {m: bool((doc.get(m) or {}).get("under_mm", {}).get(BAR_MM)) for m in MEASURES}
    npz = Path(ep_path).with_suffix(".npz")
    size_mm = [float("inf")] * 2
    if npz.is_file():
        with np.load(npz) as z:
            if "block" in z.files:
                size_mm = [1e3 * float(v) for v in z["block"][4:6]]
    camera_fn = camera_fn or DS.camera_states  # looked up at the call: demo_selection's camera item (d3_smoke_judge.item3)
    cams = camera_fn(npz) if npz.is_file() else {"top": J.NA, "wrist": J.NA}
    ff, shallow, edge, repeat, n_str = c5(o.get("knife_strokes"), planned, size_mm)
    extra = list(o.get("knife_strokes") or [])[planned:]  # the strokes past the plan (FRANKA_DIAG: 'the 9th and on'), apart
    extra_shallow = sum(1 for r in extra if r.get("bottom_mm") is not None and r["bottom_mm"] > SHALLOW_MM)
    zc = o.get("zcap") or {}
    return {"seed": info.get("seed"), "success": reason is None, "reason": reason, "basic": bool(basic), "held": o.get("held"),
            "sim_blown": o.get("sim_blown"), "safety": safety, "first_open_cut": first_open if reason == "basic" else None,
            "under_10mm": under, "pieces": dz.get("pieces_over_tenth"), "n_cuts": dz.get("n_cuts"),
            "over_cuts": max(0, int(dz.get("n_cuts") or 0) - planned),
            "zcap_steps_over": zc.get("steps_commanded_over"), "zcap_max_over_mm": zc.get("max_commanded_over_mm"),
            "joint_clipped_ticks": o.get("joint_clipped_ticks"), "joint_target_change_max_rad": o.get("joint_target_change_max_rad"),
            "camera": {c: cams.get(c) for c in ("top", "wrist")},
            "c5": {"first_failed_stroke": ff, "shallow": shallow, "edge": edge, "repeat": repeat, "strokes": n_str,
                   "extra_strokes": len(extra), "extra_shallow": extra_shallow}}


def collect(specs, knife, e_file):
    """{background index: {"label": ..., "rows": [...]}} of the runs, after every check of the module's text."""
    e = json.loads(Path(e_file).read_text())
    e_sha = sha256(e_file)
    runs, ep_paths, md5s = [], [], set()
    for spec in specs:
        label, _, d = spec.partition("=")
        d = Path(d)
        if not label or not d.is_dir():
            raise SummaryError(f"{spec!r}: not <label>=<run dir>")
        er = d / "eval_run.json"
        if not er.is_file():
            raise SummaryError(f"{d}: no eval_run.json: a run of run_eval.sh is summed, nothing else")
        run = json.loads(er.read_text())
        if run.get("schema") != RUN_SCHEMA:
            raise SummaryError(f"{er}: not a {RUN_SCHEMA} file")
        if (run.get("e_file") or {}).get("sha256") != e_sha:
            raise SummaryError(f"{d}: ran with e.json sha256 {(run.get('e_file') or {}).get('sha256')}, not --e-file's {e_sha}")
        md5s.add(run.get("checkpoint_md5"))
        setup = json.loads((d / "setup.json").read_text())
        eps = sorted(p for p in d.glob("ep_*.json") if not p.name.endswith("_track.json"))
        skipped = sorted(d.glob("skipped_*.json"))
        if skipped:
            raise SummaryError(f"{d}: a skipped record ({skipped[0].name}): an evaluation episode is run, not skipped")
        if (setup.get("args") or {}).get("episode_s") != e["E_s"]:
            raise SummaryError(f"{d}: --episode-s {(setup.get('args') or {}).get('episode_s')}, not the e.json's E_s {e['E_s']}")
        runs.append((label, d, run, setup, eps))
        ep_paths += eps
    if len(md5s) != 1 or None in md5s:
        raise SummaryError(f"the runs' checkpoint md5 differ or is missing: {sorted(map(str, md5s))}")
    DG.require(ep_paths, knife=knife)
    out = {}
    for label, d, run, setup, eps in runs:
        b = run.get("background_index")
        if b not in range(len(DS.BACKGROUNDS)):
            raise SummaryError(f"{d}: eval_run.json's background_index {b!r}")
        named = (setup.get("args") or {}).get("background")
        if DS.BACKGROUNDS.get(named) != b:
            raise SummaryError(f"{d}: the run's background is {named!r}, not background {b} of eval_run.json")
        slot = out.setdefault(b, {"labels": [], "rows": []})
        slot["labels"].append(label)
        slot["rows"] += [episode_row(p, setup) for p in eps]
    for b, slot in out.items():
        seeds = sorted(r["seed"] for r in slot["rows"])
        want = list(range(1000 * b + EVAL_SEED_OFFSET, 1000 * b + EVAL_SEED_OFFSET + N_EVAL))
        if seeds != want:
            extra = sorted(set(seeds) - set(want))
            twice = sorted(s for s, c in collections.Counter(seeds).items() if c > 1)
            raise SummaryError(f"background {b}: the seeds are not {want[0]}..{want[-1]} once each (missing {sorted(set(want) - set(seeds))}, "
                               f"not of the range {extra}, twice {twice})")
    return out, {"e_file": str(e_file), "e_sha256": e_sha, "E_s": e["E_s"], "checkpoint_md5": md5s.pop(), "knife": knife}


def _pass():
    import d3_smoke_judge as J

    return J.PASS


def tally(rows):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    c = collections.Counter
    return {"n": n, "success": k, "wilson95": wilson(k, n),
            "safety_contact": sum(r["safety"] == SV.CONTACT for r in rows), "safety_no_verdict": sum(r["safety"] == SV.NO_VERDICT for r in rows),
            "under_10mm": {m: sum(bool(r["under_10mm"].get(m)) for r in rows) for m in MEASURES},
            "pieces": dict(sorted(c(r["pieces"] for r in rows).items(), key=lambda kv: str(kv[0]))),
            "n_cuts": dict(sorted(c(r["n_cuts"] for r in rows).items(), key=lambda kv: str(kv[0]))),
            "over_cut_episodes": sum(r["over_cuts"] > 0 for r in rows),
            "over_cuts": dict(sorted(c(r["over_cuts"] for r in rows if r["over_cuts"] > 0).items())),
            "reasons": dict(c(r["reason"] for r in rows if r["reason"])),
            "first_open_cut": dict(sorted(c(r["first_open_cut"] for r in rows if r["reason"] == "basic").items(), key=lambda kv: str(kv[0]))),
            "zcap_steps_over_episodes": sum((r["zcap_steps_over"] or 0) > 0 for r in rows),
            "zcap_max_over_mm": max((r["zcap_max_over_mm"] or 0.0 for r in rows), default=0.0),
            "joint_clipped_episodes": sum((r["joint_clipped_ticks"] or 0) > 0 for r in rows),
            "joint_target_change_max_rad": max((r["joint_target_change_max_rad"] or 0.0 for r in rows), default=0.0),
            "camera_bad": {cam: sum(r["camera"][cam] != _pass() for r in rows) for cam in ("top", "wrist")},
            "c5": {"first_failed_stroke": dict(sorted(c(r["c5"]["first_failed_stroke"] for r in rows).items(), key=lambda kv: str(kv[0]))),
                   "strokes": sum(r["c5"]["strokes"] for r in rows), "shallow": sum(r["c5"]["shallow"] for r in rows),
                   "edge": sum(r["c5"]["edge"] for r in rows), "repeat": sum(r["c5"]["repeat"] for r in rows),
                   "episodes_with_shallow": sum(r["c5"]["shallow"] > 0 for r in rows),
                   "extra_strokes": sum(r["c5"]["extra_strokes"] for r in rows), "extra_shallow": sum(r["c5"]["extra_shallow"] for r in rows)}}


def summarize(out, head, c3=None, c3_report=None):
    doc = {**head, "rule": "EVAL_RULE r12 sections 2 and 4 (EVAL_READINESS spec 7)", "n_per_background": N_EVAL, "backgrounds": {},
           "c3": None if c3 is None else {"verdict": c3, "report": c3_report, "report_sha256": sha256(c3_report) if c3_report else None}}
    train = []
    for b in sorted(out):
        role = "train" if b in TRAINING_BACKGROUNDS else "eval_only"
        doc["backgrounds"][str(b)] = {"role": role, "labels": out[b]["labels"], **tally(out[b]["rows"]), "episodes": out[b]["rows"]}
        if role == "train":
            train += out[b]["rows"]
    doc["training_backgrounds"] = {"backgrounds": [b for b in sorted(out) if b in TRAINING_BACKGROUNDS], **tally(train)}
    if c3 is not None:
        t = doc["training_backgrounds"]["c5"]
        doc["c6"] = {"c3_passed": c3 == "pass", "c5_shallow_strokes": t["shallow"], "strokes": t["strokes"],
                     "episodes_with_shallow": t["episodes_with_shallow"], "episodes": doc["training_backgrounds"]["n"],
                     "closed_loop_depth_failure": c3 == "pass" and t["shallow"] > 0, "judged": False}
    return doc


def print_doc(doc):
    for b, t in list(doc["backgrounds"].items()) + [("train", doc["training_backgrounds"])]:
        lo, hi = t["wilson95"]
        tag = f" [{t['role']}]" if "role" in t else f" [sum of backgrounds {t['backgrounds']}]"
        print(f"{b}{tag}: success {t['success']}/{t['n']} (Wilson 95 % {lo:.2f}-{hi:.2f}); safety contact {t['safety_contact']}, no verdict "
              f"{t['safety_no_verdict']}, under 10 mm {t['under_10mm']}; pieces {t['pieces']}; strokes {t['n_cuts']}, more than planned "
              f"{t['over_cut_episodes']} {t['over_cuts']}; reasons {t['reasons']}, first open cut {t['first_open_cut']}; z cap over in "
              f"{t['zcap_steps_over_episodes']} (max {t['zcap_max_over_mm']} mm); joints cut in {t['joint_clipped_episodes']}, largest change "
              f"{t['joint_target_change_max_rad']:.3f} rad; camera bad {t['camera_bad']}; C5 {t['c5']}")
    if doc.get("c6"):
        c = doc["c6"]
        print(f"C6: C3 {'passed' if c['c3_passed'] else 'failed'}, C5 shallow {c['c5_shallow_strokes']}/{c['strokes']} strokes in "
              f"{c['episodes_with_shallow']}/{c['episodes']} episodes -> "
              + ("closed-loop depth failure" if c["closed_loop_depth_failure"] else "not a closed-loop depth failure by this line"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--knife", required=True)
    ap.add_argument("--e-file", required=True, type=Path)
    ap.add_argument("--c3", choices=["pass", "fail"], default=None, help="the open loop's C3 verdict, as whoever ran it judged it")
    ap.add_argument("--c3-report", type=Path, default=None, help="the C3 report the verdict was read from (its sha256 is recorded)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args(argv)
    try:
        if (args.c3 is None) != (args.c3_report is None):
            raise SummaryError("--c3 and --c3-report go together")
        if args.out is not None and args.out.exists():
            raise SummaryError(f"{args.out} exists")
        out, head = collect(args.runs, args.knife, args.e_file)
    except SummaryError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2
    doc = summarize(out, head, args.c3, str(args.c3_report) if args.c3_report else None)
    print_doc(doc)
    if args.out is not None:
        args.out.write_text(json.dumps(doc, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
