# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent recount of a dicing policy evaluation (teammate, 2026-12-10). It imports nothing from the repository (not
elrobot_eval_summary.py, d3_smoke_judge.py or safety_verdict.py): the episode records and the safety records are read here and every
episode's success is computed again. CPU only; reads the evaluation folders, writes only its own report.

Success, all of (tofu: EVAL_RULE_r14 section 2, e81f7a4e...; vegetable: VEG_EVAL_RULE_r2 section 5, 8eb9be68...):
  basic     recomputed from outcome.dice: n_cuts == planned_cuts, cut_complete has planned_cuts entries and all are true, and
            pieces_over_tenth >= 0.9 x expected_pieces. The rule's plan is checked too: tofu planned 6 / expected 16, vegetable 2 / 3
            (an episode recorded with another plan is reported as plan_mismatch and fails). The recorded dice_basic and
            all_cuts_complete are compared, never used: a disagreement is listed.
  held      outcome.held is True
  sim_blown outcome.sim_blown is False (a blown episode has no dice verdict: basic is False and the reason is sim_blown)
  safety    safety_ep_<seed>.json beside the episode, schema elrobot_safety/v1, its npz_sha256 equal to the episode npz's: contact when
            knife_self, eye or h_ped is 0 mm (round to 3 decimals), recomputed from the three distances; the record's own
            safety_contact is compared. No record, another npz, or unreadable = no verdict (counted, not a success).
Reason of a failure, the first of: sim_blown, basic (plan_mismatch first when the plan is not the rule's), held, safety_contact,
safety_no_verdict; and for a seed with no episode record: refused (a skipped_<seed>.json or outcome.refused), crash (the chunk's log
shows a Python traceback or the chunk has no record at all while its log exists), missing (otherwise). Every one stays in the
denominator.

Seeds: tofu backgrounds 0 kitchen_mesh, 1 kitchen_p1, 2 mailbox, 4 droid2_270, each 1000 b + 900 ... + 919; vegetable 900 ... 919.
r2 (2026-12-11): --seeds-by-background makes vegetable use the tofu seeds of each background too (FOOD_UNSEEN_BG_r1, 3a4a41c6: B
2900 ... 2919, D' 4900 ... 4919). r3: the report key seeds_by_background is written only with the option, so without it the
output JSON is byte-identical to r1's (ea18a1ff); r2 (54e15a95) wrote the key false there too.
Reported: missing, duplicated (a seed recorded twice across the folders: both listed, the first by path counted, a failure reason
duplicate is not invented), out of range.

Run: python -I recount_eval_r3.py --mode tofu|veg [--seeds-by-background] OUT_JSON RUN_DIR [RUN_DIR ...] [--summary SUMMARY_JSON]
"""

import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

BG_INDEX = {"kitchen_mesh": 0, "kitchen_p1": 1, "mailbox": 2, "droid2_270": 4}
PLAN = {"tofu": (6, 16), "veg": (2, 3)}
N = 20
MEASURES = ("knife_self", "eye", "h_ped")


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safety(ep_json):
    rec = ep_json.with_name(f"safety_{ep_json.name}")
    if not rec.is_file():
        return "no_verdict", "no record", None
    try:
        doc = json.loads(rec.read_text())
        if doc.get("schema") != "elrobot_safety/v1":
            return "no_verdict", "schema", None
        npz = ep_json.with_suffix(".npz")
        if not npz.is_file() or sha256(npz) != doc["npz_sha256"]:
            return "no_verdict", "not this episode's npz", None
        mm = {m: float(doc[m]["mm"]) for m in MEASURES}
    except (OSError, KeyError, TypeError, ValueError) as err:
        return "no_verdict", f"unreadable {err!r}", None
    contact = any(round(v, 3) == 0.0 for v in mm.values())
    disagree = bool(doc.get("safety_contact")) != contact
    return ("contact" if contact else "clean"), ("record's safety_contact disagrees" if disagree else ""), mm


def judge(ep_json, mode):
    info = json.loads(ep_json.read_text())
    o = info.get("outcome") or {}
    dz = o.get("dice") or {}
    notes = []
    if (o.get("refused") or {}):
        return {"reason": "refused", "basic": None, "notes": [f"outcome.refused {o['refused']}"]}
    blown = o.get("sim_blown") is not False
    planned, expected = PLAN[mode]
    plan_ok = dz.get("planned_cuts") == planned and dz.get("expected_pieces") == expected
    if blown:
        basic = False
    else:
        cc = list(dz.get("cut_complete") or [])
        n_cuts = dz.get("n_cuts")
        p = dz.get("planned_cuts")
        all_complete = (n_cuts is not None and p is not None and n_cuts == p and len(cc) == p and all(cc))
        basic = bool(all_complete and dz.get("pieces_over_tenth") is not None and dz.get("expected_pieces")
                     and dz["pieces_over_tenth"] >= 0.9 * dz["expected_pieces"])
        if dz.get("all_cuts_complete") is not None and bool(dz["all_cuts_complete"]) != all_complete:
            notes.append(f"record all_cuts_complete {dz['all_cuts_complete']}, recomputed {all_complete}")
        if bool(o.get("dice_basic")) != basic:
            notes.append(f"record dice_basic {o.get('dice_basic')}, recomputed {basic}")
    sf, sf_note, mm = safety(ep_json)
    if sf_note and sf != "no_verdict":
        notes.append(sf_note)
    if blown:
        reason = "sim_blown"
    elif not plan_ok:
        reason = "plan_mismatch"
        notes.append(f"plan {dz.get('planned_cuts')}/{dz.get('expected_pieces')}, rule {planned}/{expected}")
    elif not basic:
        reason = "basic"
    elif o.get("held") is not True:
        reason = "held"
    elif sf == "contact":
        reason = "safety_contact"
    elif sf != "clean":
        reason = "safety_no_verdict"
    else:
        reason = None
    return {"reason": reason, "basic": basic, "held": o.get("held"), "sim_blown": o.get("sim_blown"), "safety": sf,
            "safety_detail": sf_note if sf == "no_verdict" else None, "safety_mm": mm, "n_cuts": dz.get("n_cuts"),
            "pieces": dz.get("pieces_over_tenth"), "joint_clipped_ticks": o.get("joint_clipped_ticks"), "notes": notes,
            "background": (info.get("background") or {}).get("id")}


def chunk_crashed(chunk_dir):
    log = chunk_dir.with_name(chunk_dir.name + ".log")
    if not log.is_file():
        return None
    t = log.read_text(errors="ignore")
    return bool(re.search(r"Traceback \(most recent call last\)|Segmentation fault|core dumped", t))


def main():
    argv = sys.argv[1:]
    mode = argv[argv.index("--mode") + 1]
    del argv[argv.index("--mode"):argv.index("--mode") + 2]
    by_bg = "--seeds-by-background" in argv
    if by_bg:
        argv.remove("--seeds-by-background")
    summary = None
    if "--summary" in argv:
        i = argv.index("--summary")
        summary = argv[i + 1]
        del argv[i:i + 2]
    out, runs = argv[0], [Path(r) for r in argv[1:]]
    records, skipped, chunks, dup = {}, {}, {}, []
    run_info = []
    for run in runs:
        setups = sorted(run.glob("chunk_*/setup.json"))
        bg = None
        for s in setups:
            a = json.loads(s.read_text()).get("args") or {}
            bg = a.get("background", bg)
        er = sorted(run.glob("chunk_*/eval_run.json"))
        ck = sorted({str(json.loads(e.read_text()).get("checkpoint_md5")) for e in er})
        run_info.append({"run": str(run), "background": bg, "chunks": len(setups), "checkpoint_md5": ck})
        for c in sorted(run.glob("chunk_*")):
            if c.is_dir():
                chunks.setdefault(bg, []).append(c)
        for p in sorted(run.glob("chunk_*/ep_*.json")):
            if p.name.endswith("_track.json"):
                continue
            s = json.loads(p.read_text()).get("seed")
            key = (bg, s)
            if key in records:
                dup.append([s, str(records[key]), str(p)])
                continue
            records[key] = p
        for p in sorted(run.glob("chunk_*/skipped_*.json")):
            skipped[(bg, json.loads(p.read_text()).get("seed"))] = p
    bgs = sorted({r["background"] for r in run_info}, key=lambda b: BG_INDEX.get(b, 99))
    report = {"mode": mode, "runs": run_info, "duplicates": dup, "backgrounds": {}}
    if by_bg:
        report = {"mode": mode, "seeds_by_background": True, "runs": run_info, "duplicates": dup, "backgrounds": {}}
    for bg in bgs:
        b = 0 if (mode == "veg" and not by_bg) else BG_INDEX[bg]
        want = list(range(1000 * b + 900, 1000 * b + 900 + N))
        have = sorted(s for (g, s) in records if g == bg)
        out_of_range = sorted(s for s in have if s not in want)
        rows = []
        for s in want:
            p = records.get((bg, s))
            if p is not None:
                r = judge(p, mode)
                r.update(seed=s, ep_json=str(p))
            elif (bg, s) in skipped:
                r = {"seed": s, "reason": "refused", "notes": [f"skipped record {skipped[(bg, s)]}"]}
            else:
                # the chunk that should have held the seed: chunk_<first seed> with first <= s, the closest one
                firsts = sorted((int(c.name.split("_")[1]), c) for c in chunks.get(bg, []) if c.name.split("_")[1].isdigit())
                home = [c for f, c in firsts if f <= s]
                crashed = chunk_crashed(home[-1]) if home else None
                r = {"seed": s, "reason": "crash" if crashed else "missing",
                     "notes": [f"no record; chunk {home[-1].name if home else None} log traceback {crashed}"]}
            r["success"] = r["reason"] is None
            rows.append(r)
        k = sum(r["success"] for r in rows)
        report["backgrounds"][bg] = {
            "background_index": b, "seeds_expected": [want[0], want[-1]], "n": N, "success": k, "wilson95": wilson(k, N),
            "reasons": dict(Counter(r["reason"] for r in rows if r["reason"])),
            "safety": dict(Counter(r.get("safety") for r in rows if r.get("safety"))),
            "missing_seeds": [r["seed"] for r in rows if r["reason"] in ("missing", "crash")],
            "out_of_range_seeds": out_of_range,
            "record_disagreements": [[r["seed"], r["notes"]] for r in rows if r.get("notes") and r["reason"] not in ("missing", "crash", "refused")],
            "episodes": rows}
    if mode == "tofu":
        tr = [bg for bg in bgs if BG_INDEX[bg] in (0, 1)]
        if tr:
            k = sum(report["backgrounds"][bg]["success"] for bg in tr)
            n = N * len(tr)
            report["training_backgrounds"] = {"backgrounds": tr, "n": n, "success": k, "wilson95": wilson(k, n)}
    if summary:
        S = json.loads(Path(summary).read_text())
        mism = []
        sb = S.get("backgrounds") or {}
        for bg in bgs:
            b = report["backgrounds"][bg]["background_index"]
            theirs = {e["seed"]: e for e in (sb.get(str(b)) or sb.get(bg) or {}).get("episodes", [])}
            for r in report["backgrounds"][bg]["episodes"]:
                t = theirs.get(r["seed"])
                if t is None:
                    mism.append([bg, r["seed"], "not in the summary", r["reason"]])
                elif bool(t.get("success")) != r["success"] or (t.get("reason") or None) != r["reason"]:
                    mism.append([bg, r["seed"], f"summary {t.get('success')} {t.get('reason')}", f"recount {r['success']} {r['reason']}"])
            for s in sorted(set(theirs) - {r["seed"] for r in report["backgrounds"][bg]["episodes"]}):
                mism.append([bg, s, "summary has a seed the recount does not expect", None])
        report["summary"] = {"path": summary, "md5": hashlib.md5(Path(summary).read_bytes()).hexdigest(), "mismatches": mism}
    Path(out).write_text(json.dumps(report, indent=1))
    for bg, d in report["backgrounds"].items():
        print(bg, f"{d['success']}/{d['n']}", d["wilson95"], d["reasons"], "safety", d["safety"], "missing", d["missing_seeds"],
              "out_of_range", d["out_of_range_seeds"], "disagree", len(d["record_disagreements"]))
    if "training_backgrounds" in report:
        t = report["training_backgrounds"]
        print("training", f"{t['success']}/{t['n']}", t["wilson95"])
    print("duplicates", len(dup))
    if summary:
        print("summary mismatches", len(report["summary"]["mismatches"]), report["summary"]["mismatches"][:10])


if __name__ == "__main__":
    main()
