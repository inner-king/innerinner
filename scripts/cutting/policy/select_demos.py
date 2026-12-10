# SPDX-License-Identifier: Apache-2.0
"""Accepts or rejects expert episodes (one rule for every scene) and draws a contact sheet to check them by eye.

Accepted = the solver's success (cut through, >= 2 pieces, second piece >= 20 %, edge never > 1 mm under the
board's collider top, board moved <= 2 mm, knife held, hand drift <= 5 deg) AND largest force on the knife
<= 3 N AND worst end-effector tracking error while the knife is loaded (|F| > 0.5 N) <= 5 mm.
Writes <out>/demos_index.json (every episode with its numbers and reasons) and <out>/accepted.txt (npz paths).
Sheet: 8 random accepted and 4 rejected episodes (different reasons first), 3 fixed-camera frames each. The sheet
shows the front camera when the episode has one, else the top camera, else the wrist camera (sheet_camera).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw_gate as DG  # noqa: E402 - the ElRobot's draw_range: one record in all that is read together
import safety_verdict as SV  # noqa: E402 - an ElRobot episode's safety record (safety_posthoc.py)

F_MAX, ERR_MAX, LOADED_N = 3.0, 5.0, 0.5
SHEET_CAMERAS = ("front", "top", "wrist")  # the sheet's camera: the first of these the episode holds


def sheet_camera(files):
    """The camera the contact sheet shows for an episode, from its npz entries: the first of SHEET_CAMERAS it holds.

    Raises:
        SystemExit: when the episode holds none of them.
    """
    for cam in SHEET_CAMERAS:
        if f"images_{cam}" in files:
            return cam
    raise SystemExit(f"no camera for the sheet: the episode holds none of {[f'images_{c}' for c in SHEET_CAMERAS]}")


import os

# The LiDAR scene's in-sim board-top measure is not trusted yet (NOTES 16:20): its demos are judged without it.
IGNORE_DIG = os.environ.get("IGNORE_DIG") == "1"


def judge(j):
    info = json.loads(j.read_text())
    # an ElRobot dice episode with a unit under the knife-self or eye bar (elrobot_self_eye); no key: no rule
    gate = info["outcome"].get("rule_self_eye")
    under = [] if gate is None or gate["ok"] else [f"self_eye {gate['why']}"]
    if under and not j.with_suffix(".npz").is_file():  # refused before its first recorded step: there are no arrays to judge
        return dict(npz=str(j.with_suffix(".npz")), seed=info["seed"], draw=info["draw"], fmax=None, contact_err_mm=None,
                    wrist_margin=None, accepted=False, why=under, ticks=0)
    e = np.load(j.with_suffix(".npz"))
    st = e["steps"]
    f = np.linalg.norm(st[:, 1:4], axis=1)
    c = f > LOADED_N  # tracking counts while the knife is loaded; a fast exit leaves it behind at ~0.1 N
    cerr = float(np.nanmax(st[c, 5])) if c.any() else 0.0
    o = info["outcome"]
    why = []
    if not o["cut_complete"] or o["connected_pieces"] < 2:
        why.append("not cut through")
    if o["second_piece_frac"] < 0.2:
        why.append("piece < 20%")
    if o["edge_min_above_board_mm"] < -1.0 and not IGNORE_DIG:
        why.append("edge under board")
    if o["board_moved_mm"] > 2.0:
        why.append("board moved")
    if not o["held"] or o["hand_drift_deg"] > 5.0:
        why.append("knife slipped")
    if f.max() > F_MAX:
        why.append(f"force {f.max():.1f} N")
    if cerr > ERR_MAX:
        why.append(f"tracking {cerr:.1f} mm under load")
    if o.get("ik_over_limit"):  # an ElRobot episode whose IK missed the hand target by more than the limit (elrobot_onearm); no key: no rule
        why.append("IK over limit")
    why += under
    safety, reason = SV.verdict(j, info)
    if not SV.counts_as_pass(safety):  # "safety_contact: ..." or "safety_no_verdict: ..." (no record: not a pass, not a failure)
        why.append(f"{safety}: {reason}")
    return dict(npz=str(j.with_suffix(".npz")), seed=info["seed"], draw=info["draw"], fmax=float(f.max()),
                contact_err_mm=cerr, wrist_margin=float(np.pi - e["state"][:, 5].max()), accepted=not why, why=why,
                ticks=int(len(e["t"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--trial", action="store_true", help="read ElRobot episodes whose draw ranges are a trial base's (draw_gate.py)")
    ap.add_argument("--board-gap-mm", type=float, default=None,
                    help="ElRobot dice episodes: their dice stroke's board gap [mm], which every one must have. No default (draw_gate.py)")
    ap.add_argument("--knife", default=None,
                    help="ElRobot episodes: the knife they were run with (elrobot_knife key), which every one must have. No default (draw_gate.py)")
    a = ap.parse_args()
    paths = [j for d in a.runs for j in sorted(d.glob("ep_*.json"))]
    DG.require(paths, a.trial, a.board_gap_mm, a.knife)  # before anything is written
    a.out.mkdir(parents=True, exist_ok=True)
    eps = [judge(j) for j in paths]
    acc = [e for e in eps if e["accepted"]]
    rej = [e for e in eps if not e["accepted"]]
    (a.out / "demos_index.json").write_text(json.dumps(eps, indent=1))
    (a.out / "accepted.txt").write_text("".join(e["npz"] + "\n" for e in acc))
    reasons = {}
    for e in rej:
        for w in e["why"]:
            k = w.split(" ")[0]
            reasons[k] = reasons.get(k, 0) + 1
    print(f"episodes {len(eps)}, accepted {len(acc)} ({100 * len(acc) / max(len(eps), 1):.0f}%), rejected {len(rej)}: {reasons}")
    if a.sheet is None:
        return
    rng = random.Random(0)
    rej = [e for e in rej if e["ticks"]]  # the sheet shows frames: an episode with no arrays has none
    pick_a = rng.sample(acc, min(8, len(acc)))
    seen, pick_r = set(), []
    for e in sorted(rej, key=lambda e: e["seed"]):  # one per kind of reason first
        k = e["why"][0].split(" ")[0]
        if k not in seen:
            seen.add(k)
            pick_r.append(e)
    pick_r += [e for e in rej if e not in pick_r][: max(0, 4 - len(pick_r))]
    pick_r = pick_r[:4]
    S, PAD, TXT = 200, 6, 330
    rows = [(e, True) for e in pick_a] + [(e, False) for e in pick_r]
    sheet = Image.new("RGB", (3 * (S + PAD) + PAD + TXT, len(rows) * (S + PAD) + PAD), "white")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)
    for r, (e, ok) in enumerate(rows):
        z = np.load(e["npz"])
        imgs = z[f"images_{sheet_camera(z.files)}"]
        y = PAD + r * (S + PAD)
        for c, k in enumerate(np.linspace(0, len(imgs) - 1, 5).astype(int)[[1, 2, 4]]):
            sheet.paste(Image.fromarray(imgs[k]).resize((S, S)), (PAD + c * (S + PAD), y))
        x = PAD + 3 * (S + PAD)
        dr = e["draw"]
        col = (0, 110, 0) if ok else (180, 0, 0)
        d.text((x, y + 4), ("ACCEPTED" if ok else "REJECTED") + f"  seed {e['seed']}", fill=col, font=font)
        d.multiline_text((x, y + 24), f"yaw {dr['yaw_deg']:.1f} deg  shift {[round(100 * v, 1) for v in dr['shift_m']]} cm\n"
                         f"tilt {dr['tilt_deg']:.0f} deg  descend {dr['descend_m_s']:.3f} m/s\n"
                         f"max |F| {e['fmax']:.2f} N\ncontact tracking {e['contact_err_mm']:.1f} mm\n"
                         f"wrist margin {e['wrist_margin']:.2f} rad\n" + ("; ".join(e["why"]) if e["why"] else "-"),
                         fill="black", font=font, spacing=3)
    sheet.save(a.sheet)
    print(a.sheet)


if __name__ == "__main__":
    main()
