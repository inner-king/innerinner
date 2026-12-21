#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""A FOOD MATRIX food's evaluation length E (teammate, 2026-12-10; FOOD_MATRIX_PILOT_r2): the reviewed cucumber-box tool (veg_pilot_r1/veg_episode_s_box_standin_r1.py,
5196102a) with only the schema and the note changed. EVAL_RULE r8 (E = the longest accepted TRAIN demonstration + 5 s) over ONE training background (kitchen_mesh,
b = 0), computed by eval_episode_s.compute itself with its training backgrounds set to (0,) for this call, so every refusal of that tool applies (final / final_short
only, one commit, clean tree, one knife / board gap / base sha256, every train npz the bytes the selection recorded and measured again). Schema food_episode_s/v1,
with the row key and the row's name (food_rows_r1.json) in the note.
usage: food_episode_s_r1.py <tree> --key <row key> --selection <b0 selection json> --out <E_food.json>"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tree"); ap.add_argument("--key", required=True); ap.add_argument("--selection", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = json.loads((Path(__file__).resolve().parent / "food_rows_r1.json").read_text())["rows"]
if a.key not in rows:
    sys.exit(f"refused: row {a.key} not in food_rows_r1.json")
ROOT = Path(a.tree).resolve()
sys.path[:0] = [str(ROOT / "scripts" / "cutting" / "policy"), str(ROOT / "scripts" / "cutting")]
import eval_episode_s as EE  # noqa: E402

out = Path(a.out)
if out.exists():
    sys.exit(f"refused: {out} exists: written once")
EE.TRAINING_BACKGROUNDS = (0,)  # this call only: the food matrix trains on kitchen_mesh alone
try:
    doc = EE.compute([a.selection])
except EE.EError as err:
    sys.exit(f"refused: {err}")
doc["schema"] = "food_episode_s/v1"
doc["food_key"] = a.key
doc["note"] = (f"FOOD MATRIX row {a.key} ({rows[a.key].get('name', '')}); mesh food (--food-shape mesh); one training background (kitchen_mesh); "
               "E by eval_episode_s.compute with TRAINING_BACKGROUNDS=(0,)")
out.write_text(json.dumps(doc, indent=1))
print(f"E_s {doc['E_s']} ({doc['ticks']} ticks): longest seed {doc['longest']['seed']} {doc['longest']['s']} s; commit {doc['common']['commit'][:7]}; wrote {out}")
