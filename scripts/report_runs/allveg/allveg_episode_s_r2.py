#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# r2 rows (teammate 12-19 01:4x, PLAN §4 fixes): the only change from the previous version is the rows file allveg_rows_r1.json -> allveg_rows_r2.json (r1 rows unchanged + "<veg>_gap2" rows).
"""One vegetable's evaluation length E for the all-vegetable demonstrations (teammate, 2026-12-18): food_matrix_r1/food_episode_s_r1.py (reviewed,
schema food_episode_s/v1) with only the rows file (allveg_rows_r1.json), the schema name (allveg_episode_s/v1) and the note changed. E = the longest
accepted TRAIN demonstration + 5 s (EVAL_RULE r8 = VEG_EVAL_RULE r2 section 4), over ONE training background (kitchen_mesh, b = 0), computed by
eval_episode_s.compute itself with its training backgrounds set to (0,) for this call, so every refusal of that tool applies (final / final_short only,
one commit, clean tree, one knife / board gap / base sha256, every train npz the bytes the selection recorded and measured again).
common.commit is the SELECTION tool's commit (teammate/allveg-quota), not the runner's: the runner's is the row's (allveg_rows_r1.json "commit").
"food_key" carries the vegetable too, so a reader of food_episode_s/v1 finds the same field.
usage: allveg_episode_s_r1.py <tree> --key <veg> --selection <b0 selection json> --out <E_veg.json>"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tree"); ap.add_argument("--key", required=True); ap.add_argument("--selection", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = json.loads((Path(__file__).resolve().parent / "allveg_rows_r2.json").read_text())["rows"]
if a.key not in rows:
    sys.exit(f"refused: row {a.key} not in allveg_rows_r2.json")
ROOT = Path(a.tree).resolve()
sys.path[:0] = [str(ROOT / "scripts" / "cutting" / "policy"), str(ROOT / "scripts" / "cutting")]
import eval_episode_s as EE  # noqa: E402

out = Path(a.out)
if out.exists():
    sys.exit(f"refused: {out} exists: written once")
EE.TRAINING_BACKGROUNDS = (0,)  # this call only: the all-vegetable demonstrations are on kitchen_mesh alone
try:
    doc = EE.compute([a.selection])
except EE.EError as err:
    sys.exit(f"refused: {err}")
doc["schema"] = "allveg_episode_s/v1"
doc["veg"] = a.key
doc["food_key"] = a.key
doc["runner_commit"] = rows[a.key].get("commit")
doc["note"] = (f"all-vegetable row {a.key}; mesh food (--food-shape mesh); one training background (kitchen_mesh); "
               "E by eval_episode_s.compute with TRAINING_BACKGROUNDS=(0,); common.commit = the selection tool's commit")
out.write_text(json.dumps(doc, indent=1))
print(f"E_s {doc['E_s']} ({doc['ticks']} ticks): longest seed {doc['longest']['seed']} {doc['longest']['s']} s; selection commit {doc['common']['commit'][:7]}; wrote {out}")
