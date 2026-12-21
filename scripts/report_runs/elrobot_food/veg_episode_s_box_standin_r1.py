#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The cucumber-box stand-in pilot's evaluation length E (teammate, 2026-12-10; teammate's decision 14:3x): EVAL_RULE r8 (E = the longest accepted TRAIN
demonstration + 5 s) over ONE training background (kitchen_mesh, b = 0), computed by eval_episode_s.compute itself with its training backgrounds set to (0,) for
this call, so every refusal of that tool applies (final / final_short only, one commit, clean tree, one knife / board gap / base sha256, every train npz the bytes
the selection recorded and measured again). Written under the schema veg_episode_s_box_standin/v1 (not eval_episode_s/v1: it is not the two-background file).
usage: veg_episode_s_box_standin_r1.py <tree> --selection <b0 selection json> --out <E_box_standin.json>"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tree"); ap.add_argument("--selection", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
ROOT = Path(a.tree).resolve()
sys.path[:0] = [str(ROOT / "scripts" / "cutting" / "policy"), str(ROOT / "scripts" / "cutting")]
import eval_episode_s as EE  # noqa: E402

out = Path(a.out)
if out.exists():
    sys.exit(f"refused: {out} exists: written once")
EE.TRAINING_BACKGROUNDS = (0,)  # this call only: the pilot trains on kitchen_mesh alone
try:
    doc = EE.compute([a.selection])
except EE.EError as err:
    sys.exit(f"refused: {err}")
doc["schema"] = "veg_episode_s_box_standin/v1"
doc["note"] = "cucumber-material 30 x 60 x 15 mm box stand-in (not a cucumber cylinder); one training background (kitchen_mesh); E by eval_episode_s.compute with TRAINING_BACKGROUNDS=(0,)"
out.write_text(json.dumps(doc, indent=1))
print(f"E_s {doc['E_s']} ({doc['ticks']} ticks): longest seed {doc['longest']['seed']} {doc['longest']['s']} s; commit {doc['common']['commit'][:7]}; wrote {out}")
