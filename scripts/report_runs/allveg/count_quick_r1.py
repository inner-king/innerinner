#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Quick count of accepted demonstrations per row key, for the 15 / 20 / 25 milestones (DECISIONS_coord_r4). NOT the judge: no camera check;
accepted here = dice_basic & held & not sim_blown & self_eye ok & safety record present with no contact. The official count is allveg_select_r3.sh.
usage: count_quick_r1.py <row key> [...]"""
import glob, json, os, sys
for key in sys.argv[1:]:
    ok = []; seen = set(); nosafe = 0
    for f in sorted(glob.glob(f"runs/{key}_episode_s*/ep_*.json")):
        j = json.load(open(f)); s = j["seed"]
        if s in seen: print(f"{key}: seed {s} twice"); continue
        seen.add(s); o = j["outcome"]; sp = os.path.join(os.path.dirname(f), "safety_" + os.path.basename(f))
        if not os.path.exists(sp): nosafe += 1; continue
        sd = json.load(open(sp)); se = o.get("rule_self_eye") or {}
        if o.get("dice_basic") and o.get("held") and not o.get("sim_blown") and se.get("ok", True) and not any((sd.get("contact") or {}).values()):
            ok.append((s, j["draw"]["yaw_deg"]))
    pos = sum(y > 0 for _, y in ok)
    print(f"{key}: quick accepted {len(ok)} of {len(seen)} run (no safety yet {nosafe}); seeds {sorted(seen)[:1]}-{max(seen) if seen else None}; yaw + {pos} / - {len(ok) - pos}")
