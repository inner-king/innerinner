#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The two merge_allveg_r3.py specs (orig, dp224) of the final five-vegetable merge (teammate, 12-19; RUN_RECORD §1.13).

The four handed-over bundles are fixed below (md5 checked against teammate's handover messages, RUN_RECORD §1.4, §1.9, §1.12); potato's
bundle folder and its converted OUT come in as arguments. Each entry's selection json is the single sel/selection_*.json of its bundle, and
its E is E_<key>.json beside it. rows_json is the file the evaluation chain r3 reads (teammate advice 2).
usage: make_spec_final_r1.py <potato bundle folder> <potato convert OUT> <spec out dir>"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEL = Path("<LOGS>/onearm_dice_policy/allveg_r1/selections")
ROWS = "<LOGS>/onearm_dice_policy/allveg_r1/allveg_rows_r2.json"
pot_bundle, pot_out, spec_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ENTRIES = [  # key, bundle folder, convert OUT (orig/<key>, dp224/<key>_ds_main_dp224 under it)
    ("cucumber", SEL / "cucumber_20261219_003542", HERE / "ds"),
    ("zucchini", SEL / "zucchini_20261219_003519", HERE / "ds"),
    ("garlic", SEL / "garlic_20261219_073031", HERE / "ds"),
    ("carrot_gap2", SEL / "carrot_gap2_20261219_131520", HERE / "ds_final_carrot"),
    ("potato_gap2", pot_bundle, pot_out),
]
spec_dir.mkdir(parents=True, exist_ok=True)
for variant in ("orig", "dp224"):
    vegs = []
    for key, bundle, out in ENTRIES:
        sels = glob.glob(str(bundle / "sel" / "selection_*.json"))
        if len(sels) != 1:
            sys.exit(f"{bundle}: {len(sels)} selection files, want 1")
        root = out / "orig" / key if variant == "orig" else out / "dp224" / f"{key}_ds_main_dp224"
        e = bundle / f"E_{key}.json"
        for p in (root / "dice_base" / "meta" / "info.json", e):
            if not p.is_file():
                sys.exit(f"missing {p}")
        vegs.append({"key": key, "root": str(root), "selection": sels[0], "e_json": str(e)})
    spec = {"variant": variant, "task_template": "cut the {key} on the board into 3 pieces", "rows_json": ROWS, "vegetables": vegs}
    (spec_dir / f"spec_{variant}.json").write_text(json.dumps(spec, indent=1))
    print(f"wrote {spec_dir / f'spec_{variant}.json'}")
