# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Robot height vs reach, one group at a time: path_check_v9c.full_group per height, with an empty home family
(no reachable home pose at all) recorded as its own outcome instead of stopping the run.

Same tool, scene, camera and digest as the v9e seed pick (run_v9e_pick_seed_20261202_175247.sh); only the pedestal
height changes. Run from one_arm_elrobot/tools with ONEARM_SRC set like that script.
usage: python -I height_check_each_r1.py GROUPS.json OUT.json
"""
import json, os, sys, time, traceback
from pathlib import Path

LOGS = Path(os.environ["SIMFOUNDRY_LOGS"])
sys.path.insert(0, str(LOGS / "one_arm_elrobot/dice_runner"))
import path_check_v9c as PC  # noqa: E402

groups_p, out_p = Path(sys.argv[1]), Path(sys.argv[2])
PC.setup(Path(LOGS / "onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit"),
         Path(LOGS / "one_arm_elrobot/placement/topdown_camera_20261128_214129.json"),
         Path(LOGS / "one_arm_elrobot/dice_runner/runs/v9b4/digest_ref.json"))
rows = []
for g in json.loads(groups_p.read_text()):
    t0 = time.time()
    job = (tuple(g["ped"]), tuple(g["spot"]), float(g["delta_deg"]), int(g["second_deg"]), PC.SEEDS, True, "h")
    try:
        r = PC.full_group(job)
        r = {k: v for k, v in r.items() if k != "rows"} | {"seed_ok": [x["ok"] for x in r["rows"]],
                                                            "why": [x["why"] for x in r["rows"]],
                                                            "fail_phase": [x["fail_phase"] for x in r["rows"]]}
    except ValueError as e:
        r = {"ped": g["ped"], "outcome": "no home pose (empty home family)", "error": str(e), "seconds": round(time.time() - t0, 1)}
    except Exception as e:  # recorded, the next height still runs
        r = {"ped": g["ped"], "outcome": "error", "error": repr(e), "trace": traceback.format_exc()[-800:]}
    rows.append(r)
    print(json.dumps({k: r.get(k) for k in ("ped", "passed", "seeds_run", "outcome", "seed_ok", "seconds")}, default=str), flush=True)
    out_p.write_text(json.dumps({"groups_file": str(groups_p), "seeds": PC.SEEDS, "rows": rows}, indent=1, default=str))
print("ALL DONE", flush=True)
