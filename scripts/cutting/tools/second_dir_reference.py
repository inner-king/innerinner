# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The placement rule tool's dice plan with the second direction forced, for tests/test_elrobot_second_dir.py.

Base v9b3's spot (0.06, 0) and delta +25, seed 0: the tool's own path (dice_path.path, whose plan is the runner's dice_place on the
tool's inputs) with the second direction forced to -90 and to +90 (path_check_v9b4.force) and chosen by the plan (both candidates).
The inputs the tool gives dice_place are recorded too (obstacles with the box, the board's bounds, the food's map), so that the
repository's dice_place can be run on exactly them: the runner's own obstacles come from the simulator and differ by a few mm.
The tools are read only and nothing is written beside them. Run by hand, in the simfoundry environment:

  cd <tools> && ONEARM_SRC=<src_803a015> PYTHONDONTWRITEBYTECODE=1 python -I <this file> --tools <tools> \
      --scene <boardfit scene> --camera <top camera json> --digest-ref <digest_ref.json> --out <repo>/tests/data
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

SEED = 0
TOOL_FILES = ("path_check_v9b4.py", "path_check_v9b3r3.py", "path_check_v9.py", "path_check_v8.py", "dice_path.py", "scene_path.py")


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for name in ("tools", "scene", "camera", "digest-ref", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.tools.resolve()))
    import path_check_v9b4 as N

    N.setup(a.scene, a.camera)
    same = N.assert_digest(a.digest_ref)
    plans, inputs = {}, {}
    R = N.P._runner()
    real_place = R.dice_place

    def place(W_of, sim, counts, obstacles, base_xy, yaw_a, board_lo, board_hi, *rest, **kw):
        inputs.update(counts=list(counts), block_min=np.asarray(sim.block_min).tolist(), block_max=np.asarray(sim.block_max).tolist(),
                      board_z=float(sim.board_z), knife=type(sim.knife_geometry).__name__, base_xy=np.asarray(base_xy).tolist(),
                      yaw_a=float(yaw_a), board_lo=np.asarray(board_lo).tolist(), board_hi=np.asarray(board_hi).tolist(),
                      obstacles=[[o[0], np.asarray(o[1]).tolist(), np.asarray(o[2]).tolist()]
                                 + ([{k: np.asarray(v).tolist() for k, v in o[3].items()}] if len(o) > 3 else []) for o in obstacles],
                      W_at_zero=np.asarray(W_of(np.zeros(2))).tolist())
        return real_place(W_of, sim, counts, obstacles, base_xy, yaw_a, board_lo, board_hi, *rest, **kw)

    R.dice_place = place
    for name, forced in (("-90", -90), ("+90", 90), ("auto", None)):
        if forced is None:
            N._NS["_SECOND"] = lambda y0: (y0, y0 + math.pi)  # the plan's own two candidates
        else:
            N.force(forced)
        S, pos, yaw = N.scene_for(N.REF_SPOT, N.REF_DELTA)
        ep = N.D.path(S, SEED, pos[:2], N.V8._W["obs"])
        d = R.draw(SEED, S.a)
        probe = np.array([0.05, -0.03])
        W_probe = R.planar(S.sc.centre_w, np.asarray(d["shift_m"]) + probe, math.radians(d["yaw_deg"])) @ S.sc.W0
        inputs.update(centre_w=np.asarray(S.sc.centre_w).tolist(), W0=np.asarray(S.sc.W0).tolist(),
                      shift_m=np.asarray(d["shift_m"]).tolist(), yaw_deg=float(d["yaw_deg"]), W_probe_at=probe.tolist(),
                      W_probe=W_probe.tolist())
        plans[name] = {"plan": [[float(y), float(u), float(c)] for y, u, c in ep.plan], "delta": [float(v) for v in ep.delta],
                       "directions": [{"yaw_deg": round(math.degrees(y), 1), "food_along_edge_m": round(u, 4), "clearance_m": round(c, 4)}
                                      for y, u, c in ep.plan],
                       "plan_clear": bool(ep.plan_clear), "food_shift_mm": [round(1e3 * float(v), 1) for v in ep.delta]}
        print(name, plans[name], flush=True)
    base = json.loads(N.BASE.read_text())
    assert np.allclose(pos, base["pos_m"], atol=0.0), "the tool's base is not v9b3's"
    doc = {"what": "the rule tool's dice plan on base v9b3, seed 0 (scripts/cutting/tools/second_dir_reference.py)",
           "seed": SEED, "base_json": {"path": str(N.BASE), "sha256": hashlib.sha256(N.BASE.read_bytes()).hexdigest()},
           "tools_md5": {n: md5(a.tools / n) for n in TOOL_FILES}, "ONEARM_SRC": os.environ.get("ONEARM_SRC"),
           "digest_ref_md5": md5(a.digest_ref), "same_input": bool(same["same"]), "scene": str(a.scene),
           "camera_md5": md5(a.camera), "inputs": inputs, "plans": plans}
    out = a.out / "second_dir_reference_v9b3.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"written {out}", flush=True)


if __name__ == "__main__":
    main()
