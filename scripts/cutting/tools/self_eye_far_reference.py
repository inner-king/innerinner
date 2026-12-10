# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""A reference path where the knife is far from every link, with the rule tool's values (tests/data/self_eye_reference_far.json).

On self_eye_reference.py's paths the pair that holds each knife_self minimum has a sphere bound under 10 mm, so a check that
measured only under the 10 mm bar (not also under the running minimum) gave the same values there. Here every pose has every
knife-part to link sphere bound above BOUND_MM, so knife_self is measured only because the running minimum is above it.

The pose is found with the tool's parts: the best of RANDOM_POSES uniform poses by its smallest bound, then a walk keeping a
random step that raises it (rng seed 0); the path is PATH_POSES steps of a second walk that keeps every pose above BOUND_MM.
The expected values are path_check_v9c.dists'. The tools are read only, and nothing is written beside them.

Run (as self_eye_reference.py; no scene is needed, dists takes the base matrix):
  cd <tools> && ONEARM_SRC=<src_803a015> PYTHONDONTWRITEBYTECODE=1 python -I <this file> --tools <tools> \
      --dice-runner <dice_runner> --reference <repo>/tests/data/self_eye_reference_v9b3.json --out <repo>/tests/data
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

BOUND_MM = 12.0  # [hand] every sphere bound on the path above this (the bar is 10 mm)
RANDOM_POSES, WALK_STEPS, PATH_POSES = 20000, 20000, 20


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for name in ("tools", "dice-runner", "reference", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(a.tools.resolve()), str(a.dice_runner.resolve())]
    import path_check_v9c as V9C

    N, V9, C = V9C.N, V9C.V9, V9C.C
    ref = json.loads(a.reference.read_text())
    assert ref["tools_md5"]["path_check_v9c.py"] == md5(a.dice_runner / "path_check_v9c.py"), "the tool changed"
    B = np.array(ref["B"])
    assert np.array_equal(C.MOUNT["T"], np.array(ref["T_G_knife"])) and np.array_equal(N.T_G_cam, np.array(ref["T_G_cam"]))

    def bound_mm(q):
        """The smallest sphere bound over every knife part and own link (what the check compares with its cut)."""
        Tl, _ = C.ROBOT.fk(N.arm_ik._joints(q))
        K = B @ Tl["Gripper_Base_v1_1"] @ C.MOUNT["T"]
        centres = {n: (B @ Tl[n])[:3, :3] @ p.center + (B @ Tl[n])[:3, 3] for n, p in N.OWN.items()}
        return 1e3 * min(np.linalg.norm(K[:3, :3] @ k.center + K[:3, 3] - centres[n]) - k.radius - p.radius
                         for k in V9._KNIFE.values() for n, p in N.OWN.items())

    lo, hi = C.LIM[:, 0], C.LIM[:, 1]
    rng = np.random.default_rng(0)
    q, best = None, -np.inf
    for _ in range(RANDOM_POSES):
        c = rng.uniform(lo, hi)
        b = bound_mm(c)
        if b > best:
            q, best = c, b
    for _ in range(WALK_STEPS):
        c = np.clip(q + rng.normal(0.0, 0.05, 7), lo, hi)
        b = bound_mm(c)
        if b > best:
            q, best = c, b
    assert best > BOUND_MM, f"the farthest pose found has a bound of {best:.2f} mm"
    path = [q]
    for _ in range(10000):
        if len(path) == PATH_POSES:
            break
        c = np.clip(path[-1] + rng.normal(0.0, 0.02, 7), lo, hi)
        if bound_mm(c) > BOUND_MM:
            path.append(c)
    path = np.array(path)
    assert len(path) == PATH_POSES
    d = V9C.dists(path, B)
    assert d["knife_self"]["mm"] > BOUND_MM
    doc = {"what": "a path far from every link by its sphere bounds, with path_check_v9c.dists' values "
                   "(scripts/cutting/tools/self_eye_far_reference.py)", "bound_mm": BOUND_MM,
           "smallest_bound_mm": round(min(bound_mm(p) for p in path), 3), "reference": a.reference.name,
           "tools_md5": {"path_check_v9c.py": md5(a.dice_runner / "path_check_v9c.py"),
                         "path_check_v9b4.py": md5(a.tools / "path_check_v9b4.py")},
           "ONEARM_SRC": os.environ.get("ONEARM_SRC"), "q": path.tolist(), "knife_self": d["knife_self"], "eye": d["eye"]}
    out = a.out / "self_eye_reference_far.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"smallest bound {doc['smallest_bound_mm']} mm; knife_self {d['knife_self']}; eye {d['eye']}")
    print(f"written {out}")


if __name__ == "__main__":
    main()
