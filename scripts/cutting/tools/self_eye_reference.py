# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Writes the reference joint paths and values that tests/test_elrobot_self_eye.py compares elrobot_self_eye with.

The placement rule's tools are outside the repository (research 1's folder). This script imports them read only and records what
they give, so that the test needs neither them nor the scene. It is run by hand, once, in the simfoundry environment; it is not a
test and the runner never imports it.

Paths (rule v9b addendum 4's controls on base v9b3: spot (0.06, 0), delta +25, home 15, Z 0.10, the second direction forced):
  C1_s2, C1_s4        the +90 control's retimed paths of seeds 2 and 4 (seeds 0, 1 and 3 have no retimed path)
  C2_s0, C2_s4        the -90 control's retimed paths of seeds 0 and 4 (the knife meets a link)
  *_before_<what>     a -90 path cut just before the first pose of that measure's contact (its recorded minimum, 0 mm)
  synthetic_to_contact  50 poses on a straight line in joint space from the +90 pose of its knife_self minimum to the -90 contact pose
The expected values are path_check_v9c.dists' (the rule's two distances without the scene). On the whole paths knife_self is also
path_check_v9b4.self_and_eye's; its eye includes the scene and is not recorded as an expected value.

--add-h-ped reads the paths already written (no path is made again), checks that path_check_v9c.dists gives the recorded knife_self
and eye on each, and adds its h_ped. The safety measurement after a run (safety_posthoc.py) is compared with it.
--add-box-case adds one synthetic path that brings the knife within 10 mm of the box, where h_ped is the exact distance (on the
paths above it is 10 mm or more, the bound branch only): a walk from the pose of C2_s0's h_ped minimum, a random step kept when
the knife's exact distance to the box gets smaller (rng seed 0), until it is under BOX_CASE_MM, then BOX_CASE_POSES poses on the
straight line. The case's expected values are dists' like the others'.

Run (the tools write nothing at import or setup, and no bytecode is written beside them):
  cd <tools> && ONEARM_SRC=<src_803a015> OPENBLAS_NUM_THREADS=1 python -I <this file> --tools <tools> --dice-runner <dice_runner> \
      --scene <boardfit scene> --camera <top camera json> --digest-ref <digest_ref.json> --out <repo>/tests/data --workers 4
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

SYNTHETIC_POSES = 50
BOX_CASE, BOX_CASE_MM, BOX_CASE_POSES = "synthetic_to_box", 5.0, 40
TOOL_FILES = ("path_check_v9b4.py", "path_check_v9b5dirs.py", "path_check_v9b3r3.py", "path_check_v9.py", "path_check_v3.py",
              "path_check_v8.py", "path_check_v6.py", "path_check.py", "scene_path.py")
CASES = {"C1_s2": (90, 2), "C1_s4": (90, 4), "C2_s0": (-90, 0), "C2_s4": (-90, 4)}
_W = {}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rule_path(name):
    """One control seed through the tool's own seed_eval: the retimed path it measured and self_and_eye's values."""
    N = _W["N"]
    second, seed = CASES[name]
    t0 = time.time()
    N.force(second)
    S, pos, yaw = N.scene_for(N.REF_SPOT, N.REF_DELTA)
    B = N.C.base_matrix(pos, yaw)
    row = N.seed_eval(S, seed, B, pos, yaw, _W["qh"], True)
    rt = N._LAST.get("rt")
    assert rt is not None and rt.ok, f"{name}: no retimed path"
    q = np.asarray(rt.q, dtype=np.float64)
    print(f"{name}: {len(q)} poses, {time.time() - t0:.0f} s", flush=True)
    return {"name": name, "second_deg": second, "seed": seed, "q": q, "B": B, "pos": np.asarray(pos, float), "yaw": float(yaw),
            "cuts": [list(map(int, c["poses"])) for c in rt.cuts], "v9b4_knife_self": row["knife_self"], "rule_why": row["why"]}


def add_h_ped(N, a):
    """h_ped on every stored path, by the tool's dists, whose knife_self and eye must equal the ones recorded before."""
    import path_check_v9c as V9C

    out = a.out / "self_eye_reference_v9b3.json"
    doc = json.loads(out.read_text())
    npz = a.out / doc["paths_npz"]
    assert sha256(npz) == doc["paths_npz_sha256"], "the stored paths changed"
    assert doc["tools_md5"]["path_check_v9c.py"] == md5(a.dice_runner / "path_check_v9c.py"), "the tool changed"
    B = np.array(doc["B"])
    paths = np.load(npz)
    for name, case in doc["cases"].items():
        d = V9C.dists(paths[name], B)
        assert d["knife_self"] == case["knife_self"] and d["eye"] == case["eye"], f"{name}: the tool's values differ now"
        case["h_ped"] = {k: d["h_ped"][k] for k in ("mm", "pose", "part")}
        print(f"{name}: h_ped {case['h_ped']}", flush=True)
    doc["h_ped_from"] = "path_check_v9c.dists (--add-h-ped on the stored paths)"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"written {out}", flush=True)


def add_box_case(N, a):
    """The synthetic path to within 10 mm of the box (see the module docstring), with the tool's values on it."""
    import path_check_v9c as V9C

    out = a.out / "self_eye_reference_v9b3.json"
    doc = json.loads(out.read_text())
    npz = a.out / doc["paths_npz"]
    assert sha256(npz) == doc["paths_npz_sha256"], "the stored paths changed"
    assert BOX_CASE not in doc["cases"], f"{BOX_CASE} is already there"
    B = np.array(doc["B"])
    paths = dict(np.load(npz))
    start = paths["C2_s0"][int(doc["cases"]["C2_s0"]["h_ped"]["pose"])]
    lo, hi, _, corners = N.V9.pedestal(B[2, 3])

    def distance(q):
        """The knife's exact distance to the box (the walk's target; ped_clearance's bounds above 10 mm cannot be walked down)."""
        Tl, _ = N.C.ROBOT.fk(N.arm_ik._joints(q))
        K = B @ Tl["Gripper_Base_v1_1"] @ N.C.MOUNT["T"]
        return min(N.CD.gjk_distance(p.points @ K[:3, :3].T + K[:3, 3], corners)[0] for p in N.V9._KNIFE.values())

    rng = np.random.default_rng(0)
    q, d = start.copy(), distance(start)
    for k in range(5000):
        if 1e3 * d < BOX_CASE_MM:
            break
        cand = np.clip(q + rng.normal(0.0, 0.02, 7), N.C.LIM[:, 0], N.C.LIM[:, 1])
        dc = distance(cand)
        if dc < d:
            q, d = cand, dc
    assert 1e3 * d < BOX_CASE_MM, f"the walk stopped at {1e3 * d:.3f} mm"
    s = np.linspace(0.0, 1.0, BOX_CASE_POSES)[:, None]
    path = (1.0 - s) * start + s * q
    v = V9C.dists(path, B)
    assert v["h_ped"]["mm"] < 10.0
    paths[BOX_CASE] = path
    np.savez_compressed(npz, **paths)
    doc["paths_npz_sha256"] = sha256(npz)
    doc["cases"][BOX_CASE] = {"source": {"control": None, "second_deg": None, "seed": None, "cut": None, "synthetic": True,
                                         "from": ["C2_s0", int(doc["cases"]["C2_s0"]["h_ped"]["pose"])], "walk_steps": k},
                              "poses": BOX_CASE_POSES, "knife_self": v["knife_self"], "eye": v["eye"],
                              "h_ped": {key: v["h_ped"][key] for key in ("mm", "pose", "part")}}
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{BOX_CASE}: {doc['cases'][BOX_CASE]}", flush=True)
    print(f"written {out} and {npz}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    for name in ("tools", "dice-runner", "scene", "camera", "digest-ref", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--add-h-ped", action="store_true", help="add h_ped to the reference already in --out, on its stored paths")
    ap.add_argument("--add-box-case", action="store_true", help="add the synthetic path that comes within 10 mm of the box")
    a = ap.parse_args()
    sys.dont_write_bytecode = True  # nothing is written into the rule's folders
    sys.path[:0] = [str(a.tools.resolve()), str(a.dice_runner.resolve())]
    import path_check_v9b4 as N

    N.setup(a.scene, a.camera)
    same = N.assert_digest(a.digest_ref)  # the tool's own gate: the same inputs as its control run, or nothing runs
    if a.add_h_ped:
        add_h_ped(N, a)
        return
    if a.add_box_case:
        add_box_case(N, a)
        return
    refs, _ = N.ref_q()
    _W.update(N=N, qh=refs[N.CTRL_HOME])
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = {r["name"]: r for r in pool.map(rule_path, list(CASES), chunksize=1)}

    import path_check_v9c as V9C  # after the paths: dists is the only thing taken from it

    base_json = json.loads(N.BASE.read_text())
    B = rows["C1_s2"]["B"]
    assert all(np.array_equal(r["B"], B) for r in rows.values())
    assert np.array_equal(_W["qh"], np.asarray(base_json["q_home0"])), "home 15 is not the base file's q_home0"
    lo9, hi9, _, _ = N.V9.pedestal(B[2, 3])
    lo3, hi3 = N.V3.pedestal_box(rows["C1_s2"]["pos"], rows["C1_s2"]["yaw"])

    paths, cases = {}, {}

    def add(name, q, source, v9b4=None):
        d = V9C.dists(q, B)
        paths[name] = np.asarray(q, dtype=np.float64)
        cases[name] = {"source": source, "poses": int(len(q)), "knife_self": d["knife_self"], "eye": d["eye"]}
        if v9b4 is not None:
            keys = ("mm", "pose", "link", "knife_part")
            cases[name]["v9b4_knife_self"] = {k: v9b4[k] for k in keys}
            assert all(v9b4[k] == d["knife_self"][k] for k in keys), f"{name}: v9b4 and v9c differ on knife_self"
        print(f"{name}: knife_self {d['knife_self']} eye {d['eye']}", flush=True)

    for name, r in rows.items():
        add(name, r["q"], {"control": "C1" if r["second_deg"] == 90 else "C2", "second_deg": r["second_deg"], "seed": r["seed"],
                           "cut": None, "synthetic": False, "cut_ranges": r["cuts"], "v9b4_why": r["rule_why"]}, r["v9b4_knife_self"])
    for name in ("C2_s0", "C2_s4"):
        for measure in ("knife_self", "eye"):
            m = cases[name][measure]
            if m["mm"] != 0.0:
                continue
            k = int(m["pose"])  # the first pose at 0 mm: a later one is not strictly smaller, so the record keeps this one
            add(f"{name}_before_{measure}", rows[name]["q"][:k], {**cases[name]["source"], "cut": [0, k], "cut_ranges": None})
    q_a = rows["C1_s2"]["q"][int(cases["C1_s2"]["knife_self"]["pose"])]
    q_b = rows["C2_s0"]["q"][int(cases["C2_s0"]["knife_self"]["pose"])]
    s = np.linspace(0.0, 1.0, SYNTHETIC_POSES)[:, None]
    add("synthetic_to_contact", (1.0 - s) * q_a + s * q_b,
        {"control": None, "second_deg": None, "seed": None, "cut": None, "synthetic": True,
         "from": ["C1_s2", int(cases["C1_s2"]["knife_self"]["pose"])], "to": ["C2_s0", int(cases["C2_s0"]["knife_self"]["pose"])]})

    a.out.mkdir(parents=True, exist_ok=True)
    npz = a.out / "self_eye_reference_v9b3_paths.npz"
    np.savez_compressed(npz, **paths)
    doc = {"what": "reference joint paths and values for elrobot_self_eye (see scripts/cutting/tools/self_eye_reference.py)",
           "expected_from": "path_check_v9c.dists", "paths_npz": npz.name, "paths_npz_sha256": sha256(npz),
           "tools_md5": {**{n: md5(a.tools / n) for n in TOOL_FILES},
                         "path_check_v9c.py": md5(a.dice_runner / "path_check_v9c.py")},
           "ONEARM_SRC": os.environ.get("ONEARM_SRC"), "base_json": {"path": str(N.BASE), "sha256": sha256(N.BASE)},
           "digest_ref": {"path": str(a.digest_ref), "md5": md5(a.digest_ref), "same_input": bool(same["same"])},
           "scene": str(a.scene), "camera": {"path": str(a.camera), "md5": md5(a.camera)},
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
           "B": B.tolist(), "pedestal_v9": [lo9.tolist(), hi9.tolist()], "pedestal_v3": [lo3.tolist(), hi3.tolist()],
           "T_G_knife": np.asarray(N.C.MOUNT["T"], float).tolist(), "T_G_cam": N.T_G_cam.tolist(), "CAM_PTS": N.CAM_PTS.tolist(),
           "hand_links": sorted(N.HAND), "own_links": list(N.OWN), "self_mm": N.SELF_MM, "eye_mm": N.EYE_MM, "cases": cases}
    out = a.out / "self_eye_reference_v9b3.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"written {out} and {npz}", flush=True)


if __name__ == "__main__":
    main()
