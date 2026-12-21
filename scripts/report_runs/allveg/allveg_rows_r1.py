#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The six vegetables' rows for the all-vegetable demonstrations (PLAN_demo_r1_ko.md 2d7b891e, DECISIONS_coord_r1_ko.md 8f22a89d).

usage: allveg_rows_r1.py <tree> [--no-episode]     (simfoundry env, CPU only)

- cucumber, zucchini, onion, potato, garlic: the v2 rows of food_matrix_r1/food_rows_r1.json, copied field for field (read, never written).
- carrot: no v2 row exists. Its argument file is made the way food_rows_v2_gen.py made the others: the v1 file with the two lines
  "--food-albedo" and "material" added at the end, nothing else changed; then the runner's CPU stub (food_matrix_r1/tools/stub_runner.py)
  up to the environment and (unless --no-episode) one whole episode, with the same "clean" test as food_rows_v2_gen.py.
- Every row must name <tree> and its HEAD (436e58b), clean; the six args / base / yaw md5 are checked against the files.
Writes allveg_rows_r1.json next to this file, never over an existing one.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FM = HERE.parent / "food_matrix_r1"
PY = "<CONDA>/envs/simfoundry/bin/python"
V2_KEYS = {"cucumber": "cucumber_jiwoo_flat3mm_v2", "zucchini": "zucchini_jiwoo_v2", "onion": "onion_half_jiwoo_v2",
           "potato": "potato_jiwoo_v2", "garlic": "garlic_jiwoo_v2"}
COMMIT = "436e58b6f1695247def0841436d2ff5bb5a56339"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def git(tree, *a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-c", "filter.lfs.process=", "-c", "filter.lfs.required=false", "-C", str(tree), *a],
                          capture_output=True, text=True, env=env, check=True).stdout.strip()


def stub(tree, mode, args, outdir):
    outdir.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["taskset", "-c", "12,13", "nice", "-n", "19", PY, str(FM / "tools" / "stub_runner.py"), str(tree), mode, str(args), str(outdir)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(tree), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800, cwd=FM / "work")
    last = [line for line in done.stdout.splitlines() if line.startswith(("STUB_OK", "STUB_JSON", "STUB_REFUSED"))]
    return done.returncode, (last[-1] if last else f"NO RESULT LINE; stderr tail: {done.stderr[-400:]}")


def main():
    tree = Path(sys.argv[1]).resolve()
    episode = "--no-episode" not in sys.argv
    out = HERE / "allveg_rows_r1.json"
    if out.exists():
        sys.exit(f"{out} exists")
    head = git(tree, "rev-parse", "HEAD")
    assert head == COMMIT, f"{tree} is at {head}, not {COMMIT}"
    assert not git(tree, "status", "--porcelain", "--untracked-files=no"), f"{tree} has modified tracked files"
    src = FM / "food_rows_r1.json"
    v = json.loads(src.read_text())["rows"]
    doc = {"note": "all-vegetable demonstrations (allveg_r1): five v2 rows copied from food_rows_r1.json, carrot's v2 row made here; "
                   f"tree {tree}, commit {head}; made by allveg_rows_r1.py", "food_rows_r1_md5": md5(src), "rows": {}, "checks": {}}
    for k, key in V2_KEYS.items():
        r = dict(v[key])
        assert r.get("commit") == COMMIT and Path(r.get("tree", "")).resolve() == tree and r.get("food_albedo") == "material", (k, r.get("commit"))
        doc["rows"][k] = dict(r, source_row=key)
    # carrot: the generator's transformation, on the v1 row
    r = dict(v["carrot_jiwoo"])
    text = Path(r["args"]).read_text()
    lines = [t for t in text.split("\n") if t != ""]
    assert "--food-albedo" not in lines and lines.count("--material") == 1 and lines[lines.index("--material") + 1] == "carrot"
    new = HERE / "args" / "foodmatrix_args_carrot_jiwoo_v2_allveg_r1.txt"
    new.parent.mkdir(exist_ok=True)
    if new.exists():
        sys.exit(f"{new} exists")
    new.write_text(text + ("" if text.endswith("\n") else "\n") + "--food-albedo\nmaterial")
    assert [t for t in new.read_text().split("\n") if t != ""] == lines + ["--food-albedo", "material"]
    rc1, line1 = stub(tree, "env", new, HERE / "work" / "carrot_v2_env")
    rc3, line3 = (0, "skipped (--no-episode)") if not episode else stub(tree, "episode", new, HERE / "work" / "carrot_v2_ep")
    clean = rc1 == 0 and rc3 == 0
    if clean and episode:
        s = json.loads(line3[len("STUB_JSON "):])
        clean = bool(s["plan_rejected"] is None and s["refused"] is None and s["strokes"] == 2 and (s["zcap"] or {}).get("ok") and not s["ik_over_limit"])
    doc["checks"]["carrot"] = dict(env=line1[:200], episode=line3[:300], clean=clean)
    print(f"[carrot] env rc {rc1}, episode rc {rc3}, clean {clean}", flush=True)
    if not clean:
        out.write_text(json.dumps(doc, indent=1))
        sys.exit("carrot v2 is not clean on the stub: no carrot row")
    doc["rows"]["carrot"] = dict(r, args=str(new), args_md5=md5(new), name=r["name"] + "_v2", tree=str(tree), commit=head, v1_key="carrot_jiwoo",
                                 food_albedo="material", source_row="carrot_jiwoo + --food-albedo material")
    for k, r in doc["rows"].items():
        for f in ("args", "base", "yaw"):
            assert md5(r[f]) == r[f + "_md5"], (k, f)
        lines = [t for t in Path(r["args"]).read_text().split("\n") if t != ""]
        assert r["base"] in lines and r["yaw"] in lines, k
        assert lines[lines.index("--food-albedo") + 1] == "material" and lines[lines.index("--background") + 1] == "kitchen_mesh", k
    out.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: (r["args_md5"], r["source_row"]) for k, r in doc["rows"].items()}, indent=1))


if __name__ == "__main__":
    main()
