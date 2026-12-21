# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable r1, step 0: pick the vegetables by the rule in GATES_multiveg_skin_r1_ko.md (c8a7765b).

Pool: every object whose category ("_"-split words) holds a key of food_albedo.FOOD_COLORS; kind = that key.
Excluded: lidar_kitchen_f20293_da3_r1 iter_3 (positive control). Checks Q1-Q4, then the largest mesh volume per kind.
Writes selection_mv_r1.json. usage: python -I select_mv_r1.py
"""
import json, os, sys
from pathlib import Path

import numpy as np

DATA = Path(os.environ["SIMFOUNDRY_LOGS"]) / "final_veg" / "yt" / "runs" / "Data"
WT = str(Path(__file__).resolve().parents[4])  # this repository
OUT = Path(__file__).resolve().parent / "selection_mv_r1.json"
CONTROL = ("lidar_kitchen_f20293_da3_r1", "iter_3")
MIN_SIDE, MAX_SIDE = 0.015, 0.500


def visual_obj(run, ent):
    d = DATA / run / "s11_sim" / "objects" / ent["category"] / ent["model"] / "urdf" / "shape" / "visual"
    p = d / f"{ent['category']}_{ent['model']}_link_textured_mesh.obj"
    return p if p.exists() else None


def check(run, ent):
    import trimesh
    r = {"run": run, "name": ent["name"], "category": ent["category"], "model": ent.get("model")}
    p = visual_obj(run, ent)
    r["obj"] = str(p) if p else None
    if p is None:
        r["Q1"] = False; return r
    m = trimesh.load(p, force="mesh", process=False)
    vis = getattr(m, "visual", None)
    uv = getattr(vis, "uv", None)
    mat = getattr(vis, "material", None)
    img = (getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)) if mat is not None else None
    r["Q1"] = bool(uv is not None and len(uv) == len(m.vertices) and img is not None)
    info = DATA / run / "s8_pose" / "info" / f"{ent['name']}.json"
    w = json.loads(info.read_text()).get("size_check", {}).get("warnings") if info.exists() else None
    r["size_check_warnings"] = w
    r["Q2"] = (w is not None and len(w) == 0)
    ext = np.sort(m.extents)
    r["extents_m"] = [round(float(x), 4) for x in ext]
    r["Q3"] = bool(ext[0] >= MIN_SIDE and ext[-1] <= MAX_SIDE)
    g = trimesh.Trimesh(m.vertices.copy(), m.faces.copy(), process=True)
    g.merge_vertices(); trimesh.repair.fill_holes(g); trimesh.repair.fix_normals(g)
    r["watertight"] = bool(g.is_watertight)
    r["volume_m3"] = float(g.volume) if g.is_watertight else None
    r["Q4"] = bool(g.is_watertight and g.volume > 0)
    r["n_faces"] = int(len(m.faces))
    return r


def main():
    sys.path.insert(0, WT)
    from simfoundry.cutting import food_albedo as FA
    keys = sorted(FA.FOOD_COLORS)
    rows = []
    for f in sorted(DATA.glob("*/s11_sim/scene_objects_info.json")):
        run = f.parts[-3]
        for ent in json.loads(f.read_text()).values():
            words = ent["category"].split("_")
            kinds = [k for k in keys if k in words]
            if not kinds:
                continue
            r = check(run, ent); r["kind"] = kinds[0]; r["kinds_matched"] = kinds
            r["control"] = (run, ent["name"]) == CONTROL
            r["pass"] = bool(r.get("Q1") and r.get("Q2") and r.get("Q3") and r.get("Q4"))
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("run", "name", "category", "kind", "Q1", "Q2", "Q3", "Q4", "extents_m", "volume_m3", "control")}), flush=True)
    pick = {}
    for r in sorted(rows, key=lambda r: (r["run"], int(r["name"].split("_")[1]))):
        if r["control"] or not r["pass"]:
            continue
        cur = pick.get(r["kind"])
        if cur is None or r["volume_m3"] > cur["volume_m3"]:
            pick[r["kind"]] = r
    ctrl = next((r for r in rows if r["control"]), None)
    out = {"rule": "GATES_multiveg_skin_r1_ko.md c8a7765b", "food_keys": keys, "candidates": rows,
           "selected": {k: {kk: v[kk] for kk in ("run", "name", "category", "obj", "extents_m", "volume_m3")} for k, v in sorted(pick.items())},
           "control": ctrl}
    OUT.write_text(json.dumps(out, indent=1))
    print("SELECTED", json.dumps(out["selected"], indent=1))
    print("CONTROL", json.dumps({k: ctrl.get(k) for k in ("run", "name", "pass", "extents_m", "volume_m3")} if ctrl else None))


if __name__ == "__main__":
    main()
