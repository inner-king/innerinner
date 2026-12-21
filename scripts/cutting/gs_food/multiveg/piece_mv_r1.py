# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable r1, step 1a: the capped 60 mm piece of each vegetable (rule in build_mv_r1.py's docstring).

Runs in an env whose trimesh has a triangulation engine (nerfstudio_simfoundry: mapbox_earcut) because capping the
cut needs one; build_mv_r1.py (simfoundry env) then loads piece_<tag>.ply and piece_<tag>.json.
usage: python -I piece_mv_r1.py <tag> [<tag> ...]
"""
import json, os, sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
D = os.environ["SIMFOUNDRY_LOGS"] + "/final_veg/yt/runs/Data"
VEG = {
    "carrot": ("yt_carrot_AqheTkH9Bjc_r1", "iter_22"),
    "tofu": ("yt_tofu_3RJpRrW1_-M_t10p5_r1", "iter_4"),
    "zucchini": ("yt_zucchini_mBRy2DZCz_o_t10p5_v4sup_r1", "iter_2"),
    "cucumber_sup": ("yt_cucumber_6H-0zH5D2tk_r1", "iter_0"),
    "onion_sup": ("yt_onion_gvaenBbzkwk_t4p5_r1", "iter_0"),
    "ctrl": ("lidar_kitchen_f20293_da3_r1", "iter_3"),
}
PIECE = 0.060


def visual_obj(run, name):
    info = json.load(open(f"{D}/{run}/s11_sim/scene_objects_info.json"))
    ent = next(e for e in info.values() if e["name"] == name)
    return f"{D}/{run}/s11_sim/objects/{ent['category']}/{ent['model']}/urdf/shape/visual/{ent['category']}_{ent['model']}_link_textured_mesh.obj"


def make_piece(vis):
    g = trimesh.Trimesh(vis.vertices.copy(), vis.faces.copy(), process=True)
    g.merge_vertices(); trimesh.repair.fill_holes(g); trimesh.repair.fix_normals(g)
    assert g.is_watertight and g.volume > 0
    s = trimesh.sample.sample_surface_even(g, 20000, seed=0)[0]
    c = s.mean(0); a = np.linalg.svd(s - c, full_matrices=False)[2][0]
    a = a * np.sign(a[np.argmax(np.abs(a))])
    p = (g.vertices - c) @ a
    info = {"axis": a.tolist(), "extent_along_axis_m": float(p.max() - p.min()), "cut": False}
    if p.max() - p.min() > PIECE:
        o = c + (p.max() - PIECE) * a
        g = trimesh.intersections.slice_mesh_plane(g, plane_normal=a, plane_origin=o, cap=True)
        g.merge_vertices(); trimesh.repair.fix_normals(g)
        info.update(cut=True, plane_origin=o.tolist())
    info.update(watertight=bool(g.is_watertight), volume_m3=float(g.volume), extents_m=[float(x) for x in g.extents],
                area_m2=float(g.area), trimesh=trimesh.__version__)
    return g, info


for tag in sys.argv[1:]:
    vis = trimesh.load(visual_obj(*VEG[tag]), force="mesh", process=False)
    g, info = make_piece(vis)
    g.export(HERE / f"piece_{tag}.ply")
    json.dump(info, open(HERE / f"piece_{tag}.json", "w"), indent=1)
    print(tag, json.dumps(info), flush=True)
