# SPDX-License-Identifier: Apache-2.0
"""The kitchen as the plan places it: the static surfaces the camera guard would read if the kept props stood at their planned poses.

Two steps, in two environments (pxr is importable only in simfoundry-editor; the plan needs simfoundry):

    export  (simfoundry):         python camera_guard_planned_scene.py export <planned_scene.json>
        The pinned layout's kitchen plan: the background, the cart and the two pedestals (plan["boxes"]), and the kept props iter_1, 2, 3, 5,
        6, 7 with their planned poses (plan["poses"], position and quaternion XYZW) and their assets (category, model, scale from the scene JSON).

    build   (simfoundry-editor):  python camera_guard_planned_scene.py build <planned_scene.json> <surfaces.npz> <surfaces.json>
        An in-memory stage: the background at the origin, each prop as an Xform at its planned pose with its asset referenced under it, and each
        box as a unit Cube scaled to its size. scene_surfaces.read_surfaces reads it exactly as the draft's guard reads the stage (the visible
        gprims under /World, the robots and the knife left out, which here are not in the stage). The triangles go to the npz (one array per
        surface, named s000, s001, ...) and the surface records (path, type, triangles, closed) to the json.

The props are the planned poses, not the poses the simulator reached: this is the planned scene, the one the guard's expected values are read on.
Stand-ins: none for the geometry (the assets are the pinned ones; their visual meshes are what read_surfaces reads); the poses are the plan's.
"""

import json, os
import sys
from pathlib import Path

ASSETS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/datasets_lidar/real2sim-assets/objects'))
BACKGROUND = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar/s14_og/background/mesh_background_0.usd'))
PROPS = ("iter_1", "iter_2", "iter_3", "iter_5", "iter_6", "iter_7")  # the plan's kept props, besides the background (iter_0, iter_4, robot0 removed)
REPO = Path(__file__).resolve().parents[3]


def export(out_path):
    sys.path.insert(0, str(REPO / "scripts" / "elrobot" / "twoarm"))
    import t2_kitchen as K  # noqa: E402
    import t2_layout as L  # noqa: E402

    layout, _sha = L.load_pinned_layout()
    plan = K.kitchen_plan(layout)
    scene = json.loads(Path(K.SCENE_FILE).read_text(encoding="utf-8"))
    init = scene["objects_info"]["init_info"]
    props = {}
    for name in PROPS:
        args = init[name]["args"]
        pos, quat = plan["poses"][name]
        model = args["model"]
        category = args["category"]
        props[name] = {"category": category, "model": model, "usd": str(ASSETS / category / model / "usd" / f"{model}.usd"),
                       "scale": [float(v) for v in args.get("scale", [1.0, 1.0, 1.0])],
                       "pos": [float(v) for v in pos], "quat_xyzw": [float(v) for v in quat]}
    boxes = [{"name": b["name"], "centre_m": [float(v) for v in b["centre_m"]], "size_m": [float(v) for v in b["size_m"]]}
             for b in plan["boxes"]]
    spec = {"background": str(BACKGROUND), "props": props, "boxes": boxes}
    Path(out_path).write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(json.dumps({"props": {n: p["usd"] for n, p in props.items()}, "boxes": [b["name"] for b in boxes]}))


def build(spec_path, npz_path, json_path):
    from pxr import Gf, Usd, UsdGeom  # noqa: E402  (the editor env's pxr)
    sys.path.insert(0, str(REPO / "scripts" / "elrobot" / "twoarm"))
    import numpy as np  # noqa: E402
    import scene_surfaces  # noqa: E402

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)  # the Isaac stage the draft reads is in metres; USD's own fallback is centimetres
    UsdGeom.Xform.Define(stage, "/World")
    bg = stage.DefinePrim("/World/mesh_background_0", "Xform")
    bg.GetReferences().AddReference(spec["background"])
    for name, p in spec["props"].items():
        prim = stage.DefinePrim(f"/World/{name}", "Xform")
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp().Set(Gf.Vec3d(*p["pos"]))
        x, y, z, w = p["quat_xyzw"]
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
        if any(abs(v - 1.0) > 1e-12 for v in p["scale"]):
            xf.AddScaleOp().Set(Gf.Vec3f(*p["scale"]))
        prim.GetReferences().AddReference(p["usd"])
    for b in spec["boxes"]:
        cube = UsdGeom.Cube.Define(stage, f"/World/box_{b['name']}")
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*b["centre_m"]))
        xf.AddScaleOp().Set(Gf.Vec3f(*b["size_m"]))
    soups, record = scene_surfaces.read_surfaces(stage, root_path="/World")
    names = list(soups)
    np.savez(npz_path, **{f"s{i:03d}": np.asarray(soups[n], dtype=np.float64) for i, n in enumerate(names)})
    Path(json_path).write_text(json.dumps({"names": names, "record": record}, indent=2, default=str), encoding="utf-8")
    total = sum(len(soups[n]) for n in names)
    print(json.dumps({"surfaces": len(names), "triangles": int(total), "skipped": len(record.get("skipped", []))}))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "export":
        export(sys.argv[2])
    elif mode == "build":
        build(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(f"unknown mode {mode!r}: export or build")
