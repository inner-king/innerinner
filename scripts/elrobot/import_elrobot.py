# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Imports the ElRobot URDF into an OmniGibson USD asset, following examples/robots/import_custom_robot.py.

Steps (coder 2, 2026-11-12):
  1. Read the config. A real run refuses while a TBD value (the design memo's decision) is left. --dry-run lists them.
  2. Copy source_dir (read-only input) to work_dir and check each copied file's sha256 against the source.
  3. Apply the reviewed URDF patches to the copy. A patch must match exactly `count` times, or the run stops.
  4. Import the copy with import_og_asset_from_urdf. This starts Kit (a GPU job: run it under gpu_run.sh).
     OMNIGIBSON_DATA_PATH is set to out_root before OmniGibson is imported, so the asset lands there.
  5. Move the robot so its bottom sits at z = 0, as the example does (normalize_base_to_floor).
  6. Write import_summary.json in run_root: versions, paths, hashes, patches and the z offset.

The example in deps/ is out of date for this OmniGibson version: its call to import_og_asset_from_urdf omits dataset_name,
which the function requires. This script passes it.

Usage:
  python -I -B import_elrobot.py --config elrobot_import.yaml --dry-run
  gpu_run.sh --what "elrobot import" -- python -I -B import_elrobot.py --config elrobot_import.yaml
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

TBD = "TBD"
HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
# the worktree goes first here, so the simfoundry this script reports is the worktree's
sys.path.insert(0, str(WORKTREE))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f"config {path} is not a mapping")
    return cfg


def find_tbd(node, prefix=""):
    """Dotted names of every value that is still the TBD marker. Dicts and lists are searched."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            found += find_tbd(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            found += find_tbd(value, f"{prefix}[{i}]")
    elif node == TBD:
        found.append(prefix)
    return found


def package_origin(name):
    """Where a package would be imported from, found without importing it (importing omnigibson starts Kit)."""
    spec = importlib.util.find_spec(name)
    return spec.origin if spec else None


def report_packages(expect_root):
    """Prints the omnigibson and simfoundry origins. A simfoundry from outside the worktree is a warning here: this script
    does not use the worktree's simfoundry, but the logs must show which copy ran (the env points at the old clone)."""
    for name in ("omnigibson", "simfoundry"):
        origin = package_origin(name)
        print(f"{name} origin: {origin}", flush=True)
    sim_origin = package_origin("simfoundry") or ""
    if not sim_origin.startswith(str(expect_root) + os.sep):
        print(f"WARNING: simfoundry is not from the worktree {expect_root}", flush=True)


def copy_source(source_dir, work_dir, manifest_path):
    """Copies every file of source_dir into work_dir and checks each copy's sha256 against its source."""
    src, dst = Path(source_dir), Path(work_dir)
    if dst.exists():
        raise SystemExit(f"work_dir {dst} already exists: refusing to overwrite (move it aside by hand, then rerun)")
    files = sorted(p for p in src.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"source_dir {src} has no files")
    entries = []
    for p in files:
        rel = p.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        src_hash, copy_hash = sha256_of(p), sha256_of(target)
        if src_hash != copy_hash:
            raise SystemExit(f"copy mismatch for {rel}: source {src_hash} copy {copy_hash}")
        entries.append({"path": str(rel), "bytes": p.stat().st_size, "sha256": src_hash})
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"source_dir": str(src), "work_dir": str(dst), "files": entries}, f, indent=1)
    return entries


def apply_patches(work_dir, patches):
    """Applies reviewed text patches to files inside work_dir only. Each patch must match exactly `count` times."""
    root = Path(work_dir).resolve()
    done = []
    for i, patch in enumerate(patches or []):
        rel, find, replace = patch["file"], patch["find"], patch["replace"]
        count = int(patch.get("count", 1))
        target = (root / rel).resolve()
        if root not in target.parents:
            raise SystemExit(f"patch {i}: {rel} is outside work_dir")
        text = target.read_text(encoding="utf-8")
        matches = text.count(find)
        if matches != count:
            raise SystemExit(f"patch {i} on {rel}: {matches} matches, expected {count}; nothing changed by this patch")
        before = sha256_of(target)
        target.write_text(text.replace(find, replace), encoding="utf-8")
        done.append({"index": i, "file": rel, "matches": matches, "sha256_before": before, "sha256_after": sha256_of(target)})
    return done


def urdf_link_names(urdf_path):
    """Names of the <link> elements of a URDF: the names OmniGibson keeps for the prims."""
    return {link.get("name") for link in ET.parse(urdf_path).getroot().findall("link")}


def set_environment(cfg):
    """Must run before omnigibson is imported: OmniGibson reads these at import time.

    Only the conversion writes to out_root. The appdata path stays at its default on purpose: every other run uses the
    old clone's appdata, and a new folder makes Kit rebuild its caches (a long first boot that was never tested here).
    """
    out_root = Path(cfg["out_root"])
    out_root.mkdir(parents=True, exist_ok=True)
    os.environ["OMNIGIBSON_DATA_PATH"] = str(out_root)
    os.environ["OMNIGIBSON_HEADLESS"] = "true"


def _usd_physics():
    # standalone usd-core in the editor env, Isaac's pxr once Kit is running (the same module names either way)
    from pxr import UsdPhysics

    return UsdPhysics


def _find_prims_with_condition(condition, root_prim):
    found = [root_prim] if condition(root_prim) else []
    for child in root_prim.GetChildren():
        found += _find_prims_with_condition(condition=condition, root_prim=child)
    return found


def _find_prim_with_condition(condition, root_prim):
    if condition(root_prim):
        return root_prim
    for child in root_prim.GetChildren():
        found = _find_prim_with_condition(condition=condition, root_prim=child)
        if found is not None:
            return found
    return None


def find_articulation_root_prim(root_prim):
    UsdPhysics = _usd_physics()
    return _find_prim_with_condition(condition=lambda p: p.HasAPI(UsdPhysics.ArticulationRootAPI), root_prim=root_prim)


def is_joint(prim, only_articulated=True):
    prim_type = prim.GetPrimTypeInfo().GetTypeName().lower()
    if only_articulated and "fixed" in prim_type:
        return False
    return "joint" in prim_type


def find_all_joints(root_prim, only_articulated=True):
    return _find_prims_with_condition(
        condition=lambda x: is_joint(x, only_articulated=only_articulated), root_prim=root_prim
    )


def is_rigid_body(prim):
    UsdPhysics = _usd_physics()
    prim_type = prim.GetPrimTypeInfo().GetTypeName().lower()
    return "xform" in prim_type and prim.HasAPI(UsdPhysics.RigidBodyAPI)


def find_all_rigid_bodies(root_prim):
    return _find_prims_with_condition(condition=is_rigid_body, root_prim=root_prim)


def is_mesh(prim):
    prim_type = prim.GetPrimTypeInfo().GetTypeName().lower()
    return "mesh" in prim_type


def find_all_meshes(root_prim):
    return _find_prims_with_condition(condition=is_mesh, root_prim=root_prim)


def normalize_base_to_floor(prim, lazy):
    """Moves the whole robot so that its lowest point sits at z = 0, the canonical frame of the example.

    The shift is written once, on the articulation root's translate. Every link, visual and collider is a descendant of
    that root, so they all move together. Shifting each child separately would move the meshes nested under the links
    twice. A root with transform ops other than one translate is refused rather than shifted by a guess.
    """
    from pxr import Gf, UsdGeom

    articulation_root = find_articulation_root_prim(root_prim=prim)
    if articulation_root is None:
        raise SystemExit("no articulation root in the imported asset")
    bbox_cache = lazy.isaacsim.core.utils.bounds.create_bbox_cache(use_extents_hint=False)
    aabb = lazy.isaacsim.core.utils.bounds.compute_aabb(bbox_cache=bbox_cache, prim_path=prim.GetPrimPath().pathString)
    z = float(aabb[2])  # the lowest point of the robot in the world
    if z == 0.0:
        return 0.0  # already on the floor: nothing to write
    xformable = UsdGeom.Xformable(articulation_root)
    ops = xformable.GetOrderedXformOps()
    if not ops:
        xformable.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -z))
    elif len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTranslate:
        value = ops[0].Get()
        ops[0].Set(type(value)(value[0], value[1], value[2] - z))
    else:
        raise SystemExit(f"articulation root {articulation_root.GetPath()} has transform ops this shift does not handle")
    return z


def fix_drive_types_and_finger_speed(root_prim, finger_joints, finger_max_speed_m_s):
    """Writes force drives and the finger speed cap into the converted asset; returns the values before and after.

    The Isaac URDF importer writes every joint drive as an acceleration drive (gains scaled by the link's inertia), so the
    stiffness and damping are not N*m/rad or N/m. The gains and efforts of this robot are torques and forces, so every
    drive becomes a force drive. The URDF's velocity of 4.71 is a rad/s value for the gear, and it is written on the fingers
    as a speed cap of 4.71 m/s; the finger cap is finger_max_speed_m_s (0.054 m/s: 4.71 rad/s x 0.0115 m/rad).
    """
    from pxr import Usd

    changes = []
    for prim in Usd.PrimRange(root_prim):
        type_name = prim.GetTypeName()
        if type_name not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            continue
        kind = "angular" if type_name == "PhysicsRevoluteJoint" else "linear"
        drive_type = prim.GetAttribute(f"drive:{kind}:physics:type")
        if drive_type.IsValid():
            before = drive_type.Get()
            drive_type.Set("force")
            changes.append({"joint": prim.GetName(), "attribute": f"drive:{kind}:physics:type", "before": before, "after": "force"})
        if prim.GetName() in finger_joints:
            speed = prim.GetAttribute("physxJoint:maxJointVelocity")
            before = speed.Get() if speed.IsValid() else None
            if speed.IsValid():
                speed.Set(float(finger_max_speed_m_s))
            changes.append({"joint": prim.GetName(), "attribute": "physxJoint:maxJointVelocity", "before": before,
                            "after": float(finger_max_speed_m_s)})
    return changes


def set_drive_gains(root_prim, finger_joints, drive):
    """Writes the drive stiffness, damping and force cap into the converted asset, and returns before and after.

    PhysX reads these from the USD at load. The ElRobot class does not write them at run time (its runtime writes did not
    reach the drives: a gain of 800 and a cap of 100 gave the same trajectories as 80 and 2.94, 11-12 22:3x). The values are
    provisional: the arm gain of 80 N*m/rad saturates the 2.94 N*m cap at 0.037 rad (2.94 / 80), and the ST3215's own
    position control is not matched yet.
    """
    from pxr import Usd

    changes = []
    for prim in Usd.PrimRange(root_prim):
        type_name = prim.GetTypeName()
        if type_name not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            continue
        kind = "angular" if type_name == "PhysicsRevoluteJoint" else "linear"
        group = drive["finger"] if prim.GetName() in finger_joints else drive["arm"]
        for key, usd_name in (("stiffness", "stiffness"), ("damping", "damping"), ("max_force", "maxForce")):
            attribute = prim.GetAttribute(f"drive:{kind}:physics:{usd_name}")
            if not attribute.IsValid():
                raise SystemExit(f"{prim.GetPath()} has no drive:{kind}:physics:{usd_name}")
            value = float(group[key])
            # a rotational drive's stiffness and damping are written per DEGREE in the USD (N*m/deg, N*m*s/deg); the
            # gains here are per radian (N*m/rad, N*m*s/rad). The force cap is N*m either way.
            if kind == "angular" and key in ("stiffness", "damping"):
                value = value * math.pi / 180.0
            before = attribute.Get()
            attribute.Set(value)
            changes.append({"joint": prim.GetName(), "attribute": f"drive:{kind}:physics:{usd_name}",
                            "before": before, "after": value, "given": float(group[key])})
    return changes


def convert(cfg, work_urdf):
    """Runs the OmniGibson conversion. Imports omnigibson here, after set_environment(), and needs a GPU run."""
    import omnigibson as og
    import omnigibson.lazy as lazy
    from omnigibson.macros import gm
    from omnigibson.utils.asset_conversion_utils import import_og_asset_from_urdf

    gm.ENABLE_FLATCACHE = False  # write directly to USD, as the example does
    gm.HEADLESS = True
    print(f"omnigibson.__file__ = {og.__file__}  version {og.__version__}", flush=True)
    import simfoundry

    print(f"simfoundry.__file__ = {simfoundry.__file__}", flush=True)
    collision = cfg["collision"]
    urdf_path, usd_path, prim = import_og_asset_from_urdf(
        category="robot",
        model=cfg["model_name"],
        dataset_name=cfg["dataset_name"],
        urdf_path=str(work_urdf),
        collision_method=None if collision["method"] == "premade" else collision["method"],
        coacd_links=collision.get("coacd_links") or [],
        convex_links=collision["convex_links"],
        no_decompose_links=collision["no_decompose_links"],
        visual_only_links=collision["visual_only_links"],
        keep_instanceable=cfg["keep_instanceable"],
        merge_fixed_joints=cfg["merge_fixed_joints"],
        import_inertia_tensor=True,
        hull_count=collision["hull_count"],
        overwrite=cfg["overwrite"],
        use_usda=cfg["use_usda"],
    )
    # The tool frame is added afterwards, on CPU, by finish_asset.py: inside Kit, add_eef_link called XFormPrim with
    # prim_path=, which this Isaac version does not have (run 003, 11-12 21:49).
    drive_changes = fix_drive_types_and_finger_speed(
        prim, cfg["gripper"]["finger_joints"], cfg["gripper"]["finger_max_speed_m_s"])
    drive_changes += set_drive_gains(prim, cfg["gripper"]["finger_joints"], cfg["drive"])
    z_offset = 0.0
    stage = lazy.isaacsim.core.utils.stage.get_current_stage()
    if cfg["normalize_base_to_floor"]:
        z_offset = normalize_base_to_floor(prim, lazy)
    stage.Save()
    return {
        "urdf_path": str(urdf_path),
        "drive_changes": drive_changes,
        "usd_path": str(usd_path),
        "usd_sha256": sha256_of(usd_path) if os.path.exists(usd_path) else None,
        "z_offset_m": z_offset,
        "omnigibson_file": og.__file__,
        "omnigibson_version": og.__version__,
        "simfoundry_file": simfoundry.__file__,
    }


def visual_mesh_files(urdf_path):
    """The mesh files of the <visual> elements as the URDF writes them (relative to its folder), without repeats."""
    root = ET.parse(urdf_path).getroot()
    return sorted({mesh.get("filename") for link in root.findall("link") for vis in link.findall("visual") for mesh in vis.iter("mesh")})


def _mesh_rows(root):
    """(link, kind, filename, scale) for every mesh element of a parsed URDF, visual and collision alike."""
    return [
        (link.get("name"), kind, mesh.get("filename"), mesh.get("scale"))
        for link in root.findall("link")
        for kind in ("visual", "collision")
        for el in link.findall(kind)
        for mesh in el.iter("mesh")
    ]


def mesh_patch_problems(before_text, after_text):
    """What the URDF patches changed on the mesh elements beyond the .stl -> .obj extension. An empty list is fine.

    The scale is part of the check on purpose: a unit change would move every visual and collision by 1000x.
    """
    try:
        before = _mesh_rows(ET.fromstring(before_text.encode("utf-8")))
        after = _mesh_rows(ET.fromstring(after_text.encode("utf-8")))
    except ET.ParseError as err:
        return [f"URDF does not parse after patching: {err}"]
    problems = []
    if len(before) != len(after):
        problems.append(f"mesh element count changed: {len(before)} -> {len(after)}")
    for b, a in zip(before, after):
        if (b[0], b[1], b[3]) != (a[0], a[1], a[3]):
            problems.append(f"{b[0]} {b[1]}: link, kind or scale changed")
        expected = b[2][:-4] + ".obj" if b[2].endswith(".stl") else b[2]
        if a[2] != expected:
            problems.append(f"{b[0]} {b[1]}: mesh {a[2]!r}, expected {expected!r}")
    left = sorted({row[2] for row in after if row[2].endswith(".stl")})
    if left:
        problems.append(f".stl still referenced after patching: {left}")
    return problems


def preview_patches(source_urdf, patches):
    """Counts each URDF patch's matches in the source text, in memory, and checks the mesh elements of the result.

    Nothing is written. Returns (lines, problems): one line per patch, and a list of problems (empty when all is well).
    """
    source = Path(source_urdf)
    original = source.read_text(encoding="utf-8")
    text = original
    lines, problems = [], []
    for i, patch in enumerate(patches):
        if patch["file"] != source.name:
            problems.append(f"patch {i} targets {patch['file']}, but the URDF is {source.name}")
            continue
        expected = int(patch.get("count", 1))
        matches = text.count(patch["find"])
        verdict = "ok" if matches == expected else "MISMATCH"
        lines.append(f"patch {i:2d}: {matches} match(es), expected {expected}: {verdict}")
        if matches != expected:
            problems.append(f"patch {i}: {matches} matches, expected {expected}")
        text = text.replace(patch["find"], patch["replace"])
    problems += mesh_patch_problems(original, text)
    return lines, problems


def export_stl_meshes_to_obj(work_dir, rel_paths, record_path, urdf_path, tolerance=1e-6):
    """Writes an OBJ copy of each STL next to it in the work copy, and checks each copy against its STL.

    The copy keeps the STL's vertices and faces in the same order, so the URDF's <mesh scale> applies to it unchanged.
    Per file the record holds the vertex and face counts before and after merging duplicate vertices, the largest
    coordinate difference and bounding-box difference (in the STL's own units: the URDF scale 0.001 means millimetres),
    the scale attribute the URDF gives the file, the tool versions, and both sha256 values. A failed check stops the run
    before the URDF is patched, and the record is written either way.
    """
    import numpy as np
    import trimesh

    work = Path(work_dir)
    scales = {}
    for _, _, filename, scale in _mesh_rows(ET.parse(urdf_path).getroot()):
        scales.setdefault(filename, set()).add(scale)
    records, problems = [], []
    for rel in rel_paths:
        if not rel.endswith(".stl"):
            problems.append(f"{rel}: not an .stl file")
            continue
        src = work / rel
        dst = src.with_suffix(".obj")
        stl = trimesh.load(str(src), force="mesh", process=False)
        stl.export(str(dst), file_type="obj")
        obj = trimesh.load(str(dst), force="mesh", process=False)
        stl_merged = stl.copy()
        stl_merged.merge_vertices()
        obj_merged = obj.copy()
        obj_merged.merge_vertices()
        same_shape = stl.vertices.shape == obj.vertices.shape
        coord_diff = float(np.abs(stl.vertices - obj.vertices).max()) if same_shape else float("nan")
        bounds_diff = float(np.abs(stl.bounds - obj.bounds).max())
        bad = []
        if len(stl.faces) != len(obj.faces):
            bad.append("face count")
        if not same_shape:
            bad.append("vertex count")
        elif not coord_diff <= tolerance:
            bad.append("coordinates")
        if len(stl_merged.vertices) != len(obj_merged.vertices):
            bad.append("merged vertex count")
        if not bounds_diff <= tolerance:
            bad.append("bounding box")
        record = {
            "file": rel,
            "obj_file": dst.name,
            "stl_sha256": sha256_of(src),
            "obj_sha256": sha256_of(dst),
            "stl_vertices": len(stl.vertices),
            "stl_vertices_merged": len(stl_merged.vertices),
            "stl_faces": len(stl.faces),
            "obj_vertices": len(obj.vertices),
            "obj_vertices_merged": len(obj_merged.vertices),
            "obj_faces": len(obj.faces),
            "max_coordinate_diff": coord_diff,
            "max_bounds_diff": bounds_diff,
            "urdf_scale": sorted(scales.get(rel, set())),
            "checks_passed": not bad,
        }
        records.append(record)
        if bad:
            problems.append(f"{rel}: {', '.join(bad)}")
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tool": {"trimesh": trimesh.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
                         "export": "trimesh.Trimesh.export(file_type='obj'), loaded with process=False"},
                "tolerance": tolerance,
                "files": records,
            },
            f,
            indent=1,
        )
    if problems:
        raise SystemExit("OBJ check failed (see " + str(record_path) + "): " + "; ".join(problems))
    return records


def simplify_convex_hull(tm, max_vertices=60, max_faces=128):
    """A copy of omnigibson.utils.asset_conversion_utils.simplify_convex_hull (OmniGibson 3.8.0, line 1960).

    The converter reduces every convex hull to at most 60 vertices with quadric edge collapse (pymeshlab), so PhysX on
    the GPU accepts it. The collision made here must be reduced the same way, or it differs from the converter's own.
    Kept in step with the original by hand; the original is the reference.
    """
    import trimesh

    if len(tm.vertices) <= max_vertices:
        return tm
    import pymeshlab  # an optional dependency of OmniGibson, installed in the simfoundry env

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=tm.vertices, face_matrix=tm.faces, v_normals_matrix=tm.vertex_normals))
    while len(ms.current_mesh().vertex_matrix()) > max_vertices:
        ms.apply_filter("meshing_decimation_quadric_edge_collapse", targetfacenum=max_faces)
        max_faces -= 2
    vertices_reduced = ms.current_mesh().vertex_matrix()
    faces_reduced = ms.current_mesh().face_matrix()
    vertex_normals_reduced = ms.current_mesh().vertex_normal_matrix()
    return trimesh.Trimesh(vertices=vertices_reduced, faces=faces_reduced, vertex_normals=vertex_normals_reduced).convex_hull


def premade_convex_collisions(work_dir, urdf_path, convex_links):
    """Writes one convex collision hull per convex link into the work copy, in metres, and rewrites the URDF's collisions.

    OmniGibson's own approximation (get_collision_approximation_for_urdf) takes the visual mesh without the URDF's <mesh
    scale>. An STL in millimetres with scale 0.001 then gets a collision 1000 times too large (run 004: base_link collider
    100 m for a 0.1 m link). Here the hull is taken of the mesh in its own units, and the box size is multiplied by the
    visual's scale: the collision scale is in metres, and the unit-box OBJ is the same layout the approximation writes.
    The URDF's old collision elements are removed, so the converter gets only these. Links not in convex_links (the
    visual-only gear) get no collision.
    """
    import numpy as np
    import trimesh

    work = Path(work_dir)
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    records = []
    out_dir = work / "meshes" / "collision"
    out_dir.mkdir(parents=True, exist_ok=True)
    for link in root.findall("link"):
        name = link.get("name")
        for old in link.findall("collision"):
            link.remove(old)
        if name not in convex_links:
            continue
        visual = link.find("visual")
        mesh_el = visual.find("geometry/mesh")
        vis_file = mesh_el.get("filename")
        vis_scale = np.array([float(v) for v in mesh_el.get("scale", "1 1 1").split()])
        mesh = trimesh.load(str(work / vis_file), force="mesh", process=False)
        hull = mesh.convex_hull
        if not hull.is_volume:
            hull = hull.convex_hull
        hull = simplify_convex_hull(hull)  # the same reduction OmniGibson applies to convex hulls, before the box is taken
        box = np.asarray(hull.bounding_box.extents, dtype=float)  # the box in the mesh's units (mm here)
        if not np.all(box > 0):
            raise SystemExit(f"{name}: the hull has an empty bounding box")
        unit = hull.copy()
        unit.apply_transform(np.diag(np.append(1.0 / box, 1.0)))  # unit box, as OmniGibson writes it
        col_name = f"{name}_col_0"
        filename = f"meshes/collision/{col_name}.obj"
        unit.export(str(work / filename), file_type="obj")
        collision = ET.SubElement(link, "collision")
        collision.set("name", col_name)
        origin = visual.find("origin")
        if origin is not None:
            collision.append(_copy_element(origin))
        geometry = ET.SubElement(collision, "geometry")
        mesh_out = ET.SubElement(geometry, "mesh")
        mesh_out.set("filename", filename)
        mesh_out.set("scale", " ".join(f"{float(v):.10g}" for v in box * vis_scale))
        records.append({
            "link": name,
            "visual_file": vis_file,
            "visual_scale": [float(v) for v in vis_scale],
            "box_in_mesh_units": [float(v) for v in box],
            "collision_file": filename,
            "collision_scale_m": [float(v) for v in box * vis_scale],
            "hull_vertices": int(len(unit.vertices)),
            "hull_faces": int(len(unit.faces)),
        })
    tree.write(str(urdf_path), encoding="utf-8", xml_declaration=True)
    return records


def _copy_element(el):
    import copy

    return copy.deepcopy(el)


def plan_lines(cfg, work_urdf, run_dir):
    out = Path(cfg["out_root"]) / cfg["dataset_name"] / "objects" / "robot" / cfg["model_name"]
    lines = [
        f"source_dir (read only): {cfg['source_dir']}",
        f"work_dir (copy, refused if it exists): {Path(cfg['work_dir']) / cfg['dataset_name']}",
        f"URDF used for conversion: {work_urdf}",
        f"run_root (summary, manifests): {run_dir}",
        f"OMNIGIBSON_DATA_PATH: {cfg['out_root']}  (asset folder: {out})",
        "OMNIGIBSON_APPDATA_PATH: not set (the default appdata is used)",
        f"patches: {len(cfg.get('urdf_patches') or []) if isinstance(cfg.get('urdf_patches'), list) else 'TBD'}",
        f"collision method: {cfg['collision']['method']}",
    ]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description="Import the ElRobot URDF into an OmniGibson USD asset.")
    ap.add_argument("--config", required=True, help="path to elrobot_import.yaml")
    ap.add_argument("--dry-run", action="store_true", help="list TBD values and the plan; start nothing, write nothing")
    ap.add_argument("--expect-root", default=str(WORKTREE), help="worktree that simfoundry should come from")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tbd = find_tbd(cfg)
    work_dir = Path(cfg["work_dir"]) / cfg["dataset_name"]  # one copy per dataset_name: a new name never needs hand moves
    work_urdf = work_dir / cfg["urdf_name"]
    run_dir = Path(cfg["run_root"]) / cfg["dataset_name"]
    print(f"time {time.strftime('%F %T')}  python {sys.executable}", flush=True)
    report_packages(Path(args.expect_root))
    for line in plan_lines(cfg, work_urdf, run_dir):
        print(line, flush=True)
    print(f"TBD values left: {tbd if tbd else 'none'}", flush=True)
    source_urdf = Path(cfg["source_dir"]) / cfg["urdf_name"]
    patch_lines, patch_problems = [], []
    if source_urdf.exists() and cfg.get("urdf_patches"):
        patch_lines, patch_problems = preview_patches(source_urdf, cfg["urdf_patches"])
    if args.dry_run:
        for line in patch_lines:
            print(line, flush=True)
        for problem in patch_problems:
            print(f"PROBLEM: {problem}", flush=True)
        print("dry run: nothing copied, nothing patched, nothing started", flush=True)
        return 2 if patch_problems else 0
    if tbd:
        print("refused: TBD values remain (the design memo must fill them first)", flush=True)
        return 2
    if "TBD" in str(cfg["dataset_name"]):
        print("refused: dataset_name still carries TBD", flush=True)
        return 2
    eef_link = cfg["gripper"]["eef_link"]
    if eef_link != "none":
        g = cfg["gripper"]
        missing = [k for k in ("eef_parent_link", "eef_position", "eef_orientation") if k not in g or g[k] == TBD]
        if missing or len(g["eef_position"]) != 3 or len(g["eef_orientation"]) != 4:
            print("refused: an eef link needs gripper.eef_parent_link, eef_position (3 metres) and eef_orientation "
                  f"(x, y, z, w) (missing or malformed: {missing or 'lengths'})", flush=True)
            return 2
        # the parent must be a link of the source URDF and the new name must not be: refused before anything is written
        links = urdf_link_names(Path(cfg["source_dir"]) / cfg["urdf_name"])
        if g["eef_parent_link"] not in links or eef_link in links:
            print(f"refused: eef parent {g['eef_parent_link']} must be a link of the URDF, and eef link {eef_link} must not be "
                  f"(the URDF has {len(links)} links)", flush=True)
            return 2

    if not source_urdf.exists():
        print(f"refused: source URDF not found: {source_urdf}", flush=True)
        return 2
    if patch_problems:
        for line in patch_lines:
            print(line, flush=True)
        print("refused: the URDF patches do not apply as reviewed (nothing written): " + "; ".join(patch_problems), flush=True)
        return 2

    run_dir.mkdir(parents=True, exist_ok=False)  # a run folder is never reused
    entries = copy_source(cfg["source_dir"], work_dir, run_dir / "copy_manifest.json")
    print(f"copied {len(entries)} files from source_dir to work_dir; sha256 checked", flush=True)
    if cfg.get("visual_meshes_to_obj"):
        records = export_stl_meshes_to_obj(
            work_dir, visual_mesh_files(work_urdf), run_dir / "visual_obj_check.json", work_urdf
        )
        print(f"exported {len(records)} visual meshes to OBJ in the work copy; every check passed", flush=True)
    patches = apply_patches(work_dir, cfg.get("urdf_patches") or [])
    after_problems = mesh_patch_problems(source_urdf.read_text(encoding="utf-8"), work_urdf.read_text(encoding="utf-8"))
    if after_problems:
        raise SystemExit("the patched work URDF differs from the preview: " + "; ".join(after_problems))
    if cfg["collision"]["method"] == "premade":
        hulls = premade_convex_collisions(work_dir, work_urdf, cfg["collision"]["convex_links"])
        with open(run_dir / "premade_collisions.json", "w", encoding="utf-8") as f:
            json.dump(hulls, f, indent=1)
        print(f"wrote {len(hulls)} convex collision hulls in metres to the work copy", flush=True)
    with open(run_dir / "patches.json", "w", encoding="utf-8") as f:
        json.dump(patches, f, indent=1)
    print(f"applied {len(patches)} URDF patch(es) to the work copy", flush=True)

    set_environment(cfg)
    try:
        result = convert(cfg, work_urdf)
    except BaseException as err:
        with open(run_dir / "failed.json", "w", encoding="utf-8") as f:
            json.dump({"time": time.strftime("%F %T"), "stage": "convert", "error": repr(err)}, f, indent=1)
        raise
    summary = {
        "time": time.strftime("%F %T"),
        "config": cfg,
        "copy_files": len(entries),
        "patches": patches,
        **result,
    }
    with open(run_dir / "import_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=str)
    print(f"done: {result['usd_path']}  z_offset {result['z_offset_m']:.6f} m", flush=True)
    return 0


if __name__ == "__main__":
    try:
        status = main()
    except BaseException:
        import traceback

        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)  # the status is set here: under Kit an uncaught exception would otherwise exit 0
