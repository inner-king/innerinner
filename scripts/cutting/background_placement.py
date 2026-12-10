# SPDX-License-Identifier: Apache-2.0
"""The generator's side of a replaced background's placement file (bg_placement/write_placement.py writes it): the checks made
before Isaac Sim starts, the edit of the scene dict, and what setup.json records.

The generator does not compute the place again. It refuses a file that was not made from the inputs of this run: the background's
name, the robot base JSON, the top camera, the scene JSON and the USD with the layers it composes (each by sha256), and a schema it
does not know. The USD files are only read; the scene dict is what changes.

Pure json, hashlib and numpy.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "bg_placement/v1"
MESH_NAME = "mesh_background_0"
REQUIRED = ("schema", "background_id", "trial", "psi_deg", "c_star_xy", "c_g_xy", "h_m", "dz_m", "z_offset_m", "R_new", "t_new",
            "pos", "ori_xyzw", "conditions", "inputs", "tool")
POSE_TOL = 1e-9  # pos and ori_xyzw name the same pose as t_new and R_new
TOP_TOL_M = 0.001  # the placed top, h + dz, within this of z 0 [hand]


class PlacementError(Exception):
    """The placement file is not usable for this run."""


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rotation(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load(path):
    """The placement document and the sha256 of the bytes read; the schema, the required keys and the pose are checked."""
    try:
        raw = Path(path).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise PlacementError(f"cannot read the placement file {path}: {err}") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise PlacementError(f"{path}: the schema is not {SCHEMA!r}")
    missing = [k for k in REQUIRED if k not in doc]
    if missing:
        raise PlacementError(f"{path}: missing keys {missing}")
    if not isinstance(doc["trial"], bool):
        raise PlacementError(f"{path}: trial is not a bool")
    pos, ori = np.asarray(doc["pos"], float), np.asarray(doc["ori_xyzw"], float)
    if pos.shape != (3,) or ori.shape != (4,) or not np.isfinite(np.r_[pos, ori]).all() or abs(np.linalg.norm(ori) - 1) > 1e-9:
        raise PlacementError(f"{path}: pos / ori_xyzw is not a pose")
    if (np.abs(pos - np.asarray(doc["t_new"], float)).max() > POSE_TOL
            or np.abs(_rotation(ori) - np.asarray(doc["R_new"], float)).max() > POSE_TOL):
        raise PlacementError(f"{path}: pos / ori_xyzw (xyzw) is not the pose R_new / t_new")
    if not abs(float(doc["h_m"]) + float(doc["dz_m"])) <= TOP_TOL_M:
        raise PlacementError(f"{path}: the placed top h + dz is not 0 within 1 mm")
    return doc, hashlib.sha256(raw).hexdigest()


def check(doc, background_id, robot_base_json, top_camera, scene_json):
    """The refusal checks against this run's inputs. Returns the record of the checks; raises PlacementError at the first miss."""
    passed = {"schema": SCHEMA}
    if doc["background_id"] != background_id:
        raise PlacementError(f"the placement is for {doc['background_id']!r}, the run's --background is {background_id!r}")
    passed["background_id"] = background_id
    inputs = doc["inputs"]
    named = [("robot_base_json", inputs.get("robot_base_json"), robot_base_json),
             ("top_camera_json", inputs.get("top_camera_json"), top_camera),
             ("scene_json", inputs.get("scene_json"), scene_json)]
    usd = inputs.get("usd")
    layers = inputs.get("usd_layers")
    if not usd or layers is None:
        raise PlacementError("the placement names no USD or no list of its layers")
    named += [("usd", usd, usd["path"])] + [(f"usd_layer {i}", e, e["path"]) for i, e in enumerate(layers)]
    for name, entry, path in named:
        if not entry or "sha256" not in entry:
            raise PlacementError(f"the placement records no sha256 of {name}")
        try:
            now = _sha256(path)
        except OSError as err:
            raise PlacementError(f"cannot read {name} {path}: {err}") from None
        if now != entry["sha256"]:
            raise PlacementError(f"{name}: {path} has sha256 {now[:12]}..., the placement was made from {entry['sha256'][:12]}...")
        passed[name] = now
    return passed


def usd_files(doc):
    """(role, path) of the USD and its layers, for the run's background record."""
    return [("background_usd", doc["inputs"]["usd"]["path"])] + [("background_usd_layer", e["path"])
                                                                 for e in doc["inputs"]["usd_layers"]]


def record(doc, path, sha256, checks):
    """setup.json's background.placement, which apply_to_scene reads."""
    return {"path": str(path), "sha256": sha256, "trial": doc["trial"], "checks": checks, "c_star_xy": doc["c_star_xy"],
            "dz_m": doc["dz_m"], "usd_path": doc["inputs"]["usd"]["path"], "pos": doc["pos"], "ori_xyzw": doc["ori_xyzw"]}


def apply_to_scene(scene, placement, removed):
    """Puts the placed background into the scene dict and takes the removed objects out of it. The scene is changed in place.

    mesh_background_0: the placement's USD, its md5 as expected_file_hash (OmniGibson's USDObject.check_hash hashes the .usd
    file's bytes with md5), the placement's pose, zero velocities; it stays visual only. The pose is the file's alone: no
    z offset is added to it. ``placement`` is record()'s. ``removed`` is backgrounds.removed_objects' list: each name leaves init_info and the object registry.

    Returns the record of the change.
    """
    init_info = scene["objects_info"]["init_info"]
    registry = scene["state"]["registry"]["object_registry"]
    if MESH_NAME not in init_info or MESH_NAME not in registry:
        raise PlacementError(f"the scene has no {MESH_NAME}")
    args = init_info[MESH_NAME]["args"]
    if args.get("visual_only") is not True:
        raise PlacementError(f"{MESH_NAME} is not visual_only: a replaced background is not collision geometry")
    names = [r["name"] for r in removed]
    absent = [n for n in names if n not in init_info or n not in registry]
    if absent or MESH_NAME in names:
        raise PlacementError(f"the objects to take out are not in the scene, or name the background: {absent or names}")
    usd = placement["usd_path"]
    before = {"usd_path": args.get("usd_path"), "expected_file_hash": args.get("expected_file_hash")}
    args["usd_path"] = usd
    args["expected_file_hash"] = _md5(usd)
    root = registry[MESH_NAME]["root_link"]
    root["pos"] = [float(v) for v in placement["pos"]]
    root["ori"] = [float(v) for v in placement["ori_xyzw"]]
    root["lin_vel"] = [0.0, 0.0, 0.0]
    root["ang_vel"] = [0.0, 0.0, 0.0]
    for n in names:
        del init_info[n]
        del registry[n]
    return {"object": MESH_NAME, "before": before, "usd_path": usd, "expected_file_hash": args["expected_file_hash"],
            "expected_file_hash_kind": "md5 of the .usd file's bytes", "pos": root["pos"], "ori_xyzw": root["ori"],
            "removed": names}
