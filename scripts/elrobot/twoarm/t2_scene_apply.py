# SPDX-License-Identifier: Apache-2.0
"""The T2 kitchen scene applied to the OmniGibson environment (EPISODE_T2_SCENE_APPLY.md, sections 1–9).

The copy's scene blocks are calls into this module, one call per block (the checker allows at most 15 code lines in such a block):
  make_env          the asset guard (the data root and the kept objects' identity, before anything is built), the edited kitchen scene JSON
                    and the two ElRobots;
  place_robots     the robots on the plan's bases, then the start guards that need the scene (the scene's objects are the plan's, the background
                    is in the scene and visual-only, each base is where the plan says);
  scene_objects    the cart and the two pedestal boxes (collision on), before the first physics step;
  place_boxes      the boxes on the plan's centres, after the first physics step.

The arithmetic is in t2_kitchen and t2_scene_calls (CPU-tested). This module is the thin layer over the OmniGibson calls: its first run is the
G1 check (EPISODE_T2_SCENE_APPLY.md, section 9). Every value comes from the plan or the scene JSON; nothing is typed here.
"""

import copy
import math

import numpy as np

import t2_asset_guard as G
import t2_kitchen as K
import t2_run_readings as R
import t2_scene_calls as SC

BACKGROUND = SC.BACKGROUND  # the kitchen's visual-only background object


def edited_scene(layout):
    """The kitchen scene's JSON with the three removals and the board's levelled pose (the call list's JSON edits), absolute USD paths, every
    object at rest (zero velocities), and the plan it came from.

    Returns:
        (scene dict, plan dict). The scene file on disk is not changed.
    """
    from simfoundry.utils.scene_utils import load_json_with_absolute_usd_paths
    plan = K.kitchen_plan(layout)
    shape = SC.load_board_shape()
    scene = load_json_with_absolute_usd_paths(str(K.SCENE_FILE))
    calls = SC.scene_calls(plan, scene, shape)
    return apply_json_calls(scene, calls), plan


def apply_json_calls(scene, calls):
    """The JSON edits of a call list, on a copy: the removals, the board's pose, and zero velocities for every object left (a state saved while
    the simulator was paused carries live velocities; AGENTS.md rule 3)."""
    out = copy.deepcopy(scene)
    init = out["objects_info"]["init_info"]
    reg = out["state"]["registry"]["object_registry"]
    for c in calls:
        if c["op"] == "remove":
            init.pop(c["name"], None)
            reg.pop(c["name"], None)
        elif c["op"] == "json_fixed_base":
            init[c["name"]]["args"]["fixed_base"] = True  # in memory: the scene file and every USD stay as they are
        elif c["op"] == "json_board_pose":
            reg[c["name"]]["root_link"] = {"pos": list(c["pos"]), "ori": list(c["ori"]),
                                           "lin_vel": [0.0, 0.0, 0.0], "ang_vel": [0.0, 0.0, 0.0]}
    for obj in reg.values():
        rl = obj.get("root_link")
        if isinstance(rl, dict):
            rl["lin_vel"], rl["ang_vel"] = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        if isinstance(obj.get("joint_vel"), list):
            obj["joint_vel"] = [0.0] * len(obj["joint_vel"])
    return out


def make_env(og, cams_cfg, usd3, layout):
    """The environment: the asset guard first (it sets the data root, then checks the kept objects and the ElRobot pins; a failure stops the run
    before anything is built), then the edited kitchen scene and the two ElRobots (the bases are placed afterwards, by place_robots)."""
    G.guard()
    scene, _plan = edited_scene(layout)
    return og.Environment(configs={
        "env": {"external_sensors": cams_cfg},
        "scene": {"type": "Scene", "scene_file": scene, "use_floor_plane": False, "include_robots": False},  # the two ElRobots come from the robot entries only
        "robots": [
            {"type": "ElRobot", "name": "right_arm", "usd_path": usd3, "obs_modalities": ["proprio"],
             "action_type": "continuous", "action_normalize": False, "self_collisions": True},
            {"type": "ElRobot", "name": "left_arm", "usd_path": usd3, "obs_modalities": ["proprio"],
             "action_type": "continuous", "action_normalize": False, "self_collisions": True}]})


ROBOT_NAMES = ("right_arm", "left_arm")  # the two ElRobots of make_env: they are in the scene when the guard runs, and are not the scene's objects


def scene_names_guard(names, kept, removed, robot_names=ROBOT_NAMES):
    """The scene's objects, by name, are exactly the plan's kept list (the two robots left out): an extra object, a missing one, or a removed
    one still in the scene each fails, with the names.

    Returns:
        (True, "") when the names are the kept list; (False, reason) otherwise.
    """
    got = {str(n) for n in names} - set(robot_names)
    want = set(kept)
    extra = sorted(got - want)
    missing = sorted(want - got)
    still = sorted(got & set(removed))
    if not (extra or missing or still):
        return True, ""
    parts = []
    if extra:
        parts.append(f"not in the plan's kept list: {extra}")
    if missing:
        parts.append(f"missing from the scene: {missing}")
    if still:
        parts.append(f"removed objects still in the scene: {still}")
    return False, "the scene's objects are not the plan's kept list (" + "; ".join(parts) + ")"


def place_robots(scene, right, left, layout):
    """The two ElRobots on the plan's bases (identity turn, zero velocities), then the start guards that need the scene: the scene's objects are
    the plan's kept list, the background is in the scene and visual-only, and each base is where the plan says (0.1 mm; check_robot_bases raises).

    Returns:
        {"background_collider": the reading or None, "errors": the absorbed readings' errors, "base_offsets": check_robot_bases' per side
        {pos_error_m, quat_error} of the live bases (the G1 record's base items)}. The background's collider is read here, once, after the scene is
        built; a reading that raises is absorbed (its key is left out, its item INCONCLUSIVE), while the guards stop the run.
    """
    import omnigibson as og
    import torch as th
    from pxr import UsdPhysics
    plan = K.kitchen_plan(layout)
    ident = th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float)
    for side, robot in (("right", right), ("left", left)):
        robot.set_position_orientation(position=th.tensor(plan["robots"][side]["base_kitchen"], dtype=th.float), orientation=ident)
    ok, reason = scene_names_guard([str(o.name) for o in scene.objects], plan["kept"], G.RUNNER_REMOVES)
    R.guard(ok, reason)
    background = scene.object_registry("name", BACKGROUND)
    R.background_guard(background is not None and bool(background.visual_only))
    errors = {}
    collider = R.read_guarded(errors, "background_collider", lambda: R.background_collider_of(
        og.sim.stage, background, lambda p: p.HasAPI(UsdPhysics.CollisionAPI)))
    live = {}
    for side, robot in (("right", right), ("left", left)):
        p, q = robot.get_position_orientation()  # the robot object's pose: the setter's pair (T1 episode_tofu.py 755-756 set it, 824 reads an object's)
        live[side] = (np.asarray([float(v) for v in p]), np.asarray([float(v) for v in q]))
    offsets = K.check_robot_bases(live, plan)
    return {"background_collider": collider, "errors": errors, "base_offsets": offsets}


def scene_objects(layout):
    """The cart and the two pedestals of the plan, as fixed boxes with collision on (added to the scene before the first step; placed by
    place_boxes)."""
    from omnigibson.objects.primitive_object import PrimitiveObject
    plan = K.kitchen_plan(layout)
    return [PrimitiveObject(name=b["name"], primitive_type="Cube", scale=[float(v) for v in b["size_m"]], fixed_base=True)
            for b in plan["boxes"]]


def board_object(scene):
    """The cutting board: the kitchen scene's own object (K.BOARD, iter_1), placed by the scene JSON; the ports read its pose."""
    return scene.object_registry("name", K.BOARD)


def place_boxes(boxes, layout):
    """The boxes on the plan's centres (identity turn), after the first physics step."""
    import torch as th
    plan = K.kitchen_plan(layout)
    by_name = {b["name"]: b for b in plan["boxes"]}
    ident = th.tensor([0.0, 0.0, 0.0, 1.0], dtype=th.float)
    for o in boxes:
        centre = by_name[str(o.name)]["centre_m"]
        o.set_position_orientation(position=th.tensor(centre, dtype=th.float), orientation=ident)


POS_TOL_MM = 1.0  # a kept prop's position at a check, mm (the tolerance is set by hand; the checks are pure functions)
ANG_TOL_DEG = 0.1  # and its turn, degrees


def fixed_bodies(layout):
    """The kept props that the run fixes in the simulator (the json_fixed_base calls): each name with the plan's pose (position and XYZW
    quaternion). The list is the planned pose each check compares the live prop against, and what the run records. CPU only: the scene file is
    read, not changed."""
    from simfoundry.utils.scene_utils import load_json_with_absolute_usd_paths
    plan = K.kitchen_plan(layout)
    shape = SC.load_board_shape()
    scene = load_json_with_absolute_usd_paths(str(K.SCENE_FILE))
    return [{"name": c["name"], "pos": c["pos"], "ori": c["ori"]} for c in SC.scene_calls(plan, scene, shape) if c["op"] == "json_fixed_base"]


def props_fixed_gate(scene_doc, kept, background=BACKGROUND, raw_doc=None):
    """The problems with the flags of an edited scene dict: every kept prop is fixed; the background keeps the flags the scene file gives it
    (its fixed flag as in raw_doc, when given, and visual-only). Returns a list of strings; an empty list passes. Pure: nothing is changed."""
    init = scene_doc["objects_info"]["init_info"]
    raw_init = raw_doc["objects_info"]["init_info"] if raw_doc is not None else None
    problems = []
    for name in kept:
        args = init.get(name, {}).get("args", {})
        if name == background:
            if raw_init is not None and args.get("fixed_base") != raw_init.get(name, {}).get("args", {}).get("fixed_base"):
                problems.append(f"{name}: the background's fixed flag was changed (fixed_base={args.get('fixed_base')!r})")
            if args.get("visual_only") is not True:
                problems.append(f"{name}: the background is not visual-only")
        elif args.get("fixed_base") is not True:
            problems.append(f"{name}: a kept prop is not fixed (fixed_base={args.get('fixed_base')!r})")
    return problems


def pose_error(planned_pos, planned_ori, live_pos, live_ori):
    """The position error (mm) and the turn (degrees) of a live pose against a planned one. Quaternions are XYZW; q and -q are the same turn.
    Pure."""
    dist_mm = float(np.linalg.norm(np.asarray(live_pos, dtype=float) - np.asarray(planned_pos, dtype=float))) * 1e3
    qa = np.asarray(planned_ori, dtype=float)
    qb = np.asarray(live_ori, dtype=float)
    qa, qb = qa / np.linalg.norm(qa), qb / np.linalg.norm(qb)
    dot = min(1.0, abs(float(np.dot(qa, qb))))
    return dist_mm, math.degrees(2.0 * math.acos(dot))


def check_kept_poses(scene, planned, label):
    """A live pose check: every planned prop stands at its planned pose now (within POS_TOL_MM and ANG_TOL_DEG). A prop that does not, or is
    missing, refuses the run with its name and its errors. Returns the record: {"label", "tolerance", "objects": {name: {dist_mm, angle_deg,
    ok}}, "ok"}.

    This is NOT the check that the props are fixed: the scene JSON stores every prop asleep at rest, so a prop that is not fixed and has not
    moved yet passes it. The fixed-flag check is props_fixed_gate, on the edited scene dict (CPU)."""
    objects, problems = {}, []
    for item in planned:
        name = item["name"]
        obj = scene.object_registry("name", name)
        if obj is None:
            objects[name] = {"dist_mm": None, "angle_deg": None, "ok": False}
            problems.append(f"{name}: not in the scene")
            continue
        p, q = obj.get_position_orientation()
        dist, ang = pose_error(item["pos"], item["ori"], [float(v) for v in p], [float(v) for v in q])
        ok = bool(dist <= POS_TOL_MM and ang <= ANG_TOL_DEG)
        objects[name] = {"dist_mm": dist, "angle_deg": ang, "ok": ok}
        if not ok:
            problems.append(f"{name}: {dist:.2f} mm and {ang:.3f} deg from the plan")
    record = {"label": label, "tolerance": {"pos_mm": POS_TOL_MM, "angle_deg": ANG_TOL_DEG}, "objects": objects, "ok": not problems}
    if problems:
        raise SystemExit(f"refused: kept props are not at their planned poses ({label}): " + "; ".join(problems))
    return record
