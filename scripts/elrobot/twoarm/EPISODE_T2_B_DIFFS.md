# T2 copy check: the changed blocks (B) against T1

Counts (after the M rule): C 31, B 41, M 19, I 1, D 25; copy blocks C + B = 72 (cap 60).

Failures: 18.
- the copy does not parse: line 1417: unexpected indent
- 'right kp target': a block boundary cuts a statement (end): the statement at line 1405 starts inside the block and runs to line 1407, past its last line 1405
- 'left kp target': a block boundary cuts a statement (end): the statement at line 1410 starts inside the block and runs to line 1412, past its last line 1410
- 'settle kp': a block boundary cuts a statement (end): the statement at line 1519 starts inside the block and runs to line 1521, past its last line 1519
- 'wrist json left': a block boundary cuts a statement (end): the block ending at line 2320 is inside the statement from line 2265, not at an element boundary
- 'wrist json right': a block boundary cuts a statement (end): the block ending at line 2329 is inside the statement from line 2265, not at an element boundary
- 56 'press steps init' (B): missing from the copy
- 70 'press keys' (B): missing from the copy
- 71 'knife tick init' (B): missing from the copy
- 76 'knife tick reset' (B): missing from the copy
- 77 'press tick reset' (B): missing from the copy
- 82 'knife tick record' (B): missing from the copy
- 83 'press tick' (B): missing from the copy
- 87 'knife and board records' (B): missing from the copy
- 91 'episode record' (B): missing from the copy
- 111 'R3b record' (B): missing from the copy
- 112 'press record' (B): missing from the copy
- the copy has 72 C + B blocks; the cap is 60

## cut face picture

```diff
--- T1
+++ T2
@@ -1,80 +1,4 @@
-    # the cut face as a check picture (the code lead's GO 11): a picture for a person to check the cut, not data, so it is not in the npz. Read after
-    # the run, with no physics step: the two pieces at their final poses; the environment that can stand in the view (the board, the table and the
-    # pedestals as their world boxes, the knife and the arms' visible shells at the last physics step as boxes of their placed points); the camera
-    # and the hidden piece chosen together (cut_view.choose_pair: no piece hidden, or one, whichever reads the cut face best above the board); the
-    # hidden piece is hidden in the render only, and the front camera (whose per-tick images were read during the run) takes CUT_FACE_RENDERS
-    # renders of that pose, the last read saved. A failure leaves the record null, named as cut_face_view. An expected absence (no cut, or two or more
-    # cuts) is {"file": null, "reason": ...} and writes no picture: the batch does not stop on it, since it is not a record error.
-    def cut_face_block():
-        import cut_view  # noqa: E402  (the picture's camera, pure; coder 2, 2026-11-14)
-        from PIL import Image
-        CUT_FACE_RENDERS = 20  # renders of the chosen pose before the read: the new pose shows from the fifth render on (the camera's latency)
-        absent = cut_view.picture_absence(cut_rule.cut_log)  # an expected absence (no cut, or two or more cuts) is a reason in the record, not an error
-        if absent is not None:
-            return {"file": None, "reason": absent}
-        cut0 = next(r for r in cut_rule.cut_log if "refused" not in r)  # the one accepted cut: picture_absence made sure there is exactly one
-        last = geom_steps[-1]["tofu"] if geom_steps else None
-        if not last or "mats" not in last or last.get("cut_count") != 1:  # one cut was made, so its last physics step must carry it
-            raise ValueError("the pieces' poses at the last physics step were not read for the one cut")
-        if gap_poses is None:
-            raise ValueError("the arms' link poses were not recorded (link_poses)")
-        size = (tofu_size_x, tofu_size_y, tofu_size_z)
-        geo = cut_view.cut_face_samples(cut0, size, last["mats"])
-        piece_objs = {str(n): scene.object_registry("name", str(n)) for n in geo["labels"]}
-        if any(o is None for o in piece_objs.values()):
-            raise ValueError("a cut piece is not in the scene at the end")
-        env_points, env_labels, env_top_z = [], [], None
-        for label, obj in (("board", board), ("table", table), ("pedestal_right", ped_r), ("pedestal_left", ped_l)):
-            lo, hi = (np.asarray(v, dtype=float) for v in obj.aabb)
-            env_points.append(cut_view.box_points(lo, hi))
-            env_labels.append(label)
-            if label == "board":
-                env_top_z = float(hi[2])
-        shells = ExactClearance(Path(__file__).resolve().parent / "collider_hulls.npz", T_G_knife=T_G_KNIFE, shape="stl")
-        for side in ("left", "right"):
-            poses = gap_poses[side][-1]
-            for lname, part in shells.links.items():
-                if lname in poses:
-                    lo, hi = cut_view.aabb_of(cut_view.placed_points(part.points, poses[lname]))
-                    env_points.append(cut_view.box_points(lo, hi))
-                    env_labels.append(f"{side} arm {lname}")
-        knife_T = geom_steps[-1]["knife_mat"]
-        if knife_T is not None:
-            for kname, part in shells.knife.items():
-                lo, hi = cut_view.aabb_of(cut_view.placed_points(part.points, knife_T))
-                env_points.append(cut_view.box_points(lo, hi))
-                env_labels.append(kname)
-        pair = cut_view.choose_pair(geo["hull_points"], geo["cap_samples"], geo["cap_normals"], geo["labels"], env_points, env_labels,
-                                    env_top_z=env_top_z)
-        view, hidden = pair["view"], pair["hidden_piece"]
-        cam = cams["front"]
-        cam.set_position_orientation(position=th.tensor(view["eye_m"], dtype=th.float), orientation=th.tensor(view["quat_xyzw"], dtype=th.float))
-        hidden_obj = None if hidden is None else piece_objs[hidden]
-        if hidden_obj is not None:
-            hidden_obj.visible = False  # the render only: no physics step, and a visibility flag does not change any collider
-        try:
-            for _ in range(CUT_FACE_RENDERS):
-                og.sim.render()  # a render with no physics step, as capture() does; get_obs renders nothing, it reads the annotators' last frame
-            obs = cam.get_obs()  # the one read after the last render: the new pose and the hidden piece show from the fifth render on
-        finally:
-            if hidden_obj is not None:
-                hidden_obj.visible = True
-        rgb = np.asarray(obs[0]["rgb"] if isinstance(obs, tuple) else obs["rgb"])[..., :3].astype(np.uint8)
-        Image.fromarray(rgb).save(OUT / "cut_face.png")
-        return {"file": "cut_face.png", "renders": CUT_FACE_RENDERS, "hidden_piece": hidden, "chosen_scenario": pair["chosen"],
-                "hidden_piece_note": ("the hidden piece is hidden in the render only: its USD visibility is off for the renders, so no collider or "
-                                      "physics step changes; the picture shows the other cut face" if hidden is not None
-                                      else "no piece is hidden: the picture shows both cut faces"),
-                "eye_m": view["eye_m"], "target_m": view["target_m"], "camera_orientation_xyzw": view["quat_xyzw"],
-                "visible_fraction": view["visible_fraction"], "visible_fraction_any_angle": view["visible_fraction_any_angle"],
-                "mean_cos_of_visible": view["mean_cos_of_visible"], "grazing_only": view["grazing_only"],
-                "readable_cos_min": view["readable_cos_min"], "blocked_samples_by_occluder": view["blocked_samples_by_occluder"],
-                "unhidden_best": {"visible_fraction": pair["unhidden"]["visible_fraction"], "mean_cos_of_visible": pair["unhidden"]["mean_cos_of_visible"]},
-                "scenarios": {name: {"visible_fraction": s["visible_fraction"], "mean_cos_of_visible": s["mean_cos_of_visible"], "eye_m": s["eye_m"]}
-                              for name, s in pair["scenarios"].items()},
-                "samples": view["samples"], "candidates": view["candidates"], "ring": view["ring"], "board_top_z_m": env_top_z,
-                "occluders": len(env_labels) + 2, "camera": "the front camera, moved after the run; its per-tick images were read before",
-                "resolution": [int(rgb.shape[1]), int(rgb.shape[0])], "cut_rgb": [float(v) for v in CUT_RGB], "physics_steps": 0,
-                "piece_poses": "the last physics step's, moved to the cut moment's frame by each piece's rigid motion"}
-
-    cut_face_out = tofu_record.guarded_record(record_errors, "cut_face_view", cut_face_block, default=None)
+    # the cut face picture (T2): the cut face of the MPM food is drawn from the particle log (t2_particles), which is not wired yet; the record
+    # is null and the reason goes into record_errors. No picture is written by this copy.
+    cut_face_out = None
+    record_errors["cut_face_view"] = {"first_error": "not in T2 yet: the cut-face picture of the MPM food is not written", "count": 0}
```

## bolster path record

```diff
--- T1
+++ T2
@@ -1,47 +1,4 @@
-    # the bolster path (the code lead's (c), records row 8), read after the run: the tofu's bodies against the layout's bolster and handle boxes in
-    # the knife frame at every R3b and R4 tick. Actual: the knife's pose and the tofu's bodies at the tick's first physics step (the box before the
-    # cut, the pieces after). Planned: the top variant's planned rows of the same two phases, the knife on the planned arm, the box as planned (uncut).
-    # The pairs are the k-th actual tick and the k-th planned row of those phases. The planned clearance is taken at the pair of the actual first
-    # touch, or of the least planned distance when nothing touches on R3b and R4. Recorded, not judged; a failure leaves the record null.
-    def bolster_path_block():
-        boxes = {"bolster": lay["knife"]["bolster_box_knife_m"], "handle": lay["knife"]["handle_box_knife_m"]}
-        face_x = tofu_layout.bolster_face_knife_x_m(lay)
-        size = (tofu_size_x, tofu_size_y, tofu_size_z)
-        cut0 = next((r for r in cut_rule.cut_log if "refused" not in r), None)
-        bodies_steps = tofu_record.visual_bodies_by_step([g["tofu"] for g in geom_steps], cut0, size)
-        path_ticks = [t for t in range(len(rec["phase"]))
-                      if phase_name_of_code.get(rec["phase"][t]) in ("R3b", "R4") and t * steps_per_tick < len(geom_steps)]
-        top = press_plan["variants"]["top"]
-        plan_rows = [r for r, nm in enumerate(top["names"]) if nm in ("R3b", "R4")]
-        n = min(len(path_ticks), len(plan_rows))
-        ticks = path_ticks[:n]
-        phases = [phase_name_of_code[rec["phase"][t]] for t in ticks]
-        a_mats = [geom_steps[t * steps_per_tick]["knife_mat"] for t in ticks]
-        a_bodies = [bodies_steps[t * steps_per_tick] for t in ticks]
-        p_mats = [plan_gap.arm_poses_and_knife(kin_robot, np.asarray(top["rows"][r], dtype=float), T_G_KNIFE)[2] for r in plan_rows[:n]]
-        box_p = tofu_record.box_points_world(mat(np.asarray(tofu_centre, dtype=float), np.asarray(tofu_quat, dtype=float)), size)
-        p_bodies = [[("tofu box (planned)", box_p)] for _ in range(n)]
-        a_series = tofu_record.bolster_path_series(a_mats, a_bodies, boxes)
-        p_series = tofu_record.bolster_path_series(p_mats, p_bodies, boxes)
-        touch_tick = None if knife_out is None else knife_out[1]["first_touch_tick"]
-        if touch_tick is not None and touch_tick in ticks:
-            k_clear, clear_basis = ticks.index(touch_tick), "the planned knife of the pair of the actual first touch"
-        else:
-            measured = [(v[0], k) for k, v in enumerate(p_series) if v is not None]
-            k_clear = min(measured)[1] if measured else None
-            clear_basis = "the planned knife of the least planned distance (no touch on R3b and R4)"
-        planned_clearance = None if k_clear is None else tofu_record.bolster_clearance_at(box_p, p_mats[k_clear], face_x)
-        edge = cut_rule.edge_fields(knife)["edge_axis"]  # the blade's declared edge in the link frame (the rule's cuts run along it)
-        axis = None
-        if edge is not None and a_mats and a_mats[0] is not None:
-            v = np.asarray(a_mats[0], dtype=float)[:3, :3] @ np.asarray(edge, dtype=float)
-            axis = v / np.linalg.norm(v)
-        return {"pairs": n, "boxes": "layout knife.bolster_box_knife_m and knife.handle_box_knife_m, in the knife frame",
-                "actual": tofu_record.bolster_path_record(a_series, ticks, phases),
-                "planned": tofu_record.bolster_path_record(p_series, ticks, phases),
-                "planned_clearance_mm": planned_clearance,
-                "planned_clearance_basis": None if k_clear is None else clear_basis,
-                "actual_clearance_mm": None if knife_out is None else knife_out[1]["clearance_mm"],
-                "blade_axis_deviation": None if axis is None else tofu_record.blade_axis_record(p_mats, a_mats, axis, ticks, phases)}
-
-    bolster_path_out = tofu_record.guarded_record(record_errors, "bolster_path", bolster_path_block, default=None)
+    # the bolster path (T2): the knife's bolster and handle against the food's particles (t2_particles) is not wired yet; the record is null
+    # and the reason goes into record_errors. The planned side is not computed either.
+    bolster_path_out = None
+    record_errors["bolster_path"] = {"first_error": "not in T2 yet: the particle-based bolster path is not written", "count": 0}
```

## camera guard

```diff
--- T1
+++ T2
@@ -23,5 +23,5 @@
             guard_results.append(guard_result)
             if not guard_result["check"]["ok"] and not CAMERA_GUARD_ONLY:
-                refuse_seed("camera_clearance", camera_guard_arms.refusal_detail(guard_result), episode_draws)
+                raise SystemExit("refused: camera clearance: " + str(camera_guard_arms.refusal_detail(guard_result)))  # T2: no seed to refuse; the run stops
     except Exception as guard_exc:  # noqa: BLE001 - a guard that raises stops the run (B5 item 6); a guard-only run records the text first
         guard_error = f"{type(guard_exc).__name__}: {guard_exc}"
```

## actual gap record

```diff
--- T1
+++ T2
@@ -1,9 +1,6 @@
-    # the actual two-arm gap, the step motion, and the pieces of the last cut, computed after the run (the code lead's requests, 2026-11-14). The
-    # distance is exact (ExactClearance on the union hulls, the knife on its mount) and nothing here touches the physics. Each record has its own
-    # guard: a failure leaves that record null and names it in record_errors (guarded_record). The link poses are the one shared step.
-
+    # the actual two-arm gap, the step motion, computed after the run from the link poses of both arms (T2: the same measures as T1; the
+    # pieces of the last cut are the MPM food's and come from the particle log, not wired yet). A failure leaves that record null.
     def link_poses_by_step():
-        """The exact-distance object, each arm's link poses at each physics step (from the joints and the measured gripper angles), the tick of
-        each step, and the hulls file's sha256. A step count that does not match the ticks is refused: the step-to-tick map would be wrong."""
+        """The exact-distance object, each arm's link poses at each physics step (T2: the step count must match the ticks)."""
         import arm_poses  # the link poses of one arm from its joints and gripper angle (C11)
         from arm_ik import BASE_WORLD_M  # the arms' base frames: translations only (knife_frame_nograv.json)
@@ -31,16 +28,6 @@
         return tofu_record.step_motion_record(motion, poses["ticks"])

-    def pieces_of_last_cut():
-        """The pieces of the last cut (names and volumes), the pressing piece, and the piece the left hand grips: the jaws' box reports with a
-        positive impulse, counted over the run per piece."""
-        cut = next((r for r in reversed(cut_rule.cut_log) if "refused" not in r), None)
-        names = [str(n) for n in cut.get("pieces", [])] if cut else []
-        volumes = [float(v) for v in cut.get("piece_volumes_m3", [])] if cut else []
-        grip = tofu_record.grip_piece_record([g["reports"] for g in geom_steps], JAW_LINKS, names)
-        return {"names": names, "volumes_m3": volumes, "pressing_piece": tofu_record.pressing_piece(names, volumes),
-                "left_grip_piece": grip["left_grip_piece"], "left_grip_reports": grip["reports_by_piece"]}
-
     gap_poses = tofu_record.guarded_record(record_errors, "link_poses", link_poses_by_step, default=None)
     gap_out = None if gap_poses is None else tofu_record.guarded_record(record_errors, "actual_gap", lambda: actual_gap_of(gap_poses), default=None)
     motion_out = None if gap_poses is None else tofu_record.guarded_record(record_errors, "step_motion", lambda: step_motion_of(gap_poses), default=None)
-    pieces_out = tofu_record.guarded_record(record_errors, "pieces", pieces_of_last_cut, default=None)
+    pieces_out = None  # T2: the pieces of the MPM food come from the particle log (t2_particles); not wired yet
```

## visual penetration record

```diff
--- T1
+++ T2
@@ -1,38 +1,6 @@
-    # the visual penetration (the code lead's (b), design 5.24 and 5.25), read after the run: the arms' STL shells, the knife left out, against the
-    # tofu's bodies at every physics step from the press's first P2b tick to the end. The arms are the measured joints' forward kinematics, the
-    # actual gap's own poses. The planned minimum is the same measure on the top variant's planned steps from its P2b row, against the box as
-    # planned (uncut): recorded only, not judged. A failure leaves the record null and names it in record_errors.
-    def visual_block():
-        if gap_poses is None:
-            raise ValueError("the arms' link poses were not recorded (link_poses)")
-        visual = ExactClearance(Path(__file__).resolve().parent / "collider_hulls.npz", T_G_knife=T_G_KNIFE, shape="stl")
-        size = (tofu_size_x, tofu_size_y, tofu_size_z)
-        labels = [rec["press_stage"][t] or phase_name_of_code[rec["phase"][t]] for t in range(len(rec["phase"]))]
-        p2b = next((t for t, lab in enumerate(labels) if lab == "P2b"), None)  # the press's descent to the bound starts here (design 5.25)
-        window = [] if p2b is None else [s for s in range(len(geom_steps)) if s // steps_per_tick >= p2b]
-        window, window_ended_by, not_reached = tofu_record.visual_window_end([g["tofu"] for g in geom_steps], window, steps_per_tick)  # the end event (OUTCOME spec 2)
-        cut0 = next((r for r in cut_rule.cut_log if "refused" not in r), None)
-        bodies = tofu_record.visual_bodies_by_step([g["tofu"] for g in geom_steps], cut0, size)
-        gaps, parts, unmeasured, failed, first = tofu_record.visual_gap_by_step(visual, gap_poses["left"], gap_poses["right"], bodies, window)
-        planned_min, planned_failed = None, 0
-        top = press_plan["variants"]["top"]
-        steps_p = plan_gap.two_arm_steps(np.asarray(top["rows"], dtype=float))
-        r0 = next((r for r, nm in enumerate(top["names"]) if nm == "P2b"), None)
-        if r0 is not None:
-            wp = list(range(r0 * steps_per_tick, len(steps_p)))
-            box_p = tofu_record.box_points_world(mat(np.asarray(tofu_centre, dtype=float), np.asarray(tofu_quat, dtype=float)), size)  # the start pose
-            left_p, right_p, bodies_p = [None] * len(steps_p), [None] * len(steps_p), [None] * len(steps_p)
-            for s in wp:
-                PL, PR, _knife_p = plan_gap.arm_poses_and_knife(kin_robot, steps_p[s], T_G_KNIFE)
-                left_p[s], right_p[s], bodies_p[s] = PL, PR, [("tofu box (planned)", box_p)]
-            gp, _parts_p, _unm_p, planned_failed, _first_p = tofu_record.visual_gap_by_step(visual, left_p, right_p, bodies_p, wp)
-            finite = gp[np.isfinite(gp)]
-            planned_min = float(finite.min()) * 1000.0 if finite.size else None
-        rec_out, per_tick_mm, per_tick_link = tofu_record.visual_penetration_record(
-            gaps, parts, window, step_ticks, labels, unmeasured, failed, first, planned_min_mm=planned_min, planned_failed=planned_failed,
-            window_ended_by=window_ended_by, steps_not_reached=not_reached)
-        return rec_out, per_tick_mm, per_tick_link, visual.hulls_sha256
-
-    visual_out = tofu_record.guarded_record(record_errors, "visual_penetration", visual_block, default=None)
+    # the visual penetration (T2): it reads the arms' shells against the food's particles (t2_particles), which is not wired yet, so the record
+    # is null and the reason goes into record_errors; no PhysX tofu number is written as a T2 value.
+    visual_out = None
+    record_errors["visual_penetration"] = {"first_error": "not in T2 yet: the particle-based visual penetration is not written", "count": 0}
     if visual_out is not None:
         rec["visual_gap_mm"] = list(visual_out[1])  # the npz's per-tick visual_gap_mm
```

## episode draws json

```diff
--- T1
+++ T2
@@ -1,28 +1,5 @@
-    # C4: the seed's draws in every json, and what each one does in this copy
+    # C4: the T2 draws: the corner of the pinned plan and its pin; no seed draws. Each recorded fact is named here.
     meta["episode_draws"] = episode_draws
-    meta["randomisation_bands"] = randomisation_bands  # C4a: the bands the draws used, read from the layout (the json records what was used)
-    meta["draws_applied"] = {"slice_mm": "applied: the five right poses at this thickness, interpolated between the two outer slices of the layout's band and solved for the knife's motion (episode_poses, slice_interpolation)",
-                             "yaw_deg": "applied: the box turns about its centre, the knife turns with it, and the press pose turns with the box (C6)",
-                             "place_axis_mm": "applied: the box moves along the blade axis; the knife does not follow (C4d); the press pose moves with the box (C6)",
-                             "place_normal_mm": "applied: the box and the knife both move along the blade normal (C4d); the press pose moves with the box (C6)",
-                             "press_d_mm": "applied: the press point on the box, and the left press pose solved from it (press_poses.episode_press, C6)",
-                             "press_lateral_mm": "applied: the press point's u on the box, and the left press pose solved from it (C6)",
-                             "force_per_mm_n": "applied: the cutting threshold"}
-    meta["episode_poses"] = {"poses": {s: [float(v) for v in episode_poses[s]] for s in tofu_poses.STEPS}, "record": pose_record}
-    ends_mm = tofu_layout.interpolation_slices(nominal_by_slice, randomisation_bands["slice_t_mm"])  # the code lead's rule (2026-11-14)
-    meta["slice_interpolation"] = {"ends_mm": [float(ends_mm[0]), float(ends_mm[1])], "slice_mm": float(slice_mm),
-                                   "beta": float(pose_record[tofu_poses.STEPS[0]]["beta"]),
-                                   "layout_family_check": tofu_poses.layout_family_check(nominal_by_slice, ends_mm)}
-    meta["dart_stems"] = dart_stems  # C4c: the right arm's decided stem (the attempt, the refused draws and why, the largest change, the residuals)
-    gaps = press_plan["variants"]
-    meta["plan_gap"] = {"threshold_mm": float(dart_stream.THRESHOLD_MM),
-                        "hulls": {"file": clearance.hulls_file, "sha256": clearance.hulls_sha256, "shape": clearance.shape},
-                        "ok": all(bool(v["gap"]["ok"]) for v in gaps.values()),
-                        "variants": {name: {"ok": bool(v["gap"]["ok"]),
-                                            "min_gap_mm": (float(v["gap"]["min_gap_mm"]) if np.isfinite(v["gap"]["min_gap_mm"]) else None),
-                                            "steps": int(v["gap"]["steps"]), "steps_below_threshold": int(v["gap"]["steps_below_threshold"]),
-                                            "argmin": v["gap"]["argmin"], "first_bad": v["gap"]["first_bad"],
-                                            "step_motion": v["gap"]["step_motion"], "substep": v["gap"]["substep"],
-                                            "planned_rows": int(len(v["rows"])),
-                                            "held_left_q_rad": v["q_hold"], "seconds": round(float(v["gap_seconds"]), 3)}
-                                     for name, v in gaps.items()}}
+    meta["draws_applied"] = {"corner": "the pinned plan's corner: its rows are the plan, no draw"}
+    meta["episode_poses"] = {"poses": "the layout's right poses (t2_layout)"}
+    meta["plan_gap"] = t2_layout.two_arm_evidence()  # the two-arm check of the pinned plan (press legs included)
```

## knife contact log

```diff
--- T1
+++ T2
@@ -1,3 +1,3 @@
-    # the knife's contacts at the collider level (the code lead's (a2) review). The body-level contact list gives the knife as one body, which cannot
+    # the knife's contacts at the collider level (the code lead's (a2) review); in T2 with the board and the arms, the MPM food having no PhysX piece.
     # tell the blade from the bolster and the handle, so the PhysX contact report is read as the cutting rule's BladeContactMonitor reads it: a
     # pre-step event counts the physics step, and each contact keeps the step it came from. The subscriptions are dropped at the episode's end
```

## press plan and targets

```diff
--- T1
+++ T2
@@ -1,28 +1,7 @@
-    # the box as the simulator reads it after its first placement, before any physics step (C6): the press is planned on it
-    box_meas_1 = {"centre_m": [float(v) for v in cuc.get_position_orientation()[0]],
-                  "quat_xyzw": [float(v) for v in cuc.get_position_orientation()[1]]}
-    # the press's plan (C6 fix): the first episode's stiffnesses, or the measured stiffness of a later episode (PRESS_K_NMM, from the batch)
-    try:
-        press_k = float(PRESS_K_NMM) if PRESS_K_NMM else None
-        # the two-speed press (design 5.30 (A)): with the batch's stiffness, v2(K); without one, the first episode measures its own K, so the
-        # first episode's two-speed plan (v2_first_episode) is used
-        press_plan_obj = press_control.PressPlan.v2(press_k) if press_k is not None else press_control.PressPlan.v2_first_episode()
-    except ValueError as err:
-        raise SystemExit(f"refused: the press stiffness {PRESS_K_NMM!r} gives no press plan ({err})")
-    # the episode's planned timeline (tofu_plan.plan_episode) in the design's order: the draws, the right poses, the left press on the measured
-    # box, the stems, and the planned gap of both arms on both variants (the press's top and its deepest bound). A pose that does not solve, a
-    # stem that cannot be drawn, a plan that breaks the order rule, or a planned gap that fails refuses the seed before its folder is made.
-    clearance = ExactClearance(str(Path(__file__).resolve().parent / "collider_hulls.npz"), T_G_knife=T_G_KNIFE)
-    try:
-        press_plan = tofu_plan.plan_episode(kin_robot, lay, episode_draws, episode_poses, seed=SEED, sigma_m=SIGMA_MM * 1e-3,
-                                            tau_s=DART_TAU_S, clip_m=DART_CLIP_M, dt_s=DART_DT, T_knife=T_G_KNIFE,
-                                            clearance=clearance, box_meas=box_meas_1, plan=press_plan_obj, r3b_path=R3B_PATH)
-    except tofu_poses.PoseSolveError as err:
-        refuse_seed("pose_solve", {"message": str(err)}, episode_draws)
-    except dart_stream.DartInfeasible as err:
-        refuse_seed(err.reason, {"message": str(err)}, episode_draws)
-    except ValueError as err:  # the order rule and the phase counts (tofu_plan.check_order, check_retreat, assemble)
-        raise SystemExit(f"refused: {err}")
-    for name in ("top", "bound"):  # a planned gap that fails names its variant, phase, tick, step and bodies
-        if not press_plan["variants"][name]["gap"]["ok"]:
-            refuse_seed("plan_gap", dict(press_plan["variants"][name]["gap"]["first_bad"], variant=name), episode_draws)
+    # the press's plan (T2): the controller's Plan, and the plan_both rows of this corner (t2_layout.load_plan_rows), top and bound
+    press_plan_obj = press_control_mpm.Plan()
+    press_rows_top, press_names_top = t2_layout.load_plan_rows(CORNER, "top")
+    press_rows_bound, press_names_bound = t2_layout.load_plan_rows(CORNER, "bound")
+    press_plan = {"variants": {"top": {"rows": press_rows_top, "names": press_names_top},
+                               "bound": {"rows": press_rows_bound, "names": press_names_bound}}}
+    t2_layout.plan_order_check()  # the order rule on every corner of the pinned plan, before the episode starts
```

## piece and board pose init

```diff
--- T1
+++ T2
@@ -5,13 +5,3 @@
         pos, quat = obj.get_position_orientation()
         return np.concatenate([np.asarray(pos, dtype=float).reshape(3), np.asarray(quat, dtype=float).reshape(4)])
-
-    def piece_names_now():
-        """The pieces of the last cut, from the cut rule's live log; none before a cut."""
-        return [str(n) for n in next((r.get("pieces", []) for r in reversed(cut_rule.cut_log) if "refused" not in r), [])]
-
-    def piece_rows_now():
-        names = piece_names_now()
-        return tofu_record.piece_pose_rows({n: pose7(scene.object_registry("name", n)) for n in names}, names)
-
-    rec["piece_pose"] = []  # the two pieces of the last cut, per tick: position and quaternion (xyzw); NaN before the cut
-    rec["board_pose"] = []  # the board's pose, per tick: a fixed base, so the reading is the check that it did not move
+    rec["board_pose"] = []  # the board's pose, per tick: the board moved 80 mm, so the reading is the check that it did not move after the move
```

## tofu look

```diff
--- T1
+++ T2
@@ -1,11 +1,4 @@
-    # the box's look and its cut faces (the code lead, 2026-11-14): the cut faces take render.CUT_RGB through the rule's interior_color.
-    # rule.setting reads the cuttable's own cutting entry first, and the box's entry sets no interior_color, so this global setting is the
-    # one the cut faces get. The material record is taken after the configure, so it names the colour the rule uses.
-    from simfoundry.cutting import box_asset
+    # the food's look (T2): the MPM food is drawn as FoodPoints, one sphere per particle, in the cut-face colour of the render module
     from simfoundry.cutting.render import CUT_RGB
-
-    rule.configure(interior_color=tuple(float(v) for v in CUT_RGB))
-    TOFU_MATERIAL = {**box_asset.look_material(TOFU_LOOK), "interior_color": [float(v) for v in rule.SETTINGS.interior_color],
-                     "asset_sha256": hashlib.sha256(Path(TOFU_USD).read_bytes()).hexdigest(),
-                     "texture_sha256": (hashlib.sha256((Path(TOFU_USD).parent / box_asset.TOFU_TEXTURE_NAME).read_bytes()).hexdigest()
-                                        if TOFU_LOOK == "texture" else None)}
+    FOOD_CUT_RGB = [float(v) for v in CUT_RGB]
+    TOFU_MATERIAL = {"food": "mpm", "material": "FIRM_TOFU", "dx_m": t2_mpm_tofu.DX_M, "interior_color": FOOD_CUT_RGB}
```

## press camera point

```diff
--- T1
+++ T2
@@ -1,9 +1,4 @@
-    # the press (C6): the planned left press of this draw on the CPU kinematics (press_poses.episode_press). The front camera frames the
-    # press point on the top face; the left wrist camera looks from the press pose.
+    # the press (C6, T2): the layout's left press pose: the press point and the joints the layout pins (t2_layout), no CPU plan of its own
     kin_robot = elrobot_kin.Robot()
-    try:
-        press_planned = press_poses.episode_press(kin_robot, lay, episode_draws)
-    except tofu_poses.PoseSolveError as err:
-        refuse_seed("pose_solve", {"message": str(err)}, episode_draws)
-    p_press_cam = np.asarray(press_planned["pp"], dtype=float)
-    q_press_plan = np.asarray(press_planned["q"]["press"], dtype=float)
+    p_press_cam = np.asarray(lay["left_press"]["press_point_world_m"], dtype=float)
+    q_press_plan = np.asarray(lay["left_press"]["q_left_press"], dtype=float)
```

## phase and left path json

```diff
--- T1
+++ T2
@@ -1,6 +1,5 @@
         "phase_deviations": ["R0 (knife pick) skipped: the knife is fixed to the right Gripper_Base at runtime",
                              "the right arm's joint targets are the layout's poses, interpolated and solved for the knife's motion (tofu_poses)",
-                             "the left press is planned on the CPU kinematics and closed loop on the force (press_control); its tick count is the controller's (C6)",
+                             "the left press is the layout's pose, closed loop on the coupling's force (press_control_mpm); its tick count is the controller's",
                              "L5 lifts 6 cm straight up in 15 ticks (IK from the held press pose); the left jaws stay closed (C6 fix)"],
-        "left_path": {"descent_ik_residual_mm": press_plan["descent_residual_mm"], "descent_ik_residual_rad": press_plan["descent_residual_rad"],
-                      "press_poses": press_plan["press"]["record"]},
+        "left_path": {"press_plan": "plan_both corner"},
```

## wrist mount pin

```diff
--- T1
+++ T2
@@ -1,8 +1,8 @@
-    # the wrist mounts come from their pinned file after the layout pin check and before the simulator is made (B7): a file that is not the pinned
-    # one, or a missing file, refuses the episode before anything is built. The text does not open like a seed refusal (the smoke script and the
-    # batch driver read that opening as one); the driver reads this exit, with no record and no skipped row, as a crash and stops the batch.
+    # the wrist mounts come from their pinned file after the layout pin check and before the simulator is made (B7): a file that is not the
+    # pinned one, or a missing file, refuses the episode before anything is built. The T2 mount is the real 34 mm mount; the driver reads
+    # this exit as a crash and stops the batch.
     try:
         wrist_pinned = wm.load_pinned_fixed_mounts(WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256)
     except (OSError, ValueError) as err:
-        raise SystemExit(f"refused: the wrist mount file {WRIST_MOUNT_PATH} cannot be used ({err})")
-    wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned  # a guard-only override replaces the mounts in use; the pinned file is checked either way (B6)
+        raise SystemExit(f"refused: the T2 wrist mount file {WRIST_MOUNT_PATH} cannot be used ({err})")
+    wrist_in_use = WRIST_MOUNTS_FILE if WRIST_MOUNTS_FILE is not None else wrist_pinned  # a guard-only override replaces the mounts in use
```

## wrist mount record

```diff
--- T1
+++ T2
@@ -1,3 +1,3 @@
-    meta["wrist_mounts"] = {"source": wrist_in_use["path"], "sha256": wrist_in_use["sha256"], "pinned_sha256": WRIST_MOUNT_SHA256,
+    meta["wrist_mounts"] = {"source": "real 34 mm mount (sq34)", "path": wrist_in_use["path"],
                             "file_override": WRIST_MOUNTS_FILE is not None,
                             "left_T_G_cam": {"position_m": wrist_in_use["left"]["t_G_cam"].tolist(), "rotation_matrix": wrist_in_use["left"]["R_G_cam"].tolist()},
```

## press phases

```diff
--- T1
+++ T2
@@ -1,3 +1,5 @@
-PHASES = tofu_plan.PHASES  # S0, P1, P2a, the closed-loop PRESS (code 12: its tick count is the controller's), R1 to L5b (C6; R3b has its hold, C2)
-PRESS_TICKS_CAP_OVERRIDE = os.environ.get("PRESS_TICKS_CAP")  # a crash check may stop the press early on purpose (for example 5); unset: the controller's maximum plus two (C6, item 7)
-PRESS_K_NMM = os.environ.get("PRESS_K_NMM")  # the later episodes' measured stiffness (N/mm) from the batch; unset: the first episode's plan (C6 fix)
+# the T2 phases: the plan_both names; the press's ticks are the controller's (None), the R ticks are the plan's (the counts are the plan's)
+PHASES = ((0, "S0", 3), (1, "P1", 15), (2, "P2a", None), (3, "P2s", 3), (4, "P2b", None), (5, "P4", None), (6, "R1", 15), (7, "R2", 10),
+          (8, "R3", 3), (9, "R3b", 13), (10, "R4", 15), (11, "L5", 15))
+PRESS_TICKS_CAP_OVERRIDE = None  # T2: the controller's own tick caps (press_control_mpm.Plan); no override
+PRESS_K_NMM = None  # T2: the controller's own stiffness; the batch's measured value is not used
```

## knife declaration

```diff
--- T1
+++ T2
@@ -1,3 +1,3 @@
     from simfoundry.cutting import knife_asset  # the knife's cutting entry, which declares the blade's straight edge (coder 1's 6cfb6a2)
-    knife = USDObject(name="knife", usd_path=KNIFE_USD, fixed_base=False,
+    knife = USDObject(name="knife", usd_path=t2_asset_guard.ROBOT_PINS["knife_usd"][0], fixed_base=False,
                       cutting=dict(knife_asset.CUTTING_SPEC))  # a copy: the rule measures each cut along edge_axis, not the longest vertex axis
```

## batch record

```diff
--- T1
+++ T2
@@ -1,3 +1,3 @@
     meta["layout_sha256"] = layout_sha256  # C1: the layout file's sha256, in every episode
     meta["layout_pinned"] = layout_pinned  # true: LAYOUT_SHA256 was set and matched the file; false: no pin was set (the batch ran unpinned)
-    meta["tofu_spec"] = tofu  # C1: the spec with the layout's values (placement, section width, press force range)
+    meta["tofu_spec"] = t2_layout.derive_spec(t2_layout.load_t2_layout()["layout"])  # T2: the spec from the T2 layout
```

## wrist constants

```diff
--- T1
+++ T2
@@ -1,6 +1,16 @@
-# Fixed wrist-camera mounts: research 1's wrist_mounts_v3_20261114 file (the simulation mounts of the T1 v3 run, 2026-11-14; the left mount changed,
-# the right one did not). Each mount is the camera's pose in its arm's Gripper_Base_v1_1 frame, as wrist_mount.choose_mount returns it. The file is
-# the source: the runner reads it after the layout pin check (the block "wrist mount pin") and refuses a file whose sha256 is not WRIST_MOUNT_SHA256.
-# The path and the hash are constants, as the layout's pin is: the hardware choice is pinned in the commit, not set by the environment (B7).
-WRIST_MOUNT_PATH = "/path/to/simfoundry_logs/twoarm/tofu/layout/wrist_mounts_v3_20261114/wrist_mounts.json"
-WRIST_MOUNT_SHA256 = "13927cf68fe77dee6c89f65c9fd8ebdfb4f05b6ad9e1a9bebe8362eba7954cab"
+# the T2 modules this copy calls (the copy's import lines are in the blocks: the outside lines are T1's)
+import press_control_mpm
+import t2_asset_guard
+import t2_knife_path
+import t2_layout
+import t2_mpm_tofu
+import t2_particles
+import t2_press_loop
+import t2_step_loop
+import tofu_outcome_t2
+# Fixed wrist-camera mounts: the real 34 mm mounts (research 1's sq34 file, 2026-11-15). The T2 kitchen uses the real mount from the start
+# (the user's decision, 11-14 16:07). Each mount is the camera's pose in its arm's Gripper_Base_v1_1 frame, as wrist_mount.choose_mount returns it.
+# The runner reads the file after the layout pin check (the block "wrist mount pin") and refuses a file whose sha256 is not WRIST_MOUNT_SHA256.
+# The path and the hash are constants: the hardware choice is pinned in the commit, not set by the environment.
+WRIST_MOUNT_PATH = "/path/to/simfoundry_logs/twoarm/tofu/layout/wrist_mounts_real_sq34_20261114/mount_sq34_nv_G.json"
+WRIST_MOUNT_SHA256 = "8060f7fbedfc18d8e5024f9542a2f62d62cfac38d44fb9eb890db2ce76eb5953"
```

## episode draws

```diff
--- T1
+++ T2
@@ -1,2 +1,2 @@
-    episode_draws = tofu_random.draw_episode(SEED, randomisation_bands)  # C4: the seed's draws (design section 4); the press point is recorded for C5 and C6
-    force_per_mm_n = float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE else episode_draws["force_per_mm_n"]
+    episode_draws = {"corner": CORNER, "source": "plan_both"}  # T2: the pinned plan's corner is the input; no seed draw
+    force_per_mm_n = float(FORCE_PER_MM_OVERRIDE) if FORCE_PER_MM_OVERRIDE else None  # T2: the press band, not a per-mm force
```

## left camera pose

```diff
--- T1
+++ T2
@@ -1,3 +1,3 @@
-    # the left camera: at the press pose (the planned one, C6), aimed at the stand-in
+    # the left camera: at the press pose (the layout's, T2, C6), aimed at the food's press point
     set_left_q(q_press_plan)
     # the CPU kinematics' tool point at the press pose against the simulator's tool frame (C6): the same frame, or the press's contact-face
```

## slice key

```diff
--- T1
+++ T2
@@ -1,2 +1,2 @@
         "name": NAME, "seed": SEED, "sigma_mm": SIGMA_MM, "force_per_mm_n": force_per_mm_n, "slice_thickness_mm": slice_mm,
-        "slice_choices_mm": [22, 26, 30],
+        "slice_choices_mm": [22, 24, 26],  # T2: the layout's three cut thicknesses (22, 24, 26 mm)
```

## tofu box json

```diff
--- T1
+++ T2
@@ -1,2 +1,2 @@
-        "layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": KNIFE_USD, "tofu_usd": TOFU_USD,
-        "tofu_look": TOFU_LOOK, "tofu_material": TOFU_MATERIAL,
+        "layout": LAYOUT, "usd_no_knife": USD3, "knife_usd": t2_asset_guard.ROBOT_PINS["knife_usd"][0],
+        "food": "mpm FIRM_TOFU", "food_dx_m": t2_mpm_tofu.DX_M, "tofu_material": TOFU_MATERIAL,
```

## first look print

```diff
--- T1
+++ T2
@@ -1,2 +1,2 @@
-    print(NAME, "folder", str(OUT), "run log", os.environ.get("RUN_LOG", "not given"), "ticks", T, "stopped", stopped, "cut", meta["cut_occurred"],
-          "stand_in", STAND_IN, "first look", json.dumps(first_look), flush=True)  # the folder and the run log name the crash check (C7 request)
+    print(NAME, "folder", str(OUT), "run log", os.environ.get("RUN_LOG", "not given"), "ticks", T, "stopped", stopped,
+          "cut", meta["cut_occurred"], "first look", json.dumps(first_look), flush=True)  # T2: no stand-in in this copy
```

## wrist mount left

```diff
--- T1
+++ T2
@@ -1 +1 @@
-    LEFT_MOUNT = wrist_in_use["left"]  # research 1's fixed mount, pinned and read at the layout check (the block "wrist mount pin"); a guard-only run may replace it (B6)
+    LEFT_MOUNT = wrist_in_use["left"]  # the T2 fixed mount (the real 34 mm mount, pinned at the layout check, block "wrist mount pin")
```

## wrist mount right

```diff
--- T1
+++ T2
@@ -1 +1 @@
-    RIGHT_MOUNT = wrist_in_use["right"]  # research 1's fixed mount, pinned and read at the layout check (the block "wrist mount pin"); a guard-only run may replace it (B6)
+    RIGHT_MOUNT = wrist_in_use["right"]  # the T2 fixed mount (the real 34 mm mount, pinned at the layout check, block "wrist mount pin")
```

## force range label

```diff
--- T1
+++ T2
@@ -1 +1 @@
-        "force_per_mm_range_N_mm": list(tofu["force_per_mm_range_N_mm"]),  # the T1 range the spec sets (the cucumber label was stale)
+        "press_f_lo_n": press_control_mpm.Plan().f_lo_n,  # T2: the press band's F_lo (the controller's plan), in place of the cutting range
```

## wrist json left

```diff
--- T1
+++ T2
@@ -1 +1 @@
-            "wrist_left": {"camera_pose": "fixed mount (wrist_mounts.json)", "frame": "Gripper_Base_v1_1", "rigid": True,
+            "wrist_left": {"camera_pose": "real 34 mm mount (sq34, pinned)", "frame": "Gripper_Base_v1_1", "rigid": True,
```

## wrist json left pose

```diff
--- T1
+++ T2
@@ -1 +1 @@
-                           "representative_pose": "press pose (the planned top, C6)", "target": "stand-in centre",
+                           "representative_pose": "press pose (the layout's, T2)", "target": "food press point",
```

## wrist json right

```diff
--- T1
+++ T2
@@ -1 +1 @@
-            "wrist_right": {"camera_pose": "fixed mount (wrist_mounts.json)", "frame": "Gripper_Base_v1_1", "rigid": True,
+            "wrist_right": {"camera_pose": "real 34 mm mount (sq34, pinned)", "frame": "Gripper_Base_v1_1", "rigid": True,
```

## O scene loop

```diff
--- T1
+++ T2
@@ -1 +1 @@
-    for o in (table, ped_r, ped_l, board, cuc, knife):
+    for o in (table, ped_r, ped_l, board, knife):
```
