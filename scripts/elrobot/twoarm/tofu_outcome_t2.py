# SPDX-License-Identifier: Apache-2.0
"""The outcome of a T2 (MPM) episode: its 23 kinds, their judging order, the basic success, and evaluate_outcome_t2 (coder 1, 2026-11-14;
DESIGN_tofu_T2_ko.md 3절 and 8절, REQUEST_T2_mpm_ko.md 2절 and 6절). T1's tofu_outcome is frozen and is not changed; the kinds whose meaning
the design leaves as it was are T1's judges, called here and marked '(T1 judge)'.

evaluate_outcome_t2(facts, thresholds=None) places every kind in one of four states, as T1 does: failures (it fired), judged (it did not),
not_reached (the episode stopped before it could be judged) or unchecked (the facts it needs are missing, or the MPM result is not
trusted). No input makes it raise. A kind is never passed on a fact that is missing.

The facts are the runner's summary (the runner is not written yet, so these names are this module's, and the record names of the request's
6절 are used where they exist):

    key                                  unit      read by
    stopped, stop_source,                str       the press stops (kinds 1-6); the stop source is "controller",
    press_stage_reached                              "runner_ik", "guard", "gate" or None; press_stage_reached is P2a..GATE
    phases_run                           list      knife_not_down (R3b must have run)
    gate.conditions                      dict      kinds 3, 4, 13 (press_slip), 7; each condition is {"passed": bool}:
                                                   1_force, 2_move_yaw, 3_normal, 4_face_spot, 5_other_link, 6_two_arm
    arm_collision                        bool      kind 7 (any step the run ran)
    arm_scene_contact                    bool      kind 7 (the arm against the kitchen's geometry: the 'scene' source)
    sim_blown                            bool      design row 24; True or unknown makes the MPM kinds after it unchecked
    visual_penetration                   dict      design row 8: shell_min_mm, particle_min_mm, part, phase, tick, steps, window_ended_by,
                                                   unmeasured_steps, steps_not_reached (the window from P2b on)
    knife_mount_drift                    dict      design row 9 (T1): max_mm, max_deg, phase, tick
    bolster                              dict      design row 10: clearance_mm is judged (below bolster_clearance_mm fires);
                                                   other_shape_touch, first_touch_tick, axis_offset_mm are recorded only
    torque_at_cap                        dict      design row 11 (T1): max_run_steps, arm, joint, start_stage, end_stage, ...
    joint_limit                          dict      design row 12 (T1): left.failed, right.failed
    after_gate                           dict      design row 13, after the gate: centroid_move_mm, axis_turn_deg, first_tick, last_tick
    ligament_mm                          float     design row 23 (cut_incomplete); 0 is a complete cut
    n_cuts                               int       design rows 23, 16, 18, 19 (accepted cuts, the MPM cut events)
    knife_not_down                       dict      design row 15: min_mm, the blade's lowest point above the MPM board plane over R3b
    connected_pieces                     int       design row 17
    small_piece_thickness_mm             float     design row 18: the small piece's thickness along the blade normal (particles)
    slice_thickness_mm                   float     design row 18: t, the slice thickness the runner drew
    smallest_piece_frac                  float     design row 19: the smaller piece's share, 0 to 1
    blade_edge_min_mm                    float     design row 20: the blade's lowest point over the whole run, above the MPM board plane
    board                                dict      design row 21 (T1): max_move_mm, max_turn_deg; and recorded only: plane_height_mm,
                                                   physx_top_mm, highest_point_mm (not judged here)
    camera_frames                        dict      design row 22 (T1): front, wrist_left, wrist_right, each with frames and bad_frames ...
    record_errors                        dict      the runner's record errors (T1): quoted in the reason of an unchecked kind

Recorded only, judged by nothing here (the design or the coder's rule keeps them as facts): bottom_layer_height_mm and floating_count
(the floating signal is not a failure: a carrot-run lesson, see the brief), blade_force_N, press_force_N, press_depth_mm,
press_pressure_nominal_kpa, press_load_centre_uv_mm, force_balance_residual_N, mpm_step_ms, solver_steps, idle_steps, cut_force_basis.
"""

import tofu_outcome as t1
import tofu_thresholds_t2

#: The 23 kinds in the judging order (design 3절, "판정 순서(제안)"): the press stop names first, then the physics record, sim_blown before
#: every MPM judgement, then the cut and the board. camera_invalid is last, as in T1. force_below_threshold is gone (row 14).
KINDS_T2 = (
    "press_early_contact",
    "press_no_contact",
    "press_force_out_of_range",
    "press_off_face",
    "ik_residual",
    "time_out",
    "arm_collision",
    "sim_blown",
    "visual_penetration",
    "knife_mount_drift",
    "bolster_risk",
    "torque_saturation",
    "joint_limit",
    "press_slip",
    "cut_incomplete",
    "knife_not_down",
    "extra_cut",
    "wrong_piece_count",
    "thickness_out_of_range",
    "piece_fraction_low",
    "board_dig",
    "board_moved",
    "camera_invalid",
)

#: The kinds that read the MPM result: once sim_blown fires, the ones after it in the order are unchecked, because the distances and cut
#: counts from a broken solve mean nothing (design 3절, the sim_blown order note).
MPM_AFTER_SIM_BLOWN = ("visual_penetration", "bolster_risk", "press_slip", "cut_incomplete", "knife_not_down", "extra_cut",
                       "wrong_piece_count", "thickness_out_of_range", "piece_fraction_low", "board_dig")
#: The judges wrapped in _after_press: an episode that stopped in the press or at the gate never reaches them (not_reached).
AFTER_PRESS_KINDS_T2 = ("cut_incomplete", "knife_not_down", "extra_cut", "wrong_piece_count", "thickness_out_of_range",
                        "piece_fraction_low", "board_dig")
#: The five kinds of the basic success (design 3절 first line, N1): the cut is complete, one cut, two pieces, the small piece large enough,
#: and sim_blown false. knife_not_down is NOT among them, as the design's text has it (T1 had it). The basic success is counted only in
#: the sense of the five P3 definitions, apart from the full filter (T1 design 3절: a comparison against P3, counted apart from the
#: filter). A demonstration filter is `success` (no failure, unchecked or not_reached), so knife_not_down is removed there as it is.
#: The two do not overlap: a blade 2 mm or more above the board can still leave ligament_mm 0, because the MPM crack may reach the board
#: ahead of the blade, so cut_incomplete does not cover knife_not_down.
BASIC_SUCCESS_KINDS_T2 = ("cut_incomplete", "extra_cut", "wrong_piece_count", "piece_fraction_low", "sim_blown")
#: The gate's six conditions in the gate's order, with the kind each one names (design 3절 rows 3, 4, 13). The names are T1's
#: (tofu_outcome.GATE_CONDITIONS). The request does not name the runner's gate conditions; the report asks the runner to confirm them.
GATE_CONDITIONS_T2 = (
    ("1_force", "press_force_out_of_range", "gate1"),
    ("2_move_yaw", "press_slip", "gate2"),
    ("3_normal", "press_off_face", "gate3"),
    ("4_face_spot", "press_off_face", "gate4"),
    ("5_other_link", "press_off_face", "gate5"),
    ("6_two_arm", "arm_collision", "gate6"),
)

OK, FAIL, UNCHECKED, NOT_REACHED = t1.OK, t1.FAIL, t1.UNCHECKED, t1.NOT_REACHED


def _thresholds(given):
    """The thresholds in use: THRESHOLDS_T2, with any finite value the caller gives for a known key."""
    T = dict(tofu_thresholds_t2.THRESHOLDS_T2)
    if isinstance(given, dict):
        for key, value in given.items():
            if key in T and t1._num(value) is not None:
                T[key] = t1._num(value)
    return T


# ------------------------------------------------------------------------------------------------ the kinds that are new or changed
def _k_off_face(f, T, ctx):
    """Design row 4: gate conditions 3_normal, 4_face_spot or 5_other_link failed; the first failing one gives the where
    (T1's judge, with the T2 names of the gate's conditions)."""
    if ctx.name == "stop":
        return (NOT_REACHED, None, {}, ctx.reason)
    if ctx.name == "stop_unknown":
        return (UNCHECKED, None, {}, "stop_source missing")
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    failed = [(c, w) for c, k, w in GATE_CONDITIONS_T2 if k == "press_off_face" and t1._gate_failed(f, c)]
    if failed:
        return (FAIL, failed[0][1], {"gate_conditions": [c for c, _ in failed]}, None)
    if any(t1._gate_failed(f, c) is None for c in ("3_normal", "4_face_spot", "5_other_link")):
        return (UNCHECKED, None, {}, t1._missing(f, "gate", "gate conditions 3_normal to 5_other_link"))
    return (OK, None, {}, None)


def _no_press_gate(f):
    """9판 3f: the run never reached the press gate, so its gate condition 6_two_arm does not exist and is not needed. The one test of
    that is the stage the run reached: "press_off" (the V1 run sets it; a run that stopped at the gate has "gate" or a stage of the press)."""
    return f.get("press_stage_reached") == "press_off"


def _flags_verdict(f, flag, scene, details):
    """The kind from the two flags alone (9판 3f): a true one fails (the scene's first, then the run's), a missing one is unchecked."""
    if scene:
        return (FAIL, "scene", details, None)
    if flag:
        return (FAIL, "run", details, None)
    if flag is None:
        return (UNCHECKED, None, details, t1._missing(f, "arm_collision"))
    if scene is None:
        return (UNCHECKED, None, details, t1._missing(f, "arm_scene_contact"))
    return (OK, None, details, None)


def _k_arm_collision(f, T, ctx):
    """Kind 7: the arm's flag over the steps the run ran, the arm against the kitchen's geometry (where 'scene'), or gate condition
    6_two_arm (where 'gate6'). The scene source is new in T2 (design 3 row 7). A run that never reached the press gate is judged by the two
    flags alone (9판 3f); a run with a gate keeps the gate condition (8판)."""
    flag = t1._flag(f.get("arm_collision"))
    scene = t1._flag(f.get("arm_scene_contact"))
    details = {"arm_collision": flag, "arm_scene_contact": scene}
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    if ctx.name in ("none", "gate"):
        if _no_press_gate(f):
            return _flags_verdict(f, flag, scene, details)
        gate6 = t1._gate_failed(f, "6_two_arm")
        if gate6:
            return (FAIL, "gate6", details, None)
        if scene:
            return (FAIL, "scene", details, None)
        if flag:
            return (FAIL, "run", details, None)
        if flag is None or scene is None:
            return (UNCHECKED, None, details, t1._missing(f, "arm_collision"))
        if gate6 is None:
            return (UNCHECKED, None, details, t1._missing(f, "gate", "gate condition 6_two_arm"))
        return (OK, None, details, None)
    # a controller, runner or guard stop, or an unknown source: the flags alone, over the steps the episode ran
    if scene:
        return (FAIL, "scene", details, None)
    if flag:
        return (FAIL, "run", details, None)
    if flag is False and scene is False:
        return (OK, None, details, None)
    return (UNCHECKED, None, details, t1._missing(f, "arm_collision"))


def _k_sim_blown(f, T, ctx):
    """Design row 24: the MPM solve broke. It is judged over the whole run, whatever stopped the episode."""
    sb = t1._flag(f.get("sim_blown"))
    if sb is None:
        return (UNCHECKED, None, {}, t1._missing(f, "sim_blown"))
    if sb:
        return (FAIL, None, {"sim_blown": True}, None)
    return (OK, None, {"sim_blown": False}, None)


def _k_visual_penetration(f, T, ctx):
    """Design row 8: the arm's visual shells (at or below zero fires; T1's rule) and the arm's and knife's STL against the MPM particles
    (below zero fires; design 3 row 8), over the physics steps from P2b on. A step of the window that could not be measured makes the kind
    unchecked, as in T1: a minimum over the rest is not the minimum."""
    vp = f.get("visual_penetration")
    if not isinstance(vp, dict):
        return (UNCHECKED, None, {}, t1._missing(f, "visual_penetration"))
    if t1._num(vp.get("steps")) == 0:
        return (NOT_REACHED, None, {}, "no physics step from P2b on")
    unmeasured = t1._num(vp.get("unmeasured_steps"))
    if unmeasured is None or unmeasured < 0:
        if "window_ended_by" in vp or "unmeasured_steps" in vp:
            return (UNCHECKED, None, {}, t1._missing(f, "visual_penetration", "visual_penetration.unmeasured_steps"))
    elif unmeasured > 0:
        ended = vp.get("window_ended_by")
        where = (f"before the end event ({ended.get('event')}, step {ended.get('step')})" if isinstance(ended, dict) else "of the window")
        notes = t1._record_notes(f, "visual_penetration")
        return (UNCHECKED, None, {}, f"visual_penetration: {int(unmeasured)} steps {where} not measured"
                + ("; " + "; ".join(notes) if notes else ""))
    shell, particles = t1._num(vp.get("shell_min_mm")), t1._num(vp.get("particle_min_mm"))
    if shell is None or particles is None:
        return (UNCHECKED, None, {}, t1._missing(f, "visual_penetration", "visual_penetration.shell_min_mm or particle_min_mm"))
    details = {"shell_min_mm": shell, "particle_min_mm": particles, "part": vp.get("part"), "phase": vp.get("phase"),
               "tick": vp.get("tick")}
    for key in ("window_ended_by", "steps_not_reached"):  # the end event's record, echoed as the runner wrote it
        if key in vp:
            details[key] = vp[key]
    where = vp.get("phase") if isinstance(vp.get("phase"), str) else None
    if shell <= T["visual_shell_mm"]:
        return (FAIL, where, details, None)
    if particles < T["visual_particle_mm"]:
        return (FAIL, where, details, None)
    return (OK, None, details, None)


def _k_press_slip(f, T, ctx):
    """Design row 13: the tofu's particle centroid or principal axis moves at the gate (gate condition 2_move_yaw, stage 'gate'),
    or after the gate (stage 'after_gate'), beyond the V2 reference (1 mm, 1 degree).
    Judged on particles, not on a rigid box (design 3 row 13)."""
    if ctx.name == "stop":
        return (NOT_REACHED, None, {}, ctx.reason)
    if ctx.name == "stop_unknown":
        return (UNCHECKED, None, {}, "stop_source missing")
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    gate2 = t1._gate_failed(f, "2_move_yaw")
    if gate2:
        return (FAIL, "gate2", {"gate_condition": "2_move_yaw"}, None)
    if gate2 is None:
        return (UNCHECKED, None, {}, t1._missing(f, "gate", "gate condition 2_move_yaw"))
    if ctx.name == "gate":  # the episode stopped at the gate, so the motion after it was never reached
        return (OK, None, {"after_gate": "after_gate not reached"}, None)
    ag = f.get("after_gate")
    if not isinstance(ag, dict):
        return (UNCHECKED, None, {}, t1._missing(f, "after_gate"))
    move, turn = t1._num(ag.get("centroid_move_mm")), t1._num(ag.get("axis_turn_deg"))
    details = {"centroid_move_mm": move, "axis_turn_deg": turn, "first_tick": ag.get("first_tick"), "last_tick": ag.get("last_tick")}
    if move is None or turn is None:
        return (UNCHECKED, None, details, t1._missing(f, "after_gate", "after_gate.centroid_move_mm or axis_turn_deg"))
    if move > T["press_slip_centroid_mm"] or turn > T["press_slip_turn_deg"]:
        return (FAIL, "after_gate", details, None)
    return (OK, None, details, None)


def _k_bolster_risk(f, T, ctx):
    """Design row 10: the tofu's particles against the bolster or handle box, during R3b; a clearance below bolster_clearance_mm (0) fires.

    The clearance is the only number judged. T1's judge also reads other_shape_touch, a PhysX fact (another knife shape touching the
    PhysX tofu), and T2 has no PhysX tofu, so that flag is recorded in details and not judged, and an absent flag does not make the kind
    unchecked. A runner that wrote False for it would hand over a fact with no meaning here.
    """
    if ctx.name in ("gate", "stop"):
        return (NOT_REACHED, None, {}, ctx.reason)
    if ctx.name == "stop_unknown":
        return (UNCHECKED, None, {}, "stop_source missing")
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    bl = f.get("bolster")
    if not isinstance(bl, dict):
        return (UNCHECKED, None, {}, t1._missing(f, "bolster"))
    clearance = t1._num(bl.get("clearance_mm"))
    details = {"clearance_mm": clearance, "threshold_mm": T["bolster_clearance_mm"], "axis_offset_mm": t1._num(bl.get("axis_offset_mm")),
               "first_touch_tick": bl.get("first_touch_tick"), "other_shape_touch": t1._flag(bl.get("other_shape_touch"))}
    if clearance is None:
        return (UNCHECKED, None, details, t1._missing(f, "bolster", "bolster.clearance_mm"))
    if clearance < T["bolster_clearance_mm"]:
        return (FAIL, "clearance", details, None)
    return (OK, None, details, None)


def _r_cut_incomplete(f, T):
    """Design row 23: the cut did not go through: the ligament is above zero (design 3 row 23), or no cut was made at all. The cut count alone
    decides a short count, so an unknown ligament (no cut leaves it unset) does not hide a known one below the requirement; a known count that
    meets it with the ligament unknown is unchecked."""
    lig, n = t1._num(f.get("ligament_mm")), t1._count(f.get("n_cuts"))
    lig_known, n_known = lig is not None and lig >= 0, n is not None and n >= 0
    details = {"ligament_mm": lig, "n_cuts": n, "ligament_max_mm": T["ligament_max_mm"], "n_cuts_required": T["n_cuts_required"]}
    if lig_known and lig > T["ligament_max_mm"]:
        return (FAIL, "ligament", details, None)
    if n_known and n < T["n_cuts_required"]:
        return (FAIL, "no_cut", details, None)
    if not (lig_known and n_known):
        return (UNCHECKED, None, details, t1._missing(f, "ligament_mm or n_cuts"))
    return (OK, None, details, None)


def _r_extra_cut(f, T):
    """Design row 16: more than one cut event."""
    n = t1._count(f.get("n_cuts"))
    if n is None or n < 0:
        return (UNCHECKED, None, {}, t1._missing(f, "n_cuts"))
    details = {"n_cuts": n, "n_cuts_required": T["n_cuts_required"]}
    if n > T["n_cuts_required"]:
        return (FAIL, "cuts", details, None)
    return (OK, None, details, None)


def _r_wrong_piece_count(f, T):
    """Design row 17: the connected pieces are not the required two."""
    cp = t1._count(f.get("connected_pieces"))
    if cp is None or cp < 0:
        return (UNCHECKED, None, {}, t1._missing(f, "connected_pieces"))
    details = {"connected_pieces": cp, "connected_pieces_required": T["connected_pieces_required"]}
    if cp != T["connected_pieces_required"]:
        return (FAIL, "pieces", details, None)
    return (OK, None, details, None)


def _r_thickness(f, T):
    """Design row 18: the small piece's thickness along the blade normal against the slice's t, beyond ±2 mm. With no cut there
    is no small piece to measure, and cut_incomplete carries that case."""
    n = t1._count(f.get("n_cuts"))
    if n is None or n < 0:
        return (UNCHECKED, None, {}, t1._missing(f, "n_cuts"))
    if n < T["n_cuts_required"]:
        return (OK, None, {"n_cuts": n, "note": "no cut, so no small piece"}, None)
    th, t = t1._num(f.get("small_piece_thickness_mm")), t1._num(f.get("slice_thickness_mm"))
    if th is None or t is None:
        return (UNCHECKED, None, {}, t1._missing(f, "small_piece_thickness_mm or slice_thickness_mm"))
    error = abs(th - t)
    details = {"thickness_error_mm": error, "small_piece_thickness_mm": th, "slice_thickness_mm": t, "tolerance_mm": T["thickness_tol_mm"]}
    if error > T["thickness_tol_mm"]:
        return (FAIL, "cut", details, None)
    return (OK, None, details, None)


def _r_piece_fraction(f, T):
    """Design row 19: the smaller piece's share of the particles is below 0.2 (N1). With no cut there is no piece to share."""
    n = t1._count(f.get("n_cuts"))
    if n is None or n < 0:
        return (UNCHECKED, None, {}, t1._missing(f, "n_cuts"))
    if n < T["n_cuts_required"]:
        return (OK, None, {"n_cuts": n, "note": "no cut, so no piece"}, None)
    fr = t1._num(f.get("smallest_piece_frac"))
    if fr is None or not 0.0 <= fr <= 1.0:
        return (UNCHECKED, None, {}, t1._missing(f, "smallest_piece_frac", "smallest_piece_frac (a fraction from 0 to 1)"))
    details = {"smallest_piece_frac": fr, "threshold": T["piece_fraction_min"]}
    if fr < T["piece_fraction_min"]:
        return (FAIL, "cut", details, None)
    return (OK, None, details, None)


# ------------------------------------------------------------- the kinds that are T1's judges, with T2's wrapping where it differs
_JUDGES_T2 = {
    # Design rows 1, 2 and 3 change the signal, and the signal is read in the press controller (MPM reaction against F_touch). The
    # judge only reads which stop fired, so T1's judge is kept; the report lists this as a deviation from the brief.
    "press_early_contact": t1._stop_table_kind("press_early_contact"),  # (T1 judge; the signal moved to the controller, row 1)
    "press_no_contact": t1._stop_table_kind("press_no_contact"),  # (T1 judge; the signal moved to the controller, row 2)
    "press_force_out_of_range": t1._k_force_out_of_range,  # (T1 judge: the stop at P2b or P3, or gate condition 1_force; row 3)
    "press_off_face": _k_off_face,
    "ik_residual": t1._stop_table_kind("ik_residual"),  # (T1 judge)
    "time_out": t1._stop_table_kind("time_out"),  # (T1 judge)
    "arm_collision": _k_arm_collision,
    "sim_blown": _k_sim_blown,
    "visual_penetration": _k_visual_penetration,
    "knife_mount_drift": t1._k_knife_mount_drift,  # (T1 judge): design 3 row 9 keeps it
    "bolster_risk": _k_bolster_risk,  # (own: row 10 judges the particle clearance only; other_shape_touch is recorded, not judged)
    "torque_saturation": t1._k_torque_saturation,  # (T1 judge): design 3 row 11 keeps it
    "joint_limit": t1._k_joint_limit,  # (T1 judge): design 3 row 12 keeps it
    "press_slip": _k_press_slip,
    "cut_incomplete": t1._after_press(_r_cut_incomplete),
    "knife_not_down": t1._after_press(t1._r_knife_not_down),  # (T1 judge): the blade over the MPM plane, over R3b
    "extra_cut": t1._after_press(_r_extra_cut),
    "wrong_piece_count": t1._after_press(_r_wrong_piece_count),
    "thickness_out_of_range": t1._after_press(_r_thickness),
    "piece_fraction_low": t1._after_press(_r_piece_fraction),
    "board_dig": t1._after_press(t1._r_board_dig),  # (T1 judge): the blade's lowest point over the run, against the MPM plane
    "board_moved": t1._k_board_moved,  # (T1 judge): design 3 row 21 keeps it (the PhysX board)
    "camera_invalid": t1._k_camera_invalid,  # (T1 judge): the camera record, last in the order
}


def _sim_blown_gate(result):
    """The MPM kinds after sim_blown in the order are not trusted unless sim_blown is known to be False. When it fired they are unchecked
    with the reason 'sim_blown'; when it is missing, with 'sim_blown unknown' (a missing fact is not a pass, and a solve that may have
    broken gives no distances). A kind already not_reached keeps that state, and an unchecked kind keeps its own reason. The kinds before
    sim_blown are judged before the solve could break, so they stay as they are."""
    state = result["sim_blown"][0]
    if state == FAIL:
        why = "sim_blown: the MPM result is not trusted after the solve broke"
    elif state == UNCHECKED:
        why = "sim_blown unknown: the MPM result is not trusted without it"
    else:
        return result
    after = False
    for k in KINDS_T2:
        if k == "sim_blown":
            after = True
        elif after and k in MPM_AFTER_SIM_BLOWN and result[k][0] not in (NOT_REACHED, UNCHECKED):
            result[k] = (UNCHECKED, None, {}, why)
    return result


# ---------------------------------------------------------------------------------------------------------------- the evaluator
def evaluate_outcome_t2(facts, thresholds=None):
    """The outcome of one T2 episode from its facts. Never raises: any input gives a result, and what cannot be judged is unchecked.

    Args:
        facts (dict): the runner's summary (the docstring's table). Missing keys and bad values are unchecked, not passed.
        thresholds (dict or None): values for THRESHOLDS_T2's keys; the others keep their defaults.

    Returns:
        dict: failure, failures, failure_where, details, judged, not_reached, unchecked, press_slip_stage, basic_success, success,
        outcome_incomplete, thresholds, kinds. Every kind is in exactly one of failures, judged, not_reached and unchecked.
    """
    T = _thresholds(thresholds)
    f = facts if isinstance(facts, dict) else {}
    try:
        ctx = t1._Context(f)
        if ctx.name == "unknown":
            result = {k: (UNCHECKED, None, {}, "stopped missing") for k in KINDS_T2}
        else:
            result = _sim_blown_gate({k: _JUDGES_T2[k](f, T, ctx) for k in KINDS_T2})
        return _assemble(result, ctx, T, f)
    except Exception as e:  # noqa: BLE001 - the outcome answers for any input; a bug is said in the result, never raised
        reason = f"evaluator error: {type(e).__name__}: {e}"
        return _assemble({k: (UNCHECKED, None, {}, reason) for k in KINDS_T2}, t1._Context({}), T, {})


def _assemble(result, ctx, T, f):
    """The output dict from the per-kind states (see evaluate_outcome_t2)."""
    fired = {k for k in KINDS_T2 if result[k][0] == FAIL}
    head, extra_unchecked = [], {}
    if ctx.name == "gate":  # the gate's first failing condition is the stop's own name
        first = next((k for _c, k, _w in GATE_CONDITIONS_T2 if t1._gate_failed(f, _c)), None)
        if first is not None:
            head.append(first)
    elif ctx.name in ("stop", "stop_unknown"):
        if ctx.stop_kind is not None:
            head.append(ctx.stop_kind)
        else:  # a stop name the table does not know: kept first, and flagged
            head.append(ctx.stopped)
            extra_unchecked["stop_name"] = f"unmapped stop name: {ctx.stopped}"
    failures = head + [k for k in KINDS_T2 if k in fired and k not in head]
    failure_where = {k: result[k][1] for k in failures if k in KINDS_T2}
    for name in failures:
        if name not in KINDS_T2:
            failure_where[name] = None
    details = {k: result[k][2] for k in KINDS_T2 if result[k][0] in (FAIL, OK)}
    judged = [k for k in KINDS_T2 if result[k][0] == OK]
    not_reached = {k: result[k][3] for k in KINDS_T2 if result[k][0] == NOT_REACHED}
    unchecked = {k: result[k][3] for k in KINDS_T2 if result[k][0] == UNCHECKED}
    unchecked.update(extra_unchecked)
    press_slip_stage = {"gate2": "gate", "after_gate": "after_gate"}.get(failure_where.get("press_slip"))
    five = [result[k][0] for k in BASIC_SUCCESS_KINDS_T2]
    if ctx.stopped_at_all or any(s == FAIL for s in five):
        basic = False  # a stopped episode made no cut through; a fired one of the five is a failure whatever the rest says
    elif any(s in (UNCHECKED, NOT_REACHED) for s in five):
        basic = None
    else:
        basic = True
    return {
        "failure": failures[0] if failures else None,
        "failures": failures,
        "failure_where": failure_where,
        "details": details,
        "judged": judged,
        "not_reached": not_reached,
        "unchecked": unchecked,
        "press_slip_stage": press_slip_stage,
        "basic_success": basic,
        "success": not failures and not unchecked and not not_reached,
        "outcome_incomplete": bool(unchecked),
        "thresholds": dict(T),
        "kinds": list(KINDS_T2),
    }


def basic_success_with_knife_not_down(outcomes):
    """Count the episodes that pass basic success yet fail knife_not_down, and list each one's knife_not_down minimum height.

    This is a record for a batch summary, not a judgement: each episode's own outcome is unchanged (knife_not_down stays a failure there).
    The heights are in input order; an episode whose height the outcome does not hold is listed as None. An entry that is not an outcome
    dict is skipped and counted in skipped, so nothing is lost without a trace.

    Args:
        outcomes (iterable): evaluate_outcome_t2 results.

    Returns:
        dict: count (int), min_mm (list of float or None, one per counted episode), skipped (int).
    """
    heights, skipped = [], 0
    for outcome in outcomes:
        if not isinstance(outcome, dict):
            skipped += 1
            continue
        if outcome.get("basic_success") is True and "knife_not_down" in (outcome.get("failures") or []):
            kd = (outcome.get("details") or {}).get("knife_not_down")
            mm = t1._num(kd.get("min_mm")) if isinstance(kd, dict) else None
            heights.append(mm)
    return {"count": len(heights), "min_mm": heights, "skipped": skipped}
