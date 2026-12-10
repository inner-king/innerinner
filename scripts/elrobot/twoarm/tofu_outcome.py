# SPDX-License-Identifier: Apache-2.0
"""The episode's outcome (OUTCOME spec, 22 kinds): the kinds, their judging order, the tables that name where each one fired, and
evaluate_outcome, which places every kind in one of four states.

evaluate_outcome(facts, thresholds=None) reads the summary the runner builds (spec 4). Each kind is then in exactly one of: failures (it
fired), judged (it did not), not_reached (the episode stopped before it could be judged) or unchecked (the facts it needs are missing).
No input makes it raise: a fact that is missing or not a finite number is unchecked, never a pass. The thresholds are
tofu_thresholds.THRESHOLDS unless the caller gives its own.

No Isaac, no OmniGibson. The numbers live in tofu_thresholds; the thickness rule is tofu_checks.thickness_error_mm.
"""

import math

import tofu_checks
import tofu_thresholds

#: The 22 kinds in the judging order (spec 2; design 5.24): the data that is wrong and its cause come first, the symptoms after. The first
#: six are the press stage's stop kinds; one gate failure can fire several of them at once. camera_invalid is last: a bad camera record
#: must not take the place of a physics failure as the episode's first failure.
KINDS = (
    "press_early_contact",
    "press_no_contact",
    "press_force_out_of_range",
    "press_off_face",
    "ik_residual",
    "time_out",
    "arm_collision",
    "visual_penetration",
    "knife_mount_drift",
    "bolster_risk",
    "torque_saturation",
    "joint_limit",
    "press_slip",
    "force_below_threshold",
    "knife_not_down",
    "extra_cut",
    "wrong_piece_count",
    "thickness_out_of_range",
    "piece_fraction_low",
    "board_dig",
    "board_moved",
    "camera_invalid",
)

#: The press stage's stop kinds (1 to 6) and the kinds that need the arm to have got past the press (10 and 14 to 20): the bolster, the cut
#: and the board's dig. An episode that stopped in the press never reaches the second group.
PRESS_STOP_KINDS = KINDS[:6]
AFTER_PRESS_KINDS = ("bolster_risk", "force_below_threshold", "knife_not_down", "extra_cut", "wrong_piece_count",
                     "thickness_out_of_range", "piece_fraction_low", "board_dig")
#: The kinds judged from the physics steps the episode did run, whatever stopped it (spec 2, the judgeability table).
RECORDED_STEP_KINDS = ("arm_collision", "visual_penetration", "knife_mount_drift", "torque_saturation", "joint_limit", "board_moved",
                       "camera_invalid")
#: The five kinds of basic_success (spec 1): the cut went through (the force, the knife down), exactly two pieces, and the small piece is
#: big enough.
BASIC_SUCCESS_KINDS = ("force_below_threshold", "knife_not_down", "extra_cut", "wrong_piece_count", "piece_fraction_low")
#: The runner's three cameras, in the order a verdict names them (the where of kind 22 lists the failing ones in this order).
CAMERAS = ("front", "wrist_left", "wrist_right")
#: The per-camera numbers that kind 22 keeps: the keys of tofu_record.camera_frame_stats.
CAMERA_DETAIL_KEYS = ("frames", "black", "flat", "occluded", "bad_frames", "first_bad_tick", "last_bad_tick", "max_dark_fraction")

#: The runner's stop names (its ``stopped``) and the kind each is filed under (spec 3). ``press_tick_cap`` is the guard's press time-out:
#: the controller's ``time_out`` kind, with where 'press_guard'.
STOP_KIND = {
    "press_early_contact": "press_early_contact",
    "press_no_contact": "press_no_contact",
    "press_force_out_of_range": "press_force_out_of_range",
    "ik_residual": "ik_residual",
    "time_out": "time_out",
    "press_tick_cap": "time_out",
}

#: (stopped, stop_source, press_stage_reached) -> where, for the controller's stops (spec 3).
STOP_WHERE = {
    ("press_early_contact", "controller", "P2a"): "P2a",
    ("press_early_contact", "controller", "P2s"): "P2s",
    ("press_no_contact", "controller", "P2b"): "P2b_limit",
    ("press_force_out_of_range", "controller", "P2b"): "P2b_limit",
    ("press_force_out_of_range", "controller", "P3"): "P3_cap",
    ("ik_residual", "controller", "P2a"): "P2a_lateral",
    ("time_out", "controller", "P2b"): "P2b_cap",
}

#: (stopped, stop_source) -> where whatever the stage (spec 3): the runner's own IK failure and the guard's press time-out.
STOP_WHERE_ANY_STAGE = {
    ("ik_residual", "runner_ik"): "press_tick",
    ("press_tick_cap", "guard"): "press_guard",
}

#: The gate's six conditions (press_gates.evaluate_gate), in the gate's order: (condition, kind, where) (spec 3).
GATE_CONDITIONS = (
    ("1_force", "press_force_out_of_range", "gate1"),
    ("2_move_yaw", "press_slip", "gate2"),
    ("3_normal", "press_off_face", "gate3"),
    ("4_face_spot", "press_off_face", "gate4"),
    ("5_other_link", "press_off_face", "gate5"),
    ("6_two_arm", "arm_collision", "gate6"),
)

#: The record names the runner's guarded_record gives each facts key (its record_errors is keyed by them; the code lead's list, 2026-11-14).
#: A key not listed is looked up under its own name.
RECORD_ERROR_NAMES = {
    "board": ("board_pose",),
    "visual_penetration": ("link_poses", "visual_penetration"),
    "knife_mount_drift": ("knife_mount_drift", "knife_pose_step", "gripper_pose_step"),
    "bolster": ("knife_touch", "knife_contacts_callback", "knife_contact_subscription", "knife_step_alignment",
                "knife_body_ids_undecoded", "knife_bodies_resolved"),
    "after_gate": ("after_gate",),
    "torque_at_cap": ("torque_at_cap",),
    "camera_frames": ("camera_frames",),
}

OK, FAIL, UNCHECKED, NOT_REACHED = "ok", "fail", "unchecked", "not_reached"

_STOP_SOURCES = ("controller", "runner_ik", "guard")


# ---------------------------------------------------------------------------------------------------------------------- readers
def _num(x):
    """x as a finite float, or None: a bool, a string, None, NaN and inf are not numbers here."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _dict(x):
    return x if isinstance(x, dict) else {}


def _flag(x):
    """x if it is a bool, else None: a flag that is missing or not a bool is unchecked, not False."""
    return x if isinstance(x, bool) else None


def _thresholds(given):
    """The thresholds in use: tofu_thresholds.THRESHOLDS, with any finite value the caller gives for a known key."""
    T = dict(tofu_thresholds.THRESHOLDS)
    if isinstance(given, dict):
        for key, value in given.items():
            if key in T and _num(value) is not None:
                T[key] = _num(value)
    return T


def _record_notes(f, key):
    """The first line of each error that record_errors holds for the key's records, as '<record name>: <line>'."""
    notes = []
    errors = _dict(f.get("record_errors"))
    for name in RECORD_ERROR_NAMES.get(key, (key,)):
        entry = _dict(errors.get(name))
        if entry.get("first_error"):
            first = (str(entry["first_error"]).splitlines() or [""])[0]
            notes.append(f"{name}: {first}")
    return notes


def _missing(f, key, what=None):
    """The reason a fact is unchecked: '<key> missing', then the first line of each of its records' errors that record_errors holds."""
    notes = _record_notes(f, key)
    return f"{what or key} missing" + ("; " + "; ".join(notes) if notes else "")


def _accepted(f):
    """The accepted cuts (cut_log records without "refused"), or None when the log is missing or holds something that is not a record."""
    log = f.get("cut_log")
    if not isinstance(log, list) or any(not isinstance(c, dict) for c in log):
        return None
    return [c for c in log if "refused" not in c]


def _fractions(cut):
    """The cut's piece fractions as floats, or None when they are missing or not a list of finite numbers."""
    fr = cut.get("fractions")
    if not isinstance(fr, list) or not fr:
        return None
    values = [_num(x) for x in fr]
    return None if any(v is None for v in values) else values


def _gate_failed(f, condition):
    """True if the gate's condition failed, False if it passed, None when the gate or the condition is missing."""
    c = _dict(_dict(_dict(f.get("gate")).get("conditions")).get(condition))
    if not isinstance(c.get("passed"), bool):
        return None
    return not c["passed"]


# --------------------------------------------------------------------------------------------------- where the episode stopped
class _Context:
    """Where the episode stopped, which decides which kinds it could reach (spec 2, the judgeability table).

    name: 'unknown' (no ``stopped`` key), 'none' (no stop), 'gate' (stopped at the gate), 'stop' (the controller, the runner's IK or the
    guard), or 'stop_unknown' (stopped, but the source is missing or not one of those).
    """

    def __init__(self, f):
        self.name = "unknown"
        self.stopped = None
        self.source = None
        self.stage = None
        self.stop_kind = None
        self.stop_where = None
        self.reason = None
        if "stopped" not in f:
            return
        if f["stopped"] is None:
            self.name = "none"
            return
        self.stopped = f["stopped"] if isinstance(f["stopped"], str) else str(f["stopped"])
        source = f.get("stop_source")
        self.source = source if isinstance(source, str) else None
        stage = f.get("press_stage_reached")
        self.stage = stage if isinstance(stage, str) else None
        self.reason = f"the episode stopped at {self.stopped}"
        if self.source == "gate":
            self.name = "gate"
        elif self.source in _STOP_SOURCES:
            self.name = "stop"
        else:
            self.name = "stop_unknown"
        self.stop_kind = STOP_KIND.get(self.stopped)
        if self.name == "stop" and self.stop_kind is not None:
            self.stop_where = _stop_where(self.stopped, self.source, self.stage)

    @property
    def stopped_at_all(self):
        return self.name in ("gate", "stop", "stop_unknown")


def _stop_where(stopped, source, stage):
    """The where of a controller, runner or guard stop (spec 3): the table; for a stage the table does not list, the stage's own name."""
    if (stopped, source) in STOP_WHERE_ANY_STAGE:
        return STOP_WHERE_ANY_STAGE[(stopped, source)]
    if (stopped, source, stage) in STOP_WHERE:
        return STOP_WHERE[(stopped, source, stage)]
    return stage


# --------------------------------------------------------------------------------------------- the kinds (each returns a state)
def _stop_table_kind(kind):
    """Kinds 1, 2, 5 and 6: the press stage's stop kinds, named by the stop. Judged as passed when the episode did not stop."""

    def judge(f, T, ctx):
        if ctx.name in ("none", "gate"):
            return (OK, None, {}, None)
        if ctx.name == "stop":
            if ctx.stop_kind == kind:
                return (FAIL, ctx.stop_where, {"stopped": ctx.stopped, "press_stage_reached": ctx.stage}, None)
            return (NOT_REACHED, None, {}, ctx.reason)
        if ctx.name == "unknown":
            return (UNCHECKED, None, {}, "stopped missing")
        if ctx.stop_kind == kind:  # the source is missing, but the stop's own name still names the kind
            return (FAIL, None, {"stopped": ctx.stopped, "stop_source": ctx.source}, None)
        return (UNCHECKED, None, {}, "stop_source missing")

    return judge


def _k_force_out_of_range(f, T, ctx):
    """Kind 3: the controller's stop at P2b or P3, or gate condition 1_force."""
    if ctx.name in ("stop", "stop_unknown", "unknown"):
        return _stop_table_kind("press_force_out_of_range")(f, T, ctx)
    failed = _gate_failed(f, "1_force")
    if failed:
        return (FAIL, "gate1", {"gate_condition": "1_force"}, None)
    if failed is None:
        return (UNCHECKED, None, {}, _missing(f, "gate", "gate condition 1_force"))
    return (OK, None, {}, None)


def _k_off_face(f, T, ctx):
    """Kind 4: gate conditions 3_normal, 4_face_spot or 5_other_link failed; the first failing one gives the where."""
    if ctx.name == "stop":
        return (NOT_REACHED, None, {}, ctx.reason)
    if ctx.name == "stop_unknown":
        return (UNCHECKED, None, {}, "stop_source missing")
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    failed = [(c, w) for c, k, w in GATE_CONDITIONS if k == "press_off_face" and _gate_failed(f, c)]
    if failed:
        return (FAIL, failed[0][1], {"gate_conditions": [c for c, _ in failed]}, None)
    if any(_gate_failed(f, c) is None for c in ("3_normal", "4_face_spot", "5_other_link")):
        return (UNCHECKED, None, {}, _missing(f, "gate", "gate conditions 3_normal to 5_other_link"))
    return (OK, None, {}, None)


def _k_arm_collision(f, T, ctx):
    """Kind 7: the arm_collision flag (any step the episode ran), or gate condition 6_two_arm (which names it at the gate)."""
    flag = _flag(f.get("arm_collision"))
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    if ctx.name in ("none", "gate"):
        gate6 = _gate_failed(f, "6_two_arm")
        if gate6:
            return (FAIL, "gate6", {"arm_collision": flag}, None)
        if flag:
            return (FAIL, "run", {"arm_collision": True}, None)
        if flag is None:
            return (UNCHECKED, None, {}, _missing(f, "arm_collision"))
        if gate6 is None:
            return (UNCHECKED, None, {}, _missing(f, "gate", "gate condition 6_two_arm"))
        return (OK, None, {"arm_collision": False}, None)
    # a controller, runner or guard stop, or an unknown source: the flag alone, over the steps the episode ran
    if flag:
        return (FAIL, "run", {"arm_collision": True}, None)
    if flag is False:
        return (OK, None, {"arm_collision": False}, None)
    return (UNCHECKED, None, {}, _missing(f, "arm_collision"))


def _k_visual_penetration(f, T, ctx):
    """Kind 8: the least distance between the arm's real link shapes and the tofu over the physics steps from P2b on (<= 0 fires).

    The window ends at the episode's end event (spec 2): a second accepted cut ends it before that cut's step, and the record says where
    (window_ended_by) and how many steps of the window it left (steps_not_reached); both are echoed in details. A step of the window that
    could not be measured makes the minimum unchecked, whether or not the window has an end: a minimum over the rest is not the minimum.
    """
    vp = f.get("visual_penetration")
    if not isinstance(vp, dict):
        return (UNCHECKED, None, {}, _missing(f, "visual_penetration"))
    if _num(vp.get("steps")) == 0:
        return (NOT_REACHED, None, {}, "no physics step from P2b on")
    if "window_ended_by" in vp or "unmeasured_steps" in vp:
        unmeasured = _num(vp.get("unmeasured_steps"))
        if unmeasured is None or unmeasured < 0:
            return (UNCHECKED, None, {}, _missing(f, "visual_penetration", "visual_penetration.unmeasured_steps"))
        if unmeasured > 0:
            ended = vp.get("window_ended_by")
            where = (f"before the end event ({ended.get('event')}, step {ended.get('step')})" if isinstance(ended, dict)
                     else "of the window")
            reason = f"visual_penetration: {int(unmeasured)} steps {where} not measured"
            notes = _record_notes(f, "visual_penetration")
            return (UNCHECKED, None, {}, reason + ("; " + "; ".join(notes) if notes else ""))
    mm = _num(vp.get("min_mm"))
    if mm is None:
        return (UNCHECKED, None, {}, _missing(f, "visual_penetration", "visual_penetration.min_mm"))
    details = {"min_mm": mm, "part": vp.get("part"), "phase": vp.get("phase"), "tick": vp.get("tick")}
    for key in ("window_ended_by", "steps_not_reached"):  # the end event's record, echoed as the runner wrote it
        if key in vp:
            details[key] = vp[key]
    if mm <= T["visual_penetration_mm"]:
        return (FAIL, vp.get("phase") if isinstance(vp.get("phase"), str) else None, details, None)
    return (OK, None, details, None)


def _k_knife_mount_drift(f, T, ctx):
    """Kind 9: the knife's offset from its mount (mm or degrees) at the worst physics step; over the threshold fires."""
    km = f.get("knife_mount_drift")
    if not isinstance(km, dict):
        return (UNCHECKED, None, {}, _missing(f, "knife_mount_drift"))
    mm, deg = _num(km.get("max_mm")), _num(km.get("max_deg"))
    details = {"max_mm": mm, "max_deg": deg, "phase": km.get("phase"), "tick": km.get("tick")}
    if (mm is not None and mm > T["knife_mount_drift_mm"]) or (deg is not None and deg > T["knife_mount_drift_deg"]):
        return (FAIL, km.get("phase") if isinstance(km.get("phase"), str) else None, details, None)
    if mm is None or deg is None:
        return (UNCHECKED, None, {}, _missing(f, "knife_mount_drift", "knife_mount_drift.max_mm or max_deg"))
    return (OK, None, details, None)


def _k_bolster_risk(f, T, ctx):
    """Kind 10: the tofu's clearance to the bolster face below zero, or another knife shape touching the tofu. Only an episode that ran
    through the press judges it (spec 2)."""
    if ctx.name in ("gate", "stop"):
        return (NOT_REACHED, None, {}, ctx.reason)
    if ctx.name == "stop_unknown":
        return (UNCHECKED, None, {}, "stop_source missing")
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    bl = f.get("bolster")
    if not isinstance(bl, dict):
        return (UNCHECKED, None, {}, _missing(f, "bolster"))
    clearance = _num(bl.get("clearance_mm"))
    other = _flag(bl.get("other_shape_touch"))
    # the axis offset is recorded here and judged nowhere (design 5.24: two reasons only)
    details = {"clearance_mm": clearance, "other_shape_touch": other, "first_touch_tick": bl.get("first_touch_tick"),
               "axis_offset_mm": _num(bl.get("axis_offset_mm"))}
    if clearance is not None and clearance < T["bolster_clearance_mm"]:
        return (FAIL, "clearance", details, None)
    if other is True:
        return (FAIL, "other_shape_touch", details, None)
    if other is None:
        return (UNCHECKED, None, details, _missing(f, "bolster", "bolster.other_shape_touch"))
    if clearance is None and bl.get("first_touch_tick") is not None:
        return (UNCHECKED, None, details, _missing(f, "bolster", "bolster.clearance_mm, the bolster was touched"))
    return (OK, None, details, None)


def _k_torque_saturation(f, T, ctx):
    """Kind 11: a joint's torque demand stayed at the cap for more than the run limit; the run counts across stage borders (spec 4)."""
    tq = f.get("torque_at_cap")
    run = _num(tq.get("max_run_steps")) if isinstance(tq, dict) else None
    if run is None:
        return (UNCHECKED, None, {}, _missing(f, "torque_at_cap"))
    details = {"max_run_steps": run, "arm": tq.get("arm"), "joint": tq.get("joint"), "start_stage": tq.get("start_stage"),
               "end_stage": tq.get("end_stage"), "first_step": tq.get("first_step"), "total_steps_at_cap": tq.get("total_steps_at_cap")}
    if run > T["torque_at_cap_run_steps"]:
        where = f"{tq.get('arm')}{tq.get('joint')} {tq.get('start_stage')}->{tq.get('end_stage')}"
        return (FAIL, where, details, None)
    return (OK, None, details, None)


def _k_joint_limit(f, T, ctx):
    """Kind 12: a joint held at its limit for more than the run limit (press_gates.joint_limit_record), either arm."""
    jl = _dict(f.get("joint_limit"))
    left = _flag(_dict(jl.get("left")).get("failed"))
    right = _flag(_dict(jl.get("right")).get("failed"))
    if left is None or right is None:
        return (UNCHECKED, None, {}, _missing(f, "joint_limit"))
    details = {"left_failed": left, "right_failed": right}
    if left:
        return (FAIL, "left", details, None)
    if right:
        return (FAIL, "right", details, None)
    return (OK, None, details, None)


def _k_press_slip(f, T, ctx):
    """Kind 13: gate condition 2_move_yaw (stage 'gate'), or the tofu's push after the gate (stage 'after_gate')."""
    if ctx.name == "stop":
        return (NOT_REACHED, None, {}, ctx.reason)
    if ctx.name == "stop_unknown":
        return (UNCHECKED, None, {}, "stop_source missing")
    if ctx.name == "unknown":
        return (UNCHECKED, None, {}, "stopped missing")
    gate2 = _gate_failed(f, "2_move_yaw")
    if gate2:
        return (FAIL, "gate2", {"gate_condition": "2_move_yaw"}, None)
    if gate2 is None:
        return (UNCHECKED, None, {}, _missing(f, "gate", "gate condition 2_move_yaw"))
    if ctx.name == "gate":  # the episode stopped at the gate, so the push after it was never reached
        return (OK, None, {"after_gate": "after_gate not reached"}, None)
    ag = f.get("after_gate")
    if not isinstance(ag, dict):
        return (UNCHECKED, None, {}, _missing(f, "after_gate"))
    push_mm, push_deg = _num(ag.get("max_push_mm")), _num(ag.get("max_push_deg"))
    details = {"max_push_mm": push_mm, "max_push_deg": push_deg, "first_tick": ag.get("first_tick"), "last_tick": ag.get("last_tick")}
    if push_mm is None or push_deg is None:
        return (UNCHECKED, None, details, _missing(f, "after_gate", "after_gate.max_push_mm or max_push_deg"))
    if push_mm > T["after_gate_push_mm"] or push_deg > T["after_gate_push_deg"]:
        return (FAIL, "after_gate", details, None)
    return (OK, None, details, None)


def _after_press(judge_read):
    """Kinds 14 to 20 and 10 (the bolster): read after the press, so an episode that stopped in the press or at the gate never reaches them."""

    def judge(f, T, ctx):
        if ctx.name in ("gate", "stop"):
            return (NOT_REACHED, None, {}, ctx.reason)
        if ctx.name == "stop_unknown":
            return (UNCHECKED, None, {}, "stop_source missing")
        if ctx.name == "unknown":
            return (UNCHECKED, None, {}, "stopped missing")
        return judge_read(f, T)

    return judge


def _r_force_below_threshold(f, T):
    acc = _accepted(f)
    if acc is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log"))
    if not acc:
        return (FAIL, "no_cut", {"accepted_cuts": 0}, None)
    return (OK, None, {"accepted_cuts": len(acc)}, None)


def _r_knife_not_down(f, T):
    phases = f.get("phases_run")
    if not isinstance(phases, list):
        return (UNCHECKED, None, {}, _missing(f, "phases_run"))
    if "R3b" not in phases:
        return (UNCHECKED, None, {}, "R3b did not run and the episode did not stop: knife_not_down cannot be judged")
    kd = f.get("knife_not_down")
    mm = _num(kd.get("min_mm")) if isinstance(kd, dict) else None
    if mm is None:
        return (UNCHECKED, None, {}, _missing(f, "knife_not_down", "knife_not_down.min_mm"))
    details = {"min_mm": mm, "threshold_mm": T["knife_not_down_mm"]}
    if mm > T["knife_not_down_mm"]:
        return (FAIL, "R3b", details, None)
    return (OK, None, details, None)


def _r_extra_cut(f, T):
    acc = _accepted(f)
    if acc is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log"))
    if len(acc) > 1:
        return (FAIL, "cuts", {"accepted_cuts": len(acc)}, None)
    return (OK, None, {"accepted_cuts": len(acc)}, None)


def _r_wrong_piece_count(f, T):
    acc = _accepted(f)
    if acc is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log"))
    if len(acc) != 1:
        return (OK, None, {"accepted_cuts": len(acc)}, None)
    pieces = f.get("pieces_in_scene_at_end")
    if not isinstance(pieces, list):
        return (UNCHECKED, None, {}, _missing(f, "pieces_in_scene_at_end"))
    details = {"pieces": len(pieces)}
    if len(pieces) != 2:
        return (FAIL, "pieces", details, None)
    return (OK, None, details, None)


def _r_thickness(f, T):
    acc = _accepted(f)
    if acc is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log"))
    if not acc:
        return (OK, None, {}, None)
    cut = acc[0]
    fr = _fractions(cut)
    half_gap_m = _num(cut.get("half_gap_m"))
    size = f.get("tofu_size_m")
    L_mm = _num(size[0]) * 1000.0 if isinstance(size, list) and size and _num(size[0]) is not None else None
    t_mm = _num(f.get("slice_thickness_mm"))
    if fr is None or half_gap_m is None or L_mm is None or t_mm is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log", "cut fractions, half_gap_m, tofu_size_m or slice_thickness_mm"))
    error = tofu_checks.thickness_error_mm(min(fr), L_mm, t_mm, half_gap_m * 1000.0)
    details = {"thickness_error_mm": error, "small_fraction": min(fr), "L_perp_mm": L_mm, "slice_thickness_mm": t_mm,
               "half_gap_mm": half_gap_m * 1000.0}
    if error > T["thickness_tol_mm"]:
        return (FAIL, "cut", details, None)
    return (OK, None, details, None)


def _r_piece_fraction(f, T):
    acc = _accepted(f)
    if acc is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log"))
    if not acc:
        return (OK, None, {}, None)
    fr = _fractions(acc[0])
    if fr is None:
        return (UNCHECKED, None, {}, _missing(f, "cut_log", "cut fractions"))
    details = {"small_fraction": min(fr), "threshold": T["piece_fraction_min"]}
    if min(fr) < T["piece_fraction_min"]:
        return (FAIL, "cut", details, None)
    return (OK, None, details, None)


def _r_board_dig(f, T):
    blade = _num(f.get("blade_edge_min_mm"))
    if blade is None:
        return (UNCHECKED, None, {}, _missing(f, "blade_edge_min_mm"))
    details = {"blade_edge_min_mm": blade, "threshold_mm": T["board_dig_mm"]}
    if blade < T["board_dig_mm"]:
        return (FAIL, "run", details, None)
    return (OK, None, details, None)


def _k_board_moved(f, T, ctx):
    """Kind 21: the board's largest move from its first tick, over the steps the episode ran (whatever stopped it)."""
    bd = f.get("board")
    move = _num(bd.get("max_move_mm")) if isinstance(bd, dict) else None
    if move is None:
        return (UNCHECKED, None, {}, _missing(f, "board"))
    details = {"max_move_mm": move, "max_turn_deg": _num(bd.get("max_turn_deg")), "threshold_mm": T["board_moved_mm"]}
    if move > T["board_moved_mm"]:
        return (FAIL, "run", details, None)
    return (OK, None, details, None)


def _count(x):
    """x as an int when it is a finite whole number, else None: the frame counts and the ticks are counts, so the json holds them as ints."""
    v = _num(x)
    return int(v) if v is not None and v.is_integer() else None


def _k_camera_invalid(f, T, ctx):
    """Kind 22: a camera holds more bad frames than camera_bad_frames_max (zero: none). The frames are the record of the ticks the episode
    ran, so the kind is judged whatever stopped the episode (RECORDED_STEP_KINDS). A camera record that is missing, has no frame, or has a
    bad count that is not a number leaves the kind unchecked."""
    cams = _dict(f.get("camera_frames"))
    rows = {}
    for name in CAMERAS:
        c = _dict(cams.get(name))
        frames, bad = _num(c.get("frames")), _num(c.get("bad_frames"))
        if frames is None or frames < 1 or bad is None or bad < 0:
            return (UNCHECKED, None, {}, _missing(f, "camera_frames"))
        rows[name] = c
    details = {name: {k: (_num(rows[name].get(k)) if k == "max_dark_fraction" else _count(rows[name].get(k)))
                      for k in CAMERA_DETAIL_KEYS} for name in CAMERAS}
    failed = [name for name in CAMERAS if _num(rows[name].get("bad_frames")) > T["camera_bad_frames_max"]]
    if failed:
        return (FAIL, ",".join(failed), details, None)
    return (OK, None, details, None)


#: The judge of each kind, in KINDS order. Each takes (facts, thresholds, context).
_JUDGES = {
    "press_early_contact": _stop_table_kind("press_early_contact"),
    "press_no_contact": _stop_table_kind("press_no_contact"),
    "press_force_out_of_range": _k_force_out_of_range,
    "press_off_face": _k_off_face,
    "ik_residual": _stop_table_kind("ik_residual"),
    "time_out": _stop_table_kind("time_out"),
    "arm_collision": _k_arm_collision,
    "visual_penetration": _k_visual_penetration,
    "knife_mount_drift": _k_knife_mount_drift,
    "bolster_risk": _k_bolster_risk,
    "torque_saturation": _k_torque_saturation,
    "joint_limit": _k_joint_limit,
    "press_slip": _k_press_slip,
    "force_below_threshold": _after_press(_r_force_below_threshold),
    "knife_not_down": _after_press(_r_knife_not_down),
    "extra_cut": _after_press(_r_extra_cut),
    "wrong_piece_count": _after_press(_r_wrong_piece_count),
    "thickness_out_of_range": _after_press(_r_thickness),
    "piece_fraction_low": _after_press(_r_piece_fraction),
    "board_dig": _after_press(_r_board_dig),
    "board_moved": _k_board_moved,
    "camera_invalid": _k_camera_invalid,
}


# ---------------------------------------------------------------------------------------------------------------- the evaluator
def evaluate_outcome(facts, thresholds=None):
    """The outcome of one episode from its facts (spec 1). Never raises: any input gives a result, and what cannot be judged is unchecked.

    Args:
        facts (dict): the runner's summary (spec 4). Missing keys and bad values are unchecked, not passed.
        thresholds (dict or None): values for tofu_thresholds.THRESHOLDS' keys; the others keep their defaults.

    Returns:
        dict: failure, failures, failure_where, details, judged, not_reached, unchecked, press_slip_stage, basic_success, success,
        outcome_incomplete, thresholds, kinds (spec 1). Every kind is in exactly one of failures, judged, not_reached and unchecked.
    """
    T = _thresholds(thresholds)
    f = facts if isinstance(facts, dict) else {}
    try:
        ctx = _Context(f)
        if ctx.name == "unknown":
            result = {k: (UNCHECKED, None, {}, "stopped missing") for k in KINDS}
        else:
            result = {k: _JUDGES[k](f, T, ctx) for k in KINDS}
        return _assemble(result, ctx, T, f)
    except Exception as e:  # noqa: BLE001 - the outcome answers for any input; a bug is said in the result, never raised
        reason = f"evaluator error: {type(e).__name__}: {e}"
        return _assemble({k: (UNCHECKED, None, {}, reason) for k in KINDS}, _Context({}), T, {})


def _assemble(result, ctx, T, f):
    """The output dict from the per-kind states (see evaluate_outcome)."""
    fired = {k for k in KINDS if result[k][0] == FAIL}
    head, extra_unchecked = [], {}
    if ctx.name == "gate":  # the gate's first failing condition is the stop's own name
        first = next((k for _c, k, _w in GATE_CONDITIONS if _gate_failed(f, _c)), None)
        if first is not None:
            head.append(first)
    elif ctx.name in ("stop", "stop_unknown"):
        if ctx.stop_kind is not None:
            head.append(ctx.stop_kind)
        else:  # a stop name the table does not know: kept first, and flagged (spec 3)
            head.append(ctx.stopped)
            extra_unchecked["stop_name"] = f"unmapped stop name: {ctx.stopped}"
    failures = head + [k for k in KINDS if k in fired and k not in head]
    failure_where = {k: result[k][1] for k in failures if k in KINDS}
    for name in failures:
        if name not in KINDS:
            failure_where[name] = None
    details = {k: result[k][2] for k in KINDS if result[k][0] in (FAIL, OK)}
    judged = [k for k in KINDS if result[k][0] == OK]
    not_reached = {k: result[k][3] for k in KINDS if result[k][0] == NOT_REACHED}
    unchecked = {k: result[k][3] for k in KINDS if result[k][0] == UNCHECKED}
    unchecked.update(extra_unchecked)
    press_slip_stage = {"gate2": "gate", "after_gate": "after_gate"}.get(failure_where.get("press_slip"))
    five = [result[k][0] for k in BASIC_SUCCESS_KINDS]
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
        "kinds": list(KINDS),
    }
