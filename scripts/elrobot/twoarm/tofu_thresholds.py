# SPDX-License-Identifier: Apache-2.0
"""The thresholds of the episode outcome, in one place with the design line each value comes from (design 3, 5.22 to 5.24).

tofu_outcome.evaluate_outcome reads THRESHOLDS unless the caller passes its own. The runner writes as_dict() into meta["thresholds"], so
the json shows the values that judged the episode. These are design values fixed before the first formal episode (design 5.22); a change
is a design change, which research 3 makes, not a tuning of this module.

GATE_RECORD repeats the gate's and the press check's own constants for the record. The outcome does not read them; the tests check that
they match the modules that define them.

No Isaac, no OmniGibson, and no import of the modules whose constants these mirror.
"""

#: The values the outcome judges with. Keys are the names the spec's tables use (THRESHOLDS keys in section 2 and section 5).
THRESHOLDS = {
    "knife_not_down_mm": 2.0,  # design 3, first line; knife_blade.KNIFE_NOT_DOWN_MM
    "board_dig_mm": -1.0,  # design 3, "board - 1 mm"
    "board_moved_mm": 2.0,  # design 3, "board moved at most 2 mm"
    "knife_mount_drift_mm": 0.5,  # design 3 and 5.22: the knife's offset from the mount, largest step
    "knife_mount_drift_deg": 0.5,  # design 3 and 5.22: the knife's turn from the mount, largest step
    "after_gate_push_mm": 1.0,  # design 3 (5.22): the tofu's push after the gate
    "after_gate_push_deg": 1.0,  # design 3 (5.22): the tofu's rotation after the gate, the whole rotation's angle
    "piece_fraction_min": 0.20,  # design 3: the smaller piece's share of the volume
    "thickness_tol_mm": 2.0,  # design 3: the cut's thickness against the slice's, mm
    "torque_at_cap_run_steps": 12,  # design 3: one tick is 12 physics steps
    "torque_cap_Nm": 2.94,  # design 3; effort_model.TORQUE_LIMIT_NM
    "torque_cap_eps_Nm": 1e-6,  # design 3: a demand this close to the cap counts as at it
    "visual_penetration_mm": 0.0,  # design 5.24: a distance at or below zero is a penetration
    "bolster_clearance_mm": 0.0,  # design 6: the tofu's clearance to the bolster face, below zero is a risk
    # the camera record (coordinator, 11-14): the definition is research 3's press_kp20_analysis/v2_accept.py, condition 9, unchanged. The
    # tolerance is zero and is fixed here before any result is read; it is not chosen from the results.
    "camera_black_mean": 5.0,  # a frame whose mean pixel value (0-255) is below this is black
    "camera_flat_std": 10.0,  # a frame whose pixel standard deviation is below this is nearly one colour
    "camera_occluded_channel_max": 5,  # a pixel whose three channels are all below this is nearly black
    "camera_occluded_fraction": 0.05,  # a frame whose share of nearly black pixels is above this is occluded
    "camera_bad_frames_max": 0,  # the bad frames a camera may hold: none
}

#: The gate's and the press check's constants, for the record (not read by the outcome). Each value is the module's own.
GATE_RECORD = {
    "MOVE_TOL_MM": 1.0,  # press_gates.MOVE_TOL_MM
    "YAW_TOL_DEG": 1.0,  # press_gates.YAW_TOL_DEG
    "NORMAL_TOL_DEG": 20.0,  # press_gates.NORMAL_TOL_DEG
    "JOINT_LIMIT_TOL_RAD": 0.001,  # press_gates.JOINT_LIMIT_TOL_RAD
    "JOINT_LIMIT_RUN_STEPS": 12,  # press_gates.JOINT_LIMIT_RUN_STEPS
    "IN_RANGE_FRACTION": 0.9,  # press_checks.IN_RANGE_FRACTION
}


def as_dict():
    """The judging thresholds as a plain dict (a copy), for the json's meta["thresholds"]."""
    return dict(THRESHOLDS)
