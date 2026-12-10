# SPDX-License-Identifier: Apache-2.0
"""The thresholds of a T2 (MPM) episode's outcome, one line each with its source (coder 1, 2026-11-14; DESIGN_tofu_T2_ko.md 3절 table
rows and 8절 N1–N8, REQUEST_T2_mpm_ko.md 1절 and 5절). tofu_outcome_t2.evaluate_outcome_t2 reads THRESHOLDS_T2 unless the caller gives
its own.

A number marked '(T1)' is T1's value, kept because the design says the kind is unchanged ('그대로'). A number marked '[손으로 정한 값]' was set
by hand in the design. The camera and V2 numbers are not here: the camera kind's tolerance is T1's (tofu_thresholds), and the numbers V2
decides (F_닿음, the upward-jump threshold, the 8/12 mm pair) enter as facts, with only the rule for choosing them in the request's 5.1절.

No Isaac, no OmniGibson, and no import of the modules whose constants these mirror.
"""

#: The values the T2 outcome judges with. Keys are the names the kinds read (tofu_outcome_t2's docstring table has the facts).
THRESHOLDS_T2 = {
    "knife_not_down_mm": 2.0,  # design 3 row 15: the blade's lowest point above the MPM board plane, over R3b; above 2 mm fires
    "board_dig_mm": -1.0,  # design 3 row 20: the blade's lowest point below the MPM board plane by 1 mm fires (the value is -1.0)
    "board_moved_mm": 2.0,  # design 3 row 21 (T1): the PhysX board's largest move
    "knife_mount_drift_mm": 0.5,  # design 3 row 9 (T1): the knife's offset from its mount, largest step
    "knife_mount_drift_deg": 0.5,  # design 3 row 9 (T1): the knife's turn from its mount, largest step
    "press_slip_centroid_mm": 1.0,  # design 3 row 13 and 8 item 4: the tofu's particle centroid moves at most 1 mm (V2 reference)
    "press_slip_turn_deg": 1.0,  # design 3 row 13 and 8 item 4: the principal axis turns at most 1 degree (V2 reference)
    "piece_fraction_min": 0.20,  # design 3 row 19 and N1: the smaller piece's share of the particles is at least 0.2
    "thickness_tol_mm": 2.0,  # design 3 row 18: the small piece's thickness along the blade normal against t, within ±2 mm
    "ligament_max_mm": 0.0,  # N1: cut_complete is ligament 0; any ligament above it is an incomplete cut
    "n_cuts_required": 1,  # N1: n_cuts = 1; fewer is cut_incomplete (design 3 row 23), more is extra_cut (row 16)
    "connected_pieces_required": 2,  # N1: connected_pieces = 2; any other count is wrong_piece_count (row 17)
    "visual_shell_mm": 0.0,  # design 5.24 (T1): the arm's visual shells at or below zero fire
    "visual_particle_mm": 0.0,  # design 3 row 8: the arm's and knife's STL against the particles, below zero fires
    "bolster_clearance_mm": 0.0,  # design 3 row 10: the bolster or handle box against the particles, below zero fires
    "torque_at_cap_run_steps": 12,  # design 3 (T1): one tick is 12 physics steps; a longer run at the cap fires
    "camera_bad_frames_max": 0,  # the camera record (T1, coordinator 11-14): no bad frame is tolerated
}


def as_dict():
    """The judging thresholds as a plain dict (a copy), for the json's meta["thresholds"]."""
    return dict(THRESHOLDS_T2)
