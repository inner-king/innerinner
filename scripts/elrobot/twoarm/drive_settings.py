# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drive settings that the runner takes from the environment (coder 2, 2026-11-14): the joint armature of the seven arm joints
(ARM_ARMATURE, kg·m²) and the solver's position iteration count (SOLVER_POS_ITER). Pure: no Isaac.

The armature default is 0.01 kg·m², the p6 choice (the lowest position count at which the coupled compliance passes, at 32). The rotor
estimate 0.012 kg·m² is not checked against a datasheet. Adopting the default as the final setting waits for the cylinder regression
(_smoke_p0f), so the commit that sets it says so. Armature 0 reproduces the coupled solver conditioning of the earlier episodes; it is
kept only for comparison with them, and its json says so. The position count default is 32 (the USD value); the p6 grid showed that
the armature, not the count, removes the coupling.
"""

import math

ARM_ARMATURE_DEFAULT = 0.01  # kg·m² per arm joint (the p6 choice; adoption waits for the cylinder regression, _smoke_p0f)
ARM_ARMATURE_ESTIMATE = 0.012  # kg·m² = 1e-7 (rotor) × 345² (gear); both are estimates
SOLVER_POS_ITER_DEFAULT = 32
# The caps are the largest values the probes ran (review R6): a value beyond them has not been measured, so it is refused until it is
# probed.
ARM_ARMATURE_MAX = 0.05  # kg·m², the p6 armature grid runs 0 … 0.05
SOLVER_POS_ITER_MAX = 255  # the p5 solver grid runs up to 255
BASIS = ("estimate, not checked against a datasheet: rotor inertia 1e-7 kg·m² (a typical value for a 13-16 mm coreless motor) × "
         "gear ratio 1:345 squared (the Feetech STS3215 listing value) = 0.012 kg·m²")
ZERO_NOTE = "armature 0: the coupled solver conditioning (known artefact)"
JAWS_NOTE = ("jaws keep armature 0: the same value on a mimic prismatic jaw would be about 90 kg of equivalent mass "
             "(0.012 / 0.0115²)")
TORQUE_NOTE = ("recorded effort = the drive (motor-side) torque, the PD term plus the feedforward; output-shaft torque = effort − "
               "armature·q̈ (not recorded; q̈ from the finite-difference joint acceleration)")


def resolve_armature(value=None):
    """ARM_ARMATURE in kg·m² on each arm joint: unset or blank gives the default; a value from zero to ARM_ARMATURE_MAX is accepted;
    anything else raises."""
    if value is None or not str(value).strip():
        return ARM_ARMATURE_DEFAULT
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"ARM_ARMATURE must be a number of kg·m², not {value!r}")
    if not (math.isfinite(v) and v >= 0.0):
        raise ValueError(f"ARM_ARMATURE must be finite and zero or more, not {value!r}")
    if v > ARM_ARMATURE_MAX:
        raise ValueError(f"ARM_ARMATURE must be at most {ARM_ARMATURE_MAX} kg·m² (the largest the armature probe ran), not {value!r}; "
                         "a larger value needs a probe first")
    return v


def resolve_pos_iter(value=None):
    """SOLVER_POS_ITER: the articulation's position iteration count; unset or blank gives 32; a whole number from 1 to
    SOLVER_POS_ITER_MAX."""
    if value is None or not str(value).strip():
        return SOLVER_POS_ITER_DEFAULT
    try:
        v = int(str(value).strip())
    except ValueError:
        raise ValueError(f"SOLVER_POS_ITER must be a whole number, not {value!r}")
    if v < 1:
        raise ValueError(f"SOLVER_POS_ITER must be at least 1, not {value!r}")
    if v > SOLVER_POS_ITER_MAX:
        raise ValueError(f"SOLVER_POS_ITER must be at most {SOLVER_POS_ITER_MAX} (the largest the solver probe ran), not {value!r}; "
                         "a larger value needs a probe first")
    return v


ARM_JOINTS = ["rev_motor_01", "rev_motor_02", "rev_motor_03", "rev_motor_04", "rev_motor_05", "rev_motor_06", "rev_motor_07"]
ARM_MAX_EFFORT_N_M = 2.94  # the arms' maximum effort, the stall torque the demand is compared with (drive readback, K3)
READBACK_TOL = 1e-6  # N·m: the arms' max_effort must read the expected value to this tolerance
READBACK_SIDES = ("left", "right")
READBACK_KEYS = ("stiffness", "damping", "max_effort")


def readback_record(start, end, expected=ARM_MAX_EFFORT_N_M, arm_joints=ARM_JOINTS):
    """The drive readback of an episode: the readings at the start and at the end, and two checks that are recorded, not enforced.

    The simulator's own output is not readable (the measured effort does not show the drive's output), so the readback is the drive's
    settings: stiffness, damping and max_effort per joint. The checks look at the arm joints only; the jaws are recorded, but the left
    jaw's max_effort is changed on purpose at the grip (L3).

    Args:
        start, end: {side: {joint: {"stiffness": float, "damping": float, "max_effort": float}}} for the sides "left" and "right".
        expected: the max_effort [N·m] the arm joints should read at the start and at the end.
        arm_joints: the arm joints' names.

    Returns:
        A dict: the two readings, the expected value, "arm_max_effort_ok" (every arm joint on both sides reads expected within
        READBACK_TOL, at the start and at the end) and "unchanged" (every arm joint on both sides keeps its stiffness, damping and
        max_effort from the start to the end). A joint missing from either reading makes both checks False.
    """
    ok, same = True, True
    for side in READBACK_SIDES:
        for jn in arm_joints:
            s = start.get(side, {}).get(jn)
            e = end.get(side, {}).get(jn)
            if s is None or e is None:
                ok = same = False
                continue
            for reading in (s, e):
                if abs(float(reading["max_effort"]) - float(expected)) > READBACK_TOL:
                    ok = False
            for key in READBACK_KEYS:
                if float(s[key]) != float(e[key]):
                    same = False
    return {"start": start, "end": end, "arm_max_effort_expected_N_m": float(expected),
            "arm_max_effort_ok": bool(ok), "unchanged": bool(same)}


def armature_record(value, arm_read_back, jaws_read_back):
    """The armature block of an episode's json: the value set, the values read back per arm and for the jaws, the basis sentence, and
    the note (armature 0 is named as the known artefact; any other value has no note)."""
    return {"set_kg_m2": float(value),
            "read_back_kg_m2": {k: list(v) for k, v in arm_read_back.items()},
            "jaws_read_back_kg_m2": {k: list(v) for k, v in jaws_read_back.items()},
            "basis": BASIS, "estimate_kg_m2": ARM_ARMATURE_ESTIMATE,
            "note": ZERO_NOTE if float(value) == 0.0 else None, "jaws_note": JAWS_NOTE}
