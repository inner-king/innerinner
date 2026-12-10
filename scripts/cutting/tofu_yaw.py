# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The dice's nominal tofu yaw from the placement rule's yaw file (research 1's rule v9b addendum 3), as pure functions (no simulator).

put_on_board lays the food's long side along ``across``, the robot's left as seen from the scene's robot0 towards the board; its world
yaw is psi0 = atan2(across). Rule v9b addendum 3 chose a nominal yaw psi = psi0 + offset by rule (the seed's +-20 deg draw is kept). The
rule's tools turned the food's nominal pose and the expert's home0 by the offset about the vertical axis through the food's centre; that is
put_on_board called with ``across`` turned by the offset (the tools' control 1). The runner does the latter, from the yaw file:

    {"robot_base_json": "...", "robot_base_md5": "<md5 of the base file>", "tofu_nominal_yaw_offset_deg": 25.0,
     "psi0_world_deg": 73.9556, "psi_world_deg": 98.9556, "rule": "...", "rule_md5": "<md5 of the rule's file>"}

The offset is never typed by hand: the file is tied to its base file by md5 and to its rule's file by md5 (computed here), and the runner
refuses a scene whose own psi0 differs from the file's by more than TOL_DEG, and a food whose built yaw is not psi.
"""

import hashlib
import math
from pathlib import Path

#: the agreement psi0 and the built yaw must have with the file [deg] (addendum 3, 5: 0.01 deg)
TOL_DEG = 0.01
#: the largest offset the runner accepts [deg]: beyond a quarter turn, knife_yaw (0 or pi from across) could flip
MAX_OFFSET_DEG = 90.0


class YawError(ValueError):
    """A yaw file that cannot be used: malformed, not its base file's, not its rule's, or not this scene's."""


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _num(data, key):
    v = data.get(key)
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
        raise YawError(f"{key} must be a finite number, not {v!r}")
    return float(v)


def read_yaw(content, base_md5, rule_path):
    """The yaw file's content (parsed JSON) checked against its base file's md5 and its rule's file.

    Returns ``{"offset_deg", "psi0_deg", "psi_deg", "robot_base_md5", "rule", "rule_md5", "rule_path"}``.

    Raises:
        YawError: when a key is missing or not a finite number, |offset| > MAX_OFFSET_DEG, psi is not psi0 + offset (TOL_DEG), the base
            file's md5 is not robot_base_md5, or the rule's file cannot be read or its md5 is not rule_md5.
    """
    if not isinstance(content, dict):
        raise YawError("the yaw file must be a JSON object")
    missing = [k for k in ("robot_base_md5", "tofu_nominal_yaw_offset_deg", "psi0_world_deg", "psi_world_deg", "rule_md5") if k not in content]
    if missing:
        raise YawError(f"the yaw file needs {', '.join(missing)}")
    off, psi0, psi = _num(content, "tofu_nominal_yaw_offset_deg"), _num(content, "psi0_world_deg"), _num(content, "psi_world_deg")
    if abs(off) > MAX_OFFSET_DEG:
        raise YawError(f"the offset {off} deg is beyond +-{MAX_OFFSET_DEG} deg")
    if abs(wrap_deg(psi - psi0 - off)) > TOL_DEG:
        raise YawError(f"psi_world_deg {psi} is not psi0_world_deg {psi0} + the offset {off}")
    if content["robot_base_md5"] != base_md5:
        raise YawError(f"the yaw file was written for the base file with md5 {content['robot_base_md5']}, this one's is {base_md5}")
    try:
        rule_md5 = md5_of(rule_path)
    except OSError as err:
        raise YawError(f"{rule_path}: the rule's file cannot be read ({err})") from err
    if content["rule_md5"] != rule_md5:
        raise YawError(f"the yaw file names the rule with md5 {content['rule_md5']}, {rule_path} has {rule_md5}")
    return {"offset_deg": off, "psi0_deg": psi0, "psi_deg": psi, "robot_base_md5": base_md5, "rule": content.get("rule"),
            "rule_md5": rule_md5, "rule_path": str(rule_path)}


def wrap_deg(a):
    """An angle in degrees wrapped to (-180, 180]."""
    a = math.fmod(float(a), 360.0)
    if a > 180.0:
        a -= 360.0
    elif a <= -180.0:
        a += 360.0
    return a


def yaw_deg(xy):
    """The world yaw [deg] of a horizontal direction (x, y)."""
    return math.degrees(math.atan2(float(xy[1]), float(xy[0])))


def turn(across, offset_deg):
    """``across`` (a horizontal unit vector, x and y) turned by offset_deg about the vertical axis."""
    c, s = math.cos(math.radians(offset_deg)), math.sin(math.radians(offset_deg))
    return [c * float(across[0]) - s * float(across[1]), s * float(across[0]) + c * float(across[1])]


def check_psi0(yaw, across):
    """Refuses a scene whose psi0 (atan2 of its across, before the turn) is not the yaw file's."""
    got = yaw_deg(across)
    if abs(wrap_deg(got - yaw["psi0_deg"])) > TOL_DEG:
        raise YawError(f"this scene's psi0 is {got:.4f} deg, the yaw file's is {yaw['psi0_deg']:.4f} deg")
    return got


def check_built(yaw, W0):
    """Refuses a food whose built nominal pose W0 (4x4, world from the solver's frame) does not have the yaw psi. Returns its yaw [deg]."""
    got = math.degrees(math.atan2(float(W0[1][0]), float(W0[0][0])))
    if abs(wrap_deg(got - yaw["psi_deg"])) > TOL_DEG:
        raise YawError(f"the food's built yaw is {got:.4f} deg, not the yaw file's psi {yaw['psi_deg']:.4f} deg")
    return got
