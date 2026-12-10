# SPDX-License-Identifier: Apache-2.0
"""The dice's nominal tofu spot from the robot base file (research 3's "tofu_spot"), as pure functions (no simulator).

The base file may carry "tofu_spot": {"frame": "board_put_on_board", "xy_m": [dx, dy], "board_centre_world_m": [x, y],
"rule": "...", "check_world": {"scene_json_sha256": "...", "xy_m": [x, y]}}. The origin is the centre of the board: the horizontal centre
of the scale-applied mesh's bounding box, as put_on_board writes it, in the world's x and y. The nominal spot is origin + (dx, dy). The
generator recomputes the origin from the scene and refuses (SpotError) when the scene's sha256 differs, when the origin differs from
board_centre_world_m by more than TOL_M, or when the nominal spot differs from check_world's xy by more than TOL_M. Without "tofu_spot" the
dice keeps the board's centre (read_spot returns None).
"""

import math

#: the agreement the origin and the nominal spot must have [m] (the coordinator's hand value)
TOL_M = 1e-3


class SpotError(ValueError):
    """A tofu_spot that cannot be used: malformed, or not the scene it was written for."""


def _xy(value, name):
    try:
        xy = [float(v) for v in value]
    except (TypeError, ValueError) as err:
        raise SpotError(f"{name} must be two numbers") from err
    if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
        raise SpotError(f"{name} must be two finite numbers")
    return xy


def read_spot(content):
    """The tofu_spot of a base file's content (the parsed JSON), or None when the file has none."""
    if not isinstance(content, dict) or "tofu_spot" not in content:
        return None
    spot = content["tofu_spot"]
    if not isinstance(spot, dict):
        raise SpotError("tofu_spot must be an object")
    missing = [k for k in ("frame", "xy_m", "board_centre_world_m", "check_world") if k not in spot]
    if missing:
        raise SpotError(f"tofu_spot needs {', '.join(missing)}")
    if spot["frame"] != "board_put_on_board":
        raise SpotError(f"tofu_spot frame is {spot['frame']!r}, not 'board_put_on_board'")
    check = spot["check_world"]
    if not isinstance(check, dict) or "scene_json_sha256" not in check or "xy_m" not in check:
        raise SpotError("tofu_spot.check_world needs scene_json_sha256 and xy_m")
    return {"frame": spot["frame"], "xy_m": _xy(spot["xy_m"], "xy_m"),
            "board_centre_world_m": _xy(spot["board_centre_world_m"], "board_centre_world_m"),
            "scene_json_sha256": str(check["scene_json_sha256"]), "check_xy_m": _xy(check["xy_m"], "check_world.xy_m"),
            "rule": spot.get("rule")}


def check_spot(spot, origin_xy, scene_sha256):
    """Refuses a spot that is not this scene's: the scene's sha256, the origin recomputed from the scene, and the nominal spot.

    Returns the nominal spot's world xy (origin + xy_m), from the origin recomputed from the scene.
    """
    if spot["scene_json_sha256"] != scene_sha256:
        raise SpotError(f"the scene's sha256 is {scene_sha256}, the spot was written for {spot['scene_json_sha256']}")
    origin = [float(v) for v in origin_xy]
    if max(abs(a - b) for a, b in zip(origin, spot["board_centre_world_m"])) > TOL_M:
        raise SpotError(f"the board's centre is {origin}, the spot says {spot['board_centre_world_m']} (more than {TOL_M} m apart)")
    nominal = [origin[0] + spot["xy_m"][0], origin[1] + spot["xy_m"][1]]
    if max(abs(a - b) for a, b in zip(nominal, spot["check_xy_m"])) > TOL_M:
        raise SpotError(f"the nominal spot is {nominal}, check_world says {spot['check_xy_m']} (more than {TOL_M} m apart)")
    return nominal
