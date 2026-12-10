# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's draw ranges, bound to its robot base file (``dice.draw``; pure: standard library).

An episode's random choices (the generator's draw()) come from five ranges. The placement rule checked a base file with some
ranges, so the base file carries them: a run takes them from it, and a command-line value may only repeat them. A base file
without the key is refused, because a forgotten argument would otherwise run the generator's wider built-in ranges without a
word. Only the trial bases (trial_bases.py) run without the key, on the command line's values or the built-in ones, and their
record says so. The yaw file and the placement files are tied to the same base file.
"""

import math

from trial_bases import TRIAL_BASE_SHA256

#: (the key in dice.draw, the generator's argument, its option)
FIELDS = (("shift_m", "shift", "--shift"), ("yaw_deg", "yaw_deg", "--yaw-deg"), ("start_jitter_m", "start_jitter", "--start-jitter"),
          ("tilt_deg", "tilt_deg", "--tilt-deg"), ("descend_m_s", "descend", "--descend"))
KEYS = tuple(f[0] for f in FIELDS)
ARGS = tuple(f[1] for f in FIELDS)
PAIRS = ("tilt_deg", "descend_m_s")  # [lo, hi]; the others are one half-width, at least 0
SOURCE_BASE = "base json dice.draw"
SOURCE_TRIAL = "CLI (TRIAL 받침, 키 없음)"
SOURCES = (SOURCE_BASE, SOURCE_TRIAL)


class DrawError(ValueError):
    """The base file's ranges are not usable, or the command line does not agree with them."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_range(rng, name="dice.draw"):
    """The five ranges of ``rng``, as floats (a pair as a list of two).

    Raises:
        DrawError: it is not an object with exactly the five keys, or a value is not what its key takes.
    """
    if not isinstance(rng, dict):
        raise DrawError(f"{name} must be an object with the keys {', '.join(KEYS)}, not {rng!r}")
    missing, extra = [k for k in KEYS if k not in rng], sorted(set(rng) - set(KEYS))
    if missing or extra:
        raise DrawError(f"{name} takes exactly the keys {', '.join(KEYS)} (missing: {', '.join(missing) or 'none'}; "
                        f"not known: {', '.join(extra) or 'none'})")
    out = {}
    for key in KEYS:
        value = rng[key]
        if key in PAIRS:
            if not (isinstance(value, list) and len(value) == 2 and all(_number(v) for v in value) and value[0] <= value[1]):
                raise DrawError(f"{name}.{key} must be two finite numbers [lo, hi] with lo <= hi, not {value!r}")
            if key == "descend_m_s" and not value[0] > 0:
                raise DrawError(f"{name}.{key} must have lo > 0 (a descent speed), not {value!r}")
            out[key] = [float(v) for v in value]
        else:
            if not (_number(value) and value >= 0):
                raise DrawError(f"{name}.{key} must be a finite number >= 0, not {value!r}")
            out[key] = float(value)
    return out


def read_draw(data):
    """``dice.draw`` of a base file's content (its ``dice``, when present, already an object), or None without the key.

    Raises:
        DrawError: the key is present and check_range refuses it (null among its values).
    """
    dice = data.get("dice", {})
    return check_range(dice["draw"]) if "draw" in dice else None


def bind(base_draw, base_sha256, base_path, given, parsed):
    """The ranges an ElRobot run draws from, and the record of them.

    ``base_draw``: read_draw's answer for the base file. ``given``: each of ARGS as the command line gave it, None where it gave
    nothing. ``parsed``: each of ARGS as parsed with the generator's own defaults, which only a trial base without the key uses.
    Returns ``(values by argument, {"range": the five by key, "source": one of SOURCES})``.

    Raises:
        DrawError: a given value differs from the base file's, or the base file has no key and is not a trial base.
    """
    if base_draw is None:
        if base_sha256 not in TRIAL_BASE_SHA256:
            raise DrawError(f"{base_path} (sha256 {base_sha256[:12]}…) has no dice.draw and is not a TRIAL base: the ElRobot's draw "
                            f"ranges come from its base file, and neither the command line nor a built-in default stands in")
        values = {arg: parsed[arg] for arg in ARGS}
        rng = {key: ([float(v) for v in values[arg]] if key in PAIRS else float(values[arg])) for key, arg, _ in FIELDS}
        return values, {"range": rng, "source": SOURCE_TRIAL}
    differ = []
    for key, arg, option in FIELDS:
        value = given[arg]
        if value is None:
            continue
        if (list(value) if key in PAIRS else value) != base_draw[key]:  # exact: the ranges the rule checked, not near ones
            differ.append(f"{option} {value} differs from the base file's dice.draw.{key} {base_draw[key]}")
    if differ:
        raise DrawError(f"{'; '.join(differ)} ({base_path})")
    values = {arg: (list(base_draw[key]) if key in PAIRS else base_draw[key]) for key, arg, _ in FIELDS}
    return values, {"range": {k: (list(v) if k in PAIRS else v) for k, v in base_draw.items()}, "source": SOURCE_BASE}
