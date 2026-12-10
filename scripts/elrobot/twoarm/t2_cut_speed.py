# SPDX-License-Identifier: Apache-2.0
"""The V1 cut speed of a run, from the environment (V_CUT_M_S), with no default (t2_cut_speed, 2026-11-15).

V1 makes two episodes, at 0.075 m/s and at 0.030 m/s. The variable names the speed; a value that is missing, empty, not a number, or not one of the
two V1 speeds refuses the run before the simulator boots (the copy raises SystemExit on CutSpeedError, as its camera guard settings do). The value
returned is the constant itself, so the plan, the record and the report see the same float."""

import math

#: The two V1 speeds [m/s]: the second run (R3b in 4 ticks) and the first (R3b in 10 ticks, the plan's own speed).
ALLOWED_M_S = (0.075, 0.030)
ENV_NAME = "V_CUT_M_S"


class CutSpeedError(ValueError):
    """The variable is missing, or not one of the V1 speeds: the run is refused before physics."""


def from_env(environ):
    """The cut speed the environment names: one of ALLOWED_M_S (the constant itself). Raises CutSpeedError otherwise."""
    raw = environ.get(ENV_NAME)
    if raw is None or raw.strip() == "":
        raise CutSpeedError(f"refused: {ENV_NAME} is not set; V1 runs at one of {ALLOWED_M_S} m/s, and there is no default")
    try:
        value = float(raw)
    except ValueError:
        raise CutSpeedError(f"refused: {ENV_NAME}={raw!r} is not a number; V1 runs at one of {ALLOWED_M_S} m/s")
    for allowed in ALLOWED_M_S:
        if math.isclose(value, allowed, rel_tol=0.0, abs_tol=1e-12):
            return allowed
    raise CutSpeedError(f"refused: {ENV_NAME}={raw!r} is not a V1 speed {ALLOWED_M_S} m/s; the run does not start")
