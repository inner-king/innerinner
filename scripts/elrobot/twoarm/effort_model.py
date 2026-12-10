# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The arm's torque as the drive model gives it: MODELLED, NOT MEASURED (coder 2, 2026-11-13). Pure: no Isaac.

The simulator's measured joint efforts do not show the drive's output: in the feedforward sweep of joint 3 (j2_sweep.json,
cases sweep_j3_tau-0.4_cap2.94 and sweep_j3_tau0.7_cap2.94) the feedforward changed by 1.1 N·m and the measured effort stayed
at -0.72 .. -0.73 N·m, while the PD term kp·error moved from -1.22 to -2.30 N·m. So the torque here is the drive's model:

    demand = kp (q_target - q) - kd qdot + ff          (per physics step)
    output = clip(demand, -2.94, +2.94)                 (the drive's maxForce, the URDF stall torque)

kp = 80 N·m/rad and kd = 5 N·m·s/rad are the arm drives' stiffness and damping in the asset (1.3962634 and 0.0872665 per
degree in the USD, converted); the force limit is the USD maxForce, 2.94. qdot is the finite difference of the joint position
(the velocity readings are not trusted: decisions 11-13 01:5x). ff is the feedforward effort the runner sends.

Because the output is clipped, the time the demand exceeds a level is the evidence of saturation: over_time_s reads the
demand, at_limit_s reads the output.
"""

import math

import numpy as np

ARM_KP_NM_PER_RAD = 80.0
ARM_KD_NM_S_PER_RAD = 5.0
TORQUE_LIMIT_NM = 2.94
TORQUE_LEVELS_NM = (0.98, 1.96, 2.94)
MODEL_LABEL = "modelled, not measured"


def arm_gains(left_kp=None):
    """The arms' drive gains for an episode (design 1.4, 5.9): the right arm always at ARM_KP_NM_PER_RAD and ARM_KD_NM_S_PER_RAD; the left arm at
    left_kp. None or an empty string is the default: the switch is off, the arms keep the asset's own 80 and 5, and nothing is set in the
    simulator. Any other value is read as a float and must be positive and finite. kd scales with the square root of kp, so the drive's damping
    ratio stays the default's: kd = ARM_KD * sqrt(kp / ARM_KP), which is 2.5 for kp 20 (the design's left kd).

    Raises:
        ValueError: for a value that is not a positive finite number.
    """
    if left_kp is None or (isinstance(left_kp, str) and left_kp.strip() == ""):
        kp = ARM_KP_NM_PER_RAD
    else:
        try:
            kp = float(left_kp)
        except (TypeError, ValueError) as err:
            raise ValueError(f"the left kp must be a number, not {left_kp!r}") from err
        if not (math.isfinite(kp) and kp > 0.0):
            raise ValueError(f"the left kp must be a positive finite number, not {left_kp!r}")
    kd = ARM_KD_NM_S_PER_RAD * math.sqrt(kp / ARM_KP_NM_PER_RAD)
    return {"left": {"kp": kp, "kd": kd}, "right": {"kp": ARM_KP_NM_PER_RAD, "kd": ARM_KD_NM_S_PER_RAD}}


def gain_fields(gains):
    """The json fields of the drive gains in force, per arm, from arm_gains: kp in N·m/rad and kd in N·m·s/rad, the left arm's and the right arm's.
    They name the values the drive was given, so with the kp 20 switch on the left arm reads 20 and 2.5, not the defaults."""
    return {"kp_N_m_per_rad": {"left": float(gains["left"]["kp"]), "right": float(gains["right"]["kp"])},
            "kd_N_m_s_per_rad": {"left": float(gains["left"]["kd"]), "right": float(gains["right"]["kd"])}}


def modelled_torque(q_target, q, qdot, ff, kp=ARM_KP_NM_PER_RAD, kd=ARM_KD_NM_S_PER_RAD, limit=TORQUE_LIMIT_NM,
                    clamp_covers_ff=True):
    """The drive's demand and its clipped output, per joint.

    clamp_covers_ff=True is the target route: the feedforward sits in the drive target, so the clamp applies to the whole demand
    (PD + FF). clamp_covers_ff=False is the effort route: the feedforward is an effort added on top of the drive, so the clamp
    applies to the PD term alone, the output is the clamped PD term, and the feedforward is not in it.

    Returns:
        tuple: (output, demand), each the shape of the inputs. output is clipped to ±limit.
    """
    pd = kp * (np.asarray(q_target, float) - np.asarray(q, float)) - kd * np.asarray(qdot, float)
    demand = pd + np.asarray(ff, float)
    if clamp_covers_ff:
        return np.clip(demand, -limit, limit), demand
    return np.clip(pd, -limit, limit), demand


def finite_difference(q_now, q_prev, dt):
    """The joint velocity from two positions one physics step apart; zero before the first step."""
    if q_prev is None:
        return np.zeros_like(np.asarray(q_now, float))
    return (np.asarray(q_now, float) - np.asarray(q_prev, float)) / float(dt)


SPIKE_MIN_RUN_STEPS = 2  # a demand above a level for fewer physics steps than this is a one-step spike, not a sustained load


def _steps_in_runs(mask, min_run):
    """Per column, the number of steps that lie in runs of True at least ``min_run`` steps long."""
    m = np.asarray(mask, dtype=bool)
    out = np.zeros(m.shape[1], dtype=np.int64)
    for j in range(m.shape[1]):
        padded = np.concatenate([[False], m[:, j], [False]]).astype(np.int8)
        edges = np.diff(padded)
        lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        out[j] = int(lengths[lengths >= min_run].sum())
    return out


def over_time_s(values, dt, levels=TORQUE_LEVELS_NM, min_run_steps=1):
    """The time, per column, that |values| exceeds each level, counted in runs of at least ``min_run_steps`` steps.

    ``min_run_steps=1`` counts every step above the level (the raw column). ``min_run_steps=SPIKE_MIN_RUN_STEPS`` leaves out
    a one-step spike, so a single step's jump (a finite-difference velocity at a contact release, say) is not read as a
    sustained load.

    Args:
        values (array-like, (steps, joints)): one row per physics step
        dt (float): the physics step [s]
        levels (iterable of float): the levels [N·m]
        min_run_steps (int): the shortest run that counts, in physics steps

    Returns:
        dict: level -> array (joints,) of seconds
    """
    v = np.abs(np.asarray(values, dtype=np.float64))
    return {float(lv): _steps_in_runs(v > lv, min_run_steps) * float(dt) for lv in levels}


def over_time_by_stage(values, step_stage, dt, levels=TORQUE_LEVELS_NM, min_run_steps=1):
    """over_time_s for each stage's physics steps.

    A run is counted inside its stage only: a run that crosses a stage boundary is split between the two stages, so the
    stages do not add up to the whole-episode column when a run crosses a boundary.

    Args:
        values (array-like, (steps, joints)): one row per physics step
        step_stage (array-like, (steps,)): the stage code of each physics step
        dt (float): the physics step [s]
        levels (iterable of float): the levels [N·m]
        min_run_steps (int): the shortest run that counts, in physics steps

    Returns:
        dict: stage code -> (level -> array (joints,) of seconds), in order of appearance
    """
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(step_stage)
    if len(s) != len(v):
        raise ValueError("one stage code per physics step is needed")
    return {int(code): over_time_s(v[s == code], dt, levels, min_run_steps) for code in dict.fromkeys(s.tolist())}


def drive_target_with_ff(q_target, ff, kp=ARM_KP_NM_PER_RAD):
    """The executed drive target that carries the feedforward (variant 4, the total torque limit): q_target + ff / kp.

    With this target the drive's PD term is kp (q_target - q) + ff - kd qdot, the same demand as modelled_torque, and the
    drive's clamp applies to the sum. Sent as an effort instead (the earlier way), the clamp covered the PD term alone
    (probe_drive_semantics, 2026-11-13: S1 holds at -0.018 rad, S2 slides).
    """
    return np.asarray(q_target, dtype=np.float64) + np.asarray(ff, dtype=np.float64) / float(kp)


FF_ROUTES = ("effort", "target")
FF_ROUTE_DEFAULT = "effort"


def resolve_ff_route(value):
    """The feedforward route named by the FF_ROUTE environment variable.

    "effort" (the default when the variable is unset or empty) sends the gravity and knife feedforward as joint efforts. "target"
    folds it into the drive target (drive_target_with_ff). Any other value is refused, so a typo cannot pick a route silently.

    Args:
        value (str or None): the variable's value

    Returns:
        str: "effort" or "target"

    Raises:
        ValueError: the value is not one of the routes
    """
    route = FF_ROUTE_DEFAULT if value is None or not str(value).strip() else str(value).strip()
    if route not in FF_ROUTES:
        raise ValueError(f"FF_ROUTE must be one of {', '.join(FF_ROUTES)}, not {value!r}")
    return route


# What the episode json states about the route. Each text is a fact about the drive. On the effort route the clamp covers the PD
# term alone (probe_drive_semantics, 2026-11-13, verdict P); on the target route it covers PD + FF together (variant 4).
FF_ROUTE_FACTS = {
    "effort": {
        "ff_route": "effort (default): the gravity and knife feedforward are sent as efforts on the arm joints; the drive target is "
                    "the clean target",
        "torque_limit_enforced_on": "PD term clamped by the drive maxForce; the feedforward effort adds on top; the total is not capped",
        "joint_effort_basis": "the arm drives' maxForce, the URDF stall torque 2.94 N·m (user decision 11-12); the clamp covers the PD "
                              "term alone and the feedforward adds on top (verdict P, probe_drive_semantics, commit 6d2b6a3)",
        "torque_formula": "demand = kp (q_target - q) - kd qdot + ff; output = clip(kp (q_target - q) - kd qdot, +-limit), the clamped "
                          "PD term; ff is added on top and not clipped; qdot = finite difference per physics step",
    },
    "target": {
        "ff_route": "target (variant 4): executed target = clean target + ff / kp; effort 0 on the arm joints",
        "torque_limit_enforced_on": "total (PD + FF): the feedforward is folded into the drive target",
        "joint_effort_basis": "the arm drives' maxForce, the URDF stall torque 2.94 N·m (user decision 11-12); the clamp covers PD + FF "
                              "on this route",
        "torque_formula": "demand = kp (q_target - q) - kd qdot + ff; output = clip(demand, +-limit); qdot = finite difference per "
                          "physics step",
    },
}


def at_limit_s(output, dt, limit=TORQUE_LIMIT_NM, tol=1e-6):
    """The time, per column, that the clipped output sits at the limit (saturation)."""
    v = np.abs(np.asarray(output, dtype=np.float64))
    return (v >= limit - tol).sum(axis=0) * float(dt)


# The start settle (P0-7, revised): the arm joints hold their start poses until they stop moving. The start is checked every
# SETTLE_CHECK_STEPS physics steps (after the runner's first SETTLE_MIN_STEPS). It has converged when the largest joint error
# changes by less than SETTLE_CHANGE_DEG between each pair of the last SETTLE_MIN_CHECKS checks, the last step's
# finite-difference joint speed is under SETTLE_VELOCITY_DEG_S on every joint, and the last demand is under the stall limit.
# The residual error that a converged start keeps is what the feedforward leaves; kp times it estimates the feedforward error.
# The runner refuses a converged start whose residual is above SETTLE_RESIDUAL_BOUND_DEG. That bound is a guard, about three
# times the 0.35 degree seen on right joint 3 in _smoke_p0b, not a physical limit.
SETTLE_CHECK_STEPS = 30
SETTLE_MIN_CHECKS = 3
SETTLE_CHANGE_DEG = 0.02
SETTLE_VELOCITY_DEG_S = 0.05
SETTLE_RESIDUAL_BOUND_DEG = 1.0


def settle_check(positions_deg, target_deg, dt, last_demand, kp=ARM_KP_NM_PER_RAD, limit=TORQUE_LIMIT_NM,
                 first_check=60, check_steps=SETTLE_CHECK_STEPS, n_checks=SETTLE_MIN_CHECKS,
                 change_deg=SETTLE_CHANGE_DEG, velocity_deg_s=SETTLE_VELOCITY_DEG_S):
    """Whether the start has converged, and the residual error it keeps (P0-7, revised).

    Args:
        positions_deg (array-like, (n + 1, joints)): joint positions in degrees; row 0 is the start, row k the state after
            physics step k
        target_deg (array-like, (joints,)): the start targets in degrees
        dt (float): the physics step [s]
        last_demand (array-like, (joints,)): the drive model's demand of the last physics step [N·m]
        kp (float, or one value per joint, left then right, when the arms' stiffnesses differ): the drive stiffness [N·m/rad], for the
            feedforward error estimate; a per-joint array gives the same numbers as the scalar when every entry is the same
        limit (float): the stall limit [N·m]
        first_check (int): the first step at which the start is checked
        check_steps (int): the spacing of the checks [physics steps]
        n_checks (int): how many of the latest checks must agree
        change_deg (float): the largest change of the largest error between consecutive checks [degrees]
        velocity_deg_s (float): the largest finite-difference joint speed in the last step [degrees per second]

    Returns:
        dict: converged; the three tests (change_ok, velocity_ok, demand_ok) and the failed ones; the numbers behind them;
        the residual (target - position, degrees, signed); and kp times the residual (N·m, the feedforward error estimate).
    """
    q = np.asarray(positions_deg, dtype=np.float64)
    tgt = np.asarray(target_deg, dtype=np.float64)
    n = len(q) - 1
    residual = tgt - q[n]
    demand = np.abs(np.asarray(last_demand, dtype=np.float64))
    out = {"step": n,
           "residual_deg": [round(float(v), 5) for v in residual],
           "residual_pd_nm": [round(float(v), 5) for v in kp * np.radians(residual)],
           "residual_max_deg": round(float(np.abs(residual).max()), 5),
           "demand_last_max_N_m": round(float(demand.max()), 4)}
    demand_ok = bool(float(demand.max()) < float(limit))
    first_full = first_check + (n_checks - 1) * check_steps
    if n < first_full:
        out.update(converged=False, failed=["checks"], change_ok=False, velocity_ok=False, demand_ok=demand_ok,
                   reason=f"fewer than {n_checks} checks so far (step {n}; the first full set ends at step {first_full})")
        return out
    idx = [n - k * check_steps for k in range(n_checks - 1, -1, -1)]
    errs = [float(np.abs(tgt - q[i]).max()) for i in idx]
    changes = [abs(b - a) for a, b in zip(errs, errs[1:])]
    vel = np.abs(q[n] - q[n - 1]) / float(dt)
    change_ok = bool(max(changes) < change_deg)
    velocity_ok = bool(float(vel.max()) < velocity_deg_s)
    failed = [name for name, ok in (("change", change_ok), ("velocity", velocity_ok), ("demand", demand_ok)) if not ok]
    out.update(converged=not failed, failed=failed, change_ok=change_ok, velocity_ok=velocity_ok, demand_ok=demand_ok,
               reason="converged" if not failed else "not yet: " + ", ".join(failed),
               checks_max_error_deg=[round(e, 5) for e in errs], last_change_deg=round(max(changes), 5),
               velocity_last_deg_s=round(float(vel.max()), 5))
    return out
