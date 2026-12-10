# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The time base of the two-arm episode runners (coder 2, 2026-11-13). Pure: no Isaac, no OmniGibson.

A tick is 0.1 s: the runner steps the physics STEPS_PER_TICK times per tick. Those numbers are read from the simulator
(og.sim.get_physics_dt() and og.sim.get_sim_step_dt()), not written as constants, and the runner refuses a simulator whose
physics is not 120 Hz or whose simulation step is not 1/30 s. The records then state the time base that was run.
"""

TICK_S = 0.1
PHYS_HZ_EXPECTED = 120.0
SIM_STEP_S_EXPECTED = 1.0 / 30.0


def check_time_base(phys_dt_s, sim_dt_s):
    """Check the simulator's steps and return the time base to record.

    Args:
        phys_dt_s (float): og.sim.get_physics_dt() [s]
        sim_dt_s (float): og.sim.get_sim_step_dt() [s]

    Returns:
        dict: physics_hz, physics_dt_s, sim_step_dt_s, steps_per_tick, tick_s

    Raises:
        ValueError: if the physics is not 120 Hz, the simulation step is not 1/30 s, or a tick is not whole physics steps.
    """
    if phys_dt_s <= 0.0 or sim_dt_s <= 0.0:
        raise ValueError(f"non-positive step: physics {phys_dt_s} s, simulation step {sim_dt_s} s")
    hz = 1.0 / phys_dt_s
    if abs(hz - PHYS_HZ_EXPECTED) > 0.5:
        raise ValueError(f"physics runs at {hz:.3f} Hz; the tick needs {PHYS_HZ_EXPECTED:.0f} Hz")
    if abs(sim_dt_s - SIM_STEP_S_EXPECTED) > 1e-6:
        raise ValueError(f"simulation step is {sim_dt_s:.6f} s; the records assume 1/30 s")
    steps = round(TICK_S / phys_dt_s)
    if abs(steps * phys_dt_s - TICK_S) > 1e-9:
        raise ValueError(f"a tick of {TICK_S} s is not a whole number of physics steps at {phys_dt_s} s")
    return {"physics_hz": round(hz, 6), "physics_dt_s": float(phys_dt_s), "sim_step_dt_s": float(sim_dt_s),
            "steps_per_tick": int(steps), "tick_s": TICK_S}


def contact_dt(report_dt_s, phys_dt_s):
    """The time a contact report's impulse is spread over: the report's own dt, or the physics step when the report has none.

    The runner's arm-contact check divides by this; the old code named an undefined constant in the fallback.
    """
    return report_dt_s if report_dt_s > 0.0 else phys_dt_s
