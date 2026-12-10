# SPDX-License-Identifier: Apache-2.0
"""The T2 physics-step loop with the knife injected (W5-2): one coupling call per physics step, and the start-of-run board-plane check.

The knife's pose is an argument (``knife_pose_fn(step) -> (pos, quat_xyzw)``), and so is the plate's (``plate_pose_fn(step) ->
PlatePose``, required when the coupling has a plate, as TwoToolCoupling.step says). Both are in the frame that the coupling's
``sim_from_world`` takes. In the live runner that frame is the kitchen's, read from the OG scene; the layout's rig poses from
``knife_link_poses`` must first move to the kitchen with RigKitchen, or be used with a solver frame built from the rig's board top.
Mixing the two gives a 71 mm error. The real knife is
coder 1's t2_knife_geometry (not merged yet); the loop does not build it.

The begin_cut flag is set on every physics step from t2_knife_path.begin_cut_flags, never None: the coupling's automatic rule would begin
the cut at R2b. The coupling is anything with ``step(dt, pos, quat, begin_cut=, plate_pose=)`` (TwoToolCoupling, or a test double).
The OG wrapper (og_two_tool_cosim) keeps its flag in an attribute that it clears after each step, so an adapter there sets it every step.
"""

import numpy as np

import t2_knife_path as K

PHYSICS_DT_S = K.DT_S / K.STEPS_PER_TICK  # one tick is 0.1 s, twelve physics steps (the record's KNIFE_STEPS_PER_TICK)
BOARD_PLANE_TOL_M = 1e-4  # 0.1 mm: the live board top must map onto the solver's board plane within this


class LoopError(RuntimeError):
    """The start-of-run board plane is off, or the loop was given something it cannot run."""


def run_steps(coupling, names, knife_pose_fn, *, dt=PHYSICS_DT_S, plate_pose_fn=None, steps_per_tick=K.STEPS_PER_TICK):
    """Runs the coupling over every physics step of the plan, with the knife and the plate injected.

    Args:
        coupling: an object with ``step(dt, pos, quat, begin_cut=, plate_pose=)``.
        names: the phase name of every tick of the episode (the plan's names).
        knife_pose_fn: called as knife_pose_fn(step) for steps 1..N (N = ticks x steps_per_tick); returns (pos (3,), quat XYZW (4,)).
        dt: the physics step [s].
        plate_pose_fn: called as plate_pose_fn(step); its value is passed as plate_pose. None passes None (a knife-only coupling).
        steps_per_tick: physics steps per tick.

    Returns:
        list of the coupling's results, one per physics step, in step order.
    """
    flags = K.begin_cut_flags(names, steps_per_tick)
    out = []
    for step, begin in enumerate(flags, start=1):
        pos, quat = knife_pose_fn(step)
        plate = None if plate_pose_fn is None else plate_pose_fn(step)
        out.append(coupling.step(dt, np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), begin_cut=begin, plate_pose=plate))
    return out


def run_tick(coupling, history, tick_name, knife_pose_fn, *, dt=PHYSICS_DT_S, plate_pose_fn=None, steps_per_tick=K.STEPS_PER_TICK):
    """One tick at runtime: its twelve physics steps, with begin_cut from K.tick_flags over the ticks already run (``history``, their
    names in order) and this tick's name. The steps are numbered from the episode's first tick. The caller appends ``tick_name`` to
    ``history`` after the call."""
    flags = K.tick_flags(history, tick_name, steps_per_tick)
    base = len(history) * steps_per_tick
    out = []
    for s, begin in enumerate(flags, start=1):
        step = base + s
        pos, quat = knife_pose_fn(step)
        plate = None if plate_pose_fn is None else plate_pose_fn(step)
        out.append(coupling.step(dt, np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), begin_cut=begin, plate_pose=plate))
    return out


def observed_begin_steps(results):
    """The physics steps (1-based, as the record counts them) at which the coupling says a cut began: the steps whose result has
    ``cut`` set (CouplingStep.cut, the index of the cut it began). An empty list means no cut began."""
    return [i for i, r in enumerate(results, start=1) if getattr(r, "cut", None) is not None]


def board_plane_error_m(frame_solver_from_kitchen, live_top_kitchen_z_m, block_min_z_m):
    """The solver's z of the live board top (kitchen frame, measured from the scene) minus the solver's board plane (block_min z).

    Args:
        frame_solver_from_kitchen: the 4x4 map (t2_runtime.solver_frame with the kitchen's board top).
        live_top_kitchen_z_m: the board's top z in the kitchen [m], as the live scene reports it.
        block_min_z_m: the solver block's lower z (sim.block_min[2]).

    Returns:
        the error [m]: zero when the live top sits on the solver's board plane; positive when the live top is above that plane.
    """
    p = np.array([[0.0, 0.0, float(live_top_kitchen_z_m)]])
    S = np.asarray(frame_solver_from_kitchen, dtype=float)
    z = (p @ S[:3, :3].T + S[:3, 3])[0, 2]
    return float(z - block_min_z_m)


def assert_board_plane(frame_solver_from_kitchen, live_top_kitchen_z_m, block_min_z_m, tol_m=BOARD_PLANE_TOL_M):
    """Refuses the run when the live board top does not map onto the solver's board plane within tol_m (0.1 mm)."""
    err = board_plane_error_m(frame_solver_from_kitchen, live_top_kitchen_z_m, block_min_z_m)
    if not abs(err) <= tol_m:
        raise LoopError(f"the live board top maps {err * 1000:.4f} mm off the solver's board plane (limit {tol_m * 1000:.2f} mm): the run "
                        "does not start")
    return err
