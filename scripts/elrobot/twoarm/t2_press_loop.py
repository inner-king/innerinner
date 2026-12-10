# SPDX-License-Identifier: Apache-2.0
"""The T2 press's per-tick call (W5-2): the controller's command becomes the left arm's joints, and the plate's pose at every physics step.

One tick, in order: the previous tick's 12 physics steps give the observation (t2_runtime.build_obs, reading their rest reasons and
the plate's reaction); press_control_mpm.step turns it into the next command (a plate height h_mm); press_poses.command_joints solves
the left arm for that height; the left joints move from the previous tick's to this tick's over the 12 physics steps; and the plate's
pose at each step is the left hand's tool pose through t2_runtime.plate_pose_from_tool. Everything is in the rig frame (the layout's),
where the plate's underside centre at the layout's press pose is the layout's press point. The poses are in the rig frame: the live
runner's coupling takes the kitchen frame (sim_from_world), so the runner moves them with RigKitchen first, as t2_step_loop says.

This module makes the calls; the knife and the plate reach the coupling through t2_step_loop, which takes the plate's poses as an argument.

Two rules, each stated once here and enforced in code:
  * The frame. The depth is the plate's underside below the tofu's top, so the plate poses and the top must be in one frame. ``tick_observation``
    takes the frame as a required argument ("rig" or "kitchen"); the top is the rig's, or the kitchen's (the rig's shifted by RigKitchen.t).
    A live run's plate poses are in the kitchen (the coupling's frame), so it passes frame="kitchen" with the kitchen's top.
  * The depth's source. The depth is read from the plate poses that the coupling was given (observation_poses, OBSERVED_POSE_SOURCE). In a live
    run those are the measured plate poses (the PhysX left jaws). The commanded poses (from the joints of the command) are for the CPU rehearsal
    only. The measured choice is the one the press band's check (d_press +- 0.2 mm) judges, since the commanded plate lags the solver's
    (PD lag: 2.56 mm at R3b's end on the right knife).
The side correction is zero: press_control_mpm has no side correction (the T1 controller in press_control.py does; T2 does not use it),
so press_command's side is (0, 0) unless a caller gives one.
"""

from dataclasses import dataclass

import numpy as np

import arm_ik as ik
import press_control_mpm as pcm
import press_poses as pp
import t2_runtime as R

PHYSICS_STEPS = pcm.STEPS_PER_TICK  # 12 physics steps a tick (the record's KNIFE_STEPS_PER_TICK)


@dataclass(frozen=True)
class PressRig:
    """What the press needs from the layout: the robot, the plate's frame, the tool goal at the press pose (rig frame), the hand's
    rotation there, and the layout's press point (the plate's underside centre at that pose)."""

    robot: object
    frame: object  # t2_runtime.PlateFrame
    goal_tool_m: np.ndarray  # (3,) the tool point at the press pose, rig frame [m]
    R_goal: np.ndarray  # (3, 3) the hand's rotation at the press pose
    press_point_m: np.ndarray  # (3,) the layout's press point [m]
    first_top_z_m: float  # the tofu's top before the press, rig frame [m]
    kitchen_t: object = None  # (3,) the rig's origin in the kitchen [m] (RigKitchen.t), when the live kitchen frame is used
    first_top_z_kitchen_m: float = None  # the same top in the kitchen frame: first_top_z_m + kitchen_t[2]


def make_press_rig(robot, layout, kitchen_t=None):
    """The press rig from the pinned layout: the calibration is the layout's press pose itself (t2_runtime.calibrate_plate_frame).

    Args:
        kitchen_t: the rig's origin in the kitchen (a RigKitchen or its (3,) t). Needed for frame="kitchen"; None leaves it out.
    """
    q = np.asarray(layout["left_press"]["q_left_press"], dtype=float)
    p_h, R_h = ik.hand_pose(robot, q, "left")
    top_rig = float(layout["tofu"]["top_z_m"])
    t = None if kitchen_t is None else np.asarray(getattr(kitchen_t, "t", kitchen_t), dtype=float).reshape(3)
    return PressRig(robot=robot, frame=R.calibrate_plate_frame(robot, layout),
                    goal_tool_m=np.asarray(p_h, dtype=float) + ik.BASE_WORLD_M["left"], R_goal=np.asarray(R_h, dtype=float),
                    press_point_m=np.asarray(layout["left_press"]["press_point_world_m"], dtype=float),
                    first_top_z_m=top_rig, kitchen_t=t,
                    first_top_z_kitchen_m=None if t is None else top_rig + float(t[2]))


def shift_plate_pose(pose, t):
    """A plate pose moved into the kitchen by the rig's origin t (the turn is zero, so the yaw is unchanged)."""
    return R.PlatePose(np.asarray(pose.centre, dtype=float) + np.asarray(t, dtype=float).reshape(3), float(pose.yaw))


OBSERVED_POSE_SOURCE = "measured"  # the live run: the poses the coupling was given (measured); "commanded" only for the CPU rehearsal


def observation_poses(source, measured_poses, commanded_poses):
    """The plate poses the controller reads its depth from: the ones the coupling was given (the measured ones, live), or the commanded
    ones (the CPU rehearsal). The live runner passes OBSERVED_POSE_SOURCE and the poses it gave the coupling."""
    if source == "measured":
        return list(measured_poses)
    if source == "commanded":
        return list(commanded_poses)
    raise ValueError(f"the depth's pose source is 'measured' or 'commanded', not {source!r}")


def plate_pose_at(rig, q_left):
    """The plate's pose (PlatePose, rig frame) for the left arm at q_left (7,): its tool pose through the plate frame."""
    p_h, R_h = ik.hand_pose(rig.robot, np.asarray(q_left, dtype=float), "left")
    return R.plate_pose_from_tool(rig.frame, np.asarray(p_h, dtype=float) + ik.BASE_WORLD_M["left"], R_h)


def tick_plate_poses(rig, q_from, q_to):
    """The plate's pose at each of the tick's 12 physics steps: the left joints interpolated as the runner does, the step s at
    q_from + (s / 12)(q_to - q_from), the last step at q_to. Returns (poses, joints): lists of 12 PlatePose and of 12 (7,) arrays."""
    q0, q1 = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    joints = [q0 + (s / PHYSICS_STEPS) * (q1 - q0) for s in range(1, PHYSICS_STEPS + 1)]
    return [plate_pose_at(rig, q) for q in joints], joints


FRAMES = ("rig", "kitchen")


def tick_observation(steps, plate_poses, rig, frame):
    """The controller's observation for the tick the steps and poses belong to: the rest reasons and the reaction from the coupling's
    steps, and the plate's bottom depth below the tofu's top (t2_runtime.build_obs).

    Args:
        steps: the coupling's results for the tick (12).
        plate_poses: the tick's 12 plate poses, in the frame named by ``frame``.
        rig: the PressRig.
        frame: "rig" or "kitchen" (required: the top is taken in the same frame as the poses; a mismatch is 71 mm).

    Raises:
        ValueError: frame is not "rig" or "kitchen", or "kitchen" without the rig's kitchen origin.
    """
    if frame == "rig":
        top = rig.first_top_z_m
    elif frame == "kitchen":
        if rig.first_top_z_kitchen_m is None:
            raise ValueError("frame='kitchen' needs the rig's kitchen origin (make_press_rig(..., kitchen_t=...))")
        top = rig.first_top_z_kitchen_m
    else:
        raise ValueError(f"frame must be one of {FRAMES}, not {frame!r}")
    bottoms = [float(p.centre[2]) for p in plate_poses]
    return R.build_obs(steps, bottoms, top)


@dataclass(frozen=True)
class CommandResult:
    """One press command: the controller's state and command, the left joints it implies, and the solve's residuals."""

    state: object
    command: object
    q_left: np.ndarray
    residual_mm: float
    residual_rad: float
    missed: bool


def press_command(rig, state, obs, plan, q_prev, side_xy_mm=(0.0, 0.0)):
    """One press tick's call: the observation in, the controller's next state and command out, and the left joints for the command.

    Args:
        rig: the PressRig.
        state, obs: the controller's State and this tick's Obs (tick_observation).
        plan: the controller's Plan.
        q_prev: the left joints the arm has now (the solve starts there).
        side_xy_mm: the side correction (x, y) in mm: zero, as press_control_mpm has none.

    Returns:
        CommandResult. ``missed`` is True when the solve missed its press check (command_missed): the episode then stops before its tick.
    """
    st, cmd = pcm.step(state, obs, plan)
    q, r_mm, r_rad = pp.command_joints(rig.robot, q_prev, rig.goal_tool_m, rig.R_goal, cmd.h_mm, side_xy_mm)
    return CommandResult(state=st, command=cmd, q_left=q, residual_mm=r_mm, residual_rad=r_rad,
                         missed=pp.command_missed(r_mm, r_rad))


PRESS_GUARD_STOP = "press_tick_cap"  # the episode's stop when the press loop reaches its tick cap without ending (T1's guard, kept)


@dataclass(frozen=True)
class PressEnd:
    """The press's end, for the episode: whether it has ended, why the episode stops (None when it goes on), where that came from, the gate's
    report when the press reached its gate, and the left joints the press holds (the last command)."""

    ended: bool
    stopped: object
    source: object
    gate: object
    q_hold: np.ndarray


def press_end(state, plan, q_last, cap_hit=False):
    """What the press's end does to the episode (T1's 'press phase end' block, in T2 terms).

    The controller sets its failure at GATE when the gate does not pass (press_force_out_of_range), so the episode stops there with source
    "gate"; a failure before GATE is the controller's own ("controller"). A press that passes at GATE goes on. If the loop reached its tick
    cap without the press ending, the episode stops with PRESS_GUARD_STOP, source "guard". q_hold is a copy of the last left command.
    """
    q_hold = np.array(q_last, dtype=float, copy=True)
    gate = pcm.gate_report(state.gate_steps, plan, state.f_touch_n) if state.stage == "GATE" else None
    if state.failure is not None:
        return PressEnd(ended=True, stopped=state.failure, source="gate" if state.stage == "GATE" else "controller", gate=gate, q_hold=q_hold)
    if state.stage == "GATE":
        return PressEnd(ended=True, stopped=None, source=None, gate=gate, q_hold=q_hold)
    if cap_hit:
        return PressEnd(ended=False, stopped=PRESS_GUARD_STOP, source="guard", gate=None, q_hold=q_hold)
    return PressEnd(ended=False, stopped=None, source=None, gate=None, q_hold=q_hold)
