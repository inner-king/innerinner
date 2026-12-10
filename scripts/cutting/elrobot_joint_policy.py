# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's joint policy in the generator (pure: numpy; the run and the server come in).

Each tick the policy server gets the state the training dataset has (dice_to_lerobot.py's ElRobot branch, named by the meta file it
writes) and the cameras, and answers seven joint targets. Until the next tick each physics step commands a point on the straight line
in joint space from the previous target to the new one [hand]; the first previous target is the arm's last command. No inverse
kinematics: the arm takes each step's joints (ElRobotArm.command_joints), and the drive path is the demonstration's. A target outside
the joint limits is cut to them and counted; the change per tick is not limited, and its largest value is recorded.
"""

from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "elrobot_joint_state/v1"
N_JOINTS = 7
FINGERS = (7, 8)  # the tick state's columns: joints 0-6, fingers 7-8, then the hand's position and quaternion
JOINT_COLUMNS = tuple(range(N_JOINTS))
INTERPOLATION = "linear in joint space from the previous target (first: the arm's last command) to the new one over the tick's physics " \
                "steps; the last step is the target itself [hand]"


class MetaError(ValueError):
    """The joint state meta file is missing, not the converter's, or names columns the runner does not know."""


def state_columns(keep_fingers):
    """The tick state's columns of the policy's state: the fingers first when the dataset keeps them, then the seven joints. In this
    order policy_server.py's "the last n entries" is the whole state for either size."""
    return (list(FINGERS) if keep_fingers else []) + list(JOINT_COLUMNS)


def load_meta(path):
    """The meta file dice_to_lerobot.py writes for an ElRobot dataset, checked, with its sha256.

    Raises:
        MetaError: when the file cannot be read, is not that schema, or its columns are not state_columns of its keep_fingers.
    """
    try:
        raw = Path(path).read_bytes()
        meta = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise MetaError(f"{path}: the joint state meta cannot be read ({err})") from err
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
        raise MetaError(f"{path}: not a {SCHEMA} meta file (dice_to_lerobot.py writes it for an ElRobot dataset)")
    keep = meta.get("keep_fingers")
    if not isinstance(keep, bool) or meta.get("state_columns") != state_columns(keep):
        raise MetaError(f"{path}: state_columns {meta.get('state_columns')} are not the columns of keep_fingers {keep!r}")
    return {**meta, "path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def policy_state(tick_state, meta):
    """The policy's state of one tick, in the dataset's columns."""
    return np.asarray(tick_state, dtype=np.float32)[meta["state_columns"]]


def clip_to_limits(q, limits):
    """(q cut to the joint limits (n, 2), whether any joint was cut)."""
    q = np.asarray(q, dtype=float)
    cut = np.clip(q, limits[:, 0], limits[:, 1])
    return cut, bool(np.any(cut != q))


def ramp(previous, target, steps):
    """The commands of a tick's physics steps: previous + (j / steps) (target - previous) for j = 1 .. steps - 1, then the target."""
    previous, target = np.asarray(previous, dtype=float), np.asarray(target, dtype=float)
    return [previous + (j / steps) * (target - previous) for j in range(1, steps)] + [target.copy()]


def read_action(reply):
    """The seven joint targets of the server's reply.

    Raises:
        RuntimeError: when the server refused the request, or the reply is not seven finite numbers.
    """
    if not isinstance(reply, tuple) or len(reply) != 3:
        raise RuntimeError(f"the policy server did not answer an action: {reply!r}")
    q = np.frombuffer(reply[2], dtype=reply[0]).reshape(reply[1]).reshape(-1).astype(float)
    if q.shape != (N_JOINTS,) or not np.all(np.isfinite(q)):
        raise RuntimeError(f"the joint policy answers {N_JOINTS} finite joint targets, got shape {q.shape}")
    return q


MAX_CHUNK_LEN = 256


def read_actions(reply):
    """Unpack either a single (7,) action or a (K, 7) action chunk into a non-empty list of (7,) float arrays.

    Raises:
        RuntimeError: when the server refused the request, or any element is non-finite / wrong shape.
    """
    if not isinstance(reply, tuple) or len(reply) != 3:
        raise RuntimeError(f"the policy server did not answer an action: {reply!r}")
    arr = np.frombuffer(reply[2], dtype=reply[0]).reshape(reply[1]).astype(float)
    if arr.ndim == 1:
        if arr.shape != (N_JOINTS,) or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"the joint policy answers {N_JOINTS} finite joint targets, got shape {arr.shape}")
        return [arr]
    if arr.ndim == 2 and 1 <= arr.shape[0] <= MAX_CHUNK_LEN and arr.shape[1] == N_JOINTS and np.all(np.isfinite(arr)):
        return [arr[i].copy() for i in range(arr.shape[0])]
    raise RuntimeError(f"the joint policy answers ({N_JOINTS},) or (1..{MAX_CHUNK_LEN}, {N_JOINTS}) finite targets, got shape {arr.shape}")


def run_episode(run, conn, meta, limits, ticks, message, gripper, cap=None, cap_tol=0.0):
    """One episode of the joint policy on the generator's run.

    Args:
        run: the EpisodeRun: capture(), step(E, gripper), every, arm (q_last, command_joints, hand_pose), coupler, K_in_E.
        conn: the policy server's connection (reset, then act/chunk requests).
        meta: load_meta's.
        limits: (7, 2) the joint limits [rad].
        ticks: how many ticks the episode has.
        message: message(tick, state) -> the act message (the generator's policy_act_message with its other values).
        gripper: what each step passes as the gripper command.
        cap: the knife height cap in the world [m], or None. A policy command above it is recorded, never cut and never judged.
        cap_tol: how far above the cap still counts as at it [m].

    Returns:
        (the outcome's keys; the arrays for the episode's npz; the cap's record, None without a cap: how many physics steps commanded
        the knife's origin (the forward kinematics of the step's joints, the knife in the hand) above the cap, and by how much at most).
    """
    conn.send({"cmd": "reset"})
    conn.recv()
    run.auto = False
    run.phase = "policy"
    previous = np.asarray(run.arm.q_last, dtype=float).copy()
    clipped, over_steps, over_max, changes, targets = 0, 0, 0.0, [], []
    action_queue = deque()
    for _ in range(ticks):
        tick = run.capture()
        if not action_queue:
            msg = dict(message(tick, policy_state(tick["state"], meta)))
            msg["want_chunk"] = True
            conn.send(msg)
            action_queue.extend(read_actions(conn.recv()))
        target, cut = clip_to_limits(action_queue.popleft(), limits)
        if run.coupler.blown:
            break
        clipped += cut
        changes.append(float(np.abs(target - previous).max()))
        targets.append(target)
        for q in ramp(previous, target, run.every):
            run.arm.command_joints(q)
            E = run.arm.hand_pose(q)
            if cap is not None:
                above = float((E @ run.K_in_E)[2, 3]) - cap
                if above > cap_tol:
                    over_steps += 1
                    over_max = max(over_max, above)
            run.step(E, gripper)
        previous = target
    run.auto = True
    outcome = {"joint_clipped_ticks": int(clipped), "joint_target_change_max_rad": max(changes, default=0.0),
               "policy_ticks": len(targets)}
    arrays = {"policy_target": np.asarray(targets, np.float32).reshape(-1, N_JOINTS),
              "policy_target_change_max_rad": np.asarray(changes, np.float32)}
    record = None if cap is None else {"steps_commanded_over": int(over_steps), "max_commanded_over_mm": round(1e3 * over_max, 3),
                                       "judged": False}
    return outcome, arrays, record
