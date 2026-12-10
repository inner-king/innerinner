# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pure parts of the T2 runner (W5-1, coder 1, 2026-11-15): the frames, the boxes, the press plate's pose from the hand,
the observation the controller reads, and the facts' blow-up records. No simulator is imported (no omnigibson, pxr or warp), so
the episode runner (episode_t2.py, W5-2) can call these in any environment.

Frames, all in metres, z up.

* The rig (the robot's frame, layout.json): x right, y forward, z up; the arms' bases at x = -0.10 (left) and +0.10 (right);
  the board's top at z = -0.06 (layout t2_candidate.board_top_z_rig_m).
* The kitchen (the scene's frame, cart_D020.json): the rig placed at (tx, base_y, cart_top_z + 0.07104); the cart's top is at
  kitchen z 0, and the rig's z 0 is the top of the pedestals, 71.04 mm above it. Theta is 0: the kitchen is the rig shifted.
* The solver (MPMCuttingSim): the food's box starts at ``block_min``, with its board plane at z = ``block_min[2]`` (sim.board_z).
  ``solver_frame`` maps the kitchen into it. Its x is the tofu's u (the 91.8 mm side along the blade: world x at yaw 0), its y the
  v (the 96.3 mm side, along the slices), its z up from the board. Its rotation is a turn about z, so ``R[2, 2] = 1``, and
  ``sim_from_world`` (cosim.KnifeCoupling) is that map. The convention is read from the layout, not from the policy runner: the
  tofu's u is the blade's axis (the layout's "91.8 mm side along knife x", knife.tofu_centre_at_knife_x_m), and the blade's edge runs
  along solver x, as ``real2sim.cook_stroke`` drives its knife lengthwise along x. P3 puts its food's long side along the blade, which
  is the same axis; the T2 block is 91.8 mm along x, 96.3 mm along y.

The layout's stale keys (t2_candidate.stale_t1_keys) hold T1 numbers, and every read here goes through ``layout_get``, which
refuses them.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import arm_ik as ik
import press_control_mpm as pcm
import press_poses as pp
from simfoundry.cutting.og_two_tool_cosim import press_reaction_z, rest_reasons
from simfoundry.cutting.two_tool_cosim import PlatePose

#: The pedestals under the rig's arms: 71.04 mm, from the cart's top to the rig's z 0 (the coordinator's 11-15 decision).
PEDESTAL_HEIGHT_M = 0.07104
#: A pedestal, from its base point (the rig's base x, y 0): x ±50 mm, y -10.7 to +56.6 mm (the coordinator's decision).
PEDESTAL_X_HALF_M = 0.050
PEDESTAL_Y_RANGE_M = (-0.0107, 0.0566)
#: The board's top in the kitchen as P3 measured it (setup.json board_top_m, 11.044 mm). The rig placement gives -0.06 + 0.07104 =
#: 0.01104, 4 µm lower; the solver's board plane uses this one (DESIGN_tofu_T2 section 6), and the test pins the difference.
BOARD_TOP_P3_KITCHEN_M = 0.011044
#: The layout field that lists the keys holding T1 numbers (its t2_candidate block).
LAYOUT_STALE_FIELD = "stale_t1_keys"

#: The reason the runner records when the coupler's pose check stopped the episode (the contract's sim_blown_reason).
POSE_ERROR_REASON = "pose_error"
#: The tools a pose error can name, knife first (the coupler reads the knife first).
POSE_TOOLS = ("knife", "plate")
#: The coupler's blow-up reasons, as TwoToolCoupling records them (two_tool_cosim.TwoToolCoupling.blown_reasons).
COUPLER_BLOWN_REASONS = ("nonfinite_wrench", "force_over_10x_cap", "nonfinite_plate", "wall_band", "nonfinite_particles")


class LayoutKeyError(KeyError):
    """A read of a key the T2 runner must not use: the layout holds T1 numbers under it (t2_candidate.stale_t1_keys)."""


def layout_get(layout, dotted):
    """The value at ``dotted`` (e.g. "left_press.press_point_world_m") in a layout dict, refusing the stale T1 keys.

    A key is stale when it is one of t2_candidate.stale_t1_keys or lies under one of them ("randomisation.definition_B.x"); a key
    that only starts with the same letters ("left_press.press_point_world_m" under "left_press.press") is not.
    """
    stale = layout.get("t2_candidate", {}).get(LAYOUT_STALE_FIELD, [])
    for key in stale:
        if dotted == key or dotted.startswith(key + "."):
            raise LayoutKeyError(f"{dotted} holds a T1 value (stale under {key}); the T2 runner must not read it")
    node = layout
    for part in dotted.split("."):
        node = node[part]
    return node


# -- 1. the rig in the kitchen ---------------------------------------------------------------


def load_cart(cart):
    """The cart's placement as a dict: ``cart`` is that dict or the path of cart_D020.json."""
    if isinstance(cart, dict):
        return cart
    return json.loads(Path(cart).read_text())


@dataclass(frozen=True)
class RigKitchen:
    """The rig placed in the kitchen: a shift by ``t`` (kitchen = rig + t), with no turn (theta 0).

    Attributes:
        t: (3,) the rig's origin in the kitchen [m].
    """

    t: np.ndarray

    @classmethod
    def from_cart(cls, cart):
        """The placement from the cart file: (tx, base_y, cart_top_z + 0.07104), the coordinator's rig placement."""
        c = load_cart(cart)
        return cls(np.array([float(c["tx"]), float(c["base_y"]), float(c["cart_top_z"]) + PEDESTAL_HEIGHT_M]))

    def point(self, p_rig):
        """A point (3,) or points (N, 3) in the rig, in the kitchen."""
        return np.asarray(p_rig, dtype=float) + self.t

    def point_to_rig(self, p_kitchen):
        """The inverse of ``point``."""
        return np.asarray(p_kitchen, dtype=float) - self.t

    def pose(self, p_rig, quat_xyzw):
        """A pose in the rig, in the kitchen. The turn is zero, so the quaternion (XYZW) is unchanged."""
        return self.point(p_rig), np.asarray(quat_xyzw, dtype=float).copy()

    def pose_to_rig(self, p_kitchen, quat_xyzw):
        return self.point_to_rig(p_kitchen), np.asarray(quat_xyzw, dtype=float).copy()


def kitchen_boxes(cart, layout):
    """The static boxes that hold the rig's pedestals and the cart, in the kitchen frame, with collision on.

    Each box is a dict with its name, its centre and size [m] and the file keys it came from. The two pedestals stand on the cart's top
    (kitchen z 0) and reach the rig's z 0; each is centred on its arm's base, x ±50 mm, y -10.7 to +56.6 mm from the base point. The
    cart is the cart file's x, y and z ranges as they are.

    Raises:
        ValueError: if the layout's board top is not below the rig's z 0 (the pedestals then do not carry the board).
    """
    c = load_cart(cart)
    rig = RigKitchen.from_cart(c)
    board_rig = float(layout_get(layout, "t2_candidate.board_top_z_rig_m"))
    if not board_rig < 0.0:
        raise ValueError(f"the board top {board_rig} m in the rig is not below the rig's z 0, the pedestals' top")
    boxes = []

    def add(name, lo, hi, source):
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        boxes.append(dict(name=name, centre_m=[float(v) for v in 0.5 * (lo + hi)],
                          size_m=[float(v) for v in hi - lo], collision=True, source=source))

    cart_x = sorted(float(v) for v in c["cart_x"])
    cart_y = sorted(float(v) for v in (c["cart_front_y"], c["cart_back_y"]))
    cart_z = sorted(float(v) for v in (c["cart_floor_z"], c["cart_top_z"]))
    add("cart", (cart_x[0], cart_y[0], cart_z[0]), (cart_x[1], cart_y[1], cart_z[1]),
        {"cart_x": "cart_x", "cart_front_y": "cart_front_y", "cart_back_y": "cart_back_y",
         "cart_floor_z": "cart_floor_z", "cart_top_z": "cart_top_z"})
    for side in ("left", "right"):
        bx = rig.t[0] + float(ik.BASE_WORLD_M[side][0])
        y0, y1 = PEDESTAL_Y_RANGE_M
        lo = (bx - PEDESTAL_X_HALF_M, rig.t[1] + y0, float(c["cart_top_z"]))
        hi = (bx + PEDESTAL_X_HALF_M, rig.t[1] + y1, float(rig.t[2]))
        add(f"pedestal_{side}", lo, hi, {"base": f"arm_ik.BASE_WORLD_M[{side!r}]", "rig_top": "cart_top_z + 0.07104"})
    return boxes


# -- 2. the press plate's pose from the left hand ---------------------------------------------


@dataclass(frozen=True)
class PlateFrame:
    """The press plate's frame in the left tool's frame, read from the layout's press pose (calibrate_plate_frame).

    Attributes:
        offset_tool: (3,) the contact face's centre in the tool frame [m] (press_poses.patch_offset_tool).
        u_tool: (3,) the plate's u (the 6.0 mm side, along the blade) in the tool frame. It is not a tool axis: the hand leans
            20 degrees, so the layout's u is a tool-frame vector, read at that pose. The plate's yaw is the turn of this vector.
        n_tool: (3,) the face's normal in the tool frame, the world's z at the layout's press pose.
        tofu_yaw_rad: the tofu's yaw in the layout, which the press pose's u is calibrated to [rad].
    """

    offset_tool: np.ndarray
    u_tool: np.ndarray
    n_tool: np.ndarray
    tofu_yaw_rad: float


def calibrate_plate_frame(robot, lay):
    """The plate's frame from the layout's left press pose, the press pose being the calibration.

    The face's u is the world direction at the tofu's yaw (u = (cos yaw, sin yaw, 0)), taken back into the tool frame at the press
    pose, so that at that pose the plate's yaw is the tofu's yaw by construction (the calibration of the yaw). The offset is the T1
    one (press_poses.patch_offset_tool). The face's normal in the tool frame is the world's z, taken the same way.
    """
    R0 = np.asarray(ik.hand_pose(robot, np.asarray(layout_get(lay, "left_press.q_left_press"), dtype=float), "left")[1],
                    dtype=float)
    yaw = math.radians(float(layout_get(lay, "tofu.yaw_deg")))
    u_world = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return PlateFrame(
        offset_tool=np.asarray(pp.patch_offset_tool(robot, lay), dtype=float),
        u_tool=R0.T @ u_world,
        n_tool=R0.T @ np.array([0.0, 0.0, 1.0]),
        tofu_yaw_rad=yaw,
    )


def plate_pose_from_tool(frame, p_tool, R_tool):
    """The plate's underside centre and yaw (a PlatePose, world frame) for a left hand at ``p_tool`` with rotation ``R_tool``.

    The centre is the tool point plus the contact face's offset, turned with the tool (press_poses.patch_point's meaning). The
    yaw is the turn about z of the plate's u, taken from its horizontal direction; a tilted hand is not refused here (see
    face_tilt_rad).
    """
    R = np.asarray(R_tool, dtype=float).reshape(3, 3)
    centre = np.asarray(p_tool, dtype=float).reshape(3) + R @ frame.offset_tool
    u = R @ frame.u_tool
    return PlatePose(centre, math.atan2(float(u[1]), float(u[0])))


#: The press plate's footprint: 6.0 mm along its u (the blade) and 18.8 mm along its v (the slices), the flat jaw tips' ends.
PLATE_HALF_U_M = 3.0e-3
PLATE_HALF_V_M = 9.4e-3


def plate_corners(centre, yaw, half_u=PLATE_HALF_U_M, half_v=PLATE_HALF_V_M):
    """The four corners (4, 3) of a plate's footprint at its underside, in the frame of ``centre``: (-u,-v), (-u,+v), (+u,-v), (+u,+v),
    with u = (cos yaw, sin yaw, 0) and v = u turned +90 degrees about z."""
    c = np.asarray(centre, dtype=float).reshape(3)
    u = np.array([math.cos(float(yaw)), math.sin(float(yaw)), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    return np.array([c + su * half_u * u + sv * half_v * v for su in (-1.0, 1.0) for sv in (-1.0, 1.0)])


def face_tilt_rad(frame, R_tool):
    """The angle [rad] between the contact face's normal and the world's z for this hand rotation: 0 when the face is level.

    The layout's press pose is level (the face is parallel to the top), so 0 there; a tilted input gives the tilt, which the runner
    records. This does not judge the tilt.
    """
    n = np.asarray(R_tool, dtype=float).reshape(3, 3) @ frame.n_tool
    return float(math.acos(min(1.0, abs(float(n[2])) / float(np.linalg.norm(n)))))


# -- 3. the controller's observation ----------------------------------------------------------


def build_obs(steps, plate_bottom_z_m, first_top_z_m):
    """The controller's observation for one tick: the 12 physics steps' reactions, depths and rest reasons.

    Args:
        steps: the ``TwoToolStep`` list ``TwoToolStepCoupler.drain_steps()`` gave for the tick (12 of them).
        plate_bottom_z_m: the plate's underside z [m] in the frame of ``first_top_z_m``: one value for the tick, or one per step.
        first_top_z_m: the food's top surface before the press, in the same frame [m].

    Returns:
        A ``press_control_mpm.Obs``. Its depth is the plate's bottom below that top [mm], positive below it and negative above it, which
        is the W3 definition. A step the solver rested on keeps its NaN reaction, and no reaction is turned into a zero.

    Raises:
        ValueError: if the tick is not 12 steps, or the plate's bottom is neither one value nor one per step.
    """
    steps = list(steps)
    if len(steps) != pcm.STEPS_PER_TICK:
        raise ValueError(f"a tick has {pcm.STEPS_PER_TICK} steps: got {len(steps)}")
    bottoms = np.asarray(plate_bottom_z_m, dtype=float)
    if bottoms.ndim == 0:
        bottoms = np.full(pcm.STEPS_PER_TICK, float(bottoms))
    if bottoms.shape != (pcm.STEPS_PER_TICK,):
        raise ValueError(f"the plate's bottom is one value or one per step: got shape {bottoms.shape}")
    reasons = {"": pcm.REST_MEASURED, "near": pcm.REST_NEAR, "not_near": pcm.REST_NOT_NEAR}
    rest = [reasons[r] for r in rest_reasons(steps)]
    depth = [1e3 * (float(first_top_z_m) - float(b)) for b in bottoms]
    return pcm.Obs(reaction_steps_n=press_reaction_z(steps), depth_steps_mm=depth, rest_steps=rest)


# -- 4. the solver's frame --------------------------------------------------------------------


def solver_frame(tofu_centre_w, tofu_yaw_rad, block_size, block_min, board_top_w=BOARD_TOP_P3_KITCHEN_M):
    """The 4x4 map from the kitchen into the solver (``sim_from_world``), for a food placed at ``tofu_centre_w``.

    The map turns by -yaw about z, so the tofu's u lands on the solver's x; it moves the tofu's centre to the centre of the solver's
    block (``block_min`` + ``block_size`` / 2 in x and y), and its board plane (``board_top_w``) to the solver's board plane
    (``block_min[2]``, the solver's sim.board_z).

    Args:
        tofu_centre_w: (3,) the food's centre in the kitchen [m].
        tofu_yaw_rad: the tofu's yaw in the kitchen [rad].
        block_size: (3,) the food's box in the solver: (u, v, height) [m].
        block_min: (3,) the solver block's lower corner (sim.block_min); block_min[2] is the solver's board plane.
        board_top_w: the board's top, in the same frame as ``tofu_centre_w``. The default (0.011044) is the kitchen's value, so with
            rig coordinates (the layout's, where the board's top is z -0.06) pass board_top_w = -0.06 explicitly: mixing the two puts
            the food 71 mm under the board.
    """
    yaw = float(tofu_yaw_rad)
    c, s = math.cos(-yaw), math.sin(-yaw)
    S = np.eye(4)
    S[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    centre_w = np.asarray(tofu_centre_w, dtype=float).reshape(3)
    block_centre = np.asarray(block_min, dtype=float).reshape(3) + 0.5 * np.asarray(block_size, dtype=float).reshape(3)
    S[:2, 3] = block_centre[:2] - (S[:2, :3] @ centre_w)
    S[2, 3] = float(block_min[2]) - float(board_top_w)
    return S


# -- 5. the facts and the margins --------------------------------------------------------------


MARGIN_SENSES = ("min", "max")


def margins(thresholds_mm, measured_mm, senses):
    """Each thin margin with its threshold, the measured value and the margin: positive while the margin holds.

    ``senses[name]`` says which way the margin holds, and it is required (no default, so that a wrong sign cannot pass unnoticed):
    "min" for a value that must stay at or above its threshold (margin = measured - threshold), "max" for one that must stay at or
    below it (margin = threshold - measured). The thresholds and the measured values come from the caller; none is written here.

    Raises:
        ValueError: if the three dicts do not name the same margins, a sense is neither "min" nor "max", or a measured value is not
            finite.
    """
    names = set(thresholds_mm)
    if names != set(measured_mm) or names != set(senses):
        mismatched = (names ^ set(measured_mm)) | (names ^ set(senses))
        raise ValueError(f"margins need one threshold, one measured value and one sense per name: {sorted(mismatched)}")
    out = {}
    for name in sorted(thresholds_mm):
        t, m, sense = float(thresholds_mm[name]), float(measured_mm[name]), senses[name]
        if sense not in MARGIN_SENSES:
            raise ValueError(f"the sense of {name} is 'min' or 'max', got {sense!r}")
        if not math.isfinite(m):
            raise ValueError(f"the measured value of {name} is not finite")
        margin = (m - t) if sense == "min" else (t - m)
        out[name] = dict(threshold_mm=t, measured_mm=m, sense=sense, margin_mm=margin)
    return out


def _pose_error_record(pose_error, pose_error_steps):
    """The contract's pose_error dict, checked: tool, tools (the knife first), t, after_steps and count."""
    tools = list(pose_error["tools"])
    if not tools or any(t not in POSE_TOOLS for t in tools) or pose_error["tool"] != tools[0]:
        raise ValueError(f"pose_error names tools {tools} and tool {pose_error['tool']!r}: the first tool is the one named")
    t = pose_error["t"]
    after = pose_error["after_steps"]
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)):
        raise ValueError(f"pose_error t must be a finite number: {t!r}")
    if isinstance(after, bool) or not isinstance(after, (int, np.integer)) or int(after) < 0:
        raise ValueError(f"pose_error after_steps must be an int >= 0: {after!r}")
    count = int(pose_error_steps)
    if count < 1:
        raise ValueError("pose_error is set, so pose_error_steps is at least 1")
    return dict(tool=str(pose_error["tool"]), tools=[str(t) for t in tools], t=float(t), after_steps=int(after), count=count)


def check_blown_recorded(facts):
    """Asserts the blow-up is written where the contract wants it.

    A pose_error (the coupler stopped the episode) must come with sim_blown True and sim_blown_reason "pose_error"; a coupler that
    blew (blown_reasons non-empty) must come with sim_blown True. Without either, the facts say nothing about the solver's blow-up.

    Raises:
        AssertionError: when a recorded blow-up is not written as sim_blown True.
    """
    if facts.get("pose_error") is not None:
        if facts.get("sim_blown") is not True:
            raise AssertionError("pose_error is set but sim_blown is not True: the episode's facts would hide the stop")
        if facts.get("sim_blown_reason") != POSE_ERROR_REASON:
            raise AssertionError(f"pose_error is set but sim_blown_reason is {facts.get('sim_blown_reason')!r}")
    if facts.get("blown_reasons") and facts.get("sim_blown") is not True:
        raise AssertionError(f"the coupling blew ({facts['blown_reasons']}) but sim_blown is not True")


def assemble_facts(facts, pose_error=None, pose_error_steps=0, blown=None):
    """The episode's facts with the blow-up written as the contract says (copies ``facts``; the caller's dict is not changed).

    With a ``pose_error`` the facts get sim_blown True, sim_blown_reason "pose_error" and the pose_error record. Without one,
    ``blown`` (the coupling's or the solver's flag) is written as sim_blown. One of the two is required: an episode without sim_blown
    would leave every MPM kind unchecked, so a missing ``blown`` is an error here, not an unchecked fact. The result passes
    ``check_blown_recorded``.

    Raises:
        ValueError: if there is neither a pose_error nor a ``blown`` flag, or the pose_error is malformed.
    """
    out = dict(facts)
    if pose_error is not None:
        out["sim_blown"] = True
        out["sim_blown_reason"] = POSE_ERROR_REASON
        out["pose_error"] = _pose_error_record(pose_error, pose_error_steps)
    elif blown is not None:
        out["sim_blown"] = bool(blown)
    else:
        # The contract wants sim_blown on every episode: an empty one makes every MPM kind unchecked, so the runner must say.
        raise ValueError("the facts need sim_blown: pass pose_error, or blown (True or False) from the coupler or the solver")
    check_blown_recorded(out)
    return out


def blown_counts(records):
    """The batch's blow-ups, split by reason: never merged into one number.

    Each episode counts once for each reason it has: "pose_error" when its pose_error is set (and each tool it names counts in
    ``pose_error_tools``), and each of its coupler ``blown_reasons``. An episode that is blown with no reason is counted in
    ``blown_without_reason``. Each record is checked with ``check_blown_recorded`` first.
    """
    by_reason = {}
    tools = {t: 0 for t in POSE_TOOLS}
    without_reason = 0
    for r in records:
        check_blown_recorded(r)
        reasons = []
        if r.get("pose_error") is not None:
            reasons.append(POSE_ERROR_REASON)
            for t in r["pose_error"]["tools"]:
                tools[t] += 1
        reasons += [str(x) for x in (r.get("blown_reasons") or [])]
        if r.get("sim_blown") is True and not reasons:
            without_reason += 1
        for reason in dict.fromkeys(reasons):
            by_reason[reason] = by_reason.get(reason, 0) + 1
    return dict(episodes=len(records), by_reason=by_reason, pose_error_tools=tools, blown_without_reason=without_reason)


def input_record(asset_records, environment):
    """The input record of an episode: the asset check's records (AssetReport.records) and the input environment
    (asset_identity.capture_input_environment()), side by side, both required."""
    if asset_records is None or environment is None:
        raise ValueError("an input record needs both the asset records and the input environment")
    return dict(asset_identity=asset_records, input_environment=environment)
