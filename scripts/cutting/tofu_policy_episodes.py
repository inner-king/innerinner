# SPDX-License-Identifier: Apache-2.0
"""Episodes for a tofu-cutting policy in the co-simulation: scripted demonstrations and open-loop replays.

Builds on scripts/cutting/tofu_og_cut.py (same scene edit, MPM tofu, held knife, IK arm), but one process
runs many episodes. Each episode (seed = episode id) takes a fresh solver block, shifted and turned on the
board by a seeded random amount, with the knife starting from a seeded random pose above the board:

  expert  the cook's stroke (real2sim.cook_stroke) planned on that block, its tilt and descent speed drawn
          per episode, then the knife lifted out;
  blind   the knife commands of one recorded expert episode, replayed whatever the block's pose is (the
          baseline a policy has to beat: it shows how much of the task needs seeing the tofu);
  policy  a trained policy, asked for the next end-effector pose at every tick by a policy server
          (policy_server.py, in its own environment) over a local socket; the arm moves there linearly
          over the tick's physics steps. --action-mode sets how the action is read: under support-log its z
          slot holds ln(h + eps), h the knife edge's lowest point above the solver's board plane, and the hand
          height is solved from it (support_log_target).

Every 1/--policy-hz s the episode records what a policy sees and does: a fixed camera on the board and one
on the hand (RGB), the arm's joints, fingers and end-effector pose (robot base frame), and the end-effector
pose commanded at that tick. At the end the solver judges the cut. Outputs in --out:
  ep_<seed>.npz   images_front, images_wrist (T, H, W, 3) uint8, state (T, 16), cmd (T, 9: position and
                  the first two rotation columns, base frame), block (7: centre, yaw, size; privileged),
                  cmd_steps (N, 4, 4) world end-effector command at every physics step (for blind replays),
                  steps (N, 10) per physics step: t, knife force xyz [N], edge over the board top [mm], tracking
                  error [mm], then the edge's lowest point z, the board top under it, its x, y [m, world]
  ep_<seed>.json  the draw and the outcome, the episode's place in its process, the knife in the hand
  episodes.jsonl  one outcome line per episode

The background: by default the packaged P1 spec replaces the 5c mesh background with a 3DGS splat. The swap is visual
only; collision and physics do not change. The spec's two files, PD_slab4_bg.usdz and align_v4b.json, are not in the
repository. They are read from --visual-background-root, else SIMFOUNDRY_VISUAL_BACKGROUND_ROOT, else
Data/visual_background. --visual-background none runs the old 5c mesh background, and another spec JSON may be given.
The run stops before Isaac Sim starts when a file is missing or the scene is not the one the spec was aligned to
(simfoundry/utils/splat_background.py, docs/BACKGROUND_SWAP.md).

Example (repository root, Isaac Sim boots; see tofu_og_cut.py for the data path):
    PYTHONPATH=$PWD python scripts/cutting/tofu_policy_episodes.py --mode expert --seeds 0 5 --out results/eps
"""

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tofu_og_cut as T  # noqa: E402 - the co-simulation's scene edit, arm and stroke helpers
import elrobot_zcap as ZC  # noqa: E402 - the ElRobot dice's knife height cap and the tofu spot's shift (pure numpy)
import backgrounds as BG  # noqa: E402 - the dice's backgrounds: the plan's six scenes, the removals and the per-run record (pure)
import background_apply as BA  # noqa: E402 - applies each episode's draw to the simulator and reads it back (CPU-checked)
import background_placement as BP  # noqa: E402 - a replaced background's placement file: its checks and the scene dict's edit (pure)
import run_record as RR  # noqa: E402 - the setup.json runner record: the commit, the dirty flag, the generator's sha256 (pure)
from elrobot_timing import PlanBudgetExceeded  # noqa: E402 - the ElRobot dice's plan budget ran out (a pure module; caught in main)
import elrobot_path as PL  # noqa: E402 - the ElRobot's knife motions, planned, retimed and run (pure)
import elrobot_hand as EH  # noqa: E402 - the ElRobot's hand points for the dice clearance (pure; sha-checked on load)
import dice_box_obstacle as DB  # noqa: E402 - the dice's box obstacles (the pedestal), the rule's tools' copy (pure numpy)
import tofu_yaw as TY  # noqa: E402 - the dice's nominal tofu yaw from the rule's yaw file (pure)
import elrobot_knife as EK  # noqa: E402 - the ElRobot's knives, each a bundle of five pins: --knife <key> (pure)
import elrobot_strokes as ES  # noqa: E402 - each knife stroke's depth, place and force, for the outcome (pure numpy)
import elrobot_home as EHOME  # noqa: E402 - the nominal home0 of a sawing run (pure numpy)
import dice_pieces_report as DPR  # noqa: E402 - a piece count that does not follow the solver's bonded pairs, reported only (pure numpy)

from simfoundry.cutting import food_albedo as FA  # noqa: E402
from simfoundry.cutting.cosim import KnifeCoupling, matrix_to_quat_xyzw, pose_from_axes  # noqa: E402
from simfoundry.cutting.knife import CHEF_KNIFE  # noqa: E402
from simfoundry.cutting.materials import PRESETS  # noqa: E402
from simfoundry.cutting.real2sim import OBJECTS_INFO, cook_stroke, fit_food, load_reconstruction  # noqa: E402
from simfoundry.cutting.render import CUT_RGB, tofu_look  # noqa: E402
from simfoundry.cutting.support_height import (  # noqa: E402
    EPS_M,
    hand_z_from_log_height,
    state_with_support,
    support_drop_near_constant,
    support_state_mode,
)
from simfoundry.utils.camera_probe import CameraProbe, camera_attributes, pose_record, probe_arrays  # noqa: E402
from simfoundry.utils.splat_background import packaged_spec_path  # noqa: E402


def draw(seed, a):
    """The episode's random choices, from its seed alone (``--nominal``: none, the cook's own stroke)."""
    if a.nominal:
        return {"shift_m": [0.0, 0.0], "yaw_deg": 0.0, "start_m": [0.0, 0.0, 0.0], "tilt_deg": 30.0, "descend_m_s": 0.08}
    rng = np.random.default_rng(seed)
    return {"shift_m": rng.uniform(-a.shift, a.shift, 2).tolist(),
            "yaw_deg": float(rng.uniform(-a.yaw_deg, a.yaw_deg)),
            "start_m": rng.uniform(-a.start_jitter, a.start_jitter, 3).tolist(),
            "tilt_deg": float(rng.uniform(*a.tilt_deg)),
            "descend_m_s": float(rng.uniform(*a.descend))}


def level_board(rec, scene_reg):
    """Lays the board flat by its own shape, for an asset whose frame is not z-up.

    tofu_og_cut.edit_scene levels a board by keeping only the yaw of its root frame, which assumes the asset's
    z is the board's normal; the LiDAR kitchen's board asset has its normal along a slanted local axis, so that
    stood it on edge. Here the board turns by the smallest rotation that makes its thinnest axis (PCA of its
    vertices) vertical, about its centroid, and drops to rest on z = 0. The reconstruction's board mesh moves
    with it (put_on_board reads it). Returns the new root pose (position, xyzw quaternion).
    """
    board = rec.find("board")
    v = board.mesh.vertices
    c = v.mean(axis=0)
    n = np.linalg.svd(v - c, full_matrices=False)[2][2]
    n = n if n[2] >= 0.0 else -n
    k = np.cross(n, [0.0, 0.0, 1.0])
    sin, cos = np.linalg.norm(k), float(n[2])
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]]) / max(sin, 1e-12)
    R_align = np.eye(3) + sin * K + (1.0 - cos) * K @ K
    v2 = (v - c) @ R_align.T + c
    dz = -v2[:, 2].min()
    board.mesh.vertices = v2 + np.array([0.0, 0.0, dz])
    root = scene_reg[board.name]["root_link"]
    R0 = T.quat_xyzw_to_matrix(np.asarray(root["ori"], float))
    pos = R_align @ (np.asarray(root["pos"], float) - c) + c + np.array([0.0, 0.0, dz])
    return pos, matrix_to_quat_xyzw(R_align @ R0)


def put_on_board(rec, fitted, across, board_z=None):
    """The fitted food moved onto the cutting board: centred on it, bottom on its top, long side along ``across``.

    For a scene whose food lies elsewhere (the LiDAR kitchen's tofu sits in a tray). The board's top is the
    depth model's median height over the board's own mask (real2sim.surface_height), as fit_food measures it
    near the food; the food keeps the size fitted where it lay.
    """
    from simfoundry.cutting.real2sim import surface_height

    board = rec.find("board")
    if board_z is None:
        board_z = surface_height(rec, board.name)
    v = board.mesh.vertices
    c = np.array([*(0.5 * (v[:, :2].min(axis=0) + v[:, :2].max(axis=0))), board_z])
    psi = math.atan2(across[1], across[0])
    L = fitted.placement.block_size
    # FoodPlacement.corner is the box's lower corner in the world turned by -yaw (real2sim.place_food).
    corner = T.rz(-psi) @ c - np.array([0.5 * L[0], 0.5 * L[1], 0.0])
    return replace(fitted, board=board, board_z=board_z, placement=replace(fitted.placement, yaw=psi, corner=corner))


def planar(centre, shift, yaw):
    """World map that turns by ``yaw`` about ``centre`` (vertical axis) and then shifts in the plane."""
    G = np.eye(4)
    G[:3, :3] = T.rz(yaw)
    G[:3, 3] = centre - T.rz(yaw) @ centre + np.array([shift[0], shift[1], 0.0])
    return G


class BoardTop:
    """Height of the board's collider tops under world (x, y): the surface the knife can actually meet.

    The hulls are put in the world once (the board does not move), so any orientation works, including a board
    whose own frame is not z-up. Hull planes are precomputed (og_cosim.hull_top rebuilds them every call).
    """

    def __init__(self, hulls, scale, pos, quat):
        from scipy.spatial import ConvexHull

        p = np.asarray(pos, float)
        R = T.quat_xyzw_to_matrix(np.asarray(quat, float))
        self.planes = []
        for h in hulls:
            w = (np.asarray(h, float) * np.asarray(scale, float)[None, :]) @ R.T + p
            eq = ConvexHull(w).equations
            self.planes.append((eq[eq[:, 2] > 1e-9], eq[eq[:, 2] < -1e-9], eq[np.abs(eq[:, 2]) <= 1e-9]))

    def __call__(self, xy):
        xy = np.asarray(xy, float)[:2]
        top = -np.inf
        for up, down, side in self.planes:
            z_top = (-(up[:, 3] + up[:, :2] @ xy) / up[:, 2]).min()
            z_bot = (-(down[:, 3] + down[:, :2] @ xy) / down[:, 2]).max()
            if z_top >= z_bot and (not len(side) or np.all(side[:, :2] @ xy + side[:, 3] <= 1e-12)):
                top = max(top, z_top)
        return top if np.isfinite(top) else float("nan")


def capped_coupler(base_cls, f_max, m_max):
    """PhysicsStepCoupler whose wrench on the knife is capped: a solver blow-up must not throw the arm around.

    A policy that jerks the knife can make the explicit MPM step diverge (forces of 1e16 N were seen); passed to
    PhysX unchanged, that wrecked the robot and every later episode of the process. Non-finite wrenches are dropped.
    """

    class Capped(base_cls):
        def _post_step(self, dt):
            super()._post_step(dt)
            if self.wrench is None:
                return
            force, point, moment = (np.asarray(w, float) for w in self.wrench)
            if not (np.all(np.isfinite(force)) and np.all(np.isfinite(moment)) and np.all(np.isfinite(point))):
                self.wrench = None
                self.blown = True
                return
            nf, nm = np.linalg.norm(force), np.linalg.norm(moment)
            if nf > f_max or nm > m_max:
                self.blown = self.blown or nf > 10.0 * f_max
                force = force * min(1.0, f_max / max(nf, 1e-12))
                moment = moment * min(1.0, m_max / max(nm, 1e-12))
                self.wrench = (force, point, moment)

    Capped.blown = False
    return Capped


def limit_step(E_prev, E_tgt, max_m, max_deg):
    """The target moved toward from E_prev by at most max_m and max_deg (a policy's jump is cut, not refused)."""
    d = E_tgt[:3, 3] - E_prev[:3, 3]
    n = float(np.linalg.norm(d))
    ang = T.rotation_deg(E_prev[:3, :3], E_tgt[:3, :3])
    s = min(1.0, max_m / max(n, 1e-12), max_deg / max(ang, 1e-12))
    return T.interpolate(E_prev, E_tgt, s) if s < 1.0 else E_tgt


def rot6(R):
    return np.concatenate([R[:3, 0], R[:3, 1]])


def pose9(a):
    """4x4 pose from position and the first two rotation columns (Gram-Schmidt)."""
    a = np.asarray(a, dtype=float)
    b1 = a[3:6] / np.linalg.norm(a[3:6])
    b2 = a[6:9] - (b1 @ a[6:9]) * b1
    b2 /= np.linalg.norm(b2)
    P = np.eye(4)
    P[:3, :3] = np.stack([b1, b2, np.cross(b1, b2)], axis=1)
    P[:3, 3] = a[:3]
    return P


def pack(a):
    """An array as plain types, so the two environments' numpy versions never meet in a pickle."""
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


#: the cameras --cameras may name
CAMERA_NAMES = ("front", "wrist", "top")


class CameraError(ValueError):
    """A --cameras list the generator refuses, before the simulator starts."""


def parse_cameras(text, top_camera):
    """The camera names of --cameras: a comma list of front, wrist and top, in the order given.

    Refused: an empty or unknown name, a name twice, top without --top-camera, --top-camera without top, and a list without wrist
    (the other combinations are not verified yet). front may be left out (a top and wrist run has no front sensor at all).
    """
    names = [n.strip() for n in text.split(",")]
    if any(n == "" for n in names):
        raise CameraError(f"--cameras {text!r}: an empty name")
    unknown = [n for n in names if n not in CAMERA_NAMES]
    if unknown:
        raise CameraError(f"--cameras: unknown camera {unknown[0]!r} (front, wrist, top)")
    if len(set(names)) != len(names):
        raise CameraError(f"--cameras {text!r}: a camera is named twice")
    if "top" in names and not top_camera:
        raise CameraError("--cameras names top, which needs --top-camera")
    if top_camera and "top" not in names:
        raise CameraError("--top-camera is given, so --cameras must name top")
    if "wrist" not in names:
        raise CameraError("--cameras must name wrist (the other combinations are not verified yet)")
    return tuple(names)


def camera_sets(cameras, top_camera):
    """(cam_names, send_cams): the cameras made and recorded, and the cameras the policy is sent, for --cameras (``cameras``, its text or
    None) and --top-camera (``top_camera``, a bool).

    Without --cameras: front and wrist, and top as well with --top-camera; the policy is sent front and wrist only, so a --top-camera run
    does not send its top camera. With --cameras: the names given, and the policy is sent those.
    """
    if cameras is None:
        return ("front", "wrist") + (("top",) if top_camera else ()), ("front", "wrist")
    names = parse_cameras(cameras, top_camera)
    return names, names


def floor_plane_visible(args, visual_bg):
    """Whether OmniGibson's floor plane is drawn (its collision is there either way: isaacsim GroundPlane sets only the prims' visibility).
    The Franka's runs as before: drawn, unless a visual background's spec hides it. The ElRobot's: --floor-plane-visible, which a visual
    background's spec must not contradict.

    Raises:
        SystemExit: the ElRobot's flag and the visual background's spec disagree.
    """
    if getattr(args, "floor_plane_visible", None) is None:
        return True if visual_bg is None else visual_bg.floor_plane_visible
    want = bool(args.floor_plane_visible)
    if visual_bg is not None and bool(visual_bg.floor_plane_visible) != want:
        raise SystemExit(f"refused: --floor-plane-visible {int(want)} but the visual background {visual_bg.name!r} says "
                         f"floor_plane_visible {visual_bg.floor_plane_visible}")
    return want


def floor_plane_record(args):
    """setup.json's and each ElRobot episode's record of the floor plane: {"value": bool, "source": "CLI", "collision": True}."""
    return {"value": bool(args.floor_plane_visible), "source": "CLI", "collision": True}


def skybox_record(args):
    """setup.json's and each ElRobot episode's record of the sky: {"mode": "og" | "neutral", "source": "CLI"}, and for neutral the grey picture's
    record (neutral_sky.write_neutral_sky: file, sha256, grey, luminance, and what the dome read back), which main puts on ``args``."""
    neutral = getattr(args, "neutral_sky_record", None)
    return {"mode": args.skybox, "source": "CLI", **({} if neutral is None else {"neutral": neutral})}


REAL_ASPECT_RENDER_WH = (448, 252)  # exact 16:9 >= policy sizes (304x224 top, 224x224 wrist)


def wrist_render_16_9(args):
    """Whether the wrist camera is rendered at 16:9 (REAL_ASPECT_RENDER_WH) and resized to the policy's size: --render-16-9-resize (top and wrist) or
    --wrist-render-16-9-resize (the wrist alone: the top camera keeps its own file's size, rendered directly, as the previous demonstrations did)."""
    return bool(args.render_16_9_resize or getattr(args, "wrist_render_16_9_resize", False))


def resize_targets_for(args, has_top):
    """The cameras that are rendered at 16:9 and resized, with the size each is resized to: the wrist always (--img x --img), the top (--top-size) only
    with --render-16-9-resize and a top camera file; --wrist-render-16-9-resize leaves the top camera alone."""
    return {"wrist": (args.img, args.img), **({"top": tuple(args.top_size)} if has_top and args.render_16_9_resize else {})}


def resize_rgb_bilinear(img, target_wh):
    """Resize uint8 RGB (H, W, 3) to target_wh=(W_out, H_out) using PIL.Image.Resampling.BILINEAR.

    Matches g5_real_ref_r1 (1280x720 -> 304x224 / 224x224) so simulated 16:9 renders undergo
    the exact same anisotropic resize as real camera frames when --render-16-9-resize is enabled.
    """
    w_out, h_out = int(target_wh[0]), int(target_wh[1])
    if img.shape[1] == w_out and img.shape[0] == h_out:
        return img
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((w_out, h_out), Image.Resampling.BILINEAR), dtype=np.uint8)


def policy_act_message(tick, state, env_state, cuts_done, send_cams=("front", "wrist")):
    """The act message to the policy server. Its video keys are the names of the cameras it is sent (front and wrist unless --cameras
    names others); the list "cameras" is added only when that set is not front and wrist, so the default message is the one the policy
    server has always had (the same keys, the same order, the same bytes)."""
    msg = {"cmd": "act", "state": pack(state), "env_state": pack(env_state)}
    for n in send_cams:
        msg[n] = pack(tick[n])
    if set(send_cams) != {"front", "wrist"}:
        msg["cameras"] = list(send_cams)
    msg["cuts_done"] = int(cuts_done)
    return msg


def support_log_target(base, a9, knife_in_eef, support_z, eps=EPS_M):
    """World hand pose for ``--action-mode support-log``: the policy's x, y and rotation, and the hand height that puts
    the knife edge's lowest point at h = exp(u) - eps above the support, where u is the policy's z slot.

    Why: the z slot holds a log height, not a length, so the hand height has to be solved from it, in world z; that
    needs the base's z axis to be up, so a tilted base is refused rather than solved wrongly.

    Args:
        base: (4, 4) robot base pose in the world, level with its z axis up.
        a9: the policy's 9-vector (position in the base frame, first two rotation columns); a9[2] is u.
        knife_in_eef: (4, 4) knife pose in the hand.
        support_z: the solver board plane's height in the world [m].
        eps: the epsilon of u = ln(h + eps) [m].

    Returns:
        The (4, 4) world hand pose.
    """
    if abs(base[2, 0]) > 1e-6 or abs(base[2, 1]) > 1e-6 or abs(base[2, 2] - 1) > 1e-6:
        raise ValueError("--action-mode support-log needs a level robot base (its z axis up)")
    a = np.array(a9, float)
    u = a[2]
    # provisional: the height is capped at 1 m. exp(u) overflows to inf above u ~ 709, and the NaN pose that follows
    # would take the whole arm with it. --max-step-m (3 cm per tick) already limits the move toward such a target, so
    # the cap changes only the direction of a step toward a point more than 1 m up. Below, h -> -eps is finite already.
    u = min(u, math.log(1.0 + eps))
    a[2] = 0.0
    E = base @ pose9(a)
    E[2, 3] = float(hand_z_from_log_height(E, knife_in_eef, support_z, u, eps))
    return E


# The tick state is the joints (7), the fingers (2), the tip position (3) and its quaternion (4). The hand is the
# last nine, the same columns the converter takes (npz_to_lerobot.STATE_COLS).
HAND_COLS = slice(7, 16)


def policy_state(tick_state, state_dim, support_z=None, drop_near_constant=False):
    """The state the policy server is sent under ``--action-mode support-log``: the hand, with the support plane
    appended when the dataset's state carries it.

    Why the length is checked: the server reads the last n entries of what it is sent, n being the checkpoint's state
    size, so a state longer than the policy expects would give it a joint angle as an input, with no error.

    Args:
        tick_state: the tick's 16-entry state (joints, fingers, tip position, quaternion).
        state_dim: the state length the policy was trained with, from the dataset's meta/support_height.json.
        support_z: the support plane s [m] when the dataset's state carries it, else None.
        drop_near_constant: whether the dataset's state leaves out the two finger entries (its meta's
            drop_near_constant). Why: the converter's --drop-near-constant removes them because their std is 0.0008.

    Returns:
        A float32 vector of length ``state_dim``.

    Raises:
        SystemExit: if the state built here is not ``state_dim`` long.
    """
    st = np.asarray(tick_state, np.float32)[HAND_COLS]
    if drop_near_constant:
        st = st[2:]
    if support_z is not None:
        st = state_with_support(st, support_z)
    if len(st) != state_dim:
        raise SystemExit(f"the policy takes a state of {state_dim} entries but this client builds {len(st)} (the hand, "
                         "or the pose under drop_near_constant, and the support plane under state_support append): "
                         "the dataset's meta does not match")
    return st


class EpisodeRun(T.Run):
    """The co-simulation loop of tofu_og_cut.py, recording policy ticks instead of writing videos."""
    cam_names = ("front", "wrist")  # the cameras a tick records (main's --cameras); instances of a fake run use this too

    def __init__(self, *args, wrist_offset=None, **kw):
        super().__init__(*args, **kw)
        self.rec = None  # list of ticks while an episode records, else None
        self.cmd = None
        self.cmd_steps = None
        self.edge_min = math.inf  # lowest edge point above the board's collider top under it [m]
        self.S = None
        self.W = None
        self.board_z = None
        self.board_top = None
        self.wrist_offset = wrist_offset
        self.auto = True  # record a tick every 1/fps s inside step(); the policy mode captures itself
        self.overview = []  # (t, image) of the wide camera, when there is one
        self.overview_every = 0  # --overview-fps: a wide frame every this many physics steps while recording (0: off)
        self.overview_dir = None
        self.overview_n = 0
        self.tracker = None  # --track-objects
        self.probe = None  # --probe-out: a CameraProbe that saves a tick's segmentation and poses, else None (test only)
        self.probe_seed = None  # the episode's seed, the probe's folder name
        self.knife_in_link = None  # --robot elrobot: the solver's knife frame in the knife body (KNIFE_IN_LINK); None: the body is the frame
        self.edge_knife = CHEF_KNIFE  # the knife whose edge the edge log reads: the solver's (T2_KNIFE for the ElRobot)
        self.mount_check = None  # --robot elrobot: the knife link against its mount, (mm, deg), read each physics step
        self.cam_names = ("front", "wrist")  # the cameras a tick records, one image each, in this order (main's --cameras)
        self.zcap_guard = None  # --robot elrobot: an elrobot_zcap.CapGuard over the episode's commanded knife origins, else None
        self.step_log = None  # --robot elrobot: a StepLog of the episode's physics steps (drift, joints, contacts), else None

    def knife_pose(self):
        # the solver's knife frame (the edge, the hand's drift and the regrasp are measured in it); the body is the frame for the Franka
        K = super().knife_pose()
        return K if self.knife_in_link is None else K @ self.knife_in_link

    def edge_clearance(self, K):
        """The knife's lowest edge point (world m) and the board's top under it, for a knife pose K in the solver's frame (step's K).
        The measured knife and the hand's command go through this one chain."""
        Ks = self.S @ K
        p = pose_from_axes(Ks[:3, 3], Ks[:3, 0], Ks[:3, 1], Ks[:3, 2])
        e = self.W[:3, :3] @ self.edge_knife.lowest_edge_point(p, 100) + self.W[:3, 3]
        return e, float(self.board_top(e[:2]))

    def step(self, E_cmd, gripper, K_cmd=None, extra=None):
        self.cmd = E_cmd  # before the step: Run.step records a tick inside it
        n_rec = len(self.rec) if self.rec is not None else 0
        K = super().step(E_cmd, gripper, K_cmd=K_cmd, extra=extra)
        timing = getattr(self, "timing", None)  # --robot elrobot: the episode's time split (elrobot_timing)
        if timing is not None:
            timing.add("physics_s", self.rows[-1].get("step_wall_s", 0.0))
        if getattr(self.arm, "q_last", None) is not None and self.rows:  # the ElRobot's joint command of this step (no feed-forward)
            self.rows[-1]["q_cmd"] = [float(v) for v in self.arm.q_last]
        if self.rec is not None and len(self.rec) > n_rec and getattr(self.arm, "last_residual", None) is not None:
            # the ElRobot: a tick recorded in this step takes this step's IK residual (ik_over_limit_ticks counts these)
            self.rec[-1]["ik_res_mm"], self.rec[-1]["ik_res_rad"] = self.arm.last_residual
        if self.mount_check is not None:  # the ElRobot's knife against its mount, this physics step (the held item and its maximum)
            mm, deg = self.mount_check()
            self.rows[-1]["mount_drift_mm"], self.rows[-1]["mount_drift_deg"] = mm, deg
        if self.cmd_steps is not None:
            self.cmd_steps.append(np.asarray(E_cmd, np.float32))
        log = getattr(self, "step_log", None)  # a run made without __init__ (a test's fake) has none
        if log is not None:
            log.record(self)
            self.rows[-1]["n_cuts"] = 0 if self.coupler is None else int(self.coupler.coupling.sim.n_cuts)  # the strokes' cut (elrobot_strokes)
        guard = getattr(self, "zcap_guard", None)  # a run made without __init__ (a test's fake) has none
        if guard is not None and getattr(self, "K_in_E", None) is not None:  # the commanded knife origin (move_knife's frame) and the
            guard.track(float((np.asarray(E_cmd, dtype=float) @ self.K_in_E)[2, 3]), self.phase, float(K[2, 3]))  # measured one after
        if self.S is not None:
            e, top = self.edge_clearance(K)
            # x and y too, so a corrected board-top measure (the LiDAR board's is wrong) can be re-applied later
            self.rows[-1]["edge_x"], self.rows[-1]["edge_y"] = float(e[0]), float(e[1])
            self.rows[-1]["edge_z"] = float(e[2])
            self.rows[-1]["top_z"] = float(top)
            if np.isfinite(top):
                self.edge_min = min(self.edge_min, float(e[2] - top))
                self.rows[-1]["clear_mm"] = 1e3 * float(e[2] - top)
            K_in_E = getattr(self, "K_in_E", None)
            if K_in_E is not None:  # the command: the hand's command with the knife in the hand (move_knife's frame), the same chain
                ec, topc = self.edge_clearance(np.asarray(E_cmd, dtype=float) @ K_in_E)
                self.rows[-1]["edge_cmd_x"], self.rows[-1]["edge_cmd_y"] = float(ec[0]), float(ec[1])
                if np.isfinite(topc):
                    self.rows[-1]["clear_cmd_mm"] = 1e3 * float(ec[2] - topc)
        if self.rec is not None and self.overview_every and self.k % self.overview_every == 0:
            self.wide_frame()
        if self.rec is not None and self.tracker is not None:
            self.tracker.step(self.k * self.dt, self.dt, self.k)
        return K

    def wide_frame(self):
        """One wide-camera frame between the policy's ticks (--overview-fps), written at once as a JPEG named by its
        time. The tofu's points are moved to the solver's state first: otherwise they only move at the ticks."""
        import imageio.v2 as imageio

        if self.points is not None:
            x = self.coupler.coupling.sim.positions()
            self.points.update(x @ self.world_from_sim[:3, :3].T + self.world_from_sim[:3, 3])
        self.og.sim.render()
        im = T.np_(self.cams["overview"].get_obs()[0]["rgb"])[:, :, :3].astype(np.uint8)
        imageio.imwrite(self.overview_dir / f"f{self.overview_n:05d}_t{self.k * self.dt:08.3f}.jpg", im, quality=92)
        self.overview_n += 1

    def frame(self):
        if self.rec is not None and self.auto:
            self.capture()

    def cuts_done(self):
        """Cuts finished so far: the cuts the coupling began, less the one under way (its edge has not yet risen back
        out of the food, the coupling not re-armed). The same count a policy-mode episode can be given."""
        if self.coupler is None:
            return 0
        cpl = self.coupler.coupling
        return int(cpl.sim.n_cuts - (0 if cpl.armed else 1))

    def capture(self):
        """Renders the two cameras and records a tick: what the policy sees, and the command now."""
        import torch as th

        t0 = time.perf_counter()
        if self.points is not None:
            x = self.coupler.coupling.sim.positions()
            self.points.update(x @ self.world_from_sim[:3, :3].T + self.world_from_sim[:3, 3])
        E = self.arm.eef()
        C = E @ self.wrist_offset
        self.cams["wrist"].set_position_orientation(position=th.tensor(C[:3, 3], dtype=th.float32),
                                                    orientation=th.tensor(matrix_to_quat_xyzw(C[:3, :3]),
                                                                          dtype=th.float32))
        t1 = time.perf_counter()
        self.og.sim.render()
        t2 = time.perf_counter()
        frames = {}
        for n, c in self.cams.items():  # one read per camera: the rgb, and the segmentation channels when probed
            frames[n] = c.get_obs()
        imgs = {n: T.np_(frames[n][0]["rgb"])[:, :, :3].astype(np.uint8) for n in self.cams}
        resize_targets = getattr(self, "resize_targets", None)
        if resize_targets:
            for n, wh in resize_targets.items():
                if n in imgs:
                    imgs[n] = resize_rgb_bilinear(imgs[n], wh)
        if self.probe is not None and self.probe.wants(len(self.rec)):  # test only: counted before the tick is recorded
            for n in (m for m in ("front", "wrist") if m in frames):
                obs, info = frames[n]
                arrays, seg_info = probe_arrays(obs, info)
                self.probe.save(self.probe_seed, len(self.rec), n, arrays,
                                pose_record(*self.cams[n].get_position_orientation()),
                                camera_attributes(self.cams[n].prim), seg_info)
        Eb = self.arm.base_inv @ E
        Cb = self.arm.base_inv @ self.cmd
        state = np.concatenate([self.arm.joints(), self.arm.fingers(), Eb[:3, 3], matrix_to_quat_xyzw(Eb[:3, :3])])
        if "overview" in imgs:
            self.overview.append((self.k * self.dt, imgs["overview"]))
        self.rec.append({**{n: imgs[n] for n in self.cam_names}, "state": state.astype(np.float32),
                         # the ElRobot only: the joint command of the latest physics step (the demonstration's action is the next tick's)
                         **({"joint_cmd": np.asarray(self.arm.q_last, np.float32).copy()}
                            if getattr(self.arm, "q_last", None) is not None else {}),
                         "cmd": np.concatenate([Cb[:3, 3], rot6(Cb[:3, :3])]).astype(np.float32),
                         "t": self.k * self.dt, "phase": self.phase, "cuts_done": self.cuts_done()})
        self.frame_times.append({"points_s": t1 - t0, "render_s": t2 - t1, "read_s": time.perf_counter() - t2})
        timing = getattr(self, "timing", None)
        if timing is not None:
            timing.add("render_s", self.frame_times[-1]["render_s"] + self.frame_times[-1]["read_s"])
        return self.rec[-1]


class ObjectTracker:
    """--track-objects: chosen scene objects at every physics step while an episode records — pose, velocity, the
    contact force on each from the robot, the knife, the board, the floor and anything else (PhysX contact reports,
    impulse / dt), and every other step the nearest robot link or knife (gap between collision boundary points).
    For "why does the plate move when the knife barely touches it" (2026-10-28); written next to each episode."""

    PARTS = ("robot", "knife", "board", "floor", "other")

    def __init__(self, env, robot, knife, board, names):
        self.objs = []
        for n in names:
            o = env.scene.object_registry("name", n)
            if o is None:  # a category instead of a name
                o = next((x for x in env.scene.objects if getattr(x, "category", None) == n), None)
            if o is None:
                print(f"[eps] track: no object {n}", flush=True)
            else:
                self.objs.append(o)
        self.robot_path, self.knife_path, self.board_path = robot.prim_path, knife.prim_path, board.prim_path
        self.links = [(f"robot:{k}", lk) for k, lk in robot.links.items()] + [("knife", knife.root_link)]
        self.rows = []
        self.idle_t = []  # the steps' times when there is no object to track (a background that took every prop away)

    def part(self, path):
        for name, prefix in (("robot", self.robot_path), ("knife", self.knife_path), ("board", self.board_path)):
            if path.startswith(prefix):
                return name
        return "floor" if "ground_plane" in path else "other"

    def describe(self):
        """What PhysX holds for each tracked object, its links' bound physics materials, and the floor's."""
        from pxr import PhysxSchema, UsdPhysics, UsdShade

        def material(prim):
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            if not mat:
                return None
            p = mat.GetPrim()
            api, px = UsdPhysics.MaterialAPI(p), PhysxSchema.PhysxMaterialAPI(p)
            return {"path": str(p.GetPath()), "static_friction": api.GetStaticFrictionAttr().Get(),
                    "dynamic_friction": api.GetDynamicFrictionAttr().Get(), "restitution": api.GetRestitutionAttr().Get(),
                    "friction_combine": px.GetFrictionCombineModeAttr().Get() if p.HasAPI(PhysxSchema.PhysxMaterialAPI)
                    else None}

        out = {}
        for o in self.objs:
            lo, hi = (T.np_(v) for v in o.aabb)
            out[o.name] = {"category": o.category, "mass_kg": float(o.mass), "aabb_extent_m": (hi - lo).tolist(),
                           "aabb_lo": lo.tolist(), "aabb_hi": hi.tolist(),
                           "links": {ln: {"mass_kg": float(lk.mass),
                                          "collision_meshes": {mn: material(m.prim) for mn, m in lk.collision_meshes.items()}}
                                     for ln, lk in o.links.items()}}
        import omnigibson as og
        from pxr import Usd

        floor = {}
        gp = og.sim.stage.GetPrimAtPath("/World/ground_plane")
        if gp and gp.IsValid():
            for p in Usd.PrimRange(gp):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    floor[str(p.GetPath())] = material(p)
        scene_prim = og.sim._physics_context.get_current_physics_scene_prim()
        out["_floor_colliders"] = floor
        out["_physics_scene_default_material"] = material(scene_prim) if scene_prim else None
        return out

    def step(self, t, dt, k):
        if not self.objs:
            # no row: a row of empty lists makes the episode's other_objects_moved_mm read (0,) against (n, 0) arrays and fail after the
            # whole episode ran (2026-12-02, the replaced backgrounds' dice obstacles are []). The clock is kept for save().
            self.idle_t.append(t)
            return
        row = {"t": t, "pos": [], "quat": [], "lin": [], "ang": [], "force": [], "near": []}
        near = k % 2 == 0
        if near:
            pts = []
            for name, lk in self.links:
                q = lk.collision_boundary_points_world
                if q is not None:
                    pts.append((name, q))
        for o in self.objs:
            p, q = o.get_position_orientation()
            row["pos"].append(T.np_(p))
            row["quat"].append(T.np_(q))
            if o.kinematic_only:  # a kinematic body (the splat's counter patches) has no velocity to read: not measured
                row["lin"].append(np.full(3, np.nan))
                row["ang"].append(np.full(3, np.nan))
            else:
                row["lin"].append(T.np_(o.get_linear_velocity()))
                row["ang"].append(T.np_(o.get_angular_velocity()))
            f = {pt: np.zeros(3) for pt in self.PARTS}
            me = o.root_link.prim_path
            for c in o.root_link.contact_list():
                other = c.body1 if c.body0 == me else c.body0
                imp = c.impulse  # a structured (x, y, z) record from the contact sensor
                imp = np.array([imp["x"], imp["y"], imp["z"]], float) if getattr(imp, "dtype", None) is not None \
                    and imp.dtype.names else np.asarray(imp, float)
                f[self.part(str(other))] += (1.0 if c.body0 == me else -1.0) * imp
            row["force"].append([float(np.linalg.norm(f[pt])) / dt for pt in self.PARTS])
            if near:
                import torch as th

                mine = o.collision_points_world
                best = (np.inf, "")
                for name, q in pts:
                    d = float(th.cdist(mine, q).min())
                    if d < best[0]:
                        best = (d, name)
                row["near"].append(best)
            else:
                row["near"].append((np.nan, ""))
        self.rows.append(row)

    def save(self, path):
        rows = self.rows or [{"t": t, "pos": [], "quat": [], "lin": [], "ang": [], "force": [], "near": []} for t in self.idle_t]
        if not rows:
            return
        names = sorted({n for r in rows for _, n in r["near"] if n})
        kinematic = [o.name for o in self.objs if o.kinematic_only]  # why their lin and ang are NaN (the key only when there is one)
        np.savez_compressed(path, objects=np.array([o.name for o in self.objs]), parts=np.array(self.PARTS),
                            **({"kinematic": np.array(kinematic)} if kinematic else {}),
                            t=np.array([r["t"] for r in rows]),
                            pos=np.array([r["pos"] for r in rows], np.float64),
                            quat=np.array([r["quat"] for r in rows], np.float64),
                            lin=np.array([r["lin"] for r in rows], np.float32),
                            ang=np.array([r["ang"] for r in rows], np.float32),
                            force=np.array([r["force"] for r in rows], np.float32),
                            near_dist=np.array([[d for d, _ in r["near"]] for r in rows], np.float32),
                            near_link=np.array([[names.index(n) if n else -1 for _, n in r["near"]] for r in rows]),
                            link_names=np.array(names))
        self.rows, self.idle_t = [], []


def judge(sim, run, board_pose0, board):
    """The episode's outcome from the solver's state and the board's displacement."""
    groups = sim.piece_groups()[sim.pieces()]
    counts = np.array([int((groups == g).sum()) for g in np.unique(groups)])
    frac = float(np.sort(counts)[-2] / counts.sum()) if len(counts) >= 2 else 0.0
    smallest = float(counts.min() / counts.sum()) if len(counts) >= 2 else 0.0
    p1 = T.np_(board.get_position_orientation()[0])
    out = {"n_cuts": int(sim.n_cuts), "cut_complete": bool(sim.cut_complete(0)) if sim.n_cuts else False,
           "connected_pieces": int(sim.connected_pieces()),
           "piece_masses_g": sorted((round(1e3 * sim.particle_mass * int(c), 1) for c in counts), reverse=True),
           "second_piece_frac": round(frac, 4), "smallest_piece_frac": round(smallest, 4),
           "ligament_mm": round(1e3 * sim.ligament_height(0, sim.positions()), 2) if sim.n_cuts else None,
           "edge_min_above_board_mm": round(1e3 * run.edge_min, 2),
           "board_moved_mm": round(1e3 * float(np.linalg.norm(p1 - board_pose0)), 2)}
    return out


def success(o, a):
    return bool(o["cut_complete"] and o["connected_pieces"] >= 2 and o["second_piece_frac"] >= a.min_piece
                and o["edge_min_above_board_mm"] >= -a.max_dig_mm and o["board_moved_mm"] <= a.max_board_move_mm
                and o["held"] and o["hand_drift_deg"] <= a.max_hand_drift_deg)


#: --mode dice on the ElRobot (hand values from the brief): the bottom of each stroke rests this many policy ticks
DICE_DWELL_TICKS = 2
#: the slip's margin past each end of the food along the edge [m] (hand value)
SLIP_MARGIN_M = 0.005


def dice_dwell_s(policy_hz):
    """The rest at a stroke's bottom [s] for the ElRobot's dice: DICE_DWELL_TICKS policy ticks, whatever the tick is."""
    return DICE_DWELL_TICKS / float(policy_hz)


def span_length(g):
    """The usable length of the blade's edge [m] (edge_span: from the heel's margin to where the belly has risen BELLY_RISE_OK): the
    length the food is placed on, and the length a slip must not outrun (T2 97.31 mm, CHEF 122.65 mm)."""
    s0, s1 = edge_span(g)
    return s1 - s0


def slip_length(food_len, span_len, margin=SLIP_MARGIN_M):
    """The slip s [m] of a stroke: the food's length along the edge, a margin past each end, less the usable span. 0 when it covers."""
    return max(0.0, float(food_len) + 2.0 * margin - float(span_len))


def dice_u_cut(u_t, u_lo, u_hi, slip):
    """Where the cut sits along the blade (u from the edge's midpoint), given the range u_lo..u_hi where the food fits.

    With a slip the food's middle goes to the middle of that range: the blade then sweeps slip/2 past each end, so both ends of the food
    have the same clearance (end_margins). Without one, the planned place is kept where it fits.
    """
    if slip > 0.0 or u_lo > u_hi:
        return 0.5 * (u_lo + u_hi)
    return float(np.clip(u_t, u_lo, u_hi))


def end_margins(a_lo, a_hi, u_cut, span, slip):
    """The clearance past each end of the food along the edge [m]: from the food's ends to the usable span's ends, plus the slip's sweep
    (slip/2 at each end). The food is blade-frame [a_lo + u_cut, a_hi + u_cut]."""
    return (a_lo + u_cut) - span[0] + 0.5 * slip, span[1] - (a_hi + u_cut) + 0.5 * slip


def stroke_timing(policy_hz, slip):
    """The keyword arguments of KnifeTrajectory.strokes for an ElRobot dice stroke. With a slip the bottom is three ticks (the rests and
    the slide: the caller adds slip_dir); without one it rests DICE_DWELL_TICKS ticks."""
    tick = 1.0 / float(policy_hz)
    if slip > 0.0:
        return {"slip": float(slip), "tick": tick}
    return {"dwell": dice_dwell_s(policy_hz)}


def _min_or_none(values):
    v = [float(x) for x in values if x is not None and np.isfinite(x)]
    return min(v) if v else None


def cut_clearance_minima(rows):
    """Per cut, the lowest clearance of the edge above the board's top [mm]: measured (clear_mm, the knife's body each physics step) and
    commanded (clear_cmd_mm, the hand's command with the knife in the hand).

    A cut's window runs from the step that began it (its row's ``cut`` is that cut) to the step that began the next cut, not included;
    the last cut runs to the end of the rows. None where the window has no finite value.
    """
    first = {}
    for k, r in enumerate(rows):
        c = r.get("cut")
        if c is not None and c not in first:
            first[c] = k
    order = sorted(first, key=lambda c: first[c])
    out = []
    for i, c in enumerate(order):
        hi = first[order[i + 1]] if i + 1 < len(order) else len(rows)
        window = rows[first[c]:hi]
        out.append({"cut": int(c), "measured_min_mm": _min_or_none(r.get("clear_mm") for r in window),
                    "command_min_mm": _min_or_none(r.get("clear_cmd_mm") for r in window)})
    return out


def slip_reach(rows, centre_xy, edge_dir_xy):
    """How far the measured edge went along its own direction from the cut's centre, least and greatest [m]; None without rows."""
    cx, cy = float(centre_xy[0]), float(centre_xy[1])
    ex, ey = float(edge_dir_xy[0]), float(edge_dir_xy[1])
    along = [(r["edge_x"] - cx) * ex + (r["edge_y"] - cy) * ey for r in rows
             if np.isfinite(r.get("edge_x", np.nan)) and np.isfinite(r.get("edge_y", np.nan))]
    return (min(along), max(along)) if along else None


def dice_board_gap(a):
    """The dice stroke's board gap [m]: ``--dice-board-gap-mm`` (the ElRobot's dice) or, without it, tofu_og_cut.BOARD_GAP, which is also what
    the Franka's dice uses (it has no such option)."""
    mm = getattr(a, "dice_board_gap_mm", None)
    return T.BOARD_GAP if mm is None else 1e-3 * float(mm)


def dice_expert(run, sim, W, K_in_E, counts, plan, a, lead, cap=None, end_lift=0.08, second_offset_deg=90.0):
    """--mode dice: counts[0] parallel press cuts one way, then counts[1] with the blade turned a quarter.

    ``cap`` (world z [m], or None) is the ElRobot's knife height cap (elrobot_zcap): the rise before a new direction, the turn's end above
    the first cut and the last lift's target are capped with a min, and the turn's lift_turn rise stays under it. ``end_lift`` is the
    last lift [m] (the ElRobot's base file's lift_m; 0.08 m for the Franka).

    A one-armed robot cannot turn the tofu as a cook does, so the blade turns instead. ``plan`` (dice_knife_plan) gives
    each direction's yaw (which side the tip points to) and where along the straight edge the food's middle sits, so
    that the 20 cm blade and the hand clear the other objects. Each cut is planned from the particles as they are when
    it starts (the knife can push pieces): the food's extent across the blade, split evenly. The blade is level and
    pressed straight down (KnifeTrajectory.strokes, one stroke each, hovering 12 mm over the food so that the coupling
    begins a new cut every stroke).
    """
    from simfoundry.cutting.knife import KnifeTrajectory

    span = edge_span(sim.knife_geometry)
    elrobot = getattr(a, "robot", "franka") == "elrobot"  # the ElRobot's strokes: dwell or slip by ticks; the Franka's are unchanged
    log = []
    for d, (k_n, (yaw, u_t, _)) in enumerate(zip(counts, plan)):
        e_u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        e_v = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        oblique = (d == 1 and abs(float(second_offset_deg) - 90.0) > 1e-9)
        axis = int(np.argmax(np.abs([-math.sin(yaw), math.cos(yaw)])))  # cuts are spaced along the blade's normal
        for i in range(1, k_n + 1):
            x = sim.positions()
            lo, hi = np.percentile(x, 0.2, axis=0), np.percentile(x, 99.8, axis=0)  # a stray particle moves no cut
            c = 0.5 * (lo + hi)
            if oblique:
                proj_v = (x[:, :2] - c[:2]) @ e_v[:2]
                v_lo, v_hi = np.percentile(proj_v, 0.2), np.percentile(proj_v, 99.8)
                c[:2] = c[:2] + (v_lo + i * (v_hi - v_lo) / (k_n + 1)) * e_v[:2]
            else:
                c[axis] = lo[axis] + i * (hi[axis] - lo[axis]) / (k_n + 1)
            # the food as it is now along the blade must lie on its usable span: move the planned place the least
            along = (x[:, :2] - c[:2]) @ e_u[:2]
            a_lo, a_hi = np.percentile(along, 0.2), np.percentile(along, 99.8)
            u_lo, u_hi = span[0] - a_lo, span[1] - a_hi  # u_t such that u_t + along stays inside the span
            saw_cycles = int(getattr(a, "dice_saw_cycles", 0) or 0)
            if saw_cycles > 0:
                # Replaces the 0.04 m/s vertical press with real-aligned sawing (REAL_ALIGN_PLAN_r3 §2.1)
                saw_push = float(getattr(a, "dice_saw_push_m", 0.050))
                saw_pull = float(getattr(a, "dice_saw_pull_m", 0.039))
                saw_pitch = float(getattr(a, "dice_saw_pitch_deg", 6.5))
                saw_speed = float(getattr(a, "dice_saw_speed", 0.045))
                u_cut = dice_u_cut(u_t, u_lo, u_hi, saw_push)
                o = c[:2] - u_cut * e_u[:2]
                traj = KnifeTrajectory.saw_stroke(
                    o[0], o[1], yaw,
                    top_z=float(hi[2]), board_z=sim.board_z, start_time=0.0,
                    clearance=0.012, board_gap=dice_board_gap(a),
                    cycles=saw_cycles, push_m=saw_push, pull_m=saw_pull,
                    pitch_deg=saw_pitch, speed_m_s=saw_speed,
                    dwell=dice_dwell_s(a.policy_hz) if elrobot else 0.08,
                    settle=0.05,
                )
            else:
                if elrobot:
                    slip = slip_length(a_hi - a_lo, span[1] - span[0])
                    timing = stroke_timing(a.policy_hz, slip)
                    if slip > 0.0:
                        timing["slip_dir"] = e_u[:2]
                else:
                    slip, timing = 0.0, {}
                u_cut = dice_u_cut(u_t, u_lo, u_hi, slip)
                o = c[:2] - u_cut * e_u[:2]
                traj = KnifeTrajectory.strokes([(o[0], o[1], yaw)], top_z=float(hi[2]), board_z=sim.board_z, start_time=0.0,
                                               clearance=0.012, board_gap=dice_board_gap(a), descend_speed=a.dice_descend,
                                               settle=0.05, **timing)
            start = T.knife_world(traj.state(0.0)[0], W)
            if i == 1:  # a new direction: up, turn in the air, down beside the first cut
                up = run.planner.start_pose(run, K_in_E) if elrobot else run.knife_pose()  # the ElRobot: from the command
                up[2, 3] = max(up[2, 3], start[2, 3] + 0.04)
                up = ZC.capped(up, cap)  # waypoint 3 of the cap
                T.move_knife(run, K_in_E, up, T.CLOSE, speed=0.10, settle=0.1, phase="lift")
                above = start.copy()
                above[2, 3] += 0.04
                above = ZC.capped(above, cap)  # waypoint 4
                if elrobot:  # the ElRobot's turn: the first of turn_candidates that retimes within the cap (elrobot_path)
                    rise, use = ZC.turn_lift(cap, run.planner.start_pose(run, K_in_E)[2, 3], above[2, 3])  # the rise under the cap
                    run.planner.turn(run, K_in_E, above, lift_m=rise, speed=0.15, ang_speed=a.approach_ang_speed, rest_s=0.1,
                                     settle=0.2, gripper=T.CLOSE, use_lift_turn=use)
                else:
                    T.move_knife(run, K_in_E, above, T.CLOSE, ang_speed=a.approach_ang_speed, settle=0.2, phase="turn")
            T.move_knife(run, K_in_E, start, T.CLOSE, speed=0.05, ang_speed=a.approach_ang_speed, settle=0.2)
            n0 = sim.n_cuts
            n_rows = len(run.rows)
            if elrobot:  # the stroke is one unit: its rests and slide are the bottoms, held on a tick (elrobot_path)
                run.planner.cook(run, K_in_E, traj, W, lead=lead, after=0.2, gripper=T.CLOSE, to_world=T.knife_world, bottoms=True)
            else:
                T.cook(run, K_in_E, traj, W, lead=lead, after=0.2)
            ew = run.knife_pose()
            entry = {"direction": d, "index": i, "yaw_deg": round(math.degrees(yaw), 1), "at_m": round(float(c[axis]), 4),
                     "axis": axis, "food_along_edge_m": round(u_cut, 4),
                     "began_cut": sim.n_cuts > n0, "cut": sim.n_cuts - 1 if sim.n_cuts > n0 else None,
                     "knife_end_z_m": round(float(ew[2, 3]), 4)}
            if elrobot:  # D3: the slip asked for, and the edge's measured reach along the blade from the cut's centre
                eff_slip = saw_push if saw_cycles > 0 else slip
                reach = slip_reach(run.rows[n_rows:], o, e_u[:2])
                left, right = end_margins(a_lo, a_hi, u_cut, span, eff_slip)
                entry.update(end_margin_mm=[round(1e3 * left, 3), round(1e3 * right, 3)],
                             slip_m=round(eff_slip, 6), bottom_ticks=3 if eff_slip > 0.0 else DICE_DWELL_TICKS,
                             slip_command_m=[round(-0.5 * eff_slip, 6), round(0.5 * eff_slip, 6)],
                             slip_measured_m=None if reach is None else [round(reach[0], 6), round(reach[1], 6)])
                if saw_cycles > 0:
                    entry["saw"] = {"cycles": saw_cycles, "push_m": saw_push, "pull_m": saw_pull,
                                    "pitch_deg": saw_pitch, "speed_m_s": saw_speed}
            log.append(entry)
    up = run.planner.start_pose(run, K_in_E) if elrobot else run.knife_pose()
    up[2, 3] += end_lift
    up = ZC.capped(up, cap)  # waypoint 5
    if elrobot:
        run.planner.skip_next_move = True  # the end lift is not retimed (it leaves the food)
    T.move_knife(run, K_in_E, up, T.CLOSE, speed=0.10, settle=0.2, phase="lift")
    out = {"counts": list(counts), "directions": [{"yaw_deg": round(math.degrees(y), 1), "food_along_edge_m": round(u, 4),
                                                   "clearance_m": round(c, 4), "clear_ok": bool(c >= 0.02)} for y, u, c in plan],
           "strokes": log}
    if elrobot:
        out["dwell"] = {"ticks": DICE_DWELL_TICKS, "s": round(dice_dwell_s(a.policy_hz), 6)}
    return out


HAND_RADIUS = 0.045  # the gripper around the handle's centre, for clearance [m]
HEEL_MARGIN = 0.010  # food kept this far from the blade's heel end, where the edge stops [m]
BELLY_RISE_OK = 0.5e-3  # the curved part of the edge may cover food where it has risen no more than this [m]


def edge_span(g):
    """Where along the blade (u from the edge's midpoint) food can lie and still be cut through by a level press: from
    HEEL_MARGIN inside the heel to where the belly has risen BELLY_RISE_OK (a cut counts as through within the bottom
    layer of particles, so a fraction of a millimetre of rise is still a through cut)."""
    end = g.half_length - g.belly_length
    if g.belly_length > 0.0 and g.tip_rise > 0.0:
        end += g.belly_length * math.sqrt(BELLY_RISE_OK / g.tip_rise)
    return -g.half_length + HEEL_MARGIN, end


def dice_obstacles(env, skip):
    """World AABBs (lo, hi) of the scene's objects a knife could hit: all but the names in ``skip`` (robot, knife, board,
    food) and backgrounds (an object whose footprint is over four times the board's: a scanned counter or room)."""
    board = env.scene.object_registry("name", skip[2])
    blo, bhi = (T.np_(v) for v in board.aabb)
    area_b = float(np.prod(bhi[:2] - blo[:2]))
    out = []
    for ob in env.scene.objects:
        if ob.name in skip:
            continue
        try:
            lo, hi = (T.np_(v) for v in ob.aabb)
        except Exception:  # no collision points (visual only): nothing to hit
            continue
        if float(np.prod(hi[:2] - lo[:2])) > 4.0 * area_b:
            continue
        out.append((ob.name, lo, hi))
    return out


#: the ElRobot's hand points (elrobot_hand.load_points, in the knife frame), set by main on the ElRobot; None: the Franka's ball round
#: the handle. dice_clearance and dice_knife_plan read it (the dice's place search is unchanged).
DICE_HAND = {"points": None, "box_clearance": None}
#: the dice's clearance requirement that the hand points must meet [m] (dice_place's need)
DICE_NEED_SAMPLED_M = 0.02


def hand_model_record(knife=None):
    """setup.json's hand model: the points file of the knife (elrobot_knife.KNIFES key; the default's without it) and its sha256 (checked
    on load), and the clearance the sample shows. The sample is random: the real clearance is at least the sampled one minus HAND_COVER_M,
    the gap a hull surface can hide."""
    points = EK.get(knife)["hand_points"]
    cover = getattr(EH, "HAND_COVER_M", None)
    guaranteed = None if cover is None else round(1e3 * (DICE_NEED_SAMPLED_M - cover), 1)
    text = (f"≥ {1e3 * DICE_NEED_SAMPLED_M:g} mm sampled, ≥ {guaranteed:g} mm guaranteed (hand points)" if guaranteed is not None
            else f"≥ {1e3 * DICE_NEED_SAMPLED_M:g} mm sampled; the guaranteed value waits for HAND_COVER_M")
    return {"points": Path(points["path"]).name, "points_sha256": points["sha256"], "need_sampled_mm": round(1e3 * DICE_NEED_SAMPLED_M, 3),
            "cover_m": cover, "need_guaranteed_mm": guaranteed, "clearance": text}


def dice_clearance(W, sim, c, yaw, u_t, obstacles):
    """Clearance [m] of the knife at the bottom of a press cut through ``c`` (solver frame) with the food's middle
    ``u_t`` along the blade from the edge's midpoint: the blade between edge and spine against every obstacle whose
    height range it shares, and the hand (a ball round the handle) against all. Negative: they overlap. On the ElRobot
    (DICE_HAND holds the hand's points) the hand is those points, against every obstacle, in place of the ball."""
    if DICE_HAND["points"] is not None and any(len(ob) == 4 for ob in obstacles):  # a box entry (the pedestal, placement rule v9b 1):
        # the rule's box-aware clearance, a box measured as the box and every AABB entry as clearance_with_hand measures it
        return DICE_HAND["box_clearance"](W, sim, c, yaw, u_t, obstacles)
    if DICE_HAND["points"] is not None:
        return EH.clearance_with_hand(W, sim.knife_geometry, sim.board_z, c, yaw, u_t, obstacles, DICE_HAND["points"])
    from simfoundry.cutting.og_cosim import handle_centre

    g = sim.knife_geometry
    e_u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    e_v = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    o = np.array([c[0], c[1], sim.board_z]) - u_t * e_u
    us = np.linspace(-g.half_length, g.half_length, 41)
    lo_s = o + us[:, None] * e_u + g.edge_height(us)[:, None] * np.array([0, 0, 1.0])
    hi_s = o + us[:, None] * e_u + g.spine_height(us)[:, None] * np.array([0, 0, 1.0])
    hc = handle_centre()
    hand = o + hc[0] * e_u + hc[1] * e_v + hc[2] * np.array([0, 0, 1.0])
    to_w = lambda p: p @ W[:3, :3].T + W[:3, 3]  # noqa: E731
    lo_w, hi_w, hand_w = to_w(lo_s), to_w(hi_s), to_w(hand[None])[0]
    best = np.inf
    for _, a, b in obstacles:
        gap_xy = np.maximum(np.maximum(a[None, :2] - lo_w[:, :2], lo_w[:, :2] - b[None, :2]), 0.0)
        d = np.linalg.norm(gap_xy, axis=1)
        shares = (lo_w[:, 2] < b[2] + 0.005) & (hi_w[:, 2] > a[2] - 0.005)
        if shares.any():
            best = min(best, float(d[shares].min()) if (d[shares] > 0).all() else -1.0)
        gh = np.maximum(np.maximum(a - hand_w, hand_w - b), 0.0)
        best = min(best, float(np.linalg.norm(gh)) - HAND_RADIUS)
    return best


def direction_yaws(yaw0, forced_deg=None, second_offset_deg=90.0):
    """The tip's yaws a cutting direction chooses from: yaw0 and yaw0 + pi, or one of them when the second direction is forced (the
    base file's dice.second_deg, as the rule's tool forces it): +90 is yaw0 itself (yaw_a + second_offset_deg), -90 is yaw0 + pi."""
    if forced_deg is None:
        return (yaw0, yaw0 + math.pi)
    if abs(float(second_offset_deg) - 90.0) <= 1e-9:
        if forced_deg not in (-90, 90):
            raise ValueError(f"the second direction is forced to -90 or 90, not {forced_deg!r}")
        return (yaw0,) if forced_deg == 90 else (yaw0 + math.pi,)
    # Non-orthogonal second_offset_deg: +90 (or exact second_offset_deg) keeps yaw0, -90 flips by pi
    if forced_deg in (-90, 90):
        return (yaw0,) if forced_deg == 90 else (yaw0 + math.pi,)
    if isinstance(forced_deg, (int, float)) and not isinstance(forced_deg, bool) and abs(float(forced_deg) - float(second_offset_deg)) < 1e-6:
        return (yaw0,)
    raise ValueError(f"the second direction is forced to -90, 90, or second_offset_deg ({second_offset_deg}), not {forced_deg!r}")


def first_yaws(yaw0, forced_deg=None):
    """The tip's yaws the first cutting direction chooses from: yaw0 and yaw0 + pi, or one of them when the base file forces it
    (dice.first_deg: 0 is yaw0 itself, 180 is yaw0 + pi)."""
    if forced_deg is None:
        return (yaw0, yaw0 + math.pi)
    if forced_deg not in (0, 180):
        raise ValueError(f"the first direction is forced to 0 or 180, not {forced_deg!r}")
    return (yaw0,) if forced_deg == 0 else (yaw0 + math.pi,)


def dice_knife_plan(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=None, first_deg=None, second_offset_deg=90.0):
    """Per cutting direction, the tip's side (yaw or yaw + pi) and the food's place along the straight edge that
    keep the knife clearest of other objects over all of that direction's cuts (planned on the block as it lies);
    ties go to the handle nearer the robot. ``second_deg`` forces the second direction's side (direction_yaws), ``first_deg`` the
    first's (first_yaws). ``second_offset_deg`` sets the angle of direction 2 relative to direction 1 (default 90.0 = legacy orthogonal).
    Returns [(yaw, u_t, clearance)] for the two directions."""
    g = sim.knife_geometry
    lo, hi = sim.block_min, sim.block_max
    straight = edge_span(g)
    if DICE_HAND["points"] is None:  # the Franka's tie-break: the handle's centre
        from simfoundry.cutting.og_cosim import handle_centre

        tie_centre = float(handle_centre()[0])
    else:  # the ElRobot's: the hand's centre (elrobot_hand.hand_centre)
        tie_centre = float(EH.hand_centre(DICE_HAND["points"])[0])
    ortho = abs(float(second_offset_deg) - 90.0) <= 1e-9
    yaw_second = yaw_a + math.pi / 2 if ortho else yaw_a + math.radians(float(second_offset_deg))
    corners_xy = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])], dtype=float)
    plan = []
    for d, (k_n, yaw0) in enumerate(((counts[0], yaw_a), (counts[1], yaw_second))):
        e_u0 = np.array([math.cos(yaw0), math.sin(yaw0), 0.0])
        e_v0 = np.array([-math.sin(yaw0), math.cos(yaw0), 0.0])
        oblique = (d == 1 and not ortho)
        axis = int(np.argmax(np.abs([-math.sin(yaw0), math.cos(yaw0)])))
        # the first direction's cuts open gaps about a blade's thickness wide across this blade: the food is longer here
        if d == 1:
            spread = counts[0] * g.spine_thickness if ortho else abs(math.sin(math.radians(float(second_offset_deg)))) * counts[0] * g.spine_thickness
        else:
            spread = 0.0
        half_food = 0.5 * float(np.abs(e_u0[:2]) @ (hi - lo)[:2]) + 0.5 * spread
        u_lo, u_hi = straight[0] + half_food, straight[1] - half_food  # the food stays under the straight edge
        cands = []
        for yaw in (first_yaws(yaw0, first_deg) if d == 0 else direction_yaws(yaw0, second_deg, second_offset_deg=second_offset_deg)):
            for u_t in np.linspace(u_lo, u_hi, 5) if u_hi > u_lo else [0.5 * (u_lo + u_hi)]:
                cl = np.inf
                for i in range(1, k_n + 1):
                    c = 0.5 * (lo + hi)
                    if oblique:
                        proj_v = (corners_xy - c[:2]) @ e_v0[:2]
                        v_lo, v_hi = float(proj_v.min()), float(proj_v.max())
                        c[:2] = c[:2] + (v_lo + i * (v_hi - v_lo) / (k_n + 1)) * e_v0[:2]
                    else:
                        c[axis] = lo[axis] + i * (hi[axis] - lo[axis]) / (k_n + 1)
                    cl = min(cl, dice_clearance(W, sim, c, yaw, u_t, obstacles))
                h = np.array([*(0.5 * (lo + hi))[:2], 0.0]) + (tie_centre - u_t) * np.array([math.cos(yaw), math.sin(yaw), 0])
                near = float(np.linalg.norm((W[:3, :3] @ h + W[:3, 3])[:2] - base_xy))
                cands.append((round(cl, 3), -near, yaw, float(u_t)))
        cl, _, yaw, u_t = max(cands)
        plan.append((math.atan2(math.sin(yaw), math.cos(yaw)), u_t, cl))
    return plan


def dice_place(W_of, sim, counts, obstacles, base_xy, yaw_a, board_lo, board_hi, need=0.02, step=0.01, second_deg=None, first_deg=None,
               deadline=None, second_offset_deg=90.0):
    """Where on the board to put the food so that both directions' knives clear other objects by ``need``: the
    planned (draw's) place if it does, else the nearest place on a grid over the board that does (the food kept on
    the board with a 1 cm margin), else the place with the most clearance. ``W_of(delta)`` is the episode's map with
    an extra shift delta (world xy). ``second_deg`` and ``first_deg`` are dice_knife_plan's, at every place tried. ``deadline`` (a
    time.perf_counter reading, None: none) is the plan budget's end, checked before each place (elrobot_timing.PlanBudgetExceeded). Returns
    (delta, plan, clear):
    clear is False when no place on the board clears (a scene too crowded for this knife), and then the plan is the most
    clearing one, for the record."""
    lo, hi = sim.block_min, sim.block_max
    corners = np.array([[x, y, lo[2]] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    best = None
    span = np.arange(-0.15, 0.15 + 1e-9, step)
    for dx, dy in sorted(((a, b) for a in span for b in span), key=lambda p: math.hypot(*p)):
        if deadline is not None:  # the ElRobot's plan budget (elrobot_timing); the Franka's has none
            import elrobot_timing as ET

            ET.check_deadline(deadline, "dice_place")
        W = W_of(np.array([dx, dy]))
        cw = corners @ W[:3, :3].T + W[:3, 3]
        if (cw[:, :2] < board_lo[:2] + 0.01).any() or (cw[:, :2] > board_hi[:2] - 0.01).any():
            continue
        plan = dice_knife_plan(W, sim, counts, obstacles, base_xy, yaw_a, second_deg=second_deg, first_deg=first_deg,
                               second_offset_deg=second_offset_deg)
        cl = min(p[2] for p in plan)
        if cl >= need:
            return np.array([dx, dy]), plan, True
        if best is None or cl > best[2]:
            best = (np.array([dx, dy]), plan, cl)
    if best is None:  # the food does not fit on the board at all
        return np.zeros(2), dice_knife_plan(W_of(np.zeros(2)), sim, counts, obstacles, base_xy, yaw_a, second_deg=second_deg,
                                            first_deg=first_deg, second_offset_deg=second_offset_deg), False
    return best[0], best[1], False


def _clip_poly_halfplane(poly, normal, bound, keep_ge=True):
    """Sutherland-Hodgman clip of a 2D convex polygon against dot(p, normal) >= bound (or <= bound)."""
    if not poly:
        return []
    sign = 1.0 if keep_ge else -1.0
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        va = sign * (a[0] * normal[0] + a[1] * normal[1] - bound)
        vb = sign * (b[0] * normal[0] + b[1] * normal[1] - bound)
        if va >= -1e-12:
            out.append(a)
            if vb < -1e-12:
                t = va / (va - vb)
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        elif vb >= -1e-12:
            t = va / (va - vb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _poly_area_2d(poly):
    if len(poly) < 3:
        return 0.0
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * abs(s)


def expected_dice_pieces(counts, block_min, block_max, second_offset_deg=90.0, yaw0=0.0):
    """Expected number of positive-mass cells from intersecting two evenly-spaced cut families with the tofu rectangle.

    When second_offset_deg == 90.0 (default), returns (counts[0] + 1) * (counts[1] + 1) directly (byte-identical).
    When second_offset_deg != 90.0, clips the 2D tofu rectangle [block_min[:2], block_max[:2]] against each pair of
    strips formed by the two cut families (normals e_v0 at yaw0 and e_v1 at yaw0 + radians(second_offset_deg)) and
    counts cells with strictly positive 2D area (> 1e-12 m^2).
    """
    k0, k1 = int(counts[0]), int(counts[1])
    if abs(float(second_offset_deg) - 90.0) <= 1e-9:
        return (k0 + 1) * (k1 + 1)
    lo = np.asarray(block_min, float)[:2]
    hi = np.asarray(block_max, float)[:2]
    rect = [(float(lo[0]), float(lo[1])), (float(hi[0]), float(lo[1])),
            (float(hi[0]), float(hi[1])), (float(lo[0]), float(hi[1]))]
    yaw1 = float(yaw0) + math.radians(float(second_offset_deg))
    n0 = np.array([-math.sin(yaw0), math.cos(yaw0)], dtype=float)
    n1 = np.array([-math.sin(yaw1), math.cos(yaw1)], dtype=float)
    pts = np.asarray(rect, dtype=float)
    p0, p1 = pts @ n0, pts @ n1
    t0 = [-math.inf] + [float(p0.min() + i * (p0.max() - p0.min()) / (k0 + 1)) for i in range(1, k0 + 1)] + [math.inf]
    t1 = [-math.inf] + [float(p1.min() + j * (p1.max() - p1.min()) / (k1 + 1)) for j in range(1, k1 + 1)] + [math.inf]
    cnt = 0
    for i in range(k0 + 1):
        for j in range(k1 + 1):
            poly = rect
            if math.isfinite(t0[i]):
                poly = _clip_poly_halfplane(poly, n0, t0[i], True)
            if math.isfinite(t0[i + 1]):
                poly = _clip_poly_halfplane(poly, n0, t0[i + 1], False)
            if math.isfinite(t1[j]):
                poly = _clip_poly_halfplane(poly, n1, t1[j], True)
            if math.isfinite(t1[j + 1]):
                poly = _clip_poly_halfplane(poly, n1, t1[j + 1], False)
            if _poly_area_2d(poly) > 1e-12:
                cnt += 1
    return cnt


def dice_outcome(sim, counts, block_min, block_max, expected_pieces=None, second_offset_deg=90.0, yaw0=0.0):
    """Pieces of a diced block against the grid it was meant to make: per-cut completion, the pieces' masses against
    the ideal (the block's mass over the grid's count), and particles that left the block's footprint."""
    x = sim.positions()
    groups = sim.piece_groups()[sim.pieces()]
    n = np.bincount(groups)
    n = n[n > 0]
    if expected_pieces is not None:
        expected = int(expected_pieces)
    else:
        expected = expected_dice_pieces(counts, block_min, block_max, second_offset_deg=second_offset_deg, yaw0=yaw0)
    ideal = n.sum() / expected
    ratio = np.sort(n / ideal)[::-1]
    real = ratio[ratio >= 0.1]  # crumbs under a tenth of a piece are counted apart
    lo, hi = np.asarray(block_min, float), np.asarray(block_max, float)
    out_xy = (x[:, 0] < lo[0] - 0.03) | (x[:, 0] > hi[0] + 0.03) | (x[:, 1] < lo[1] - 0.03) | (x[:, 1] > hi[1] + 0.03)
    below = x[:, 2] < sim.board_z - 1e-3
    complete = [bool(sim.cut_complete(c)) for c in range(sim.n_cuts)]
    return {"expected_pieces": int(expected), "planned_cuts": int(sum(counts)), "n_cuts": int(sim.n_cuts),
            "cut_complete": complete, "all_cuts_complete": bool(sim.n_cuts == sum(counts) and all(complete)),
            "pieces": int(len(n)), "pieces_over_tenth": int(len(real)),
            "piece_mass_g": [round(1e3 * sim.particle_mass * int(v), 2) for v in np.sort(n)[::-1]],
            "mass_ratio_to_ideal": [round(float(r), 3) for r in ratio],
            "mass_cv": round(float(real.std() / real.mean()), 4) if len(real) else None,
            "ratio_min": round(float(real.min()), 3) if len(real) else None,
            "ratio_max": round(float(real.max()), 3) if len(real) else None,
            "crumbs_mass_frac": round(float(ratio[ratio < 0.1].sum() / expected), 4),
            "escaped_frac": round(float((out_xy | below).mean()), 5)}


def dice_success(o, dz, moved_mm, a):
    """Draft judgement (proposed 2026-10-28, not yet agreed). basic: every planned stroke began a cut, every cut is
    through, and at least 90 % of the grid's pieces exist. strict: basic, every piece 0.5-1.5 times the ideal mass and
    no crumbs over 2 % of the block, under 0.5 % of the particles out of the footprint, the knife held and turned
    <= 5 deg in the hand, the board moved <= 2 mm, and no other object moved more than 10 mm."""
    basic = bool(dz["all_cuts_complete"] and dz["pieces_over_tenth"] >= 0.9 * dz["expected_pieces"])
    strict = bool(basic and dz["ratio_min"] is not None and dz["ratio_min"] >= 0.5 and dz["ratio_max"] <= 1.5
                  and dz["crumbs_mass_frac"] <= 0.02 and dz["escaped_frac"] <= 0.005 and o["held"]
                  and o["hand_drift_deg"] <= a.max_hand_drift_deg and o["board_moved_mm"] <= a.max_board_move_mm
                  and (moved_mm is None or moved_mm <= 10.0))
    return basic, strict


def load_run_visual_background(args):
    """The splat background the run uses, read and checked before Isaac Sim starts; None for ``--visual-background none``.

    A spec whose files are not there, a spec the loader refuses, and a scene that is not the one the spec was aligned to
    all stop the run here, with the reason and both ways out. The packaged spec's files are read from
    ``--visual-background-root``, else ``SIMFOUNDRY_VISUAL_BACKGROUND_ROOT``, else ``Data/visual_background``. A spec of
    your own reads them from its own folder unless ``--visual-background-root`` says otherwise.
    """
    if args.visual_background == "none":
        return None
    if getattr(args, "background", None) == "kitchen_mesh":  # --background: the 5c mesh (its checks are in background_static_for_run)
        return None
    if getattr(args, "background", None) and BG.background(args.background).source == "replaced":
        return None  # a replaced background is a mesh: the splat would take it out (conflicts are refused in background_static_for_run)
    from simfoundry.utils.splat_background import (MissingAssetError, SplatBackgroundError, check_scene_requires,
                                                   load_visual_background, missing_assets_message,
                                                   packaged_visual_background_root)
    spec_path = Path(args.visual_background)
    packaged = spec_path.resolve() == packaged_spec_path().resolve()
    root = packaged_visual_background_root(args.visual_background_root) if packaged else args.visual_background_root
    try:
        spec = load_visual_background(spec_path, root=root)
    except MissingAssetError as error:
        raise SystemExit(missing_assets_message(error, packaged)) from None
    except SplatBackgroundError as error:
        raise SystemExit(f"the visual background spec {spec_path} is refused: {error}") from None
    if spec.scene_requires is not None:
        scene_path = args.scene / T.SCENE_JSON
        try:
            scene = json.loads(scene_path.read_text())
        except (OSError, ValueError) as error:
            raise SystemExit(f"cannot read scene {scene_path}, which the visual background spec checks: {error}") from None
        try:
            check_scene_requires(scene, spec.scene_requires, label=f"scene {scene_path}")
        except SplatBackgroundError as error:
            raise SystemExit(str(error)) from None
    return spec


def placement_for_run(args):
    """--background-placement: (the placement document, its sha256, the record of its checks), read and checked before Isaac Sim
    starts; None for a run without a replaced background. A replaced background cannot run without it, and no other run takes it."""
    path = getattr(args, "background_placement", None)
    name = getattr(args, "background", None)
    replaced = name is not None and BG.background(name).source == "replaced"
    if not replaced:
        if path is not None:
            raise SystemExit("--background-placement is for a replaced background: " +
                             ("give --background" if name is None else f"--background {name} is the kitchen's"))
        return None
    if path is None:
        raise SystemExit(f"--background {name}: a replaced background needs its --background-placement file "
                         "(bg_placement/write_placement.py)")
    if args.robot != "elrobot" or args.robot_base_json is None or args.top_camera is None:
        raise SystemExit(f"--background {name}: its placement was made from a robot base and a top camera: "
                         "--robot elrobot --robot-base-json and --top-camera")
    try:
        doc, sha = BP.load(path)
        checks = BP.check(doc, name, args.robot_base_json, args.top_camera, args.scene / T.SCENE_JSON)
    except BP.PlacementError as err:
        raise SystemExit(f"refused: {err}") from None
    return doc, sha, checks


def background_static_for_run(args, visual_bg):
    """--background: the run's background record, the part that is the same in every episode (None without the flag). The files are the
    splat's (its usdz and pose file, when the splat is the background) or a placed background's USD and layers, and the removals are the
    scene's kitchen objects. A replaced background's placement file is read and checked here (placement_for_run); a trial one is
    announced, as the first line the run prints."""
    placement = placement_for_run(args)  # None without a replaced background; its inputs are this run's, by sha256
    if getattr(args, "background", None) is None:
        return None
    if placement is not None and placement[0]["trial"]:
        print(f"[eps] TRIAL background placement (not the final base): {args.background_placement}", flush=True)
    bg = BG.background(args.background)
    replaced = bg.source == "replaced"
    if not replaced and bg.status != "open":
        raise SystemExit(f"--background {args.background}: this background is not open")
    if args.visual_background not in ("none", str(packaged_spec_path())):
        raise SystemExit("--background and --visual-background name two backgrounds: give one")
    if args.background == "kitchen_p1" and args.visual_background == "none":
        raise SystemExit("--background kitchen_p1 is the packaged splat: it cannot come with --visual-background none")
    if replaced:
        files = BP.usd_files(placement[0])
    else:
        files = [] if visual_bg is None else [("splat_usdz", visual_bg.usdz), ("splat_pose", visual_bg.pose_json)]
    scene = json.loads((args.scene / T.SCENE_JSON).read_text())
    record = BG.background_static(args.background, files=[(r, p) for r, p in files if p is not None],
                                  removed=BG.removed_objects(scene["objects_info"]["init_info"], args.background))
    if replaced:  # the pose is the placement's alone: background_z_offset_m is recorded and not added to it
        record["placement"] = BP.record(placement[0], args.background_placement, placement[1], placement[2])
        # the knife plan's obstacles and the eye's check do not see the placed mesh yet
        record["background_mesh_in_obstacles"] = False
    return record


def apply_background_placement(scene, background_run, changes):
    """A replaced background's edit of the scene dict (background_placement.apply_to_scene), recorded in ``changes``; nothing for the
    kitchen's backgrounds, whose record has no placement."""
    if "placement" not in background_run:
        return
    try:
        changes["background_placement"] = BP.apply_to_scene(scene, background_run["placement"], background_run["removed"])
    except BP.PlacementError as err:
        raise SystemExit(f"refused: {err}") from None
    print("[eps] background placement:", background_run["id"], "removed", changes["background_placement"]["removed"], flush=True)


def setup_args(args):
    """The arguments as setup.json records them. --visual-background is always recorded: its spelling, or "none". The
    spec root appears only when it is given, and so do the two --probe- options with --probe-out, so a run without them
    writes the same setup.json as before those options existed. The two --top- options likewise appear only with --top-camera, and
    --robot-base-rule only when it is given.
    """
    record = {}
    for k, v in vars(args).items():
        if k == "visual_background":
            record[k] = "none" if v is None else v
        elif k == "visual_background_root" and v is None:
            continue
        elif k in ("probe_out", "probe_ticks") and getattr(args, "probe_out", None) is None:
            continue
        elif k in ("top_camera", "top_size") and getattr(args, "top_camera", None) is None:
            continue
        elif k == "background" and getattr(args, "background", None) is None:
            continue
        elif k == "background_placement" and v is None:  # only a replaced background's run has it
            continue
        elif k == "dice_board_gap_mm" and v is None:  # --dice-board-gap-mm appears only when given (setup.json's dice_board_gap_mm has the value used)
            continue
        elif k == "knife" and v is None:  # --knife appears only when given (setup.json's knife has the one used)
            continue
        elif k == "food_albedo" and v == "tofu":  # --food-albedo appears only when it is not the default (drawing only)
            continue
        elif k == "knife_material" and v is None:  # --knife-material appears only when given (opt-in visual override)
            continue
        elif k == "robot_material" and v is None:  # --robot-material appears only when given (opt-in visual override)
            continue
        elif k == "floor_plane_visible" and v is None:  # --floor-plane-visible appears only when given: the Franka's setup.json has no floor record
            continue
        elif k == "skybox" and v is None:  # --skybox appears only when given (the ElRobot's; setup.json's skybox has the one used)
            continue
        elif k == "neutral_sky_record":  # main puts the grey's record on args for skybox_record: setup.json's skybox has it
            continue
        elif k == "plan_budget_s" and v is None:  # --plan-budget-s appears only when given (setup.json's plan_budget has the budget used)
            continue
        elif k == "self_eye_gate" and v is None:  # --self-eye-gate appears only when given
            continue
        elif k == "joint_state_meta" and v is None:  # --joint-state-meta appears only when given
            continue
        elif k == "cameras" and getattr(args, "cameras", None) is None:
            continue
        elif k == "robot_base_rule" and v is None:  # --robot-base-rule appears only when given (a run without it writes the same record)
            continue
        elif k in ("tofu_yaw_file", "tofu_yaw_rule") and v is None:  # the same for the yaw file (rule v9b addendum 3)
            continue
        elif k in ("dice_saw_cycles", "dice_saw_push_m", "dice_saw_pull_m", "dice_saw_speed", "dice_saw_pitch_deg") and int(getattr(args, "dice_saw_cycles", 0) or 0) <= 0:
            continue
        elif k in ("food_footprint_mm", "wrist_mount_json", "wrist_focal_mm", "dice_home_saw") and v is None:
            continue
        elif k in ("render_16_9_resize", "wrist_render_16_9_resize") and not v:
            continue
        else:
            record[k] = v
    return record


class StepLog:
    """The ElRobot's per-step record (coordinator, 11-30, after the D3 smoke 2): each physics step's knife-to-hand drift (mm, deg), the
    measured arm joints, and the contacts of the robot's links and the knife (PhysX contact reports: the other body's path and |impulse| /
    dt in N, a contact with zero impulse left out). The modelled drive torque is derived from these at the write (``arrays``).

    ``links`` is [(name, rigid link)] (the robot's links and the knife's root link). A link whose contact_list raises is recorded once in
    ``contact_errors`` and not asked again.

    ``board_path`` (the board's prim path) turns on the knife-board record: of each step's contacts of the link named "knife" (the knife's
    root link, which carries the blade's and the handle's colliders), those whose other body is the board (its prim or one under it) add
    their |impulse| / dt to ``step_board_force_n`` (N, 0.0 without one; contacts with the robot's links or any other object add nothing),
    and ``step_board_contact`` says which steps had one. ``board_contact`` is the episode's summary of them."""

    def __init__(self, links, dt, board_path=None):
        self.links, self.dt = list(links), float(dt)
        self.drift, self.q, self.contacts, self.contact_errors = [], [], [], {}
        self.board_path, self.board_force = board_path, []

    def record(self, run):
        i = len(self.q)
        mm, deg = (run.rows[-1].get("mount_drift_mm", np.nan), run.rows[-1].get("mount_drift_deg", np.nan)) if run.rows else (np.nan, np.nan)
        self.drift.append((mm, deg))
        self.q.append(np.asarray(run.arm.joints(), dtype=np.float64))
        board_n = 0.0
        for name, link in self.links:
            if name in self.contact_errors:
                continue
            try:
                contacts = link.contact_list()
            except Exception as err:  # noqa: BLE001 - the record says it; the run goes on
                self.contact_errors[name] = f"{type(err).__name__}: {err}"
                continue
            me = link.prim_path
            for c in contacts:
                imp = c.impulse
                imp = np.array([imp["x"], imp["y"], imp["z"]], float) if getattr(imp, "dtype", None) is not None and imp.dtype.names \
                    else np.asarray(imp, float)
                f = float(np.linalg.norm(imp)) / self.dt
                if f > 0.0:
                    other = str(c.body1 if c.body0 == me else c.body0)
                    self.contacts.append((i, name, other, f))
                    if name == "knife" and self.board_path is not None and (other == self.board_path or other.startswith(self.board_path + "/")):
                        board_n += f
        self.board_force.append(board_n)

    def board_contact(self, rows):
        """The episode's knife-board contact: ``{"max_n", "step", "t_s", "phase", "steps_in_contact"}`` from the per-step forces and the
        episode's physics-step ``rows`` (their ``t`` and ``phase``). Without a contact max_n is 0.0 and step, t_s and phase are None."""
        force = np.asarray(self.board_force, dtype=float)
        if not len(force):
            return None
        step = int(np.argmax(force))
        hit = bool(force[step] > 0.0)
        return {"max_n": float(force[step]) if hit else 0.0, "step": step if hit else None,
                "t_s": float(rows[step]["t"]) if hit else None, "phase": rows[step]["phase"] if hit else None,
                "steps_in_contact": int((force > 0.0).sum())}

    def arrays(self, q_cmd=None, kp=80.0, kd=5.0, limit=2.94):
        """The npz arrays: step_mount_drift (N, 2), step_q (N, 7), the contacts as four columns, and with ``q_cmd`` (N, 7) the modelled PD
        demand kp (q_cmd - q) - kd qdot per joint (qdot by finite difference; no feed-forward; "modelled, not measured") and its share of
        the drive's limit."""
        q = np.asarray(self.q, float).reshape(-1, 7)
        out = {"step_mount_drift": np.asarray(self.drift, np.float32).reshape(-1, 2), "step_q": q.astype(np.float32),
               "contact_step": np.array([c[0] for c in self.contacts], np.int32),
               "contact_link": np.array([c[1] for c in self.contacts], dtype=str),
               "contact_other": np.array([c[2] for c in self.contacts], dtype=str),
               "contact_force_n": np.array([c[3] for c in self.contacts], np.float32),
               "contact_errors": np.array([f"{k}: {v}" for k, v in self.contact_errors.items()], dtype=str)}
        if self.board_path is not None:
            force = np.asarray(self.board_force, dtype=np.float32).reshape(-1)
            out["step_board_force_n"] = force
            out["step_board_contact"] = force > 0.0
        if q_cmd is not None and len(q_cmd) == len(q) and len(q):
            qdot = np.vstack([np.zeros((1, 7)), np.diff(q, axis=0) / self.dt])
            demand = kp * (np.asarray(q_cmd, float) - q) - kd * qdot
            out["step_tau_pd_model_demand_nm"] = demand.astype(np.float32)
            out["step_tau_pd_model_over_limit"] = (np.abs(demand) >= limit).astype(np.bool_)
        return out


def write_episode_npz(path, R, rows, cmd_steps, blk, sim, W, dicing, cam_names=("front", "wrist"), extra=None):
    """The episode's arrays (ep_*.npz): what npz_to_lerobot.py reads (cmd, state, block, the images) and the per-step records of the solver.
    ``R`` are the policy ticks (run.rec), ``rows`` the physics steps of the episode, ``cmd_steps`` the commanded hand pose of each step.
    ``cam_names``: the cameras recorded, one images_<name> array each (--cameras; front and wrist by default). ``extra``: more arrays
    (the ElRobot's StepLog), written as they are."""
    np.savez_compressed(path, **{f"images_{n}": np.stack([r[n] for r in R]) for n in cam_names},
                            state=np.stack([r["state"] for r in R]),
                            cmd=np.stack([r["cmd"] for r in R]), t=np.array([r["t"] for r in R]),
                            block=blk.astype(np.float32), cmd_steps=np.stack(cmd_steps),
                            **({"joint_cmd_steps": np.asarray([r["q_cmd"] for r in rows], dtype=np.float32)}
                               if rows and "q_cmd" in rows[0] else {}),  # the ElRobot only: one joint command per physics step
                            **({"joint_cmd": np.stack([r["joint_cmd"] for r in R]).astype(np.float32)}
                               if R and "joint_cmd" in R[0] else {}),  # the ElRobot only: the joint command at each tick
                            steps=np.array([[r["t"], r.get("fx", 0.0), r.get("fy", 0.0), r.get("fz", 0.0),
                                             r.get("clear_mm", np.nan), r.get("pos_err_mm", np.nan),
                                             r.get("edge_z", np.nan), r.get("top_z", np.nan),
                                             r.get("edge_x", np.nan), r.get("edge_y", np.nan)] for r in rows],
                                           dtype=np.float32),
                            step_phase=np.array([r["phase"] for r in rows]),
                            tick_phase=np.array([r.get("phase", "") for r in R]),
                            tick_cuts_done=np.array([r.get("cuts_done", 0) for r in R], np.int16),
                            **({"final_x_world": (sim.positions() @ W[:3, :3].T + W[:3, 3]).astype(np.float32),
                                "final_piece": sim.piece_groups()[sim.pieces()].astype(np.int16)}
                               if dicing else {}),
                            **(extra or {}))


def refused_episode_info(args, seed, first, d, regrasp, robot_files, run):
    """The keys an ElRobot episode's JSON has when a unit was refused before the first recorded step (there is no npz)."""
    return {"seed": seed, "mode": args.mode, "draw": d, "regrasp": regrasp, "order_in_process": seed - first, "robot": args.robot,
            "knife": args.knife or EK.DEFAULT_KEY, "floor_plane_visible": floor_plane_record(args), "skybox": skybox_record(args),
            "robot_files": robot_files, "draw_range": run.draw_range, "retime": run.planner.take_records(),
            **({} if getattr(run, "board_gap_mm", None) is None else {"dice_board_gap_mm": run.board_gap_mm}),
            **({"others_kinematic": run.others_kinematic} if run.others_kinematic else {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=Path("Data/tofu_chefd"))
    ap.add_argument("--visual-background", default=str(packaged_spec_path()), metavar="SPEC|none",
                    help="spec JSON that replaces the 5c mesh background with a splat (visual only; collision and physics "
                         "stay as they are). 'none' runs the old 5c mesh background. Default: the packaged P1 spec; "
                         "see simfoundry/utils/splat_background.py and docs/BACKGROUND_SWAP.md")
    ap.add_argument("--visual-background-root", type=Path, default=None,
                    help="folder of the usdz and pose_json that the spec names. For the packaged spec the default is "
                         "SIMFOUNDRY_VISUAL_BACKGROUND_ROOT, then Data/visual_background in the checkout")
    ap.add_argument("--probe-out", type=Path, default=None,
                    help="test only: save the front and wrist cameras' segmentation channels and poses under "
                         "DIR/ep<seed>/ at the ticks of --probe-ticks (the cameras also render the segmentation)")
    ap.add_argument("--probe-ticks", type=int, nargs="*", default=[0, 25, 50, 75, 99],
                    help="the policy ticks --probe-out saves, counted before each tick is recorded")
    ap.add_argument("--photo", type=Path, default=Path("Data/tofu_reference/chefd_frame_17.9.png"))
    ap.add_argument("--mode", choices=["expert", "blind", "policy", "dice"], default="expert",
                    help="dice: the expert dices the block (--dice K1 K2 press cuts one way, then the other)")
    ap.add_argument("--dice", type=int, nargs=2, default=[3, 3], metavar=("K1", "K2"))
    ap.add_argument("--dice-descend", type=float, default=0.04, help="dice: the press cut's speed [m/s]")
    ap.add_argument("--dice-saw-cycles", type=int, default=0,
                    help="dice: opt-in real-aligned sawing cycles replacing vertical press (0 = legacy press cut)")
    ap.add_argument("--dice-saw-push-m", type=float, default=0.050, help="dice saw: forward push length [m]")
    ap.add_argument("--dice-saw-pull-m", type=float, default=0.039, help="dice saw: backward pull length [m]")
    ap.add_argument("--dice-saw-pitch-deg", type=float, default=6.5, help="dice saw: tip-down entry pitch [deg]")
    ap.add_argument("--dice-saw-speed", type=float, default=0.045, help="dice saw: blade linear speed [m/s]")
    ap.add_argument("--dice-home-saw", action="store_const", const=True, default=None,
                    help="--robot elrobot, --dice-saw-cycles > 0: the nominal home0 (check_home0's pose) is a hover pose over the food: the expert "
                         "stroke's start place and yaw (not the first saw stroke's own start), pitch --dice-saw-pitch-deg, z = the food's top + 12 mm "
                         "(the saw stroke's hover height), nothing raised -- instead of the expert stroke's start (pitch 30 deg) raised 8 cm. Off by "
                         "default: nothing changes (elrobot_home.py)")
    ap.add_argument("--food-footprint-mm", type=float, nargs=2, default=None, metavar=("L_MM", "W_MM"),
                    help="opt-in food box footprint [mm] (None = fitted from scene/photo)")
    ap.add_argument("--wrist-mount-json", type=Path, default=None,
                    help="opt-in pinned wrist camera mount JSON (None = default EO.WRIST_MOUNT_PATH)")
    ap.add_argument("--wrist-focal-mm", type=float, default=None,
                    help="opt-in wrist camera focal length [mm] (None = default EO.FRONT_FOCAL_MM 24.0)")
    ap.add_argument("--render-16-9-resize", action="store_true",
                    help="opt-in: render top/wrist at 16:9 (448x252) with real apertures then PIL BILINEAR resize to policy size")
    ap.add_argument("--wrist-render-16-9-resize", action="store_true",
                    help="opt-in: render the WRIST camera at 16:9 (448x252, the mount file's aperture) then PIL BILINEAR resize to --img x --img; "
                         "the top camera is untouched (its --top-size is rendered directly). --render-16-9-resize does both cameras")
    ap.add_argument("--dice-plan-only", action="store_true", help="dice: write each seed's placement and knife plan, no episode")
    ap.add_argument("--dice-skip-unclear", action="store_true", help="dice: skip a seed whose knife plan does not clear (demos)")
    ap.add_argument("--dice-eval", action="store_true",
                    help="with --mode policy: a dicing episode (same food placement as the dice demos, dice outcome); the "
                         "policy is sent the finished-cut count too")
    ap.add_argument("--floor-ref", choices=["collider", "solver"], default="collider",
                    help="--edge-floor-mm against the board's collider top, or against the tofu solver's board plane "
                         "(the LiDAR board's collider-top measure is wrong). A rule that knows the board's height.")
    ap.add_argument("--policy-port", type=int, default=6000, help="policy: the policy server's port")
    ap.add_argument("--episode-s", type=float, default=12.0, help="policy: episode length [s]")
    ap.add_argument("--action-mode", choices=["absolute", "delta", "support-log", "joint"], default="absolute",
                    help="policy: the action is the hand pose to reach, or its change from the hand's pose now; "
                         "support-log: the z slot holds ln(h + eps), h = the knife edge's lowest point above the solver's "
                         "board plane [m]")
    ap.add_argument("--joint-state-meta", type=Path, default=None,
                    help="--robot elrobot --mode policy --action-mode joint, the ElRobot's only action mode (the action is seven joint "
                         "targets, elrobot_joint_policy): the meta file dice_to_lerobot.py wrote with the dataset the policy learned; "
                         "it names the policy's state columns")
    ap.add_argument("--support-meta", type=Path, default=None,
                    help="support-log: the dataset's meta/support_height.json; its state_support, state_dim and "
                         "drop_near_constant give the layout of the policy's state (absent: the hand alone, 9 entries)")
    ap.add_argument("--edge-floor-mm", type=float, default=None,
                    help="policy: a RULE, not the policy: lift any commanded pose whose knife edge would go below the "
                         "board's collider top + this [mm] (it knows the board's height; report it apart)")
    ap.add_argument("--max-step-m", type=float, default=0.03, help="policy: largest hand move per tick [m]")
    ap.add_argument("--max-step-deg", type=float, default=20.0, help="policy: largest hand turn per tick [deg]")
    ap.add_argument("--wrench-cap", type=float, nargs=2, default=[50.0, 5.0],
                    help="largest force [N] and moment [N m] of the tofu passed to PhysX")
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 5], help="first seed and count")
    ap.add_argument("--blind-from", type=Path, default=None, help="blind: the expert episode npz to replay")
    ap.add_argument("--nominal", action="store_true", help="no random draw: the block where it was fitted, the cook's stroke")
    ap.add_argument("--material", default="firm_tofu", choices=sorted(PRESETS))
    ap.add_argument("--dx", type=float, default=4.0e-3)
    ap.add_argument("--physics-hz", type=float, default=120.0)
    ap.add_argument("--policy-hz", type=float, default=10.0)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--track-objects", nargs="*", default=[],
                    help="object names (or categories) to log at every physics step with their contacts (ep_*_track.npz)")
    ap.add_argument("--diag-objects", nargs="*", default=[],
                    help="DIAGNOSIS ONLY, never a scene setting: objects whose mass / friction the next two options change")
    ap.add_argument("--diag-mass-scale", type=float, default=1.0)
    ap.add_argument("--diag-friction", type=float, default=None, help="static and dynamic friction of their materials")
    ap.add_argument("--overview-fps", type=float, default=0.0,
                    help="with --overview: also write wide frames at this rate of simulated time (JPEG, for videos)")
    ap.add_argument("--overview", type=int, nargs=2, default=None, metavar=("W", "H"),
                    help="add a wide third camera that sees the whole robot and the board (pictures only, not policy input)")
    ap.add_argument("--top-camera", type=Path, default=None,
                    help="a top camera: research 3's topdown_camera JSON (pose, field of view, fit). The sim's top sensor takes "
                         "its pose; the file is checked, and the sensor is checked against it before the first episode")
    ap.add_argument("--cameras", default=None, metavar="NAMES",
                    help="the cameras made and recorded: a comma list of front, wrist, top. Default front,wrist (and top with "
                         "--top-camera). wrist is required; top needs --top-camera; front may be left out")
    ap.add_argument("--background", choices=list(BG.BACKGROUNDS), default=None,
                    help="the scene the run is in, by name (backgrounds.py: research 3's plan). kitchen_mesh: the 5c mesh; kitchen_p1: the "
                         "packaged splat. The other four are replaced meshes and need --background-placement. Default: as before (the splat)")
    ap.add_argument("--background-placement", type=Path, default=None, metavar="JSON",
                    help="a replaced --background's placement file (bg_placement/write_placement.py); required for one, refused otherwise")
    ap.add_argument("--top-size", type=int, nargs=2, default=None, metavar=("W", "H"),
                    help="--top-camera: the render's size (default: the JSON's image size); needs --top-camera")
    ap.add_argument("--warmup-renders", type=int, default=15,
                    help="renders before an episode's first tick, so DLSS's history holds the new block (3 left ghosts)")
    ap.add_argument("--physx-enhanced-determinism", action="store_true",
                    help="set PhysX's enhanced determinism on the physics scene before it is simulated (repeatability test)")
    ap.add_argument("--shift", type=float, default=0.02, help="block shift on the board, +- [m]")
    ap.add_argument("--yaw-deg", type=float, default=20.0, help="block turn, +- [deg]")
    ap.add_argument("--start-jitter", type=float, default=0.02, help="knife start, +- per axis [m]")
    ap.add_argument("--tilt-deg", type=float, nargs=2, default=[20.0, 40.0])
    ap.add_argument("--descend", type=float, nargs=2, default=[0.05, 0.10], help="descent speed range [m/s]")
    ap.add_argument("--robot-standoff", type=float, default=0.52)
    ap.add_argument("--robot-side", choices=["behind", "stage14"], default="behind",
                    help="behind: behind the board facing the clip's camera (tofu_og_cut.py); stage14: on the line from "
                         "where stage 14 put the robot to the food, facing the food (a top-down capture has no 'behind')")
    ap.add_argument("--fit-support", default="board", help="what the food rests on in the frame (fit_food's board)")
    ap.add_argument("--food-on-board", action="store_true", help="move the fitted food onto the cutting board")
    ap.add_argument("--food-shape", choices=["box", "hull", "mesh"], default="box",
                    help="the solid the solver fills (real2sim.fit_food); mesh is the scene's food as reconstructed")
    ap.add_argument("--no-photo-fit", action="store_true", help="keep the scene's food size (fit_food fit=False)")
    ap.add_argument("--food-albedo", choices=["tofu", "material"], default="tofu",
                    help="tofu: every food is drawn in the tofu's colours; material: the colours of the --material's food "
                         "(simfoundry/cutting/food_albedo.py; a material without colours is refused). Drawing only")
    ap.add_argument("--mass-from-scene", action="store_true",
                    help="density = the scene's mass for the food (stage 11, the VL model's estimate) over the solid's "
                         "volume, so the solver's food weighs what the scene says")
    ap.add_argument("--food-height", type=float, default=None,
                    help="block height [m] instead of the fitted one (a setting while the scene's thickness is open)")
    ap.add_argument("--food-mass-g", type=float, default=None,
                    help="the food's mass [g]: with --food-density the box's height is mass / (density x the fitted "
                         "footprint), so a mass estimate and a density set the thickness instead of a hand-picked one")
    ap.add_argument("--food-density", type=float, default=None,
                    help="the food's density [kg/m3] (stage 11's VL answer for the LiDAR tofu: 1100); else the preset's")
    ap.add_argument("--food-mass-source", default=None, help="where the food's mass came from, recorded with each episode")
    ap.add_argument("--food-thickness-mm", type=float, default=None,
                    help="the food's measured thickness [mm]: the box's height, the footprint staying as fitted (the "
                         "mass follows from the density)")
    ap.add_argument("--food-thickness-source", default=None, help="where --food-thickness-mm came from, recorded")
    ap.add_argument("--food-density-source", default=None, help="where --food-density came from, recorded")
    ap.add_argument("--level-board", action="store_true",
                    help="lay the board flat by its thinnest axis (an asset whose frame is not z-up); its top = mesh top")
    ap.add_argument("--approach-ang-speed", type=float, default=0.4,
                    help="largest turn rate on the way to the stroke [rad/s]: faster, the IK falls behind by a centimetre")
    ap.add_argument("--wrist", type=float, nargs=3, default=[0.06, 0.0, -0.10],
                    help="wrist camera in the end-effector frame [m]; it looks along the fingers")
    ap.add_argument("--min-piece", type=float, default=0.2)
    ap.add_argument("--max-dig-mm", type=float, default=1.0)
    ap.add_argument("--max-board-move-mm", type=float, default=2.0)
    ap.add_argument("--max-hand-drift-deg", type=float, default=5.0)
    ap.add_argument("--clear", nargs="*", default=["paper_towel"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--robot", choices=["franka", "elrobot"], default="franka",
                    help="the arm: the Franka of the scene (default), or the two-arm runner's ElRobot on --robot-base-json")
    ap.add_argument("--robot-base-json", type=Path, default=None,
                    help="elrobot: the robot base file: pos_m (world m, the base link's origin) and yaw_rad (world z turn) are required")
    ap.add_argument("--tofu-yaw-file", type=Path, default=None,
                    help="elrobot dice: the placement rule's yaw file (rule v9b addendum 3): the tofu's nominal yaw turned by its offset; "
                         "tied to the base file by md5 (no offset is typed by hand)")
    ap.add_argument("--tofu-yaw-rule", type=Path, default=None,
                    help="elrobot dice: the rule's file the yaw file names (its md5 must equal the yaw file's rule_md5)")
    ap.add_argument("--dice-board-gap-mm", type=float, default=None,
                    help="--robot elrobot --mode dice: how far above the board's top the dice stroke's knife edge is sent [mm] (default 1.0, "
                         "tofu_og_cut.BOARD_GAP; 0 touches the board, a negative value aims below it). Within [-2.0, 2.0]. Only the "
                         "dice stroke uses it: the nominal home, the expert stroke and the Franka keep BOARD_GAP")
    ap.add_argument("--knife", choices=list(EK.KNIFES), default=None,
                    help="--robot elrobot, required (no default): the knife (elrobot_knife.KNIFES: its USD, mount, solver knife, hulls and "
                         "hand points are one bundle). setup.json's knife and each episode's knife record the one used")
    ap.add_argument("--knife-material", choices=("realistic_stainless",), default=None,
                    help="--robot elrobot, opt-in visual-only runtime material override on the in-memory USD stage "
                         "(knife_material.py: stainless blade/bolster + non-metallic handle; never modifies USD files, physics, "
                         "collisions, or knife pins)")
    ap.add_argument("--robot-material", choices=("white_painted",), default=None,
                    help="--robot elrobot, opt-in visual-only runtime material override for the robot's visual meshes on the "
                         "in-memory USD stage (knife_material.py: neutral white non-metallic painted finish; never modifies USD "
                         "files, collisions, joints, mass, or other objects)")
    ap.add_argument("--floor-plane-visible", type=int, choices=(0, 1), default=None,
                    help="--robot elrobot, required (no default): 1 renders OmniGibson's floor plane, 0 hides it (its collision stays). The "
                         "plane lies at z 0, the counter's top in these scenes, so a visible one paints over every part of a background "
                         "mesh below it (2026-12-03). setup.json's floor_plane records it")
    ap.add_argument("--skybox", choices=("og", "neutral"), default=None,
                    help="--robot elrobot, required (no default): og keeps OmniGibson's dome texture (sky.jpg, a saturated blue that squeezes "
                         "a colour-temperature draw of 3700 K into 1360 K on the board); neutral puts a grey of the same board luminance on "
                         "the dome (neutral_sky.py: made here, nothing downloaded), so the drawn colour temperature reaches the board. "
                         "setup.json's and each episode's skybox record it")
    ap.add_argument("--plan-budget-s", type=float, default=None,
                    help="--robot elrobot --mode dice: the most planning time [s] one episode may take (the place search, every unit's "
                         "retiming and the checks); past it the episode is refused and the run goes on to the next seed. Default "
                         "300 (elrobot_timing.PLAN_BUDGET_S)")
    ap.add_argument("--self-eye-gate", choices=("stop", "record"), default=None,
                    help="--robot elrobot --mode dice: what a unit under the knife-self or eye bar does (elrobot_self_eye). stop (the "
                         "default): it is not run and the episode ends. record: it runs and the outcome says so (a plumbing run)")
    ap.add_argument("--robot-base-rule", type=Path, default=None,
                    help="elrobot: the placement rule's file the base file was written under; its md5 must equal the base file's rule_md5 "
                         "(needed when the base file carries z_cap_m)")
    args = ap.parse_args()
    if args.action_mode == "support-log" and args.mode != "policy":
        ap.error("--action-mode support-log needs --mode policy")
    if args.support_meta is not None and args.action_mode != "support-log":
        ap.error("--support-meta needs --action-mode support-log")
    topcam = None  # --top-camera: the checked file (top_camera.py), None without the flag
    if args.top_size is not None and args.top_camera is None:
        ap.error("--top-size needs --top-camera")
    if args.top_camera is not None:  # refused before the simulator starts: the file's checks, and its fit through the sensor's model
        import top_camera as TC  # noqa: E402 - pure numpy: the file is checked before Isaac Sim starts

        try:
            topcam = TC.load(args.top_camera, REAL_ASPECT_RENDER_WH if args.render_16_9_resize else args.top_size)
            TC.check_scene(topcam, args.scene / T.SCENE_JSON)  # the file was fitted in this scene, not another one
            TC.fit_check(topcam)
        except TC.TopCameraError as err:
            ap.error(str(err))
    # the cameras made and recorded, and the cameras the policy is sent (camera_sets: never the top camera unless --cameras names it)
    try:
        cam_names, send_cams = camera_sets(args.cameras, topcam is not None)
    except CameraError as err:
        ap.error(str(err))
    EO, robot_base, robot_files, mount_T, T_G_knife = None, None, None, None, None
    zcap_rule, tofu_spot = None, None  # --robot elrobot: the checked rule file (with z_cap_m), the base file's tofu spot
    tofu_yaw = None  # --robot elrobot --tofu-yaw-file: the checked yaw file (tofu_yaw.read_yaw), else None
    if args.robot == "elrobot":  # refused before the simulator starts: the mode, the base file, the pins and the mount files
        if args.robot_base_json is None:
            ap.error("--robot elrobot needs --robot-base-json")
        if args.mode not in ("expert", "dice") and not (args.mode == "policy" and args.action_mode == "joint"):
            ap.error("--robot elrobot runs the expert stroke or the dice: --mode expert or --mode dice, or the joint policy: "
                     "--mode policy --action-mode joint")
        import elrobot_draw as DR  # noqa: E402 - the draw's ranges from the base file (pure)
        import elrobot_onearm as EO  # noqa: E402 - the ElRobot's constants and pinned files; no simulator import
        import elrobot_self_eye as SE  # noqa: E402 - the dice's knife-self and eye checks on each unit before it runs (pure)
        import elrobot_timing as TM  # noqa: E402 - the episode's time split, the outcome's timing (pure)

        if args.knife is None:  # no default: a run of the 312 never takes the knife by omission (the draw ranges' reason)
            ap.error(f"--robot elrobot needs --knife KEY (no default; one of {', '.join(EK.KNIFES)})")
        if args.floor_plane_visible is None:  # no default: what the cameras see is stated, never taken by omission
            ap.error("--robot elrobot needs --floor-plane-visible 0 or 1 (no default)")
        if args.skybox is None:
            ap.error("--robot elrobot needs --skybox og or neutral (no default)")
        if args.self_eye_gate is not None and args.mode != "dice":
            ap.error("--self-eye-gate is the dice's: --mode dice")
        if args.dice_board_gap_mm is not None and args.mode != "dice":
            ap.error("--dice-board-gap-mm is the dice's: --mode dice")
        if args.dice_board_gap_mm is not None and not (math.isfinite(args.dice_board_gap_mm) and -2.0 <= args.dice_board_gap_mm <= 2.0):
            ap.error(f"--dice-board-gap-mm must be a finite number from -2.0 to 2.0 mm, not {args.dice_board_gap_mm}")
        board_gap = (1.0, "default") if args.dice_board_gap_mm is None else (args.dice_board_gap_mm, "CLI")
        if args.plan_budget_s is not None and args.mode != "dice":
            ap.error("--plan-budget-s is the dice's: --mode dice")
        if args.plan_budget_s is not None and not args.plan_budget_s > 0:  # also a nan
            ap.error(f"--plan-budget-s must be above 0, not {args.plan_budget_s}")
        plan_budget = (TM.PLAN_BUDGET_S, "default") if args.plan_budget_s is None else (args.plan_budget_s, "--plan-budget-s")
        import elrobot_joint_policy as JP  # noqa: E402 - the joint policy's state, targets and episode (pure)

        if args.mode == "policy":
            if args.joint_state_meta is None:
                ap.error("the ElRobot's joint policy needs --joint-state-meta (dice_to_lerobot.py writes it with the dataset)")
            if args.edge_floor_mm is not None:
                ap.error("--edge-floor-mm raises the Franka's hand target: the ElRobot's joint policy has none")
            try:
                joint_meta = JP.load_meta(args.joint_state_meta)
            except JP.MetaError as err:
                ap.error(str(err))
        elif args.joint_state_meta is not None or args.action_mode == "joint":
            ap.error("--action-mode joint and --joint-state-meta are the ElRobot policy's: --mode policy")
        from t2_asset_guard import check_robot_pins  # noqa: E402

        pins = check_robot_pins()
        try:
            EK.check_file(EK.get(args.knife)["usd"], "the knife's USD")  # the knife's own files are the bundle's pins, whichever knife it is
            EK.check_file(EK.get(args.knife)["hulls"], "the knife's hulls")
            EK.check_file(EK.get(args.knife)["hand_points"], "the knife's hand points")
            EK.check_textures(EK.get(args.knife))
        except EK.KnifeError as err:
            ap.error(str(err))
        try:
            robot_base = EO.load_base(args.robot_base_json)
            # the support the base file declares against the box the runner builds (setup.json keeps the result)
            footprint = EO.check_base_footprint(robot_base["content"], args.robot_base_json)
        except EO.BaseError as err:
            ap.error(str(err))
        # the draw's ranges are the base file's (dice.draw, elrobot_draw): the command line may only repeat them. The same command
        # line is read again without the five defaults, to tell what was given from what the parser filled in
        parsed = {name: getattr(args, name) for name in DR.ARGS}
        ap.set_defaults(**{name: None for name in DR.ARGS})
        given = vars(ap.parse_known_args()[0])
        try:
            drawn, robot_base["draw_record"] = DR.bind(robot_base["draw"], robot_base["sha256"], args.robot_base_json,
                                                       {name: given[name] for name in DR.ARGS}, parsed)
        except DR.DrawError as err:
            ap.error(str(err))
        for name, value in drawn.items():
            setattr(args, name, value)
        try:  # both cutting directions come from the base file too (a trial base's plan chooses them)
            EO.require_directions(robot_base)
        except EO.BaseError as err:
            ap.error(str(err))
        if args.dice_home_saw and int(args.dice_saw_cycles or 0) <= 0:
            ap.error("--dice-home-saw is the sawing run's home: --dice-saw-cycles > 0")
        import tofu_spot as TS  # noqa: E402 - the base file's tofu spot (pure)

        zcap_rule = None
        if robot_base["z_cap"] is not None or args.robot_base_rule is not None:  # the rule's file, its md5 computed here
            if args.robot_base_rule is None:
                ap.error("the base file carries z_cap_m: name the rule it was written under with --robot-base-rule")
            try:
                zcap_rule = ZC.check_rule(robot_base["content"], args.robot_base_rule)
            except ZC.CapError as err:
                ap.error(str(err))
        # the rule capped the dice's path; the expert stroke was not checked. The joint policy learns that path: its commands above the cap
        # are recorded, never cut or judged
        if robot_base["z_cap"] is not None and args.mode not in ("dice", "policy"):
            ap.error("the base file's z_cap_m is the dice's knife height cap: --mode dice (or the joint policy's --mode policy)")
        try:
            tofu_spot = TS.read_spot(robot_base["content"])  # None without the key: the food stays at put_on_board's place
        except TS.SpotError as err:
            ap.error(f"{args.robot_base_json}: {err}")
        if args.tofu_yaw_file is not None:  # rule v9b addendum 3: the nominal yaw, tied to this base file and to its rule's file by md5
            if not (args.mode == "dice" or (args.mode == "policy" and args.dice_eval)) or args.robot_side != "stage14" \
                    or not args.food_on_board:  # a policy judged on dicing starts from the demonstrations' food
                ap.error("--tofu-yaw-file turns put_on_board's food: --mode dice --robot-side stage14 --food-on-board (or the joint "
                         "policy judged on dicing: --mode policy --dice-eval)")
            if args.tofu_yaw_rule is None:
                ap.error("--tofu-yaw-file needs --tofu-yaw-rule (the rule's file the yaw file names)")
            try:
                yaw_raw = args.tofu_yaw_file.read_bytes()
                tofu_yaw = TY.read_yaw(json.loads(yaw_raw.decode("utf-8")), TY.md5_of(args.robot_base_json), args.tofu_yaw_rule)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, TY.YawError) as err:
                ap.error(f"{args.tofu_yaw_file}: {err}")
            tofu_yaw.update(path=str(args.tofu_yaw_file), sha256=hashlib.sha256(yaw_raw).hexdigest())
        elif args.tofu_yaw_rule is not None:
            ap.error("--tofu-yaw-rule needs --tofu-yaw-file")
        mount_T, mount_sha, mount_path = EO.right_wrist_mount(path=args.wrist_mount_json)
        wrist_focal_mm = EO.FRONT_FOCAL_MM if args.wrist_focal_mm is None else float(args.wrist_focal_mm)
        mount_rec = EO.load_knife_mount_pinned(args.knife)
        T_G_knife = mount_rec["T"]
        robot_files = {"robot_usd": {"path": EO.ROBOT_USD_PATH, "sha256": pins["usd_no_knife"]["sha256"]},
                       "knife_usd": {"path": EK.get(args.knife)["usd"]["path"], "sha256": EK.get(args.knife)["usd"]["sha256"]},
                       "knife_mount": {"path": EK.get(args.knife)["mount"]["path"], "file_sha256": mount_rec["file_sha256"],
                                       "T_sha256": mount_rec["T_sha256"]},
                       "wrist_mount": {"path": mount_path, "sha256": mount_sha, "side": "right", "focal_mm": wrist_focal_mm},
                       "robot_base": {"path": robot_base["path"], "sha256": robot_base["sha256"], "content": robot_base["content"]},
                       "robot_base_rule": zcap_rule, "footprint_check": footprint}
        if tofu_yaw is not None:
            robot_files["tofu_yaw"] = tofu_yaw
    elif args.robot_base_json is not None:
        ap.error("--robot-base-json needs --robot elrobot")
    elif args.self_eye_gate is not None:
        ap.error("--self-eye-gate needs --robot elrobot")
    elif args.dice_board_gap_mm is not None:
        ap.error("--dice-board-gap-mm needs --robot elrobot")
    elif args.knife is not None:
        ap.error("--knife needs --robot elrobot")
    elif args.dice_home_saw:
        ap.error("--dice-home-saw needs --robot elrobot")
    elif args.knife_material is not None:
        ap.error("--knife-material needs --robot elrobot")
    elif args.robot_material is not None:
        ap.error("--robot-material needs --robot elrobot")
    elif args.floor_plane_visible is not None:
        ap.error("--floor-plane-visible needs --robot elrobot (the Franka's runs draw the floor plane as before)")
    elif args.skybox is not None:
        ap.error("--skybox needs --robot elrobot (the Franka's runs keep OmniGibson's sky as before)")
    elif args.plan_budget_s is not None:
        ap.error("--plan-budget-s needs --robot elrobot")
    elif args.action_mode == "joint" or args.joint_state_meta is not None:
        ap.error("--action-mode joint and --joint-state-meta need --robot elrobot")
    elif args.tofu_yaw_file is not None or args.tofu_yaw_rule is not None:
        ap.error("--tofu-yaw-file needs --robot elrobot")
    elif args.robot_base_rule is not None:
        ap.error("--robot-base-rule needs --robot elrobot")
    # read and checked here, before Isaac Sim starts: a missing file or a scene that is not the spec's stops the run now
    visual_bg = load_run_visual_background(args)
    background_run = background_static_for_run(args, visual_bg)  # None without --background
    # the layout of the policy's state, from the dataset it was trained on: the hand alone unless its meta says append
    support_meta = json.loads(args.support_meta.read_text()) if args.support_meta is not None else {}
    state_mode = support_state_mode(support_meta) if args.support_meta is not None else "none"
    drop_near_constant = support_drop_near_constant(support_meta) if args.support_meta is not None else False
    # a dataset from before the key has s appended and its fingers kept, so its state is ten long
    state_dim = support_meta.get("state_dim",
                                 (7 if drop_near_constant else 9) + (1 if state_mode == "append" else 0))
    dicing = args.mode == "dice" or args.dice_eval  # the expert dices, or a policy is judged on dicing
    os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t_wall = time.time()

    import imageio.v2 as imageio

    rec = load_reconstruction(args.scene)
    H0, W0_ = imageio.imread(args.photo).shape[:2]
    if args.food_albedo == "material":
        try:
            FA.food_colors(args.material)
        except ValueError as err:
            raise SystemExit(str(err)) from None
    if args.food_height is not None and args.food_shape != "box":
        raise SystemExit("--food-height sets a box's height; it has no meaning for --food-shape " + args.food_shape)
    if args.food_mass_g is not None and (args.food_density is None or args.food_shape != "box"
                                         or args.food_height is not None or args.mass_from_scene):
        raise SystemExit("--food-mass-g sets a box's height: it needs --food-density, --food-shape box, and neither "
                         "--food-height nor --mass-from-scene")
    if args.food_thickness_mm is not None and (args.food_shape != "box" or args.food_height is not None
                                               or args.food_mass_g is not None or args.mass_from_scene):
        raise SystemExit("--food-thickness-mm sets a box's height: it needs --food-shape box, and none of --food-height, "
                         "--food-mass-g, --mass-from-scene")
    fitted = fit_food(rec, (W0_, H0), board=args.fit_support, shape=args.food_shape, fit=not args.no_photo_fit)
    if args.robot_side == "stage14":
        scene0 = json.loads((args.scene / T.SCENE_JSON).read_text())
        r0 = np.asarray(scene0["state"]["registry"]["object_registry"]["robot0"]["root_link"]["pos"], float)
        target = rec.find("board").mesh.vertices.mean(axis=0) if args.food_on_board else fitted.shape.vertices.mean(axis=0)
        facing = (target[:2] - r0[:2]) / np.linalg.norm(target[:2] - r0[:2])
        across = np.array([-facing[1], facing[0]])  # the robot's left: the knife's tip points there
        if tofu_yaw is not None:  # rule v9b addendum 3: this scene's psi0 must be the file's; then across turned by the offset
            try:
                tofu_yaw["psi0_scene_deg"] = TY.check_psi0(tofu_yaw, across)
            except TY.YawError as err:
                raise SystemExit(f"refused: {err}")
            across = np.asarray(TY.turn(across, tofu_yaw["offset_deg"]), dtype=float)
    board_pose = None
    if args.level_board:
        scene0 = json.loads((args.scene / T.SCENE_JSON).read_text())
        board_pose = level_board(rec, scene0["state"]["registry"]["object_registry"])
    if args.food_on_board:
        top = float(rec.find("board").mesh.vertices[:, 2].max()) if args.level_board else None
        fitted = put_on_board(rec, fitted, across, board_z=top)
    spot_d, spot_rec, zcap, zcap_top = None, None, None, None  # --robot elrobot: the tofu spot's move, its record, the cap, the board's top
    if EO is not None:  # the base file's tofu spot and knife height cap, checked against this scene before the simulator starts
        # the levelled board's top, as put_on_board was given it: the cap is measured from it (None when the board is not levelled)
        zcap_top = float(rec.find("board").mesh.vertices[:, 2].max()) if args.food_on_board and args.level_board else None
        if tofu_spot is not None:  # the spot is this scene's, its origin recomputed from the placed board (tofu_spot.check_spot)
            if not args.food_on_board:
                raise SystemExit("refused: the base file's tofu_spot is measured from put_on_board's board centre: --food-on-board")
            origin = ZC.board_centre_xy(rec.find("board").mesh.vertices)
            scene_sha = hashlib.sha256((args.scene / T.SCENE_JSON).read_bytes()).hexdigest()
            try:
                nominal = TS.check_spot(tofu_spot, origin, scene_sha)
            except TS.SpotError as err:
                raise SystemExit(f"refused: {err}")
            spot_d = np.asarray(tofu_spot["xy_m"], dtype=float)
            spot_rec = {"xy_m": spot_d.tolist(), "origin_world_m": origin, "nominal_world_m": nominal, "scene_json_sha256": scene_sha,
                        "rule": tofu_spot.get("rule")}
        if robot_base["z_cap"] is not None:  # the cap in the world: the board's top + z_cap_m (as the rule's path check took it)
            if zcap_top is None:
                raise SystemExit("refused: z_cap_m is measured from the levelled board's top: --food-on-board --level-board")
            zcap = ZC.cap_abs(zcap_top, robot_base["z_cap"]["z_cap_m"])
    if args.food_footprint_mm is not None:  # opt-in real-aligned footprint [mm]; None leaves photo/scene fit untouched
        bs = np.array(fitted.placement.block_size, float)
        bs[0], bs[1] = 1e-3 * float(args.food_footprint_mm[0]), 1e-3 * float(args.food_footprint_mm[1])
        fitted = replace(fitted, placement=replace(fitted.placement, block_size=bs))
    if args.food_height is not None:  # the bottom stays on the board, the block grows or shrinks upwards
        bs = np.array(fitted.placement.block_size, float)
        bs[2] = args.food_height
        fitted = replace(fitted, placement=replace(fitted.placement, block_size=bs))
    if args.food_mass_g is not None:  # the bottom stays on the board, the footprint stays as fitted
        bs = np.array(fitted.placement.block_size, float)
        bs[2] = 1e-3 * args.food_mass_g / (args.food_density * bs[0] * bs[1])
        fitted = replace(fitted, placement=replace(fitted.placement, block_size=bs))
    if args.food_thickness_mm is not None:  # the bottom stays on the board, the footprint stays as fitted
        bs = np.array(fitted.placement.block_size, float)
        bs[2] = 1e-3 * args.food_thickness_mm
        fitted = replace(fitted, placement=replace(fitted.placement, block_size=bs))
    place = fitted.placement
    material = PRESETS[args.material]
    if args.food_density is not None:
        material = replace(material, density=args.food_density)
    food_volume = float(np.prod(place.block_size)) if args.food_shape == "box" else float(place.local_mesh.volume)
    stage11 = json.loads((args.scene / OBJECTS_INFO).read_text())
    stage11_mass = next((float(e["mass"]) for e in stage11.values() if e.get("name") == fitted.food.name), None)
    if args.mass_from_scene:
        material = replace(material, density=stage11_mass / food_volume)
    food_params = {
        "mass_kg": material.density * food_volume,
        "mass_source": args.food_mass_source or ("stage11" if args.mass_from_scene else "density x solid volume"),
        "thickness_m": float(place.block_size[2]),
        "thickness_source": args.food_thickness_source or (
            "--food-height" if args.food_height is not None else "mass / density / footprint"
            if args.food_mass_g is not None else "--food-thickness-mm" if args.food_thickness_mm is not None
            else "photo fit" if not args.no_photo_fit else "scene mesh"),
        "density": material.density,
        "density_source": args.food_density_source or (
            "stage11 mass / solid volume" if args.mass_from_scene else "--food-density"
            if args.food_density is not None else f"preset {args.material}"),
        "footprint_m": place.block_size[:2].tolist(), "stage11_mass_kg": stage11_mass, "shape": args.food_shape}
    print(f"[eps] food: {args.food_shape}, {np.round(1e3 * place.block_size, 1).tolist()} mm, {1e6 * food_volume:.1f} cm3, "
          f"density {material.density:.0f} kg/m3, {1e3 * material.density * food_volume:.1f} g", flush=True)

    from simfoundry import configure_omnigibson_data_path

    configure_omnigibson_data_path(force=False)
    import omnigibson as og  # noqa: E402
    from omnigibson.macros import gm  # noqa: E402

    from simfoundry.utils.og_utils import apply_teleop_omnigibson_macros  # noqa: E402

    apply_teleop_omnigibson_macros(enable_tr=False)
    gm.ENABLE_OBJECT_STATES = False
    dt = 1.0 / args.physics_hz
    og.launch(physics_dt=dt, rendering_dt=dt, sim_step_dt=dt, device="cpu")
    if args.physx_enhanced_determinism:
        # Identical runs part before the policy acts (evals_det, 19:11). A scene-creation flag, so it is set while the
        # simulator is still stopped; the thread count (/persistent/physics/numThreads) is left alone, because Kit
        # may write /persistent settings back to the config every Isaac Sim on this machine reads.
        from pxr import PhysxSchema  # noqa: E402

        scene_prim = og.sim._physics_context.get_current_physics_scene_prim()
        PhysxSchema.PhysxSceneAPI.Apply(scene_prim).CreateEnableEnhancedDeterminismAttr(True)
    import warp as wp  # noqa: E402,F401 - after og.launch (Kit's own Warp)
    from omnigibson.controllers import IsGraspingState  # noqa: E402

    from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
    from simfoundry.cutting.og_cosim import FoodPoints, PhysicsStepCoupler, collider_hulls, handle_centre, write_knife_usd  # noqa: E402,E501
    from simfoundry.utils.scene_utils import load_json_with_absolute_usd_paths  # noqa: E402
    from omnigibson.utils.asset_utils import get_dataset_path  # noqa: E402

    config = SimConfig(dx=args.dx)
    Coupler = capped_coupler(PhysicsStepCoupler, *args.wrench_cap)

    def new_sim():
        return MPMCuttingSim(material, place.block_size, knife=(CHEF_KNIFE if EO is None else EK.get(args.knife)["mpm"]["geometry"]), config=config, device="cuda:0",
                             inside=None if args.food_shape == "box" else place.inside)

    sim = new_sim()
    S0 = place.sim_from_world(sim.block_min)
    W0 = np.linalg.inv(S0)
    if args.robot_side == "stage14":
        left_sim = S0[:3, :3] @ np.array([across[0], across[1], 0.0])
        knife_yaw = 0.0 if left_sim[0] >= 0.0 else math.pi
    else:
        right_sim = S0[:3, :3] @ rec.cam_to_world[:3, 0]
        knife_yaw = 0.0 if right_sim[0] >= 0.0 else math.pi
    lo, hi = sim.block_min, sim.block_max
    centre_w = W0[:3, :3] @ (0.5 * (lo + hi)) + W0[:3, 3]
    if tofu_yaw is not None:  # the food as built has the yaw file's psi (put_on_board laid it along the turned across)
        try:
            tofu_yaw["psi_built_deg"] = TY.check_built(tofu_yaw, W0)
        except TY.YawError as err:
            raise SystemExit(f"refused: {err}")
    if EO is not None:  # the base file's tofu spot: the food, its solver frame and so the home pose move (path_check_v7.shifted)
        if spot_d is not None:
            W0, centre_w = ZC.shift_frames(W0, centre_w, spot_d)
            S0 = np.linalg.inv(W0)
    traj0 = cook_stroke(sim, knife_yaw, board_gap=T.BOARD_GAP)
    home0_nominal, home_check = None, None
    if EO is not None:  # the placement rule's check, on the CPU before the simulator: q_home0 is the IK answer for the nominal home0
        cook_start = T.knife_world(traj0.state(0.0)[0], W0)
        home0_nominal = cook_start.copy()
        home0_nominal[2, 3] += 0.08  # the nominal home pose: the knife's start, raised 8 cm (the approach's start, as the franka's)
        if args.dice_home_saw:  # a sawing run's home: the expert start's place and yaw hovering at the saw pitch and height (elrobot_home.saw_home0)
            top_world = float((W0[:3, :3] @ hi + W0[:3, 3])[2])
            home0_nominal = EHOME.saw_home0(cook_start, top_world, args.dice_saw_pitch_deg)
        home0_nominal = ZC.capped(home0_nominal, zcap)  # waypoint 1 of the cap (elrobot_zcap): q_home0 answers the capped pose
        try:
            home_check = EO.check_home0(robot_base, home0_nominal, T_G_knife=T_G_knife, knife=args.knife)
        except EO.HomeError as err:
            raise SystemExit(f"refused: {err}")
    poses = [traj0.state(t)[0] for t in np.arange(0.0, traj0.duration, 0.05)]
    handles = np.array([(T.knife_world(p, W0) @ np.append(handle_centre(), 1.0))[:3] for p in poses])
    if args.robot_side == "stage14":
        robot_pos = np.array([*(handles[:, :2].mean(axis=0) - args.robot_standoff * facing), 0.0])
        robot_yaw = math.atan2(facing[1], facing[0])
    else:
        robot_pos = np.array([handles[:, 0].mean(), handles[:, 1].mean() + args.robot_standoff, 0.0])
        robot_yaw = -0.5 * math.pi

    if EO is not None:  # the base from its file, not the Franka's handles (the two-arm rule: research 3 writes that file)
        robot_pos, robot_yaw = np.asarray(robot_base["pos_m"], dtype=float), float(robot_base["yaw_rad"])
    knife_usd = write_knife_usd(out / "knife" / "chef_knife.usd") if EO is None else EK.get(args.knife)["usd"]["path"]
    scene = load_json_with_absolute_usd_paths(str(args.scene / T.SCENE_JSON))
    b = scene["objects_info"]["init_info"][fitted.board.name]["args"]
    board_usd = Path(get_dataset_path(b["dataset_name"])) / "objects" / b["category"] / b["model"] / "usd"
    board_usd = board_usd / f"{b['model']}.usd"
    u = np.linspace(lo[0] - 0.01, hi[0] + 0.01, 25)
    cut_xy = (np.stack([u, np.full_like(u, 0.5 * (lo[1] + hi[1])), np.full_like(u, sim.board_z)], axis=1)
              @ W0[:3, :3].T + W0[:3, 3])[:, :2]
    scale0 = list(scene["objects_info"]["init_info"][fitted.board.name]["args"].get("scale", [1.0, 1.0, 1.0]))
    changes = T.edit_scene(scene, rec=rec, fitted=fitted, robot_pos=robot_pos, robot_yaw=robot_yaw,
                           arm_controller=T.arm_controller_config("ik", 150.0, 10.0), knife_usd=knife_usd,
                           board_hulls=collider_hulls(board_usd), cut_xy=cut_xy, clear=args.clear)
    if EO is not None:  # the Franka leaves the scene: the ElRobot comes in by its config, on the base its file gives
        scene["objects_info"]["init_info"].pop("robot0", None)
        scene["state"]["registry"]["object_registry"].pop("robot0", None)
        changes["robot"] = {"replaced_by": "elrobot", "base_pos_m": robot_base["pos_m"].tolist(), "base_yaw_rad": robot_base["yaw_rad"]}
    if board_pose is not None:  # edit_scene's yaw-only levelling and z scale do not hold for this board: undo them
        scene["objects_info"]["init_info"][fitted.board.name]["args"]["scale"] = scale0
        scene["state"]["registry"]["object_registry"][fitted.board.name]["root_link"] = {
            "pos": [float(x) for x in board_pose[0]], "ori": [float(x) for x in board_pose[1]],
            "lin_vel": [0.0, 0.0, 0.0], "ang_vel": [0.0, 0.0, 0.0]}
        changes["board_levelled_by_shape"] = {"pos": [float(x) for x in board_pose[0]], "scale": scale0}
    # The splat background replaces the 5c mesh after the scene edit and before the sensors. setup.json always names it:
    # "none" for a run without one, and the swap's record otherwise.
    changes["visual_background"] = {"name": "none"}
    if visual_bg is not None:
        from simfoundry.utils.splat_background import apply_splat_ccm, swap_visual_background
        changes["visual_background"] = swap_visual_background(scene, visual_bg, label=f"scene {args.scene / T.SCENE_JSON}")
        print("[eps] visual background:", visual_bg.name, visual_bg.usdz, "dz_m", visual_bg.dz_m,
              "remove", visual_bg.remove, flush=True)
    if background_run is not None:  # --background: a replaced one puts its placed mesh in, the kitchen's objects out (no-op else)
        apply_background_placement(scene, background_run, changes)
    # Cameras: one fixed on the board (where tofu_og_cut.py puts its close-up, a little further back, aimed
    # at the block's nominal centre and never moved), one carried by the hand (posed every tick).
    az, el = math.radians(-50.0), math.radians(32.0)
    eye = centre_w + 0.45 * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    sensors = [{"sensor_type": "VisionSensor", "name": n, "modalities": ["rgb"],
                "sensor_kwargs": {"image_height": args.img, "image_width": args.img, "clipping_range": [0.01, 20.0]},
                "position": [float(v) for v in p], "orientation": [float(v) for v in q]}
               for n, p, q in (("front", eye, T.look_at(eye, centre_w)), ("wrist", eye, T.look_at(eye, centre_w)))
               if n in cam_names]
    if EO is not None:
        if wrist_render_16_9(args):
            for sensor in sensors:
                if sensor["name"] == "wrist":
                    sensor["sensor_kwargs"]["image_width"] = REAL_ASPECT_RENDER_WH[0]
                    sensor["sensor_kwargs"]["image_height"] = REAL_ASPECT_RENDER_WH[1]
    if args.overview:
        # From the side of the robot-to-food line, a little in front, high enough to see the whole arm.
        v = (robot_pos[:2] - centre_w[:2]) / np.linalg.norm(robot_pos[:2] - centre_w[:2])
        side = np.array([-v[1], v[0]])
        target_o = np.array([*(0.55 * centre_w[:2] + 0.45 * robot_pos[:2]), 0.25])
        d = side - 0.45 * v
        eye_o = target_o + np.array([*(1.7 * d / np.linalg.norm(d)), 0.75])
        sensors.append({"sensor_type": "VisionSensor", "name": "overview", "modalities": ["rgb"],
                        "sensor_kwargs": {"image_height": args.overview[1], "image_width": args.overview[0],
                                          "clipping_range": [0.01, 20.0]},
                        "position": [float(x) for x in eye_o], "orientation": [float(x) for x in T.look_at(eye_o, target_o)]})
    if topcam is not None:  # the top camera: its pose and lens as the file gives them (sensor_config), the policy never sees it
        sensors.append(TC.sensor_config(topcam))
    if args.probe_out is not None:  # test only: the probe reads the segmentation channels of every camera it may save
        for sensor in sensors:
            # OmniGibson adds seg_semantic whenever seg_instance is requested (vision_sensor.py:180-185), so the probe
            # saves it when the read has it. Its class table is the object categories plus the system categories
            # (behavior-1k-assets/systems, which a subset install lacks), so a scene class in neither (floors) fails.
            sensor["modalities"] = ["rgb", "seg_instance"]
    if visual_bg is not None and visual_bg.kit_settings:
        # og.app is set by og.launch above, and the environment is built only after these settings are in place
        applied = {}
        for key, value in visual_bg.kit_settings.items():
            try:
                og.app.set_setting(key, value)
                applied[key] = {"value": value, "ok": True, "error": None}
            except Exception as error:  # noqa: BLE001 - a missing setting must not stop the run
                applied[key] = {"value": value, "ok": False, "error": str(error)}
                print(f"[eps] visual background: set_setting {key!r} failed: {error}", flush=True)
        changes["visual_background"]["kit_settings_applied"] = applied
    hz = args.physics_hz
    configs = dict(
        env=dict(action_frequency=hz, rendering_frequency=hz, physics_frequency=hz, external_sensors=sensors),
        scene=dict(type="Scene", scene_file=scene, use_floor_plane=True,
                   floor_plane_visible=floor_plane_visible(args, visual_bg), use_skybox=True,
                   include_robots=(EO is None)))
    robot_side_names = set()  # --robot elrobot: the objects the runner adds for the robot (the pedestal); never props, never obstacles
    if EO is not None:  # the robot and the pedestal are placed by the config: an entry without a pose stands at the origin, on the board
        import simfoundry.robots  # noqa: F401 - registers ElRobot with OmniGibson: og.Environment looks the robot's type up (after og.launch)
        configs["robots"] = [EO.robot_entry(robot_base)]
        spec = EO.pedestal_spec(robot_base["pos_m"], robot_base["yaw_rad"])
        if spec is not None:  # the base above the table: the box under it, from the table top to the base
            configs["objects"] = [EO.pedestal_object_config(spec)]
            robot_side_names = {o["name"] for o in configs["objects"]}  # marked where they are made, whatever their names
    env = og.Environment(configs=configs)
    env.reset()
    if EO is not None and args.skybox == "neutral":  # the dome's texture: a grey of the board luminance of sky.jpg; colour and intensity stay the draw's
        import neutral_sky as NS

        rec = NS.write_neutral_sky(out / "background" / "neutral_sky.png")
        og.sim.skybox.texture_file_path = rec["file"]
        rec["read_back"] = NS.asset_path(og.sim.skybox.texture_file_path)  # OmniGibson returns str(Sdf.AssetPath): '@<path>@'
        if Path(rec["read_back"]).resolve() != Path(rec["file"]).resolve():
            raise SystemExit(f"refused: the dome's texture reads back as {rec['read_back']!r}, not the neutral sky {rec['file']!r}")
        args.neutral_sky_record = rec
        for _ in range(4):  # the sky's new texture shows from the render after next (DLSS blends earlier frames)
            og.sim.render()
    if EO is not None:  # the first episode's boot_s (elrobot_timing): the process's start to here
        boot_s = TM.process_age_s()
    if args.physx_enhanced_determinism:  # still set once the scene is loaded and playing?
        sp = og.sim._physics_context.get_current_physics_scene_prim()
        print("[eps] physx enhanced determinism:", sp.GetPath(),
              PhysxSchema.PhysxSceneAPI(sp).GetEnableEnhancedDeterminismAttr().Get(), flush=True)
    if visual_bg is not None and visual_bg.ccm is not None:  # the splat's colour matrix: the renders after this one use it (O-7b)
        gs = env.scene.object_registry("name", "gs_background")
        changes["visual_background"]["ccm_applied"] = apply_splat_ccm(gs.prim, visual_bg.ccm)
        for _ in range(3):
            og.sim.render()
    cams = {n: env.external_sensors[n] for n in cam_names + (("overview",) if args.overview else ())}
    top_readback = None
    if topcam is not None:  # the simulator's top camera is the file's, before any episode; the annotator's first read takes four renders
        for _ in range(4):
            og.sim.render()
        cp = env.external_sensors[TC.SENSOR_NAME].camera_parameters
        try:
            top_readback = TC.check_readback(topcam, T.np_(cp["cameraViewTransform"]), T.np_(cp["cameraProjection"]),
                                             [int(v) for v in cp["renderProductResolution"]])
        except TC.TopCameraError as err:
            raise SystemExit(f"refused: {err}")
    robot = env.robots[0]
    knife = env.scene.object_registry("name", T.KNIFE)
    board = env.scene.object_registry("name", fitted.board.name)
    if EO is None:
        arm = T.Arm(robot)
    else:
        import torch as th

        arm = EO.ElRobotArm(robot, EO.base_pose(robot_base["pos_m"], robot_base["yaw_rad"]))
    bp, bq = board.get_position_orientation()  # read before the robot is prepared: the board must stand where the scene put it
    board_pose0 = (bp.clone(), bq.clone())
    if EO is not None:
        knife_material_rec = None
        robot_material_rec = None
        if args.knife_material is not None or args.robot_material is not None:
            import knife_material as KM

            try:
                if args.knife_material is not None:
                    knife_material_rec = KM.apply_knife_material(og.sim.stage, knife.prim_path, args.knife_material)
                if args.robot_material is not None:
                    robot_material_rec = KM.apply_robot_material(og.sim.stage, robot.prim_path, args.robot_material)
            except KM.KnifeMaterialError as err:
                raise SystemExit(f"refused: {err}")
            for _ in range(4):  # let RTX/Hydra compile the runtime material before any capture
                og.sim.render()
        scene_before = EO.scene_poses(env.scene)  # every prop's pose now; the preparation must not move any of them
        try:
            prep = EO.prepare_robot(og, env, robot, knife, arm, robot_base, th, T_G_knife, home_check=home_check)
        except (EO.DriveError, EO.RobotPoseError) as err:
            raise SystemExit(f"refused: {err}")
        try:
            prep["scene_unmoved"] = EO.check_scene_unmoved(scene_before, EO.scene_poses(env.scene))
        except EO.SceneMovedError as err:
            raise SystemExit(f"refused: {err}")
        registry = scene["state"]["registry"]["object_registry"]  # the scene dict's poses: what the environment should have loaded
        try:
            prep["board_vs_scene"] = EO.check_board_on_scene(board, registry[fitted.board.name]["root_link"])
        except EO.SceneMovedError as err:
            raise SystemExit(f"refused: {err}")
        prep["props_vs_scene"] = EO.props_vs_scene(env.scene, registry, skip=(fitted.board.name,))
    lo_b, hi_b = (T.np_(v) for v in board.aabb)
    c_b = 0.5 * (lo_b + hi_b)
    board_diag = {"pos": T.np_(bp).tolist(), "quat": T.np_(bq).tolist(), "aabb_lo": lo_b.tolist(), "aabb_hi": hi_b.tolist(),
                  "collider_top_at_aabb_centre": board_top(c_b[:2]) if "board_top" in dir() else None}
    board_top = BoardTop(collider_hulls(board_usd), scene["objects_info"]["init_info"][fitted.board.name]["args"]["scale"],
                         T.np_(bp), T.np_(bq))
    board_diag["collider_top_at_aabb_centre"] = board_top(c_b[:2])
    print("[eps] board:", json.dumps(board_diag), flush=True)
    # The wrist camera looks along the end effector's z (out of the fingers), its image up along -x.
    wrist = np.eye(4)
    wrist[:3, :3] = np.stack([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], axis=1)
    wrist[:3, 3] = args.wrist
    if EO is not None:  # the sim mount v3's right camera: the mount is in Gripper_Base, the hand is the tool frame; the T1 focal length
        wrist = EO.wrist_offset(mount_T)
        cams["wrist"].focal_length = wrist_focal_mm
        if wrist_render_16_9(args) and args.wrist_mount_json is not None:
            wm_cam = json.loads(Path(args.wrist_mount_json).read_text(encoding="utf-8")).get("camera", {})
            if "horizontal_aperture_mm" in wm_cam:
                # OmniGibson VisionSensor exposes horizontal_aperture only (vision_sensor.py:790-798);
                # RTX renders square pixels so vertical FOV follows horizontal_aperture * H / W (top_camera.py:10,13-14).
                cams["wrist"].horizontal_aperture = float(wm_cam["horizontal_aperture_mm"])
    run = EpisodeRun(og, env, arm, knife, None, cams, out, args.policy_hz, set(), wrist_offset=wrist)
    if EO is not None:
        if wrist_render_16_9(args):
            run.resize_targets = resize_targets_for(args, topcam is not None)
        run.knife_in_link = EK.get(args.knife)["mpm"]["knife_in_link"]
        run.edge_knife = EK.get(args.knife)["mpm"]["geometry"]
        run.mount_check = EO.mount_check_fn(robot, knife, T_G_knife)
        run.planner = PL.ElRobotPlanner(lambda q, E: EO.solve_tool_pose(q, arm.base, E)[0])  # every move and cut: planned, retimed, run
        run.others_kinematic = []  # the dice's kinematic obstacles, filled with the obstacles
        run.draw_range = robot_base["draw_record"]  # every episode's JSON carries it, a refused one's too
        run.board_gap_mm = board_gap[0] if args.mode == "dice" else None  # the dice stroke's gap: in every dice episode's JSON, a refused one's too
        DICE_HAND["points"] = EH.load_points(EK.get(args.knife)["hand_points"]["path"], EK.get(args.knife)["hand_points"]["sha256"])[0]  # the dice's hand clearance and tie-break (elrobot_hand, sha-checked)
        DICE_HAND["box_clearance"] = DB.make_dice_clearance(DICE_HAND["points"])  # the pedestal's box in the knife plan
        if args.mode == "dice":  # each unit is measured, knife against the robot and the camera's eye, before it runs
            box = EO.pedestal_box_entry(robot_base["pos_m"], robot_base["yaw_rad"])
            run.planner.gate = SE.UnitGate(lambda q, E: EO.solve_tool_pose(q, arm.base, E)[0], arm.base, T_G_knife, mount_T,
                                           None if box is None else (box[3]["lo"], box[3]["hi"]), mode=args.self_eye_gate or "stop",
                                           knife=args.knife, focal_mm=wrist_focal_mm)
            run.planner.budget_s = plan_budget[0]  # the dice's planning time is budgeted (elrobot_timing.PLAN_BUDGET_S)
    run.probe = CameraProbe(args.probe_out, args.probe_ticks) if args.probe_out is not None else None
    run.cam_names = cam_names
    run.grasp_true = IsGraspingState.TRUE
    for _ in range(20):
        run.step(arm.eef(), T.OPEN)
    if EO is None:
        grasp = T.grasp_knife(run, knife, robot, arm)
        K_in_E = np.asarray(grasp["knife_in_eef"])
    else:  # the knife is attached by prepare_robot: its pose in the hand is the mount's, not a grasp's
        K_in_E = EO.knife_in_tool(T_G_knife, EK.get(args.knife)["mpm"]["knife_in_link"])
        mm, deg = prep["attach"]["mount_drift_mm_deg"]
        prep["home0_settled"] = dict(zip(("diff_mm", "diff_deg"), EO.pose_error_mm_deg(run.knife_pose(), home0_nominal)))  # after the settle
        grasp = {"attached_by": "fixed joint", "joint": EO.KNIFE_JOINT_PATH, "held": EO.held_outcome(mm, deg),
                 "mount_drift_mm": mm, "mount_drift_deg": deg, "knife_in_eef": K_in_E.tolist()}
    run.K_in_E = K_in_E
    print("[eps] grasp:", json.dumps({k: v for k, v in grasp.items() if k != "knife_in_eef"}), flush=True)
    if not grasp["held"]:
        raise SystemExit("the gripper did not take the knife")
    setup_doc = {"scene_changes": changes, "grasp": grasp, "args": setup_args(args),
                 "robot_pos": robot_pos.tolist(), "dx": args.dx,
                 "block_size": place.block_size.tolist(),
                 "food_volume_cm3": 1e6 * food_volume, "food_params": food_params,
                 "particle_mass_sum_g": 1e3 * sim.particle_mass * sim.n_particles}
    setup_doc["robot"] = args.robot
    setup_doc["runner"] = RR.runner_record(Path(__file__))
    if background_run is not None:  # --background only: the background's files, removals and z offset (its draws go in each episode)
        setup_doc["background"] = background_run
    if topcam is not None:  # the file as it was read, the sensor's kwargs, and the read-back of the simulator's camera
        setup_doc["top_camera"] = {"file": str(args.top_camera), "content": topcam.content, "sha256": topcam.sha256, "md5": topcam.md5,
                                   "sensor_kwargs": TC.sensor_config(topcam)["sensor_kwargs"], "readback": top_readback}
    if EO is not None:
        setup_doc["robot_files"] = robot_files
        setup_doc["elrobot"] = prep
        setup_doc["elrobot_robot_side_objects"] = sorted(robot_side_names)  # left out of the dice's obstacles
        setup_doc["elrobot_dice_cap"] = {  # the knife height cap, the rule's file and the tofu spot this run used (all None when absent)
            "z_cap": robot_base["z_cap"], "cap_world_z_m": zcap, "board_top_m": zcap_top, "rule_file": zcap_rule, "tofu_spot": spot_rec,
            "end_lift_m": robot_base["lift_m"] if args.mode == "dice" else None, "tofu_yaw": tofu_yaw}
        setup_doc["retime"] = PL.setup_record()
        setup_doc["hand_model"] = hand_model_record(args.knife)
        setup_doc["knife"] = EK.record(args.knife)  # the five pins of the knife this run used, and the solver's knife
        if knife_material_rec is not None:
            setup_doc["knife_material"] = knife_material_rec
        if robot_material_rec is not None:
            setup_doc["robot_material"] = robot_material_rec
        setup_doc["floor_plane_visible"] = floor_plane_record(args)
        if args.dice_home_saw:  # only then: a run without the option writes the setup.json it wrote before
            setup_doc["dice_home_saw"] = {"on": True, "pitch_deg": args.dice_saw_pitch_deg, "clearance_m": EHOME.HOVER_CLEARANCE_M,
                                          "pose": "hover pose: the expert stroke's start place and yaw, the saw pitch, the food's top + clearance, nothing raised"}
        setup_doc["skybox"] = skybox_record(args)
        setup_doc["dice_draw"] = robot_base["draw_record"]  # the five ranges this run's episodes draw from, and where they came from
        if dicing:
            setup_doc["dice_first"] = {"deg": robot_base["first_deg"],
                                       "source": "auto" if robot_base["first_deg"] is None else "base json dice.first_deg"}
            setup_doc["dice_second"] = {"deg": robot_base["second_deg"],
                                        "source": "auto" if robot_base["second_deg"] is None else "base json dice.second_deg"}
        if args.mode == "dice":
            setup_doc["self_eye"] = SE.setup_record(run.planner.gate.mode, knife=args.knife)
            setup_doc["dice_board_gap_mm"] = {"value": board_gap[0], "source": board_gap[1]}
            setup_doc["plan_budget"] = {"budget_s": plan_budget[0], "source": plan_budget[1],
                                        "counts": "plan_s: the place search, every unit's retiming and the self and eye checks"}
        if args.mode == "policy":
            setup_doc["joint_policy"] = {"interpolation": JP.INTERPOLATION, "state_meta": joint_meta,
                                         "targets": "cut to the joint limits, counted (joint_clipped_ticks)",
                                         "z_cap": "commands above it counted, never cut or judged"}
    (out / "setup.json").write_text(json.dumps(setup_doc, indent=1, default=str))
    if args.track_objects:
        run.tracker = ObjectTracker(env, robot, knife, board, args.track_objects)
        loaded = {"as_loaded": run.tracker.describe()}
        if args.diag_objects:  # DIAGNOSIS ONLY: changed in this process, never written into the scene
            for n in args.diag_objects:
                o = env.scene.object_registry("name", n)
                if args.diag_mass_scale != 1.0:
                    o.root_link.mass = float(o.root_link.mass) * args.diag_mass_scale
                if args.diag_friction is not None:
                    for mat in (o._link_physics_materials or {}).values():
                        mat.set_static_friction(args.diag_friction)
                        mat.set_dynamic_friction(args.diag_friction)
            loaded["after_diagnosis_change"] = run.tracker.describe()
            loaded["diagnosis"] = {"objects": args.diag_objects, "mass_scale": args.diag_mass_scale,
                                   "friction": args.diag_friction, "note": "진단, 장면 설정 아님"}
        if args.overview:  # to mark tracked objects in the wide frames: world point x -> [x 1] V P (row vectors)
            og.sim.render()
            cp = cams["overview"].camera_parameters
            loaded["overview_camera"] = {"view": T.np_(cp["cameraViewTransform"]).reshape(4, 4).tolist(),
                                         "projection": T.np_(cp["cameraProjection"]).reshape(4, 4).tolist(),
                                         "resolution": [int(v) for v in cp["renderProductResolution"]]}
        (out / "objects.json").write_text(json.dumps(loaded, indent=1, default=str))
        print("[eps] tracked objects:", [o.name for o in run.tracker.objs], flush=True)
    if dicing:
        obstacles = dice_obstacles(env, [robot.name, knife.name, board.name, fitted.food.name])
        if EO is not None:  # the robot's own objects (robot_side_names: the pedestal): an obstacle of the knife plan (placement rule
            # v9a 2: the knife's handle met the pedestal in the D3 smoke 2), but not a prop: props are reset each episode (others0) and
            # tracked, which a fixed base is not to be
            obstacles = [o for o in obstacles if o[0] not in robot_side_names]
            # the pedestal as its box, as the rule's tools measured it (placement rule v9b 1): its world AABB is larger than the box
            ped_box = EO.pedestal_box_entry(robot_base["pos_m"], robot_base["yaw_rad"])
            plan_obstacles = obstacles + ([ped_box] if ped_box is not None else [])
        board_lo, board_hi = (T.np_(v) for v in board.aabb)
        others0 = [(env.scene.object_registry("name", n), env.scene.object_registry("name", n).get_position_orientation())
                   for n, _, _ in obstacles]
        if EO is not None:  # the obstacles whose velocity is never set or read: each episode's JSON names them
            run.others_kinematic = [ob.name for ob, _ in others0 if ob.kinematic_only]
        print("[eps] dice obstacles:", [n for n, _, _ in obstacles], flush=True)
        if run.tracker is None:  # every object the knife could hit, without naming any
            run.tracker = ObjectTracker(env, robot, knife, board, [n for n, _, _ in obstacles])
    blind = np.load(args.blind_from) if args.mode == "blind" else None
    conn = None
    if args.mode == "policy":
        from multiprocessing.connection import Client

        conn = Client(("127.0.0.1", args.policy_port), authkey=b"tofu")
    home0 = T.knife_world(traj0.state(0.0)[0], W0)
    home0[2, 3] += 0.08
    if EO is not None:
        home0 = home0_nominal.copy()  # waypoint 1: the very pose check_home0 took (the tofu spot's shift and the cap applied)
    # The arm's IK takes one damped step from wherever the joints are and holds nothing in its null space,
    # so a 7-joint arm's posture wanders from episode to episode (one process drifted into a posture where 6 of
    # 7 strokes ploughed). Every episode starts from this posture, reached once from the robot's reset pose.
    if EO is None:
        T.move_knife(run, K_in_E, home0, T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.5, phase="home")
    else:  # the ElRobot: this move is a unit too; refused, no episode starts
        try:
            T.move_knife(run, K_in_E, home0, T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.5, phase="home")
        except (SE.SelfEyeRejected, PlanBudgetExceeded) as err:
            raise SystemExit(f"refused: the move to home0 before the first episode: {err.why}")
        if run.planner.gate is not None:  # its record is not the first episode's
            print("[eps] move to home0 self_eye: " + json.dumps(run.planner.gate.take()[0]), flush=True)
    q_ref, E_ref = arm.joints(), arm.eef()

    first, count = args.seeds
    log = open(out / "episodes.jsonl", "a")
    points_n = 0
    for seed in range(first, first + count):
        d = draw(seed, args)
        if background_run is not None:  # --background: this episode's draws, applied to the simulator and read back (before the episode)
            background_draw = BG.draw_background(background_run, seed)
            background_draw["read_back"] = BA.apply_background(background_draw, og.sim.skybox, og.sim.stage,
                                                               BA.mesh_root(env.scene, args.background), out_dir=out / "background")
        run.probe_seed = seed  # the probe's folder (--probe-out); no effect without the option
        if args.dice_plan_only:  # the planning step alone: where the food goes and how the knife is held, no episode
            sim_p = new_sim()
            W_of = lambda delta: planar(centre_w, np.asarray(d["shift_m"]) + delta, math.radians(d["yaw_deg"])) @ W0  # noqa
            delta, kplan, ok = dice_place(W_of, sim_p, args.dice, obstacles, arm.base[:2, 3], knife_yaw, board_lo, board_hi,
                                          second_deg=None if EO is None else robot_base["second_deg"],
                                          first_deg=None if EO is None else robot_base["first_deg"],
                                          second_offset_deg=90.0 if EO is None else robot_base["second_offset_deg"])
            lo_b, hi_b = sim_p.block_min, sim_p.block_max
            corners = np.array([[x, y, lo_b[2]] for x in (lo_b[0], hi_b[0]) for y in (lo_b[1], hi_b[1])])
            Wp = W_of(delta)
            plan_rec = {"seed": seed, "draw": d, "plan_clear": bool(ok), "food_shift_mm": [round(1e3 * float(v), 1) for v in delta],
                        "directions": [{"yaw_deg": round(math.degrees(y), 1), "food_along_edge_m": round(u, 4),
                                        "clearance_m": round(c, 4)} for y, u, c in kplan],
                        "food_corners_world": (corners @ Wp[:3, :3].T + Wp[:3, 3]).round(4).tolist(),
                        "board_aabb": [board_lo.round(4).tolist(), board_hi.round(4).tolist()],
                        "obstacles": [[n, a.round(4).tolist(), b.round(4).tolist()] for n, a, b in obstacles]}
            (out / f"plan_{seed:05d}.json").write_text(json.dumps(plan_rec, indent=1))
            print("[eps] dice plan:", json.dumps({k: plan_rec[k] for k in ("seed", "plan_clear", "food_shift_mm", "directions")}),
                  flush=True)
            del sim_p
            continue
        t_ep = time.time()
        if EO is not None:
            run.timing = TM.EpisodeTiming()
            run.planner.refused = None  # the plan budget counts from 0 in each episode (run.timing) and refuses one episode at a time
            joint_outcome, joint_arrays, joint_cap = {}, {}, None  # the joint policy's, empty in the other modes
        # How far the last episode moved the knife in the hand (logged), then the same start for every episode, the
        # first included: let go, put the arm back in the reference posture, take the knife again. grasp_knife builds
        # the knife's frame from the fingers where the hand is, so the setup grasp (taken where the robot stands
        # after loading) holds the knife 30 deg off this one: a first episode that kept it started with the hand
        # turned 30 deg from every later episode and from 176 of the 180 LiDAR demos, and the image policy missed.
        D = np.linalg.inv(K_in_E) @ np.linalg.inv(arm.eef()) @ run.knife_pose()
        slip_mm, slip_deg = 1e3 * float(np.linalg.norm(D[:3, 3])), T.rotation_deg(D[:3, :3], np.eye(3))
        import torch as th

        if EO is None:
            for _ in range(10):
                run.step(arm.eef(), T.OPEN)
            idx = th.tensor(arm.arm_idx, dtype=th.long)
            robot.set_joint_positions(th.tensor(q_ref, dtype=th.float32), indices=idx)
            robot.set_joint_velocities(th.zeros(len(arm.arm_idx)), indices=idx)
            for _ in range(10):
                run.step(E_ref, T.OPEN)
        else:  # the knife joint carries the knife with the arm, so the joint goes, the arm is reset, and the knife is attached again
            arm.max_residual_mm, arm.max_residual_rad, arm.solve_iterations = 0.0, 0.0, []
            arm.residuals_mm, arm.residuals_rad = [], []
            EO.detach_knife(og.sim.stage, EO.KNIFE_JOINT_PATH)
            EO.teleport(robot, arm.robot.idx9, EO.arm_teleport_targets(q_ref), th)
            arm.reset_warm_start()
            EO.attach_knife(robot, knife, og.sim.stage, og.sim.step_physics, EO.KNIFE_JOINT_PATH, T_G_knife, th)
            for _ in range(10):
                run.step(E_ref, T.OPEN)
        # the board too: a hard strike in the last episode may have pushed it
        board.set_position_orientation(position=board_pose0[0], orientation=board_pose0[1])
        board.set_linear_velocity(th.zeros(3))
        board.set_angular_velocity(th.zeros(3))
        if EO is None:
            grasp = T.grasp_knife(run, knife, robot, arm)
            K_in_E = np.asarray(grasp["knife_in_eef"])
        else:
            grasp = {"reattached": True, "joint": EO.KNIFE_JOINT_PATH}
            K_in_E = EO.knife_in_tool(T_G_knife, EK.get(args.knife)["mpm"]["knife_in_link"])
        run.K_in_E = K_in_E
        regrasp = {"slip_mm": round(slip_mm, 2), "slip_deg": round(slip_deg, 2),
                   "posture_err_rad": round(float(np.abs(arm.joints() - q_ref).max()), 4)}
        if dicing:  # the other objects too: a knife sweeping over the board can push them
            for ob, (p_o, q_o) in others0:
                ob.set_position_orientation(position=p_o, orientation=q_o)
                if EO is None:
                    ob.set_linear_velocity(th.zeros(3))
                    ob.set_angular_velocity(th.zeros(3))
                elif not ob.kinematic_only:  # a kinematic body has no velocity, and no method to set one (OmniGibson)
                    ob.set_linear_velocity(th.zeros(3))
                    ob.set_angular_velocity(th.zeros(3))
        sim = new_sim()
        W = planar(centre_w, d["shift_m"], math.radians(d["yaw_deg"])) @ W0
        if dicing:  # the food where both directions' knives clear the other objects
            W_of = lambda delta: planar(centre_w, np.asarray(d["shift_m"]) + delta, math.radians(d["yaw_deg"])) @ W0  # noqa
            if EO is not None:
                t_plan = run.timing.clock()
            try:
                dice_delta, dice_kplan, dice_ok = dice_place(W_of, sim, args.dice, obstacles if EO is None else plan_obstacles,
                                                             arm.base[:2, 3], knife_yaw, board_lo, board_hi,
                                                             second_deg=None if EO is None else robot_base["second_deg"],
                                                             first_deg=None if EO is None else robot_base["first_deg"],
                                                             deadline=None if EO is None else run.planner.deadline(run),
                                                             second_offset_deg=90.0 if EO is None else robot_base["second_offset_deg"])
            except PlanBudgetExceeded as err:  # the ElRobot's: the place search used up the episode's plan budget
                run.timing.since("plan_s", t_plan)
                run.planner.refused = TM.refusal(run.planner.budget_s, run.timing.parts["plan_s"], "dice_place", "place_search", err.where)
                SE.write_refused_episode(out, log, refused_episode_info(args, seed, first, d, regrasp, robot_files, run),
                                         run.planner.gate, dicing, timing=run.timing.record(boot_s if seed == first else None),
                                         refused=run.planner.refused)
                run.planner.reset()
                del sim
                gc.collect()
                continue
            W = W_of(dice_delta)
            dice_plan = {"counts": list(args.dice), "food_shift_mm": [round(1e3 * float(v), 1) for v in dice_delta],
                         "plan_clear": bool(dice_ok), "directions": [{"yaw_deg": round(math.degrees(y), 1),
                                                                      "food_along_edge_m": round(u, 4), "clearance_m": round(c, 4)}
                                                                     for y, u, c in dice_kplan]}
            if EO is not None:  # what the knife plan had to clear (the props and the robot's own pedestal)
                dice_plan["plan_obstacles"] = [o[0] for o in plan_obstacles]  # a box entry has a fourth item
                dice_plan["first_candidates"] = len(first_yaws(0.0, robot_base["first_deg"]))  # 1: forced by the base file
                dice_plan["second_candidates"] = len(direction_yaws(0.0, robot_base["second_deg"]))  # 1: forced by the base file
                run.timing.since("plan_s", t_plan)
            print(f"[eps] dice place: shift {np.round(1e3 * dice_delta, 1)} mm, plan {dice_kplan}", flush=True)
            if args.dice_skip_unclear and not dice_ok:  # demos: no knife plan clears the other objects here
                (out / f"skipped_{seed:05d}.json").write_text(json.dumps({"seed": seed, "reason": "plan_clear false",
                                                                          "draw": d}))
                print(f"[eps] seed {seed}: skipped, no clear dice plan", flush=True)
                continue
        S = np.linalg.inv(W)
        # the solver board plane's height in the world, the --floor-ref solver formula: the support the log height is taken above
        support_s = float(W[2, 3] + sim.board_z) if args.action_mode == "support-log" else None
        traj = cook_stroke(sim, knife_yaw, tilt=math.radians(d["tilt_deg"]), descend_speed=d["descend_m_s"],
                           board_gap=T.BOARD_GAP)
        # To the episode's start pose before the block exists to the arm (not recorded).
        if blind is not None:  # where the replayed episode started, so its first command is no jump
            home = blind["cmd_steps"][0].astype(np.float64) @ K_in_E
        else:
            home = home0.copy()
            home[:3, 3] += np.asarray(d["start_m"])
            if EO is not None:
                home = ZC.start_home(home0, d["start_m"], zcap)  # waypoint 2: the seed's start jitter, under the cap
        if EO is not None:  # the rule's guard as a record: every commanded knife origin from here to the end lift
            run.zcap_guard = ZC.CapGuard(zcap, zcap_top, z_start=float(run.knife_pose()[2, 3])) if zcap_top is not None else None
        if EO is None:
            T.move_knife(run, K_in_E, home, T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.3, phase="home")
        else:  # the ElRobot: a refused unit is not run (elrobot_self_eye); a refused home move ends the episode before its record
            try:
                T.move_knife(run, K_in_E, home, T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.3, phase="home")
            except (SE.SelfEyeRejected, PlanBudgetExceeded):
                SE.write_refused_episode(out, log, refused_episode_info(args, seed, first, d, regrasp, robot_files, run),
                                         run.planner.gate, dicing, timing=run.timing.record(boot_s if seed == first else None),
                                         refused=run.planner.refused)
                run.planner.reset()
                run.zcap_guard, run.S = None, None
                del sim
                gc.collect()
                continue
        coupling = KnifeCoupling(sim, S, settle=0.15, linger=1.0) if EO is None else KnifeCoupling(
            sim, S, knife_in_link=EK.get(args.knife)["mpm"]["knife_in_link"], settle=0.15, linger=1.0)
        coupler = Coupler(coupling, knife.root_link.prim_path, apply_wrench=True)
        albedo, _ = tofu_look(sim.x0, sim.skin, cloth=0.0)
        if args.food_albedo == "material":
            albedo = FA.material_albedo(sim.x0, sim.skin, args.material)
        if run.points is not None:
            run.points.points.GetPrim().SetActive(False)
        run.points = FoodPoints(og.sim.stage, f"/World/mpm_tofu_{points_n}", sim.skin,
                                1.6 * args.dx / config.particles_per_axis, None, CUT_RGB, albedo=albedo)
        points_n += 1
        run.world_from_sim = coupling.world_from_sim()
        run.points.update(sim.positions() @ W[:3, :3].T + W[:3, 3])
        run.coupler = coupler
        run.S, run.W, run.board_z, run.edge_min, run.board_top = S, W, sim.board_z, math.inf, board_top
        # OmniGibson renders with DLSS (simulator.py: /rtx/post/dlss/execMode), which blends earlier frames: after
        # the block is swapped, the first few renders show it half transparent or show the last episode's pieces.
        for _ in range(args.warmup_renders):
            og.sim.render()
        board_p0 = T.np_(board.get_position_orientation()[0])
        coupler.start()
        run.rec, run.cmd_steps = [], []
        run.rows = []
        if EO is not None:  # the per-step record starts with the rows (one entry per physics step; written with the episode)
            run.step_log = StepLog(list(robot.links.items()) + [("knife", knife.root_link)], run.dt, board_path=board.prim_path)
        if args.overview and args.overview_fps > 0:  # dense wide frames for a video of this episode
            run.overview_every = max(1, round(args.physics_hz / args.overview_fps))
            run.overview_dir = out / "overview_frames" / f"ep{seed:05d}"
            run.overview_dir.mkdir(parents=True, exist_ok=True)
            run.overview_n = 0
        k0 = 0
        if args.mode == "expert":
            start = T.knife_world(traj.state(0.0)[0], W)
            above = start.copy()
            above[2, 3] += 0.06
            T.move_knife(run, K_in_E, above, T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.2)
            T.move_knife(run, K_in_E, start, T.CLOSE, speed=0.05, ang_speed=args.approach_ang_speed, settle=0.3)
            T.cook(run, K_in_E, traj, W, lead=1.0 / hz, after=0.5)
            up = run.knife_pose() if EO is None else run.planner.start_pose(run, K_in_E)  # the ElRobot: from its last command
            up[2, 3] += 0.08 if EO is None else robot_base["lift_m"]  # the ElRobot's lift is the base file's (no silent 0.08)
            T.move_knife(run, K_in_E, up, T.CLOSE, speed=0.10, settle=0.2, phase="lift")
        elif args.mode == "dice":
            if EO is None:
                dice_plan.update(dice_expert(run, sim, W, K_in_E, args.dice, dice_kplan, args, 1.0 / hz))
            else:  # the ElRobot's: the knife height cap (None without z_cap_m) and the base file's lift as the last lift
                try:
                    dice_plan.update(dice_expert(run, sim, W, K_in_E, args.dice, dice_kplan, args, 1.0 / hz, cap=zcap,
                                                 end_lift=robot_base["lift_m"],
                                                 second_offset_deg=robot_base["second_offset_deg"]))
                except (SE.SelfEyeRejected, PlanBudgetExceeded):  # the dice stops at the refused unit; what ran before it is judged and recorded
                    run.planner.reset()
        elif args.mode == "blind":
            for E_cmd in blind["cmd_steps"]:
                run.step(E_cmd.astype(np.float64), T.CLOSE)
        else:
            if EO is None:
                conn.send({"cmd": "reset"})
                conn.recv()
                run.auto = False
                run.phase = "policy"
                blk_now = np.concatenate([W[:3, :3] @ (0.5 * (sim.block_min + sim.block_max)) + W[:3, 3],
                                          [math.atan2(W[1, 0], W[0, 0])], sim.block_max - sim.block_min])
                E_prev = run.cmd.copy()
                floor_hits = 0
                for _ in range(int(round(args.episode_s * args.policy_hz))):
                    tick = run.capture()
                    if support_s is None:  # the other action modes send the tick state as it is
                        state = tick["state"]
                    else:
                        state = policy_state(tick["state"], state_dim, support_s if state_mode == "append" else None,
                                             drop_near_constant)
                    conn.send(policy_act_message(tick, state, blk_now.astype(np.float32), tick["cuts_done"], send_cams))
                    a = conn.recv()
                    a9 = np.frombuffer(a[2], dtype=a[0]).reshape(-1)
                    if len(a9) == 8:  # a policy trained without the near-constant r21 column: refill it, Gram-Schmidt does the rest
                        a9 = np.append(a9, 0.0)
                    if args.action_mode == "delta":  # position change in the base frame, turn in the hand's frame
                        Eb = arm.base_inv @ arm.eef()
                        D = pose9(a9)
                        T_b = np.eye(4)
                        T_b[:3, :3] = Eb[:3, :3] @ D[:3, :3]
                        T_b[:3, 3] = Eb[:3, 3] + D[:3, 3]
                        E_tgt = arm.base @ T_b
                    elif args.action_mode == "support-log":  # the z slot is ln(h + eps): the hand height is solved from it
                        E_tgt = support_log_target(arm.base, a9, K_in_E, support_s)
                    else:
                        E_tgt = arm.base @ pose9(a9)
                    E_tgt = limit_step(E_prev, E_tgt, args.max_step_m, args.max_step_deg)
                    if args.edge_floor_mm is not None:
                        Kt = S @ (E_tgt @ K_in_E)
                        kp = pose_from_axes(Kt[:3, 3], Kt[:3, 0], Kt[:3, 1], Kt[:3, 2])
                        ew = W[:3, :3] @ run.edge_knife.lowest_edge_point(kp, 100) + W[:3, 3]
                        top = board_top(ew[:2]) if args.floor_ref == "collider" else float(W[2, 3] + sim.board_z)
                        if np.isfinite(top) and ew[2] < top + 1e-3 * args.edge_floor_mm:
                            E_tgt = E_tgt.copy()
                            E_tgt[2, 3] += top + 1e-3 * args.edge_floor_mm - ew[2]
                            floor_hits += 1
                    if coupler.blown:
                        break
                    for j in range(1, run.every + 1):
                        E = T.interpolate(E_prev, E_tgt, j / run.every)
                        run.step(E, T.CLOSE)
                    E_prev = E_tgt
                run.auto = True
            else:  # the ElRobot's joint policy (elrobot_joint_policy): the state the dataset has, seven joint targets back
                blk_now = np.concatenate([W[:3, :3] @ (0.5 * (sim.block_min + sim.block_max)) + W[:3, 3],
                                          [math.atan2(W[1, 0], W[0, 0])], sim.block_max - sim.block_min])
                floor_hits = 0  # --edge-floor-mm is refused: the joint policy has no hand target to raise
                joint_outcome, joint_arrays, joint_cap = JP.run_episode(
                    run, conn, joint_meta, EO.joint_limits(), int(round(args.episode_s * args.policy_hz)),
                    lambda tick, state: policy_act_message(tick, state, blk_now.astype(np.float32), tick["cuts_done"], send_cams),
                    T.CLOSE, cap=zcap, cap_tol=ZC.GUARD_TOL_M)
        coupler.stop()
        rows = run.rows[k0:]
        if EO is not None:
            if not rows and run.planner.gate is not None and (run.planner.gate.refused or run.planner.refused is not None):  # refused before its first recorded step
                SE.write_refused_episode(out, log, refused_episode_info(args, seed, first, d, regrasp, robot_files, run),
                                         run.planner.gate, dicing, timing=run.timing.record(boot_s if seed == first else None),
                                         refused=run.planner.refused)
                run.zcap_guard, run.S, run.rec, run.cmd_steps, run.rows = None, None, None, None, []
                del coupling, coupler, sim
                gc.collect()
                continue
        fmag = np.array([math.sqrt(r.get("fx", 0) ** 2 + r.get("fy", 0) ** 2 + r.get("fz", 0) ** 2) for r in rows])
        i_max = int(np.argmax(fmag)) if len(fmag) else 0
        o = judge(sim, run, board_p0, board)
        held = (robot.is_grasping(arm.arm, candidate_obj=knife) == run.grasp_true) if EO is None else EO.episode_held(rows)
        drift = max((r.get("hand_drift_deg", 0.0) for r in rows), default=0.0)
        adv = [r for r in rows if r.get("advanced")]
        o.update(held=bool(held), hand_drift_deg=round(float(drift), 3), sim_blown=bool(coupler.blown),
                 floor_hits=int(floor_hits) if args.mode == "policy" else None,
                 max_force_n=round(float(max((math.sqrt(r.get("fx", 0) ** 2 + r.get("fy", 0) ** 2 + r.get("fz", 0) ** 2)
                                               for r in rows), default=0.0)), 4),
                 max_force_at=dict(t=round(rows[i_max]["t"] - rows[0]["t"], 3), phase=rows[i_max]["phase"],
                                   clear_mm=round(rows[i_max].get("clear_mm", float("nan")), 3)) if rows else None,
                 physics_steps=len(rows), solver_steps=len(adv), ticks=len(run.rec),
                 mpm_step_ms=round(1e3 * float(np.mean([r["mpm_wall_s"] for r in adv])), 2) if adv else None,
                 wall_s=round(time.time() - t_ep, 1))
        if EO is not None:  # the knife against its mount over the episode (the held item's maximum) and the joints' solve
            over, over_steps = EO.ik_over_limit(arm.residuals_mm, arm.residuals_rad)  # every solve since the reset (the limit is a hand value)
            over_ticks = int(EO.over_limit_steps([r.get("ik_res_mm", np.nan) for r in (run.rec or [])],  # a joint command solved
                                                 [r.get("ik_res_rad", np.nan) for r in (run.rec or [])]).sum())  # nothing: not over
            mm_t, deg_t = EO.tracking_errors(run.rec) if run.rec else (np.zeros(1), np.zeros(1))  # the command against the hand, per tick
            o.update(mount_drift_max_mm=round(max((r["mount_drift_mm"] for r in rows), default=0.0), 4),
                     mount_drift_max_deg=round(max((r["mount_drift_deg"] for r in rows), default=0.0), 4),
                     ik_max_residual_mm=round(arm.max_residual_mm, 6), ik_max_residual_deg=round(math.degrees(arm.max_residual_rad), 6),
                     ik_max_residual_rad=round(arm.max_residual_rad, 9), ik_iterations_max=int(max(arm.solve_iterations, default=0)),
                     ik_over_limit=over, ik_over_limit_steps=over_steps, ik_over_limit_ticks=over_ticks,
                     tracking_mm_max=round(float(mm_t.max()), 4), tracking_mm_median=round(float(np.median(mm_t)), 4),
                     tracking_deg_max=round(float(deg_t.max()), 4), tracking_deg_median=round(float(np.median(deg_t)), 4),
                     joint_track_max_rad=[round(float(v), 6) for v in EO.joint_track_max_rad(rows)],
                     cut_clearance=cut_clearance_minima(rows), board_contact=run.step_log.board_contact(rows))
        o["success"] = success(o, args)
        if dicing:
            moved = None
            if run.tracker is not None and run.tracker.rows:
                p0, p1 = np.array(run.tracker.rows[0]["pos"]), np.array([r["pos"] for r in run.tracker.rows])
                far = 1e3 * np.linalg.norm(p1[:, :, :2] - p0[None, :, :2], axis=2).max(axis=0)
                o["other_objects_moved_mm"] = {ob.name: round(float(v), 2) for ob, v in zip(run.tracker.objs, far)}
                moved = float(far.max())
            o["dice"] = dice_outcome(sim, args.dice, sim.block_min, sim.block_max,
                                     second_offset_deg=90.0 if EO is None else robot_base["second_offset_deg"],
                                     yaw0=knife_yaw)
            o["dice_plan"] = dice_plan
            o["dice_basic"], o["dice_strict"] = dice_success(o, o["dice"], moved, args)
            o["dice_strict"] = bool(o["dice_strict"] and dice_plan["plan_clear"])  # an unclear plan is never strict
            o["sim_time_s"] = round(len(rows) * run.dt, 2)
        if EO is not None:  # the knife height cap's guard: a breach fails the episode (it is not the rule's path)
            if dicing and run.tracker is not None and not run.tracker.objs:  # no prop to move: said, not left out of the record
                o["other_objects_moved_mm"] = {}
            if dicing and o["sim_blown"]:  # a blown solver's particles say nothing (D3 smoke 1: all at one point): no dice verdict
                o["dice_basic"], o["dice_strict"] = None, None
            if run.zcap_guard is not None:
                o["zcap"] = run.zcap_guard.record()
                run.zcap_guard = None
                if joint_cap is not None:  # the joint policy's commands above the cap: a record, not a verdict
                    o["zcap"].update(joint_cap)
                if args.mode != "policy" and not o["zcap"]["ok"]:
                    o["success"] = False
                    if dicing:
                        o["dice_basic"], o["dice_strict"] = False, False
            o.update(joint_outcome)
            if run.planner.gate is not None:  # the dice's self and eye checks: a refused episode fails
                self_eye_summary, self_eye_units = run.planner.gate.take()
                SE.apply_to_outcome(o, self_eye_summary, dicing)
                if run.planner.refused is not None:  # the plan budget ran out part way: what ran is recorded, and the episode fails
                    SE.apply_refusal(o, run.planner.refused, dicing)
        # order_in_process: where the episode ran in its process, so a table can show whether anything depends on it
        info = {"seed": seed, "mode": args.mode, "draw": d, "outcome": o, "regrasp": regrasp,
                "order_in_process": seed - first, "start_grasp": "regrasp",
                "knife_in_eef": K_in_E.tolist(), "board_pos0": board_p0.tolist(), "food_params": food_params}
        if support_s is not None:
            info["support_log"] = {"eps_m": EPS_M, "support_z_m": support_s}
        info["robot"] = args.robot
        if EO is not None:
            info["knife"] = args.knife or EK.DEFAULT_KEY  # the knife key of this episode: the second door reads it
            if args.knife_material is not None:
                info["knife_material"] = args.knife_material
            if args.robot_material is not None:
                info["robot_material"] = args.robot_material
            info["floor_plane_visible"] = floor_plane_record(args)  # what the cameras saw of the floor plane: the second door reads it
            info["skybox"] = skybox_record(args)  # and of the sky: the second door reads it too
        if background_run is not None:  # --background only: this episode's draws (lighting, hue, plate texture) with the run's record
            info["background"] = background_draw
        if topcam is not None:  # --top-camera only: which file the top camera's images came from
            info["top_camera"] = {"path": str(args.top_camera), "sha256": topcam.sha256,
                                  "render_size": [topcam.render_width, topcam.render_height]}
        if EO is not None:
            info["robot_files"] = robot_files
            info["draw_range"] = run.draw_range  # the ranges ``draw`` came from (policy/draw_gate.py reads it)
            if run.board_gap_mm is not None:  # the dice's (the tools that read dice episodes together ask for one value: draw_gate.py)
                info["dice_board_gap_mm"] = run.board_gap_mm
            if run.others_kinematic:  # only a scene with kinematic obstacles has the key
                info["others_kinematic"] = run.others_kinematic
            info["elrobot_base"] = {"q_home0": prep["q_home0"], "lift_m": prep["lift_m"], "sha256": robot_base["sha256"],
                                    "z_cap": robot_base["z_cap"], "rule_file": zcap_rule, "tofu_spot": spot_rec,
                                    "home0_check": prep["home0_check"], "home0_settled": prep.get("home0_settled")}
            info["retime"] = run.planner.take_records()  # this episode's units: each one's steps, added time, speeds, holds, bottoms
            if run.planner.gate is not None:
                info["self_eye"] = self_eye_units  # each unit's minima and the seconds its measurement took
        R = run.rec
        blk = np.concatenate([W[:3, :3] @ (0.5 * (sim.block_min + sim.block_max)) + W[:3, 3],
                              [math.atan2(W[1, 0], W[0, 0])], sim.block_max - sim.block_min])
        if EO is not None:
            if dicing:  # the pieces by the complete cuts' planes: the solver's groups merge parallel cuts after an unfinished one (dice_pieces_report)
                o["dice"]["pieces_report"] = DPR.pieces_report(sim.positions(), sim._cut_frames, o["dice"]["cut_complete"], o["dice"]["expected_pieces"])
            if rows and (dicing or args.mode == "policy"):  # each stroke's depth, place and force: a policy episode and a demonstration compare
                o["knife_strokes"] = ES.knife_strokes(rows, run.cmd_steps, run.K_in_E, blk, [bool(sim.cut_complete(c)) for c in range(sim.n_cuts)])
            t_write = run.timing.clock()
        write_episode_npz(out / f"ep_{seed:05d}.npz", R, rows, run.cmd_steps, blk, sim, W, dicing, cam_names=cam_names,
                          extra=None if EO is None else {**run.step_log.arrays(
                              np.asarray([r["q_cmd"] for r in rows]) if rows and "q_cmd" in rows[0] else None), **joint_arrays})
        (out / f"ep_{seed:05d}.json").write_text(json.dumps(info, indent=1))
        if run.tracker is not None:
            run.tracker.save(out / f"ep_{seed:05d}_track.npz")
        log.write(json.dumps(info) + "\n")
        log.flush()
        print(f"[eps] seed {seed}: " + json.dumps(o), flush=True)
        if run.overview:
            (out / "overview").mkdir(exist_ok=True)
            t0o = run.overview[0][0]
            for t_o, im in run.overview[::5]:
                imageio.imwrite(out / "overview" / f"ep{seed:05d}_t{t_o - t0o:05.1f}.png", im)
            run.overview = []
        if seed - first < 2:
            for n in cam_names:
                for i in np.linspace(0, len(R) - 1, 6).astype(int):
                    (out / "frames").mkdir(exist_ok=True)
                    imageio.imwrite(out / "frames" / f"ep{seed:05d}_{n}_{i:03d}.png", R[i][n])
        if EO is not None:  # the time split, once the writes are done: the episode's JSON is written again with it (the log line has none)
            run.timing.since("write_s", t_write)
            o["timing"] = run.timing.record(boot_s if seed == first else None)
            (out / f"ep_{seed:05d}.json").write_text(json.dumps(info, indent=1))
            print(f"[eps] seed {seed} timing: " + json.dumps(o["timing"]), flush=True)
        run.rec, run.cmd_steps, run.S = None, None, None
        run.rows = []  # one episode at a time in memory
        del coupling, coupler, sim
        gc.collect()
    log.close()
    print(f"[eps] done {count} episodes in {time.time() - t_wall:.0f} s", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
