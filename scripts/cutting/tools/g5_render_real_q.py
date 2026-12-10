# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render real robot joint poses (i=1, i=66) for wrist-view G5 pre-render verification (r1).

Pure render-only tool: places ElRobot at real joint angles ``q[:7]`` (via ``arm_ik._joints``) and
prismatic jaw positions derived from ``q[7]``, places the pinned ``v7_realfit`` knife at
``Gripper_Base_v1_1 @ T_G_knife``, poses the real-aligned wrist camera and top-down camera, and
renders without stepping physics. Optional ``--render-16-9-resize`` renders at 448x252 (exact 16:9)
and resizes via ``tofu_policy_episodes.resize_rgb_bilinear`` (``PIL.Image.Resampling.BILINEAR``) to
wrist 224x224 and top 304x224 text-free PNGs.

CPU-importable helpers (sample loading, joint/gripper mapping, camera/scene config assembly, CLI)
import no OmniGibson/Kit so they can be unit-tested on CPU.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot

CUTTING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUTTING_DIR.parents[1]
TWOARM_DIR = REPO_ROOT / "scripts" / "elrobot" / "twoarm"
for _p in (CUTTING_DIR, TWOARM_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import arm_ik  # noqa: E402
import elrobot_knife as EK  # noqa: E402
import elrobot_onearm as EO  # noqa: E402
import t2_scene_apply as SA  # noqa: E402
import tofu_policy_episodes as TPE  # noqa: E402
import top_camera as TC  # noqa: E402
from simfoundry.cutting.real2sim import load_reconstruction  # noqa: E402

DEFAULT_CLEAR_CATEGORIES = ("paper_towel",)

DEFAULT_SAMPLES_JSONL = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/real_elrobot_drive_20261208/cut_photos/samples.jsonl'))
DEFAULT_WRIST_MOUNT_JSON = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/wrist_mount_real_20261208.json'))
DEFAULT_TOP_CAMERA_JSON = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/topdown_camera_real_20261208.json'))
DEFAULT_ROBOT_BASE_JSON = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/v9e_robot_base_20261202_142143.json'))
DEFAULT_SCENE_JSON = Path(
    (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit/s14_og/reconstructed_og_scene.json')
)
DEFAULT_OUT_DIR = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/g5_sim_render_r2'))
DEFAULT_META_FILENAME = "g5_sim_render_r2.json"
DEFAULT_SAMPLE_IDS = (1, 66)
DEFAULT_WRIST_SIZE = (224, 224)
DEFAULT_TOP_SIZE = (304, 224)
DEFAULT_WARMUP_RENDERS = 4
DEFAULT_KNIFE = "v7_realfit"
GRIPPER_FK_TOL_MM = 1.0
GRIPPER_FK_TOL_DEG = 0.5
GATE_A_IOU_THRESHOLD = 0.98
GATE_A_RGB_DIFF_THRESHOLD = 10


def file_hashes(path: Path) -> dict:
    """Return path, md5, and sha256 digests of an existing file."""
    raw = Path(path).read_bytes()
    return {
        "path": str(Path(path).resolve()),
        "md5": hashlib.md5(raw).hexdigest(),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def load_samples(samples_jsonl: Path, sample_ids: tuple[int, ...] = DEFAULT_SAMPLE_IDS) -> list[dict]:
    """Read requested sample records (by integer field ``i``) from ``samples.jsonl`` in requested order.

    Raises:
        ValueError: if any requested sample ID is missing or its ``q`` does not have 8 finite numbers.
    """
    want = [int(s) for s in sample_ids]
    found: dict[int, dict] = {}
    with Path(samples_jsonl).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = row.get("i")
            if sid in want:
                q = row.get("q")
                if not isinstance(q, list) or len(q) != 8 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in q):
                    raise ValueError(f"{samples_jsonl}:{lineno}: sample i={sid} must have 8 finite q values, got {q!r}")
                found[int(sid)] = row
    missing = [s for s in want if s not in found]
    if missing:
        raise ValueError(f"{samples_jsonl}: missing requested sample ids {missing}")
    return [found[s] for s in want]


def map_real_q_to_sim(q8) -> dict:
    """Map real 8-DOF vector ``q8`` (7 arm joints + gripper gear rad) to simulator joint targets.

    - Arm joints ``q[:7]`` follow ``arm_ik._joints(q7)`` order (``rev_motor_01`` .. ``rev_motor_07``),
      matching ``decomp_grasp_gap_r1.py:162`` and ``elrobot_onearm.ARM``.
    - Gripper value ``q[7]`` (gear radians, 0 = open, ``GEAR_CLOSED = 2.2028`` = closed) maps to the
      simulator's directly driven prismatic jaw joints via ``elrobot_onearm.GEAR_M_PER_RAD`` (0.0115 m/rad):
      ``rev_motor_08_1 = -GEAR_M_PER_RAD * q[7]`` and ``rev_motor_08_2 = +GEAR_M_PER_RAD * q[7]``.
      (``rev_motor_08`` is fixed/visual-only in the ElRobot USD per ``elrobot_import.yaml:112-113``.)
    """
    arr = np.asarray(q8, dtype=float)
    if arr.shape != (8,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"q8 must be 8 finite numbers, got shape {arr.shape}")
    q7 = arr[:7]
    q_grip_rad = float(arr[7])
    arm_dict = arm_ik._joints(q7)
    arm_ordered = [float(arm_dict[name]) for name in EO.ARM]
    jaw_m = float(EO.GEAR_M_PER_RAD * q_grip_rad)
    jaws = (-jaw_m, jaw_m)
    targets9 = EO.arm_teleport_targets(arm_ordered, jaws=jaws)
    return {
        "q7_rad": [float(v) for v in q7],
        "arm_joints_ordered": {name: float(arm_dict[name]) for name in EO.ARM},
        "arm_ik_joints_dict": {k: float(v) for k, v in arm_dict.items()},
        "gripper_q_rad": q_grip_rad,
        "jaw_displacement_m": jaw_m,
        "jaw_targets_m": {EO.JAW_1: float(jaws[0]), EO.JAW_2: float(jaws[1])},
        "targets9": [float(v) for v in targets9],
        "joint_order9": [*EO.ARM, EO.JAW_1, EO.JAW_2],
    }


def load_robot_base(robot_base_json: Path, base_z_override: float | None = 0.0) -> dict:
    """Load robot base xy/yaw from a robot-base JSON, optionally overriding z (default 0.0 for counter z=0)."""
    data = json.loads(Path(robot_base_json).read_text(encoding="utf-8"))
    pos = [float(v) for v in data["pos_m"]]
    if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
        raise ValueError(f"{robot_base_json}: invalid pos_m {pos!r}")
    yaw = float(data["yaw_rad"])
    if not math.isfinite(yaw):
        raise ValueError(f"{robot_base_json}: invalid yaw_rad {yaw!r}")
    if base_z_override is not None:
        pos[2] = float(base_z_override)
    return {"pos_m": pos, "yaw_rad": yaw}


def read_wrist_camera_intrinsics(wrist_mount_json: Path) -> dict:
    """Read focal_length_mm and horizontal_aperture_mm from the wrist mount JSON."""
    data = json.loads(Path(wrist_mount_json).read_text(encoding="utf-8"))
    cam = data.get("camera", {})
    focal_mm = float(cam.get("focal_length_mm", EO.FRONT_FOCAL_MM))
    h_ap_mm = float(cam["horizontal_aperture_mm"]) if "horizontal_aperture_mm" in cam else None
    return {
        "focal_length_mm": focal_mm,
        "horizontal_aperture_mm": h_ap_mm,
        "camera_block": cam,
    }


def build_render_sequence(samples: list[dict], *, repeat_first: bool = True) -> list[tuple[str, dict]]:
    """Build ordered (tag, sample_row) render sequence; appends ``<first_tag>b`` for Gate A when repeat_first=True."""
    if not samples:
        raise ValueError("samples must be non-empty")
    seq = [(f"{int(row['i']):03d}", row) for row in samples]
    if repeat_first:
        first_tag, first_row = seq[0]
        seq.append((f"{first_tag}b", first_row))
    return seq


def extract_knife_mask(
    seg_instance,
    seg_info: dict,
    *,
    knife_name: str = EO.KNIFE_NAME,
    knife_prim_path: str | None = None,
) -> np.ndarray:
    """Extract binary uint8 mask (0 or 255) for pixels belonging exclusively to the knife instance."""
    seg = seg_instance.detach().cpu().numpy() if hasattr(seg_instance, "detach") else np.asarray(seg_instance)
    knife_ids: list[int] = []
    for k, label in (seg_info or {}).items():
        s = str(label)
        if s == knife_name or (knife_prim_path and (s == knife_prim_path or s.startswith(knife_prim_path + "/"))):
            knife_ids.append(int(k))
    if not knife_ids:
        return np.zeros(seg.shape[:2], dtype=np.uint8)
    mask = np.isin(seg, knife_ids)
    return (mask.astype(np.uint8) * 255)


def resize_mask_nearest(mask: np.ndarray, target_wh: tuple[int, int]) -> np.ndarray:
    """Resize binary uint8 mask (H, W) with values in {0, 255} using PIL.Image.Resampling.NEAREST.

    Applies the exact same anisotropic resize geometry as ``tofu_policy_episodes.resize_rgb_bilinear``
    (no crop, direct W_out x H_out resize) while preserving binary {0, 255} labels.
    """
    w_out, h_out = int(target_wh[0]), int(target_wh[1])
    arr = np.asarray(mask, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D (H, W), got shape {arr.shape}")
    if arr.shape[1] == w_out and arr.shape[0] == h_out:
        return np.where(arr > 0, 255, 0).astype(np.uint8)
    resized = np.asarray(
        Image.fromarray(arr, mode="L").resize((w_out, h_out), Image.Resampling.NEAREST),
        dtype=np.uint8,
    )
    return np.where(resized > 0, 255, 0).astype(np.uint8)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> dict:
    """Compute binary mask IoU and pixel counts (returns 0.0 when union is empty)."""
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    if a.shape != b.shape:
        raise ValueError(f"mask shape mismatch: {a.shape} vs {b.shape}")
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    iou = float(inter / union) if union > 0 else 0.0
    return {
        "iou": iou,
        "pixels_a": int(a.sum()),
        "pixels_b": int(b.sum()),
        "intersection": inter,
        "union": union,
    }


def compute_rgb_diff_stats(rgb_a: np.ndarray, rgb_b: np.ndarray, *, ch_thresh: int = GATE_A_RGB_DIFF_THRESHOLD) -> dict:
    """Compute record-only RGB difference stats between two uint8 RGB frames."""
    a = np.asarray(rgb_a, dtype=np.int16)
    b = np.asarray(rgb_b, dtype=np.int16)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"rgb shape mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    max_ch = diff.max(axis=2)
    return {
        "mean_abs_diff": float(diff.mean()),
        "max_ch_diff_gt_thresh_frac": float((max_ch > int(ch_thresh)).mean()),
        "ch_thresh": int(ch_thresh),
    }


def compute_gate_a(
    first_tag: str,
    repeat_tag: str,
    first_frames: dict[str, dict[str, np.ndarray]],
    repeat_frames: dict[str, dict[str, np.ndarray]],
    *,
    iou_threshold: float = GATE_A_IOU_THRESHOLD,
) -> dict:
    """Compute Gate A order-independence metrics comparing first_tag vs repeat_tag across all cameras."""
    per_cam = {}
    for cam_name in sorted(first_frames):
        if cam_name not in repeat_frames:
            raise ValueError(f"camera {cam_name!r} missing in repeat_frames")
        iou_rec = compute_mask_iou(first_frames[cam_name]["mask"], repeat_frames[cam_name]["mask"])
        rgb_rec = compute_rgb_diff_stats(first_frames[cam_name]["rgb"], repeat_frames[cam_name]["rgb"])
        per_cam[cam_name] = {
            "mask_iou": round(iou_rec["iou"], 6),
            "knife_pixels_first": iou_rec["pixels_a"],
            "knife_pixels_repeat": iou_rec["pixels_b"],
            "intersection_pixels": iou_rec["intersection"],
            "union_pixels": iou_rec["union"],
            "rgb_mean_abs_diff": round(rgb_rec["mean_abs_diff"], 6),
            "rgb_max_ch_diff_gt10_frac": round(rgb_rec["max_ch_diff_gt_thresh_frac"], 6),
            "pass": bool(iou_rec["iou"] >= float(iou_threshold)),
        }
    return {
        "first_tag": first_tag,
        "repeat_tag": repeat_tag,
        "iou_threshold": float(iou_threshold),
        "cameras": per_cam,
        "pass": bool(per_cam) and all(v["pass"] for v in per_cam.values()),
    }


def build_sensor_configs(
    *,
    render_16_9_resize: bool,
    wrist_size: tuple[int, int] = DEFAULT_WRIST_SIZE,
    top_size: tuple[int, int] = DEFAULT_TOP_SIZE,
    top_camera_json: Path | None = DEFAULT_TOP_CAMERA_JSON,
) -> tuple[list[dict], dict, object | None]:
    """Build OmniGibson external_sensors list and resize target map matching tofu_policy_episodes.py.

    Sensors are created with ``modalities=["rgb"]`` so ``env.reset()`` does not invoke
    ``seg_semantic`` (which requires ``behavior-1k-assets/systems``, absent in subset installs);
    ``seg_instance`` is attached to each sensor's Replicator render product via
    ``cam._add_modality_to_backend("seg_instance")`` right after ``env.reset()``.

    Returns:
        (sensors, resize_targets, topcam)
    """
    wrist_render_wh = TPE.REAL_ASPECT_RENDER_WH if render_16_9_resize else tuple(int(v) for v in wrist_size)
    sensors = [
        {
            "sensor_type": "VisionSensor",
            "name": "wrist",
            "modalities": ["rgb"],
            "sensor_kwargs": {
                "image_width": int(wrist_render_wh[0]),
                "image_height": int(wrist_render_wh[1]),
                "clipping_range": [0.01, 20.0],
            },
            "position": [0.0, 0.0, 0.5],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }
    ]
    resize_targets: dict[str, tuple[int, int]] = {}
    if render_16_9_resize:
        resize_targets["wrist"] = (int(wrist_size[0]), int(wrist_size[1]))

    topcam = None
    if top_camera_json is not None:
        top_render_wh = TPE.REAL_ASPECT_RENDER_WH if render_16_9_resize else tuple(int(v) for v in top_size)
        topcam = TC.load(top_camera_json, top_render_wh)
        sensors.append(TC.sensor_config(topcam))
        if render_16_9_resize:
            resize_targets["top"] = (int(top_size[0]), int(top_size[1]))

    return sensors, resize_targets, topcam


def identify_runner_removals(rec, clear: tuple[str, ...] = DEFAULT_CLEAR_CATEGORIES) -> list[dict]:
    """Identify scene objects to remove using the same lookup as tofu_og_cut.edit_scene:170-174.

    Removes ``rec.find("tofu")`` (static scene food), ``rec.find("knife")`` (static scene knife),
    and any object whose category contains a substring in ``clear`` (default ``("paper_towel",)``).
    """
    seen: set[str] = set()
    out: list[dict] = []

    def _add(obj, reason: str):
        if obj.name not in seen:
            seen.add(obj.name)
            out.append({"name": obj.name, "category": obj.category, "reason": reason})

    _add(rec.find("tofu"), "rec.find('tofu')")
    _add(rec.find("knife"), "rec.find('knife')")
    for obj in rec.objects.values():
        if any(c in obj.category for c in clear):
            _add(obj, f"clear({clear})")
    return out


def prepare_scene_dict(
    scene: dict,
    knife_usd: str,
    *,
    rec=None,
    clear: tuple[str, ...] = DEFAULT_CLEAR_CATEGORIES,
    apply_level_board: bool = True,
) -> tuple[dict, dict]:
    """Prepare kitchen_mesh scene dict matching tofu_policy_episodes.py (--level-board, --clear).

    - Removes ``robot0`` (replaced by ElRobot config).
    - When ``rec`` (from ``tofu_real2sim.load_reconstruction``) is provided:
      - Removes static scene tofu, static scene knife, and ``clear`` objects via
        ``identify_runner_removals(rec, clear)`` (same lookup as ``tofu_og_cut.edit_scene:170-174``).
      - Levels the cutting board via ``tofu_policy_episodes.level_board(rec, reg)`` when
        ``apply_level_board`` is True, keeping its original scale (matching
        ``tofu_policy_episodes.py:2112-2117``).
    - Inserts the pinned ElRobot knife ``USDObject`` under ``EO.KNIFE_NAME``.

    Returns:
        (prepared_scene_dict, scene_prep_record)
    """
    out = json.loads(json.dumps(scene))
    init = out["objects_info"]["init_info"]
    reg = out["state"]["registry"]["object_registry"]
    init.pop("robot0", None)
    reg.pop("robot0", None)

    removed_objects: list[dict] = []
    board_record: dict = {"applied": False}
    if rec is not None:
        removed_objects = identify_runner_removals(rec, clear=clear)
        for item in removed_objects:
            init.pop(item["name"], None)
            reg.pop(item["name"], None)

        board_obj = rec.find("board")
        before_top_z_m = float(board_obj.mesh.vertices[:, 2].max())
        before_bottom_z_m = float(board_obj.mesh.vertices[:, 2].min())
        scale0 = list(init[board_obj.name]["args"].get("scale", [1.0, 1.0, 1.0]))
        if apply_level_board:
            pos, ori = TPE.level_board(rec, reg)
            after_top_z_m = float(board_obj.mesh.vertices[:, 2].max())
            after_bottom_z_m = float(board_obj.mesh.vertices[:, 2].min())
            init[board_obj.name]["args"]["scale"] = scale0
            reg[board_obj.name]["root_link"] = {
                "pos": [float(x) for x in pos],
                "ori": [float(x) for x in ori],
                "lin_vel": [0.0, 0.0, 0.0],
                "ang_vel": [0.0, 0.0, 0.0],
            }
            board_record = {
                "applied": True,
                "method": "tofu_policy_episodes.level_board",
                "board_name": board_obj.name,
                "board_category": board_obj.category,
                "before_top_z_m": round(before_top_z_m, 6),
                "after_top_z_m": round(after_top_z_m, 6),
                "dz_top_mm": round(1e3 * (after_top_z_m - before_top_z_m), 4),
                "before_bottom_z_m": round(before_bottom_z_m, 6),
                "after_bottom_z_m": round(after_bottom_z_m, 6),
                "pos_m": [float(x) for x in pos],
                "ori_xyzw": [float(x) for x in ori],
                "scale": scale0,
            }
        else:
            board_record = {
                "applied": False,
                "board_name": board_obj.name,
                "board_category": board_obj.category,
                "top_z_m": round(before_top_z_m, 6),
            }

    init[EO.KNIFE_NAME] = {
        "class_module": "omnigibson.objects.usd_object",
        "class_name": "USDObject",
        "args": {"name": EO.KNIFE_NAME, "usd_path": str(knife_usd), "category": "knife", "fixed_base": False},
    }
    reg[EO.KNIFE_NAME] = {
        "is_asleep": False,
        "non_kin": {},
        "root_link": {
            "pos": [0.0, 0.0, 0.5],
            "ori": [0.0, 0.0, 0.0, 1.0],
            "lin_vel": [0.0, 0.0, 0.0],
            "ang_vel": [0.0, 0.0, 0.0],
        },
    }
    prep_record = {
        "removed_robot": "robot0",
        "removed_objects": removed_objects,
        "clear_categories": list(clear),
        "board_levelling": board_record,
    }
    return out, prep_record


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Render real robot joint poses (i=1, i=66) for wrist-view G5 pre-render verification."
    )
    ap.add_argument("--knife", choices=list(EK.KNIFES), default=DEFAULT_KNIFE,
                    help=f"Pinned knife key from elrobot_knife.KNIFES (default: {DEFAULT_KNIFE}).")
    ap.add_argument("--wrist-mount-json", type=Path, default=DEFAULT_WRIST_MOUNT_JSON,
                    help="Real-aligned wrist mount JSON.")
    ap.add_argument("--top-camera", type=Path, default=DEFAULT_TOP_CAMERA_JSON,
                    help="Top-down camera JSON (omit with --no-top-camera to skip top view).")
    ap.add_argument("--no-top-camera", action="store_true",
                    help="Skip top-down camera rendering.")
    ap.add_argument("--scene-json", type=Path, default=DEFAULT_SCENE_JSON,
                    help="Kitchen mesh scene JSON (reconstructed_og_scene.json).")
    ap.add_argument("--robot-base-json", type=Path, default=DEFAULT_ROBOT_BASE_JSON,
                    help="Robot base JSON providing xy/yaw.")
    ap.add_argument("--base-z", type=float, default=0.0,
                    help="Override robot base z [m] (default: 0.0 counter surface, no pedestal).")
    ap.add_argument("--samples-jsonl", type=Path, default=DEFAULT_SAMPLES_JSONL,
                    help="Real cut_photos samples.jsonl.")
    ap.add_argument("--sample-ids", type=int, nargs="+", default=list(DEFAULT_SAMPLE_IDS),
                    help="Sample integer IDs (field `i`) to render (default: 1 66).")
    ap.add_argument("--render-16-9-resize", action="store_true",
                    help="Render cameras at 448x252 (16:9) and BILINEAR resize to policy sizes.")
    ap.add_argument("--wrist-size", type=int, nargs=2, default=list(DEFAULT_WRIST_SIZE), metavar=("W", "H"),
                    help="Output wrist PNG size W H (default: 224 224).")
    ap.add_argument("--top-size", type=int, nargs=2, default=list(DEFAULT_TOP_SIZE), metavar=("W", "H"),
                    help="Output top PNG size W H (default: 304 224).")
    ap.add_argument("--warmup-renders", type=int, default=DEFAULT_WARMUP_RENDERS,
                    help="Number of og.sim.render() warmup frames per pose without physics stepping.")
    ap.add_argument("--floor-plane-visible", type=int, choices=(0, 1), default=0,
                    help="Show OmniGibson floor plane at z=0 (default: 0, matching demo runner --floor-plane-visible 0).")
    ap.add_argument("--clear", nargs="*", default=list(DEFAULT_CLEAR_CATEGORIES),
                    help="Category substrings to remove from the scene (default: paper_towel, matching runner --clear).")
    ap.add_argument("--skip-knife-render-sync", action="store_true",
                    help="Diagnostic flag: skip USD->Fabric XForm sync for knife.root_link (reproduces r1 lag).")
    ap.add_argument("--meta-filename", type=str, default=DEFAULT_META_FILENAME,
                    help=f"Output metadata JSON filename (default: {DEFAULT_META_FILENAME}).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Output directory for PNGs and metadata JSON.")
    return ap


def _git_info() -> dict:
    def _run(cmd):
        r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else None

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _pose_to_mat(pos, quat_xyzw) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(np.asarray([float(v) for v in quat_xyzw], dtype=float)).as_matrix()
    T[:3, 3] = np.asarray([float(v) for v in pos], dtype=float)
    return T


def _mat_to_pos_quat(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(T[:3, 3], dtype=float)
    quat = Rot.from_matrix(np.asarray(T[:3, :3], dtype=float)).as_quat()  # xyzw
    return pos, quat


def _np_rgb(x) -> np.ndarray:
    arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return arr[:, :, :3].astype(np.uint8)


def read_camera_rgb_and_seg_instance(cam) -> tuple[np.ndarray, np.ndarray, dict, str]:
    """Read (rgb_uint8, seg_instance_array, id_to_labels, read_mode) from a VisionSensor.

    Reads RGB via ``cam.get_obs()`` (with ``modalities=["rgb"]``) and instance segmentation
    directly from the attached Replicator ``seg_instance`` annotator (bypassing ``seg_semantic``
    remapping, which fails on subset installs without ``behavior-1k-assets/systems``).
    """
    obs, info = cam.get_obs()
    rgb = _np_rgb(obs["rgb"])
    if "seg_instance" in obs:
        seg = obs["seg_instance"]
        seg_arr = seg.detach().cpu().numpy() if hasattr(seg, "detach") else np.asarray(seg)
        return rgb, seg_arr, info.get("seg_instance", {}), "get_obs"
    raw_seg = cam._annotators["seg_instance"].get_data(device="cpu")
    seg_data = raw_seg["data"] if isinstance(raw_seg, dict) else raw_seg
    seg_info = raw_seg.get("info", {}).get("idToLabels", {}) if isinstance(raw_seg, dict) else {}
    return rgb, np.asarray(seg_data), seg_info, "replicator_seg_instance_annotator"


COMPAT_LIB_DIR = (os.environ.get("SIMFOUNDRY_COMPAT_LIBS", "compat_libs") + '/lib')
LAUNCH_ENV_KEYS = (
    "CUDA_DEVICE_ORDER",
    "LD_LIBRARY_PATH",
    "OMNIGIBSON_DATA_PATH",
    "OMNIGIBSON_HEADLESS",
    "OMNI_KIT_ACCEPT_EULA",
    "PYTHONPATH",
)


def check_no_preloaded_warp() -> None:
    """Refuse launching Kit if pip's warp was already imported into sys.modules."""
    if "warp" in sys.modules:
        wfile = getattr(sys.modules["warp"], "__file__", None)
        raise RuntimeError(
            f"warp was imported before og.launch() ({wfile!r}); Kit's bundled warp must load first"
        )


def verify_outputs(
    out_dir: Path,
    sample_ids: tuple[int, ...] | list[int],
    *,
    include_top: bool,
    wrist_size: tuple[int, int] = DEFAULT_WRIST_SIZE,
    top_size: tuple[int, int] = DEFAULT_TOP_SIZE,
    meta_filename: str = DEFAULT_META_FILENAME,
    repeat_first: bool = True,
    include_masks: bool = True,
) -> list[Path]:
    """Verify meta JSON and every expected RGB + knife-mask PNG exist and are non-empty before returning success."""
    tags = [f"{int(sid):03d}" for sid in sample_ids]
    if repeat_first and tags:
        tags.append(f"{tags[0]}b")
    expected: list[Path] = [Path(out_dir) / meta_filename]
    ww, wh = int(wrist_size[0]), int(wrist_size[1])
    tw, th = int(top_size[0]), int(top_size[1])
    for tag in tags:
        expected.append(Path(out_dir) / f"{tag}_wrist_{ww}x{wh}.png")
        if include_masks:
            expected.append(Path(out_dir) / f"{tag}_wrist_knife_mask_{ww}x{wh}.png")
        if include_top:
            expected.append(Path(out_dir) / f"{tag}_top_{tw}x{th}.png")
            if include_masks:
                expected.append(Path(out_dir) / f"{tag}_top_knife_mask_{tw}x{th}.png")
    missing = [str(p) for p in expected if not (p.is_file() and p.stat().st_size > 0)]
    if missing:
        raise RuntimeError(f"missing or empty expected outputs: {missing}")
    return expected


def check_libglu() -> None:
    """Verify libGLU.so.1 is loadable before launching Kit/libneuray.

    Raises:
        RuntimeError: if libGLU.so.1 cannot be loaded, pointing to the compat_libs path.
    """
    try:
        ctypes.CDLL("libGLU.so.1")
    except OSError as err:
        raise RuntimeError(
            f"libGLU.so.1 could not be loaded ({err}); set LD_LIBRARY_PATH={COMPAT_LIB_DIR} before running"
        ) from err


def format_launch_command(argv=None) -> tuple[dict, str]:
    """Capture relevant launch env vars and a single-line reproducible command string."""
    env_map = {k: os.environ.get(k) for k in LAUNCH_ENV_KEYS if os.environ.get(k) is not None}
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_map.items())
    cmd_parts = [shlex.quote(sys.executable), *(shlex.quote(a) for a in (sys.argv if argv is None else argv))]
    cmd_str = f"{env_prefix} {' '.join(cmd_parts)}" if env_prefix else " ".join(cmd_parts)
    return env_map, cmd_str


def validate_inputs(args, *, check_glu: bool = True) -> dict:
    """Validate and load all CPU-checkable inputs before launching OmniGibson/Kit."""
    if check_glu:
        check_libglu()
    samples = load_samples(args.samples_jsonl, tuple(args.sample_ids))
    mapped_samples = [(row, map_real_q_to_sim(row["q"])) for row in samples]
    robot_base = load_robot_base(args.robot_base_json, base_z_override=args.base_z)
    base_T = EO.base_pose(robot_base["pos_m"], robot_base["yaw_rad"])

    knife_entry = EK.get(args.knife)
    knife_mount = EO.load_knife_mount_pinned(args.knife)
    T_G_knife = np.asarray(knife_mount["T"], dtype=float)
    knife_usd = knife_entry["usd"]["path"]
    if EK.sha256_file(knife_usd) != knife_entry["usd"]["sha256"]:
        raise ValueError(f"knife USD sha256 mismatch for {args.knife}: {knife_usd}")

    mount_T, mount_sha, mount_path = EO.right_wrist_mount(path=args.wrist_mount_json)
    wrist_intr = read_wrist_camera_intrinsics(args.wrist_mount_json)
    top_cam_path = None if args.no_top_camera else args.top_camera
    sensors, resize_targets, topcam = build_sensor_configs(
        render_16_9_resize=args.render_16_9_resize,
        wrist_size=tuple(args.wrist_size),
        top_size=tuple(args.top_size),
        top_camera_json=top_cam_path,
    )
    return {
        "mapped_samples": mapped_samples,
        "robot_base": robot_base,
        "base_T": base_T,
        "knife_entry": knife_entry,
        "T_G_knife": T_G_knife,
        "knife_usd": knife_usd,
        "mount_T": mount_T,
        "mount_sha": mount_sha,
        "mount_path": mount_path,
        "wrist_intr": wrist_intr,
        "top_cam_path": top_cam_path,
        "sensors": sensors,
        "resize_targets": resize_targets,
        "topcam": topcam,
    }


def run_render(args) -> dict:
    """Boot OmniGibson, place poses without physics stepping, render PNGs, and write metadata JSON."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate all CPU inputs before launching Isaac Sim / Kit.
    inp = validate_inputs(args)
    mapped_samples = inp["mapped_samples"]
    robot_base = inp["robot_base"]
    base_T = inp["base_T"]
    knife_entry = inp["knife_entry"]
    T_G_knife = inp["T_G_knife"]
    knife_usd = inp["knife_usd"]
    mount_T = inp["mount_T"]
    mount_path = inp["mount_path"]
    wrist_intr = inp["wrist_intr"]
    top_cam_path = inp["top_cam_path"]
    sensors = inp["sensors"]
    resize_targets = inp["resize_targets"]
    topcam = inp["topcam"]

    check_no_preloaded_warp()
    import omnigibson as og  # noqa: E402
    from omnigibson.macros import gm  # noqa: E402
    from omnigibson.prims.xform_prim import XFormPrim  # noqa: E402
    from simfoundry.utils.og_utils import apply_teleop_omnigibson_macros  # noqa: E402

    apply_teleop_omnigibson_macros(enable_tr=False)
    gm.ENABLE_OBJECT_STATES = False
    check_no_preloaded_warp()
    dt = 1.0 / 60.0
    og.launch(physics_dt=dt, rendering_dt=dt, sim_step_dt=dt, device="cpu")
    import torch as th  # noqa: E402
    import simfoundry.robots  # noqa: F401,E402 - registers ElRobot with OmniGibson
    from simfoundry.utils.scene_utils import load_json_with_absolute_usd_paths  # noqa: E402

    scene_dir = Path(args.scene_json).resolve().parents[1]
    rec = load_reconstruction(scene_dir)
    scene_raw = load_json_with_absolute_usd_paths(str(args.scene_json))
    scene, scene_prep_record = prepare_scene_dict(
        scene_raw,
        knife_usd,
        rec=rec,
        clear=tuple(args.clear),
        apply_level_board=True,
    )
    floor_visible = bool(args.floor_plane_visible)
    configs = {
        "env": {
            "action_frequency": 60,
            "rendering_frequency": 60,
            "physics_frequency": 60,
            "external_sensors": sensors,
        },
        "scene": {
            "type": "Scene",
            "scene_file": scene,
            "use_floor_plane": True,
            "floor_plane_visible": floor_visible,
            "use_skybox": True,
            "include_robots": False,
        },
        "robots": [EO.robot_entry(robot_base)],
    }
    env = og.Environment(configs=configs)
    env.reset()

    cams = {s["name"]: env.external_sensors[s["name"]] for s in sensors}
    for cam in cams.values():
        cam._add_modality_to_backend("seg_instance")
    cams["wrist"].focal_length = float(wrist_intr["focal_length_mm"])
    if args.render_16_9_resize and wrist_intr["horizontal_aperture_mm"] is not None:
        # Matches tofu_policy_episodes.py:2270-2277 (VisionSensor exposes horizontal_aperture only; RTX uses square pixels).
        cams["wrist"].horizontal_aperture = float(wrist_intr["horizontal_aperture_mm"])

    top_readback = None
    if topcam is not None:
        for _ in range(4):
            og.sim.render()
        cp = cams[TC.SENSOR_NAME].camera_parameters
        v_mat = cp["cameraViewTransform"].detach().cpu().numpy() if hasattr(cp["cameraViewTransform"], "detach") else np.asarray(cp["cameraViewTransform"])
        p_mat = cp["cameraProjection"].detach().cpu().numpy() if hasattr(cp["cameraProjection"], "detach") else np.asarray(cp["cameraProjection"])
        res = [int(v) for v in cp["renderProductResolution"]]
        top_readback = TC.check_readback(topcam, v_mat, p_mat, res)

    robot = env.robots[0]
    robot.control_enabled = False
    knife = env.scene.object_registry("name", EO.KNIFE_NAME)
    arm = EO.ElRobotArm(robot, base_T)
    wrist_off = EO.wrist_offset(mount_T)
    idx9 = arm.robot.idx9

    render_sequence = build_render_sequence([row for row, _ in mapped_samples], repeat_first=True)
    mapped_by_i = {int(row["i"]): mapped for row, mapped in mapped_samples}
    knife_render_sync = not bool(args.skip_knife_render_sync)

    sample_records = []
    captured_frames: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for tag, row in render_sequence:
        sid = int(row["i"])
        mapped = mapped_by_i[sid]
        # Place joints without stepping physics.
        EO.teleport(robot, idx9, mapped["targets9"], th)
        og.sim.render()

        # Verify simulator Gripper_Base_v1_1 matches CPU FK at q7.
        T_fk_map, _ = EO._kin().fk(mapped["arm_ik_joints_dict"])
        G_fk = base_T @ np.asarray(T_fk_map[EO.GRIPPER_LINK], dtype=float)
        p_g, q_g = robot.links[EO.GRIPPER_LINK].get_position_orientation()
        G_sim = _pose_to_mat(p_g, q_g)
        fk_pos, fk_quat = _mat_to_pos_quat(G_fk)
        sim_pos, sim_quat = _mat_to_pos_quat(G_sim)
        fk_mm, fk_deg = SA.pose_error(fk_pos, fk_quat, sim_pos, sim_quat)
        if fk_mm > GRIPPER_FK_TOL_MM or fk_deg > GRIPPER_FK_TOL_DEG:
            raise RuntimeError(
                f"sample {tag}: Gripper_Base_v1_1 sim vs FK mismatch ({fk_mm:.3f} mm, {fk_deg:.3f} deg) "
                "after teleport+render without physics step"
            )

        # Place knife rigidly at Gripper_Base_v1_1 @ T_G_knife (no physics step).
        # Unarticulated USDObject.set_position_orientation routes to RigidDynamicPrim._rigid_prim_view.set_world_poses,
        # which does not flush to Fabric (usdrt) without a physics step when ENABLE_FLATCACHE=True.
        # Syncing knife.root_link via XFormPrim.set_position_orientation writes USD xformOps and calls
        # ClearWorldXform() + SetLocalXformFromUsd() so Hydra renders the new pose immediately.
        K = G_sim @ T_G_knife
        k_pos, k_quat = _mat_to_pos_quat(K)
        k_pos_t = th.tensor(k_pos, dtype=th.float32)
        k_quat_t = th.tensor(k_quat, dtype=th.float32)
        knife.set_position_orientation(position=k_pos_t, orientation=k_quat_t)
        knife.set_linear_velocity(th.zeros(3, dtype=th.float32))
        knife.set_angular_velocity(th.zeros(3, dtype=th.float32))
        if knife_render_sync:
            XFormPrim.set_position_orientation(knife.root_link, position=k_pos_t, orientation=k_quat_t, frame="world")

        # Place wrist camera identically to tofu_policy_episodes.EpisodeRun.capture(): E @ EO.wrist_offset(mount_T).
        E = arm.eef()
        C_eef = E @ wrist_off
        C_grip = G_sim @ mount_T
        c_pos, c_quat = _mat_to_pos_quat(C_eef)
        cg_pos, cg_quat = _mat_to_pos_quat(C_grip)
        cam_mm, cam_deg = SA.pose_error(c_pos, c_quat, cg_pos, cg_quat)
        cams["wrist"].set_position_orientation(
            position=th.tensor(c_pos, dtype=th.float32),
            orientation=th.tensor(c_quat, dtype=th.float32),
        )

        # Warmup renders only (no physics stepping).
        for _ in range(max(1, int(args.warmup_renders))):
            og.sim.render()

        outputs = {}
        captured_frames[tag] = {}
        for cam_name in ("wrist", "top"):
            if cam_name not in cams:
                continue
            rgb, seg_arr, seg_info, seg_read_mode = read_camera_rgb_and_seg_instance(cams[cam_name])
            mask = extract_knife_mask(
                seg_arr,
                seg_info,
                knife_name=EO.KNIFE_NAME,
                knife_prim_path=knife.prim_path,
            )
            raw_wh = [int(rgb.shape[1]), int(rgb.shape[0])]
            if cam_name in resize_targets:
                rgb = TPE.resize_rgb_bilinear(rgb, resize_targets[cam_name])
                mask = resize_mask_nearest(mask, resize_targets[cam_name])
            out_w, out_h = int(rgb.shape[1]), int(rgb.shape[0])
            png_path = out_dir / f"{tag}_{cam_name}_{out_w}x{out_h}.png"
            mask_path = out_dir / f"{tag}_{cam_name}_knife_mask_{out_w}x{out_h}.png"
            Image.fromarray(rgb, mode="RGB").save(png_path, format="PNG")
            Image.fromarray(mask, mode="L").save(mask_path, format="PNG")
            captured_frames[tag][cam_name] = {"rgb": rgb, "mask": mask}
            outputs[cam_name] = {
                **file_hashes(png_path),
                "render_wh": raw_wh,
                "output_wh": [out_w, out_h],
                "resized": cam_name in resize_targets,
                "text_overlay": False,
                "seg_read_mode": seg_read_mode,
                "knife_mask": {
                    **file_hashes(mask_path),
                    "output_wh": [out_w, out_h],
                    "knife_pixels": int((mask > 0).sum()),
                    "resize_method": "PIL.Image.Resampling.NEAREST" if cam_name in resize_targets else None,
                    "text_overlay": False,
                },
            }

        sample_records.append({
            "i": sid,
            "tag": tag,
            "t": row.get("t"),
            "q_raw_8": [float(v) for v in row["q"]],
            "arm_joints_ordered": mapped["arm_joints_ordered"],
            "gripper_q_rad": mapped["gripper_q_rad"],
            "jaw_targets_m": mapped["jaw_targets_m"],
            "gripper_base_fk_vs_sim": {"diff_mm": round(fk_mm, 6), "diff_deg": round(fk_deg, 6)},
            "wrist_cam_eef_vs_gripper": {"diff_mm": round(cam_mm, 6), "diff_deg": round(cam_deg, 6)},
            "outputs": outputs,
        })

    first_tag = render_sequence[0][0]
    repeat_tag = render_sequence[-1][0]
    gate_a = compute_gate_a(first_tag, repeat_tag, captured_frames[first_tag], captured_frames[repeat_tag])

    launch_env, command_line = format_launch_command()
    meta = {
        "schema": "g5_sim_render_r2/v1",
        "git": _git_info(),
        "launch_env": launch_env,
        "command_line": command_line,
        "knife": {
            "key": args.knife,
            "usd": file_hashes(Path(knife_usd)),
            "mount": file_hashes(Path(knife_entry["mount"]["path"])),
        },
        "config_files": {
            "scene_json": file_hashes(args.scene_json),
            "wrist_mount_json": file_hashes(Path(mount_path)),
            "top_camera_json": None if top_cam_path is None else file_hashes(top_cam_path),
            "robot_base_json": file_hashes(args.robot_base_json),
            "samples_jsonl": file_hashes(args.samples_jsonl),
        },
        "robot_base": {
            "pos_m": robot_base["pos_m"],
            "yaw_rad": robot_base["yaw_rad"],
            "base_z_override_m": args.base_z,
            "pedestal_included": False,
            "note": "Counter z=0 matching topdown_camera_real_20261208.json (v9e_robot_base xy/yaw at counter z=0).",
        },
        "gripper_mapping": {
            "source_index": 7,
            "source_unit": "gear_rad (rev_motor_08)",
            "sim_joints": [EO.JAW_1, EO.JAW_2],
            "formula": "rev_motor_08_1 = -GEAR_M_PER_RAD * q[7]; rev_motor_08_2 = +GEAR_M_PER_RAD * q[7]",
            "gear_m_per_rad": EO.GEAR_M_PER_RAD,
            "gear_closed_rad": EO.GEAR_CLOSED,
            "note": "rev_motor_08 is fixed/visual-only in ElRobot USD (elrobot_import.yaml:112-113); prismatic jaws are driven directly.",
        },
        "scene_prep": scene_prep_record,
        "render_config": {
            "render_16_9_resize": bool(args.render_16_9_resize),
            "knife_render_sync": knife_render_sync,
            "knife_render_sync_method": (
                "XFormPrim.set_position_orientation(knife.root_link, frame='world') -> ClearWorldXform + SetLocalXformFromUsd"
                if knife_render_sync else "disabled (--skip-knife-render-sync)"
            ),
            "render_sequence_tags": [tag for tag, _ in render_sequence],
            "floor_plane_visible": floor_visible,
            "use_skybox": True,
            "wrist_render_wh": list(TPE.REAL_ASPECT_RENDER_WH if args.render_16_9_resize else args.wrist_size),
            "wrist_output_wh": [int(args.wrist_size[0]), int(args.wrist_size[1])],
            "top_render_wh": None if top_cam_path is None else list(TPE.REAL_ASPECT_RENDER_WH if args.render_16_9_resize else args.top_size),
            "top_output_wh": None if top_cam_path is None else [int(args.top_size[0]), int(args.top_size[1])],
            "resize_function": (
                "tofu_policy_episodes.resize_rgb_bilinear (PIL.Image.Resampling.BILINEAR)"
                if args.render_16_9_resize else None
            ),
            "mask_resize_function": (
                "g5_render_real_q.resize_mask_nearest (PIL.Image.Resampling.NEAREST)"
                if args.render_16_9_resize else None
            ),
            "wrist_focal_length_mm": float(wrist_intr["focal_length_mm"]),
            "wrist_horizontal_aperture_mm": wrist_intr["horizontal_aperture_mm"],
            "warmup_renders": int(args.warmup_renders),
            "physics_stepped": False,
            "tofu_included": False,
            "tofu_reason": "DECISIONS 8224: G5 pre-render checks wrist camera & v7_realfit knife mount only; tofu placement is deferred.",
            "top_readback": top_readback,
        },
        "gate_a": gate_a,
        "samples": sample_records,
    }
    meta_path = out_dir / args.meta_filename
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    verify_outputs(
        out_dir,
        args.sample_ids,
        include_top=(top_cam_path is not None),
        wrist_size=tuple(args.wrist_size),
        top_size=tuple(args.top_size),
        meta_filename=args.meta_filename,
        repeat_first=True,
        include_masks=True,
    )
    og.shutdown()
    return meta


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    try:
        meta = run_render(args)
        print(json.dumps({"out_dir": str(args.out_dir), "samples": [s["tag"] for s in meta["samples"]]}, indent=2), flush=True)
    except SystemExit as exc:
        if exc.code in (None, 0):
            raise
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
