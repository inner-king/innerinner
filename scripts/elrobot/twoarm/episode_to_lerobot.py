# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-arm episodes (episode.npz + episode.json from episode_1b.py) to a LeRobot dataset (R6, coder 2, 2026-11-13).

Features: observation.state (16) and action (16) named by state_layout / action_layout; observation.images.front,
observation.images.left_wrist and observation.images.right_wrist (224 × 224 × 3). fps 10, robot_type "elrobot_bimanual",
--skip-ticks 0 by default (every tick is kept, D 8.1). The action is already the next tick's clean target (D 9), so it is
written as recorded, not shifted as the tofu converter shifts its commands.

meta/info.json gets the layouts, the camera names and the generator commit; the json of the episode is copied beside it.

With --episode-extra FILE, each episode's columns (the table a review reads per episode) are kept too: see load_episode_extra.
Without it, the output is the same as before that option existed.

The reference is lerobot 0.6.1 (codebase v3.0), so run it in the research env, which has it:
  /path/to/simfoundry_logs/research3_tofu_policy/envs/lerobot/bin/python episode_to_lerobot.py \
      --episode DIR [DIR ...] --root ROOT --repo-id local/elrobot_1b
The lerobot version that wrote the dataset is recorded in meta/info.json (lerobot_version).
"""

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

def info_extras(meta):
    """The dataset info fields that name the object, when the episode has them: the cylinder episodes carry 'stand_in',
    the tofu episodes 'object' (their specification). Nothing is written for a field the episode does not have."""
    out = {}
    if meta.get("stand_in"):
        out["stand_in"] = meta["stand_in"]
    if meta.get("object"):
        out["object"] = meta["object"]
    return out


def prepare_root(root, move_existing=False, now=None):
    """Make the dataset folder ready for a new dataset. Nothing that is there is deleted.

    Returns:
        Path or None: where the existing folder was moved (under <parent>/_moved/), or None if there was none.

    Raises:
        FileExistsError: if the folder exists and move_existing is False.
    """
    root = Path(root)
    if not root.exists():
        return None
    if not move_existing:
        raise FileExistsError(f"{root} exists; pass --move-existing to move it aside (nothing is deleted)")
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    dest = root.parent / "_moved" / f"{root.name}_{stamp}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root), str(dest))
    return dest


def check_records(records, fps):
    """Every episode's tick rate must be the dataset's fps, and all episodes must share one state layout.

    Raises:
        ValueError: on the first mismatch, naming the episode.
    """
    if not records:
        raise ValueError("no episodes")
    for r in records:
        if r.get("tick_hz") != fps:
            raise ValueError(f"{r.get('name')}: tick_hz {r.get('tick_hz')} is not the dataset fps {fps}")
    layouts = {tuple(r["state_layout"]) for r in records}
    if len(layouts) != 1:
        raise ValueError(f"the episodes have {len(layouts)} different state layouts")
    return True


def episode_task(record, task_arg=None):
    """The task sentence of one episode: its own 'task' field (the episode's specification), else the --task argument.

    Raises:
        ValueError: if neither is given.
    """
    if record.get("task"):
        return record["task"]
    if task_arg:
        return task_arg
    raise ValueError(f"{record.get('name')}: no task sentence (the episode has none and --task is not given)")


EPISODE_COLUMNS_FILE = "meta/episode_columns.json"


def load_episode_extra(path, names):
    """The per-episode columns of --episode-extra, checked against the episodes to convert before the dataset folder is made.

    The columns describe the episodes they sit beside, so a file that names other episodes, or leaves one out, would label the wrong
    rows: its names must be exactly the converted episodes' names.

    Args:
        path: a JSON file of the form {"episodes": {<name>: {<column>: value, ...}, ...}, ...}; other top-level keys may be there.
        names: the names of the episodes to convert (their folder names, s0 ... s19).

    Returns:
        (columns, raw): columns maps each name to its episode's dict; raw is the file's bytes, which are copied unchanged, not re-dumped.

    Raises:
        ValueError: when the file cannot be read, is not JSON or not that shape, or names other episodes than names (the message names
            the missing and the extra ones).
    """
    try:
        raw = Path(path).read_bytes()
    except OSError as err:
        raise ValueError(f"cannot read the episode columns file {path}: {err}") from None
    try:
        payload = json.loads(raw)
    except ValueError as err:
        raise ValueError(f"the episode columns file {path} is not JSON: {err}") from None
    episodes = payload.get("episodes") if isinstance(payload, dict) else None
    if not isinstance(episodes, dict):
        raise ValueError(f"the episode columns file {path} must be an object with an 'episodes' object")
    not_objects = sorted(name for name, cols in episodes.items() if not isinstance(cols, dict))
    if not_objects:
        raise ValueError(f"the episode columns file {path}: the columns of {not_objects} are not objects")
    wanted = set(names)
    missing = sorted(wanted - set(episodes))
    extra = sorted(set(episodes) - wanted)
    if missing or extra:
        raise ValueError(f"the episode columns file {path} does not name the episodes being converted: "
                         f"missing {missing}, extra {extra}")
    return {name: episodes[name] for name in names}, raw


def write_episode_columns(root, raw):
    """Copies the episode columns file's bytes unchanged into the dataset, and returns their sha256 (hex)."""
    path = Path(root) / EPISODE_COLUMNS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


CAMERAS = {"front": "observation.images.front", "wrist_left": "observation.images.left_wrist",
           "wrist_right": "observation.images.right_wrist"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", nargs="+", required=True, help="episode directories (episode.npz, episode.json)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", default="local/elrobot_1b")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--task", default=None,
                    help="the task sentence for episodes that carry none of their own (the cylinder episodes)")
    ap.add_argument("--move-existing", action="store_true",
                    help="move an existing --root aside under _moved/ (nothing is deleted); without it an existing root is refused")
    ap.add_argument("--skip-ticks", type=int, default=0)
    ap.add_argument("--images", choices=["video", "image"], default="video")
    ap.add_argument("--only-success", action="store_true",
                    help="leave out the episodes whose json says success is false (default: keep them, marked in the status)")
    ap.add_argument("--episode-extra", default=None, metavar="FILE",
                    help="the columns of each episode, JSON {\"episodes\": {\"s0\": {...}, ...}}; its names must be exactly the episodes "
                         "converted. Copied unchanged to meta/episode_columns.json")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(args.root)
    try:
        moved = prepare_root(root, args.move_existing)
    except FileExistsError as e:
        raise SystemExit(f"refused: {e}")
    if moved is not None:
        print("moved the existing folder to", moved, flush=True)
    records = [json.load(open(Path(p) / "episode.json")) for p in args.episode]
    try:
        check_records(records, args.fps)
        tasks = [episode_task(r, args.task) for r in records]
        # checked here, before LeRobotDataset.create makes any folder
        columns, extra_raw = (load_episode_extra(args.episode_extra, [Path(p).name for p in args.episode])
                              if args.episode_extra is not None else (None, None))
    except ValueError as e:
        raise SystemExit(f"refused: {e}")
    meta0 = json.load(open(Path(args.episode[0]) / "episode.json"))
    state_names = meta0["state_layout"]
    action_names = list(state_names)  # the action has the same 16 names (the json says so in words)
    z0 = np.load(Path(args.episode[0]) / "episode.npz")
    img = int(z0["images_front"].shape[1])
    features = {
        "observation.state": {"dtype": "float32", "shape": (16,), "names": state_names},
        "action": {"dtype": "float32", "shape": (16,), "names": action_names},
    }
    for cam, key in CAMERAS.items():
        features[key] = {"dtype": "video" if args.images == "video" else "image", "shape": (img, img, 3),
                         "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=args.fps, root=root, robot_type="elrobot_bimanual",
                               features=features, use_videos=args.images == "video", image_writer_threads=8)
    import inspect
    # lerobot 0.3.4 takes the task as an argument of add_frame; the newer API reads it from the frame dict
    task_as_arg = "task" in inspect.signature(ds.add_frame).parameters
    frames_total = 0
    status = []
    for k, ep_dir in enumerate(args.episode):
        ep_dir = Path(ep_dir)
        rec = json.load(open(ep_dir / "episode.json"))
        entry = {"name": rec.get("name"), "seed": rec.get("seed"), "success": rec.get("success"),
                 "failure": rec.get("failure"), "cut_occurred": rec.get("cut_occurred"),
                 "cut_from_grip_mm": rec.get("cut_from_grip_mm"), "force_per_mm_n": rec.get("force_per_mm_n"),
                 "overrides": rec.get("overrides"), "included": not (args.only_success and not rec.get("success"))}
        if columns is not None:
            entry["columns"] = columns[ep_dir.name]  # keyed by the folder name, the name the file uses
        status.append(entry)
        if not entry["included"]:
            continue
        z = np.load(ep_dir / "episode.npz")
        state, action = z["state"].astype(np.float32), z["action"].astype(np.float32)
        T = len(state)
        for i in range(args.skip_ticks, T):
            fr = {"observation.state": state[i], "action": action[i]}
            for cam, key in CAMERAS.items():
                fr[key] = z[f"images_{cam}"][i]
            if task_as_arg:
                ds.add_frame(fr, task=tasks[k])
            else:
                fr["task"] = tasks[k]
                ds.add_frame(fr)
            frames_total += 1
        ds.save_episode()
        shutil.copy(ep_dir / "episode.json", root / f"episode_{ep_dir.name}.json")
    (root / "meta").mkdir(parents=True, exist_ok=True)
    json.dump({"episodes": status, "only_success": args.only_success,
               "n_success": sum(bool(e["success"]) for e in status),
               "n_failed": sum(not e["success"] for e in status)},
              open(root / "meta" / "episode_status.json", "w"), indent=2, ensure_ascii=False)
    info_path = root / "meta" / "info.json"
    info = json.load(open(info_path))
    info["state_layout"] = state_names
    info["action_layout"] = action_names
    info["cameras"] = {cam: key for cam, key in CAMERAS.items()}
    import importlib.metadata as md
    info["lerobot_version"] = md.version("lerobot")
    info["generator_commit"] = meta0["generator_commit"]
    info.update(info_extras(meta0))
    info["skip_ticks"] = args.skip_ticks
    info["episode_status_file"] = "meta/episode_status.json"
    info["only_success"] = args.only_success
    if extra_raw is not None:
        info["episode_columns_file"] = EPISODE_COLUMNS_FILE
        info["episode_columns_sha256"] = write_episode_columns(root, extra_raw)
    json.dump(info, open(info_path, "w"), indent=2, ensure_ascii=False)
    print("wrote", root, "episodes", len(args.episode), "frames", frames_total, flush=True)


if __name__ == "__main__":
    main()
