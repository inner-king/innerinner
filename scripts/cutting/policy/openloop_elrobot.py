# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Open-loop check of an ElRobot dicing ACT checkpoint on the frames of its LeRobot dataset (CPU, a record: nothing here is a verdict).

For every frame the checkpoint predicts a chunk from the recorded observation. Two numbers per joint (rad):
  first   |chunk[0] - the recorded action|, every frame
  sched   the evaluation's schedule: a new chunk every ``--every`` (20) frames of an episode and the first ``--n-exec`` (20) of its actions
          executed, |chunk[k] - action[start + k]| (the last chunk of an episode is cut where the episode ends)
each as mean, median and p90 over all frames, and its mean by tick phase (the recorded tick_phase; the ticks an end pad appended
are ``pad``), by episode and by background (meta/episode_sources.json). With ``--robot-base-json`` (the base file the episodes were run
with) the predicted joints also go through the runner's forward kinematics, the knife's frame in the world
(elrobot_onearm.solver_knife_world: Gripper_Base x the mount x KNIFE_IN_LINK, the pinned knife mount) and its edge's lowest point
(T2_KNIFE.lowest_edge_point, as Run.edge_clearance has it), and the report says how high that point is above the board's face (the
episode's own top_z, the median over its steps): per tick, the prediction's against the recorded action's, so a policy that dips under the
board shows as a negative height whatever its joint error is.

Run with the lerobot environment's Python from the repository root (the FK needs the repository on the path):

    CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python scripts/cutting/policy/openloop_elrobot.py \
        --ckpt <train dir>/checkpoints/last/pretrained_model --dataset <ds root>/dice_base --out report.json \
        [--robot-base-json <base file>] [--limit-episodes N]

Writes ``--out`` (the summaries) and ``--out`` with .npz (the per-frame arrays). The functions below, up to ``main``, are plain numpy.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

EVERY, N_EXEC = 20, 20  # the evaluation's schedule: a chunk every 20 ticks, 20 actions executed (train_dice.sh: chunk 40, n_action_steps 20)
PAD = "pad"


# ------------------------------------------------------------ the frames of the dataset

def frame_table(dataset, episode_index):
    """For each frame of the dataset: its episode, its tick in the episode's npz, its phase and its background.

    Args:
        dataset: the dice_<variant> folder (its meta/ holds episode_sources.json and elrobot_joint_state.json).
        episode_index: (n_frames,) the dataset's episode_index of each frame, in dataset order.

    Returns:
        A list of dicts (episode, k, tick, phase, background, npz) and each episode's board top [m] (the median top_z of its steps).
    """
    meta = Path(dataset) / "meta"
    sources = json.loads((meta / "episode_sources.json").read_text())
    skip = int(json.loads((meta / "elrobot_joint_state.json").read_text())["skip_ticks"])
    out, tops, seen, cache = [], {}, {}, {}
    for e in (int(v) for v in episode_index):
        k = seen.get(e, 0)
        seen[e] = k + 1
        src = sources[str(e)]
        if e not in cache:
            with np.load(src["npz"]) as z:
                phases = [str(p) for p in z["tick_phase"]]
                top = z["steps"][:, 7]
                tops[e] = float(np.nanmedian(top)) if np.isfinite(top).any() else float("nan")
            cache[e] = phases
        tick = skip + k
        phases = cache[e]
        out.append({"episode": e, "k": k, "tick": tick, "phase": phases[tick] if tick < len(phases) else PAD,
                    "background": src.get("background"), "npz": src["npz"]})
    return out, tops


# ------------------------------------------------------------ the errors

def schedule_pairs(n_frames, every=EVERY, n_exec=N_EXEC):
    """(start, k) for each executed action of an episode of ``n_frames``: the chunk predicted at ``start`` (a multiple of ``every``) and
    its k-th action, which meets the recorded action of frame start + k; the last chunk stops where the episode does."""
    return [(s, k) for s in range(0, n_frames, every) for k in range(n_exec) if s + k < n_frames]


def l1_stats(values):
    """Mean, median and p90 of all the numbers, and the mean per joint, of (n, joints) absolute errors."""
    v = np.asarray(values, float)
    if not v.size:
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "per_joint_mean": [float(x) for x in v.mean(axis=0)]}


def group_means(values, keys):
    """{key: {n, mean}} for the rows of ``values`` (n, joints) grouped by ``keys`` (one per row)."""
    out = {}
    for key in sorted(set(keys), key=str):
        rows = np.asarray([v for v, k in zip(values, keys) if k == key], float)
        out[str(key)] = {"n": int(len(rows)), "mean": float(rows.mean()), "per_joint_mean": [float(x) for x in rows.mean(axis=0)]}
    return out


def open_loop_errors(chunks, actions, episodes, every=EVERY, n_exec=N_EXEC):
    """The two errors from each frame's predicted chunk.

    Args:
        chunks: (n_frames, chunk, joints) the checkpoint's chunk at each frame.
        actions: (n_frames, joints) the recorded action at each frame.
        episodes: (n_frames,) each frame's episode; the frames of an episode are consecutive and in tick order.

    Returns:
        (first, sched, sched_rows): first (n_frames, joints); sched (m, joints); sched_rows the frame index each sched row is the error AT
        (start + k), so a row can be given the phase, episode and background of that frame.
    """
    chunks, actions, episodes = np.asarray(chunks, float), np.asarray(actions, float), np.asarray(episodes)
    first = np.abs(chunks[:, 0] - actions)
    sched, rows = [], []
    for e in np.unique(episodes):
        idx = np.where(episodes == e)[0]
        for s, k in schedule_pairs(len(idx), every, n_exec):
            sched.append(np.abs(chunks[idx[s], k] - actions[idx[s + k]]))
            rows.append(int(idx[s + k]))
    return first, np.asarray(sched).reshape(-1, actions.shape[1]), np.asarray(rows, int)


# ------------------------------------------------------------ the knife's lowest point

def edge_height_mm(q, base_T, T_G_knife, board_top):
    """How high the knife edge's lowest point is above the board's face [mm] for each row of joints ``q`` (n, 7), through the runner's own
    forward kinematics and knife (elrobot_onearm.solver_knife_world and T2_KNIFE.lowest_edge_point), as Run.edge_clearance does."""
    import elrobot_onearm as EO
    from simfoundry.cutting.cosim import pose_from_axes

    q = np.asarray(q, float)
    board_top = np.broadcast_to(np.asarray(board_top, float), (len(q),))
    heights = np.empty(len(q))
    for i, row in enumerate(q):
        K = EO.solver_knife_world(row, base_T, T_G_knife)
        pose = pose_from_axes(K[:3, 3], K[:3, 0], K[:3, 1], K[:3, 2])
        heights[i] = 1e3 * (float(EO.T2_KNIFE.lowest_edge_point(pose, 100)[2]) - board_top[i])
    return heights


def knife_heights(chunks, actions, base_T, T_G_knife, board_top):
    """(predicted, recorded) knife-edge heights above the board [mm] at each frame: the predicted chunk's first joint targets and the
    recorded action's, both through the runner's forward kinematics. The prediction is the joint command the policy asks for, so it is
    compared with the command the demonstration made (the action), never with the joint state the arm reached."""
    chunks, actions = np.asarray(chunks, float), np.asarray(actions, float)
    return (edge_height_mm(chunks[:, 0, :7], base_T, T_G_knife, board_top), edge_height_mm(actions[:, :7], base_T, T_G_knife, board_top))


def edge_summary(predicted_mm, recorded_mm, frames, tops_known=True):
    """The knife height report: the prediction's against the recorded action's, overall, by phase, episode and background."""
    pred, rec = np.asarray(predicted_mm, float), np.asarray(recorded_mm, float)
    diff = pred - rec
    keys = {name: [f[name] for f in frames] for name in ("phase", "episode", "background")}
    out = {"predicted_min_mm": float(np.nanmin(pred)), "recorded_min_mm": float(np.nanmin(rec)),
           "mean_abs_diff_mm": float(np.nanmean(np.abs(diff))), "ticks_predicted_below_board": int((pred < 0).sum()),
           "ticks_recorded_below_board": int((rec < 0).sum())}
    for name, ks in keys.items():
        out[f"by_{name}"] = {str(k): {"n": int(sum(1 for x in ks if x == k)),
                                      "predicted_min_mm": float(np.nanmin(pred[[i for i, x in enumerate(ks) if x == k]])),
                                      "recorded_min_mm": float(np.nanmin(rec[[i for i, x in enumerate(ks) if x == k]])),
                                      "mean_abs_diff_mm": float(np.nanmean(np.abs(diff[[i for i, x in enumerate(ks) if x == k]])))}
                             for k in sorted(set(ks), key=str)}
    return out


# ------------------------------------------------------------ the run

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", type=Path, required=True, help="the dice_<variant> folder of the LeRobot dataset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--robot-base-json", type=Path, default=None, help="the base file of the episodes' runs: with it, the knife heights")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=EVERY)
    ap.add_argument("--n-exec", type=int, default=N_EXEC)
    ap.add_argument("--limit-episodes", type=int, default=None)
    args = ap.parse_args(argv)
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(args.ckpt)
    cfg.device = args.device
    policy = get_policy_class(cfg.type).from_pretrained(args.ckpt, config=cfg).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.ckpt,
                                         preprocessor_overrides={"device_processor": {"device": args.device}})
    ds = LeRobotDataset(f"local/{args.dataset.name}", root=args.dataset)
    keys = list(policy.config.input_features)
    chunks, actions, states, episodes = [], [], [], []
    for i in range(len(ds)):
        f = ds[i]
        e = int(f["episode_index"])
        if args.limit_episodes is not None and e >= args.limit_episodes:
            break
        obs = {k: f[k] for k in keys}
        obs["task"] = f["task"]
        with torch.inference_mode():
            chunk = post(policy.predict_action_chunk(pre(obs))).reshape(policy.config.chunk_size, -1).float().numpy()
        chunks.append(chunk)
        actions.append(f["action"].numpy())
        states.append(f["observation.state"].numpy())
        episodes.append(e)
    chunks, actions, episodes = np.array(chunks), np.array(actions), np.array(episodes)
    frames, tops = frame_table(args.dataset, episodes)
    first, sched, rows = open_loop_errors(chunks, actions, episodes, args.every, args.n_exec)
    report = {"ckpt": args.ckpt, "dataset": str(args.dataset), "frames": int(len(actions)), "episodes": int(len(np.unique(episodes))),
              "schedule": {"every": args.every, "n_exec": args.n_exec},
              "action_std_per_joint": [float(x) for x in actions.std(axis=0)], "first": l1_stats(first), "sched": l1_stats(sched)}
    for name in ("phase", "episode", "background"):
        report[f"first_by_{name}"] = group_means(first, [f[name] for f in frames])
        report[f"sched_by_{name}"] = group_means(sched, [frames[r][name] for r in rows])
    arrays = {"episode": episodes, "first_l1": first, "sched_l1": sched, "sched_frame": rows}
    if args.robot_base_json is not None:
        import elrobot_onearm as EO

        base = EO.load_base(args.robot_base_json)
        base_T = EO.base_pose(base["pos_m"], base["yaw_rad"])
        T_G_knife = EO.load_knife_mount_pinned()["T"]
        top = np.array([tops[f["episode"]] for f in frames])
        predicted, recorded = knife_heights(chunks, actions, base_T, T_G_knife, top)
        report["knife_edge_above_board"] = edge_summary(predicted, recorded, frames)
        arrays.update(edge_predicted_mm=predicted, edge_recorded_mm=recorded)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(args.out.with_suffix(".npz"), **arrays)
    print(json.dumps({k: report[k] for k in ("frames", "episodes", "first", "sched")} | (
        {"knife_edge_above_board": {k: v for k, v in report["knife_edge_above_board"].items() if not k.startswith("by_")}}
        if "knife_edge_above_board" in report else {}), indent=1))


if __name__ == "__main__":
    main()
