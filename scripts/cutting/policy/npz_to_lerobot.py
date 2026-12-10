# SPDX-License-Identifier: Apache-2.0
"""Episodes of tofu_policy_episodes.py (ep_*.npz + .json) to two local LeRobot datasets.

  <root>/tofu_state  observation.state (9: fingers, hand position and quaternion, base frame) +
                     observation.environment_state (7: the block's centre, yaw, size; privileged), action (9)
  <root>/tofu_image  observation.state (9) + one observation.images.<camera> per camera the episodes hold (the names
                     are the images_<camera> arrays of the episodes; each keeps its own height and width), action (9)

The cameras and the tick rate come from the episodes, not from the options: all episodes of one dataset must hold the
same cameras at the same sizes, and the fps is the policy_hz of their setup.json (or the spacing of their tick times when
there is no setup.json). --cameras picks a subset of the cameras; --fps is accepted only when it equals that rate.

Action at tick i = the end-effector pose commanded at tick i+1 (base frame: position and the first two
rotation columns); the last tick repeats its own command. Only episodes the solver judged a success go in.

--action-height log-support (the support-height target, see simfoundry/cutting/support_height.py): the action's z
becomes u = ln(h + eps), h being the lowest point of the knife edge above the support plane (the block's bottom, the
solver board plane) at the commanded pose. The state stays the hand (9); --state-support append adds the support plane
s as its last entry too. Both are the evaluation client's definitions, so a policy trained here answers in the same
heights. The default (absolute) is unchanged and imports nothing from simfoundry.

Run in the lerobot env:  python npz_to_lerobot.py --src DIR [DIR ...] --root /content/ds
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

IMAGE_PREFIX = "images_"  # an episode's camera arrays are images_<camera>

TASK = "cut the tofu on the board into two pieces"
# The policy sees the hand, not the arm's joints: a task-space state carries over to another arm, and the
# Franka's redundant posture says nothing about the cut. Episode state columns 7.. are these.
STATE = ["finger0", "finger1", "ex", "ey", "ez", "eqx", "eqy", "eqz", "eqw"]
STATE_COLS = slice(7, 16)
ACTION = ["x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21"]
ACTION_LOG = ["u" if name == "z" else name for name in ACTION]
BLOCK = ["cx", "cy", "cz", "yaw", "sx", "sy", "sz"]
# The knife of an episode whose JSON has none is fitted to the folder's first episodes that the setup does not explain.
# 9 is demonstrations' default (support_height_roundtrip.py --fit-episodes); the dataset meta records what was fitted.
FIT_EPISODES = 9


def quat_xyzw_to_matrix(q):
    """(N, 4) xyzw quaternions to (N, 3, 3) rotation matrices (no scipy in the lerobot env)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1)], axis=1)


def _simfoundry():
    """The simfoundry modules log-support uses. Imported here, not at the top, so the default path never needs them."""
    repo = str(Path(__file__).resolve().parents[3])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from simfoundry.cutting import demonstrations, support_height

    return demonstrations, support_height


def camera_names(files):
    """The camera names an episode holds: its images_<camera> arrays, sorted."""
    return sorted(f[len(IMAGE_PREFIX):] for f in files if f.startswith(IMAGE_PREFIX))


def npz_shape(archive, key):
    """The shape of one array of an opened .npz, read from its header (the array is not decompressed)."""
    with archive.zip.open(key + ".npy") as f:
        version = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _fortran, _dtype = reader(f)
    return tuple(int(n) for n in shape)


def episode_images(paths, requested=None):
    """The cameras of a dataset and their sizes, from the episodes.

    Args:
        paths: the episode npz paths of the dataset.
        requested: the camera names --cameras asks for, or None for every camera the episodes hold.

    Returns:
        (names, sizes): the camera names, sorted, and name -> (height, width) of each.

    Raises:
        SystemExit: when the episodes hold different cameras or sizes, or a requested camera is not in them.
    """
    table = []
    for path in paths:
        with np.load(path) as archive:
            names = camera_names(archive.files)
            shapes = {c: npz_shape(archive, IMAGE_PREFIX + c) for c in names}
        table.append((path, names, shapes))
    first_path, names, _ = table[0]
    for path, other, _ in table:
        if other != names:
            raise SystemExit(f"{path.name} holds the cameras {other}, {first_path.name} holds {names}: one dataset takes one "
                             "camera set (no substitution); convert the two sets separately")
    if requested is not None:
        if not requested:
            raise SystemExit("--cameras names no camera: give at least one name, or leave the option out")
        missing = [c for c in requested if c not in names]
        if missing:
            raise SystemExit(f"--cameras asks for {missing}, which the episodes do not hold (they hold {names})")
        names = sorted(set(requested))
    sizes = {}
    for path, _, shapes in table:
        for c in names:
            shape = shapes[c]
            if len(shape) != 4 or shape[3] != 3:
                raise SystemExit(f"{path.name}: images_{c} has shape {shape}, expected (T, H, W, 3)")
            hw = shape[1:3]
            if sizes.setdefault(c, hw) != hw:
                raise SystemExit(f"{path.name}: camera {c} is {hw[0]}x{hw[1]}, the dataset's first episode has "
                                 f"{sizes[c][0]}x{sizes[c][1]}: one dataset takes one size per camera")
    return names, sizes


def episode_policy_hz(path):
    """The tick rate an episode was recorded at, and where it came from: setup.json's policy_hz beside the episode, else
    the spacing of its tick times ``t``."""
    setup = Path(path).parent / "setup.json"
    if setup.exists():
        args = json.loads(setup.read_text()).get("args", {})
        if "policy_hz" in args:
            return float(args["policy_hz"]), "setup.json"
    with np.load(path) as archive:
        t = np.asarray(archive["t"], dtype=float)
    if t.size < 2 or not np.all(np.diff(t) > 0):
        raise SystemExit(f"{Path(path).name}: no policy_hz in setup.json and no increasing tick times to read the rate from")
    return 1.0 / float(np.median(np.diff(t))), "t"


def dataset_robot(paths):
    """The robot the episodes were recorded with: setup.json's ``args.robot`` (the generator writes its options there),
    "franka" when a folder has no such entry (the runs before the ElRobot option). One dataset takes one robot.

    Raises:
        SystemExit: when the episodes were recorded with different robots.
    """
    robots = {}
    for path in paths:
        folder = Path(path).parent
        if folder not in robots:
            setup = folder / "setup.json"
            args = json.loads(setup.read_text()).get("args", {}) if setup.exists() else {}
            robots[folder] = str(args.get("robot", "franka"))
    values = sorted(set(robots.values()))
    if len(values) != 1:
        raise SystemExit(f"the episodes were recorded with different robots {values}: one dataset takes one robot")
    return values[0]


def state_std_report(rows):
    """The per-column standard deviation of the state the dataset holds, for the reader to see columns that do not move.
    Printed only: no value is changed. A column at zero (an ElRobot finger held at its stop) makes the normaliser's divisor
    the epsilon; the training recipe decides what to do about it."""
    if not rows:
        return None
    arr = np.concatenate(rows, axis=0).astype(np.float64)
    return np.std(arr, axis=0).tolist()


def dataset_fps(paths, requested=None):
    """The LeRobot fps of a dataset: the one tick rate all its episodes were recorded at (an integer).

    Raises:
        SystemExit: when the episodes disagree, the rate is not a whole number, or --fps differs from it.
    """
    rates = {}
    for path in paths:
        folder = Path(path).parent
        if folder not in rates:
            rates[folder] = episode_policy_hz(path)
    values = {round(rate, 6) for rate, _ in rates.values()}
    if len(values) != 1:
        raise SystemExit(f"the episodes were recorded at different tick rates {sorted(values)}: one dataset takes one rate")
    rate, source = next(iter(rates.values()))
    if abs(rate - round(rate)) > 1e-3:
        raise SystemExit(f"the tick rate {rate:g} Hz is not a whole number: LeRobot's fps is an integer")
    fps = int(round(rate))
    if requested is not None and requested != fps:
        raise SystemExit(f"--fps {requested} differs from the episodes' tick rate {fps} ({source}); the rate is read from the "
                         "episodes, not chosen")
    return fps, source


def features(kind, img, drop=False, support=False, state_support="none"):
    """The LeRobot features of a dataset. ``img`` is the square size of front and wrist (an int, the old layout) or a dict
    of camera name -> (height, width) for the image kind."""
    if isinstance(img, dict):
        cams = img
    elif img is None:
        cams = {}
    else:
        cams = {"front": (img, img), "wrist": (img, img)}
    st = STATE[2:] if drop else STATE
    ac = ACTION_LOG if support else ACTION
    if drop:
        ac = ac[:8]
    if state_support == "append":  # the support plane is constant in every demonstration, so the default leaves it out
        st = st + ["support"]
    f = {"observation.state": {"dtype": "float32", "shape": (len(st),), "names": st},
         "action": {"dtype": "float32", "shape": (len(ac),), "names": ac}}
    if kind == "state":
        f["observation.environment_state"] = {"dtype": "float32", "shape": (7,), "names": BLOCK}
    else:
        for cam, (h, w) in cams.items():
            f[f"observation.images.{cam}"] = {"dtype": "video", "shape": (h, w, 3),
                                              "names": ["height", "width", "channels"]}
    return f


def log_support_episode(path, eps, fit_episodes, cache):
    """The log-support action z and the support plane for one demonstration. Nothing is written.

    Args:
        path: an ``ep_XXXXX.npz`` of tofu_policy_episodes.py; its folder holds ``setup.json``.
        eps: the epsilon of u = ln(h + eps) [m].
        fit_episodes: how many episodes a folder's fitted knife uses.
        cache: folder -> fit dict, shared by the episodes of one run (demonstrations.choose_knife fills it).

    Returns:
        A dict. ``u`` (T,) float64 is the action's z slot, one tick ahead: u[i] is the height of command i+1, and the
        last tick's is its own command. ``s`` [m] is the support plane (the block's bottom, the solver board plane);
        ``knife_source`` is "episode", "setup" or "fitted"; ``resid_rms_mm`` and ``resid_max_mm`` measure the knife
        against the recorded edge heights; ``h_mm`` holds the min, median and max of h over the ticks; ``ticks`` is T;
        ``path`` is the npz as given; ``fit`` is the folder's fit dict when the knife was fitted, else None.

    Raises:
        SystemExit: if a tick's edge is at or below the support by eps (the episode is named), or the knife has to be
            fitted in an environment without scipy.
    """
    demonstrations, support_height = _simfoundry()
    name = Path(path).name
    demo = demonstrations.load_demo(path)
    try:
        knife, source, fit = demonstrations.choose_knife(demo, fit_episodes, cache)
    except ImportError as err:  # fit_knife_in_eef imports scipy; the setup and the episode's own knife do not need it
        if (err.name or "").split(".")[0] == "scipy":
            raise SystemExit(
                f"{name}: this episode's knife transform has to be fitted (needs scipy): convert in an environment with "
                "scipy, or use demonstrations whose ep_*.json carry knife_in_eef"
            ) from err
        raise
    # The command of the next tick is the pose the hand is asked to reach; the last tick repeats its own.
    commanded = demo["E_cmd"]
    nxt = np.concatenate([commanded[1:], commanded[-1:]], axis=0)
    h = support_height.support_height(nxt, knife, demo["s"])
    if np.any(h + eps <= 0.0):
        raise SystemExit(f"{name}: {int(np.count_nonzero(h + eps <= 0.0))} tick(s) have h + eps <= 0 "
                         f"(smallest h {float(h.min()):.6f} m, eps {eps:g} m): the knife edge is at or below the block "
                         "top by eps there, so no log height exists")
    u = support_height.log_height(h, eps)
    resid = demonstrations.edge_residual_mm(demo, knife)
    return {
        "path": str(path),
        "name": name,
        "u": u,
        "s": float(demo["s"]),
        "knife_source": source,
        "resid_rms_mm": float(np.sqrt(np.mean(resid**2))),
        "resid_max_mm": float(np.max(np.abs(resid))),
        "h_mm": {"min": 1e3 * float(h.min()), "median": 1e3 * float(np.median(h)), "max": 1e3 * float(h.max())},
        "ticks": int(len(u)),
        "fit": fit,
    }


def support_meta(results, cache, eps, state_support, state_dim, drop_near_constant):
    """The meta file of a log-support dataset: what the targets were, which state layout the policy is served, and which
    knife and fit each episode used.

    ``state_dim`` is the length of the state the policy takes, which the evaluation client checks what it sends against.
    ``drop_near_constant`` says whether the two finger entries were left out of that state.
    """
    _, support_height = _simfoundry()
    return {
        "eps_m": float(eps),
        "action_height": "log-support",
        "state_support": state_support,
        "state_dim": int(state_dim),
        "drop_near_constant": bool(drop_near_constant),
        "edge_samples": int(support_height.EDGE_SAMPLES),
        "episodes": [{"npz": r["path"], "knife_source": r["knife_source"], "resid_rms_mm": r["resid_rms_mm"],
                      "resid_max_mm": r["resid_max_mm"], "s_m": r["s"], "h_mm": r["h_mm"], "ticks": r["ticks"]}
                     for r in results],
        "fits": [{"folder": str(folder), "episodes": fit["episodes"], "fit_rms_mm": fit["fit_rms_mm"]}
                 for folder, fit in cache.items()],
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, nargs="*", default=[])
    ap.add_argument("--list", type=Path, default=None, help="accepted.txt from select_demos.py: npz paths, one per line")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=None,
                    help="optional: must equal the episodes' tick rate (setup.json policy_hz); the rate is never chosen here")
    ap.add_argument("--cameras", type=lambda text: [c for c in text.split(",") if c], default=None,
                    help="image kind: the cameras to keep, comma separated (default: every camera the episodes hold)")
    ap.add_argument("--kinds", nargs="+", default=["state", "image"])
    ap.add_argument("--all", action="store_true", help="keep failed episodes too")
    ap.add_argument("--vcodec", default=None, help="e.g. h264 (fast to encode); default: LeRobot's AV1")
    ap.add_argument("--action", choices=["absolute", "delta"], default="absolute",
                    help="delta: change from the hand's pose now to the next command (position in the base frame, "
                         "turn in the hand's frame), so the few millimetres that decide the cut are not a sliver of "
                         "a range spanning the whole reach")
    ap.add_argument("--action-height", choices=["absolute", "log-support"], default="absolute",
                    help="log-support: the action's z is u = ln(h + eps) with h the knife edge's lowest point above the "
                         "support plane (the block's bottom, the solver board plane); the state stays the hand (the "
                         "evaluation client's definition: policy_server takes the last n state entries, so n = 9 reads "
                         "the hand)")
    ap.add_argument("--state-support", choices=["none", "append"], default=None,
                    help="log-support: none (the default) keeps the state to the hand; append adds the support plane "
                         "s as its last entry (n = 10), the layout of the first log-support datasets. s is the same "
                         "number in every demonstration, so its std is 0 and the normalizer divides by 1e-8. With "
                         "absolute, only none (or no option) is accepted.")
    ap.add_argument("--eps-mm", type=float, default=1.0,
                    help="eps of the log height [mm]; log-support needs it to equal simfoundry's EPS_M (ignored otherwise)")
    ap.add_argument("--video-mb", type=int, default=2, help="video file size limit [MB]")
    ap.add_argument("--drop-near-constant", action="store_true",
                    help="leave out the near-constant columns (action r21: std 0.0019; state fingers: std 0.0008), which "
                         "a normalised L1 loss would otherwise weigh up; the executor refills r21 as 0 before Gram-Schmidt. "
                         "A log-support dataset records it as drop_near_constant in its meta.")
    ap.add_argument("--skip-ticks", type=int, default=0,
                    help="drop each episode's first ticks (image kind: DLSS ghosts of the last block after a reset)")
    return ap.parse_args(argv)


def check_args(args):
    """Refuses the options that cannot make a log-support dataset; simfoundry is imported only for log-support.

    Raises:
        SystemExit: on delta with log-support, an eps that differs from the evaluation client's EPS_M, or state_support
            append without log-support.
    """
    if args.action_height != "log-support":
        if args.state_support == "append":
            raise SystemExit("--state-support append needs --action-height log-support: the absolute dataset has no "
                             "support plane to append")
        return
    if args.action == "delta":
        raise SystemExit("--action-height log-support cannot be combined with --action delta: the delta's z is a change "
                         "in height, not a log height")
    _, support_height = _simfoundry()
    if abs(args.eps_mm - 1e3 * support_height.EPS_M) > 1e-9:
        raise SystemExit(f"--eps-mm {args.eps_mm:g} differs from simfoundry.cutting.support_height.EPS_M "
                         f"({1e3 * support_height.EPS_M:g} mm): the evaluation client uses EPS_M, so a policy trained "
                         "with another eps would answer with the wrong heights. To change eps, change EPS_M in a "
                         "separate decision.")


def main(argv=None):
    args = parse_args(argv)
    check_args(args)
    support = args.action_height == "log-support"
    state_support = args.state_support or "none"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    eps = []
    if args.list is not None:
        for line in args.list.read_text().split():
            j = Path(line).with_suffix(".json")
            eps.append((Path(line), json.loads(j.read_text())))
    for d in args.src:
        for j in sorted(d.glob("ep_*.json")):
            info = json.loads(j.read_text())
            if info["outcome"].get("rule_self_eye", {}).get("ok") is False and not j.with_suffix(".npz").is_file():
                continue  # an ElRobot episode refused before its first recorded step (elrobot_self_eye): nothing to convert
            if args.all or info["outcome"]["success"]:
                eps.append((j.with_suffix(".npz"), info))
    if not eps:
        raise SystemExit("no episodes: give --src folders with successful episodes, or --list, or --all")
    fps, fps_source = dataset_fps([p for p, _ in eps], args.fps)
    robot = dataset_robot([p for p, _ in eps])
    cams, sizes = episode_images([p for p, _ in eps], args.cameras) if "image" in args.kinds else (None, None)
    print(f"{len(eps)} episodes at {fps} fps (from {fps_source})" + (f", cameras {cams}" if cams else ""))
    cache = {}
    results = []
    if support:
        _, support_height = _simfoundry()
        eps_m = 1e-3 * args.eps_mm
        # All episodes are converted before any dataset is written, so a bad episode stops the run with nothing half-made.
        results = [log_support_episode(path, eps_m, FIT_EPISODES, cache) for path, _ in eps]
    for kind in args.kinds:
        root = args.root / f"tofu_{kind}"
        if root.exists():
            shutil.rmtree(root)
        enc = {}
        if args.vcodec:
            from lerobot.configs.video import RGBEncoderConfig

            enc["rgb_encoder"] = RGBEncoderConfig(vcodec=args.vcodec, pix_fmt="yuv420p", preset="veryfast", crf=20)
        # Small video files: v3 appends each episode to the current chunk file, which costs more as it grows.
        feats = features(kind, sizes, args.drop_near_constant, support, state_support)
        state_dim = feats["observation.state"]["shape"][0]
        state_rows = []
        ds = LeRobotDataset.create(repo_id=f"local/tofu_{kind}", fps=fps, root=root, robot_type=robot,
                                   features=feats, use_videos=kind == "image",
                                   image_writer_threads=8,
                                   video_files_size_in_mb=args.video_mb, **enc)
        for k, (path, info) in enumerate(eps):
            z = np.load(path)
            image_keys = tuple(IMAGE_PREFIX + c for c in cams) if kind == "image" else ()
            e = {k2: z[k2] for k2 in ("cmd", "state", "block") + image_keys}
            cmd = e["cmd"]  # (an NpzFile decompresses an array on every access: read each once)
            act = np.concatenate([cmd[1:], cmd[-1:]], axis=0).astype(np.float32)
            if args.action == "delta":
                st = e["state"]
                Rh = quat_xyzw_to_matrix(st[:, 12:16])
                b1, b2 = act[:, 3:6], act[:, 6:9]
                Rc = np.stack([b1, b2, np.cross(b1, b2)], axis=2)
                dR = np.einsum("nji,njk->nik", Rh, Rc)  # R_hand^T R_cmd
                act = np.concatenate([act[:, :3] - st[:, 9:12], dR[:, :, 0], dR[:, :, 1]], axis=1).astype(np.float32)
            if support:
                act[:, 2] = results[k]["u"].astype(np.float32)
            for i in range(args.skip_ticks if kind == "image" else 0, len(cmd)):
                st_i = e["state"][i, STATE_COLS].astype(np.float32)
                a_i = act[i]
                if args.drop_near_constant:
                    st_i, a_i = st_i[2:], a_i[:8]
                if support and state_support == "append":
                    st_i = support_height.state_with_support(st_i, results[k]["s"])
                fr = {"observation.state": st_i, "action": a_i, "task": TASK}
                state_rows.append(st_i[None, :])
                if kind == "state":
                    fr["observation.environment_state"] = e["block"].astype(np.float32)
                else:
                    for cam in cams:
                        fr[f"observation.images.{cam}"] = e[IMAGE_PREFIX + cam][i]
                ds.add_frame(fr)
            ds.save_episode()
        if hasattr(ds, "finalize"):
            ds.finalize()
        if support:
            (root / "meta").mkdir(parents=True, exist_ok=True)
            meta = support_meta(results, cache, eps_m, state_support, state_dim, args.drop_near_constant)
            (root / "meta" / "support_height.json").write_text(json.dumps(meta, indent=2) + "\n")
        std = state_std_report(state_rows)
        if std is not None:
            print("state std per column:", [round(v, 6) for v in std], flush=True)
        print(kind, root, ds.meta.total_episodes, ds.meta.total_frames, "robot", robot)


if __name__ == "__main__":
    main()
