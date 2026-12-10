# SPDX-License-Identifier: Apache-2.0
"""Dicing demonstrations (tofu_policy_episodes.py --mode dice: ep_*.npz + .json) to a local LeRobot image dataset.

Every variant reads the same episode files, so a new policy input needs no new demonstrations. The cameras are the
images_<camera> arrays of the episodes (one size per camera; the top camera keeps its own shape), and the tick rate is
the episodes' policy_hz, not an option (see npz_to_lerobot.py for the rules; --fps is accepted only when it equals it).
  base  observation.state (9: fingers, hand position and quaternion, base frame) + one image per camera (front, wrist)
  A     the state plus the finished-cut count (the coupling's cuts begun less the one under way, per tick)
  C     variant A plus observation.environment_state (7: the block's centre, yaw and size, the evaluator's `blk_now`, constant
        within an episode; privileged: a perception module would have to supply it)
  B     the state now, 0.5 s and 1 s ago (27) + images front / wrist / wrist_past (the wrist frame 1 s ago): ACT in
        LeRobot takes one observation step, so the history goes in as inputs (policy_server.py --dice-variant B
        rebuilds the same from what it is sent)
Action at tick i = the end-effector pose commanded at tick i+1 (position and the first two rotation columns).
ElRobot episodes (setup.json args.robot "elrobot"): the state is the seven arm joints, with the two fingers first when either moves
(their peak-to-peak over the ticks written, FINGER_PTP_M; the jaws are held still, and a column of sensor noise would be scaled to
unit variance), and the action at tick i is joint_cmd of tick i+1, the joints commanded then; the last tick has no action and is left
out. meta/elrobot_joint_state.json records the state's columns; tofu_policy_episodes.py --joint-state-meta reads it. A, B and C
take the same state in the same ways.

The end of an ElRobot episode is stated, never defaulted: ``--pad-end-s E`` or ``--no-pad-end``, exactly one of them.
  --no-pad-end   the dataset as above: ticks from --skip-ticks to the one before the last, whose action does not exist.
  --pad-end-s E  every episode is made T = round(E x fps) ticks long (fps is 10), and E is a number somebody worked out (the selection's
                 max_episode_s plus 5 s, EVAL_RULE r8): it is not read from the selection here. With N the episode's ticks in the npz,
                 tick i of the padded episode holds the images, the state and the cut count of tick min(i, N-1), and its action is
                 joint_cmd[min(i+1, N-1)]: the same action as above for i < N-1, and joint_cmd[-1] for the original last tick, which has no
                 next command, and for the T - N appended ticks. So every tick from --skip-ticks to T-1 is written (T - skip frames: the
                 last tick is NOT left out, it takes joint_cmd[-1]) and the appended ones hold the arm where it stopped. An episode with
                 N > T is refused, by name and length, before anything is written. meta/end_pad.json records E, the ticks appended to each
                 episode and their share of the frames. (A finger's peak to peak is read over the ticks written, the last one included.)
The Franka's episodes take neither option, and their dataset is the same bytes as before.
The selections: ``--selection`` once per background (demo_selection.py writes one for each). The list is the union of their train sets, each
episode with the sha256 its selection recorded; every selection final or final_short; two selections of one background, or with a seed in
common, are refused. ``--smoke`` (a short training that is not the real one) also reads provisional selections and takes any subset of their
train rows; the check of --root is on its LAST path name only (s1/ds_smoke -> ds_smoke must contain 'smoke': the dice_<variant> folder made
under it is not looked at), and the dataset says what it is in meta/smoke.json, which train_dice.sh refuses without ALLOW_SMOKE=1.
``--holdout`` (C2 / C3 open loop): the list is exactly the final selections' holdout rows (a train episode refused), --root's last name
contains 'holdout', and meta/holdout.json marks the dataset, which train_dice.sh refuses. With an end pad, a holdout episode longer than E
is left out, not refused and not replaced (TRAIN_MAIN_PLAN_r1 decision 3): holdout.json lists its seed and length, and the output's last
line gives their number. ``--e-file e.json`` is --pad-end-s taken from
eval_episode_s.py's file, its sha256 written into meta/end_pad.json, so the dataset and the evaluation read E from one place.
meta/episode_sources.json (ElRobot): for each dataset episode_index, the npz and its sha256, the seed, the background of its run's
setup.json, and its role in the selection.
Run in the lerobot env:  python dice_to_lerobot.py --list accepted.txt --root /content/ds_dice --variant A
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

import npz_to_lerobot as C  # the episode checks (cameras, sizes, tick rate) are the converter's own

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import elrobot_joint_policy as JP  # noqa: E402 - the ElRobot's state columns and meta (pure numpy)

TASK = "dice the tofu on the board into a grid of cubes"  # policy_server.py DICE_TASK
STATE = ["finger0", "finger1", "ex", "ey", "ez", "eqx", "eqy", "eqz", "eqw"]
STATE_COLS = slice(7, 16)
ACTION = ["x", "y", "z", "r00", "r10", "r20", "r01", "r11", "r21"]
LAGS = (0, 5, 10)  # ticks at 10 Hz: now, 0.5 s and 1 s ago (variant B)
BLOCK = ["bx", "by", "bz", "byaw", "bsx", "bsy", "bsz"]
FINGER_PTP_M = 1e-4  # [hand] ElRobot: both fingers moving less than this over every tick written are left out of the state
ELROBOT_ACTION = [f"q{i}_cmd" for i in range(JP.N_JOINTS)]
META_NAME = "elrobot_joint_state.json"
END_PAD_NAME = "end_pad.json"
SOURCES_NAME = "episode_sources.json"
SMOKE_NAME = "smoke.json"
HOLDOUT_NAME = "holdout.json"
E_SCHEMA = "eval_episode_s/v1"  # eval_episode_s.py's e.json


def elrobot_state_names(keep_fingers):
    return (["finger0", "finger1"] if keep_fingers else []) + [f"q{i}" for i in range(JP.N_JOINTS)]


def elrobot_finger_ptp(paths, skip, last_tick=False):
    """Each finger's peak-to-peak [m] over the ticks the dataset takes (from ``skip`` to the one before the last, or to the last one
    when ``last_tick``: an end-padded dataset writes it), every episode.

    Raises:
        SystemExit: when an episode has no joint_cmd (recorded before the ElRobot's ticks kept it) or no tick to take.
    """
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for path in paths:
        with np.load(path) as z:
            if "joint_cmd" not in z.files:
                raise SystemExit(f"{path}: no joint_cmd (the ElRobot's joint command at each tick): record the episode again")
            fingers = z["state"][skip:None if last_tick else -1, list(JP.FINGERS)].astype(np.float64)
        if not len(fingers):
            raise SystemExit(f"{path}: no tick between --skip-ticks {skip} and the last, which has no action")
        low, high = np.minimum(low, fingers.min(axis=0)), np.maximum(high, fingers.max(axis=0))
    return [float(v) for v in high - low]


def check_knife(paths, knife):
    """Every episode's run folder (setup.json) was run with ``knife``; an old setup.json without a knife record is the v4 knife.

    Raises:
        SystemExit: without --knife, with a key that is not a knife, or with an episode of another knife.
    """
    import elrobot_knife_keys as EK  # the names only: this runs in the LeRobot environment, which has no simulator side

    if knife is None:
        raise SystemExit(f"refused: ElRobot episodes are converted only with --knife KEY (no default; one of {', '.join(EK.KEYS)})")
    if knife not in EK.KEYS:
        raise SystemExit(f"refused: --knife {knife!r} is not a knife (choices: {', '.join(EK.KEYS)})")
    floors, skies = {}, {}
    for path in paths:
        setup = Path(path).parent / "setup.json"
        doc = json.loads(setup.read_text()) if setup.is_file() else {}
        key = EK.key_of(doc)
        if key != knife:
            raise SystemExit(f"refused: {path}: its run's knife is {key!r}, not --knife {knife!r}: episodes of two knives are never in one dataset")
        rec = doc.get("floor_plane_visible")  # 2026-12-03 on: whether the cameras saw the floor plane; one value for a dataset
        floors.setdefault(rec.get("value") if isinstance(rec, dict) else "unrecorded", path)
        sky = doc.get("skybox")  # the sky the cameras saw: mode, and a neutral one by its picture's sha256
        skies.setdefault("unrecorded" if not isinstance(sky, dict) else f"{sky.get('mode')}:{(sky.get('neutral') or {}).get('sha256', '')[:12]}", path)
    if len(floors) > 1:
        raise SystemExit("refused: runs whose floor plane was drawn differently are never in one dataset: "
                         + "; ".join(f"{v} ({p})" for v, p in floors.items()))
    if len(skies) > 1:
        raise SystemExit("refused: runs whose sky was different are never in one dataset: " + "; ".join(f"{v} ({p})" for v, p in skies.items()))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pad_ticks(n_ticks, target_ticks):
    """The ticks to append to an episode of ``n_ticks`` to make it ``target_ticks`` long: round(E x fps) less the episode's own ticks.

    Raises:
        ValueError: when the episode is longer than the target (it would have to be cut).
    """
    if n_ticks > target_ticks:
        raise ValueError(f"{n_ticks} ticks are longer than the {target_ticks} the end pad makes")
    return target_ticks - n_ticks


def selection_records(selection_paths, selection_docs):
    """Each selection file's {path, sha256, background_index, status}, in the order given: the dataset's record of what it was picked in."""
    return [{"path": str(Path(p).resolve()), "sha256": sha256_file(p), "background_index": doc.get("background_index"), "status": doc["status"]}
            for p, doc in zip(selection_paths, selection_docs)]


def episode_sources(paths, selection_docs):
    """{episode_index: {npz, npz_sha256, seed, background, role}} for the dataset's episodes, in the order they are written. The
    background is the one in each episode's own run folder's setup.json (a dataset may mix runs); the seed is the episode json's; the
    role is the one in the selection of its background (train: the list is the train set), None without a selection."""
    roles = {}
    for doc in selection_docs or []:
        roles.update({str(Path(r["npz"]).resolve()): r["role"] for r in doc["rows"] if r.get("npz")})
    out = {}
    for k, path in enumerate(paths):
        path = Path(path)
        info = path.with_suffix(".json")
        setup = path.parent / "setup.json"
        seed = json.loads(info.read_text()).get("seed") if info.is_file() else None
        background = (json.loads(setup.read_text()).get("args") or {}).get("background") if setup.is_file() else None
        out[str(k)] = {"npz": str(path), "npz_sha256": sha256_file(path), "seed": seed, "background": background,
                       "role": roles.get(str(path.resolve()))}
    return out


def features(variant, sizes, state=STATE, action=ACTION):
    """The features of a variant. ``sizes`` maps each camera of the episodes to its (height, width); ``state`` and ``action`` are
    the robot's names (the Franka's by default)."""
    names = list(state)
    if variant in ("A", "C"):
        names = names + ["cuts_done"]
    elif variant == "B":
        names = [f"{n}_t-{lag}" for lag in LAGS for n in state]
    f = {"observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
         "action": {"dtype": "float32", "shape": (len(action),), "names": list(action)}}
    if variant == "C":
        f["observation.environment_state"] = {"dtype": "float32", "shape": (len(BLOCK),), "names": BLOCK}
    for cam, (h, w) in sizes.items():
        f[f"observation.images.{cam}"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    if variant == "B":  # the wrist frame one second ago: the wrist camera's size
        h, w = sizes["wrist"]
        f["observation.images.wrist_past"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True, help="accepted npz paths, one per line (dice_select.py)")
    ap.add_argument("--selection", type=Path, action="append", default=None,
                    help="ElRobot episodes: a selection_*.json the list came from (demo_selection.py), once for each background. Required "
                         "for them: the list must be the union of their train sets, with the sha256 they recorded, every selection final or "
                         "final_short, of different backgrounds and of seeds that do not overlap; a holdout episode is refused")
    ap.add_argument("--smoke", action="store_true",
                    help="ElRobot, a short training that is never the real one: provisional selections are read too, and --list need only be "
                         "a subset of their train rows (each with its recorded sha256). --root's last name must contain 'smoke'; the dataset "
                         "gets meta/smoke.json, which train_dice.sh refuses unless ALLOW_SMOKE=1")
    ap.add_argument("--holdout", action="store_true",
                    help="ElRobot: the holdout dataset (C2 / C3 open loop): --list must be exactly the union of the final selections' holdout "
                         "rows (each with its recorded sha256), a train episode is refused; --root's last name must contain 'holdout'; the "
                         "dataset gets meta/holdout.json, which train_dice.sh refuses (no exception). Not with --smoke")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--variant", choices=["base", "A", "B", "C"], default="base")
    ap.add_argument("--fps", type=int, default=None,
                    help="optional: must equal the episodes' tick rate (setup.json policy_hz); the rate is never chosen here")
    ap.add_argument("--cameras", type=lambda text: [c for c in text.split(",") if c], default=None,
                    help="the cameras to keep, comma separated (default: every camera the episodes hold; B needs wrist)")
    ap.add_argument("--vcodec", default="h264")
    ap.add_argument("--video-mb", type=int, default=2)
    ap.add_argument("--skip-ticks", type=int, default=5, help="each episode's first ticks (DLSS ghosts after a reset)")
    ap.add_argument("--knife", default=None,
                    help="ElRobot episodes: the knife they were run with (elrobot_knife key); every episode's run (setup.json) must have "
                         "it, an old run without a knife record being v4_handmade. No default")
    ap.add_argument("--pad-end-s", type=float, default=None,
                    help="ElRobot: make every episode round(E x fps) ticks long by repeating its last images and state, with the last "
                         "command as the action (E in seconds, worked out by hand: the selection's max_episode_s + 5 s); an episode "
                         "longer than that is refused. One of --pad-end-s and --no-pad-end is required")
    ap.add_argument("--no-pad-end", action="store_true", help="ElRobot: do not pad the episodes' ends (see --pad-end-s)")
    ap.add_argument("--e-file", type=Path, default=None,
                    help="ElRobot: --pad-end-s read from eval_episode_s.py's e.json (its E_s), the file's sha256 recorded in meta/end_pad.json; "
                         "in place of --pad-end-s, so the dataset and the evaluation take E from one file")
    args = ap.parse_args(argv)
    e_file = None
    if args.e_file is not None:
        if args.pad_end_s is not None or args.no_pad_end:
            raise SystemExit("refused: --e-file is E for the end pad: not with --pad-end-s or --no-pad-end")
        try:
            e_doc = json.loads(args.e_file.read_text())
            if e_doc.get("schema") != E_SCHEMA:
                raise ValueError(f"schema {e_doc.get('schema')!r}, not {E_SCHEMA}")
            args.pad_end_s = float(e_doc["E_s"])
        except (OSError, ValueError, KeyError, TypeError) as err:
            raise SystemExit(f"refused: {args.e_file}: not an e.json of eval_episode_s.py ({err})") from None
        e_file = {"path": str(args.e_file.resolve()), "sha256": sha256_file(args.e_file), "E_s": args.pad_end_s}
        e_selections = {x.get("sha256") for x in e_doc.get("selections") or []}
        e_knife = (e_doc.get("common") or {}).get("knife")
    paths = [Path(p) for p in args.list.read_text().split()]
    if not paths:
        raise SystemExit("--list names no episodes")
    robot = C.dataset_robot(paths)
    if robot == "elrobot":  # before anything is built: the list is the pick's train set, or nothing
        if not args.selection:
            raise SystemExit("refused: ElRobot episodes need --selection (the selection_*.json they were picked in): the training set is "
                             "the pick's train episodes, never a list somebody made")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import demo_selection as DS  # noqa: E402 - pure: the list against the selection

        if args.holdout and args.smoke:
            raise SystemExit("refused: --holdout and --smoke together: a holdout dataset is made of final selections' holdout rows only")
        selection_docs = DS.check_list_against_selections(args.selection, paths, smoke=args.smoke,
                                                          role="holdout" if args.holdout else "train")
        check_knife(paths, args.knife)
        if e_file is not None:  # the e.json of these selections and this knife, or a dataset padded to another set's E
            given = {sha256_file(p) for p in args.selection}
            if e_selections != given:
                raise SystemExit(f"refused: {args.e_file} was worked out from other selections ({len(e_selections)} sha256, "
                                 f"{len(e_selections & given)} of them --selection's): the end pad is the E of the selections it pads")
            if e_knife != args.knife:
                raise SystemExit(f"refused: {args.e_file} is of the knife {e_knife!r}, not --knife {args.knife!r}")
        if (args.pad_end_s is None) == (not args.no_pad_end):
            raise SystemExit("refused: ElRobot episodes need exactly one of --pad-end-s E (seconds) and --no-pad-end: the end of an episode is "
                             "never padded, or left alone, by a default")
        if args.smoke and "smoke" not in args.root.name:
            raise SystemExit(f"refused: --smoke needs --root's last name to contain 'smoke' ('{args.root.name}'): a smoke dataset is never put "
                             f"where a real one goes")
        if args.holdout and "holdout" not in args.root.name:
            raise SystemExit(f"refused: --holdout needs --root's last name to contain 'holdout' ('{args.root.name}'): a holdout dataset is never "
                             f"put where a training one goes")
        if args.pad_end_s is not None and not (math.isfinite(args.pad_end_s) and args.pad_end_s > 0):
            raise SystemExit(f"refused: --pad-end-s takes a positive number of seconds, not {args.pad_end_s}")
    else:
        selection_docs = None
        if args.selection is not None or args.smoke or args.holdout:
            raise SystemExit(f"refused: {'--selection' if args.selection is not None else '--smoke' if args.smoke else '--holdout'} is the "
                             f"ElRobot's (demo_selection.py)")
        if args.e_file is not None:
            raise SystemExit("refused: --e-file is the ElRobot's")
        if args.pad_end_s is not None or args.no_pad_end:
            raise SystemExit("refused: --pad-end-s and --no-pad-end are the ElRobot's (the Franka's dataset has no end pad)")
        if args.knife is not None:
            raise SystemExit("refused: --knife is the ElRobot's")
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    fps, fps_source = C.dataset_fps(paths, args.fps)
    names, sizes = C.episode_images(paths, args.cameras)
    if args.variant == "B" and "wrist" not in names:
        raise SystemExit("variant B takes the wrist camera's history: the episodes must hold the wrist camera (and --cameras keep it)")
    print(f"{len(paths)} episodes at {fps} fps (from {fps_source}), cameras {names}", flush=True)
    elrobot = robot == "elrobot"
    state_names, action_names, state_cols = STATE, ACTION, STATE_COLS
    pad_n = {}  # ElRobot: the ticks appended to each episode (index in the dataset -> n); empty without --pad-end-s
    dropped = []  # --holdout: the holdout episodes longer than E, left out (TRAIN_MAIN_PLAN_r1 decision 3), {seed, length_s, ticks, npz}
    if elrobot and args.pad_end_s is not None:
        target = round(args.pad_end_s * fps)
        long_ones = []
        for k, path in enumerate(paths):
            with np.load(path) as z:
                n_ticks = len(z["cmd"])
            try:
                pad_n[k] = pad_ticks(n_ticks, target)
            except ValueError:
                long_ones.append(f"{path}: {n_ticks} ticks = {n_ticks / fps:g} s")
                if args.holdout:  # decision 3: a holdout longer than E is left out and recorded, never replaced by another episode
                    info = Path(path).with_suffix(".json")
                    setup = Path(path).parent / "setup.json"
                    dropped.append({"seed": json.loads(info.read_text()).get("seed") if info.is_file() else None,
                                    "background": (json.loads(setup.read_text()).get("args") or {}).get("background") if setup.is_file() else None,
                                    "length_s": n_ticks / fps, "ticks": n_ticks, "npz": str(path)})
        if dropped:
            keep_k = [k for k in range(len(paths)) if k in pad_n]
            paths = [paths[k] for k in keep_k]
            pad_n = {i: pad_n[k] for i, k in enumerate(keep_k)}
            long_ones = []
            if not paths:
                raise SystemExit(f"refused: every holdout episode ({len(dropped)}) is longer than E {args.pad_end_s:g} s: no dataset to write")
        if long_ones:
            raise SystemExit(f"refused: {len(long_ones)} episode(s) are longer than --pad-end-s {args.pad_end_s:g} = {target} ticks, "
                             f"nothing is cut or written: " + "; ".join(long_ones))
        if target <= args.skip_ticks:
            raise SystemExit(f"refused: --pad-end-s {args.pad_end_s:g} makes {target} ticks, no more than --skip-ticks {args.skip_ticks}")
    if elrobot:
        ptp = elrobot_finger_ptp(paths, args.skip_ticks, last_tick=args.pad_end_s is not None)
        keep = any(v >= FINGER_PTP_M for v in ptp)
        state_names, action_names, state_cols = elrobot_state_names(keep), ELROBOT_ACTION, JP.state_columns(keep)
        print(f"elrobot: fingers peak to peak {ptp[0]:.3g} and {ptp[1]:.3g} m (limit {FINGER_PTP_M:g} m): "
              f"{'kept in' if keep else 'left out of'} the state; state {state_names}; "
              + (f"each episode is padded to {round(args.pad_end_s * fps)} ticks" if args.pad_end_s is not None
                 else "the last tick of each episode is left out"), flush=True)
    root = args.root / f"dice_{args.variant}"
    if root.exists():
        shutil.rmtree(root)
    enc = {"rgb_encoder": RGBEncoderConfig(vcodec=args.vcodec, pix_fmt="yuv420p", preset="veryfast", crf=20)}
    state_rows = []
    ds = LeRobotDataset.create(repo_id=f"local/dice_{args.variant}", fps=fps, root=root, robot_type=robot,
                               features=features(args.variant, {c: sizes[c] for c in names}, state_names, action_names),
                               use_videos=True,
                               image_writer_threads=8, video_files_size_in_mb=args.video_mb, **enc)
    written = []  # the frames each episode wrote
    for k, path in enumerate(paths):
        z = np.load(path)
        st, cmd = z["state"][:, state_cols].astype(np.float32), z["cmd"]  # read each array once
        frames = {c: z[C.IMAGE_PREFIX + c] for c in names}
        cuts = z["tick_cuts_done"].astype(np.float32)
        if elrobot and args.pad_end_s is not None:  # the last tick takes the last command, the appended ticks repeat it (module text)
            jc = z["joint_cmd"].astype(np.float32)
            n_src = len(cmd)
            n_ticks = n_src + pad_n[k]
            act = np.concatenate([jc[1:], np.repeat(jc[-1:], pad_n[k] + 1, axis=0)], axis=0)
            src = lambda i, n_src=n_src: min(i, n_src - 1)  # noqa: E731 - an appended tick is the last real one
        elif elrobot:  # the joints commanded at the next tick; the last tick has none and is not written
            act, n_ticks = z["joint_cmd"][1:].astype(np.float32), len(cmd) - 1
            src = lambda i: i  # noqa: E731
        else:
            act, n_ticks = np.concatenate([cmd[1:], cmd[-1:]], axis=0).astype(np.float32), len(cmd)
            src = lambda i: i  # noqa: E731
        for i in range(args.skip_ticks, n_ticks):
            if args.variant in ("A", "C"):
                s_i = np.append(st[src(i)], cuts[src(i)]).astype(np.float32)
            elif args.variant == "B":
                s_i = np.concatenate([st[src(max(args.skip_ticks, i - lag))] for lag in LAGS]).astype(np.float32)
            else:
                s_i = st[src(i)]
            fr = {"observation.state": s_i, "action": act[i], "task": TASK}
            for c in names:
                fr[f"observation.images.{c}"] = frames[c][src(i)]
            if args.variant == "B":
                fr["observation.images.wrist_past"] = frames["wrist"][src(max(args.skip_ticks, i - LAGS[-1]))]
            if args.variant == "C":
                fr["observation.environment_state"] = z["block"].astype(np.float32)
            state_rows.append(s_i[None, :])
            ds.add_frame(fr)
        written.append(n_ticks - args.skip_ticks)
        ds.save_episode()
    if hasattr(ds, "finalize"):
        ds.finalize()
    if elrobot:
        meta = {"schema": JP.SCHEMA, "keep_fingers": keep, "state_columns": state_cols, "finger_ptp_m": ptp,
                "ptp_limit_m": FINGER_PTP_M, "state_names": state_names, "action_names": action_names,
                "action": "joint_cmd of the next tick; each episode's last tick is left out", "variant": args.variant,
                "episodes": len(paths), "skip_ticks": args.skip_ticks}
        (root / "meta").mkdir(parents=True, exist_ok=True)
        (root / "meta" / META_NAME).write_text(json.dumps(meta, indent=1) + "\n")
        print("joint state meta:", root / "meta" / META_NAME, flush=True)
        pad_total = sum(pad_n.values())
        end_pad = {"knife": args.knife, "E_s": args.pad_end_s,
                   "source": "--e-file" if e_file else "--pad-end-s" if args.pad_end_s is not None else "--no-pad-end",
                   "fps": fps, "pad_ticks": {str(k): pad_n.get(k, 0) for k in range(len(paths))},
                   "pad_frames_total": pad_total, "pad_share": pad_total / sum(written)}
        if args.pad_end_s is not None:
            end_pad["target_ticks"] = round(args.pad_end_s * fps)
        if e_file:
            end_pad["e_file"] = e_file
        records = selection_records(args.selection, selection_docs)
        end_pad["selection_sha256"] = [{k: r[k] for k in ("path", "sha256", "background_index")} for r in records]
        (root / "meta" / END_PAD_NAME).write_text(json.dumps(end_pad, indent=1) + "\n")
        (root / "meta" / SOURCES_NAME).write_text(json.dumps(episode_sources(paths, selection_docs), indent=1) + "\n")
        if args.smoke:  # the dataset says what it is: train_dice.sh reads this file, not the folder's name
            (root / "meta" / SMOKE_NAME).write_text(json.dumps({"smoke": True, "selections": records, "episodes": len(paths)}, indent=1) + "\n")
        if args.holdout:  # the dataset says what it is: train_dice.sh refuses a dataset with this file
            (root / "meta" / HOLDOUT_NAME).write_text(json.dumps({"holdout": True, "selections": records, "episodes": len(paths),
                                                                   "e_file": e_file, "E_s": args.pad_end_s,
                                                                   "left_out_longer_than_E": dropped, "left_out": len(dropped),
                                                                   "rule": "a holdout longer than E is left out, not replaced "
                                                                           "(TRAIN_MAIN_PLAN_r1 decision 3)"}, indent=1) + "\n")
        print("end pad and episode sources:", root / "meta" / END_PAD_NAME, root / "meta" / SOURCES_NAME, flush=True)
    std = C.state_std_report(state_rows)
    if std is not None:
        print("state std per column:", [round(v, 6) for v in std], flush=True)
    print(args.variant, root, ds.meta.total_episodes, ds.meta.total_frames, "robot", robot)
    if dropped:  # the last line says it: a holdout dataset short of episodes
        print(f"holdout: {len(dropped)} episode(s) longer than E {args.pad_end_s:g} s left out (meta/{HOLDOUT_NAME}): "
              + ", ".join(f"seed {d['seed']} {d['length_s']:g} s" for d in dropped))


if __name__ == "__main__":
    main()
