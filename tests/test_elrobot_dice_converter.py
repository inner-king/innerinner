# SPDX-License-Identifier: Apache-2.0
"""dice_to_lerobot.py's ElRobot branch, and the Franka's output unchanged. LeRobot is stood in for by a module that keeps what the
converter gives it (the real dataset writer is checked by the end-to-end script, policy/elrobot_e2e_smoke.sh)."""

import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "scripts" / "cutting" / "policy"
sys.path[:0] = [str(POLICY), str(REPO / "scripts" / "cutting")]
BASE_COMMIT = "cfd3545"  # the converter before the ElRobot branch


class _Dataset:
    made = []

    def __init__(self, root, features, robot_type, fps):
        self.root, self.features, self.robot_type, self.fps = Path(root), features, robot_type, fps
        self.episodes, self.frames = [], []
        (self.root / "meta").mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, repo_id, fps, root, robot_type, features, **kw):
        ds = cls(root, features, robot_type, fps)
        cls.made.append(ds)
        return ds

    def add_frame(self, frame):
        self.frames.append({k: (np.array(v, copy=True) if k != "task" else v) for k, v in frame.items()})

    def save_episode(self):
        self.episodes.append(self.frames)
        self.frames = []

    def finalize(self):
        self.meta = types.SimpleNamespace(total_episodes=len(self.episodes), total_frames=sum(map(len, self.episodes)))


@pytest.fixture
def lerobot(monkeypatch):
    _Dataset.made = []
    mods = {"lerobot": types.ModuleType("lerobot"), "lerobot.configs": types.ModuleType("lerobot.configs"),
            "lerobot.configs.video": types.ModuleType("lerobot.configs.video"),
            "lerobot.datasets": types.ModuleType("lerobot.datasets"),
            "lerobot.datasets.lerobot_dataset": types.ModuleType("lerobot.datasets.lerobot_dataset")}
    mods["lerobot.configs.video"].RGBEncoderConfig = lambda **kw: kw
    mods["lerobot.datasets.lerobot_dataset"].LeRobotDataset = _Dataset
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    return _Dataset


def _converter(path=None):
    import importlib.util

    path = path or POLICY / "dice_to_lerobot.py"
    spec = importlib.util.spec_from_file_location(f"dice_to_lerobot_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _episode(folder, name, ticks=12, seed=0, robot="elrobot", fingers=(1e-5, 1e-5), finger_at=0.0253, joint_cmd=True, background=None):
    """A dice episode's arrays and its folder's setup.json: every column distinct, the fingers moving by ``fingers`` [m]. ``background``
    goes in setup.json's args, and the episode json beside the npz holds the seed."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    args = {"robot": robot, "policy_hz": 10.0, "physics_hz": 120.0, **({} if background is None else {"background": background})}
    (folder / "setup.json").write_text(json.dumps({"args": args}))
    (folder / f"{name}.json").write_text(json.dumps({"seed": seed}))
    state = rng.normal(size=(ticks, 16)).astype(np.float32)
    wave = np.linspace(0.0, 1.0, ticks)
    state[:, 7] = -finger_at + fingers[0] * wave
    state[:, 8] = finger_at + fingers[1] * wave
    arrays = {"state": state, "cmd": rng.normal(size=(ticks, 9)).astype(np.float32), "t": np.arange(ticks) * 0.1,
              "tick_cuts_done": np.arange(ticks) // 4, "block": rng.normal(size=7).astype(np.float32),
              "images_front": rng.integers(0, 255, (ticks, 8, 8, 3), np.uint8),
              "images_wrist": rng.integers(0, 255, (ticks, 8, 8, 3), np.uint8)}
    if joint_cmd:
        arrays["joint_cmd"] = rng.normal(size=(ticks, 7)).astype(np.float32)
    np.savez(folder / f"{name}.npz", **arrays)
    return folder / f"{name}.npz"


def _selection_of(tmp_path, paths, out):
    """A final selection file whose train set is exactly these episodes, as policy/demo_selection.py writes one (the converter's door for an
    ElRobot's episodes: tests/test_demo_selection.py tests the door itself; here the conversion is what is under test)."""
    import hashlib

    rows = [{"role": "train", "npz": str(p), "npz_sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in paths]
    selection = tmp_path / f"{out}_selection.json"
    selection.write_text(json.dumps({"status": "final", "rows": rows}))
    return selection


def _convert(mod, tmp_path, paths, variant="base", out="ds", pad=("--no-pad-end",), selection=True, knife="v4_handmade"):
    """``pad``: the ElRobot's end-of-episode option, which is required (the default here is the dataset as it was before it existed)."""
    lst = tmp_path / f"{out}.txt"
    lst.write_text("\n".join(str(p) for p in paths))
    argv = ["--list", str(lst), "--root", str(tmp_path / out), "--variant", variant, "--skip-ticks", "2"]
    robot = json.loads((Path(paths[0]).parent / "setup.json").read_text())["args"]["robot"]
    if robot == "elrobot" and mod.main.__code__.co_argcount:  # the ElRobot's episodes come with the selection they were picked in
        argv += ([] if not selection else ["--selection", str(_selection_of(tmp_path, paths, out))]) + list(pad) + ([] if knife is None else ["--knife", knife])
    if mod.main.__code__.co_argcount:
        mod.main(argv)
    else:  # the base converter reads sys.argv
        old, sys.argv = sys.argv, ["dice_to_lerobot.py", *argv]
        try:
            mod.main()
        finally:
            sys.argv = old
    return _Dataset.made[-1]


@pytest.mark.parametrize("variant", ["base", "A", "B", "C"])
def test_the_elrobot_state_is_the_joints_and_the_action_the_next_ticks_joint_command(tmp_path, lerobot, variant):
    import elrobot_joint_policy as JP

    paths = [_episode(tmp_path / "run", f"ep_{k:05d}", seed=k) for k in range(2)]
    ds = _convert(_converter(), tmp_path, paths, variant)
    assert ds.robot_type == "elrobot" and len(ds.episodes) == 2
    base_names = [f"q{i}" for i in range(7)]
    names = ds.features["observation.state"]["names"]
    assert names == {"base": base_names, "A": base_names + ["cuts_done"], "C": base_names + ["cuts_done"],
                     "B": [f"{n}_t-{lag}" for lag in (0, 5, 10) for n in base_names]}[variant]
    assert ds.features["action"]["names"] == [f"q{i}_cmd" for i in range(7)]
    for path, frames in zip(paths, ds.episodes):
        z = np.load(path)
        assert len(frames) == len(z["t"]) - 1 - 2, "from --skip-ticks to the tick before the last"
        for n, f in enumerate(frames):
            i = n + 2
            assert np.array_equal(f["action"], z["joint_cmd"][i + 1]) and f["action"].dtype == np.float32
            st = z["state"][:, :7]
            want = {"base": st[i], "A": np.append(st[i], z["tick_cuts_done"][i]),
                    "C": np.append(st[i], z["tick_cuts_done"][i]),
                    "B": np.concatenate([st[max(2, i - lag)] for lag in (0, 5, 10)])}[variant]
            assert np.array_equal(f["observation.state"], want.astype(np.float32))
            assert np.array_equal(f["observation.images.front"], z["images_front"][i])
    meta = JP.load_meta(ds.root / "meta" / "elrobot_joint_state.json")
    assert meta["keep_fingers"] is False and meta["state_columns"] == list(range(7)) and meta["variant"] == variant
    assert meta["finger_ptp_m"] == pytest.approx([1e-5 * 8 / 11, 1e-5 * 8 / 11], rel=0.05) and meta["ptp_limit_m"] == 1e-4
    tick = np.load(paths[0])["state"][3]
    assert np.array_equal(JP.policy_state(tick, meta), ds.episodes[0][1]["observation.state"][:7]), "the runner sends these columns"


@pytest.mark.parametrize("fingers, at, keep", [
    ((1e-5, 1e-5), (0.0253, 0.0253), False),  # smoke3's size: sensor noise
    ((5e-4, 1e-5), (0.0253, 0.0253), True),  # one finger moves: both stay
    ((1e-5, 5e-4), (0.0253, 0.0253), True),
    ((1e-5, 1e-5), (0.0253, 0.0256), True),  # each episode still, but they differ: over the episodes the column moves
])
def test_the_fingers_are_left_out_only_when_both_hold_still_over_every_episode(tmp_path, lerobot, capsys, fingers, at, keep):
    paths = [_episode(tmp_path / "run", f"ep_{k:05d}", seed=k, fingers=fingers, finger_at=at[k]) for k in range(2)]
    ds = _convert(_converter(), tmp_path, paths)
    meta = json.loads((ds.root / "meta" / "elrobot_joint_state.json").read_text())
    names = ds.features["observation.state"]["names"]
    assert meta["keep_fingers"] is keep and len(meta["finger_ptp_m"]) == 2
    assert names == (["finger0", "finger1"] if keep else []) + [f"q{i}" for i in range(7)]
    z = np.load(paths[0])
    cols = ([7, 8] if keep else []) + list(range(7))
    assert np.array_equal(ds.episodes[0][0]["observation.state"], z["state"][2, cols])
    assert ("kept in" if keep else "left out of") in capsys.readouterr().out


def test_an_elrobot_episode_without_joint_cmd_is_refused(tmp_path, lerobot):
    path = _episode(tmp_path / "run", "ep_00000", joint_cmd=False)
    with pytest.raises(SystemExit, match="no joint_cmd"):
        _convert(_converter(), tmp_path, [path])
    assert lerobot.made == []


@pytest.mark.parametrize("variant", ["base", "A", "B", "C"])
def test_the_frankas_output_is_the_base_converters(tmp_path, lerobot, variant):
    """Every frame's bytes, the features and the robot, against the converter before the ElRobot branch; no meta file."""
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:scripts/cutting/policy/dice_to_lerobot.py"], cwd=REPO, capture_output=True,
                         text=True)
    if src.returncode:
        pytest.skip(f"commit {BASE_COMMIT} is not in this tree")
    base_path = tmp_path / "base" / "dice_to_lerobot.py"
    base_path.parent.mkdir()
    base_path.write_text(src.stdout)
    paths = [_episode(tmp_path / "run", f"ep_{k:05d}", seed=k, robot="franka", joint_cmd=False) for k in range(2)]
    got = _convert(_converter(), tmp_path, paths, variant, out="now")
    want = _convert(_converter(base_path), tmp_path, paths, variant, out="base_out")
    assert got.features == want.features and got.robot_type == want.robot_type == "franka" and got.fps == want.fps
    assert [len(e) for e in got.episodes] == [len(e) for e in want.episodes]
    for a_ep, b_ep in zip(got.episodes, want.episodes):
        for a, b in zip(a_ep, b_ep):
            assert a.keys() == b.keys()
            for k in a:
                if k == "task":
                    assert a[k] == b[k]
                else:
                    assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes(), k
    assert not (got.root / "meta" / "elrobot_joint_state.json").exists()


# ---- the end of the episode (--pad-end-s, --no-pad-end) and meta/episode_sources.json ----

def _padded(tmp_path, lens=(12, 15), E="2.0", variant="base", out="pad", **kw):
    paths = [_episode(tmp_path / "run", f"ep_{k:05d}", ticks=n, seed=k, **kw) for k, n in enumerate(lens)]
    ds = _convert(_converter(), tmp_path, paths, variant, out=out, pad=("--pad-end-s", E))
    return paths, ds


def test_a_padded_episode_is_round_e_times_fps_ticks_less_the_skip_and_keeps_its_last_tick(tmp_path, lerobot):
    paths, ds = _padded(tmp_path, variant="base")
    for path, frames in zip(paths, ds.episodes):
        z = np.load(path)
        n_src = len(z["t"])
        assert len(frames) == round(2.0 * 10) - 2, "T - skip frames: the last tick is written, not left out"
        for k, f in enumerate(frames):
            i = k + 2
            assert np.array_equal(f["observation.state"], z["state"][min(i, n_src - 1), :7])
            assert np.array_equal(f["action"], z["joint_cmd"][min(i + 1, n_src - 1)]), i
            assert np.array_equal(f["observation.images.front"], z["images_front"][min(i, n_src - 1)])
            assert np.array_equal(f["observation.images.wrist"], z["images_wrist"][min(i, n_src - 1)])


def test_the_original_last_tick_and_every_appended_tick_take_the_last_command(tmp_path, lerobot):
    paths, ds = _padded(tmp_path)
    for path, frames in zip(paths, ds.episodes):
        z = np.load(path)
        n_src = len(z["t"])
        tail = frames[n_src - 1 - 2:]  # from the original last tick on
        assert len(tail) == 20 - n_src + 1
        assert all(np.array_equal(f["action"], z["joint_cmd"][-1]) for f in tail)
        assert np.array_equal(frames[n_src - 2 - 2]["action"], z["joint_cmd"][n_src - 1]), "the tick before: its own next command"


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_the_other_variants_read_the_padded_ticks_from_the_last_real_one(tmp_path, lerobot, variant):
    paths, ds = _padded(tmp_path, lens=(12,), E="4.0", variant=variant, out=f"pad{variant}")  # 40 ticks: i - lag passes the last real tick
    z = np.load(paths[0])
    n_src, st = len(z["t"]), z["state"][:, :7]
    for k, f in enumerate(ds.episodes[0]):
        i = k + 2
        want = {"A": np.append(st[min(i, n_src - 1)], z["tick_cuts_done"][min(i, n_src - 1)]),
                "C": np.append(st[min(i, n_src - 1)], z["tick_cuts_done"][min(i, n_src - 1)]),
                "B": np.concatenate([st[min(max(2, i - lag), n_src - 1)] for lag in (0, 5, 10)])}[variant]
        assert np.array_equal(f["observation.state"], want.astype(np.float32)), (variant, i)
        if variant == "B":
            assert np.array_equal(f["observation.images.wrist_past"], z["images_wrist"][min(max(2, i - 10), n_src - 1)])


def test_an_episode_longer_than_e_is_refused_by_name_and_length_and_nothing_is_written(tmp_path, lerobot):
    paths = [_episode(tmp_path / "run", "ep_00000", ticks=12), _episode(tmp_path / "run", "ep_00001", ticks=25, seed=1)]
    with pytest.raises(SystemExit) as err:
        _convert(_converter(), tmp_path, paths, pad=("--pad-end-s", "2.0"))
    assert "ep_00001.npz: 25 ticks = 2.5 s" in str(err.value) and "ep_00000" not in str(err.value) and "20 ticks" in str(err.value)
    assert lerobot.made == [] and not (tmp_path / "ds").exists()
    ds = _convert(_converter(), tmp_path, paths, pad=("--pad-end-s", "2.5"), out="fits")  # an episode exactly E long is not refused
    assert [len(e) for e in ds.episodes] == [25 - 2, 25 - 2]


@pytest.mark.parametrize("pad", [(), ("--pad-end-s", "2", "--no-pad-end"), ("--pad-end-s", "0"), ("--pad-end-s", "-3"),
                                 ("--pad-end-s", "nan"), ("--pad-end-s", "inf"), ("--pad-end-s", "0.2")])
def test_the_end_is_stated_once_and_sensibly_or_the_run_is_refused(tmp_path, lerobot, pad):
    path = _episode(tmp_path / "run", "ep_00000")
    with pytest.raises(SystemExit, match="refused"):
        _convert(_converter(), tmp_path, [path], pad=pad)
    assert lerobot.made == []


def test_the_franka_takes_neither_end_option(tmp_path, lerobot):
    path = _episode(tmp_path / "run", "ep_00000", robot="franka", joint_cmd=False)
    for flag in (["--pad-end-s", "2.0"], ["--no-pad-end"]):
        lst = tmp_path / "f.txt"
        lst.write_text(str(path))
        with pytest.raises(SystemExit, match="are the ElRobot's"):
            _converter().main(["--list", str(lst), "--root", str(tmp_path / "f"), "--skip-ticks", "2", *flag])
    assert lerobot.made == []


def test_end_pad_json_records_e_the_ticks_appended_and_their_share(tmp_path, lerobot):
    paths, ds = _padded(tmp_path, lens=(12, 15, 20), E="2.0")
    rec = json.loads((ds.root / "meta" / "end_pad.json").read_text())
    selection = tmp_path / "pad_selection.json"
    assert rec["E_s"] == 2.0 and rec["source"] == "--pad-end-s" and rec["fps"] == 10 and rec["target_ticks"] == 20
    assert rec["pad_ticks"] == {"0": 8, "1": 5, "2": 0} and rec["pad_frames_total"] == 13
    assert rec["pad_share"] == pytest.approx(13 / (3 * (20 - 2)))
    import hashlib

    assert rec["selection_sha256"] == [{"path": str(selection), "sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
                                        "background_index": None}]


def test_without_padding_the_dataset_is_the_one_before_and_end_pad_json_says_so(tmp_path, lerobot):
    paths = [_episode(tmp_path / "run", f"ep_{k:05d}", seed=k) for k in range(2)]
    ds = _convert(_converter(), tmp_path, paths)
    for path, frames in zip(paths, ds.episodes):
        z = np.load(path)
        assert len(frames) == len(z["t"]) - 1 - 2
        assert np.array_equal(frames[-1]["action"], z["joint_cmd"][-1]), "the last written tick's action is the last command: no more"
    rec = json.loads((ds.root / "meta" / "end_pad.json").read_text())
    assert rec["E_s"] is None and rec["source"] == "--no-pad-end" and rec["pad_frames_total"] == 0 and rec["pad_share"] == 0
    assert rec["pad_ticks"] == {"0": 0, "1": 0}


def test_the_fingers_are_read_over_the_last_tick_too_when_it_is_written(tmp_path, lerobot):
    """With --no-pad-end the last tick is not written; with --pad-end-s it is, so a finger that moves only there is kept."""
    kw = dict(fingers=(1.3e-4, 1.3e-4))  # over ticks 2..10: 8/11 of it (0.95e-4, under the limit); with the last tick 9/11 (1.06e-4)
    paths = [_episode(tmp_path / "a", "ep_00000", **kw)]
    assert json.loads((_convert(_converter(), tmp_path, paths, out="nop").root / "meta" / "elrobot_joint_state.json").read_text())["keep_fingers"] is False
    ds = _convert(_converter(), tmp_path, paths, out="pad", pad=("--pad-end-s", "2"))
    assert json.loads((ds.root / "meta" / "elrobot_joint_state.json").read_text())["keep_fingers"] is True


def test_episode_sources_names_each_episode_with_its_own_runs_background_and_the_selections_role(tmp_path, lerobot):
    import hashlib

    paths = [_episode(tmp_path / "runA", "ep_00000", seed=0, background="mailbox"),
             _episode(tmp_path / "runB", "ep_00007", seed=7, background="droid2"),
             _episode(tmp_path / "runA", "ep_00002", seed=2, background="mailbox")]
    ds = _convert(_converter(), tmp_path, paths)
    got = json.loads((ds.root / "meta" / "episode_sources.json").read_text())
    assert list(got) == ["0", "1", "2"], "the dataset's episode_index, in the order written"
    for k, path in enumerate(paths):
        row = got[str(k)]
        assert row["npz"] == str(path) and row["npz_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and row["role"] == "train"
    assert [got[str(k)]["seed"] for k in range(3)] == [0, 7, 2]
    assert [got[str(k)]["background"] for k in range(3)] == ["mailbox", "droid2", "mailbox"], "from each episode's own setup.json"
    assert len(ds.episodes) == 3 and [len(e) for e in ds.episodes] == [12 - 1 - 2] * 3


def test_the_franka_dataset_has_no_episode_sources_or_end_pad(tmp_path, lerobot):
    paths = [_episode(tmp_path / "run", "ep_00000", robot="franka", joint_cmd=False)]
    ds = _convert(_converter(), tmp_path, paths)
    assert not (ds.root / "meta" / "episode_sources.json").exists() and not (ds.root / "meta" / "end_pad.json").exists()


def test_the_role_is_the_selections_and_none_without_one(tmp_path):
    """The converter's own list is the train set, so a dataset's roles are all train; the function reads the role from the rows."""
    conv = _converter()
    a, b = (_episode(tmp_path / "run", f"ep_{k:05d}", seed=k) for k in range(2))
    doc = {"rows": [{"role": "train", "npz": str(a)}, {"role": "holdout", "npz": str(b)}]}
    assert [r["role"] for r in conv.episode_sources([a, b], [doc]).values()] == ["train", "holdout"]
    assert [r["role"] for r in conv.episode_sources([a, b], None).values()] == [None, None]


# ---- several selections (one per background) and --smoke ----

def _selection_file(tmp_path, name, train, hold=(), b=0, status="final", seeds=None, seed_range=None):
    """A selection file as demo_selection.py writes one, for the episodes ``train`` (and ``hold``): its rows, status and background."""
    import hashlib

    rows = []
    for k, (role, path) in enumerate([("train", p) for p in train] + [("holdout", p) for p in hold]):
        seed = (seeds[k] if seeds else 1000 * b + k)
        rows.append({"seed": seed, "role": role, "npz": str(path), "npz_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()})
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"status": status, "background_index": b, "seed_range": seed_range or [1000 * b, 1000 * b + 999], "rows": rows}))
    return path


def _two_backgrounds(tmp_path, n=2):
    a = [_episode(tmp_path / "runA", f"ep_{k:05d}", seed=k, background="mailbox") for k in range(n)]
    b = [_episode(tmp_path / "runB", f"ep_{1000 + k:05d}", seed=1000 + k, background="droid2") for k in range(n)]
    return a, b


def _multi(tmp_path, paths, selections, extra=(), variant="base", out="multi"):
    lst = tmp_path / f"{out.replace('/', '_')}.txt"
    lst.write_text("\n".join(str(p) for p in paths))
    argv = ["--list", str(lst), "--root", str(tmp_path / out), "--variant", variant, "--skip-ticks", "2", "--no-pad-end", "--knife", "v4_handmade", *extra]
    for s in selections:
        argv += ["--selection", str(s)]
    _converter().main(argv)
    return _Dataset.made[-1]


def test_selections_of_two_backgrounds_make_one_dataset_and_the_record_lists_each(tmp_path, lerobot):
    import hashlib

    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1, status="final_short")
    ds = _multi(tmp_path, a + b, [sa, sb])
    assert len(ds.episodes) == 4
    rec = json.loads((ds.root / "meta" / "end_pad.json").read_text())
    assert rec["selection_sha256"] == [{"path": str(s), "sha256": hashlib.sha256(s.read_bytes()).hexdigest(), "background_index": k}
                                       for k, s in enumerate((sa, sb))]
    got = json.loads((ds.root / "meta" / "episode_sources.json").read_text())
    assert [got[str(k)]["background"] for k in range(4)] == ["mailbox", "mailbox", "droid2", "droid2"]
    assert [got[str(k)]["role"] for k in range(4)] == ["train"] * 4
    assert not (ds.root / "meta" / "smoke.json").exists()


def test_the_order_of_the_selections_does_not_change_what_is_accepted(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1)
    assert len(_multi(tmp_path, b + a, [sb, sa]).episodes) == 4


def test_a_train_episode_left_out_of_the_list_is_refused(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1)
    with pytest.raises(SystemExit, match=r"1 left out"):
        _multi(tmp_path, a + b[:1], [sa, sb])
    assert lerobot.made == []


def test_only_the_first_selection_is_not_enough(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa = _selection_file(tmp_path, "sel_a", a, b=0)
    with pytest.raises(SystemExit, match=r"2 not in it"):
        _multi(tmp_path, a + b, [sa])


def test_two_selections_of_one_background_are_refused(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=0, seeds=[5000, 5001], seed_range=[5000, 5999])
    with pytest.raises(SystemExit, match="one selection per background"):
        _multi(tmp_path, a + b, [sa, sb])


@pytest.mark.parametrize("what", ["row seed", "range"])
def test_selections_that_share_a_seed_are_refused(tmp_path, lerobot, what):
    a, b = _two_backgrounds(tmp_path)
    sa = _selection_file(tmp_path, "sel_a", a, b=0)
    sb = _selection_file(tmp_path, "sel_b", b, b=1, **({"seeds": [1, 1001]} if what == "row seed" else {"seed_range": [500, 1500]}))
    with pytest.raises(SystemExit, match="share seeds|overlap"):
        _multi(tmp_path, a + b, [sa, sb])


def test_a_holdout_episode_in_the_list_is_refused(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path, n=3)
    sa, sb = _selection_file(tmp_path, "sel_a", a[:2], hold=a[2:], b=0), _selection_file(tmp_path, "sel_b", b, b=1)
    with pytest.raises(SystemExit, match="holdout"):
        _multi(tmp_path, a + b, [sa, sb])


def test_one_provisional_selection_is_refused_without_smoke(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1, status="provisional")
    with pytest.raises(SystemExit, match="'provisional'.*only with --smoke"):
        _multi(tmp_path, a + b, [sa, sb])


def test_a_changed_episode_is_refused_whichever_selection_holds_it(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1)
    arrays = dict(np.load(b[1]))
    arrays["t"] = arrays["t"] * 2.0
    np.savez(b[1], **arrays)
    with pytest.raises(SystemExit, match="sha256 is not the one the selection recorded"):
        _multi(tmp_path, a + b, [sa, sb])


def test_smoke_reads_a_provisional_selection_and_takes_a_subset_and_marks_the_dataset(tmp_path, lerobot):
    import hashlib

    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1, status="provisional")
    ds = _multi(tmp_path, a + b[:1], [sa, sb], extra=("--smoke",), out="s1/ds_smoke")
    assert len(ds.episodes) == 3
    doc = json.loads((ds.root / "meta" / "smoke.json").read_text())
    assert doc["smoke"] is True and doc["episodes"] == 3
    assert [(r["path"], r["sha256"], r["background_index"], r["status"]) for r in doc["selections"]] == [
        (str(s), hashlib.sha256(s.read_bytes()).hexdigest(), k, st) for k, (s, st) in enumerate(((sa, "final"), (sb, "provisional")))]
    rec = json.loads((ds.root / "meta" / "end_pad.json").read_text())
    assert len(rec["selection_sha256"]) == 2


def test_smoke_still_refuses_what_is_not_a_train_row_or_whose_sha_changed(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path, n=3)
    stray = _episode(tmp_path / "runC", "ep_02000", seed=2000, background="kitchen_p1")
    sa, sb = _selection_file(tmp_path, "sel_a", a[:2], hold=a[2:], b=0), _selection_file(tmp_path, "sel_b", b, b=1, status="provisional")
    with pytest.raises(SystemExit, match="not in the selections' train rows"):
        _multi(tmp_path, a[:2] + b + [stray], [sa, sb], extra=("--smoke",), out="ds_smoke1")
    with pytest.raises(SystemExit, match="holdout"):
        _multi(tmp_path, a + b, [sa, sb], extra=("--smoke",), out="ds_smoke2")
    arrays = dict(np.load(b[0]))
    arrays["t"] = arrays["t"] * 2.0
    np.savez(b[0], **arrays)
    with pytest.raises(SystemExit, match="sha256 is not the one the selection recorded"):
        _multi(tmp_path, a[:2] + b, [sa, sb], extra=("--smoke",), out="ds_smoke3")
    assert lerobot.made == []


def test_smoke_needs_the_last_name_of_the_root_to_say_so_and_not_the_folder_made_under_it(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0, status="provisional"), _selection_file(tmp_path, "sel_b", b, b=1)
    with pytest.raises(SystemExit, match="last name to contain 'smoke'"):
        _multi(tmp_path, a + b, [sa, sb], extra=("--smoke",), out="smoke_dir/ds")
    assert lerobot.made == []
    assert _multi(tmp_path, a + b, [sa, sb], extra=("--smoke",), out="ds/for_smoke") is not None


def test_a_provisional_selection_and_a_subset_are_not_accepted_without_the_flag(tmp_path, lerobot):
    a, b = _two_backgrounds(tmp_path)
    sa, sb = _selection_file(tmp_path, "sel_a", a, b=0), _selection_file(tmp_path, "sel_b", b, b=1)
    with pytest.raises(SystemExit, match="1 left out"):
        _multi(tmp_path, a + b[:1], [sa, sb], out="ds_smoke_named_but_not_smoke")


def test_the_franka_takes_no_smoke_flag(tmp_path, lerobot):
    path = _episode(tmp_path / "run", "ep_00000", robot="franka", joint_cmd=False)
    lst = tmp_path / "f.txt"
    lst.write_text(str(path))
    with pytest.raises(SystemExit, match="--smoke is the ElRobot's"):
        _converter().main(["--list", str(lst), "--root", str(tmp_path / "f_smoke"), "--smoke"])


def test_the_selection_paths_in_the_records_are_absolute_whatever_was_typed(tmp_path, lerobot, monkeypatch):
    """smoke.json and end_pad.json name each selection file by its absolute path, so the record can be followed from anywhere."""
    a, b = _two_backgrounds(tmp_path)
    _selection_file(tmp_path, "sel_a", a, b=0, status="provisional")
    _selection_file(tmp_path, "sel_b", b, b=1)
    monkeypatch.chdir(tmp_path)
    ds = _multi(tmp_path, a + b, [Path("sel_a.json"), Path("./sel_b.json")], extra=("--smoke",), out="ds_smoke")
    for name, key in (("smoke.json", "selections"), ("end_pad.json", "selection_sha256")):
        rows = json.loads((ds.root / "meta" / name).read_text())[key]
        assert [r["path"] for r in rows] == [str(tmp_path / "sel_a.json"), str(tmp_path / "sel_b.json")], name


# ---- the knife of the episodes (--knife) ----

def _run_knife(folder, key):
    setup = json.loads((folder / "setup.json").read_text())
    if key is None:
        setup.pop("knife", None)
    else:
        setup["knife"] = {"key": key}
    (folder / "setup.json").write_text(json.dumps(setup))


def test_an_elrobot_dataset_needs_the_knife_named_and_it_must_be_every_episodes(tmp_path, lerobot):
    paths = [_episode(tmp_path / "run", f"ep_{k:05d}", seed=k) for k in range(2)]
    with pytest.raises(SystemExit, match=r"--knife KEY \(no default"):
        _convert(_converter(), tmp_path, paths, knife=None)
    with pytest.raises(SystemExit, match="'v9' is not a knife"):
        _convert(_converter(), tmp_path, paths, knife="v9")
    with pytest.raises(SystemExit, match="its run's knife is 'v4_handmade', not --knife 'v5_visual'"):
        _convert(_converter(), tmp_path, paths, knife="v5_visual")  # an old setup.json is the v4 knife
    assert lerobot.made == []
    assert len(_convert(_converter(), tmp_path, paths, knife="v4_handmade").episodes) == 2


def test_a_run_that_recorded_another_knife_is_not_converted_as_the_v4_knife(tmp_path, lerobot):
    a = _episode(tmp_path / "runA", "ep_00000", seed=0, background="mailbox")
    b = _episode(tmp_path / "runB", "ep_00001", seed=1, background="droid2")
    _run_knife(b.parent, "v5_visual")
    with pytest.raises(SystemExit, match=r"runB.*its run's knife is 'v5_visual', not --knife 'v4_handmade'"):
        _convert(_converter(), tmp_path, [a, b])
    _run_knife(a.parent, "v5_visual")
    assert len(_convert(_converter(), tmp_path, [a, b], knife="v5_visual", out="ds5").episodes) == 2
    assert lerobot.made[-1].root.name == "dice_base"


def test_the_knife_is_recorded_in_end_pad_json_and_the_franka_takes_none(tmp_path, lerobot):
    ds = _convert(_converter(), tmp_path, [_episode(tmp_path / "run", "ep_00000")])
    assert json.loads((ds.root / "meta" / "end_pad.json").read_text())["knife"] == "v4_handmade"
    path = _episode(tmp_path / "f", "ep_00000", robot="franka", joint_cmd=False)
    lst = tmp_path / "f.txt"
    lst.write_text(str(path))
    with pytest.raises(SystemExit, match="--knife is the ElRobot's"):
        _converter().main(["--list", str(lst), "--root", str(tmp_path / "fr"), "--skip-ticks", "2", "--knife", "v4_handmade"])


# ---- --holdout and --e-file (EVAL_READINESS spec 3, spec 1) ----

def _holdout_pair(tmp_path):
    """Two backgrounds, two train and one holdout episode each, and their final selections."""
    a, b = _two_backgrounds(tmp_path, n=3)
    sa = _selection_file(tmp_path, "sel_a", a[:2], hold=a[2:], b=0)
    sb = _selection_file(tmp_path, "sel_b", b[:2], hold=b[2:], b=1)
    return a, b, sa, sb


def _multi_pad(tmp_path, paths, selections, pad, extra=(), out="multi"):
    lst = tmp_path / f"{out.replace('/', '_')}.txt"
    lst.write_text("\n".join(str(p) for p in paths))
    argv = ["--list", str(lst), "--root", str(tmp_path / out), "--variant", "base", "--skip-ticks", "2", *pad, "--knife", "v4_handmade",
            *extra]
    for s in selections:
        argv += ["--selection", str(s)]
    _converter().main(argv)
    return _Dataset.made[-1]


def test_holdout_makes_a_dataset_of_the_holdout_rows_and_marks_it(tmp_path, lerobot):
    a, b, sa, sb = _holdout_pair(tmp_path)
    ds = _multi(tmp_path, [a[2], b[2]], [sa, sb], extra=("--holdout",), out="c3/ds_holdout")
    assert len(ds.episodes) == 2
    doc = json.loads((ds.root / "meta" / "holdout.json").read_text())
    assert doc["holdout"] is True and doc["episodes"] == 2 and [s["background_index"] for s in doc["selections"]] == [0, 1]
    got = json.loads((ds.root / "meta" / "episode_sources.json").read_text())
    assert [got[str(k)]["role"] for k in range(2)] == ["holdout", "holdout"]
    assert not (ds.root / "meta" / "smoke.json").exists()


@pytest.mark.parametrize("case, text", [
    ("train_in_list", "1 train episode"),
    ("holdout_left_out", "1 left out"),
    ("root_name", "contain 'holdout'"),
    ("with_smoke", "--holdout and --smoke"),
])
def test_holdout_refuses_what_is_not_exactly_the_holdout_rows(tmp_path, lerobot, case, text):
    a, b, sa, sb = _holdout_pair(tmp_path)
    paths, out, extra = [a[2], b[2]], "ds_holdout", ("--holdout",)
    if case == "train_in_list":
        paths = [a[2], b[2], a[0]]
    elif case == "holdout_left_out":
        paths = [a[2]]
    elif case == "root_name":
        out = "ds_eval"
    elif case == "with_smoke":
        extra = ("--holdout", "--smoke")
        out = "ds_holdout_smoke"
    with pytest.raises(SystemExit, match=text):
        _multi(tmp_path, paths, [sa, sb], extra=extra, out=out)
    assert lerobot.made == []


def test_a_train_dataset_still_refuses_a_holdout_episode(tmp_path, lerobot):
    a, b, sa, sb = _holdout_pair(tmp_path)
    with pytest.raises(SystemExit, match="holdout episode"):
        _multi(tmp_path, a + b, [sa, sb])


def _e_file(tmp_path, e_s, selections=(), schema="eval_episode_s/v1", knife="v4_handmade", name="e.json"):
    """An e.json as eval_episode_s.py writes one: its E, the selections it was worked out from (their sha256) and the set's knife."""
    import hashlib

    p = tmp_path / name
    p.write_text(json.dumps({"schema": schema, "E_s": e_s, "ticks": round(e_s * 10), "common": {"knife": knife},
                             "selections": [{"path": str(s), "sha256": hashlib.sha256(Path(s).read_bytes()).hexdigest()} for s in selections]}))
    return p


def test_e_file_pads_as_pad_end_s_and_records_the_files_sha256(tmp_path, lerobot):
    import hashlib

    a, b, sa, sb = _holdout_pair(tmp_path)
    e = _e_file(tmp_path, 3.0, (sa, sb))
    ds = _multi_pad(tmp_path, a[:2] + b[:2], [sa, sb], ("--e-file", str(e)), out="ds_e")
    rec = json.loads((ds.root / "meta" / "end_pad.json").read_text())
    assert rec["source"] == "--e-file" and rec["E_s"] == 3.0 and rec["target_ticks"] == 30
    assert rec["e_file"] == {"path": str(e.resolve()), "sha256": hashlib.sha256(e.read_bytes()).hexdigest(), "E_s": 3.0}
    ref = _multi_pad(tmp_path, a[:2] + b[:2], [sa, sb], ("--pad-end-s", "3.0"), out="ds_p")
    assert [len(x) for x in ds.episodes] == [len(x) for x in ref.episodes], "the same padding as --pad-end-s 3.0"


@pytest.mark.parametrize("pad, text", [
    (("--e-file", "E", "--pad-end-s", "3.0"), "not with --pad-end-s"),
    (("--e-file", "E", "--no-pad-end"), "not with --pad-end-s or --no-pad-end"),
    (("--e-file", "BAD"), "not an e.json"),
])
def test_e_file_is_alone_and_must_be_an_e_json(tmp_path, lerobot, pad, text):
    a, b, sa, sb = _holdout_pair(tmp_path)
    e, bad = _e_file(tmp_path, 3.0, (sa, sb)), tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "other", "E_s": 3.0}))
    pad = tuple(str(e) if x == "E" else str(bad) if x == "BAD" else x for x in pad)
    with pytest.raises(SystemExit, match=text):
        _multi_pad(tmp_path, a[:2] + b[:2], [sa, sb], pad, out="ds_x")
    assert lerobot.made == []


def test_a_holdout_longer_than_e_is_left_out_recorded_and_counted_not_refused(tmp_path, lerobot, capsys):
    """TRAIN_MAIN_PLAN_r1 decision 3: left out of the holdout dataset, its seed and length in holdout.json, never replaced."""
    a, b = _two_backgrounds(tmp_path, n=2)
    long_one = _episode(tmp_path / "runB", "ep_01009", ticks=40, seed=1009, background="droid2")  # 4.0 s, longer than E 3.0 s
    short_one = _episode(tmp_path / "runA", "ep_00009", seed=9, background="mailbox")
    sa = _selection_file(tmp_path, "sel_a", a, hold=[short_one], b=0, seeds=[0, 1, 9])
    sb = _selection_file(tmp_path, "sel_b", b, hold=[long_one], b=1, seeds=[1000, 1001, 1009])
    e = _e_file(tmp_path, 3.0, (sa, sb))
    ds = _multi_pad(tmp_path, [short_one, long_one], [sa, sb], ("--e-file", str(e)), extra=("--holdout",), out="ds_holdout")
    assert len(ds.episodes) == 1
    doc = json.loads((ds.root / "meta" / "holdout.json").read_text())
    assert doc["episodes"] == 1 and doc["left_out"] == 1 and doc["E_s"] == 3.0
    assert doc["left_out_longer_than_E"] == [{"seed": 1009, "background": "droid2", "length_s": 4.0, "ticks": 40, "npz": str(long_one)}]
    src = json.loads((ds.root / "meta" / "episode_sources.json").read_text())
    assert list(src) == ["0"] and src["0"]["seed"] == 9 and src["0"]["role"] == "holdout"
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("holdout: 1 episode(s) longer than E 3 s left out")
    sc = _selection_file(tmp_path, "sel_c", a + [long_one], b=0, seeds=[0, 1, 2])
    with pytest.raises(SystemExit, match="longer than --pad-end-s"):  # a train dataset still refuses a long episode
        _multi_pad(tmp_path, a + [long_one], [sc], ("--e-file", str(_e_file(tmp_path, 3.0, (sc,), name="e_c.json"))), out="ds_train")


@pytest.mark.parametrize("case, text", [("other_selections", "worked out from other selections"), ("one_missing", "other selections"),
                                        ("knife", "is of the knife")])
def test_e_file_must_be_of_these_selections_and_this_knife(tmp_path, lerobot, case, text):
    """Research 1's review: an e.json worked out from another set of selections, or another knife, does not pad this dataset."""
    a, b, sa, sb = _holdout_pair(tmp_path)
    other = _selection_file(tmp_path, "sel_other", b[:1], b=1)
    sels = {"other_selections": (sa, other), "one_missing": (sa,), "knife": (sa, sb)}[case]
    e = _e_file(tmp_path, 3.0, sels, knife="v5b_visual" if case == "knife" else "v4_handmade")
    with pytest.raises(SystemExit, match=text):
        _multi_pad(tmp_path, a[:2] + b[:2], [sa, sb], ("--e-file", str(e)), out="ds_x")
    assert lerobot.made == []
