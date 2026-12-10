# SPDX-License-Identifier: Apache-2.0
"""The policy tooling's cameras and tick rate (scripts/cutting/policy/), without LeRobot and without a simulator.

- The wire rule (policy_wire.py): a message's cameras are the checkpoint's set, each named by a key of its own, and anything else
  is an error reply. Nothing is substituted.
- The converters take their cameras, sizes and fps from the episodes. A top camera keeps its own shape; a mixed set, a mixed size
  or a --fps that is not the episodes' tick rate stops the run before any dataset is written.
- The front-and-wrist path is unchanged: the frames the converter writes for an old-layout episode are byte for byte the ones the
  converter wrote before the cameras were read from the episodes (GOLDEN_FRONT_WRIST, made by the converter at 47d8b4e).
"""

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "scripts" / "cutting" / "policy"
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(POLICY))
sys.path.insert(0, str(TESTS))

import npz_to_lerobot as C  # noqa: E402
import policy_wire as W  # noqa: E402
import select_demos as SD  # noqa: E402
import dice_to_lerobot as D  # noqa: E402
import server_check as SC  # noqa: E402

TICKS = 12

#: The digest of the frames and features the converter wrote for a front+wrist folder before this change (47d8b4e), for the folder
#: that folder_with makes with the seed RNG_SEED and two episodes. Made by running the 47d8b4e converter with the Recorder below
#: (scratchpad script, outside the repository: the 47d8b4e npz_to_lerobot.py loaded from git, the same arrays, --kinds state image).
GOLDEN_FRONT_WRIST = "b1dbaaa2d86a4b8913a3c8526e73d1c03de6dd9cb0d3280f40e6c7c6d48de2e7"
RNG_SEED = 7


class Recorder:
    """A LeRobot stand-in that keeps what the converter asks for: the create arguments and every frame in order."""

    made = []

    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.frames = []
        self.meta = types.SimpleNamespace(total_episodes=0, total_frames=0)
        self.root = Path(kwargs["root"])

    @classmethod
    def create(cls, **kwargs):
        ds = cls(kwargs)
        cls.made.append(ds)
        return ds

    def add_frame(self, frame):
        self.frames.append(frame)
        self.meta.total_frames += 1

    def save_episode(self):
        self.meta.total_episodes += 1

    def finalize(self):
        pass


@pytest.fixture
def fake_lerobot(monkeypatch):
    Recorder.made.clear()
    base = types.ModuleType("lerobot")
    datasets = types.ModuleType("lerobot.datasets")
    ld = types.ModuleType("lerobot.datasets.lerobot_dataset")
    ld.LeRobotDataset = Recorder
    configs = types.ModuleType("lerobot.configs")
    video = types.ModuleType("lerobot.configs.video")

    class RGBEncoderConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    video.RGBEncoderConfig = RGBEncoderConfig
    for name, module in {"lerobot": base, "lerobot.datasets": datasets, "lerobot.datasets.lerobot_dataset": ld,
                         "lerobot.configs": configs, "lerobot.configs.video": video}.items():
        monkeypatch.setitem(sys.modules, name, module)
    return Recorder


def synthetic_arrays(cams, seed):
    """The arrays an episode holds that the converters read, with the cameras given as name -> (height, width) images."""
    rng = np.random.default_rng(seed)
    state = np.zeros((TICKS, 16), np.float32)
    state[:, 7:16] = rng.normal(0.0, 0.1, (TICKS, 9)).astype(np.float32)  # the finger widths and the hand pose
    data = {"state": state, "cmd": rng.normal(0.0, 0.1, (TICKS, 9)).astype(np.float32),
            "block": rng.normal(0.0, 0.1, 7).astype(np.float32), "t": 5.0 + 0.1 * np.arange(TICKS),
            "tick_cuts_done": np.zeros(TICKS, np.int32)}
    for name, (h, w) in cams.items():
        data[f"images_{name}"] = rng.integers(0, 256, (TICKS, h, w, 3), dtype=np.uint8)
    return data


def episode(path, cams, seed=RNG_SEED):
    np.savez(path, **synthetic_arrays(cams, seed))
    return path


def folder_with(tmp_path, name, cams, policy_hz=None, n=2):
    """A folder of ``n`` episodes with the cameras, and a setup.json (with policy_hz when given)."""
    folder = tmp_path / name
    folder.mkdir()
    setup = {"scene_changes": {"robot_pos": [-0.7, -0.06, 0.0], "robot_yaw_deg": 20.0},
             "grasp": {"knife_in_eef": np.eye(4).tolist()}}
    if policy_hz is not None:
        setup["args"] = {"policy_hz": policy_hz}
    (folder / "setup.json").write_text(json.dumps(setup))
    paths = []
    for k in range(n):
        paths.append(episode(folder / f"ep_{k:05d}.npz", cams, seed=RNG_SEED + k))
        (folder / f"ep_{k:05d}.json").write_text(json.dumps({"outcome": {"success": True}}))
    accepted = tmp_path / f"{name}_accepted.txt"
    accepted.write_text("\n".join(str(p) for p in paths) + "\n")
    return folder, accepted, paths


# ---- the wire rule (policy_wire.py) ------------------------------------------------------------------------------------------


def test_the_checkpoint_cameras_are_its_image_inputs_minus_the_derived_wrist_history():
    feats = {"observation.state": 1, "observation.images.wrist": 1, "observation.images.top": 1,
             "observation.images.wrist_past": 1, "observation.environment_state": 1}
    assert W.checkpoint_cameras(feats) == ["top", "wrist"]
    assert W.checkpoint_cameras({"observation.state": 1}) == []


def test_a_message_without_a_camera_list_names_front_and_wrist():
    msg = {"front": 1, "wrist": 1}
    assert W.select_cameras(msg, ["front", "wrist"]) == ["front", "wrist"]


def test_a_top_message_names_its_cameras_and_its_checkpoint_takes_them():
    msg = {"top": 1, "wrist": 1, "cameras": ["top", "wrist"]}
    assert W.select_cameras(msg, ["top", "wrist"]) == ["top", "wrist"]


@pytest.mark.parametrize("msg, expected, words", [
    ({"front": 1, "wrist": 1}, ["top", "wrist"], "the checkpoint takes the cameras"),      # an old client, a top checkpoint: no substitute
    ({"top": 1, "wrist": 1}, ["front", "wrist"], r"has no image for \['front'\]"),          # top sent without a list: the default says front
    ({"front": 1, "wrist": 1, "top": 1, "cameras": ["front", "wrist", "top"]}, ["front", "wrist"], "the checkpoint takes"),
    ({"wrist": 1, "cameras": ["top", "wrist"]}, ["top", "wrist"], r"has no image for \['top'\]"),
    ({"top": 1, "wrist": 1, "cameras": ["top", "top"]}, ["top"], "repeats a name"),
    ({"top": 1, "wrist": 1, "cameras": "top"}, ["top", "wrist"], "must be a list"),
])
def test_a_message_that_is_not_the_checkpoints_camera_set_is_refused_with_the_reason(msg, expected, words):
    with pytest.raises(W.CameraError, match=words):
        W.select_cameras(msg, expected)


def test_a_state_only_checkpoint_ignores_the_images_as_it_always_did():
    """A checkpoint with no camera input takes no images: any message is answered, the old clients' front+wrist included."""
    assert W.select_cameras({"front": 1, "wrist": 1}, []) == []
    assert W.select_cameras({"top": 1, "cameras": ["top"]}, []) == []
    assert W.select_cameras({"state": 1}, [], variant="A") == []


def test_dice_variant_b_needs_the_wrist_camera_for_its_history():
    with pytest.raises(W.CameraError, match="wrist"):
        W.select_cameras({"front": 1, "cameras": ["front"]}, ["front"], variant="B")


def test_the_error_reply_is_an_error_and_an_action_is_not():
    reply = W.error_reply("the checkpoint takes the cameras ['top']")
    assert W.error_text(reply) == "the checkpoint takes the cameras ['top']"
    action = W.pack(np.zeros(9, np.float32))
    assert W.error_text(action) is None


def test_pack_and_unpack_keep_the_bytes_and_the_shape():
    a = np.arange(224 * 304 * 3, dtype=np.uint8).reshape(224, 304, 3)
    b = W.unpack(W.pack(a))
    assert b.dtype == a.dtype and b.shape == a.shape and b.tobytes() == a.tobytes()


# ---- the converter's camera and fps rules -----------------------------------------------------------------------------


def test_camera_names_are_the_images_keys_sorted():
    files = ["state", "images_wrist", "cmd", "images_top", "images_front"]
    assert C.camera_names(files) == ["front", "top", "wrist"]


def test_the_top_and_wrist_episodes_have_their_own_sizes(tmp_path):
    _, _, paths = folder_with(tmp_path, "tw", {"top": (224, 304), "wrist": (224, 224)})
    names, sizes = C.episode_images(paths)
    assert names == ["top", "wrist"]
    assert sizes == {"top": (224, 304), "wrist": (224, 224)}


def test_a_requested_subset_keeps_only_those_cameras(tmp_path):
    _, _, paths = folder_with(tmp_path, "fwt", {"front": (224, 224), "wrist": (224, 224), "top": (224, 304)})
    names, sizes = C.episode_images(paths, ["wrist", "top"])
    assert names == ["top", "wrist"] and set(sizes) == {"top", "wrist"}


def test_episodes_with_different_camera_sets_are_refused(tmp_path):
    a = folder_with(tmp_path, "a", {"top": (224, 304), "wrist": (224, 224)})[2][0]
    b = episode(tmp_path / "only_wrist.npz", {"wrist": (224, 224)})
    with pytest.raises(SystemExit, match="one dataset takes one camera set"):
        C.episode_images([a, b])


def test_episodes_whose_camera_changes_size_are_refused(tmp_path):
    a = episode(tmp_path / "a.npz", {"top": (224, 304)})
    b = episode(tmp_path / "b.npz", {"top": (224, 224)})
    with pytest.raises(SystemExit, match="one size per camera"):
        C.episode_images([a, b])


def test_an_unknown_requested_camera_and_an_empty_request_are_refused(tmp_path):
    a = episode(tmp_path / "a.npz", {"front": (224, 224)})
    with pytest.raises(SystemExit, match="do not hold"):
        C.episode_images([a], ["top"])
    with pytest.raises(SystemExit, match="names no camera"):
        C.episode_images([a], [])


def test_the_fps_is_the_policy_hz_of_setup_json(tmp_path):
    _, _, paths = folder_with(tmp_path, "hz", {"front": (224, 224)}, policy_hz=10.0)
    assert C.dataset_fps(paths) == (10, "setup.json")


def test_the_fps_is_setup_jsons_policy_hz_even_when_the_tick_times_say_otherwise(tmp_path):
    _, _, paths = folder_with(tmp_path, "hz5_ticks10", {"front": (224, 224)}, policy_hz=5.0)  # the tick times are 0.1 s apart
    assert C.dataset_fps(paths) == (5, "setup.json")


def test_without_setup_json_the_fps_is_the_spacing_of_the_tick_times(tmp_path):
    p = episode(tmp_path / "ep.npz", {"front": (224, 224)})
    assert C.dataset_fps([p]) == (10, "t")


def test_a_fps_that_differs_from_the_episodes_is_refused(tmp_path):
    _, _, paths = folder_with(tmp_path, "hz5", {"front": (224, 224)}, policy_hz=10.0)
    with pytest.raises(SystemExit, match="--fps 5 differs from the episodes' tick rate 10"):
        C.dataset_fps(paths, 5)
    assert C.dataset_fps(paths, 10) == (10, "setup.json")


def test_a_tick_rate_that_is_not_a_whole_number_is_refused(tmp_path):
    _, _, paths = folder_with(tmp_path, "hz125", {"front": (224, 224)}, policy_hz=12.5)
    with pytest.raises(SystemExit, match="not a whole number"):
        C.dataset_fps(paths)


def test_episodes_recorded_at_two_rates_are_refused(tmp_path):
    _, _, a = folder_with(tmp_path, "r10", {"front": (224, 224)}, policy_hz=10.0)
    _, _, b = folder_with(tmp_path, "r5", {"front": (224, 224)}, policy_hz=5.0)
    with pytest.raises(SystemExit, match="different tick rates"):
        C.dataset_fps(a + b)


def test_features_take_each_camera_at_its_own_size_and_the_old_square_layout_is_unchanged():
    f = C.features("image", {"top": (224, 304), "wrist": (224, 224)})
    assert f["observation.images.top"]["shape"] == (224, 304, 3)
    assert f["observation.images.wrist"]["shape"] == (224, 224, 3)
    old = C.features("image", 224)
    assert set(old) == set(C.features("image", {"front": (224, 224), "wrist": (224, 224)}))
    assert old["observation.images.front"]["shape"] == (224, 224, 3)


# ---- the converters end to end on the fake LeRobot ---------------------------------------------------------------------


def test_the_converter_writes_a_top_and_wrist_dataset_at_the_episodes_sizes_and_rate(tmp_path, fake_lerobot):
    _, accepted, paths = folder_with(tmp_path, "tw_run", {"top": (224, 304), "wrist": (224, 224)}, policy_hz=10.0)
    C.main(["--list", str(accepted), "--root", str(tmp_path / "out"), "--kinds", "image"])
    ds = fake_lerobot.made[-1]
    assert ds.kwargs["fps"] == 10
    assert ds.kwargs["features"]["observation.images.top"]["shape"] == (224, 304, 3)
    assert ds.frames[0]["observation.images.top"].shape == (224, 304, 3)
    assert ds.frames[0]["observation.images.wrist"].shape == (224, 224, 3)
    assert ds.meta.total_episodes == 2 and ds.meta.total_frames == 2 * TICKS


def test_a_run_with_a_wrong_fps_writes_nothing(tmp_path, fake_lerobot):
    _, accepted, _ = folder_with(tmp_path, "bad_fps", {"front": (224, 224), "wrist": (224, 224)}, policy_hz=10.0)
    with pytest.raises(SystemExit, match="--fps 5"):
        C.main(["--list", str(accepted), "--root", str(tmp_path / "out"), "--kinds", "image", "--fps", "5"])
    assert fake_lerobot.made == []


def test_a_mixed_camera_set_writes_nothing(tmp_path, fake_lerobot):
    _, accepted, paths = folder_with(tmp_path, "mixed", {"top": (224, 304), "wrist": (224, 224)}, policy_hz=10.0)
    other = episode(tmp_path / "mixed" / "ep_09999.npz", {"wrist": (224, 224)})
    (tmp_path / "mixed" / "ep_09999.json").write_text(json.dumps({"outcome": {"success": True}}))
    accepted.write_text(accepted.read_text() + str(other) + "\n")
    with pytest.raises(SystemExit, match="one dataset takes one camera set"):
        C.main(["--list", str(accepted), "--root", str(tmp_path / "out"), "--kinds", "image"])
    assert fake_lerobot.made == []


def _robot_folder(tmp_path, name, robot):
    folder = tmp_path / name
    folder.mkdir()
    args = {"policy_hz": 10.0} if robot is None else {"policy_hz": 10.0, "robot": robot}
    (folder / "setup.json").write_text(json.dumps({"args": args}))
    return episode(folder / "ep_00000.npz", {"front": (224, 224)})


def test_the_robot_is_the_one_setup_json_names_and_franka_when_it_names_none(tmp_path):
    assert C.dataset_robot([_robot_folder(tmp_path, "fr", None)]) == "franka"
    assert C.dataset_robot([_robot_folder(tmp_path, "el", "elrobot")]) == "elrobot"


def test_episodes_from_two_robots_are_refused(tmp_path):
    a = _robot_folder(tmp_path, "a", "elrobot")
    b = _robot_folder(tmp_path, "b", "franka")
    with pytest.raises(SystemExit, match="different robots"):
        C.dataset_robot([a, b])


def test_the_converter_writes_the_robot_type_it_read(tmp_path, fake_lerobot):
    folder = tmp_path / "el_run"
    folder.mkdir()
    (folder / "setup.json").write_text(json.dumps({"args": {"policy_hz": 10.0, "robot": "elrobot"}}))
    for k in range(2):
        episode(folder / f"ep_{k:05d}.npz", {"front": (224, 224), "wrist": (224, 224)}, seed=RNG_SEED + k)
        (folder / f"ep_{k:05d}.json").write_text(json.dumps({"outcome": {"success": True}}))
    accepted = tmp_path / "el_accepted.txt"
    accepted.write_text("\n".join(str(folder / f"ep_{k:05d}.npz") for k in range(2)) + "\n")
    C.main(["--list", str(accepted), "--root", str(tmp_path / "out"), "--kinds", "state"])
    assert fake_lerobot.made[-1].kwargs["robot_type"] == "elrobot"


def test_the_state_std_is_the_column_std_and_a_fixed_column_shows_zero():
    rows = [np.array([[1.0, 5.0, 0.0]]), np.array([[3.0, 5.0, 2.0]])]
    std = C.state_std_report(rows)
    assert std[0] == pytest.approx(1.0) and std[1] == pytest.approx(0.0) and std[2] == pytest.approx(1.0)
    assert C.state_std_report([]) is None


# ---- the front-and-wrist path is unchanged --------------------------------------------------------------------------------


def _digest(ds_list):
    """A digest of everything a dataset takes: its create arguments that matter, its features, and every frame in order."""
    h = hashlib.sha256()
    for ds in ds_list:
        h.update(json.dumps({"fps": ds.kwargs["fps"], "features": ds.kwargs["features"], "use_videos": ds.kwargs["use_videos"]},
                            sort_keys=True, default=str).encode())
        for frame in ds.frames:
            for key in sorted(frame):
                value = frame[key]
                h.update(key.encode())
                if isinstance(value, np.ndarray):
                    h.update(str((value.dtype.str, value.shape)).encode())
                    h.update(np.ascontiguousarray(value).tobytes())
                else:
                    h.update(repr(value).encode())
    return h.hexdigest()


def test_the_front_and_wrist_frames_are_the_stored_arrays_byte_for_byte(tmp_path, fake_lerobot):
    _, accepted, paths = folder_with(tmp_path, "fw", {"front": (224, 224), "wrist": (224, 224)}, policy_hz=10.0)
    C.main(["--list", str(accepted), "--root", str(tmp_path / "out"), "--kinds", "image"])
    frames = fake_lerobot.made[-1].frames
    z = [np.load(p) for p in paths]
    i = 0
    for archive in z:
        front, wrist = archive["images_front"], archive["images_wrist"]
        for t in range(TICKS):
            assert frames[i]["observation.images.front"].tobytes() == front[t].tobytes()
            assert frames[i]["observation.images.wrist"].tobytes() == wrist[t].tobytes()
            i += 1


def test_the_front_and_wrist_dataset_matches_the_digest_of_the_converter_before_this_change(tmp_path, fake_lerobot):
    _, accepted, _ = folder_with(tmp_path, "golden", {"front": (224, 224), "wrist": (224, 224)}, policy_hz=10.0)
    C.main(["--list", str(accepted), "--root", str(tmp_path / "out"), "--kinds", "state", "image"])
    assert _digest(fake_lerobot.made) == GOLDEN_FRONT_WRIST


# ---- dicing: the variants take the same cameras ------------------------------------------------------------------------


def test_dice_variant_b_adds_the_history_frame_at_the_wrist_size(tmp_path):
    sizes = {"top": (224, 304), "wrist": (224, 224)}
    f = D.features("B", sizes)
    assert f["observation.images.wrist_past"]["shape"] == (224, 224, 3)
    assert f["observation.images.top"]["shape"] == (224, 304, 3)
    assert "observation.images.wrist_past" not in D.features("A", sizes)


def test_dice_with_top_and_wrist_writes_each_camera_at_its_size(tmp_path, fake_lerobot, monkeypatch):
    _, accepted, _ = folder_with(tmp_path, "dice_tw", {"top": (224, 304), "wrist": (224, 224)}, policy_hz=10.0)
    monkeypatch.setattr(sys, "argv", ["dice_to_lerobot.py", "--list", str(accepted), "--root", str(tmp_path / "out"),
                                      "--variant", "B", "--skip-ticks", "0"])
    D.main()
    ds = fake_lerobot.made[-1]
    assert ds.kwargs["features"]["observation.images.wrist_past"]["shape"] == (224, 224, 3)
    assert ds.frames[-1]["observation.images.top"].shape == (224, 304, 3)
    assert ds.frames[-1]["observation.images.wrist_past"].shape == (224, 224, 3)


def test_dice_takes_the_tick_rate_of_its_episodes_and_refuses_another_fps(tmp_path, fake_lerobot, monkeypatch):
    _, accepted, _ = folder_with(tmp_path, "dice_hz5", {"front": (224, 224), "wrist": (224, 224)}, policy_hz=5.0)
    monkeypatch.setattr(sys, "argv", ["dice_to_lerobot.py", "--list", str(accepted), "--root", str(tmp_path / "out"), "--variant", "A"])
    D.main()
    assert fake_lerobot.made[-1].kwargs["fps"] == 5
    monkeypatch.setattr(sys, "argv", ["dice_to_lerobot.py", "--list", str(accepted), "--root", str(tmp_path / "out2"),
                                      "--variant", "A", "--fps", "10"])
    n = len(fake_lerobot.made)
    with pytest.raises(SystemExit, match="--fps 10 differs"):
        D.main()
    assert len(fake_lerobot.made) == n


def test_dice_variant_b_refuses_episodes_without_the_wrist_camera(tmp_path, fake_lerobot, monkeypatch):
    _, accepted, _ = folder_with(tmp_path, "dice_top", {"top": (224, 304)}, policy_hz=10.0)
    monkeypatch.setattr(sys, "argv", ["dice_to_lerobot.py", "--list", str(accepted), "--root", str(tmp_path / "out"),
                                      "--variant", "B"])
    with pytest.raises(SystemExit, match="wrist camera"):
        D.main()
    assert fake_lerobot.made == []


# ---- the selection sheet and the server check --------------------------------------------------------------------------


@pytest.mark.parametrize("files, expected", [
    (["images_front", "images_wrist"], "front"),
    (["images_top", "images_wrist"], "top"),
    (["images_wrist"], "wrist"),
])
def test_the_sheet_shows_the_first_camera_the_episode_holds(files, expected):
    assert SD.sheet_camera(files) == expected


def test_the_sheet_refuses_an_episode_with_no_camera():
    with pytest.raises(SystemExit, match="no camera for the sheet"):
        SD.sheet_camera(["state", "cmd"])


def test_the_server_check_camera_argument_reads_name_and_size():
    assert SC.parse_camera("top=224x304") == ("top", (224, 304))
    with pytest.raises(Exception):
        SC.parse_camera("top224x304")
