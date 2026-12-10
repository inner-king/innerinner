# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the camera frame record (scripts/elrobot/twoarm/tofu_record.py, camera_frame_stats; the coordinator's camera rule, with research
3's press_kp20_analysis/v2_accept.py condition 9 and its arithmetic): the strict boundaries (mean 5, standard deviation 10, nearly black share
0.05, channel maximum 5), a frame counted once when several tests fail, the first and last bad tick, the block size's no effect, the inputs
it refuses, and the episodes' own numbers. The episode tests read the tofu episodes outside the repo and skip where those files are absent.
"""

import inspect, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
DATA = Path(__file__).resolve().parent / "data"
sys.path.insert(0, str(TWOARM))
import tofu_record as tr  # noqa: E402

EPISODES = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_episodes'))
CRASH4 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_crashchecks/_crashcheck_4/episode.npz'))
CAMERAS = ("front", "wrist_left", "wrist_right")
KW = dict(black_mean=5.0, flat_std=10.0, occluded_channel_max=5, occluded_fraction=0.05)  # the coordinator's values


def _bright():
    """A textured 20 x 20 frame: half the rows at 100, half at 200 (mean 150, standard deviation 50). Neither black, flat nor occluded."""
    f = np.zeros((20, 20, 3), dtype=np.uint8)
    f[:10] = 100
    f[10:] = 200
    return f


def _stats(*frames):
    return tr.camera_frame_stats({"c": np.stack(frames)}, **KW)["c"]


# ------------------------------------------------------------------------------------------------------------------------ the boundaries
def test_a_mean_of_4_9_is_black_and_a_mean_of_5_0_is_not():
    f49 = np.full((20, 20, 3), 5, dtype=np.uint8)
    f49.reshape(-1)[:120] = 4  # 120 of the 1200 values are 4: the mean is exactly 4.9
    assert f49.astype(float).mean() == pytest.approx(4.9)
    assert _stats(f49)["black"] == 1
    assert _stats(np.full((20, 20, 3), 5, dtype=np.uint8))["black"] == 0  # the mean is exactly 5.0: not below


def test_a_standard_deviation_of_9_9_is_flat_and_10_0_is_not():
    f99 = np.full(300, 100, dtype=np.uint8)
    f99[270:] = 133  # 30 of 300 values at 133: the standard deviation is 33 * sqrt(0.1 * 0.9) = 9.9
    f100 = np.full(300, 100, dtype=np.uint8)
    f100[150:] = 120  # half at 100, half at 120: the standard deviation is exactly 10
    assert _stats(f99.reshape(10, 10, 3))["flat"] == 1
    assert _stats(f100.reshape(10, 10, 3))["flat"] == 0


def _dark_frame(n_dark):
    """A 20 x 20 frame of 200 with n_dark pixels of (0, 0, 0): nearly black pixels, and no other test fails for it."""
    f = np.full((20, 20, 3), 200, dtype=np.uint8)
    f.reshape(-1, 3)[:n_dark] = 0
    return f


def test_a_nearly_black_share_of_0_05_is_not_occluded_and_21_of_400_pixels_is():
    assert _stats(_dark_frame(20))["occluded"] == 0  # the share is exactly 0.05: not above it
    assert _stats(_dark_frame(21))["occluded"] == 1  # 21 / 400 = 0.0525
    assert _stats(_dark_frame(21))["bad_frames"] == 1


def test_a_nearly_black_pixel_has_its_largest_channel_below_5():
    four = _bright()
    four.reshape(-1, 3)[:21] = 4  # (4, 4, 4): the largest channel is 4, below 5
    five = _bright()
    five.reshape(-1, 3)[:21] = [5, 0, 0]  # the largest channel is 5: not nearly black
    assert _stats(four)["occluded"] == 1
    assert _stats(five)["occluded"] == 0


def test_the_largest_nearly_black_share_is_given_to_four_places():
    # 240 pixels: one of them is 1 / 240 = 0.0041666..., which must read as 0.0042 (a 20 x 20 frame's shares are exact to four places already)
    one = np.zeros((15, 16, 3), dtype=np.uint8)
    one[:7] = 100
    one[7:] = 200
    one.reshape(-1, 3)[:1] = 0
    assert _stats(one)["max_dark_fraction"] == 0.0042
    many = _bright()
    many.reshape(-1, 3)[:133] = 0  # 133 of 400 pixels
    assert _stats(many)["max_dark_fraction"] == 0.3325


# ----------------------------------------------------------------------------------------- one frame, several tests, the ticks
def test_a_frame_that_fails_several_tests_counts_once_and_the_ticks_are_the_first_and_last_bad_ones():
    dark = np.zeros((20, 20, 3), dtype=np.uint8)  # black (mean 0), flat (standard deviation 0) and occluded (every pixel nearly black)
    flat = np.full((20, 20, 3), 100, dtype=np.uint8)  # flat only
    stats = tr.camera_frame_stats({"c": np.stack([_bright(), dark, _bright(), flat, _bright()])}, **KW)["c"]
    assert stats["frames"] == 5 and stats["bad_frames"] == 2
    assert stats["black"] == 1 and stats["flat"] == 2 and stats["occluded"] == 1
    assert stats["first_bad_tick"] == 1 and stats["last_bad_tick"] == 3


def test_a_camera_with_no_bad_frame_has_no_bad_tick():
    stats = _stats(_bright(), _bright())
    assert stats["bad_frames"] == 0 and stats["first_bad_tick"] is None and stats["last_bad_tick"] is None


def test_a_camera_with_no_frames_is_all_zero_with_no_bad_tick():
    out = tr.camera_frame_stats({"c": np.zeros((0, 8, 8, 3), dtype=np.uint8)}, **KW)["c"]
    assert out == {"frames": 0, "black": 0, "flat": 0, "occluded": 0, "bad_frames": 0, "first_bad_tick": None, "last_bad_tick": None,
                   "max_dark_fraction": 0.0}


def test_the_block_size_changes_no_frame(monkeypatch):
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(70, 12, 12, 3), dtype=np.uint8)
    frames[5] = 0  # black, flat and occluded
    frames[40] = 3  # black and occluded
    frames[69] = 120  # flat
    results = []
    for block in (1, 7, 32, 500):
        monkeypatch.setattr(tr, "CAMERA_FRAME_BLOCK", block)
        results.append(tr.camera_frame_stats({"c": frames}, **KW)["c"])
    assert all(r == results[0] for r in results)
    assert results[0]["bad_frames"] == 3 and results[0]["first_bad_tick"] == 5 and results[0]["last_bad_tick"] == 69


def test_frames_that_are_not_shaped_t_h_w_3_are_refused():
    with pytest.raises(ValueError, match="shaped"):
        tr.camera_frame_stats({"c": np.zeros((4, 8, 8), dtype=np.uint8)}, **KW)


def test_outcome_facts_passes_the_camera_frames_through_by_keyword_and_defaults_to_none():
    names = [n for n, p in inspect.signature(tr.outcome_facts).parameters.items() if p.kind is inspect.Parameter.KEYWORD_ONLY]
    assert "camera_frames" in names
    base = {n: None for n in names if n != "camera_frames"}
    cams = {"front": {"frames": 1}}
    assert tr.outcome_facts(**base, camera_frames=cams)["camera_frames"] is cams
    assert tr.outcome_facts(**base)["camera_frames"] is None


# ------------------------------------------------------------------------------------------------ the episodes' own numbers (real data)
EPISODE_BAD = [  # the bad frames of each camera, as research 3's v2_accept.py (condition 9) counts them on these episodes
    ("T1_batch20/s3", {"front": 0, "wrist_left": 0, "wrist_right": 0}),
    ("T1_batch20/s11", {"front": 0, "wrist_left": 122, "wrist_right": 0}),
    ("T1_batch20/s2", {"front": 0, "wrist_left": 122, "wrist_right": 0}),
    ("T1_batch20/s1", {"front": 0, "wrist_left": 1, "wrist_right": 0}),
    ("T1_kp80_diag/s7", {"front": 0, "wrist_left": 146, "wrist_right": 0}),
]


@pytest.mark.parametrize("episode, bad", EPISODE_BAD, ids=[e for e, _ in EPISODE_BAD])
def test_an_episodes_own_frames_give_research_3s_bad_frame_counts(episode, bad):
    folder = EPISODES / episode
    if not (folder / "episode.npz").exists():
        pytest.skip(f"{folder}/episode.npz is not on this machine")
    z = np.load(folder / "episode.npz")
    stats = tr.camera_frame_stats({cam: z[f"images_{cam}"] for cam in CAMERAS}, **KW)
    assert {cam: stats[cam]["bad_frames"] for cam in CAMERAS} == bad


def test_crash_check_4s_own_frames_give_the_numbers_the_fixture_records():
    if not CRASH4.exists():
        pytest.skip(f"{CRASH4} is not on this machine")
    z = np.load(CRASH4)
    recorded = json.loads((DATA / "outcome_camera_crashcheck4.json").read_text(encoding="utf-8"))["camera_frames"]
    assert tr.camera_frame_stats({cam: z[f"images_{cam}"] for cam in CAMERAS}, **KW) == recorded
