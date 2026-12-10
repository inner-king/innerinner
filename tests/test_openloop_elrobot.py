# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The open-loop check of an ElRobot ACT checkpoint (policy/openloop_elrobot.py): the evaluation's schedule, the groupings, the frame table
from a dataset's meta files, and the knife height through the runner's own forward kinematics (against the heights a real run measured).
The model itself is not run here (it needs the lerobot env); the functions up to ``main`` are plain numpy."""

import json, os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]

import openloop_elrobot as OL  # noqa: E402

RUNS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/runs'))
RUN = RUNS / "r4c_8a72598_mailbox_gap1p0_seed952"


# ---- the schedule ----

def test_the_schedule_is_a_chunk_every_20_frames_and_its_first_20_actions():
    pairs = OL.schedule_pairs(45)
    assert pairs[0] == (0, 0) and pairs[19] == (0, 19) and pairs[20] == (20, 0)
    assert [p for p in pairs if p[0] == 40] == [(40, k) for k in range(5)], "the last chunk stops where the episode does"
    assert len(pairs) == 45, "every frame is executed once"
    assert OL.schedule_pairs(7) == [(0, k) for k in range(7)]
    assert OL.schedule_pairs(0) == []


def _perfect(n, joints=7, chunk=40, seed=0):
    """Frames whose chunk at every frame is exactly the next ``chunk`` recorded actions: zero error on the right schedule."""
    rng = np.random.default_rng(seed)
    acts = rng.normal(size=(n, joints))
    padded = np.concatenate([acts, np.zeros((chunk, joints))])
    chunks = np.stack([padded[i:i + chunk] for i in range(n)])
    return chunks, acts


def test_a_chunk_that_is_the_following_actions_has_no_error_on_the_schedule_and_the_first_action_too():
    chunks, acts = _perfect(50)
    first, sched, rows = OL.open_loop_errors(chunks, acts, np.zeros(50, int))
    assert np.abs(first).max() == 0.0 and np.abs(sched).max() == 0.0
    assert list(rows) == list(range(50)), "one row for each frame, at the frame it is the error of"


def test_only_the_chunks_the_schedule_executes_count_and_each_episode_starts_its_own_schedule():
    """Chunks are right only at each episode's frames 0, 20, 40, ... (its own, not the dataset's) and garbage elsewhere: the schedule's
    error is zero and the first-action error is not. A schedule of another period or offset would read garbage."""
    chunks, acts = _perfect(70)
    episodes = np.array([0] * 30 + [1] * 40)  # episode 1 starts at frame 30, which is not a multiple of 20
    rng = np.random.default_rng(5)
    for e in (0, 1):
        idx = np.where(episodes == e)[0]
        for s in range(len(idx)):
            if s % 20:
                chunks[idx[s]] = rng.normal(size=chunks[idx[s]].shape)
    first, sched, rows = OL.open_loop_errors(chunks, acts, episodes)
    assert np.abs(sched).max() == 0.0 and np.abs(first).max() > 0.0
    assert np.array_equal(np.sort(rows), np.arange(70))
    off_period, off_rows = OL.open_loop_errors(chunks, acts, episodes, every=10)[1:]
    assert np.abs(off_period).max() > 0.0, "another period reads the garbage chunks"


def test_errors_are_absolute_per_joint_and_the_summary_has_mean_median_p90():
    stats = OL.l1_stats(np.array([[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]]))
    assert stats["n"] == 3 and stats["mean"] == pytest.approx(4.0) and stats["median"] == 4.0
    assert stats["per_joint_mean"] == [3.0, 5.0] and stats["p90"] == pytest.approx(6.0)
    assert OL.l1_stats(np.zeros((0, 7))) == {"n": 0}


def test_group_means_count_and_average_each_group():
    got = OL.group_means(np.array([[1.0], [3.0], [10.0]]), ["a", "a", "pad"])
    assert got == {"a": {"n": 2, "mean": 2.0, "per_joint_mean": [2.0]}, "pad": {"n": 1, "mean": 10.0, "per_joint_mean": [10.0]}}


# ---- the frame table: phases (with the pad), episodes and backgrounds from the dataset's meta ----

def _dataset(tmp_path, ticks=(6, 5), skip=2, pad_to=8):
    ds = tmp_path / "dice_base"
    (ds / "meta").mkdir(parents=True)
    sources, order = {}, []
    for e, n in enumerate(ticks):
        npz = tmp_path / f"ep_{e}.npz"
        steps = np.full((10, 10), np.nan, np.float32)
        steps[:, 7] = 0.01 + e
        np.savez(npz, tick_phase=np.array([f"p{e}_{i}" for i in range(n)]), steps=steps)
        sources[str(e)] = {"npz": str(npz), "npz_sha256": "x", "seed": e, "background": ["mailbox", "droid2"][e], "role": "train"}
        order += [e] * (pad_to - skip)  # an end pad makes every episode pad_to ticks: pad_to - skip frames
    (ds / "meta" / "episode_sources.json").write_text(json.dumps(sources))
    (ds / "meta" / "elrobot_joint_state.json").write_text(json.dumps({"skip_ticks": skip}))
    return ds, order


def test_the_frame_table_names_the_phase_of_each_tick_and_calls_the_ticks_past_the_episode_pad(tmp_path):
    ds, order = _dataset(tmp_path)
    frames, tops = OL.frame_table(ds, order)
    first = [f for f in frames if f["episode"] == 0]
    assert [f["phase"] for f in first] == ["p0_2", "p0_3", "p0_4", "p0_5", "pad", "pad"], "6 real ticks, skip 2: ticks 2-5, then the pad"
    second = [f for f in frames if f["episode"] == 1]
    assert [f["phase"] for f in second] == ["p1_2", "p1_3", "p1_4", "pad", "pad", "pad"]
    assert [f["background"] for f in first][0] == "mailbox" and second[0]["background"] == "droid2"
    assert [f["tick"] for f in first] == list(range(2, 8)) and [f["k"] for f in first] == list(range(6))
    assert tops == {0: pytest.approx(0.01), 1: pytest.approx(1.01)}, "each episode's own board top"


def test_without_an_end_pad_no_frame_is_pad(tmp_path):
    ds, order = _dataset(tmp_path, ticks=(6, 5), skip=2, pad_to=5)  # 3 frames each: ticks 2, 3, 4
    frames, _ = OL.frame_table(ds, order)
    assert OL.PAD not in {f["phase"] for f in frames}


# ---- the knife height ----

def test_the_edge_summary_reports_the_prediction_against_the_record_by_group():
    frames = [{"phase": "stroke", "episode": 0, "background": "mailbox"}, {"phase": "stroke", "episode": 0, "background": "mailbox"},
              {"phase": "pad", "episode": 1, "background": "droid2"}]
    out = OL.edge_summary([5.0, -1.0, 2.0], [4.0, 1.0, 2.5], frames)
    assert out["predicted_min_mm"] == -1.0 and out["recorded_min_mm"] == 1.0 and out["ticks_predicted_below_board"] == 1
    assert out["mean_abs_diff_mm"] == pytest.approx((1 + 2 + 0.5) / 3)
    assert out["by_phase"]["stroke"] == {"n": 2, "predicted_min_mm": -1.0, "recorded_min_mm": 1.0, "mean_abs_diff_mm": 1.5}
    assert out["by_background"]["droid2"]["n"] == 1 and out["by_episode"]["0"]["predicted_min_mm"] == -1.0


def test_the_predicted_height_is_from_the_chunks_first_targets_and_the_recorded_one_from_the_action(monkeypatch):
    seen = []
    monkeypatch.setattr(OL, "edge_height_mm", lambda q, *a: seen.append(np.array(q)) or np.zeros(len(q)))
    chunks = np.arange(2 * 40 * 8, dtype=float).reshape(2, 40, 8)
    actions = -np.arange(2 * 8, dtype=float).reshape(2, 8)
    OL.knife_heights(chunks, actions, np.eye(4), np.eye(4), np.zeros(2))
    assert np.array_equal(seen[0], chunks[:, 0, :7]) and np.array_equal(seen[1], actions[:, :7]), "no joint state is read here at all"


@pytest.mark.skipif(not (RUN / "ep_00952.npz").is_file(), reason="the r4c run is not on this machine")
def test_the_forward_kinematics_height_is_the_height_the_run_measured_at_the_recorded_joint_state():
    """Positive control: the joint state the run recorded at each tick, through this function, is the edge height the runner measured (its
    Run.edge_clearance, the steps' edge_z) at that tick within a millimetre or two. The joint COMMAND is not: it leads the state."""
    pytest.importorskip("scipy")
    import elrobot_onearm as EO

    setup = json.loads((RUN / "setup.json").read_text())
    base_path = Path(setup["args"]["robot_base_json"])
    if not base_path.is_file():
        pytest.skip("the base file is not on this machine")
    base = EO.load_base(base_path)
    base_T, T = EO.base_pose(base["pos_m"], base["yaw_rad"]), EO.load_knife_mount_pinned()["T"]
    z = np.load(RUN / "ep_00952.npz")
    top = float(np.nanmedian(z["steps"][:, 7]))
    heights = OL.edge_height_mm(z["state"][:, :7], base_T, T, top)
    steps = z["steps"]
    at = np.clip(np.searchsorted(steps[:, 0], z["t"]), 0, len(steps) - 1)
    measured = 1e3 * (steps[at, 6] - top)
    assert np.nanmax(np.abs(heights - measured)) < 3.0 and np.nanmean(np.abs(heights - measured)) < 0.5
    by_command = OL.edge_height_mm(z["joint_cmd"][:, :7], base_T, T, top)
    assert np.nanmean(np.abs(by_command - measured)) > 3 * np.nanmean(np.abs(heights - measured)), "the command is not the state"


@pytest.mark.skipif(not (RUN / "ep_00952.npz").is_file(), reason="the r4c run is not on this machine")
def test_a_height_is_above_the_boards_own_top_so_a_taller_top_lowers_every_height():
    pytest.importorskip("scipy")
    import elrobot_onearm as EO

    setup = json.loads((RUN / "setup.json").read_text())
    base = EO.load_base(Path(setup["args"]["robot_base_json"]))
    base_T, T = EO.base_pose(base["pos_m"], base["yaw_rad"]), EO.load_knife_mount_pinned()["T"]
    q = np.load(RUN / "ep_00952.npz")["state"][:3, :7]
    low, high = OL.edge_height_mm(q, base_T, T, 0.0), OL.edge_height_mm(q, base_T, T, 0.010)
    assert np.allclose(low - high, 10.0)
