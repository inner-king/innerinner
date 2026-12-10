# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's joint command per physics step, and its per-joint tracking maximum (for the research 3 request).

What is checked: write_episode_npz writes ``joint_cmd_steps`` (N, 7), one row per physics row, from each row's ``q_cmd`` (the IK answer of
that step, before the target route's feed-forward); a row without ``q_cmd`` (the Franka's) writes no such key; ``joint_track_max_rad`` is the
largest |command - measured| per joint over the rows. Whether the commands are the IK answers of the solves is checked on the real generator by
the positive control (test_onearm_positive_episode.py): its zero and one-step-late mutants of ``q_cmd`` must stop there.
"""

import sys
from pathlib import Path

import numpy as np

from onearm_generator_harness import load_generator

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting")]
import elrobot_onearm as E  # noqa: E402

GEN = load_generator(REPO / "scripts" / "cutting" / "tofu_policy_episodes.py", "gen_joint_cmd_test")


def _rows(n, with_cmd=True):
    rows = []
    for k in range(n):
        row = {"t": 0.01 * k, "phase": "stroke", "fx": 0.0, "fy": 0.0, "fz": 0.0, "clear_mm": 1.0, "pos_err_mm": 0.0,
               "edge_z": 0.0, "top_z": 0.0, "edge_x": 0.0, "edge_y": 0.0}
        for i in range(7):
            row[f"q{i}"] = 0.1 * k + 0.01 * i  # the measured joints after the step
        if with_cmd:
            row["q_cmd"] = [0.1 * k + 0.01 * i + (0.003 if i == 6 else 0.001) * (k + 1) for i in range(7)]  # command ahead of measured
        rows.append(row)
    return rows


def _write(path, rows):
    R = [{"front": np.zeros((224, 224, 3), np.uint8), "wrist": np.zeros((224, 224, 3), np.uint8),
          "state": np.zeros(16, np.float32), "cmd": np.zeros(9, np.float32), "t": r["t"], "phase": r["phase"], "cuts_done": 0}
         for r in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    GEN.write_episode_npz(path, R, rows, [np.eye(4, dtype=np.float32)] * len(rows), np.zeros(7, np.float32), None, None, False)
    return np.load(path)


def test_the_npz_carries_one_joint_command_per_physics_row(tmp_path):
    rows = _rows(5)
    z = _write(tmp_path / "elrobot" / "ep.npz", rows)
    assert "joint_cmd_steps" in z.files and z["joint_cmd_steps"].shape == (5, 7)
    assert z["steps"].shape[0] == z["joint_cmd_steps"].shape[0]  # the same rows as steps
    assert np.allclose(z["joint_cmd_steps"], np.asarray([r["q_cmd"] for r in rows], np.float32))


def test_a_franka_row_without_a_command_writes_no_such_key(tmp_path):
    z = _write(tmp_path / "franka" / "ep.npz", _rows(3, with_cmd=False))
    assert "joint_cmd_steps" not in z.files


def test_the_per_joint_tracking_maximum_is_the_largest_command_minus_measured(tmp_path):
    rows = _rows(6)
    expected = np.zeros(7)
    for r in rows:
        expected = np.maximum(expected, np.abs(np.asarray(r["q_cmd"]) - np.asarray([r[f"q{i}"] for i in range(7)])))
    assert np.allclose(E.joint_track_max_rad(rows), expected)
    assert E.joint_track_max_rad(rows)[6] > E.joint_track_max_rad(rows)[0]  # the joint with the larger lag shows it


def test_an_empty_episode_has_zero_tracking_maximum():
    assert np.allclose(E.joint_track_max_rad([]), np.zeros(7))
