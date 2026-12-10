# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's joint action: the arm's one branch that takes seven joints instead of solving a hand target, the joint command each
policy tick records, and the training script that learns it (CODER_BRIEF_3a r2, items 1, 2 and 4).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]

TRAIN = REPO / "scripts" / "cutting" / "policy" / "train_dice.sh"


# ---- the arm's branch ----

@pytest.fixture
def arm(monkeypatch):
    """An ElRobotArm without the simulator (its drive is not called by action), with every solve it asks for."""
    EO = pytest.importorskip("elrobot_onearm")
    if not EO.arm_ik.elrobot_kin.URDF.is_file():
        pytest.skip("the ElRobot's URDF is not on this machine")
    a = EO.ElRobotArm.__new__(EO.ElRobotArm)
    a.base = EO.base_pose([-0.27, -0.18, 0.0853], -0.18)
    a.kin = EO._kin()
    a.q_prev, a.q_last, a.last_residual, a.joint_command = np.zeros(7), None, None, None
    a.max_residual_mm, a.max_residual_rad = 0.0, 0.0
    a.residuals_mm, a.residuals_rad, a.solve_iterations = [], [], []
    starts = []
    real = EO.solve_tool_pose

    def solve(q_start, base, E):
        starts.append(np.array(q_start, dtype=float))
        return real(q_start, base, E)

    monkeypatch.setattr(EO, "solve_tool_pose", solve)
    a.starts = starts
    return a


Q = np.array([0.1, -0.4, 0.2, 0.9, -0.1, 0.5, 0.3])


def test_a_commanded_step_returns_those_joints_without_a_solve(arm):
    arm.command_joints(Q)
    E_elsewhere = arm.hand_pose(Q + 0.2)  # the hand target of the step is not read
    out = arm.action(E_elsewhere)
    assert np.array_equal(out["q"], Q) and arm.starts == [] and arm.residuals_mm == [] and arm.last_residual is None
    assert np.array_equal(arm.q_last, Q) and np.array_equal(arm.q_prev, Q)


def test_the_command_is_one_step_and_the_next_solve_starts_from_it(arm):
    arm.command_joints(Q)
    arm.action(np.eye(4))
    out = arm.action(arm.hand_pose(Q))
    assert len(arm.starts) == 1 and np.array_equal(arm.starts[0], Q)
    assert np.allclose(out["q"], Q, atol=1e-6) and len(arm.residuals_mm) == 1 and arm.last_residual is not None


def test_the_command_is_copied_and_checked(arm):
    q = Q.copy()
    arm.command_joints(q)
    q += 1.0
    assert np.array_equal(arm.action(np.eye(4))["q"], Q)
    for bad in (Q[:6], np.append(Q, 0.0), np.where(np.arange(7) == 2, np.nan, Q)):
        with pytest.raises(ValueError, match="7 finite angles"):
            arm.command_joints(bad)


def test_the_hand_pose_of_the_joints_is_the_pose_the_solve_inverts(arm):
    import elrobot_onearm as EO

    q, mm, rad, _ = EO.solve_tool_pose(Q + 0.05, arm.base, arm.hand_pose(Q))
    assert mm < 0.01 and rad < 1e-4
    assert np.allclose(arm.hand_pose(q)[:3, 3], arm.hand_pose(Q)[:3, 3], atol=1e-5)


# ---- the tick's joint command ----

def test_each_ticks_joint_command_is_the_command_of_the_step_that_took_the_tick(tmp_path):
    """joint_cmd[i] is joint_cmd_steps at the step the tick was taken in, the last step before tick i+1's steps: the action of tick i
    is joint_cmd[i+1] (the pose commanded at tick i+1 in the Franka's convention)."""
    pytest.importorskip("torch")
    import onearm_stub_env as OS
    from test_onearm_elrobot_generator import SCENE
    from test_onearm_positive_episode import STUB_LIFT_M, _argv_one_episode, _base_file

    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")
    base = _base_file(tmp_path / "base", STUB_LIFT_M)
    cap = OS.run_to_episode(_argv_one_episode(tmp_path / "out", base), name="gen_joint_cmd")
    z = np.load(cap["npz"])
    ticks, steps = z["t"], z["steps"][:, 0]
    assert z["joint_cmd"].shape == (len(ticks), 7) and z["joint_cmd"].dtype == np.float32
    at = [int(np.flatnonzero(steps == np.float32(t))[0]) for t in ticks]
    assert np.array_equal(z["joint_cmd"], z["joint_cmd_steps"][at])
    assert np.ptp(z["joint_cmd"], axis=0).max() > 0.01, "the premise: the command moves, so a wrong tick would differ"
    assert not np.array_equal(z["joint_cmd"][1:], z["joint_cmd_steps"][at][:-1])


def test_an_arm_without_a_joint_command_records_no_key():
    """The Franka's arm keeps no joint command: its ticks, and so its episodes, are as before."""
    pytest.importorskip("torch")
    import tofu_policy_episodes as GEN

    cam = SimpleNamespace(get_obs=lambda: ({"rgb": np.zeros((4, 4, 3), np.uint8)}, {}), set_position_orientation=lambda **kw: None)
    for q_last in (None, "absent"):
        run = GEN.EpisodeRun.__new__(GEN.EpisodeRun)
        arm = SimpleNamespace(eef=lambda: np.eye(4), base_inv=np.eye(4), joints=lambda: np.zeros(7), fingers=lambda: np.zeros(2))
        if q_last is None:
            arm.q_last = None
        run.cams, run.arm, run.cam_names = {"wrist": cam}, arm, ("wrist",)
        run.wrist_offset, run.cmd, run.points, run.probe = np.eye(4), np.eye(4), None, None
        run.og = SimpleNamespace(sim=SimpleNamespace(render=lambda: None))
        run.rec, run.frame_times, run.overview = [], [], []
        run.k, run.dt, run.phase, run.cuts_done = 0, 0.1, "policy", lambda: 0
        assert "joint_cmd" not in run.capture()
    run.arm.q_last = np.arange(7.0)
    tick = run.capture()
    assert tick["joint_cmd"].dtype == np.float32 and np.array_equal(tick["joint_cmd"], np.arange(7.0, dtype=np.float32))
    run.arm.q_last += 1.0
    assert np.array_equal(tick["joint_cmd"], np.arange(7.0, dtype=np.float32)), "the tick keeps its own copy"


# ---- the training script ----

def _train(tmp_path, env=None, args=("base", "t1", "ds", "10", "2")):
    """Runs train_dice.sh with a fake lerobot-train and a fake rm first on PATH: nothing is removed or trained; both log."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    for name in ("rm", "lerobot-train"):
        (bin_ / name).write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "{tmp_path}/{name}.args"\n')
        (bin_ / name).chmod(0o755)
    full = {"PATH": f"{bin_}:/usr/bin:/bin", "LEROBOT_BIN": str(bin_), "HOME": str(tmp_path), **(env or {})}
    res = subprocess.run([shutil.which("bash") or "/bin/bash", str(TRAIN), *args], env=full, cwd=tmp_path, capture_output=True, text=True)
    read = lambda n: (tmp_path / n).read_text().splitlines() if (tmp_path / n).exists() else None  # noqa: E731
    return res, read("rm.args"), read("lerobot-train.args")


def test_the_device_the_binaries_and_the_root_come_from_the_environment(tmp_path):
    out = tmp_path / "runs"
    out.mkdir()
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out), "POLICY_DEVICE": "cpu"})
    assert res.returncode == 0, res.stderr
    assert rm is None, "nothing is removed"
    assert "--policy.device=cpu" in train and f"--output_dir={out}/train/act_dicebaset1" in train
    assert "--dataset.root=ds/dice_base" in train
    assert (out / "train_dicebaset1.log").read_text().startswith("TRAIN-dicebaset1-DONE rc=0")


def test_without_the_variables_the_colab_values_hold(tmp_path):
    out = tmp_path / "runs"
    out.mkdir()
    _, _, train = _train(tmp_path, {"OUT_ROOT": str(out)})  # the device's default; the root's is below
    assert "--policy.device=cuda" in train
    text = TRAIN.read_text()  # the default root is not tried: without /content nothing runs (the log cannot be written there)
    assert 'O=${OUT_ROOT-/content}' in text and 'RUN_DIR="$O/train/act_dice$variant$tag"' in text
    assert "B=${LEROBOT_BIN:-/root/miniforge3/envs/lerobot/bin}" in text


@pytest.mark.parametrize("root", ["", "/", "//", "/.", "/tmp/.."])
def test_a_root_that_is_empty_or_the_filesystem_root_is_refused_before_any_removal(tmp_path, root):
    res, rm, train = _train(tmp_path, {"OUT_ROOT": root})
    assert res.returncode == 2 and "refused" in res.stderr and rm is None and train is None


@pytest.mark.parametrize("variant, tag", [("base", "/../../x"), ("base", ".."), ("A", "a b"), ("base", "x/y")])
def test_a_variant_or_tag_that_could_leave_train_is_refused_before_any_removal(tmp_path, variant, tag):
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(tmp_path)}, args=(variant, tag, "ds", "10", "2"))
    assert res.returncode == 2 and "refused" in res.stderr and rm is None and train is None


def test_an_output_root_that_does_not_exist_is_made_and_the_log_is_written(tmp_path):
    """A fresh machine's OUT_ROOT: the log redirect failed before, and nothing trained."""
    out = tmp_path / "fresh" / "dice_runs"
    assert not out.exists()
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out)})
    assert res.returncode == 0, res.stderr
    assert out.is_dir() and train is not None, "the training command ran"
    assert (out / "train_dicebaset1.log").read_text().startswith("TRAIN-dicebaset1-DONE rc=0")
    assert rm is None


def test_a_refused_root_or_name_makes_no_folder(tmp_path):
    out = tmp_path / "never"
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out)}, args=("base", "x/y", "ds", "10", "2"))
    assert res.returncode == 2 and not out.exists() and rm is None and train is None
    for root in ("", "/"):
        res, rm, train = _train(tmp_path, {"OUT_ROOT": root})
        assert res.returncode == 2 and "refused" in res.stderr and rm is None and train is None


def test_the_folder_is_made_after_the_refusals_and_nothing_is_removed():
    text = TRAIN.read_text()
    lines = text.splitlines()
    first = lambda needle: next(i for i, line in enumerate(lines) if needle in line)  # noqa: E731
    assert first("is empty or /: refused") < first("take letters, digits") < first("exists: a new run takes a new tag") < first('mkdir -p -- "$O"')
    assert "rm " not in text.replace("# ", "") and "rm -rf" not in text


def test_a_run_folder_that_exists_is_refused_and_kept(tmp_path):
    out = tmp_path / "runs"
    ck = out / "train" / "act_dicebaset1" / "checkpoints" / "000005"
    ck.mkdir(parents=True)
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out)})
    assert res.returncode == 2 and "exists" in res.stderr and "continue_dice.sh" in res.stderr
    assert rm is None and train is None and ck.is_dir(), "nothing removed or trained"
    assert not (out / "train_dicebaset1.log").exists(), "nor the log truncated"


def test_the_save_period_is_10000_by_default_set_by_save_freq_and_never_an_argument(tmp_path):
    def fresh(name, env, args=("base", "t1", "ds", "10", "2")):  # each call its own folder: the fake binaries append to their files
        d = tmp_path / name
        d.mkdir()
        return _train(d, {"OUT_ROOT": str(d / "runs"), **env}, args=args)

    _, _, train = fresh("default", {})
    assert "--save_freq=10000" in train and sum(a.startswith("--save_freq") for a in train) == 1
    _, _, train = fresh("three", {"SAVE_FREQ": "3"})
    assert "--save_freq=3" in train and sum(a.startswith("--save_freq") for a in train) == 1
    for i, bad in enumerate(("0", "-5", "5k", "1.5")):
        res, _, train = fresh(f"bad{i}", {"SAVE_FREQ": bad})
        assert res.returncode == 2 and "SAVE_FREQ" in res.stderr and train is None, bad
    for i, extra in enumerate(("--save_freq=10", "--save_freq")):
        res, _, train = fresh(f"arg{i}", {}, args=("base", "t1", "ds", "10", "2", extra))
        assert res.returncode == 2 and "SAVE_FREQ" in res.stderr and train is None, extra


def _smoke_dataset(tmp_path, folder="ds"):
    meta = tmp_path / folder / "dice_base" / "meta"
    meta.mkdir(parents=True)
    (meta / "smoke.json").write_text('{"smoke": true, "selections": [], "episodes": 0}')


def test_a_dataset_marked_smoke_is_refused_unless_the_s1_variable_says_so(tmp_path):
    _smoke_dataset(tmp_path)
    out = tmp_path / "runs"
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out)})
    assert res.returncode == 2 and "smoke" in res.stderr and "ALLOW_SMOKE=1" in res.stderr
    assert rm is None and train is None and not out.exists(), "nothing removed, trained or made"
    for value in ("0", "", "yes", "true"):
        res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out), "ALLOW_SMOKE": value})
        assert res.returncode == 2 and train is None, value


def test_allow_smoke_trains_a_smoke_dataset_and_the_log_says_so_on_its_first_line(tmp_path):
    _smoke_dataset(tmp_path)
    out = tmp_path / "runs"
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out), "ALLOW_SMOKE": "1"})
    assert res.returncode == 0, res.stderr
    assert train is not None
    lines = (out / "train_dicebaset1.log").read_text().splitlines()
    assert lines[0].startswith("ALLOW_SMOKE=1:") and "smoke dataset" in lines[0] and lines[-1].startswith("TRAIN-dicebaset1-DONE rc=0")


def test_it_is_the_file_that_marks_the_dataset_not_the_folders_name(tmp_path):
    out = tmp_path / "runs"
    (tmp_path / "ds_smoke" / "dice_base" / "meta").mkdir(parents=True)
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out)}, args=("base", "t1", "ds_smoke", "10", "2"))
    assert res.returncode == 0 and train is not None, "a folder named smoke without the file is a normal dataset"
    assert not (out / "train_dicebaset1.log").read_text().startswith("ALLOW_SMOKE")
    _smoke_dataset(tmp_path, folder="plain")
    res, rm, train = _train(tmp_path, {"OUT_ROOT": str(tmp_path / "runs2")}, args=("base", "t1", "plain", "10", "2"))
    assert res.returncode == 2, "the file in a plainly named folder is refused"


def test_the_script_parses():
    subprocess.run(["bash", "-n", str(TRAIN)], check=True, env=dict(os.environ))


def test_a_holdout_dataset_is_never_trained_on_and_no_variable_lets_it(tmp_path):
    meta = tmp_path / "ds" / "dice_base" / "meta"
    meta.mkdir(parents=True)
    (meta / "holdout.json").write_text('{"holdout": true}')
    out = tmp_path / "runs"
    for env in ({}, {"ALLOW_SMOKE": "1"}, {"ALLOW_HOLDOUT": "1"}):
        res, rm, train = _train(tmp_path, {"OUT_ROOT": str(out), **env})
        assert res.returncode == 2 and "holdout dataset is never trained on" in res.stderr and train is None, env
    assert not out.exists()
