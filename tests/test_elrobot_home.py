# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""--dice-home-saw (2026-12-10): a sawing run's nominal home0 is the saw stroke's own start pose, not the expert stroke's start (pitch 30 deg)
raised 8 cm. Off (the default) it is the same run as before: no setup.json key, the same pose handed to check_home0. On: the pose is
elrobot_home.saw_home0 (pitch --dice-saw-pitch-deg, the food's top + 12 mm, nothing raised), checked on the CPU stub with the v9e files."""

import math, os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "elrobot" / "twoarm")]
import elrobot_home as EH  # noqa: E402

P = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement'))
R = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy'))
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit'))
RULE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/runs/v9c/PEDESTAL_CRITERIA_v9e_ko.md'))
NEEDED = (P / "v9e_robot_base_20261202_142143.json", P / "v9e_tofu_nominal_yaw_20261202_142143.json", P / "RULE_v9b_addendum3_ko.md", RULE, SCENE,
          R / "scenes" / "kitchen_full_f20293.png", P / "topdown_camera_20261128_214129.json")


def _rz_ry(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])


def test_saw_home0_keeps_the_place_and_yaw_sets_the_pitch_and_the_hover_height():
    K = np.eye(4)
    K[:3, :3] = _rz_ry(math.radians(72.6), math.radians(30.0))
    K[:3, 3] = [-0.2, -0.01, 0.0305]
    out = EH.saw_home0(K, top_z_world=0.0455, pitch_deg=3.392)
    assert np.allclose(out[:2, 3], K[:2, 3]) and out[2, 3] == pytest.approx(0.0455 + 0.012)
    assert np.allclose(out[:3, :3], _rz_ry(math.radians(72.6), math.radians(3.392)), atol=1e-12)
    assert np.allclose(out[:3, :3] @ out[:3, :3].T, np.eye(3), atol=1e-12)


def test_saw_home0_is_the_rotation_a_saw_stroke_starts_with():
    """The same pose KnifeTrajectory.saw_stroke has at its start (hover, pitch down), with the yaw and the place of the pose given."""
    from simfoundry.cutting.knife import KnifeTrajectory
    import tofu_og_cut as T

    yaw, pitch = math.radians(-40.0), 3.392
    traj = KnifeTrajectory.saw_stroke(0.1, -0.05, yaw, top_z=0.0455, board_z=0.0105, start_time=0.0, clearance=0.012, board_gap=-1e-3, cycles=2,
                                      pitch_deg=pitch)
    start = T.knife_world(traj.state(0.0)[0], np.eye(4))
    K = np.eye(4)
    K[:3, :3] = _rz_ry(yaw, math.radians(30.0))
    K[:3, 3] = start[:3, 3] + [0.0, 0.0, 0.05]
    out = EH.saw_home0(K, 0.0455, pitch)
    assert np.allclose(out[:3, :3], start[:3, :3], atol=1e-9)
    assert out[2, 3] == pytest.approx(start[2, 3], abs=1e-9), "the hover height of the stroke itself"


def _stub(extra, name, out):
    pytest.importorskip("torch")
    for f in NEEDED:
        if not f.exists():
            pytest.skip(f"{f} is not on this machine")
    import elrobot_onearm as EO
    import onearm_stub_env as OS
    from onearm_generator_harness import Stop, run_to_environment

    cap = {}
    orig = EO.check_home0

    def spy(base, home0, **kw):
        cap["home0"] = np.asarray(home0, float).copy()
        return orig(base, home0, **kw)

    argv = ["--mode", "dice", "--seeds", "0", "1", "--dx", "4.0e-3", "--robot-standoff", "0.6", "--robot-side", "stage14", "--food-on-board",
            "--level-board", "--food-height", "0.023", "--fit-support", "tray", "--clear", "--approach-ang-speed", "0.4", "--dice", "3", "3",
            "--dice-descend", "0.04", "--dice-board-gap-mm", "-1.0", "--knife", "v5b_visual", "--floor-plane-visible", "0", "--skybox", "og",
            "--scene", str(SCENE), "--photo", str(R / "scenes" / "kitchen_full_f20293.png"), "--background", "kitchen_mesh", "--robot", "elrobot",
            "--robot-base-json", str(P / "v9e_robot_base_20261202_142143.json"), "--robot-base-rule", str(RULE), "--tofu-yaw-file",
            str(P / "v9e_tofu_nominal_yaw_20261202_142143.json"), "--tofu-yaw-rule", str(P / "RULE_v9b_addendum3_ko.md"), "--top-camera",
            str(P / "topdown_camera_20261128_214129.json"), "--top-size", "304", "224", "--cameras", "top,wrist", "--out", str(out)] + extra
    EO.check_home0 = spy
    try:
        def env(configs):
            raise Stop()
        try:
            c = run_to_environment(OS.GEN, argv, name=name, environment=env)
            return cap, None, c
        except SystemExit as err:
            return cap, err, None
    finally:
        EO.check_home0 = orig


def test_off_the_pose_is_the_expert_start_raised_and_the_setup_has_no_key(tmp_path):
    cap, err, c = _stub([], "home_off", tmp_path)
    assert err is None, "the v9e base passes check_home0 with the default definition"
    R0 = cap["home0"][:3, :3]
    assert -R0[2, 0] == pytest.approx(0.5), "pitch 30 deg"
    assert "dice_home_saw" not in c["setup_args"]


def test_on_the_pose_is_the_saw_start_and_the_v9e_joints_no_longer_match(tmp_path):
    cap, err, _ = _stub(["--dice-saw-cycles", "2", "--dice-saw-pitch-deg", "3.392", "--dice-home-saw"], "home_on", tmp_path / "a")
    pose = cap["home0"]
    assert -pose[2, 0] == pytest.approx(math.sin(math.radians(3.392)))
    assert err is not None and "q_home0's knife pose misses the nominal home0" in str(err), "v9e's q_home0 is the 30 deg pose's"
    cap2, _, _ = _stub(["--dice-saw-cycles", "2", "--dice-saw-pitch-deg", "3.392"], "home_saw_off", tmp_path / "b")
    assert cap2["home0"][2, 3] > pose[2, 3] + 0.03, "without the option the same run's home is raised (pitch 30)"


def test_refusals(tmp_path, capsys):
    cap, err, _ = _stub(["--dice-home-saw"], "home_no_cycles", tmp_path)
    assert err is not None and "--dice-saw-cycles > 0" in capsys.readouterr().err
