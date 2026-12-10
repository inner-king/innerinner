# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""--dice-home-saw, the positive side (coordinator 01:3x, research 1's reading): with the option on, the v10 draft base's q_home0 PASSES check_home0 on
the CPU stub, and the pose handed to it is pinned: the food's world top + 0.012 in z, the saw pitch, no raise. Needs the v10 draft's files
(onearm_dice_policy/v10_base_r1/, skipped when they are not on this machine)."""
import glob, os
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "elrobot" / "twoarm")]

V10 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/v10_base_r1'))
P = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement'))
R = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy'))
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit'))
TABLE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/V10_REACH_TABLE_r3.json'))
BOARD_TOP_M = 0.010485558998066781  # the levelled board's top in this scene (the v9e base's board_top_m)


def _files():
    pytest.importorskip("torch")
    bases = sorted(glob.glob(str(V10 / "v10_robot_base_*.json")))
    yaws = sorted(glob.glob(str(V10 / "v10_tofu_nominal_yaw_*.json")))
    need = [TABLE, P / "RULE_v9b_addendum3_ko.md", P / "wrist_mount_real_20261208.json", P / "topdown_camera_20261128_214129.json", SCENE]
    if not bases or not yaws or any(not f.exists() for f in need):
        pytest.skip("the v10 draft's files are not on this machine")
    return bases[-1], yaws[-1]


def _run(extra, tmp_path, name):
    import elrobot_onearm as EO
    import onearm_stub_env as OS
    from onearm_generator_harness import Stop, run_to_environment

    base, yaw = _files()
    cap = {}
    orig = EO.check_home0

    def spy(b, home0, **kw):
        cap["home0"] = np.asarray(home0, float).copy()
        res = orig(b, home0, **kw)
        cap["check"] = res
        return res

    argv = ["--mode", "dice", "--seeds", "5000", "1", "--dice-board-gap-mm", "-1.0", "--dx", "4.0e-3", "--robot-standoff", "0.6", "--robot-side", "stage14",
            "--food-on-board", "--level-board", "--food-footprint-mm", "128", "124", "--food-height", "0.035", "--fit-support", "tray", "--clear",
            "--approach-ang-speed", "0.4", "--dice", "2", "2", "--dice-descend", "0.04", "--dice-saw-cycles", "2", "--dice-saw-pitch-deg", "3.392",
            "--knife", "v7_realfit", "--floor-plane-visible", "0", "--skybox", "og", "--scene", str(SCENE), "--photo",
            str(R / "scenes" / "kitchen_full_f20293.png"), "--background", "kitchen_mesh", "--robot", "elrobot", "--robot-base-json", base,
            "--robot-base-rule", str(TABLE), "--tofu-yaw-file", yaw, "--tofu-yaw-rule", str(P / "RULE_v9b_addendum3_ko.md"), "--top-camera",
            str(P / "topdown_camera_20261128_214129.json"), "--top-size", "304", "224", "--cameras", "top,wrist", "--wrist-mount-json",
            str(P / "wrist_mount_real_20261208.json"), "--wrist-focal-mm", "17.072215", "--out", str(tmp_path / name)] + extra
    EO.check_home0 = spy

    try:
        def env(configs):
            raise Stop()
        try:
            return cap, None, run_to_environment(OS.GEN, argv, name=name, environment=env)
        except SystemExit as err:
            return cap, err, None
    finally:
        EO.check_home0 = orig


def test_on_the_v10_base_passes_check_home0_and_the_pose_is_the_hover_pose(tmp_path):
    cap, err, c = _run(["--dice-home-saw"], tmp_path, "home_on_v10")
    assert err is None, f"the v10 draft's q_home0 must pass check_home0 with --dice-home-saw: {err}"
    assert cap["check"]["diff_mm"] <= 0.1 and cap["check"]["diff_deg"] <= 0.1
    pose = cap["home0"]
    assert pose[2, 3] == pytest.approx(BOARD_TOP_M + 0.035 + 0.012, abs=1e-9), "the food's world top + 12 mm: nothing raised"
    assert -pose[2, 0] == pytest.approx(math.sin(math.radians(3.392)), abs=1e-9), "the saw pitch"
    assert c["setup_args"]["dice_home_saw"] is True


def test_off_the_same_base_is_refused_with_the_raised_pitch_30_pose(tmp_path):
    cap, err, _ = _run([], tmp_path, "home_off_v10")
    assert err is not None and "q_home0's knife pose misses the nominal home0" in str(err)
    assert -cap["home0"][2, 0] == pytest.approx(0.5, abs=1e-9), "pitch 30 deg"
    assert cap["home0"][2, 3] == pytest.approx(BOARD_TOP_M + 0.1, abs=1e-6), "capped at the board's top + z_cap_m (0.1)"
