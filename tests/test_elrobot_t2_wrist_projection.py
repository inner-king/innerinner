# SPDX-License-Identifier: Apache-2.0
"""The wrist cameras' pose chain, from the pinned mount file to the pixel (scripts/elrobot/twoarm: wrist_mount, episode_t2.py).

The runner puts each wrist camera where the mount says (world_pose → quaternion → camera orientation) and the projection (project) is the one
research 1 used for the accepted camera (real_sq34_nv_lens10mm). The projection code is identical in both (wrist_mount.py of codelead-elrobot-import,
sha256 d19ca93253e5…, line 79; the same bytes as this tree's). So the links tested here are the ones that could differ:

1. the loaded left and right T_G_cam are the candidate's t_G and R_G, to 1e-12, without transposition;
2. the quaternion world_pose returns (xyzw) turns back into the rotation it was built from (G_rot @ R_G_cam);
3. the pixel of the same world point, through the runner's chain and through research 1's formula (eye = G + R @ t_G, R_cam = R @ R_G), agrees within
   0.5 px, and the point is in the frame (0 to 224);
4. the focal length is the draft's: IMG × FRONT_FOCAL_MM / 20.9950008392334 (the horizontal aperture of the wrist camera, as read from the simulator
   at run time; the value is the one the draft uses in this tree).

Not checked here: how OmniGibson reads the camera axes from the quaternion (the −z convention). That is confirmed by the first V1 run's wrist
pictures (7b), not on the CPU.
"""

import ast, os
import hashlib
import json
import sys
from pathlib import Path
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
COPY = TWOARM / "episode_t2.py"
CANDIDATES = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/wrist_mounts_real_sq34_20261114/extra_candidates_sq34_nv.json'))
CANDIDATES_SHA256 = "0460b242d41fe4d30868af60e5fdc44c65b32f6930e89790b0c4918e5166e94c"
CANDIDATE = "real_sq34_nv_lens10mm"
APERTURE_MM = 20.9950008392334  # the wrist camera's horizontal aperture (the draft reads it from the simulator; this is the value in this tree)
TOL_PX = 0.5
TOL_POSE = 1e-12


def _draft_constant(name):
    for node in ast.parse(COPY.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return SL.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level constant of the draft")


def _candidate(side):
    data = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    for entry in data[side]:
        if entry["name"] == CANDIDATE:
            return np.asarray(entry["t_G"], float), np.asarray(entry["R_G"], float)
    raise AssertionError(f"{CANDIDATE} is not an entry of {side} in {CANDIDATES}")


def _focal():
    return _draft_constant("IMG") * _draft_constant("FRONT_FOCAL_MM") / APERTURE_MM


@pytest.fixture(scope="module")
def mounts():
    import wrist_mount as wm
    path = _draft_constant("WRIST_MOUNT_PATH")
    sha = _draft_constant("WRIST_MOUNT_SHA256")
    return wm.load_pinned_fixed_mounts(path, sha)


@pytest.fixture(scope="module")
def tick():
    """The plan's R3b middle tick (corner 64, top): the two arms' Gripper_Base poses in the kitchen, the knife's lowest blade point, and a table point."""
    import elrobot_kin
    import plan_gap
    import t2_knife_path as KP
    import t2_kitchen
    import t2_layout as L
    import t2_runtime
    rows, names = L.load_plan_rows(64, "top")
    rows = np.asarray(rows, float)
    r3b = [i for i, n in enumerate(names) if n == "R3b"]
    row = rows[r3b[len(r3b) // 2]]
    PL, PR, K = plan_gap.arm_poses_and_knife(elrobot_kin.Robot(), row, KP.load_t_knife())
    rig = t2_runtime.RigKitchen.from_cart(json.loads(t2_kitchen.CART_FILE.read_bytes()))

    def kitchen(T):
        T2 = np.array(T, float).copy()
        T2[:3, 3] = rig.point(T2[:3, 3])
        return T2

    gl, gr, K_k = kitchen(PL["Gripper_Base_v1_1"]), kitchen(PR["Gripper_Base_v1_1"]), kitchen(K)
    # the left camera's target is the knife's edge midpoint: the draft aims it at cut_world = Gripper x T_G_KNIFE x [KNIFE_EDGE_X, 0, 0, 1]
    # (episode_t2.py, the cut point), so that point is the one in its view. The lowest blade sample was tried first and projects outside the
    # frame at this tick (u = 257.5 px), so it is not the target: the test follows the draft's aim, not a point chosen to be in view.
    import arm_ik
    tip = (K_k @ np.array([arm_ik.KNIFE_EDGE_X, 0.0, 0.0, 1.0]))[:3]
    table = rig.point(np.array([0.0, 0.18, -0.06]))  # the board centre on its top (the right camera's target; draft BOARD_CENTRE)
    return {"left": (gl, tip), "right": (gr, table)}


def test_the_draft_pins_the_chosen_mount_file_and_the_candidate_file_is_the_pinned_one():
    assert _draft_constant("WRIST_MOUNT_PATH").endswith("/wrist_mounts_real_sq34_20261114/wrist_mounts.json")
    assert _draft_constant("WRIST_MOUNT_SHA256") == "0819a558d362ef0d655a5ac92199af1444ac64ce224d2d76f22cfbd3441dd4ef"
    assert hashlib.sha256(CANDIDATES.read_bytes()).hexdigest() == CANDIDATES_SHA256


def test_the_focal_length_is_the_drafts_formula_at_the_wrist_aperture():
    assert _draft_constant("IMG") == 224 and _draft_constant("FRONT_FOCAL_MM") == 24.0
    assert _focal() == pytest.approx(256.06095666135235, abs=1e-9)


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_loaded_t_g_cam_is_the_candidates_t_g_and_r_g_to_1e12_without_transposition(mounts, side):
    t_c, R_c = _candidate(side)
    mount = mounts[side]
    assert np.max(np.abs(np.asarray(mount["t_G_cam"], float) - t_c)) <= TOL_POSE
    assert np.max(np.abs(np.asarray(mount["R_G_cam"], float) - R_c)) <= TOL_POSE


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_quaternion_from_world_pose_turns_back_into_g_rot_times_r_g_cam(mounts, tick, side):
    import wrist_mount as wm
    Gb, _target = tick[side]
    G, R = Gb[:3, 3], Gb[:3, :3]
    pos, quat = wm.world_pose(G, R, mounts[side])
    assert np.max(np.abs(pos - (G + R @ mounts[side]["t_G_cam"]))) <= TOL_POSE
    assert np.max(np.abs(Rot.from_quat(quat).as_matrix() - R @ mounts[side]["R_G_cam"])) <= TOL_POSE  # xyzw, the order OmniGibson takes


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_runner_chain_and_research_1s_formula_put_the_same_world_point_on_the_same_pixel(mounts, tick, side):
    import wrist_mount as wm
    Gb, target = tick[side]
    G, R = Gb[:3, 3], Gb[:3, :3]
    F, C = _focal(), _draft_constant("IMG") / 2.0
    # the runner: world_pose, the quaternion, the camera orientation the simulator is given, the projection
    pos, quat = wm.world_pose(G, R, mounts[side])
    R_cam_runner = Rot.from_quat(quat).as_matrix()
    uv_runner = wm.project(target, pos, R_cam_runner, F, C, C)
    # research 1: eye = G + R @ t_G, R_cam = R @ R_G, the same projection
    t_c, R_c = _candidate(side)
    uv_research = wm.project(target, G + R @ t_c, R @ R_c, F, C, C)
    assert uv_runner is not None and uv_research is not None, "the target is behind the camera"
    assert np.max(np.abs(np.asarray(uv_runner) - np.asarray(uv_research))) <= TOL_PX, (uv_runner, uv_research)
    u, v = uv_runner
    assert 0.0 <= u <= _draft_constant("IMG") and 0.0 <= v <= _draft_constant("IMG"), (u, v)
