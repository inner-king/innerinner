"""ElRobot 기구학·팔/칼 가우시안 도우미 (12-08, 두부 합성).

팀원(이해찬) 코드 `third_party/arm_viewer_20261208/`(드라이브 code/*.zip 을 푼 것, git 제외)를 가져다 쓴다:
- MuJoCo 모델 `elrobot_mujoco/elrobot.xml`, 집게 링크 `Gripper_Base_v1_1`
- `synth/arm_gs.py` ArmGaussians(팔 표면 → 납작한 가우시안), ik_link(링크 자세 → 관절 7개)
- `synth/tofu_cut_gs.py` knife_gaussians(칼 → 가우시안), `vworld/world.py` KNIFE(쥐는 자세)
팀원 `robot_step.Kin` 은 calibrations/.active 파일이 없어 import 가 안 되므로 같은 일을 하는 Kin 을 여기 둔다.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party/arm_viewer_20261208"
AV = TP / "arm_viewer"
DRIVE = ROOT / "data/team_drive/8DoF_tofu_cut_20261208"
sys.path.insert(0, str(AV / "synth")); sys.path.insert(0, str(AV))
MJCF = TP / "elrobot_mujoco/elrobot.xml"
LINK = "Gripper_Base_v1_1"

from arm_gs import ArmGaussians, ik_link  # noqa: E402
from tofu_cut_gs import knife_gaussians, flat_covars, STEEL_RGB, HANDLE_RGB  # noqa: E402
from vworld.world import KNIFE as KNIFE_MODEL, TCP  # noqa: E402

# 실제 칼(12-08 knife_measure.json): 칼날 24.5 cm, 칼날 높이는 뒤꿈치 쪽 약 5 cm 에서 끝으로 갈수록 낮아짐(14.7 cm 4.5, 20.5 cm 2.9).
# 팀원 모델(17×4 cm)을 이 값으로 바꾼다. 손잡이·쥐는 자리(TCP 기준)는 팀원 모델 그대로.
KNIFE = copy.deepcopy(KNIFE_MODEL)
KNIFE["blade"]["len"] = 0.245
KNIFE["blade"]["h"] = 0.050


def knife_origin(K=KNIFE):
    """뒤꿈치 칼날 끝(칼 좌표 원점)의 링크 좌표: world.py KNIFE_ORIGIN 과 같은 식"""
    return np.array([TCP[0], TCP[1] + K["blade"]["h"] - K["spine_above_tcp"], TCP[2] + K["handle"]["front"]])


GRASP_R = np.asarray(KNIFE["grasp_R"], float)        # 칼 축(열) = 링크 좌표


class Kin:
    def __init__(self):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(MJCF))
        self.d = mujoco.MjData(self.m)
        self.bid = self.m.body(LINK).id

    def fk(self, q7):
        self.d.qpos[:] = 0
        self.d.qpos[:7] = np.asarray(q7, float)[:7]
        self.mj.mj_kinematics(self.m, self.d)
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.bid].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.bid]
        return T


def knife_pose(T_link, K=KNIFE):
    """링크 자세 → 칼 자세 (R 칼 축, p 뒤꿈치 칼날 끝), 로봇 베이스 좌표"""
    R = T_link[:3, :3] @ GRASP_R
    p = T_link[:3, :3] @ knife_origin(K) + T_link[:3, 3]
    return R, p


def link_from_knife(R, p, K=KNIFE):
    T = np.eye(4)
    T[:3, :3] = R @ GRASP_R.T
    T[:3, 3] = p - T[:3, :3] @ knife_origin(K)
    return T


class KnifeGaussians:
    def __init__(self, dev="cuda", K=KNIFE):
        kp, kn, kc, k_in, k_out = knife_gaussians(K)
        self.p = torch.tensor(kp, device=dev)
        self.n = torch.tensor(kn, device=dev)
        self.c = torch.tensor(kc, device=dev, dtype=torch.float32)
        self.cov = torch.tensor(flat_covars(kn, k_in, k_out), device=dev, dtype=torch.float32)
        self.dev = dev

    def __call__(self, R, p):
        Rt = torch.tensor(R, device=self.dev, dtype=torch.float32)
        pt = torch.tensor(p, device=self.dev, dtype=torch.float32)
        means = self.p @ Rt.T + pt
        covs = Rt @ self.cov @ Rt.T
        return means, covs, self.c.clone(), torch.ones(len(means), device=self.dev)


def load_states(name):
    rows = [json.loads(l) for l in open(DRIVE / "recordings" / name / "states.jsonl")]
    t = np.array([r["t"] for r in rows])
    q = np.radians(np.array([r["q_deg"] for r in rows]))
    return t, q, rows


def load_cams():
    return json.load(open(AV / "calibrations/cameras.json"))
