"""3차 시범(pilot3, 2026-11-30) 학습 데이터: 행동 묶음을 '묶음 시작 틱의 손 자리'에 대한 상대 이동으로 바꿔 준다(encoding.py v3).

LeRobotDataset 이 돌려주는 한 샘플 = 지금 틱 t 의 상태(11 칸, 손 자리는 절대 asinh)와 행동 묶음 action[t..t+49](절대 명령, m).
여기서 기준 = 상태의 손 자리를 풀어 낸 값(= 정책 서버가 묶음을 예측할 때 보는 손 자리)으로, 자리 3 칸을 asinh(Δ/s) 로 바꾼다.
회전 두 열은 그대로. 에피소드 끝을 넘는 칸(LeRobot 이 마지막 프레임으로 채우고 action_is_pad 로 표시)도 같은 식 — 손실에서 빠진다.

train_rel.py 가 lerobot 의 데이터셋 객체의 클래스를 이것으로 바꾼다(spawn 일꾼은 이 모듈을 이름으로 불러옴).
통계는 shared_stats.py --rel 이 같은 함수(encoding.actions_to_rel)로 계산한다.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding as E  # noqa: E402


def to_rel(item):
    a = item["action"]
    s = item["observation.state"].numpy()
    s0 = s if s.ndim == 1 else s[-1]
    assert s0.shape[-1] == len(E.STATE_NAMES_V3), f"상태 {s0.shape} — v3 데이터(11 칸)가 아님"
    ref = E.decode_pos(s0[2:5])
    item["action"] = torch.from_numpy(E.actions_to_rel(a.numpy(), ref)).to(a.dtype)
    return item


class RelChunkDataset(LeRobotDataset):
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if isinstance(item, list):
            return [to_rel(x) for x in item]
        return to_rel(item)
