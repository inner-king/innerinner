"""3차 시범(pilot3) 학습 실행기 — lerobot-train 과 같은 인자를 받고, 데이터셋만 상대 이동 행동(rel_dataset.RelChunkDataset)으로 바꿔 돈다.

  python scripts/cutting/adhesion_ablation/train_rel.py --policy.path=lerobot/smolvla_base --dataset.root=Data/adh3/lerobot/adh_A0 …
train_local.sh 가 ENCODING=v3 일 때 lerobot-train 대신 이것을 부른다. 이어 하기(--config_path … --resume=true)도 같은 길로 간다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lerobot.scripts.lerobot_train as T  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from rel_dataset import RelChunkDataset  # noqa: E402

_orig = T.make_train_eval_datasets


def make_rel(cfg):
    ds, ev = _orig(cfg)
    for d in (ds, ev):
        if d is None:
            continue
        if type(d) is not LeRobotDataset:
            raise SystemExit(f"train_rel: 예상한 LeRobotDataset 이 아님 — {type(d)}")
        d.__class__ = RelChunkDataset
    a = ds[0]["action"]
    print(f"[train_rel] 상대 이동 행동 적용: 첫 샘플 action {tuple(a.shape)}, 자리 칸(압축) 처음 {a[0, :3].tolist()} 끝 {a[-1, :3].tolist()}", flush=True)
    return ds, ev


T.make_train_eval_datasets = make_rel

if __name__ == "__main__":
    T.main()
