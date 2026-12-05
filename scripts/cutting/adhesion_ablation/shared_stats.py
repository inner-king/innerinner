"""판(A0·A1…)들의 상태·행동 정규화 통계를 하나로 — 모든 판 프레임을 합쳐 계산해 각 데이터셋 meta/stats.json 에 써 넣는다(2026-11-29 pilot2).

까닭: SmolVLA 는 (값 − 평균) / 표준편차로 배운다(MEAN_STD). 판마다 자기 통계를 쓰면 데이터에 든 동작 범위가 정밀도를 바꿔(reports/87 5-8절)
판 비교에 섞인다. 거의 안 변하는 칸(손가락·사원수)은 표준편차에 바닥값을 둬 평가 때 조금 달라도 수백 σ 로 튀지 않게 한다.
이미지 통계(IDENTITY 라 안 씀)와 그 밖의 칸은 그대로. 원래 파일은 stats.per_arm.json 으로 남긴다.

  python scripts/cutting/adhesion_ablation/shared_stats.py Data/adh2/lerobot/adh_A0 Data/adh2/lerobot/adh_A1
  --rel (11-30 3차, v3 데이터): 행동 통계를 학습 때와 같은 '묶음 시작 손 자리 기준 상대 이동'(rel_dataset.py, 묶음 --chunk 틱,
        에피소드 끝을 넘으면 마지막 프레임)으로 계산한다. 상태는 11 칸(칼질 수 + 옮긴 y).
"""
import sys
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding as E  # noqa: E402

# 표준편차 바닥값(칸 순서대로): 상태 = 손가락 2 · 손 자리 3(압축 단위) · 사원수 4 · 칼질 수 / 행동 = 손 자리 3(압축) · 회전 두 열 6
FLOOR = {"observation.state": [0.001, 0.001, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.5],
         "action": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]}


FLOOR_V3_STATE = FLOOR["observation.state"] + [0.1]   # 옮긴 y(압축 단위)


def rel_actions(x, chunk):
    """프레임마다 (상태, 절대 행동, 에피소드) → 묶음 상대 행동 전부 (N·chunk, 9) — rel_dataset.to_rel 과 같은 계산."""
    S, A, ep = x["observation.state"], x["action"], x["episode_index"].astype(int)
    out = []
    for e in np.unique(ep):
        idx = np.where(ep == e)[0]
        Se, Ae = S[idx], A[idx]
        T = len(idx)
        for t in range(T):
            j = np.minimum(np.arange(t, t + chunk), T - 1)
            out.append(E.actions_to_rel(Ae[j], E.decode_pos(Se[t, 2:5])))
    return np.concatenate(out).astype(np.float64)


def load_columns(ds, cols):
    files = sorted((ds / "data").glob("chunk-*/file-*.parquet"))
    out = {c: [] for c in cols}
    for f in files:
        t = pq.read_table(f, columns=cols)
        for c in cols:
            out[c].append(np.array(t[c].to_pylist(), np.float64))
    return {c: np.concatenate(v) for c, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--rel", action="store_true", help="v3: 행동 = 묶음 시작 손 자리 기준 상대 이동")
    ap.add_argument("--chunk", type=int, default=50, help="--rel: 묶음 길이(SmolVLA chunk_size)")
    a = ap.parse_args()
    cols = list(FLOOR)
    data = [load_columns(d, cols + (["episode_index"] if a.rel else [])) for d in a.datasets]
    if a.rel:
        FLOOR["observation.state"] = FLOOR_V3_STATE
        for x in data:
            x["action"] = rel_actions(x, a.chunk)
            x.pop("episode_index")
    union = {c: np.concatenate([x[c] for x in data]) for c in cols}
    shared = {}
    for c in cols:
        v = union[c]
        std = v.std(0)
        fl = np.array(FLOOR[c])
        assert std.shape == fl.shape, (c, std.shape, fl.shape)
        shared[c] = {"mean": v.mean(0), "std": np.maximum(std, fl), "min": v.min(0), "max": v.max(0), "count": np.array([len(v)]),
                     **{f"q{int(q * 100):02d}": np.quantile(v, q, axis=0) for q in (0.01, 0.10, 0.50, 0.90, 0.99)}}
        print(f"[shared_stats] {c}: 프레임 {len(v)}\n   mean {np.round(v.mean(0), 3).tolist()}\n   std(바닥 적용) {np.round(np.maximum(std, fl), 3).tolist()}"
              f"\n   바닥이 적용된 칸 {np.where(std < fl)[0].tolist()}")
    for d, x in zip(a.datasets, data):
        p = d / "meta" / "stats.json"
        bak = d / "meta" / "stats.per_arm.json"
        if not bak.exists():
            shutil.copy(p, bak)
        s = json.loads(p.read_text())
        for c in cols:
            for k, v in shared[c].items():
                if k in s[c]:
                    s[c][k] = np.asarray(v).tolist()
        p.write_text(json.dumps(s, indent=4))
        n = np.abs((x["action"] - shared["action"]["mean"]) / shared["action"]["std"])
        ns = np.abs((x["observation.state"] - shared["observation.state"]["mean"]) / shared["observation.state"]["std"])
        print(f"[shared_stats] {d}: 씀. 이 판에서 |정규화 값| 최대 행동 {np.round(n.max(0), 1).tolist()} 상태 {np.round(ns.max(0), 1).tolist()}")


if __name__ == "__main__":
    main()
