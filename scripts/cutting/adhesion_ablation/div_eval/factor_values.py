"""시험 환경 넓히기(12-05) — 놓임마다(div_common.DIV_SEEDS, 12-05 밤 축소판 5개) 조건이 바꾸는 값을 미리 계산해 표로(시뮬 안 돌림).
실행기(scripts/cutting/food/food_robot_episodes.py)와 같은 뽑기를 그대로 따라 한다:
  놓임  rng = default_rng(seed); 자리 = uniform(±shift, 2); 방향 = uniform(±yaw_deg)  (넓힘은 같은 뽑기를 키운 꼴)
  카메라 default_rng(seed + 4243): 자리 uniform(±0.03, 3), 보는 점 uniform(±0.02, 3)        (--cam_jitter 0.03 0.02)
  지름  food_variation.sample("cucumber", seed, scale 2, E·Gc·rho·sag 는 z=0) 의 D             (--vary_food --vary_scale 2 --vary_fix …)
실행: python scripts/cutting/adhesion_ablation/div_eval/factor_values.py > factor_values.txt
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "food"))
from div_common import DIV_SEEDS, place_yaw  # noqa: E402
import food_variation as FV  # noqa: E402


def cam(seed):
    r = np.random.default_rng(seed + 4243)
    return 1e3 * r.uniform(-0.03, 0.03, 3), 1e3 * r.uniform(-0.02, 0.02, 3)


rows = []
for s in DIV_SEEDS:
    y0, sh0 = place_yaw(s, 15.0, 0.01)
    y1, sh1 = place_yaw(s, 25.0, 0.02)
    dp, dl = cam(s)
    var = FV.sample("cucumber", s, scale=2.0, fix_z={"E": 0, "Gc": 0, "rho": 0, "sag": 0})
    rows.append((s, y0, sh0, y1, sh1, dp, dl, 1e3 * var["values"]["D"], var["z"]["D"]))

print("# 놓임마다 조건이 바꾸는 값 (factor_values.py) — 나머지는 본 실험 L084 와 같음")
print("| 놓임 | 기준 방향·자리(±15°·±10 mm) | 넓힘 방향·자리(±25°·±20 mm) | 카메라 자리 dx·dy·dz [mm] (크기) | 보는 점 [mm] (크기) | 지름 [mm] (z) |")
print("|---|---|---|---|---|---|")
for s, y0, sh0, y1, sh1, dp, dl, D, zD in rows:
    print(f"| {s} | {y0:+.1f}° ({sh0[0]:+.1f}, {sh0[1]:+.1f}) | {y1:+.1f}° ({sh1[0]:+.1f}, {sh1[1]:+.1f}) | "
          f"{dp[0]:+.0f}·{dp[1]:+.0f}·{dp[2]:+.0f} ({np.linalg.norm(dp):.0f}) | {dl[0]:+.0f}·{dl[1]:+.0f}·{dl[2]:+.0f} ({np.linalg.norm(dl):.0f}) | {D:.1f} ({zD:+.2f}) |")
Y1 = np.array([r[3] for r in rows])
D = np.array([r[7] for r in rows])
print(f"\n넓힘 방향: 학습 범위(±15°) 밖 {int((np.abs(Y1) > 15).sum())}/{len(rows)} 판, |방향| 가장 큰 값 {np.abs(Y1).max():.1f}°")
print(f"지름: {D.min():.1f}~{D.max():.1f} mm, 학습(30 mm)에서 ±2 mm 넘게 다른 판 {int((np.abs(D - 30) > 2).sum())}/{len(rows)}")
print("(12-05 처음 설계의 놓임 10개 표는 docs/plan_2026-12-05_div_eval.md 4절)")
