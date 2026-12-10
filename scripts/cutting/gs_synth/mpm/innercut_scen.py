"""[ours] 두부 일자 4조각 자르기 시나리오 10개: 정의 + 물리 검증(super RTX 3060).

시나리오 = innerinner food_variation 두부 한 개(seed 0~9) + 도마 위 자리·방향 + 평행 칼질 3번(x = −L/4, 0, +L/4) → 일자 4조각.
자리는 도마 가운데 (0.098, 0.20)에서 x ±3 cm, y ±2 cm. 방향은 두부 y 축이 베이스에서 바깥쪽(방사 방향) ± 10° (로봇 칼날 방향, 콘솔 readyQ).
검증: synth/innercut_live.py 와 같은 솔버·칼·격자(dx 4 mm, 축척 1, 콘솔 베이스 좌표)에서 scenario_path(칼만 스크립트, 로봇 없음).
  조각 = 입자 200개 이상인 덩어리 수. 4 이면 통과. 로봇 팔이 닿는지는 콘솔 IK 가 「재생」 때 잼.

  python scripts/cutting/gs_synth/mpm/innercut_scen.py --out runs/gs_synth/tofu_slice4.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import innercut_live as L

FRAME_S = 1 / 60


def scenarios(models):
    """12-11 사용자: 십자가 아니라 「일자로 4조각」, 로봇이 칼을 쥐고 자름. → x 를 4 등분하는 평행 칼질 3번(x = −L/4, 0, +L/4, 칼날은
    두부 y 를 따라). 콘솔 IK(readyQ)가 칼날을 베이스에서 바깥쪽(방사 방향)으로 둘 때 팔이 잘 닿으므로 두부 y 축 = 방사 방향 + δ(±10°)."""
    out = []
    for i, m in enumerate(models):
        rng = np.random.default_rng(2000 + i)
        real, _, mat, name = L.tofu_model(m)
        cx, cy = 0.098 + rng.uniform(-0.03, 0.03), 0.20 + rng.uniform(-0.02, 0.02)
        delta = float(rng.uniform(-10, 10))
        yaw = math.degrees(math.atan2(-cx, cy)) + delta          # 두부 y 축 (−sinψ, cosψ) = 방사 방향 (cx, cy)/|c| 에서 δ
        q = real[0] / 4
        out.append({"id": f"tofu_slice4_{i + 1:02d}", "name": f"두부 {i + 1} · {real[0] * 100:.1f}×{real[1] * 100:.1f}×{real[2] * 100:.1f} cm · 일자 4조각",
                    "food": "tofu", "model": name, "seed": i, "size_m": [round(float(v), 4) for v in real],
                    "material": {"E_kPa": round(mat.youngs_modulus / 1e3, 2), "Gc": round(mat.fracture_energy, 3), "rho": round(mat.density, 1)},
                    "centre": [round(cx, 4), round(cy, 4)], "yaw_deg": round(yaw, 1), "radial_offset_deg": round(delta, 1),
                    "cuts": [{"name": f"{k + 1}번째 (x {o * 100:+.1f} cm)", "along": "y", "offset_m": round(o, 4)}
                             for k, o in enumerate((-q, 0.0, q))],
                    "target_pieces": 4})
    return out


def run(sc, a):
    """scenario_path(콘솔 「재생」과 같은 칼 움직임)를 그대로 돌림"""
    live = L.Live(argparse.Namespace(model=str(Path(a.variants) / sc["model"]), dx=a.dx, port=0, v_max=1, w_max_deg=90,
                                     variants=a.variants, scenarios="-"))
    from warp_tofu import WarpTofu
    b = L.KNIFE["blade"]
    sim = WarpTofu(tuple(sc["centre"]), sc["yaw_deg"], tuple(live.real), live.board_z, s=1.0, mat=live.mat, dx=a.dx, inside=live.inside,
                   blade_len=b["len"], blade_h=b["h"], blade_t=b["t"], wet=3.46, seed=0, device="cuda:0",
                   top_margin=0.05, side_margin=0.03, fast=False, verbose=False)
    sim.settle(0.3)
    t0 = time.time()
    path = L.scenario_path(sc, live.board_z, live.real)
    log, cur = [], path[0][2].split(" · ")[0]

    def big():
        _, cnt = np.unique(sim.pieces(), return_counts=True)
        return sorted([int(c) for c in cnt if c >= 200], reverse=True)
    for R, p, tag in path:
        k = tag.split(" · ")[0]
        if k != cur:
            log.append({"cut": cur, "pieces": len(big()), "counts": big()})
            cur = k
        sim.step(R, p, auto_cut=True)
    sim.settle(0.3, path[-1][0], path[-1][1] + np.array([0, 0, 0.03]))
    bb = big()
    return {"pieces": len(bb), "piece_particles": bb, "particles": int(sim.n), "per_cut": log, "cuts_started": int(sim.sim.n_cuts),
            "sim_s": round(len(path) * FRAME_S, 1), "wall_s": round(time.time() - t0, 1), "ok": len(bb) == sc["target_pieces"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=L.VARIANTS)
    ap.add_argument("--dx", type=float, default=0.004)
    ap.add_argument("--v_down", type=float, default=0.03)
    ap.add_argument("--out", default=str(L.ROOT / "runs/gs_synth/tofu_slice4.json"))
    ap.add_argument("--only", type=int, default=None)
    a = ap.parse_args()
    models = sorted(str(p) for p in Path(a.variants).glob("tofu_s000[0-9]_*.json"))[:10]
    scs = scenarios(models)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for i, sc in enumerate(scs):
        if a.only is not None and i != a.only:
            continue
        sc["check"] = run(sc, a)
        print(sc["id"], sc["name"], "→", sc["check"]["pieces"], "조각", sc["check"]["piece_particles"], sc["check"]["wall_s"], "s", flush=True)
        json.dump({"scenarios": scs, "dx_m": a.dx, "knife": L.KNIFE, "made": time.strftime("%Y-%m-%d %H:%M")},
                  open(a.out, "w"), ensure_ascii=False, indent=1)
