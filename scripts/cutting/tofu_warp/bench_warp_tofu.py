"""[12-09 밤] Warp MPM 두부 속도·절단 실측(reports/90 0단계): ElRobot 칼질 꼴(칼끝 숙임 12°, 밀며 내리기 + 톱질 ±2 cm, 들기)
한 번을 FK 칼 자세 60 Hz 로 주고, 물리 1초에 걸리는 시간·조각·칼 힘을 잰다.
  ${PYTHON:-python3} scripts/cutting/tofu_warp/bench_warp_tofu.py --dx 2.5e-3 --thick_cm 3.2 [--wet 3.3] [--out x.npz]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tofu_gs"))
from warp_tofu import WarpTofu  # noqa: E402
from gen_tofu_episode import knife_R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dx", type=float, default=2.5e-3)
    ap.add_argument("--thick_cm", type=float, default=3.2, help="두부 −u 끝에서 칼질 선까지(실제 cm)")
    ap.add_argument("--wet", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=4.0)
    ap.add_argument("--pitch", type=float, default=-12.0)
    ap.add_argument("--v_down", type=float, default=0.015, help="내려가는 속도 FK m/s")
    ap.add_argument("--saw_amp", type=float, default=0.02)
    ap.add_argument("--saw_hz", type=float, default=0.4)
    ap.add_argument("--hold_s", type=float, default=1.0, help="도마에 닿은 뒤 머묾")
    ap.add_argument("--up_s", type=float, default=1.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = 1.35
    centre, board_z, tofu_fk = (0.30, 0.02), 0.019, (0.132, 0.142, 0.040)
    sim = WarpTofu(centre, a.yaw, tofu_fk, board_z, s=s, dx=a.dx, wet=(a.wet if a.wet > 0 else None))
    sim.settle(0.3)
    psi = math.radians(a.yaw)
    u = np.array([math.cos(psi), math.sin(psi), 0.0])
    line = np.array([*centre, 0.0]) + u * (-tofu_fk[0] / 2 + a.thick_cm / 100 * s)
    R = knife_R(90.0 + a.yaw, a.pitch)
    b = R[:, 1]
    L = 0.245
    err = sim.check_pose(R, line)
    ztop = board_z + tofu_fk[2]
    # 날 끝 가장 낮은 점(칼끝, 숙였으므로) 높이 → 칼날 가운데 높이
    def pose_at(z_low, saw):
        mid = line + b * saw
        mid = mid.copy()
        mid[2] = z_low + 0.5 * L * abs(math.sin(math.radians(a.pitch)))
        return R, mid - 0.5 * L * b
    seq = []
    z = ztop + 0.006
    t = 0.0
    dt = 1 / 60
    while z > board_z + 0.0015:
        seq.append(pose_at(z, a.saw_amp * math.sin(2 * math.pi * a.saw_hz * t)) + ("cut",))
        z -= a.v_down * dt
        t += dt
    for _ in range(int(a.hold_s / dt)):
        seq.append(pose_at(board_z + 0.0015, a.saw_amp * math.sin(2 * math.pi * a.saw_hz * t)) + ("cut",))
        t += dt
    for k in range(int(a.up_s / dt)):
        seq.append(pose_at(board_z + 0.0015 + (k + 1) * dt * 0.04, 0.0) + ("up",))
    print(f"자세 되돌림 오차 {err:.2e}, 프레임 {len(seq)} (물리 {len(seq) * dt:.1f} s)", flush=True)
    t0 = time.time()
    fz = []
    for i, (Rk, pk, ph) in enumerate(seq):
        f = sim.step(Rk, pk, begin_cut=(i == 0))
        fz.append(f.tolist())
        if i % 60 == 0:
            print(f"  {i / 60:.1f}s 날끝 {sim.prev_pose[1]['low'][2] * 100:.2f} cm(실제, 도마 0), 힘 {np.round(f, 2)} N, 조각 {len(np.unique(sim.pieces()))}, "
                  f"경과 {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    sm = sim.summary()
    xt = sim.positions_t()
    pc = sim.pieces()
    ids, cnt = np.unique(pc, return_counts=True)
    u_line = float(sim.fk_to_t(line)[0])
    want = (u_line + sim.block[0] / 2) / sim.block[0]
    frac = {int(i): round(float(c) / sim.n, 3) for i, c in zip(ids, cnt)}
    res = dict(expect_small_frac=round(want, 3), piece_frac=frac, dx_mm=a.dx * 1e3, particles=sim.n, dt_us=round(sim.sim.dt * 1e6, 1), sim_s=round(len(seq) * dt, 2), wall_s=round(wall, 1),
               wall_per_sim_s=round(wall / (len(seq) * dt), 1), pose_err=err, fz_max=round(float(np.max(np.abs(np.array(fz)))), 2), **sm)
    print("결과 " + json.dumps(res, ensure_ascii=False), flush=True)
    if a.out:
        np.savez_compressed(a.out, x=sim.positions_fk(), piece=sim.pieces(), x_rest=sim.x_rest_t, force=np.array(fz))


if __name__ == "__main__":
    main()
