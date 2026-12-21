"""손목 카메라 실제 프레임 모음(자세 색인) 만들기 (12-08, 두부 합성 손목 화면 배경용).

손목 카메라는 칼질 중 두부보다 조리대(화강암 무늬)·도마 모서리를 본다(실제 2부 영상 확인). 탑뷰 배경을 바닥에 투영하면
너무 흐리므로, 합성 프레임마다 카메라 자세가 가장 가까운 '실제 손목 프레임'을 골라 바닥 평면으로 옮겨 붙인다
(gen_tofu_episode.py --wrist_index). 이 스크립트는 그 후보 프레임과 카메라 자세를 모은다.
  들어가는 것: recordings/<rec>/wrist.mp4, states.jsonl, cameras.json wrist T_link_cam
  하는 일   : --every 초마다, 팔이 거의 멈춘 순간(관절 속도 < --max_dps)만, 이미 모은 것과 자세가 충분히 다르면(5 mm 또는 2°)
              프레임(1280×720 원본 꼴)과 손목 카메라 자세 T_base_cam(FK × T_link_cam)을 저장
  나오는 것 : <out>/NNNNN.jpg, index.npz(T 4×4, rec, t)
실행: ${PYTHON:-python3} scripts/cutting/tofu_gs/make_wrist_index.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot import DRIVE, ROOT, Kin, load_cams, load_states  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", nargs="+", default=["tofu9_real_20261208", "tofu9_real_20261208_part2"])
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--max_dps", type=float, default=3.0)
    ap.add_argument("--out", default=str(ROOT / "data/tofu_gs/wrist_index"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kin = Kin()
    T_link_cam = np.array(load_cams()["wrist"]["T_link_cam"])
    Ts, recs, times = [], [], []
    for rec in a.recs:
        t, q, _ = load_states(rec)
        meta = json.load(open(DRIVE / "recordings" / rec / "meta.json"))
        cap = cv2.VideoCapture(str(DRIVE / "recordings" / rec / "wrist.mp4"))
        qd = np.degrees(q[:, :7])
        n0 = len(Ts)
        for ts in np.arange(t[0] + 0.5, t[-1] - 0.5, a.every):
            i = int(np.argmin(np.abs(t - ts)))
            j0, j1 = max(0, i - 3), min(len(t) - 1, i + 3)
            dps = np.abs(qd[j1] - qd[j0]).max() / max(t[j1] - t[j0], 1e-3)
            if dps > a.max_dps:
                continue
            T = kin.fk(q[i]) @ T_link_cam
            if Ts:
                P = np.array([x[:3, 3] for x in Ts[-400:]])
                near = np.linalg.norm(P - T[:3, 3], axis=1) < 0.005
                if near.any():
                    Rs = [Ts[-400:][k][:3, :3] for k in np.nonzero(near)[0]]
                    ang = [np.degrees(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1))) for R in Rs]
                    if min(ang) < 2.0:
                        continue
            cap.set(cv2.CAP_PROP_POS_MSEC, (ts - meta["t_start"]) * 1000)
            ok, fr = cap.read()
            if not ok:
                continue
            cv2.imwrite(str(out / f"{len(Ts):05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            Ts.append(T)
            recs.append(rec)
            times.append(ts)
        print(f"{rec}: {len(Ts) - n0} 장", flush=True)
    np.savez(out / "index.npz", T=np.array(Ts), rec=np.array(recs), t=np.array(times))
    print(f"모두 {len(Ts)} 장 → {out}")


if __name__ == "__main__":
    main()
