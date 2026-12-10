"""손목 카메라에 늘 같은 자리에 보이는 집게·칼(손잡이) 오려 붙이기 판 만들기 (12-08, 두부 합성).

손목 카메라는 집게에 붙어 있어서 집게 턱과 쥔 칼은 화면 속 같은 자리에 늘 보인다. 팔 자세가 서로 다른 순간의
실제 손목 프레임을 많이 모아 픽셀마다 시간 변화(표준편차)를 보면, 변화가 작은 곳 = 집게·칼, 큰 곳 = 바닥(도마·조리대).
합성 손목 화면에서는 장면(도마·두부)을 그린 뒤 이 판을 맨 위에 붙인다.

들어가는 것: recordings/<rec>/wrist.mp4, states.jsonl
나오는 것  : <out>/paste_rgb.png(픽셀별 중앙값), paste_mask.png(0~255, 가장자리 부드럽게), std.png, check.jpg
실행: ${PYTHON:-python3} scripts/cutting/tofu_gs/make_wrist_paste.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot import DRIVE, ROOT, load_states  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default="tofu9_real_20261208_part2")
    ap.add_argument("--n", type=int, default=240, help="모을 프레임 수(자세가 서로 다른 순간)")
    ap.add_argument("--min_dq", type=float, default=2.0, help="앞 표본과 관절 차이(도) 이상일 때만")
    ap.add_argument("--thr", type=float, default=9.0, help="표준편차(0~255) 이 값 아래 = 집게·칼")
    ap.add_argument("--out", default=str(ROOT / "reports/89_tofu_gs/wrist_paste"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t, q, rows = load_states(a.rec)
    meta = json.load(open(DRIVE / "recordings" / a.rec / "meta.json"))
    qd = np.degrees(q[:, :7])
    pick, last = [], None
    for i in range(0, len(t), 10):
        if last is None or np.abs(qd[i] - qd[last]).max() > a.min_dq:
            pick.append(i); last = i
    pick = pick[:: max(1, len(pick) // a.n)][: a.n]
    cap = cv2.VideoCapture(str(DRIVE / "recordings" / a.rec / "wrist.mp4"))
    frames = []
    for i in pick:
        cap.set(cv2.CAP_PROP_POS_MSEC, (t[i] - meta["t_start"]) * 1000)
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA))
    S = np.stack(frames).astype(np.float32)
    print(f"프레임 {len(S)} 장 (자세 바뀐 순간 {len(pick)} 곳)")
    med = np.median(S, 0)
    std = np.median(np.abs(S - med[None]), 0).mean(2) * 1.4826          # 강건한 표준편차(MAD)
    m = (std < a.thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # 칼 반사 줄무늬(변화 큼)로 생긴 구멍 메우기
    # 화면 아래쪽 가장자리에 닿는 덩어리만(집게는 아래에서 올라온다)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        x, y, w, h, area = st[k]
        if y + h >= m.shape[0] - 2 and area > 500:
            keep[lab == k] = 1
    # 안쪽 구멍 채우기: 바깥 배경에서 이어지지 않는 빈칸 = 구멍
    inv = (1 - keep).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
    for k in range(1, n2):
        x, y, w, h, area = st2[k]
        if area < 3000 and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            keep[lab2 == k] = 1
    # GrabCut(중앙값 그림 위)으로 다듬기: 표준편차 < 5 = 확실한 집게·칼, > 16 = 확실한 바닥
    gc = np.full(std.shape, cv2.GC_PR_BGD, np.uint8)
    gc[std < a.thr] = cv2.GC_PR_FGD
    gc[std < 5] = cv2.GC_FGD
    gc[std > 16] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(med.clip(0, 255).astype(np.uint8), gc, None, bgd, fgd, 8, cv2.GC_INIT_WITH_MASK)
    g = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(g)
    for k in range(1, n3):
        x, y, w, h, area = st3[k]
        if y + h >= g.shape[0] - 2 and area > 500:
            keep[lab3 == k] = 1
    # 칼(손잡이 쪽 강철)은 반사 줄무늬 때문에 자동으로는 구멍이 나므로 다각형으로 채운다(1280×720 픽셀, 중앙값 그림에서 읽음)
    poly = np.array([(590, 480), (585, 300), (592, 120), (605, 50), (640, 18), (850, 18), (880, 60), (886, 200),
                     (930, 380), (962, 470), (962, 720), (556, 720)], np.float32) * (keep.shape[1] / 1280)
    cv2.fillPoly(keep, [poly.astype(np.int32)], 1)
    # 화면 위쪽 60 % 에서 칼 다각형 바깥은 바닥(오른쪽 위 하얀 도마가 자주 같은 자리에 보여 변화가 작게 나옴)
    hh, ww = keep.shape
    x0, x1 = int(540 * ww / 1280), int(1000 * ww / 1280)
    keep[: int(0.6 * hh), :x0] = 0
    keep[: int(0.6 * hh), x1:] = 0
    cv2.fillPoly(keep, [poly.astype(np.int32)], 1)
    big = cv2.resize(keep * 255, (1280, 720), interpolation=cv2.INTER_LINEAR)
    soft = cv2.GaussianBlur(big, (0, 0), 2.0)
    med_big = cv2.resize(med, (1280, 720), interpolation=cv2.INTER_CUBIC).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out / "paste_rgb.png"), med_big)
    cv2.imwrite(str(out / "paste_mask.png"), soft)
    cv2.imwrite(str(out / "std.png"), np.clip(std * 4, 0, 255).astype(np.uint8))
    ov = frames[len(frames) // 2].copy()
    ov[keep > 0] = (0.5 * ov[keep > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(str(out / "check.jpg"), np.hstack([cv2.resize(med_big, (640, 360)), ov,
                                                   cv2.cvtColor(np.clip(std * 4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
    json.dump({"rec": a.rec, "frames": len(S), "thr": a.thr, "mask_frac": float(keep.mean())}, open(out / "meta.json", "w"), indent=1)
    print(f"집게·칼 마스크 비율 {keep.mean():.3f}")


if __name__ == "__main__":
    main()
