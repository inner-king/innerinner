"""탑뷰 배경 v2: 팔·칼 자리를 FK 로 그려 빼고 낸 픽셀별 중앙값 + 두부 자리 메우기 (12-08, 두부 합성).

v1(make_top_bg.py, 그냥 중앙값 + cv2.inpaint)은 녹화 중 칼이 오래 머문 자리에 칼 선이, 팔이 자주 있던 곳에 팔 잔상이 남았고
두부 자리를 메운 곳에 X 자 이음매가 생겼다.
  들어가는 것: recordings/<rec>/top.mp4 + states.jsonl, 다시 맞춘 탑뷰 카메라(calib_top2), 팀원 팔 가우시안·칼(처짐 9°)
  하는 일   : ① --every 초마다 프레임을 뽑고, 그 순간 관절값으로 팔·칼을 그려 그 자리(+여유 --grow 픽셀)를 '못 씀'으로 표시
              ② 프레임마다 밝기 이득을 맞춘 뒤, 픽셀마다 '쓸 수 있는' 프레임만으로 중앙값
              ③ 두부 자리(윗면 상자 + 옆면 + 위쪽 그림자)를 조화 보간(둘레 색이 안쪽으로 매끈하게 번짐) + 약한 무작위 결로 메움
                (12-08 20:2x 고침: 처음엔 2차 곡면 + 도마 조각 반복이었는데 밝은 사각형·격자가 보였음)
  나오는 것 : <out>/top_bg_raw.jpg(왜곡 그대로), top_bg.jpg(왜곡 푼 것), median_raw.jpg(메우기 전), valid_count.png, check.jpg
실행: ${PYTHON:-python3} scripts/cutting/tofu_gs/make_top_bg2.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot import DRIVE, ROOT, ArmGaussians, Kin, KnifeGaussians, load_states  # noqa: E402
from gen_tofu_episode import Cam, knife_from_link, rasterize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default="tofu9_real_20261208")
    ap.add_argument("--every", type=float, default=3.0)
    ap.add_argument("--grow", type=int, default=32, help="팔·칼 자리를 넓히는 픽셀(카메라 맞춤 오차 20~35 px)")
    ap.add_argument("--top_cam", default=str(ROOT / "reports/89_tofu_gs/calib_top2/top_cam_refined.json"))
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413))
    ap.add_argument("--sag", type=float, default=9.0)
    ap.add_argument("--out", default=str(ROOT / "reports/89_tofu_gs/top_bg2"))
    ap.add_argument("--reuse_median", action="store_true", help="이미 만든 median_raw.jpg 로 두부 자리 메우기만 다시")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    tc = json.load(open(a.top_cam))
    K, D, T = np.array(tc["K"]), np.array(tc["dist"]), np.array(tc["T_base_cam"])
    if a.reuse_median:
        med = cv2.imread(str(out / "median_raw.jpg"))
        # check.jpg 첫 칸에 넣을 실제 프레임 한 장(녹화 가운데)
        t, _, _ = load_states(a.rec)
        rmeta = json.load(open(DRIVE / "recordings" / a.rec / "meta.json"))
        cap = cv2.VideoCapture(str(DRIVE / "recordings" / a.rec / "top.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, ((t[0] + t[-1]) / 2 - rmeta["t_start"]) * 1000)
        ok, fr = cap.read()
        F = (fr if ok else med)[None]
        old = out / "meta.json"
        prev = json.load(open(old)) if old.exists() else {}
        fill_hole(a, out, med, F, None, K, D, prev)   # 중앙값을 낸 첫 실행의 숫자(프레임 수 등)는 그대로 둠
        return
    cam = Cam(K, D, tc["w"], tc["h"], dev)
    t, q, _ = load_states(a.rec)
    meta = json.load(open(DRIVE / "recordings" / a.rec / "meta.json"))
    kin = Kin()
    arm = ArmGaussians(kin, dev)
    kg = KnifeGaussians(dev)
    cap = cv2.VideoCapture(str(DRIVE / "recordings" / a.rec / "top.mp4"))
    frames, masks = [], []
    k = np.ones((2 * a.grow + 1, 2 * a.grow + 1), np.uint8)
    for ts in np.arange(t[0] + 1.0, t[-1] - 1.0, a.every):
        cap.set(cv2.CAP_PROP_POS_MSEC, (ts - meta["t_start"]) * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        i = int(np.argmin(np.abs(t - ts)))
        R, p = knife_from_link(kin.fk(q[i]), a.sag)
        ma, ca, cola, opa = arm(q[i])
        mk, ck, colk, opk = kg(R, p)
        _, al = rasterize(torch.cat([ma, mk]), torch.cat([ca, ck]), torch.cat([cola, colk]), torch.cat([opa, opk]), T, cam, dev)
        m = (cam.warp(al)[..., 0] > 0.2).cpu().numpy().astype(np.uint8)
        masks.append(cv2.dilate(m, k) > 0)
        frames.append(fr)
    F = np.stack(frames)
    M = np.stack(masks)
    print(f"프레임 {len(F)} 장, 팔·칼 자리 평균 {M.mean():.3f}", flush=True)
    med0 = np.median(F[::3], 0).astype(np.float32)
    # 밝기 이득: 팔·칼 없는 자리에서 프레임/중앙값 비
    for j in range(len(F)):
        v = ~M[j]
        g = np.median(med0[v] + 1, 0) / np.median(F[j][v].astype(np.float32) + 1, 0)
        F[j] = np.clip(F[j].astype(np.float32) * g, 0, 255).astype(np.uint8)
    med = np.zeros(F.shape[1:], np.float32)
    cnt = (~M).sum(0)
    for r0 in range(0, F.shape[1], 48):
        blk = F[:, r0:r0 + 48].astype(np.float32)
        blk[M[:, r0:r0 + 48]] = np.nan
        with np.errstate(all="ignore"):
            mb = np.nanmedian(blk, 0)
        fb = np.median(F[:, r0:r0 + 48], 0)
        med[r0:r0 + 48] = np.where(np.isnan(mb), fb, mb)
    med = med.clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out / "median_raw.jpg"), med, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / "valid_count.png"), np.clip(cnt * 255 / max(cnt.max(), 1), 0, 255).astype(np.uint8))
    print(f"픽셀마다 쓴 프레임: 최소 {cnt.min()}, 5 % {np.percentile(cnt, 5):.0f}, 중앙 {np.median(cnt):.0f}", flush=True)

    fill_hole(a, out, med, F, cnt, K, D)


def fill_hole(a, out, med, F, cnt, K, D, prev=None):
    """두부 자리(윗면 상자 + 옆면 + 위쪽 그림자)를 도마로 메우기. cnt=None 이면 --reuse_median(prev = 옛 meta)"""
    x0, y0, x1, y1 = [int(v) for v in a.tofu_px]
    hole = np.zeros(med.shape[:2], np.uint8)
    cv2.rectangle(hole, (x0 - 16, y0 - 62), (x1 + 18, y1 + 20), 1, -1)          # 윗면 + 옆면 + 위쪽 그림자
    # 조화 보간(라플라스 방정식): 구멍 가장자리 색을 안쪽으로 매끈하게 번지게 함 → 경계가 보이지 않음.
    # 1/4 로 줄여 야코비 반복 → 원래 크기로 키움. (12-08 1차는 2차 곡면 맞춤이라 둘레보다 밝은 사각형이 보였음)
    base = cv2.GaussianBlur(med.astype(np.float32), (0, 0), 3)       # 가장자리 값의 잔무늬 영향 줄이기
    sm = cv2.resize(base, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hs = cv2.resize(hole, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    hs = cv2.dilate(hs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    u = sm.copy()
    u[hs] = sm[~hs].mean(0)
    for _ in range(3000):
        nb = 0.25 * (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1))
        u[hs] = nb[hs]
    up = cv2.resize(u, (med.shape[1], med.shape[0]), interpolation=cv2.INTER_CUBIC)
    hy, hx = np.nonzero(hole)
    fill = up[hy, hx]
    # 도마 결: 둘레 도마의 잔무늬 세기만큼 약한 무작위 결(조각을 반복해 붙이면 격자가 보였음)
    patch = med[y0:y1, x1 + 25:x1 + 105].astype(np.float32)
    sd = float((patch - cv2.GaussianBlur(patch, (0, 0), 6)).std())
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.normal(0, 1, med.shape[:2]).astype(np.float32), (0, 0), 1.2)
    tex = (tex / tex.std() * sd * 0.7)[..., None].repeat(3, 2)
    out_img = med.astype(np.float32).copy()
    out_img[hy, hx] = fill + tex[hy, hx]
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 5)[..., None]
    bg = (out_img * soft + med.astype(np.float32) * (1 - soft)).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out / "top_bg_raw.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / "top_bg.jpg"), cv2.undistort(bg, K, D), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / "check.jpg"), np.hstack([F[len(F) // 2], med, bg])[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if cnt is None:
        info = dict(prev or {})
    else:
        info = {"rec": a.rec, "frames": int(len(F)), "every_s": a.every, "grow_px": a.grow, "sag_deg": a.sag,
                "valid_min": int(cnt.min()), "valid_p5": float(np.percentile(cnt, 5)), "valid_median": float(np.median(cnt))}
    info.update({"tofu_px": list(a.tofu_px), "hole_px": [x0 - 16, y0 - 62, x1 + 18, y1 + 20],
                 "fill": "harmonic (blur σ3, 1/4 scale, 3000 Jacobi, cubic up) + random grain 0.7×board high-pass sd, soft σ5"})
    json.dump(info, open(out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
