"""탑뷰 카메라 자세를 실제 영상 속 팔 모양으로 다시 맞춘다 (12-08, 두부 합성).

왜: 팀원 calibrations/cameras.json 의 탑뷰 자세(T_base_cam)로 두부 자리를 투영하면 실제 사진과 약 130 px 어긋난다
    (팀원 arm_gs.py 메모에도 170~310 px). 합성 탑뷰에서 팔·칼·두부가 실물과 같은 픽셀에 오려면 카메라를 로봇 기준으로 다시 맞춰야 한다.
어떻게:
  1. 실제 녹화(top.mp4 + states.jsonl 20 Hz)에서 팔이 멈춰 있던 순간 N장을 고른다.
  2. 각 장에서 '팔·칼 픽셀' = 그 프레임과 팔 없는 가운데값 사진의 차이가 큰 곳.
  3. 같은 순간 관절값으로 팔·칼 가우시안을 만들어(팀원 ArmGaussians + 실제 크기 칼) 카메라에서 그리고,
     그린 팔 모양(alpha)과 실제 팔 픽셀이 겹치도록 카메라 자세 6개 값(회전 3 + 이동 3)을 경사 하강으로 고친다.
     처음에는 크게 흐려서(넓게 끌어당김) 점점 덜 흐리게. 그 전에 카메라 옆 이동만 격자로 훑어 출발점을 고른다.
  렌즈(K·왜곡)는 cameras.json 그대로 둔다.
나오는 것: <out>/top_cam_refined.json, overlay_before/after_*.jpg(실물 위에 그린 팔 윤곽), log.json(겹침 IoU 전후)
실행: ${PYTHON:-python3} scripts/cutting/tofu_gs/calib_top_from_arm.py
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

import robot

ROOT = robot.ROOT


def frame_times(video):
    cap = cv2.VideoCapture(str(video))
    ts = []
    while cap.grab():
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    return np.array(ts)


def read_frames(video, idxs):
    want = set(int(i) for i in idxs)
    cap = cv2.VideoCapture(str(video)); out = {}; i = 0
    while cap.grab():
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                out[i] = f
            if len(out) == len(want):
                break
        i += 1
    cap.release()
    return out


def skew(w):
    z = torch.zeros((), device=w.device)
    return torch.stack([torch.stack([z, -w[2], w[1]]), torch.stack([w[2], z, -w[0]]), torch.stack([-w[1], w[0], z])])


def viewmat_of(T0_inv, w, v):
    """T = T0 · D(w, v) → viewmat = D⁻¹ · T0⁻¹"""
    R = torch.linalg.matrix_exp(skew(w))
    Dinv = torch.eye(4, device=w.device)
    Dinv = torch.cat([torch.cat([R.T, (-R.T @ v)[:, None]], 1), Dinv[3:]], 0)
    return Dinv @ T0_inv


def blur(x, s):
    if s <= 0:
        return x
    k = int(3 * s) * 2 + 1
    g = torch.exp(-((torch.arange(k, device=x.device) - k // 2) ** 2) / (2 * s * s)); g = g / g.sum()
    x = F.conv2d(x[:, None], g[None, None, None, :], padding=(0, k // 2))
    x = F.conv2d(x, g[None, None, :, None], padding=(k // 2, 0))
    return x[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default="tofu9_real_20261208")
    ap.add_argument("--n", type=int, default=40, help="쓸 프레임 수")
    ap.add_argument("--bg", default=str(ROOT / "reports/89_tofu_gs/top_bg/median_raw.jpg"))
    ap.add_argument("--iters", type=int, default=240)
    ap.add_argument("--scale", type=float, default=0.5, help="그림 축소(빠르게)")
    ap.add_argument("--out", default=str(ROOT / "reports/89_tofu_gs/calib_top"))
    ap.add_argument("--start", default=None, help="이 json 의 T_base_cam 에서 출발(격자 훑기 생략)")
    # 칼 측정(12-08 knife_measure.json): 칼을 x·y·z 로 3 cm 옮긴 사진에서 잰 '1 cm 당 px'(J)과, 기준 사진 093 의 칼끝 px(눈으로 고름)
    ap.add_argument("--tip_photo", type=int, default=93)
    ap.add_argument("--tip_px", type=float, nargs=2, default=None, help="기준 사진의 칼끝 px(왜곡 그대로), 주면 칼끝·J 항을 더함")
    ap.add_argument("--w_tip", type=float, default=0.05)
    ap.add_argument("--w_jac", type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"; t0 = time.time()

    cams = robot.load_cams()["top"]
    K, Dd, W, H = np.array(cams["K"]), np.array(cams["dist"]), cams["w"], cams["h"]
    T0 = np.array(json.load(open(a.start))["T_base_cam"]) if a.start else np.array(cams["T_base_cam"])
    w, h = int(W * a.scale), int(H * a.scale)
    Ks = K.copy(); Ks[:2] *= a.scale
    Kt = torch.tensor(Ks, dtype=torch.float32, device=dev)[None]

    # ---- 1. 팔이 멈춘 순간 고르기
    rec = robot.DRIVE / "recordings" / a.rec
    meta = json.load(open(rec / "meta.json"))
    st, sq, _ = robot.load_states(a.rec)
    ft = frame_times(rec / "top.mp4") + meta["t_start"]
    print(f"프레임 {len(ft)}장, 관절 기록 {len(st)}줄 ({time.time()-t0:.0f}s)", flush=True)
    # 관절 속도: ±0.25초 차이
    lag = 5
    speed = np.zeros(len(st)); speed[lag:-lag] = np.degrees(np.abs(sq[2 * lag:, :7] - sq[:-2 * lag, :7]).max(1))
    speed[:lag] = speed[-lag:] = 99
    cand_t = np.linspace(ft[0] + 20, ft[-1] - 20, a.n * 4)
    picks = []
    for tc in cand_t:
        j = np.searchsorted(st, tc)
        lo_, hi_ = max(0, j - 40), min(len(st), j + 40)       # ±2초 안에서 가장 덜 움직이는 순간
        k = lo_ + int(np.argmin(speed[lo_:hi_]))
        if speed[k] < 0.3:
            fi = int(np.argmin(np.abs(ft - st[k])))
            if abs(ft[fi] - st[k]) < 0.05 and (not picks or fi - picks[-1][0] > 150):
                picks.append((fi, k))
    # 같은 자세가 너무 많으면 고르게 줄이기
    if len(picks) > a.n:
        picks = [picks[i] for i in np.linspace(0, len(picks) - 1, a.n).round().astype(int)]
    print(f"멈춘 순간 {len(picks)}개 골랐음", flush=True)
    frames = read_frames(rec / "top.mp4", [p[0] for p in picks])
    bg = cv2.undistort(cv2.imread(a.bg), K, Dd)
    masks, qs, reals = [], [], []
    for fi, k in picks:
        fr = cv2.undistort(frames[fi], K, Dd)
        d = np.abs(fr.astype(np.int16) - bg.astype(np.int16)).sum(2)
        m = (d > 60).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        masks.append(cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA))
        qs.append(sq[k, :7]); reals.append(fr)
    M = torch.tensor(np.stack(masks), device=dev)

    # ---- 2. 팔·칼 가우시안 (프레임마다 미리 만들어 둠)
    kin = robot.Kin()
    arm = robot.ArmGaussians(kin, dev)
    knife = robot.KnifeGaussians(dev)
    G = []
    for q in qs:
        am, ac, _, ao = arm(q)
        R, p = robot.knife_pose(kin.fk(q))
        km, kc, _, ko = knife(R, p)
        G.append((torch.cat([am, km]), torch.cat([ac, kc]), torch.cat([ao, ko])))
    print(f"가우시안 준비 끝 ({time.time()-t0:.0f}s), 팔 {len(am)}개 + 칼 {len(km)}개", flush=True)

    def render_alpha(i, vm):
        means, covs, op = G[i]
        col = torch.ones(len(means), 1, device=dev)
        _, alpha, _ = rasterization(means, torch.zeros(len(means), 4, device=dev), torch.zeros(len(means), 3, device=dev), op,
                                    col, vm[None], Kt, w, h, covars=covs, near_plane=0.05, packed=False)
        return alpha[0, :, :, 0]

    T0_inv = torch.tensor(np.linalg.inv(T0), dtype=torch.float32, device=dev)

    def iou_all(vm):
        with torch.no_grad():
            ious = []
            for i in range(len(G)):
                al = render_alpha(i, vm) > 0.5; mk = M[i] > 0.5
                ious.append(float((al & mk).sum() / ((al | mk).sum() + 1)))
        return np.array(ious)

    zero = torch.zeros(3, device=dev)
    iou0 = iou_all(viewmat_of(T0_inv, zero, zero))
    print(f"처음 겹침 IoU 평균 {iou0.mean():.3f}", flush=True)

    # ---- 칼끝·J 항 (왜곡 포함 투영, top 은 k1·k2 만)
    Kf = torch.tensor(K, dtype=torch.float32, device=dev); dist_t = torch.tensor(Dd, dtype=torch.float32, device=dev)

    def proj_t(P, vm):
        Pc = P @ vm[:3, :3].T + vm[:3, 3]
        x, y = Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2]
        r2 = x * x + y * y; s = 1 + dist_t[0] * r2 + dist_t[1] * r2 * r2
        return torch.stack([Kf[0, 0] * x * s + Kf[0, 2], Kf[1, 1] * y * s + Kf[1, 2]], 1)

    tip_term = None
    if a.tip_px:
        rows = {json.loads(l)["i"]: json.loads(l) for l in open(robot.DRIVE / "cut_photos/samples.jsonl")}
        Rk, pk = robot.knife_pose(kin.fk(rows[a.tip_photo]["q"]))
        tip = pk + Rk[:, 1] * robot.KNIFE["blade"]["len"]
        Jm = json.load(open(robot.DRIVE / "knife/knife_measure.json"))["J_px_per_cm"]
        Jm = torch.tensor([Jm["x"], Jm["y"], Jm["z"]], dtype=torch.float32, device=dev)          # 3×2
        Pts = torch.tensor(np.vstack([tip, tip + [0.01, 0, 0], tip + [0, 0.01, 0], tip + [0, 0, 0.01]]), dtype=torch.float32, device=dev)
        tpx = torch.tensor(a.tip_px, dtype=torch.float32, device=dev)

        def tip_term(vm):
            uv = proj_t(Pts, vm)
            e_tip = ((uv[0] - tpx) ** 2).sum() / 20.0 ** 2
            e_jac = (((uv[1:] - uv[0]) - Jm) ** 2).sum() / 1.5 ** 2
            return e_tip, e_jac

        with torch.no_grad():
            e0 = tip_term(viewmat_of(T0_inv, zero, zero))
        print(f"칼끝 항(처음): 칼끝 {float(e0[0]) ** 0.5 * 20:.0f} px 어긋남, J 차이 합 {float(e0[1]) ** 0.5 * 1.5:.1f} px/cm", flush=True)

    # ---- 3. 출발점: 카메라 좌표 x·y 이동 격자 (±15 cm, 2.5 cm 간격), 흐린 겹침으로 점수
    sub = list(range(0, len(G), max(1, len(G) // 8)))
    best = (-1, 0, 0)
    with torch.no_grad():
      if not a.start:
        for dx in np.arange(-0.15, 0.151, 0.025):
            for dy in np.arange(-0.15, 0.151, 0.025):
                vm = viewmat_of(T0_inv, zero, torch.tensor([dx, dy, 0.0], device=dev, dtype=torch.float32))
                s = 0.0
                for i in sub:
                    al = blur(render_alpha(i, vm)[None], 6)[0]; mk = blur(M[i][None], 6)[0]
                    s += float((al * mk).sum() / (torch.sqrt((al * al).sum() * (mk * mk).sum()) + 1e-6))
                if s > best[0]:
                    best = (s, dx, dy)
    print(f"격자 출발점: 카메라 x {best[1]*100:+.1f} cm, y {best[2]*100:+.1f} cm", flush=True)

    # ---- 4. 경사 하강 (흐림 12 → 6 → 2 px)
    wv = torch.zeros(3, device=dev, requires_grad=True)
    vv = torch.tensor([float(best[1]), float(best[2]), 0.0], device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([wv, vv], lr=3e-3)
    rng = np.random.default_rng(0)
    for it in range(a.iters):
        s = 12 if it < a.iters // 3 else (6 if it < 2 * a.iters // 3 else 2)
        if it == a.iters // 3 or it == 2 * a.iters // 3:
            for g_ in opt.param_groups:
                g_["lr"] *= 0.5
        vm = viewmat_of(T0_inv, wv, vv)
        loss = 0.0
        for i in rng.choice(len(G), size=min(8, len(G)), replace=False):
            al = blur(render_alpha(i, vm)[None], s); mk = blur(M[i][None], s)
            loss = loss + ((al - mk) ** 2).mean()
        if tip_term is not None:
            e_tip, e_jac = tip_term(vm)
            loss = loss + a.w_tip * e_tip + a.w_jac * e_jac
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 40 == 0 or it == a.iters - 1:
            print(f"  {it:4d} 흐림 {s:2d}px 손실 {float(loss):.4f} 회전 {np.degrees(wv.detach().cpu().numpy()).round(2)}° 이동 {(vv.detach().cpu().numpy()*100).round(2)} cm", flush=True)
    vm = viewmat_of(T0_inv, wv.detach(), vv.detach())
    iou1 = iou_all(vm)
    T1 = np.linalg.inv(vm.cpu().numpy().astype(np.float64))
    print(f"고친 뒤 IoU 평균 {iou1.mean():.3f} (처음 {iou0.mean():.3f}), 카메라 위치 {T0[:3,3].round(3)} → {T1[:3,3].round(3)}", flush=True)
    tip_report = None
    if tip_term is not None:
        with torch.no_grad():
            uv = proj_t(Pts, vm).cpu().numpy()
        tip_report = dict(tip_px_pred=uv[0].round(1).tolist(), tip_px_meas=list(a.tip_px),
                          J_pred=(uv[1:] - uv[0]).round(2).tolist(), J_meas=Jm.cpu().numpy().round(2).tolist())
        print("칼끝·J 결과:", json.dumps(tip_report), flush=True)

    # ---- 5. 저장: 고친 카메라, 겹침 그림
    res = dict(cams, T_base_cam=T1.tolist(), T_base_cam_before=T0.tolist(), refined="12-08 calib_top_from_arm.py: 팔 모양 겹침으로 외부 자세 6개 값만 고침(K·왜곡 그대로)",
               iou_before=float(iou0.mean()), iou_after=float(iou1.mean()), frames=[int(p[0]) for p in picks], rec=a.rec,
               shift_cm=(vv.detach().cpu().numpy() * 100).round(2).tolist(), rot_deg=np.degrees(wv.detach().cpu().numpy()).round(3).tolist(),
               tip_check=tip_report, start=a.start)
    json.dump(res, open(out / "top_cam_refined.json", "w"), indent=1)
    json.dump(dict(iou_before=iou0.round(3).tolist(), iou_after=iou1.round(3).tolist()), open(out / "log.json", "w"))
    vm0 = viewmat_of(T0_inv, zero, zero)
    for j, i in enumerate(np.linspace(0, len(G) - 1, 4).round().astype(int)):
        tiles = []
        for v_ in (vm0, vm):
            with torch.no_grad():
                al = render_alpha(int(i), v_).cpu().numpy()
            al = cv2.resize(al, (W, H)) > 0.5
            im = reals[int(i)].copy()
            cnt, _ = cv2.findContours(al.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cnt, -1, (0, 0, 255), 3)
            tiles.append(im)
        cv2.imwrite(str(out / f"overlay_{j}.jpg"), np.hstack(tiles)[::2, ::2], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"끝 ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
