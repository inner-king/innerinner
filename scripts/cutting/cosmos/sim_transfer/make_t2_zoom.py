"""이슈 #2 T2 탑(부엌 위) 화면에서 오이 둘레만 확대한 비교 영상(12-11 사용자 요청 "야채 부분 더 확대").
알파 전체 프레임 범위(304×224 에서 x 102~129, y 142~171)를 가운데 두고 칼이 들어오는 왼쪽까지 4:3 로 자름 → 3배 확대.
칸: D 입력 | D 입력 + 정답 알파 윤곽(초록) | edge s2025 | edge s2026 | blur s2025 | blur s2026
  python make_t2_zoom.py  → outputs/sim_transfer_r1/compare/t2_top_zoom.mp4 (+ t2_top_zoom_stills.jpg)
"""
from pathlib import Path
import cv2, numpy as np, subprocess
R = Path(__file__).resolve().parents[4] / "outputs/sim_transfer_r1"
INP, GEN, OUT = R / "inputs", R / "gen/eager", R / "compare"
W, H = 736, 544
X0, Y0, CW, CH = 160, 290, 240, 180          # 736×544 좌표의 자르는 상자(오이 247~312 × 345~415 둘레)
PW, PH = 480, 360                            # 칸 크기(2배; 화면 원래 대비 약 2배 = 입력 304 폭 대비 약 5배)


def frames(p):
    c = cv2.VideoCapture(str(p)); o = []
    while True:
        ok, f = c.read()
        if not ok:
            return o
        o.append(f)


def crop(f):
    f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) if f.shape[1] != W else f
    return cv2.resize(f[Y0:Y0 + CH, X0:X0 + CW], (PW, PH), interpolation=cv2.INTER_CUBIC)


def lab(img, t):
    o = img.copy()
    for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(o, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, th)
    return o


d = frames(INP / "ep0_r2b_top_D_t009-129_10hz.mp4"); a = frames(INP / "ep0_r2b_top_D_alpha_t009-129_10hz.mp4")
cols = [("D input (sim)", d)] + [(f"{c} s{s}", frames(GEN / f"t2_r2b_top_{c}_s{s}/vision.mp4")) for c in ("edge", "blur") for s in (2025, 2026)]
n = min(len(x[1]) for x in cols)


def alpha_panel(t):
    p = crop(d[t]); m = (crop(a[t])[..., 0] > 127).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(p, cs, -1, (60, 255, 60), 2)
    return p


tmp = OUT / "t2_top_zoom_raw.mp4"
vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (PW * 3, PH * 2))
stills = []
for t in range(n):
    p = [lab(crop(cols[0][1][t]), cols[0][0]), lab(alpha_panel(t), "D + alpha (green)")] + [lab(crop(f[t]), name) for name, f in cols[1:]]
    for q in p:
        cv2.putText(q, f"t{t + 9}", (PW - 70, PH - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    fr = np.vstack([np.hstack(p[:3]), np.hstack(p[3:])])
    vw.write(fr)
    if t in (0, 40, 70, 90, n - 1):
        stills.append(cv2.resize(fr, None, fx=0.5, fy=0.5))
vw.release()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(OUT / "t2_top_zoom.mp4")], check=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-vf", "setpts=2*PTS", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(OUT / "t2_top_zoom_half.mp4")], check=True)
tmp.unlink()
cv2.imwrite(str(OUT / "t2_top_zoom_stills.jpg"), np.vstack(stills), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("ok", n)
