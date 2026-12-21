"""이슈 #2 T2 그림·영상: D 입력 | edge | blur (씨앗 2025·2026) 를 나란히, 정답 알파 윤곽(초록)을 덧그림.
  python make_t2_visuals.py   → outputs/sim_transfer_r1/compare/{t2_<view>_sheet.jpg, t2_<view>_side.mp4, t2_pieces_t129.jpg}
"""
from pathlib import Path
import cv2, numpy as np, subprocess
R = Path(__file__).resolve().parents[4] / "outputs/sim_transfer_r1"
INP = R / "inputs"; GEN = R / "gen/eager"; OUT = R / "compare"; OUT.mkdir(exist_ok=True)


def frames(p):
    c = cv2.VideoCapture(str(p)); o = []
    while True:
        ok, f = c.read()
        if not ok:
            return o
        o.append(f)


def outline(img, a, col=(60, 255, 60)):
    m = (cv2.resize(a[..., 0], img.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    o = img.copy(); cv2.drawContours(o, cs, -1, col, 2); return o


def lab(img, t):
    o = img.copy(); cv2.putText(o, t, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4); cv2.putText(o, t, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2); return o


for view, size in (("top", (736, 544)), ("wrist", (640, 640))):
    d = frames(INP / f"ep0_r2b_{view}_D_t009-129_10hz.mp4"); a = frames(INP / f"ep0_r2b_{view}_D_alpha_t009-129_10hz.mp4")
    cols = [("D input (sim)", [cv2.resize(f, size, interpolation=cv2.INTER_CUBIC) for f in d])]
    for c in ("edge", "blur"):
        for s in (2025, 2026):
            cols.append((f"{c} s{s}", frames(GEN / f"t2_r2b_{view}_{c}_s{s}/vision.mp4")))
    n = min(len(x[1]) for x in cols)
    # 영상: 위 줄 그대로, 아래 줄 알파 윤곽(씨앗 2025 만, 폭 줄이려고 D·edge·blur 셋)
    sel = [cols[0], cols[1], cols[3]]
    tmp = OUT / f"t2_{view}_side_raw.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (size[0] * 3, size[1] * 2))
    for t in range(n):
        top = np.hstack([lab(f[t], name) for name, f in sel])
        bot = np.hstack([lab(outline(f[t], a[t]), name + " + alpha") for name, f in sel])
        vw.write(np.vstack([top, bot]))
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-vf", "scale=iw/2:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                    str(OUT / f"t2_{view}_side.mp4")], check=True); tmp.unlink()
    # 그림: 프레임 0·40·80·120 × 5열(알파 윤곽)
    rows = [np.hstack([lab(outline(f[t], a[t]), f"{name} t{t}") for name, f in cols]) for t in (0, 40, 80, min(120, n - 1))]
    sheet = np.vstack(rows); cv2.imwrite(str(OUT / f"t2_{view}_sheet.jpg"), cv2.resize(sheet, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # 마지막 프레임 조각 확대(알파 상자 주변)
    m = a[n - 1][..., 0] > 60; ys, xs = np.nonzero(m)
    sx, sy = size[0] / a[0].shape[1], size[1] / a[0].shape[0]
    pad = 12 if view == "top" else 20
    x0, x1 = int(max(0, (xs.min() - pad) * sx)), int(min(size[0], (xs.max() + pad) * sx))
    y0, y1 = int(max(0, (ys.min() - pad) * sy)), int(min(size[1], (ys.max() + pad) * sy))
    crops = [lab(cv2.resize(f[n - 1][y0:y1, x0:x1], (300, int(300 * (y1 - y0) / (x1 - x0)))), name) for name, f in cols]
    al = cv2.resize(a[n - 1], size)[y0:y1, x0:x1]
    crops.insert(1, lab(cv2.resize(al, crops[0].shape[1::-1]), "alpha t129"))
    cv2.imwrite(str(OUT / f"t2_{view}_pieces_t129.jpg"), np.hstack(crops), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(view, n, "frames ok")
