"""12-11 고기(생 돼지 pork_v2) Sim-Transfer 비교 영상: 시뮬 | edge | blur (씨앗 2025).
  - pork_<view>_side.mp4 : 화면 전체 나란히(위·칼 가까이)
  - pork_top_zoom.mp4    : 위 카메라에서 고기 둘레만 확대(736×544 의 (120,290) 220×165 → 480×360)
  - pork_stills.jpg      : 다섯 순간
  python make_pork_visuals.py → outputs/sim_transfer_r1/compare/
"""
from pathlib import Path
import cv2, numpy as np, subprocess
R = Path(__file__).resolve().parents[4] / "outputs/sim_transfer_r1"
INP, GEN, OUT = R / "inputs", R / "gen/eager", R / "compare"
W, H = 736, 544
ZOOM = (120, 290, 220, 165)


def frames(p):
    c = cv2.VideoCapture(str(p)); o = []
    while True:
        ok, f = c.read()
        if not ok:
            return o
        o.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) if f.shape[1] != W else f)


def lab(img, t, k=0.8):
    o = img.copy()
    for col, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(o, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, k, col, th)
    return o


def write(path, fr_list, fps=25):
    tmp = path.with_name(path.stem + "_raw.mp4")
    h, w = fr_list[0].shape[:2]
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in fr_list:
        vw.write(f)
    vw.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", str(path)], check=True)
    tmp.unlink()


stills = []
for view in ("top", "face"):
    cols = [("sim (input)", frames(INP / f"pork_{view}.mp4"))]
    for c in ("edge", "blur"):
        p = GEN / f"pork_{view}_{c}_s2025/vision.mp4"
        if p.exists():
            cols.append((f"Cosmos3 Sim-Transfer {c}", frames(p)))
    n = min(len(x[1]) for x in cols)
    side = [np.hstack([lab(f[t], name) for name, f in cols]) for t in range(n)]
    write(OUT / f"pork_{view}_side.mp4", [cv2.resize(s, None, fx=0.75, fy=0.75) for s in side])
    for t in np.linspace(0, n - 1, 5).astype(int):
        stills.append(cv2.resize(lab(side[t], f"{view} t={t / 25:.1f}s", 0.7), None, fx=0.5, fy=0.5))
    if view == "top":
        x, y, cw, ch = ZOOM
        z = [np.hstack([lab(cv2.resize(f[t][y:y + ch, x:x + cw], (480, 360), interpolation=cv2.INTER_CUBIC), name.replace("Cosmos3 Sim-Transfer ", ""))
                        for name, f in cols]) for t in range(n)]
        write(OUT / "pork_top_zoom.mp4", z)
        cv2.imwrite(str(OUT / "pork_top_zoom_stills.jpg"), np.vstack([z[t] for t in np.linspace(0, n - 1, 6).astype(int)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(view, n, [c[0] for c in cols])
cv2.imwrite(str(OUT / "pork_stills.jpg"), np.vstack(stills), [cv2.IMWRITE_JPEG_QUALITY, 88])
