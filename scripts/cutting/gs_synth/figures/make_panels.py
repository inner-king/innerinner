"""[ours] 논문 그림(파이프라인)용 패널 이미지를 실제 데이터에서 뽑는다. numpy · matplotlib · Pillow + ffmpeg.
  SCEN_RENDER=<원본 scen_render 폴더> SRC_ROOT=<8_DoF_arm> python figures/make_panels.py
입력: 원본 자료 레이아웃(8_DoF_arm/scen_render: _rec/ · tofu_slice4_01/video/, lidar_recorder/captures/) — 저장소 밖(reports/93_gs_synth)
출력: figures/img/*.jpg|png  (이 저장소의 media/figures/ 가 12-11 결과)
"""
import gzip
import json
import os
import struct
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SR = Path(os.environ.get("SCEN_RENDER", HERE.parent))
ROOT = Path(os.environ.get("SRC_ROOT", SR.parent))
OUT = HERE / "img"; OUT.mkdir(exist_ok=True)
CAP = ROOT / "lidar_recorder/captures/20261207_191906_부엌녹화2"
REC = SR / "_rec/tofu_slice4_01"
VID = SR / "tofu_slice4_01/video"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 9, "axes.linewidth": 0.6})
PCOL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def save_jpg(im, name, w):
    im = im.convert("RGB"); h = round(im.height * w / im.width)
    im.resize((w, h), Image.LANCZOS).save(OUT / name, quality=88)


# (a) RGB-D 캡처: RGB 한 장 + 같은 프레임 LiDAR 깊이
fid = 800
rgb = Image.open(CAP / f"rgb/{fid:06d}.jpg"); save_jpg(rgb, "cap_rgb.jpg", 520)
d = np.array(Image.open(CAP / f"depth/{fid:06d}.png")).astype(np.float32) / 1000.0
v = np.clip((d - np.percentile(d[d > 0], 2)) / (np.percentile(d, 98) - np.percentile(d[d > 0], 2)), 0, 1)
dep = (plt.get_cmap("turbo")(v)[..., :3] * 255).astype(np.uint8)
save_jpg(Image.fromarray(dep).resize((rgb.width, rgb.height), Image.NEAREST), "cap_depth.jpg", 520)

# (b) ARKit 카메라 궤적(4029 프레임, 60 fps) + 120 프레임마다 시선 방향
P_, Z_ = [], []
for line in open(CAP / "frames.jsonl"):
    T4 = np.array(json.loads(line)["T"]).reshape(4, 4); P_.append(T4[:3, 3]); Z_.append(-T4[:3, 2])
P_, Z_ = np.array(P_), np.array(Z_)
fig = plt.figure(figsize=(2.6, 2.0), dpi=220); ax = fig.add_subplot(projection="3d")
ax.plot(P_[:, 0], P_[:, 2], P_[:, 1], lw=0.8, color="#333333")
for i in range(0, len(P_), 120):
    a, b = P_[i], P_[i] + 0.12 * Z_[i]
    ax.plot([a[0], b[0]], [a[2], b[2]], [a[1], b[1]], lw=0.7, color="#C44E52")
ax.scatter(P_[::120, 0], P_[::120, 2], P_[::120, 1], s=3, color="#C44E52")
ax.view_init(elev=35, azim=-70); ax.set_box_aspect(np.ptp(P_[:, [0, 2, 1]], 0) + 0.15)
ax.set_axis_off()
fig.savefig(OUT / "poses.png", bbox_inches="tight", pad_inches=0.02, transparent=True); plt.close(fig)
print("poses", len(P_))

# (b) GS 렌더(배경), env 조명, 높이 지도
save_jpg(Image.open(SR / "_assets/bg_oblique.png"), "gs_oblique.jpg", 640)
z = np.load(SR / "_assets/surf.npz")
H = np.where(z["keep"], z["H"], np.nan)
fig, ax = plt.subplots(figsize=(2.6, 2.6), dpi=200)
ax.imshow(H * 1000, cmap="viridis", origin="lower"); ax.set_axis_off()
fig.savefig(OUT / "heightmap.png", bbox_inches="tight", pad_inches=0, transparent=True); plt.close(fig)



# (d) 관절 궤적 Q (60 Hz, 7 관절) + 칼질 구간 음영
T = json.load(open(REC / "traj.json"))
Q = np.array(T["Q"]); t = np.arange(len(Q)) / T["fps_q"]
fig, ax = plt.subplots(figsize=(2.3, 1.55), dpi=260)
ph = T["phases"] + [[len(Q), "end"]]
for (a, name), (b, _) in zip(ph[:-1], ph[1:]):
    if "자르기" in name: ax.axvspan(a / 60, b / 60, color="#e8e8e8", lw=0)
for j in range(Q.shape[1]):
    ax.plot(t, np.degrees(Q[:, j]), lw=1.0, color=plt.get_cmap("tab10")(j), label=f"$q_{j + 1}$")
ax.set_xlabel("time [s]", fontsize=7.5); ax.set_ylabel("joint [deg]", fontsize=7.5); ax.tick_params(labelsize=7, length=2); ax.set_xlim(0, t[-1])
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(ncol=4, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.32), handlelength=1.0, columnspacing=0.8)
fig.savefig(OUT / "traj.png", bbox_inches="tight", transparent=True); plt.close(fig)


# (e) MPM 입자: 프레임 3장, 조각별 색
def load_trp(path):
    b = open(path, "rb").read(); assert b[:4] == b"TRP1"
    N, nf, fps, chunk, nc = struct.unpack_from("<5I", b, 4)
    scale, *origin = struct.unpack_from("<4f", b, 24)
    o = 40 + nf; o += (-o) % 4
    off = np.frombuffer(b, np.uint32, nc + 1, o)
    return dict(b=b, N=N, nf=nf, chunk=chunk, scale=scale, origin=np.array(origin, np.float32), off=off)


def decode_chunk(r, c):
    raw = np.frombuffer(gzip.decompress(r["b"][r["off"][c]:r["off"][c + 1]]), np.uint8)
    N = r["N"]; M = 3 * N; F = min(r["chunk"], r["nf"] - c * r["chunk"])
    lo = raw[:F * M]; hi = raw[F * M:2 * F * M]; o = 3 * F * M
    pc = raw[o:o + F * N]
    d = (lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)).view(np.int16).reshape(F, 3, N).astype(np.int32)
    q = np.empty_like(d); q[0] = np.cumsum(d[0], axis=1)
    for f in range(1, F): q[f] = q[f - 1] + d[f]
    q = ((q + 32768) % 65536 - 32768).astype(np.int16)
    P = q.astype(np.float32).transpose(0, 2, 1) * r["scale"] + r["origin"]
    return P, (np.cumsum(pc.reshape(F, N).astype(np.int32), axis=0) % 256).astype(np.uint8)


r = load_trp(REC / "parts.trp")
yaw = np.radians(json.load(open(REC / "traj.json"))["rec"]["yaw_deg"])
for k, f in enumerate([0, 300, r["nf"] - 1]):
    P, pc = decode_chunk(r, f // r["chunk"]); P, pc = P[f % r["chunk"]], pc[f % r["chunk"]]
    c = P.mean(0) if k == 0 else c  # noqa: F821
    X = P - c; cr, sr_ = np.cos(-yaw), np.sin(-yaw)
    x, y, zz = cr * X[:, 0] - sr_ * X[:, 1], sr_ * X[:, 0] + cr * X[:, 1], X[:, 2]
    fig = plt.figure(figsize=(2.4, 1.9), dpi=220); ax = fig.add_subplot(projection="3d")
    col = np.array([PCOL[i % 5] if i != 255 else "#999999" for i in pc])
    o = np.argsort(x - y)
    ax.scatter(x[o] * 100, y[o] * 100, zz[o] * 100, s=0.25, c=col[o], linewidths=0, depthshade=False)
    ax.view_init(elev=28, azim=-60); ax.set_box_aspect((1, 0.6, 0.35)); ax.set_axis_off()
    fig.savefig(OUT / f"mpm_{k}.png", bbox_inches="tight", pad_inches=0, transparent=True); plt.close(fig)
    print("mpm", f, "pieces", len(set(pc.tolist()) - {255}))

# (f) 렌더 프레임: oblique 3장 + top · wrist 1장
for name, view, ts in [("r_obl", "oblique", [1.0, 10.0, 19.0]), ("r_top", "top", [19.0])]:
    for i, ts_ in enumerate(ts):
        o = OUT / f"{name}_{i}.jpg"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(ts_), "-i", str(VID / f"tofu_slice4_01_{view}.mp4"),
                        "-frames:v", "1", "-vf", "scale=480:-1", "-q:v", "3", str(o)], check=True)
print("done", sorted(p.name for p in OUT.iterdir()))

# 투명 PNG 여백 자르기
for f in ["poses.png", "heightmap.png", "traj.png", "mpm_0.png", "mpm_1.png", "mpm_2.png"]:
    im = Image.open(OUT / f); bb = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    im.crop((max(bb[0] - 4, 0), max(bb[1] - 4, 0), min(bb[2] + 4, im.width), min(bb[3] + 4, im.height))).save(OUT / f)
    print(f, Image.open(OUT / f).size)
