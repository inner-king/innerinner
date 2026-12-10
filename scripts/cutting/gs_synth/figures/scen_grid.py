"""시나리오 10개 마지막 프레임 조각 탑뷰(두부 축으로 돌림) → img/sc_XX.png. ~/.venvs/kbdviz/bin/python3 scen_grid.py"""
import json, importlib.util, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
H = Path(__file__).resolve().parent
src = (H / "make_panels.py").read_text()
ns = {"__file__": str(H / "make_panels.py")}; exec(src[:src.index('r = load_trp(REC / "parts.trp")')], ns)
PC = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
for i in range(1, 11):
    R = H.parent / f"_rec/tofu_slice4_{i:02d}"
    r = ns["load_trp"](R / "parts.trp"); f = r["nf"] - 1
    P, pc = ns["decode_chunk"](r, f // r["chunk"]); P, pc = P[f % r["chunk"]], pc[f % r["chunk"]]
    yaw = np.radians(json.load(open(R / "traj.json"))["rec"]["yaw_deg"])
    X = P - P.mean(0); c, s = np.cos(-yaw), np.sin(-yaw)
    x, y = c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1]
    ids, cnt = np.unique(pc, return_counts=True); big = [k for k, n in zip(ids, cnt) if n >= 200 and k != 255]
    # 조각 색: x 중앙값 순서로 고정
    order = sorted(big, key=lambda k: np.median(x[pc == k])); cmap = {k: PC[j % 5] for j, k in enumerate(order)}
    col = np.array([cmap.get(k, "#bbbbbb") for k in pc])
    fig = plt.figure(figsize=(2.2, 1.6), dpi=200); ax = fig.add_axes([0, 0, 1, 1])
    ax.scatter(x * 100, y * 100, s=1.1, c=col, linewidths=0); ax.set_aspect("equal")
    ax.set_xlim(-6.5, 6.5); ax.set_ylim(-4.2, 4.2); ax.set_axis_off()
    fig.savefig(H / f"img/sc_{i:02d}.png", transparent=True); plt.close(fig)
    print(i, len(big))
