"""[ours] 실기 녹화 → 에피소드 2개 프레임 목록 (30 fps 기준)
입력  real_raw/<rec>/states.jsonl (t [s], q_deg 8개, ~20 Hz) · meta.json (t_start)
출력  real_segments.json: 에피소드마다 [(rec, 영상 프레임 k, q_rad 7개)] — 정지 구간(1 s 창 관절 변화 < 0.3°, 2 s 넘게)은 0.5 s만 남김
"""
import json, sys
from pathlib import Path
import numpy as np

R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "real_raw"
FPS, IDLE_DEG, IDLE_MIN_S, KEEP_S = 30, 0.3, 2.0, 0.5
P1, P2 = "tofu9_real_20261208", "tofu9_real_20261208_part2"
EPISODES = {  # (녹화, 시작 s, 끝 s) — 녹화 시작 기준 시각, 사람 손 구간 제외
    "real_ep1": [(P1, 730.0, 1491.3), (P2, 0.0, 805.0)],
    "real_ep2": [(P2, 840.0, 1249.0), (P2, 1259.0, 1901.5)],
}


def load(rec):
    t0 = json.load(open(R / rec / "meta.json"))["t_start"]
    S = [json.loads(l) for l in open(R / rec / "states.jsonl")]
    t = np.array([s["t"] - t0 for s in S]); q = np.array([s["q_deg"][:7] for s in S])
    return t, q


def frames(rec, a, b, cache={}):
    if rec not in cache:
        cache[rec] = load(rec)
    t, q = cache[rec]
    k = np.arange(int(np.ceil(a * FPS)), int(b * FPS))
    qk = np.stack([np.interp(k / FPS, t, q[:, j]) for j in range(7)], 1)
    return k, qk


out, stats = {}, {}
for ep, parts in EPISODES.items():
    K, Q, REC = [], [], []
    for rec, a, b in parts:
        k, qk = frames(rec, a, b)
        K += list(k); Q += list(qk); REC += [rec] * len(k)
    Q = np.array(Q); n = len(Q); w = FPS                     # 1 s 창
    rng = np.array([np.ptp(Q[max(0, i - w // 2):i + w // 2 + 1], 0).max() for i in range(n)])
    idle = rng < IDLE_DEG
    keep = np.ones(n, bool); i = 0
    while i < n:
        if idle[i]:
            j = i
            while j < n and idle[j]:
                j += 1
            if (j - i) / FPS > IDLE_MIN_S:
                keep[i + int(KEEP_S * FPS):j] = False
            i = j
        else:
            i += 1
    sel = np.where(keep)[0]
    out[ep] = [{"rec": REC[i], "k": int(K[i]), "q": np.radians(Q[i]).round(5).tolist()} for i in sel]
    stats[ep] = {"원래_s": round(n / FPS, 1), "남김_s": round(len(sel) / FPS, 1), "프레임": int(len(sel)),
                 "정지_비율": round(1 - len(sel) / n, 3)}
json.dump({"fps": FPS, "rule": f"1 s 창 관절 변화 < {IDLE_DEG}° 가 {IDLE_MIN_S} s 넘으면 {KEEP_S} s만 남김",
           "episodes": EPISODES, "frames": out}, open(R.parent / "real_segments.json", "w"))
print(json.dumps(stats, ensure_ascii=False, indent=1))
