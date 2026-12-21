"""[12-10] 감자·생 돼지 입자 색 (reports/92). scripts/render_surface.py(11-12·11-20 저녁 판)의 색 함수를 그대로 옮겼다.
그 파일은 맨 위에서 open3d 를 불러 Colab 시뮬 환경에 없으므로, numpy 만 쓰는 부분만 여기에 둔다.
R = 처음 자리(모양 좌표, m), depth = 겉면(껍질)까지 깊이(m), skin = 껍질 쪽 무게(0~1). 돌려주는 것 sRGB 0~1 (N, 3).
"""
import numpy as np


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(c0, c1, w):
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    c0, c1 = (c0[None] if c0.ndim == 1 else c0), (c1[None] if c1.ndim == 1 else c1)
    return c0 * (1 - w[:, None]) + c1 * w[:, None]


def hash01(*ints):
    h = np.zeros_like(ints[0], dtype=np.uint64)
    for k, v in zip((73856093, 19349663, 83492791), ints):
        h ^= (v.astype(np.int64).astype(np.uint64) * np.uint64(k))
    h = (h ^ (h >> np.uint64(13))) * np.uint64(0x5bd1e995)
    return ((h ^ (h >> np.uint64(15))) & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def vnoise(p, scale):
    """부드러운 3D 값 잡음(-1~1). p (M,3) m, scale m."""
    g = p / scale
    i0 = np.floor(g).astype(np.int64)
    f = g - i0
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * hash01(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz)
    return out * 2 - 1


def potato_colors(R, depth, skin):
    """감자: 단면 = 옅은 노란 크림색 + 겉면에서 3~4mm 안쪽의 옅은 관다발 고리. 껍질 = 연갈색 + 짙은 얼룩·작은 눈."""
    n1, n2 = vnoise(R, 0.004), vnoise(R + 0.53, 0.0010)
    col = np.asarray([0.97, 0.91, 0.66])[None] * (1 + 0.02 * n1 + 0.015 * n2)[:, None]
    ring = np.exp(-((depth - 0.0036 - 0.0005 * n1) / 0.00045) ** 2)
    col = mix(col, [0.90, 0.85, 0.62], ring * 0.6)
    col = mix(col, [0.93, 0.86, 0.60], smoothstep(0.0012, 0.0004, depth) * 0.6)
    sk = mix([0.70, 0.54, 0.34], [0.58, 0.43, 0.26], smoothstep(0.1, 0.8, vnoise(R + 1.1, 0.005)))
    sk = mix(sk, [0.45, 0.33, 0.20], smoothstep(0.6, 0.9, vnoise(R + 3.1, 0.0012)) * 0.6)
    eye = smoothstep(0.82, 0.95, vnoise(R + 5.7, 0.006))
    sk = mix(sk, [0.40, 0.28, 0.17], eye * 0.7)
    sk = sk * (1 + 0.06 * n2)[:, None]
    w_rim = smoothstep(0.0005, 0.0002, depth) * 0.85
    w = np.maximum(smoothstep(0.30, 0.65, skin), w_rim)
    return np.clip(mix(col, sk, w), 0, 1)


def new_food_colors(cat, R, depth, skin, base_skin, base_flesh):
    """새 식재료 색(render_surface._new_food_colors 의 생 돼지 덩이 부분 + 공통). 그 밖 재료는 바탕 색만."""
    n1 = vnoise(R, 0.004)
    flesh = np.asarray(base_flesh, float)[None] * (1 + 0.02 * n1)[:, None]
    sk = np.asarray(base_skin, float)[None] * (1 + 0.05 * vnoise(R + 0.3, 0.0015))[:, None]
    w_skin = np.maximum(smoothstep(0.30, 0.65, skin), smoothstep(0.0012, 0.0006, depth))
    if cat in ("pork_slab", "pork_slab10"):  # 생 돼지고기 — 근섬유 결(y 방향)·근막 줄, 드문 마블링, +y 긴 가장자리 지방 띠
        x, y = R[:, 0], R[:, 1]
        y_out = np.zeros_like(y)
        for _ in range(3):
            ang = np.arctan2(y_out / 0.026, x / 0.035)
            rad = 1 + 0.05 * np.sin(3 * ang + 0.7) + 0.035 * np.sin(5 * ang + 2.1) + 0.02 * np.sin(7 * ang + 0.3)
            y_out = 0.026 * rad * np.clip(1 - (np.abs(x) / (0.035 * rad)) ** 4, 0.0, None) ** 0.25
        d_y = y_out - y
        t_fat = 0.0055 + 0.0012 * vnoise(R * np.array([0.3, 1.0, 1.0]) + 0.9, 0.006)
        side = smoothstep(-0.002, 0.003, y)
        fat = smoothstep(t_fat + 0.0003, t_fat - 0.0003, d_y) * side
        fib = vnoise(R * np.array([1.0, 0.12, 1.0]), 0.00045)
        lean = np.asarray([0.73, 0.31, 0.32])[None] * (1 + 0.10 * fib + 0.04 * n1)[:, None]
        bundle = np.abs(vnoise(R * np.array([1.0, 0.10, 1.0]) + 5.1, 0.0016))
        lean = mix(lean, [0.86, 0.66, 0.64], smoothstep(0.045, 0.0, bundle) * 0.45)
        marb = smoothstep(0.62, 0.78, vnoise(R * np.array([0.6, 0.15, 0.6]) + 1.7, 0.0018))
        lean = mix(lean, [0.95, 0.88, 0.84], marb * 0.7)
        inner = np.abs(d_y - (0.016 + 0.003 * np.sin(x / 0.011 + 1.3) + 0.0015 * vnoise(R + 7.7, 0.005)))
        w_in = 0.0002 + 0.0004 * smoothstep(-0.3, 0.6, vnoise(R * np.array([1.0, 0.3, 1.0]) + 3.9, 0.008))
        lean = mix(lean, [0.94, 0.89, 0.82], smoothstep(w_in, w_in * 0.4, inner) * side * smoothstep(0.004, 0.012, y_out) * 0.85)
        fatcol = np.asarray([0.95, 0.91, 0.84])[None] * (1 + 0.03 * vnoise(R + 0.9, 0.002))[:, None]
        seam = np.exp(-((d_y - t_fat) / 0.0004) ** 2) * side
        flesh = mix(mix(lean, fatcol, fat), [0.90, 0.76, 0.74], seam * 0.5)
        w_skin = w_skin * 0.0
    return np.clip(mix(flesh, sk, w_skin), 0, 1)
