"""같은 식재료 안에서 크기·모양·단단함을 에피소드마다 무작위로 (2026-11-27, reports/84): 두부·오이·애호박.

  # 모양 만들기(cutsim 환경) + 한눈에 보기 그림
  python scripts/cutting/food/food_variation.py --food cucumber --seeds 0-11 \\
      --sheet sheet_cucumber.png
  # 한 seed 의 json 경로(없으면 만듦) — food_robot_episodes.py --vary_food 가 에피소드마다 부름
  python scripts/cutting/food/food_variation.py --food tofu --seeds 3 --print_json
  # 시험용: 정해 둔 z 로(가장 무르고 작은 판 = 모두 −2)
  ... --food tofu --seeds 0 --fix E=-2,Gc=-2,rho=-2,Lx=-2,Wy=-2,Hz=-2 --print_json

무엇 (11-27 사용자 결정: 물성·크기는 '적당한 값 기준, 편차 크지 않은 가우시안', 모양은 '살짝 휜 정도' 위주, 두부 → 애호박·오이 먼저)
- 값 = 가운데 × (1 + CV × z). z = 표준 정규를 ±2 에서 자른 것(밖이면 다시 뽑음 — 드물게 나오는 엉뚱한 값을 막음).
  가운데가 0 인 값(휨)은 표준편차 × z. --scale 로 CV 를 한꺼번에 키우거나 줄임(0 = 가운데 값만).
- 물성: 영률 E(단단함. og_veg_cut.py --E 가 인장 강도 E/10 을 함께 바꿈 — 팀원 재료 규칙과 같음), 파괴 에너지 G_c, 밀도.
  두부는 이완 영률(E/4, 팀원 FIRM_TOFU 규칙)도 E 를 따라감. G_c 는 솔버 한계 Pi = G_c/(E·dx) ≤ 0.157 의 95 % 를 넘으면 자름(json 에 적음).
  ν(푸아송 비)·칼 마찰·접착은 여기서 안 바꿈(접착은 food_robot_episodes.py --wet_lognormal 이 이미 에피소드마다 뽑음).
- 크기: 오이·애호박 = 지름, 두부 = 가로(x, 칼질이 나아가는 방향)·세로(y)·높이(z).
- 모양: 오이·애호박 = 전체 채소(오이 23 cm·애호박 22 cm)가 도마 면 안에서 살짝 휨(활꼴 높이 sag, 왼쪽/오른쪽은 z 부호).
  시뮬은 계산량 때문에 끝 40 mm 만 계산하므로 그 끝 토막을 잘라 쓴다 → 휜 만큼 끝 토막이 칼질 방향에 대해 비스듬해진다(sag 12 mm 면 약 10°).
  토막 안의 굽음 자체는 1 mm 아래라 화면에서 거의 안 보인다(전체 채소를 그려야 보임 — reports/84 README).
  끝은 칼질 방향에 수직으로 2 mm 더 잘라 평평하게(cucumber_k40t 와 같은 '꼭지 자른' 끝). 두부 = 모서리 둥글기.
- 결과: <out>/<food>_s<seed>_<해시>{.obj,_occ.npz,.json}(+ 오이·애호박은 _src.obj = 자르기 전 토막, 화면 메쉬가 잘린 면을 속살로 그리는 데 씀).
  11-27 저녁(사용자 "그려 줘"): 오이·애호박은 화면 전용 '나머지 채소'도 만든다(_rest.obj 몸통 + _rest_stem.obj 꼭지, json "rest") —
  휜 전체 채소에서 토막 뒤 전부(먼 끝 둥근 끝·꼭지 포함). 물리(입자)는 그대로 40 mm, 그림만 23 cm 라 휨이 보인다.
  기본 모양(cucumber_k40t·zucchini_k40t)에는 --rest_for 로 붙인다(토막 뒷면 단면을 재서 같은 굵기의 곧은 채소).
  og_veg_cut.py --shape 가 읽는 꼴(veg_shape_prep.py·scripts/cutting/food/make_food_shapes.py 와 같음). json "variation" 에 뽑은 값·z 전부.
  해시는 뽑은 값·가운데 값·만드는 법 판(VERSION)에서 → 같은 seed 라도 설정을 바꾸면 새 파일.
가운데 값·CV 의 근거와 가정: reports/84_food_variation/README.md 1절(지름·두부 크기는 사서 재면 바꿀 것).
"""
import argparse
import hashlib
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1  # 모양 만드는 법을 바꾸면 올림(해시에 들어가 옛 파일을 안 씀)
PI_MAX = 0.157  # 팀원 솔버 G_c 한계 Pi = G_c / (E dx)
X_END = 0.033  # 오이·애호박 토막의 +x 끝(잘라 낸 끝면) 자리 — cucumber_k40t 와 같음
KEEP = 0.040  # 토막 길이(cucumber_k40t·zucchini_k40t 와 같음)
TRIM = 0.002  # 끝면을 평평하게 잘라 내는 깊이(휨으로 기운 끝면 너비에 더함)
H = 0.25e-3  # 점유 격자·마칭 큐브 칸 [m]

# 가운데 값과 CV(상대 표준편차). 휨 sag 만 (0, 표준편차 [m]).
SPEC = {
    # 오이(백다다기): 재료는 팀원 CUCUMBER(E 1.1 MPa = 문헌 0.85~1.4 의 가운데, G_c 125, ρ 995). 지름 30 mm = 지금 시뮬 오이.
    #   휨 표준편차 6 mm(23 cm 오이의 활꼴 높이, ±2σ = 12 mm 까지 — 가정).
    "cucumber": dict(kind="rod", veg="cucumber", E=(1.1e6, 0.10), Gc=(125.0, 0.15), rho=(995.0, 0.01), D=(0.030, 0.07),
                     sag=(0.0, 0.006), L_full=0.23, ridges=()),
    # 애호박: 재료는 팀원 ZUCCHINI(E 1.8 MPa, ρ 960) + G_c 125(reports/42·65 — 팀원 705 는 솔버 한계 넘음). 지름 40 mm(가정: 250~300 g·
    #   길이 22 cm 면 39~43 mm. 지금 시뮬 애호박 36 mm 보다 굵게). 휨은 오이의 절반(비닐을 씌워 키우는 인큐 애호박은 곧음 — 가정).
    #   겉 능선(5 개 1 %, 타원 1.2 %)은 scripts/cutting/food/make_veg_meshes.py zucchini 와 같음.
    "zucchini": dict(kind="rod", veg="zucchini", E=(1.8e6, 0.10), Gc=(125.0, 0.15), rho=(960.0, 0.01), D=(0.040, 0.07),
                     sag=(0.0, 0.003), L_full=0.22, ridges=((5, 0.010, 0.3), (2, 0.012, 0.0))),
    # 두부(부침): 재료는 팀원 FIRM_TOFU(E 26.4 kPa, G_c 3, ρ 1060, 이완 E/4·2 s). 크기 = 팀원 시뮬 기본 상자 80 × 50 × 30 mm
    #   (팀원 scripts/cutting/tofu_cutting_demo.py), 모서리 반지름 3 mm(가정).
    "tofu": dict(kind="block", veg="tofu_block", E=(26.4e3, 0.10), Gc=(3.0, 0.15), rho=(1060.0, 0.01), relaxed_ratio=0.25,
                 Lx=(0.080, 0.05), Wy=(0.050, 0.05), Hz=(0.030, 0.05), r_edge=(0.003, 0.20),
                 colors=dict(skin=[0.92, 0.89, 0.78], flesh=[0.96, 0.94, 0.86])),
}
# 11-27 화면 전용 '나머지 채소'(build_rest): 먼 끝 둥근 부분 길이(반지름 배), 꼭지 (반지름 배, 길이 m, 옆 색 sRGB), 꼭지 잘린 끝 색.
#   모양·색은 흔한 사진 어림(측정 아님). 바꾸면 REST_VERSION 을 올림 → 있던 _rest 파일을 다시 만듦(토막·물리 파일 이름은 그대로).
#   11-28: 애호박 꼭지 색을 한국 애호박 사진(꼭지가 몸통과 거의 같은 초록, 조금 어두움)에 맞춤 → REST_VERSION 2.
REST_VERSION = 3  # 3 = 11-28 꼭지 색을 껍질 기본색(0.34·0.50·0.20)보다 조금 어둡게
REST_SPEC = {
    "cucumber": dict(cap=1.6, stem=(0.16, 0.005, (0.33, 0.38, 0.18)), tip=(0.62, 0.62, 0.42)),
    "zucchini": dict(cap=1.1, stem=(0.27, 0.018, (0.30, 0.43, 0.15)), tip=(0.70, 0.73, 0.52)),
}
MAT_KEYS = ("E", "Gc", "rho")
SHAPE_KEYS = {"rod": ("D", "sag"), "block": ("Lx", "Wy", "Hz", "r_edge")}
UNITS = dict(E=("MPa", 1e-6), Gc=("J/m²", 1.0), rho=("kg/m³", 1.0), D=("mm", 1e3), sag=("mm", 1e3), Lx=("mm", 1e3),
             Wy=("mm", 1e3), Hz=("mm", 1e3), r_edge=("mm", 1e3), relaxed_E=("kPa", 1e-3))


def trunc_z(rng, k=2.0):
    """표준 정규를 ±k 에서 자른 값(밖이면 다시 뽑음)."""
    while True:
        z = float(rng.standard_normal())
        if abs(z) <= k:
            return z


def sample(food, seed, scale=1.0, fix_z=None, dx=1.67e-3):
    """seed 하나의 값(dict). fix_z = {이름: z} 면 그 값은 그 z 로(시험용). 다른 값의 뽑기는 fix_z 와 상관없이 같다."""
    S = SPEC[food]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 20261127, zlib.crc32(food.encode())]))  # 식재료마다 다른 줄기
    keys = MAT_KEYS + SHAPE_KEYS[S["kind"]]
    z = {k: trunc_z(rng) for k in keys}  # 늘 같은 순서로 모두 뽑음
    z.update({k: float(v) for k, v in (fix_z or {}).items()})
    val = {}
    for k in keys:
        c, s = S[k]
        val[k] = c + s * scale * z[k] if c == 0 else c * (1.0 + s * scale * z[k])
    gc_max = 0.95 * PI_MAX * val["E"] * dx
    clamped = val["Gc"] > gc_max
    if clamped:
        val["Gc"] = gc_max
    if "relaxed_ratio" in S:
        val["relaxed_E"] = S["relaxed_ratio"] * val["E"]
    return dict(food=food, seed=int(seed), scale=float(scale), version=VERSION, fixed=sorted(fix_z or {}),
                z={k: round(v, 4) for k, v in z.items()}, values={k: float(v) for k, v in val.items()},
                Gc_clamped=bool(clamped), dx_for_clamp=float(dx))


def name_of(var):
    S = {k: v for k, v in SPEC[var["food"]].items() if k != "colors"}
    key = json.dumps(dict(v=VERSION, spec=S, values={k: round(v, 9) for k, v in var["values"].items()}), sort_keys=True)
    return f"{var['food']}_s{var['seed']:04d}_{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def _occupancy(mesh, out):
    """점유 격자(칸 가운데가 메쉬 안인지) — veg_shape_prep.py 와 같은 방식."""
    import open3d as o3d

    lo, hi = mesh.bounds
    shape = np.ceil((hi - lo) / H).astype(int) + 1
    g = [lo[k] + (np.arange(shape[k]) + 0.5) * H for k in range(3)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    occ = sc.compute_occupancy(o3d.core.Tensor(P)).numpy().astype(bool).reshape(shape)
    np.savez_compressed(f"{out}_occ.npz", lo=lo, h=H, shape=shape, occ=np.packbits(occ.ravel()))
    return float(occ.mean())


def _centre(u, Rb):
    """가운데선 호 길이 u 의 점 (x, y)(굽히기 전 좌표: 굽음이 +y 쪽, u = 0 이 가운데)."""
    if math.isfinite(Rb):
        ph = np.asarray(u, float) / Rb
        return Rb * np.sin(ph), Rb * (1 - np.cos(ph))
    return np.asarray(u, float), np.zeros_like(np.asarray(u, float))


def _rod_rings(us, f, rr, th, R, Rb):
    """호 길이 us 마다 단면 고리(반지름 배율 f) → (고리 수, 둘레 점 수, 3). 단면 = 가운데선 기준 옆(ly)·높이(lz, 가운데 높이 R)."""
    ly = (f[:, None] * rr[None]) * np.cos(th)[None]
    lz = (f[:, None] * rr[None]) * np.sin(th)[None] + R
    cx, cy = _centre(us, Rb)
    if math.isfinite(Rb):
        sn, cs = np.sin(us / Rb), np.cos(us / Rb)
    else:
        sn, cs = np.zeros_like(us), np.ones_like(us)
    X = cx[:, None] - ly * sn[:, None]
    Y = cy[:, None] + ly * cs[:, None]
    return np.stack([X, Y, np.broadcast_to(lz, X.shape)], -1)


def _tube_faces(nr, n_th):
    """고리 nr 개를 잇는 삼각형 + 양 끝 부채(끝 점 번호 = nr·n_th, nr·n_th + 1)."""
    F = []
    for i in range(nr - 1):
        for j in range(n_th):
            a, b = i * n_th + j, i * n_th + (j + 1) % n_th
            F += [[a, a + n_th, b], [b, a + n_th, b + n_th]]
    c0, c1 = nr * n_th, nr * n_th + 1
    for j in range(n_th):
        F.append([c0, j, (j + 1) % n_th])
        F.append([c1, (nr - 1) * n_th + (j + 1) % n_th, (nr - 1) * n_th + j])
    return np.array(F)


def _rod_geometry(var, x_end=X_END):
    """build_rod·build_rest 가 함께 쓰는 휜 관 계산(파일은 안 씀): 끝 토막(굽히기 전 → 옮기기 전 좌표)·자르는 자리·옮길 양."""
    import manifold3d as mf
    import trimesh

    S, v = SPEC[var["food"]], var["values"]
    R, s, Lf = v["D"] / 2, v["sag"], S["L_full"]
    n_th = 96
    th = np.linspace(0, 2 * np.pi, n_th, endpoint=False)
    rr = R * (1 + sum(a * np.cos(m * th + p) for m, a, p in S["ridges"])) if S["ridges"] else np.full(n_th, R)
    Rb = Lf ** 2 / (8 * abs(s)) if abs(s) > 1e-6 else math.inf
    u1 = Lf / 2
    phi1 = u1 / Rb if math.isfinite(Rb) else 0.0
    seg = KEEP + TRIM + 2.2 * rr.max() * abs(math.sin(phi1)) + 0.010
    us = np.linspace(u1 - seg, u1, int(round(seg / 0.00047)) + 1)  # 고리 간격이 잘린 면 깊이(2·42 mm)의 약수가 되지 않게
    nr = len(us)
    cx, cy = _centre(us, Rb)
    V = np.vstack([_rod_rings(us, np.ones(nr), rr, th, R, Rb).reshape(-1, 3), [[cx[0], cy[0], R], [cx[-1], cy[-1], R]]])
    if s < 0:  # 오른쪽(−y)으로 굽음
        V[:, 1] *= -1
    src = trimesh.Trimesh(V, _tube_faces(nr, n_th), process=True)
    trimesh.repair.fix_normals(src)
    assert src.is_watertight, "휜 관이 닫히지 않음"
    last = V[(nr - 1) * n_th:nr * n_th]
    x_t = float(last[:, 0].min()) - TRIM  # 끝면 전체가 잘려 나가게
    x_k = x_t - KEEP
    for _ in range(5):  # 거의 곧으면 고리 꼭짓점이 자르는 평면 위에 놓여 얇은 조각이 생김(11-27 애호박 seed 3) → 3 µm 옮김
        if np.abs(V[:, 0] - x_t).min() < 1e-6:
            x_t -= 3e-6
        if np.abs(V[:, 0] - x_k).min() < 1e-6:
            x_k -= 3e-6
    assert V[:n_th, 0].max() < x_k - 0.002, "토막이 짧음"
    M = mf.Manifold(mesh=mf.Mesh(vert_properties=np.asarray(src.vertices, np.float32), tri_verts=np.asarray(src.faces, np.uint32)))
    A, _ = M.split_by_plane((1.0, 0.0, 0.0), x_k)  # x ≥ x_k
    _, B = A.split_by_plane((1.0, 0.0, 0.0), x_t)  # x < x_t
    mm = B.to_mesh()
    Vp, Fp = np.asarray(mm.vert_properties, float)[:, :3], np.asarray(mm.tri_verts, np.int64)
    shift = np.array([x_end - x_t, -0.5 * (Vp[:, 1].min() + Vp[:, 1].max()), -Vp[:, 2].min()])
    return dict(S=S, R=R, s=s, Lf=Lf, th=th, rr=rr, Rb=Rb, u1=u1, src=src, Vp=Vp, Fp=Fp, x_t=x_t, x_k=x_k, shift=shift)


def build_rod(var, out):
    """휜 오이·애호박의 끝 토막. 곧은 관(단면 = 원 + 능선)을 가운데선이 반지름 Rb 인 원호가 되게 도마 면(x-y) 안에서 굽힌다
    (전체 길이 L_full 의 양 끝을 이은 줄 = x 축, 활꼴 높이 = sag). 끝 토막만 만들고, 끝면 전체 + 2 mm 를 x 에 수직으로 잘라 낸 뒤
    40 mm 를 남긴다. 좌표: 잘린 끝 x = X_END, 토막 y 가운데 0, 바닥 z 0."""
    import trimesh

    G = _rod_geometry(var)
    src, Vp, Fp, shift, x_k, x_t, Rb, s, Lf = (G[k] for k in ("src", "Vp", "Fp", "shift", "x_k", "x_t", "Rb", "s", "Lf"))
    src.apply_translation(shift)
    piece = trimesh.Trimesh(Vp + shift, Fp, process=True)
    assert piece.is_watertight, "토막이 닫히지 않음"
    src.export(f"{out}_src.obj")
    piece.export(f"{out}.obj")
    xm = 0.5 * (x_k + x_t)  # 토막 가운데(굽히기 전 좌표) — 가운데선 기울기·토막 안 굽음
    tilt = math.degrees(math.asin(min(1.0, xm / Rb))) if math.isfinite(Rb) else 0.0
    geo = dict(R_bend_m=(Rb if math.isfinite(Rb) else None), tilt_deg=round(math.copysign(tilt, s), 3),
               sag_in_piece_mm=round(1e3 * (KEEP ** 2 / (8 * Rb) if math.isfinite(Rb) else 0.0), 4),
               sag_full_mm=round(1e3 * s, 3), L_full_m=Lf)
    planes = [dict(n=[1.0, 0.0, 0.0], d=float(x_k + shift[0]), sgn=-1.0), dict(n=[1.0, 0.0, 0.0], d=float(x_t + shift[0]), sgn=1.0)]
    return piece, f"{out}_src.obj", planes, geo


def build_rest(var, out, G=None, shift_fix=None):
    """화면 전용 '나머지 채소'(11-27 사용자 "그려 줘"): 휜 전체 채소에서 토막 뒤(x < 잘린 자리 x_k) 전부 + 먼 끝 둥근 끝 + 꼭지.
    물리에는 안 들어간다 — food_mesh_prep.py 가 껍질 색을 칠하고 food_mesh_view.FoodMesh 가 토막 뒤 6 mm 입자를 따라 통째로 옮긴다.
    토막과 같은 가운데선·단면 식이라 잘린 자리에서 껍질이 그대로 이어지고, 잘린 자리 면은 버린다(토막 뒷면과 맞닿는 열린 관).
    shift_fix: 옮길 양에 더할 것(기본 모양 판에서 가운데를 잰 단면에 맞출 때). → json 'rest' 에 넣을 dict."""
    import manifold3d as mf
    import trimesh

    G = G or _rod_geometry(var)
    RS = REST_SPEC[var["food"]]
    R, rr, th, Rb, u1, s, x_k = (G[k] for k in ("R", "rr", "th", "Rb", "u1", "s", "x_k"))
    shift = np.asarray(G["shift"], float) + (np.zeros(3) if shift_fix is None else np.asarray(shift_fix, float))
    n_th = len(th)
    Lc = RS["cap"] * R  # 먼 끝 둥근 부분 길이
    if math.isfinite(Rb):
        u_k = Rb * math.asin(min(1.0, x_k / Rb))
        phi_k = u_k / Rb
    else:
        u_k, phi_k = x_k, 0.0
    u_hi = u_k + 2.2 * float(rr.max()) * abs(math.sin(phi_k)) + 0.003  # 비스듬한 잘린 자리를 넘어 조금 더(잘라 냄)
    psi = np.linspace(0.0, 0.5 * math.pi, 17)[1:]  # 둥근 끝: 반지름 배율 sin ψ, 끝에서 거리 Lc(1 − cos ψ)
    u_body = np.arange(-u1 + Lc + 0.001, u_hi, 0.001)  # 몸통 고리 1 mm 간격(화면 전용이라 토막보다 성기게)
    us = np.concatenate([-u1 + Lc * (1 - np.cos(psi)), u_body, [u_hi]])
    f = np.concatenate([np.sin(psi), np.ones(len(u_body) + 1)])
    nr = len(us)
    tip = np.array([*_centre(-u1, Rb), R], float)
    V = np.vstack([_rod_rings(us, f, rr, th, R, Rb).reshape(-1, 3), [tip, [*_centre(u_hi, Rb), R]]])
    # 꼭지: 먼 끝에서 가운데선 바깥(접선 반대)으로, 위로 8°. 밑동은 둥근 끝 안 2 mm 에 묻음. 단면 = 오각에 가까운 둥근 꼴
    r_st, L_st, _ = RS["stem"]
    r_st *= R
    ph0 = -u1 / Rb if math.isfinite(Rb) else 0.0
    d = -np.array([math.cos(ph0), math.sin(ph0), 0.0]) * math.cos(math.radians(8.0)) + np.array([0.0, 0.0, math.sin(math.radians(8.0))])
    d /= np.linalg.norm(d)
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1, d)
    p0 = tip - 0.002 * d
    a_st = np.linspace(0.0, L_st, 7)
    th_s = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    r_s = r_st * (1.15 - 0.25 * a_st / L_st)[:, None] * (1 + 0.10 * np.cos(5 * th_s))[None]
    Vs = (p0[None, None] + a_st[:, None, None] * d[None, None] + r_s[..., None] * (np.cos(th_s)[None, :, None] * e1 + np.sin(th_s)[None, :, None] * e2))
    Vs = np.vstack([Vs.reshape(-1, 3), [p0, p0 + L_st * d]])
    if s < 0:  # 오른쪽(−y)으로 굽음(토막과 같게 뒤집기)
        V[:, 1] *= -1
        Vs[:, 1] *= -1
        d, p0 = d * [1, -1, 1], p0 * [1, -1, 1]
    m = trimesh.Trimesh(V, _tube_faces(nr, n_th), process=True)
    trimesh.repair.fix_normals(m)
    assert m.is_watertight, "나머지 채소 관이 닫히지 않음"
    M = mf.Manifold(mesh=mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32)))
    _, B = M.split_by_plane((1.0, 0.0, 0.0), x_k)  # x < x_k
    mm = B.to_mesh()
    Vr, Fr = np.asarray(mm.vert_properties, float)[:, :3], np.asarray(mm.tri_verts, np.int64)
    Fr = Fr[~(np.abs(Vr[Fr][:, :, 0] - x_k) < 1e-6).all(1)]  # 잘린 자리 면(토막 뒷면과 겹침)은 버림
    body = trimesh.Trimesh(Vr + shift, Fr, process=True)
    stem = trimesh.Trimesh(Vs + shift, _tube_faces(len(a_st), len(th_s)), process=True)
    trimesh.repair.fix_normals(stem)
    body.export(f"{out}_rest.obj")
    stem.export(f"{out}_rest_stem.obj")
    return dict(version=REST_VERSION, body=str(Path(f"{out}_rest.obj").resolve()), stem=str(Path(f"{out}_rest_stem.obj").resolve()),
                seam_x=float(x_k + shift[0]), far_x=float(body.bounds[0][0]),
                rod=dict(R=float(R), Rb=(float(Rb) if math.isfinite(Rb) else None), sgn=(-1.0 if s < 0 else 1.0), shift=shift.tolist(),
                         u1=float(u1), Lc=float(Lc), ridges=[list(r_) for r_ in G["S"]["ridges"]]),
                stem_axis=dict(p0=(p0 + shift).tolist(), dir=d.tolist(), length=float(L_st)),
                stem_color=list(RS["stem"][2]), stem_tip_color=list(RS["tip"]))


def build_block(var, out):
    """두부: 둥근 모서리 상자(가운데 x·y 0, 바닥 z 0). make_food_shapes.py 와 같은 마칭 큐브(칸 H, 격자 0.37 칸 어긋나게)."""
    import trimesh
    from skimage import measure

    v = var["values"]
    hx, hy, hz = v["Lx"] / 2, v["Wy"] / 2, v["Hz"] / 2
    rr = min(v["r_edge"], 0.9 * min(hx, hy, hz))
    lo = np.array([-hx, -hy, 0.0]) - 2 * H
    hi = np.array([hx, hy, 2 * hz]) + 2 * H
    shape = np.ceil((hi - lo) / H).astype(int) + 1
    g = [lo[k] + (np.arange(shape[k]) + 0.37) * H for k in range(3)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1)
    q = np.abs(P - np.array([0.0, 0.0, hz])) - np.array([hx, hy, hz]) + rr
    f = (np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0) - rr) / rr
    del P, q
    f = np.where(np.abs(f) < 1e-3, 1e-3, f)
    f[0, :, :] = f[-1, :, :] = f[:, 0, :] = f[:, -1, :] = f[:, :, 0] = f[:, :, -1] = 1.0
    vv, faces, _, _ = measure.marching_cubes(f, 0.0, spacing=(H, H, H))
    mesh = trimesh.Trimesh(vv + lo + 0.37 * H, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    assert mesh.is_watertight, "두부 메쉬가 닫히지 않음"
    mesh.apply_translation([0.0, 0.0, -mesh.bounds[0][2]])
    mesh.export(f"{out}.obj")
    return mesh, f"{out}.obj", [], dict(edge_radius_mm=round(1e3 * rr, 3))


def ensure(var, out_dir):
    """var 의 모양 파일을 만들고(있으면 그대로) json 경로를 돌려줌."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / name_of(var)
    js = Path(f"{base}.json")
    S = SPEC[var["food"]]
    if js.exists():
        if S["kind"] == "rod":  # 11-27: 나머지 채소(화면 전용)가 없거나 옛 판이면 그것만 더함(토막·점유 격자는 그대로 → 물리 같음)
            info = json.loads(js.read_text())
            r_ = info.get("rest") or {}
            if r_.get("version") != REST_VERSION or not all(Path(r_.get(k, "")).exists() for k in ("body", "stem")):
                info["rest"] = build_rest(var, base)
                js.write_text(json.dumps(info, indent=1, ensure_ascii=False))
        return js
    import trimesh  # noqa: F401  (cutsim 환경)

    mesh, src, planes, geo = (build_rod if S["kind"] == "rod" else build_block)(var, base)
    occ_frac = _occupancy(mesh, base)
    lo, hi = mesh.bounds
    info = dict(veg=S["veg"], source=str(Path(src).resolve()), pre_planes=planes, plank_edges=None, xform=np.eye(4).tolist(),
                bounds=[lo.tolist(), hi.tolist()], volume_cm3=float(mesh.volume * 1e6), obj=str(Path(f"{base}.obj").resolve()),
                occ=str(Path(f"{base}_occ.npz").resolve()), occ_fraction=occ_frac, variation=dict(var, geometry=geo))
    if S.get("colors"):
        info["colors"] = S["colors"]
    if S["kind"] == "rod":
        info["rest"] = build_rest(var, base)
    js.write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return js


def rest_for_shape(shape_json):
    """기본 모양(Data/food/shapes/cucumber_k40t·zucchini_k40t 처럼 곧은 토막)에도 나머지 채소를 붙인다: 토막 뒷면 단면을 재서
    (가운데·평균 반지름) 같은 굵기의 곧은 전체 채소를 만들고 json 에 'rest' 를 더한다. 물리 파일(obj·occ)은 안 건드림."""
    import trimesh

    js = Path(shape_json)
    info = json.loads(js.read_text())
    food = info.get("veg")
    if food not in REST_SPEC:
        raise SystemExit(f"{js.name}: 나머지 채소는 {sorted(REST_SPEC)} 만(veg={food})")
    keep = [p_ for p_ in info["pre_planes"] if p_["sgn"] < 0 and np.allclose(p_["n"], [1, 0, 0])]
    cut_end = [p_ for p_ in info["pre_planes"] if p_["sgn"] > 0 and np.allclose(p_["n"], [1, 0, 0])]
    if len(keep) != 1 or len(cut_end) != 1:
        raise SystemExit(f"{js.name}: x 에 수직인 앞뒤 자르는 평면이 하나씩이 아님 — 곧은 토막만")
    seam, x_end = float(keep[0]["d"]), float(cut_end[0]["d"])
    piece = trimesh.load(info["obj"], force="mesh")
    loop = max(piece.section(plane_origin=[seam + 0.0004, 0, 0], plane_normal=[1, 0, 0]).discrete, key=len)[:, 1:]  # (y, z) 닫힌 고리
    y_, z_ = loop[:, 0], loop[:, 1]
    cr = y_ * np.roll(z_, -1) - np.roll(y_, -1) * z_  # 신발끈 공식
    area = 0.5 * float(cr.sum())
    cy, cz = float(((y_ + np.roll(y_, -1)) * cr).sum() / (6 * area)), float(((z_ + np.roll(z_, -1)) * cr).sum() / (6 * area))
    R = math.sqrt(abs(area) / math.pi)
    var = dict(food=food, seed=-1, values=dict(D=2 * R, sag=0.0))
    G = _rod_geometry(var, x_end=x_end)
    # 단면 가운데를 잰 자리로(만든 관의 잘린 자리 가운데 = (shift_y, R + shift_z))
    fix = np.array([0.0, cy - G["shift"][1], cz - (R + G["shift"][2])])
    base = str(js)[:-len(".json")]
    info["rest"] = dict(build_rest(var, base, G=G, shift_fix=fix), measured=dict(R_mm=round(1e3 * R, 3), centre_yz_mm=[round(1e3 * cy, 3), round(1e3 * cz, 3)]))
    if abs(info["rest"]["seam_x"] - seam) > 2e-5:
        raise SystemExit(f"잘린 자리가 안 맞음: {info['rest']['seam_x']} vs {seam}")
    js.write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return info["rest"]


def food_args(js_path):
    """json 하나 → og_veg_cut.py 인자(--shape, --E, --Gc, --rho[, --relaxed_E])."""
    js_path = Path(js_path)
    v = json.loads(js_path.read_text())["variation"]["values"]
    a = ["--shape", str(js_path)[:-len(".json")], "--E", f"{v['E']:.6g}", "--Gc", f"{v['Gc']:.6g}", "--rho", f"{v['rho']:.6g}"]
    if "relaxed_E" in v:
        a += ["--relaxed_E", f"{v['relaxed_E']:.6g}"]
    return a


def describe(var):
    """한 줄 요약(그림 제목·로그)."""
    v, z = var["values"], var["z"]
    parts = []
    for k in MAT_KEYS + SHAPE_KEYS[SPEC[var["food"]]["kind"]]:
        u, f = UNITS[k]
        parts.append(f"{k} {v[k] * f:.3g}{u}({z[k]:+.1f})")
    return ", ".join(parts)


def sheet(paths, out_png, title):
    """모양 한눈에 보기: 위에서 본 모습(x-y)과 끝에서 본 모습(y-z), 값 글자. 오이·애호박은 맨 앞 칸에 전체 채소의 휨 그림."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for fam in ("Noto Sans CJK KR", "NanumSquare", "NanumGothic"):
        if any(fam == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    infos = [json.loads(Path(p).read_text()) for p in paths]
    rod = SPEC[infos[0]["variation"]["food"]]["kind"] == "rod"
    n = len(infos) + (1 if rod else 0)
    ncol = min(n, 4)
    nrow = math.ceil(n / ncol)
    fig = plt.figure(figsize=(4.2 * ncol, 4.6 * nrow), dpi=110)
    k0 = 0
    if rod:  # 전체 채소 휨(가운데선) — 뽑은 판들을 겹쳐 그림, 시뮬이 계산하는 끝 40 mm 는 굵게
        ax = fig.add_subplot(nrow, ncol, 1)
        for I in infos:
            g = I["variation"]["geometry"]
            Lf, s = g["L_full_m"], g["sag_full_mm"] / 1e3
            u = np.linspace(-Lf / 2, Lf / 2, 200)
            y = s * (2 * u / Lf) ** 2  # 활꼴(포물선 근사): build_rod 처럼 가운데 0·양 끝 s
            ax.plot(1e3 * u, 1e3 * (y - y[-1]), lw=1, alpha=0.6)
            m = u > Lf / 2 - KEEP - TRIM
            ax.plot(1e3 * u[m], 1e3 * (y[m] - y[-1]), lw=3, color="k", alpha=0.5)
        ax.set_ylim(-16, 16)
        ax.set_xlabel("길이 방향 x [mm]")
        ax.set_ylabel("휨 [mm] (세로를 늘려 그림)")
        ax.set_title("전체 채소의 가운데선(위에서 본 모습)\n굵은 끝 = 시뮬이 계산하는 40 mm", fontsize=9)
        k0 = 1
    for i, I in enumerate(infos):
        var = I["variation"]
        occ = np.load(I["occ"])
        shp = tuple(int(v) for v in occ["shape"])
        O = np.unpackbits(occ["occ"])[:int(np.prod(shp))].reshape(shp).astype(bool)
        lo, h = np.asarray(occ["lo"], float), float(occ["h"])
        ax = fig.add_subplot(nrow, ncol, k0 + i + 1)
        top = O.any(axis=2).T  # (y, x)
        end = O.any(axis=0).T  # (z, y)
        ext_t = [1e3 * lo[0], 1e3 * (lo[0] + h * shp[0]), 1e3 * lo[1], 1e3 * (lo[1] + h * shp[1])]
        ax.imshow(top, origin="lower", extent=ext_t, cmap="Greens" if rod else "Oranges", vmin=0, vmax=1.6)
        # 끝에서 본 모습은 오른쪽에 붙여 그림(x 자리를 옮겨서)
        x_off = ext_t[1] + 8 - 1e3 * lo[1]
        ext_e = [x_off + 1e3 * lo[1], x_off + 1e3 * (lo[1] + h * shp[1]), 1e3 * lo[2] + ext_t[2], 1e3 * (lo[2] + h * shp[2]) + ext_t[2]]
        ax.imshow(end, origin="lower", extent=ext_e, cmap="Blues", vmin=0, vmax=1.6)
        ax.set_xlim(ext_t[0] - 3, ext_e[1] + 3)
        ax.set_ylim(min(ext_t[2], ext_e[2]) - 3, max(ext_t[3], ext_e[3]) + 3)
        ax.set_aspect("equal")
        v, z = var["values"], var["z"]
        if rod:
            g = var["geometry"]
            t1 = f"지름 {1e3 * v['D']:.1f} mm({z['D']:+.1f}), 휨 {g['sag_full_mm']:+.1f} mm → 끝 기울기 {g['tilt_deg']:+.1f}°"
        else:
            t1 = (f"{1e3 * v['Lx']:.0f}×{1e3 * v['Wy']:.0f}×{1e3 * v['Hz']:.0f} mm, 모서리 {1e3 * v['r_edge']:.1f} mm")
        t2 = f"E {v['E'] / (1e6 if rod else 1e3):.3g} {'MPa' if rod else 'kPa'}({z['E']:+.1f}), G_c {v['Gc']:.3g}({z['Gc']:+.1f}), ρ {v['rho']:.0f}"
        ax.set_title(f"seed {var['seed']}: {t1}\n{t2}" + (" [G_c 자름]" if var["Gc_clamped"] else ""), fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def parse_seeds(s):
    out = []
    for part in str(s).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--food", default=None, choices=sorted(SPEC))
    ap.add_argument("--seeds", default="0", help="예: 0-11 또는 3 또는 0,5,7")
    ap.add_argument("--scale", type=float, default=1.0, help="CV 배율(0 = 가운데 값만)")
    ap.add_argument("--fix", default=None, help="시험용: 이름=z 를 쉼표로(예 E=2,D=-2)")
    ap.add_argument("--dx", type=float, default=1.67e-3, help="G_c 한계 계산용 솔버 격자 간격 [m](og_veg_cut.py --dx 와 같게)")
    ap.add_argument("--out", default=str(ROOT / "Data/food/variants"))
    ap.add_argument("--sheet", default=None, help="모양 한눈에 보기 그림(png)")
    ap.add_argument("--print_json", action="store_true", help="seed 마다 'JSON <경로>' 한 줄(다른 프로그램이 읽음)")
    ap.add_argument("--rest_for", nargs="+", default=None, metavar="모양.json",
                    help="기본 모양(곧은 토막, 예 Data/food/shapes/cucumber_k40t.json)에 화면 전용 나머지 채소를 붙이고 끝냄")
    a = ap.parse_args()
    if a.rest_for:
        for p_ in a.rest_for:
            r_ = rest_for_shape(p_)
            print(f"{Path(p_).name}: 나머지 채소 {Path(r_['body']).name}(잘린 자리 x {1e3 * r_['seam_x']:.2f} mm → 먼 끝 "
                  f"{1e3 * r_['far_x']:.1f} mm), 잰 단면 {r_['measured']}", flush=True)
        return
    if a.food is None:
        ap.error("--food 또는 --rest_for 가 필요함")
    fix = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.fix.split(",")} if a.fix else None
    paths = []
    for sd in parse_seeds(a.seeds):
        var = sample(a.food, sd, a.scale, fix, a.dx)
        js = ensure(var, a.out)
        paths.append(js)
        if a.print_json:
            print(f"JSON {js}", flush=True)
        else:
            print(f"{js.name}: {describe(var)}" + (" [G_c 자름]" if var["Gc_clamped"] else ""), flush=True)
    if a.sheet:
        sheet(paths, a.sheet, f"{a.food}: seed {a.seeds}, CV 배율 {a.scale:g}" + (f", 고정 z {a.fix}" if a.fix else ""))
        print(f"그림: {a.sheet}", file=sys.stderr)


if __name__ == "__main__":
    main()
