"""팀원 솔버 실행(og_veg_cut.py 의 frames.npz)을 조각 메쉬로 내보낸다 — OmniGibson 메쉬 렌더(og_mesh_render.py)용 (11-13, reports/36).

  python scripts/cutting/food/mesh_export.py <실행폴더> [--out <실행폴더>/mesh]

- 채소 모양: 솔버 입자와 같은 원기둥/원뿔대(og_veg_cut.py 의 inside 와 같은 식)를 0.5 mm 간격 메쉬로 만든다(사진 메쉬를 쓰면 끝이 둥글어 입자와 안 맞음).
- 조각 나누기·단면 질감(과육·씨): scripts/render_surface.py 의 build_mesh_pieces 그대로(칼질 평면 = meta marks, 칼질 시작 단계).
- 껍질: 꼭짓점 색 대신 질감으로 굽는다(OmniGibson RTX 에서 확실히 보이게). 옆면 = 원통 펼침(θ, x), 양 끝면 = 평면(y, z).
- 내보내는 것: mesh.npz(조각별 처음 꼭짓점·삼각형·모서리별 uv·입자 이웃 가중치, 프레임별 입자 위치·칼 자세), mesh.json, tex/*.png.
  프레임마다의 변형은 렌더 쪽에서 render_surface.MeshPiece.deform 과 같은 식(강체 맞춤 + 남는 변형 비율)으로 한다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import food_mesh_lib as rs  # noqa: E402  (render_surface.py 의 메쉬 나누기·질감 부분)


def food_mesh(L, r0, r1, seg=160, step=0.0005):
    """x 축 원기둥/원뿔대, 바닥이 z = 0 에 닿음(단면 중심 z = r(x)). 물 샐 틈 없는(닫힌) 메쉬."""
    n = max(2, int(np.ceil(L / step)))
    xs = np.linspace(-L / 2, L / 2, n + 1)
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)

    def rx(x):
        return r0 + (r1 - r0) * (x + L / 2) / L

    def ring(x, r):
        return np.stack([np.full(seg, x), r * np.cos(th), rx(x) + r * np.sin(th)], 1)

    V, F = [ring(x, rx(x)) for x in xs], []
    for i in range(n):
        for j in range(seg):
            a, b, c, d = i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j
            F += [(a, b, c), (a, c, d)]
    base = (n + 1) * seg
    for end, x in ((0, xs[0]), (n, xs[-1])):
        r = rx(x)
        m = max(1, int(np.ceil(r / step)))
        prev = [end * seg + j for j in range(seg)]
        for k in range(1, m):
            V.append(ring(x, r * (m - k) / m))
            cur = [base + j for j in range(seg)]
            base += seg
            for j in range(seg):
                a, b, c, d = prev[j], prev[(j + 1) % seg], cur[(j + 1) % seg], cur[j]
                F += [(a, b, c), (a, c, d)]
            prev = cur
        V.append(np.array([[x, 0.0, rx(x)]]))
        ctr = base
        base += 1
        for j in range(seg):
            F.append((prev[j], prev[(j + 1) % seg], ctr))
    mesh = trimesh.Trimesh(np.concatenate(V), np.array(F), process=True)
    trimesh.repair.fix_normals(mesh)
    assert mesh.is_watertight and mesh.volume > 0, "채소 메쉬가 닫히지 않음"
    return mesh


def skin_uv(V, F, L, r0, r1):
    """껍질 삼각형을 옆면/끝면으로 나누고 모서리별 uv. 옆면: u = 둘레 각/2π, v = (x + L/2)/L(이음매를 넘는 삼각형은 u + 1).
    끝면(법선이 x 축과 거의 나란함): u, v = (y, z − 중심) / 지름 + 0.5. returns (옆 F, 옆 uv, [(끝 F, 끝 uv, x)])"""
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    end = np.abs(nrm[:, 0]) > 0.8
    zc = r0 + (r1 - r0) * (V[:, 0] + L / 2) / L
    u = (np.arctan2(V[:, 2] - zc, V[:, 1]) + np.pi) / (2 * np.pi)
    v = (V[:, 0] + L / 2) / L
    Fs = F[~end]
    us = u[Fs]
    wrap = (us.max(1) - us.min(1)) > 0.5
    us[wrap] = np.where(us[wrap] < 0.5, us[wrap] + 1.0, us[wrap])
    uv_side = np.stack([us, v[Fs]], -1).reshape(-1, 2)
    ends = []
    for sgn in (-1.0, 1.0):
        sel = end & (np.sign(nrm[:, 0]) == sgn)
        if not sel.any():
            continue
        Fe = F[sel]
        x = float(V[Fe, 0].mean())
        r = r0 + (r1 - r0) * (x + L / 2) / L
        P = V[Fe]
        uv = np.stack([(P[..., 1] / (2 * r) + 0.5), ((P[..., 2] - r) / (2 * r) + 0.5)], -1).reshape(-1, 2)
        ends.append((Fe, uv, x, r))
    return Fs, uv_side, ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tex", type=int, default=1024, help="단면 질감 한 변 화소")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "mesh"
    (out / "tex").mkdir(parents=True, exist_ok=True)
    d = np.load(run / "frames.npz", allow_pickle=True)
    m = json.load(open(run / "metrics.json"))
    meta = json.loads(str(d["meta"]))
    X, LAB, T, Q, steps = d["x"], d["lab"], d["t"], d["q"], d["step"]
    x_rest = d["x_rest"].astype(float)
    p = float(meta["particle_size"])
    L = float(m.get("length") or 0.07)
    veg = meta.get("veg", "cucumber")
    shaped = bool(meta.get("shape"))  # 11-13: 실제 모양(veg_shape_prep.py) — 원래 메쉬 + 변환 + 자르기·나누기 평면은 meta 에 있음
    if not shaped:
        r0, r1 = {"cucumber": (0.015, 0.015), "zucchini": (0.018, 0.018), "carrot": (0.0145, 0.0105)}[veg]
        mesh = food_mesh(L, r0, r1)
        mp = out / "food.obj"
        mesh.export(mp)
        meta["food_mesh"], meta["z_lift"] = str(mp), 0.0
    else:
        meta["z_lift"] = 0.0
    cols = meta.get("colors", {})
    base_skin = np.array(cols.get("skin", [0.18, 0.37, 0.24]))
    base_flesh = np.array(cols.get("flesh", [0.78, 0.84, 0.72]))
    cat = meta.get("category", veg)
    x_src = x_rest
    if meta.get("color_in_source_frame") and meta.get("food_xform") is not None:  # 11-14: 눕혀 쌓은 편 — 원래 오이 좌표
        Ti = np.linalg.inv(np.asarray(meta["food_xform"], float))
        x_src = x_rest @ Ti[:3, :3].T + Ti[:3, 3]
    sec = rs.Section(x_src, p) if cat == "cucumber" else None
    color = (lambda P, dep, sk: rs.cucumber_colors(P, dep, sk, sec, base_skin, base_flesh)) if sec is not None else (
        rs.veg_color_fn(cat, x_rest, p, base_skin, base_flesh) or (lambda P, dep, sk: rs.generic_colors(P, dep, sk, base_skin, base_flesh)))
    pieces = rs.build_mesh_pieces(meta, x_rest, X, LAB, steps, sec, base_skin, base_flesh, p, tex_px=args.tex, veg=cat)

    # 껍질 질감: 옆면(둘레 2048 × 길이) 하나, 끝면 둘 — 원기둥 판만. 실제 모양 판은 껍질을 꼭짓점 색으로(아래 skin_vc)
    W = 2048 if not shaped else 0
    if shaped:
        pass
    else:
        _cyl_skin_tex(out, color, L, r0, r1, W)
    A = dict(X=X.astype(np.float32), Q=Q.astype(np.float32), T=T.astype(np.float32))
    return _export(out, run, meta, pieces, A, X, d, L, shaped, (None if shaped else (r0, r1)))


def _cyl_skin_tex(out, color, L, r0, r1, W):
    Hh = max(256, int(round(W * L / (2 * np.pi * max(r0, r1)))))
    gu, gv = (np.arange(W) + 0.5) / W, (np.arange(Hh) + 0.5) / Hh
    U, Vv = np.meshgrid(gu, gv)
    xx = -L / 2 + Vv.ravel() * L
    rr = r0 + (r1 - r0) * (xx + L / 2) / L
    th = U.ravel() * 2 * np.pi - np.pi
    P = np.stack([xx, rr * np.cos(th), rr + rr * np.sin(th)], 1)
    img = color(P, np.zeros(len(P)), np.ones(len(P))).reshape(Hh, W, 3)
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)[::-1].copy()).save(out / "tex" / "skin_side.png")
    for nm, x in (("skin_end_lo", -L / 2), ("skin_end_hi", L / 2)):
        r = r0 + (r1 - r0) * (x + L / 2) / L
        g = (np.arange(512) + 0.5) / 512
        U2, V2 = np.meshgrid(g, g)
        P = np.stack([np.full(U2.size, x), (U2.ravel() - 0.5) * 2 * r, r + (V2.ravel() - 0.5) * 2 * r], 1)
        img = color(P, np.zeros(len(P)), np.ones(len(P))).reshape(512, 512, 3)
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)[::-1].copy()).save(out / "tex" / f"{nm}.png")


def _export(out, run, meta, pieces, A, X, d, L, shaped, rr):
    info = dict(run=str(run), cams=meta["cams"], knife=meta["knife"], veg=meta.get("veg", "cucumber"), length=L, frames=len(X), phases=[str(v) for v in d["phase"]],
                knife_roll_deg=float(meta.get("knife_roll_deg", 0.0)), pieces=[])
    for i, pc in enumerate(pieces):
        A[f"p{i}_idx"], A[f"p{i}_Xr"], A[f"p{i}_nb"], A[f"p{i}_w"] = pc.idx, pc.Xr, pc.nb, pc.w
        parts = []
        off = 0
        for nm, V0, Fp, Cp, uvp, img in pc.parts:
            n0 = len(V0)
            if Cp is not None and shaped:  # 실제 모양: 껍질 = 꼭짓점 색(sRGB) — 렌더러가 displayColor 로 그림
                A[f"{nm}_V"], A[f"{nm}_F"], A[f"{nm}_C"] = V0.astype(np.float32), Fp.astype(np.int32), np.clip(Cp, 0, 1).astype(np.float32)
                parts.append(dict(name=nm, kind="skin_vc", v0=off, n=n0, sub=[dict(name=nm, tex=None)]))
            elif Cp is not None:  # 껍질 → 옆면·끝면 부분 메쉬(같은 꼭짓점, 다른 삼각형·질감)
                r0, r1 = rr
                Fs, uv_s, ends = skin_uv(V0, Fp, L, r0, r1)
                A[f"{nm}_V"] = V0.astype(np.float32)
                A[f"{nm}_side_F"], A[f"{nm}_side_uv"] = Fs.astype(np.int32), uv_s.astype(np.float32)
                sub = [dict(name=f"{nm}_side", tex="skin_side.png")]
                for Fe, uv_e, x, _ in ends:
                    tag = "lo" if x < 0 else "hi"
                    A[f"{nm}_end{tag}_F"], A[f"{nm}_end{tag}_uv"] = Fe.astype(np.int32), uv_e.astype(np.float32)
                    sub.append(dict(name=f"{nm}_end{tag}", tex=f"skin_end_{tag}.png"))
                parts.append(dict(name=nm, kind="skin", v0=off, n=n0, sub=sub))
            else:
                A[f"{nm}_V"], A[f"{nm}_F"], A[f"{nm}_uv"] = V0.astype(np.float32), Fp.astype(np.int32), uvp.astype(np.float32)
                Image.fromarray(img).save(out / "tex" / f"{nm}.png")
                parts.append(dict(name=nm, kind="cap", v0=off, n=n0, sub=[dict(name=nm, tex=f"{nm}.png")]))
            off += n0
        info["pieces"].append(parts)
    Image.fromarray(rs.wood_texture()).save(out / "tex" / "wood.png")
    np.savez_compressed(out / "mesh.npz", **A)
    (out / "mesh.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"내보냄: 조각 {len(pieces)}개, 부분 {sum(len(v) for v in info['pieces'])}개, 프레임 {len(X)}개 → {out}")


if __name__ == "__main__":
    main()
