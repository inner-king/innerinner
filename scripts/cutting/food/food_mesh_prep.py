"""로봇 에피소드 화면용 식재료 메쉬를 에피소드 전에 미리 만든다 (2026-11-25, 계획 B5, reports/69).

  python scripts/cutting/food/food_mesh_prep.py <src.npz> --out <폴더> [--tex 512] [--no_cuts]

- 들어가는 것: <src.npz> = `x_rest`(입자 처음 자리, 우리 좌표) + `meta`(json 문자열: food_mesh·food_xform·pre_trims·pre_splits·marks·
  category·colors·particle_size). og_veg_cut.py·food_robot_episodes.py 가 쓰는 frames.npz 를 그대로 넣어도 된다.
- 하는 일: 식재료 메쉬(--shape 의 원래 메쉬)를 **계획된 칼질 평면**(meta marks 의 x — 칼이 지나갈 자리)으로 미리 나누고(`pre_splits`),
  조각마다 껍질(꼭짓점 색)·단면(과육·씨 질감)을 만든다. 나누기·색은 다 끝난 실행을 그리는 mesh_export.py·render_surface.py 와 같은 함수다.
  다른 점: 끝난 실행은 칼질 앞뒤 '조각 라벨이 뒤집힌 입자'로 어느 조각을 나눌지 정하지만(split_pieces marks), 에피소드 전에는 결과가 없으므로
  입자를 처음 자리로 평면 앞뒤에 나눈다(split_pieces pre_splits — 채썰기 편과 같은 길). 칼질이 덜 됐으면 이웃 조각 메쉬가 같은 입자들을 따라 붙은 채 그려진다.
- 나오는 것: <out>/mesh.npz(조각별 입자 번호·처음 자리·꼭짓점 이웃 가중치, 부분별 꼭짓점·삼각형·색 또는 uv), mesh.json(부분 목록·질감 이름·걸린 시간),
  tex/*.png(단면 질감). 프레임마다의 변형은 그리는 쪽(food_mesh_view.FoodMesh)이 한다.
- --no_cuts: 칼질 평면으로 나누지 않음(놓기 과제의 통 식재료).
- 11-27 저녁: meta 에 "rest"(food_variation.build_rest — 화면 전용 나머지 채소)가 있으면 그 메쉬에 토막 껍질과 같은 색을 칠해
  mesh.npz 에 rest_V·rest_F·rest_C(꼭지 포함 한 메쉬) + rest_anchor·rest_Xr(따라갈 입자 = 토막 뒤 6 mm)로 넣는다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import food_mesh_lib as rs  # noqa: E402  (render_surface.py 에서 메쉬 나누기·질감 부분만 뗀 것)

VERSION = 2  # 메쉬 만드는 방법이 바뀌면 올림(실행기 캐시 열쇠에 들어감). 2 = 11-27 화면 전용 나머지 채소(meta "rest")


class RodSection:
    """11-27 나머지 채소 색칠용 단면 좌표(render_surface.Section 대신): 휜 가운데선(원호)을 식으로 알고 있으므로 점마다 정확한
    (rho, theta) 를 준다. Section 은 x 칸마다 입자 범위로 재서 먼 끝 둥근 부분에서 반지름을 크게 잡아(rho < 0.9) 애호박 껍질이
    과육 색이 됐다. theta 는 Section 과 같은 약속(옆 = 실제 +y, 위 = +z, atan2(위, 옆)) → 토막 껍질 무늬와 이음매에서 이어진다."""

    def __init__(self, rod, z_lift=0.0):
        self.R, self.Rb = float(rod["R"]), (float(rod["Rb"]) if rod.get("Rb") else np.inf)
        self.sgn, self.shift = float(rod["sgn"]), np.asarray(rod["shift"], float) + np.array([0.0, 0.0, float(z_lift)])
        self.u1, self.Lc, self.ridges = float(rod["u1"]), float(rod["Lc"]), [tuple(r) for r in rod.get("ridges", [])]

    def _local(self, P):
        Q = np.asarray(P, float) - self.shift
        Q[:, 1] *= self.sgn  # 굽히기 전 좌표(굽음 +y)
        if np.isfinite(self.Rb):
            rad = np.hypot(Q[:, 0], self.Rb - Q[:, 1])
            u, ly = self.Rb * np.arctan2(Q[:, 0], self.Rb - Q[:, 1]), self.Rb - rad
        else:
            u, ly = Q[:, 0], Q[:, 1]
        return u, ly, Q[:, 2] - self.R

    def coords(self, P):
        u, ly, lz = self._local(P)
        th_c = np.arctan2(lz, ly)
        rr = self.R * (1 + sum(a * np.cos(m * th_c + p) for m, a, p in self.ridges))
        d = u + self.u1  # 먼 끝에서 가운데선 따라 거리
        f = np.where(d < self.Lc, np.sqrt(np.clip(1 - (1 - d / self.Lc) ** 2, 1e-6, 1.0)), 1.0)
        return np.hypot(ly, lz) / (rr * f), np.arctan2(lz, self.sgn * ly)

    def radius(self, x):
        return np.full(np.shape(x), self.R)


def rest_parts(meta, x_rest, p):
    """11-27 화면 전용 나머지 채소(meta "rest" = food_variation.build_rest 결과) → 꼭짓점·삼각형·색 + 따라갈 입자(토막 뒤 6 mm).
    색은 토막 껍질과 같은 함수(오이 = cucumber_colors + 돌기, 애호박 = zucchini_colors)를 RodSection 으로. 꼭지는 따로 칠함."""
    import trimesh

    R = meta.get("rest")
    if not R:
        return None
    zl = float(meta.get("z_lift", 0.0))
    body = trimesh.load(R["body"], force="mesh", process=False)
    V = np.asarray(body.vertices, float) + np.array([0.0, 0.0, zl])
    F = np.asarray(body.faces, np.int64)
    sec = RodSection(R["rod"], zl)
    cat = meta.get("category", meta.get("veg", "cucumber"))
    n = len(V)
    zero, one = np.zeros(n), np.ones(n)
    seam = float(R["seam_x"])
    if cat == "zucchini":
        C = rs.zucchini_colors(V, zero, one, sec)
    elif cat == "cucumber":
        C = rs.cucumber_colors(V, zero, one, sec, None, None)
        nrm = trimesh.Trimesh(V, F, process=False).vertex_normals
        V = V + nrm * (rs.cucumber_bumps(V, sec) * (np.abs(V[:, 0] - seam) > 0.0006))[:, None]  # 토막처럼 이음매 0.6 mm 안은 안 밂
    else:
        cols = meta.get("colors") or {}
        C = rs.generic_colors(V, zero, one, np.array(cols.get("skin", [0.18, 0.37, 0.24])), np.array(cols.get("flesh", [0.78, 0.84, 0.72])))
    Vs_l, Fs_l, Cs_l = [V], [F], [np.clip(C, 0, 1)]
    if R.get("stem") and Path(R["stem"]).exists():
        st = trimesh.load(R["stem"], force="mesh", process=False)
        Vs = np.asarray(st.vertices, float) + np.array([0.0, 0.0, zl])
        Fs = np.asarray(st.faces, np.int64)
        ax = R["stem_axis"]
        dr = np.asarray(ax["dir"], float)
        along = (Vs - (np.asarray(ax["p0"], float) + [0.0, 0.0, zl])) @ dr
        nrm = trimesh.Trimesh(Vs, Fs, process=False).vertex_normals
        tip = (along > float(ax["length"]) - 1e-4) & (nrm @ dr > 0.6)  # 잘린 꼭지 끝면
        Cs = np.asarray(R["stem_color"], float)[None] * (1 + 0.07 * rs.vnoise(Vs, 0.0015) + 0.04 * rs.vnoise(Vs + 0.5, 0.0005))[:, None]
        Cs[tip] = np.asarray(R["stem_tip_color"], float)
        Vs_l.append(Vs)
        Fs_l.append(Fs + sum(len(v_) for v_ in Vs_l[:-1]))
        Cs_l.append(np.clip(Cs, 0, 1))
    idx = np.flatnonzero(x_rest[:, 0] < seam + 0.006)  # 토막 뒤 6 mm(손 상자가 잡아 거의 안 움직임)
    if len(idx) < 100:
        idx = np.argsort(x_rest[:, 0])[:100]
    return dict(V=np.concatenate(Vs_l), F=np.concatenate(Fs_l), C=np.concatenate(Cs_l), idx=idx, Xr=x_rest[idx])


def plane_splits(meta):
    """계획된 칼질(meta marks) → pre_splits 평면 {n, d}(n·x ≥ d 쪽 = 칼질 앞 조각). 기울인 칼은 marks 의 nrm·z_mm 로."""
    out = []
    for mk in meta.get("marks", []):
        n = np.asarray(mk.get("nrm", [np.cos(np.radians(mk.get("yaw_deg", 0.0))), np.sin(np.radians(mk.get("yaw_deg", 0.0))), 0.0]), float)
        p = np.array([mk["x_mm"], mk.get("y_mm", 0.0), mk.get("z_mm", 0.0) if "nrm" in mk else 0.0]) / 1000.0
        out.append({"n": n.tolist(), "d": float(n @ p)})
    return out


def build(x_rest, meta, tex_px=512, cuts=True):
    """returns (MeshPiece 목록, 쓴 meta)."""
    if not meta.get("food_mesh"):
        raise SystemExit("meta 에 food_mesh 가 없음 — --shape 로 만든 실행만(원기둥 판은 mesh_export.py)")
    m = dict(meta)
    m["pre_splits"] = list(meta.get("pre_splits") or []) + (plane_splits(meta) if cuts else [])
    m["marks"] = []  # 라벨로 나누기 안 함(에피소드 전이라 결과가 없음)
    m.setdefault("z_lift", 0.0)
    m["solver"] = str(meta.get("solver") or "teammate Warp MPM")
    p = float(meta["particle_size"])
    cols = meta.get("colors") or {}
    base_skin = np.array(cols.get("skin", [0.18, 0.37, 0.24]))
    base_flesh = np.array(cols.get("flesh", [0.78, 0.84, 0.72]))
    cat = meta.get("category", meta.get("veg", "cucumber"))
    x_src = x_rest
    if meta.get("color_in_source_frame") and meta.get("food_xform") is not None:
        Ti = np.linalg.inv(np.asarray(meta["food_xform"], float))
        x_src = x_rest @ Ti[:3, :3].T + Ti[:3, 3]
    sec = rs.Section(x_src, p) if cat == "cucumber" else None
    one = np.zeros((1, len(x_rest)), np.int64)
    pieces = rs.build_mesh_pieces(m, x_rest, x_rest[None], one, np.zeros(1, np.int64), sec, base_skin, base_flesh, p, tex_px=tex_px, veg=cat)
    # 칼질 평면 위 입자층(평면에서 입자 간격 절반 안)은 솔버가 어느 쪽 조각에 넣을지 재료마다 다르다(11-25 reports/65 첫 칼질 기록:
    # 오이·당근·감자는 95~99 % 앞 조각, 양파는 0 % — 양파 첫 편 2915 입자 중 753 이 몸통으로 감). 그 층이 조각 메쉬를 반대쪽으로 끌지 않게
    # 어느 조각의 맞춤에도 안 쓴다(입자는 솔버에 그대로, 메쉬만 다음 층부터 따라감).
    planes = [(np.asarray(s["n"], float), float(s["d"])) for s in plane_splits(meta)] if cuts else []
    if planes:
        band = 0.5 * p
        out = []
        for pc in pieces:
            Xr = x_rest[pc.idx]
            far = np.ones(len(Xr), bool)
            for n, d in planes:
                far &= np.abs(Xr @ n - d) > band
            idx = pc.idx[far] if far.sum() >= 8 else pc.idx
            out.append(rs.MeshPiece(idx, pc.parts, x_rest, sigma=2 * p, k=32))
        pieces = out
    return pieces, m


def save(out, pieces, meta_used, info_extra, rest=None):
    """mesh_export._export 의 '실제 모양' 길과 같은 꼴(껍질 = 꼭짓점 색 skin_vc, 단면 = 질감 cap). rest = rest_parts() 결과(11-27)."""
    (out / "tex").mkdir(parents=True, exist_ok=True)
    A, info = {}, dict(info_extra, pieces=[])
    for i, pc in enumerate(pieces):
        A[f"p{i}_idx"], A[f"p{i}_Xr"], A[f"p{i}_nb"], A[f"p{i}_w"] = (pc.idx.astype(np.int32), pc.Xr.astype(np.float32),
                                                                      pc.nb.astype(np.int32), pc.w.astype(np.float32))
        parts, off = [], 0
        for nm, V0, Fp, Cp, uvp, img in pc.parts:
            n0 = len(V0)
            if Cp is not None:
                A[f"{nm}_V"], A[f"{nm}_F"], A[f"{nm}_C"] = V0.astype(np.float32), Fp.astype(np.int32), np.clip(Cp, 0, 1).astype(np.float32)
                parts.append(dict(name=nm, kind="skin_vc", v0=off, n=n0, tex=None))
            else:
                A[f"{nm}_V"], A[f"{nm}_F"], A[f"{nm}_uv"] = V0.astype(np.float32), Fp.astype(np.int32), uvp.astype(np.float32)
                Image.fromarray(img).save(out / "tex" / f"{nm}.png")
                parts.append(dict(name=nm, kind="cap", v0=off, n=n0, tex=f"{nm}.png"))
            off += n0
        info["pieces"].append(parts)
    info["pre_splits"] = meta_used["pre_splits"]
    if rest is not None:
        A["rest_V"], A["rest_F"], A["rest_C"] = rest["V"].astype(np.float32), rest["F"].astype(np.int32), rest["C"].astype(np.float32)
        A["rest_anchor"], A["rest_Xr"] = rest["idx"].astype(np.int32), rest["Xr"].astype(np.float32)
        info["rest"] = dict(vertices=int(len(rest["V"])), triangles=int(len(rest["F"])), anchors=int(len(rest["idx"])),
                            seam_x=float(meta_used["rest"]["seam_x"]), far_x=float(meta_used["rest"].get("far_x", float("nan"))))
    np.savez_compressed(out / "mesh.npz", **A)
    (out / "mesh.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="x_rest·meta 가 든 npz(frames.npz 꼴)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tex", type=int, default=512, help="단면 질감 한 변 화소(학습 화면 224×224 면 512 로 넉넉)")
    ap.add_argument("--no_cuts", action="store_true", help="칼질 평면으로 나누지 않음(통 식재료)")
    a = ap.parse_args()
    t0 = time.time()
    d = np.load(a.src, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    x_rest = np.asarray(d["x_rest"], float)
    pieces, used = build(x_rest, meta, tex_px=a.tex, cuts=not a.no_cuts)
    rest = rest_parts(meta, x_rest, float(meta["particle_size"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_v = int(sum(len(pt[1]) for pc in pieces for pt in pc.parts))
    n_f = int(sum(len(pt[2]) for pc in pieces for pt in pc.parts))
    info = dict(version=VERSION, src=str(Path(a.src).resolve()), veg=meta.get("veg"), category=meta.get("category"), tex_px=a.tex,
                cuts=not a.no_cuts, n_particles=len(x_rest), vertices=n_v, triangles=n_f, build_s=round(time.time() - t0, 2))
    info["build_s"] = round(time.time() - t0, 2)
    info = save(out, pieces, used, info, rest)
    print(json.dumps({k: info[k] for k in ("veg", "vertices", "triangles", "build_s")} | {"pieces": len(pieces), "rest": info.get("rest")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
