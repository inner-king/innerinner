"""Cosmos-Transfer2.5 시험용 입력 만들기(10-14): 2판 시연 하나를 같은 장면·같은 동작으로 다시 돌려(물리는 결정적이라 같은 결과)
front 카메라를 960×720(4:3, 우리 렌더 버퍼 크기)으로 RGB·깊이·물체 구분 영상으로 내보내고, Cosmos 설정(spec) JSON 을 함께 쓴다.

- RGB  = 학습 화면을 만드는 그림 그대로(mesh_render, 기본 겉모습). 줄인 320×240 이 저장된 2판 화면과 같은지 프레임마다 잰다(재현 확인).
- 깊이 = 같은 카메라에서 광선을 쏴(Open3D RaycastingScene) 구한 거리 → Cosmos 자동 깊이(Video Depth Anything)와 같은 규칙:
         역수(가까울수록 큼)를 영상 전체 최소·최대로 0~255 → 가까울수록 밝은 흑백. 물체가 없는 곳(조리대 너머)은 가장 먼 값.
- 물체 구분 = 같은 광선이 처음 맞은 물체: 조리대·도마·칼날·손잡이·로봇 팔·집게·손·오이 조각(조각마다 다른 색). Cosmos 학습 때 쓴
         SAM2 지도처럼 물체마다 진한 단색, 아무것도 없는 곳은 검정. 오이 조각 색은 시간에 따라 이어진다(잘릴 때 큰 쪽이 원래 색을 물려받음).
- 그림 장면(Open3D Filament)의 재질은 건드리지 않는다. 광선 지도와 그림이 맞는지는 Filament 깊이와 비교해 meta.json 에 남긴다.

  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/export_inputs.py [--ep 11] [--out data/cosmos/ep011]
결과(--out): rgb.mp4 · depth.mp4 · seg.mp4(25fps, Cosmos 입력), seg_ids.npz(물체 번호, 손실 없음 — 결과 점검용), meta.json(카메라·칼 화소 위치·
칼질 프레임·재현 차이), spec_*.json(Cosmos 설정, 경로는 이 폴더 기준 상대 경로), preview.jpg(RGB | 깊이 | 구분, 몇 프레임)
"""
import argparse
import colorsys
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts/vla"), str(ROOT / "scripts")]
import cucumber_env as CE  # noqa: E402
import render_surface as RS  # noqa: E402
import retarget as RT  # noqa: E402

FPS = 25
CLASSES = ["background", "counter", "board", "blade", "handle", "robot_arm", "robot_gripper", "hand"]   # 0~7, 오이 조각은 8부터
PIECE0 = len(CLASSES)

# Cosmos 글 설명(prompt). 장면에 실제로 있는 것만 적는다(없는 것을 적으면 지어낸다). 부정 설명은 Cosmos 기본값(게임·CG 같은 화면을 피함)을 쓴다.
PROMPTS = {
    "home": ("A realistic video filmed at counter height in a home kitchen. A small white robot arm with black servo motors holds a "
             "stainless steel kitchen knife with a dark handle and slices a fresh green cucumber into round pieces on a light wooden "
             "cutting board, while a person's left hand holds the far end of the cucumber. The knife moves down through the cucumber "
             "and up again; the cut slices show pale green flesh with small seeds inside a thin dark green skin. Soft natural daylight "
             "from a window, realistic shadows and reflections, sharp focus, natural colors."),
    "lab": ("A realistic video filmed at counter height in a bright laboratory kitchen. A small white robot arm with black servo motors "
            "holds a stainless steel kitchen knife with a dark handle and slices a fresh green cucumber into round pieces on a cutting "
            "board on a grey countertop, while a person's left hand holds the far end of the cucumber. The knife moves down through the "
            "cucumber and up again; the cut slices show pale green flesh with small seeds inside a thin dark green skin. Even cool "
            "fluorescent lighting, realistic materials and reflections, sharp focus."),
}
# 조건 조합. 여러 조건 가중치는 Cosmos 가 합이 1 이하가 되게 다시 나눈다(config.py ControlConfig 설명).
VARIANTS = {
    # B: NVIDIA SO-101 시뮬→실물 강의(Cosmos 단계)의 조건 가중치 그대로 — 시뮬 정답 깊이·구분 + 우리 RGB 에서 자동 윤곽·흐림
    "sim": {"depth": {"control_path": "depth.mp4", "control_weight": 0.2}, "seg": {"control_path": "seg.mp4", "control_weight": 0.3},
            "edge": {"control_weight": 1.0}, "vis": {"control_weight": 0.1}},
    # A: 우리 RGB 만 줌(윤곽·흐림 자동). "보정해 둔 영상을 그대로 넣으면?" 에 해당
    "auto": {"edge": {"control_weight": 1.0}, "vis": {"control_weight": 0.5}},
    # C: 흐림 없이 구조(깊이·구분·윤곽)만 — 색·질감을 더 자유롭게(더 실사 쪽, 대신 우리 색은 덜 남음)
    "free": {"depth": {"control_path": "depth.mp4", "control_weight": 0.5}, "seg": {"control_path": "seg.mp4", "control_weight": 0.5},
             "edge": {"control_weight": 0.5}},
}
RUNS = [("sim", "home"), ("auto", "home"), ("free", "home"), ("free", "lab")]   # 노트북이 이 순서로 돌린다(앞의 것이 가장 중요)


def palette(n, seed=7):
    """서로 잘 구별되는 진한 색 n 개(0~255). Cosmos 학습 지도처럼 채도·밝기가 높은 단색, 검정 제외."""
    rng = np.random.default_rng(seed)
    hues = (np.arange(n) * 0.61803398875 + rng.uniform()) % 1.0
    cols = [colorsys.hsv_to_rgb(h, 0.75 + 0.25 * (i % 2), 0.95 - 0.25 * ((i // 2) % 2)) for i, h in enumerate(hues)]
    return (np.array(cols) * 255).round().astype(np.uint8)


class PieceColors:
    """오이 조각 열쇠(칼질 이력) → 색 번호. 잘려서 새 조각이 생기면 부모 색은 입자가 많은 쪽(남은 몸통)이 물려받고 나머지는 새 색."""

    def __init__(self, first):
        self.of, self.next = {}, first

    def update(self, raw):
        groups = {}
        for pc in raw:
            if pc["key"] not in self.of:
                groups.setdefault(pc["key"][:-1] if pc["key"] else None, []).append(pc)
        for parent, grp in groups.items():
            for i, pc in enumerate(sorted(grp, key=lambda q: -len(q["idx"]))):
                if i == 0 and parent is not None and parent in self.of:
                    self.of[pc["key"]] = self.of[parent]
                else:
                    self.of[pc["key"]], self.next = self.next, self.next + 1
        return self.of


def pinhole(cam, W, H):
    """SceneRenderer.render 와 같은 카메라(세로 화각, look_at, up 규칙) → 광선용 내부·외부 행렬(OpenCV: x 오른쪽, y 아래, z 앞)"""
    eye, look = np.asarray(cam["pos"], float), np.asarray(cam["lookat"], float)
    f = (look - eye) / np.linalg.norm(look - eye)
    up = np.array([0.0, 1.0, 0.0]) if abs(f[2]) > 0.97 else np.array([0.0, 0.0, 1.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    Rm = np.stack([x, y, f])
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = Rm, -Rm @ eye
    fy = (H / 2) / np.tan(np.radians(cam["fov"]) / 2)
    K = np.array([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])
    return K, E, f


def project(P, K, E):
    p = E[:3, :3] @ np.asarray(P, float) + E[:3, 3]
    return [round(float(K[0, 0] * p[0] / p[2] + K[0, 2]), 1), round(float(K[1, 1] * p[1] / p[2] + K[1, 2]), 1)]


def scene_meshes(env, R, X, static):
    """지금 프레임의 (꼭짓점, 삼각형, 물체 번호) 목록 — SceneRenderer.set_state 가 그리는 것과 같은 자세."""
    out = list(static)
    q4 = env.knife_actual()
    c, s = np.cos(q4[3]), np.sin(q4[3])
    Tk = np.eye(4)
    Tk[:3, :3], Tk[:3, 3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]], q4[:3]
    for (V, F), cls in zip(static_knife(env), (3, 4)):
        out.append((V @ Tk[:3, :3].T + Tk[:3, 3], F, cls))
    L = R.rb.fk(env.q7, env.kin.q8)
    for nm, m, _ in R.rb.meshes():
        T = L[nm]
        cls = 6 if (nm.startswith("Gripper") or nm.startswith("ST3215_8")) else 5
        out.append((np.asarray(m.vertices) @ T[:3, :3].T + T[:3, 3], np.asarray(m.faces), cls))
    return out, q4


_KNIFE = {}


def static_knife(env):
    if "m" not in _KNIFE:
        kn = {k: env.kcfg[k] for k in ("thickness", "length", "height", "bevel_height")} | {"edge_width": env.kcfg.get("edge_width", 0.0002)}
        blade, handle = RS.knife_meshes(kn)
        _KNIFE["m"] = [(np.asarray(blade.vertices), np.asarray(blade.faces)), (np.asarray(handle.vertices), np.asarray(handle.faces))]
    return _KNIFE["m"]


def static_meshes(env):
    """움직이지 않는 것: mesh_render.SceneRenderer.__init__ 의 도마·조리대 상자와 같은 치수(바꾸면 함께 바꿀 것), 손(cucumber_env.hand_mesh)"""
    cx, cy = env.center
    out = []
    for size, off, cls in (((0.36, 0.28, 0.018), (cx - 0.18, cy - 0.14, -0.018), 2), ((1.6, 1.2, 0.02), (cx - 0.7, cy - 0.6, -0.038), 1)):
        b = o3d.geometry.TriangleMesh.create_box(*size)
        b.translate(off)
        out.append((np.asarray(b.vertices), np.asarray(b.triangles), cls))
    if env.shape == "photo":
        h = env.hand_mesh()
        out.append((np.asarray(h.vertices), np.asarray(h.faces), 7))
    return out


def raycast(meshes, K, E, fwd, W, H):
    """화소마다 처음 맞은 물체 번호와 카메라 앞 방향 거리 z(m, 못 맞으면 inf)"""
    rs = o3d.t.geometry.RaycastingScene()
    lut = {}
    for V, F, cls in meshes:
        g = rs.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
        lut[g] = cls
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(E), W, H)
    ans = rs.cast_rays(rays)
    gid = ans["geometry_ids"].numpy().astype(np.int64)
    t = ans["t_hit"].numpy()
    d = rays.numpy()[..., 3:]
    z = t * (d @ fwd)
    miss = gid == o3d.t.geometry.RaycastingScene.INVALID_ID
    table = np.zeros(max(lut) + 1, np.int32)
    for g, c in lut.items():
        table[g] = c
    ids = np.where(miss, 0, table[np.where(miss, 0, gid)])
    return ids, np.where(miss, np.inf, z)


def encode(frames, path, crf):
    import av
    with av.open(str(path), "w") as out:
        st = out.add_stream("libx264", rate=FPS)
        st.height, st.width = frames[0].shape[:2]
        st.pix_fmt, st.options = "yuv420p", {"crf": str(crf), "preset": "slow"}
        for fr in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                out.mux(pk)
        for pk in st.encode():
            out.mux(pk)


def write_specs(out, ep, max_frames=None, tag=""):
    names = []
    for var, pr in RUNS:
        name = f"ep{ep:03d}{tag}_{var}_{pr}"
        spec = {"name": name, "prompt": PROMPTS[pr], "video_path": "rgb.mp4", "guidance": 3, "seed": 2025, **VARIANTS[var]}
        if max_frames:
            spec["max_frames"] = int(max_frames)
        (out / f"spec_{var}_{pr}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False))
        names.append(f"spec_{var}_{pr}.json")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=11)
    ap.add_argument("--src", default=str(ROOT / "data/sim_demos/elrobot_cucumber_v2"))
    ap.add_argument("--out", default=None, help="기본 data/cosmos/ep{NNN}")
    ap.add_argument("--max_frames", type=int, default=0, help="앞 몇 프레임만(시험용)")
    ap.add_argument("--check_every", type=int, default=15, help="광선 지도 vs Filament 깊이 비교 간격(프레임)")
    ap.add_argument("--look", choices=("photo", "plain"), default="photo",
                    help="plain = 겉모습 보정 전(10-15): 사진 맞춤 오이 무늬·혹 → 설정 단색(generic_colors), 도마 나뭇결 → 같은 평균색 단색. 모양·물리는 같다")
    ap.add_argument("--no_hand", action="store_true", help="왼손 그림 없이(10-24, 붙잡기 구속은 물리라 그대로)")
    ap.add_argument("--matte", action="store_true",
                    help="오이 껍질을 무광으로(10-24: Cosmos 결과가 시뮬 반사 하이라이트를 따라 반짝·클레이처럼 보여서). 거칠기 0.45 → 0.8, 코팅 광택 0.25 → 0")
    args = ap.parse_args()
    CE.CucumberEnv.SHOW_HAND = not args.no_hand
    tag = "" if args.look == "photo" else args.look
    out = Path(args.out or ROOT / f"data/cosmos/ep{args.ep:03d}{tag}")
    out.mkdir(parents=True, exist_ok=True)
    rows = {json.loads(s)["episode"]: json.loads(s) for s in open(Path(args.src) / "index.jsonl")}
    info = rows[args.ep]
    stored = np.load(Path(args.src) / f"ep{args.ep:03d}.npz")["front"]
    d = sorted((ROOT / "data/human_demos/kit").glob("30*_Cut*"))[args.ep // 3]

    t0 = time.time()
    env = CE.CucumberEnv(length=info["length"], shape=info["shape"])
    t, T, meta = RT.load(d)
    assert meta["trial"] == info["trial"], (meta["trial"], info["trial"])
    q4_cmd, _, _ = RT.episode_q4(t, T, env.psi, env.center, env.side)
    rig = info["rig"]
    env.kin.rb.T_base = RT.rig_T(rig, env.center) @ RT.T_BASE
    qs, _, fail = env.kin.ik_path(q4_cmd)
    assert not fail.any()
    if args.look == "plain":                                           # 겉모습 보정 끄기(같은 물리·같은 모양)
        fp = env.food_pieces
        fp.sec, fp.cache = None, {}                                     # sec=None → color() 가 generic_colors(설정 단색), 혹(돌기)도 없음
        fp.reset()
        avg = RS.wood_texture().reshape(-1, 3).astype(float).mean(0) / 255.0   # 나뭇결 질감의 평균색(Open3D 는 질감 값을 base_color 와 같은 식으로 씀)
        env.renderer.rr.scene.modify_geometry_material("board", RS.mat(tuple(avg), rough=0.7, reflect=0.3))
    env.reset(rig=rig, q7=qs[0])
    R = env.renderer
    if args.matte:
        R.m_skin.base_roughness, R.m_skin.base_reflectance, R.m_skin.base_clearcoat = 0.8, 0.25, 0.0
    W, H = R.res[0] * R.ss, R.res[1] * R.ss
    cam = env.front_cam()
    K, E, fwd = pinhole(cam, W, H)
    static = static_meshes(env)
    pal = palette(64)
    pcol = PieceColors(PIECE0)
    N = len(qs) if not args.max_frames else min(len(qs), args.max_frames)
    print(f"ep{args.ep:03d} {info['trial']} 오이 {info['length'] * 100:g}cm, {N}프레임, {W}×{H}, 장면 {time.time() - t0:.0f}s", flush=True)

    rgb, ids_all, z_all, rep, frames_meta, align, smalls = [], [], [], [], [], [], []
    for f in range(N):
        X = np.concatenate(list(env.cs.particles().values())).astype(float)
        R.set_state(X, env.knife_actual(), env.q7, env.kin.q8, env.T_base)
        full = R.render({"front": cam}, full={"front"})["front"]
        small = np.asarray(Image.fromarray(full).resize(R.res, Image.LANCZOS))
        rep.append(float(np.abs(small.astype(float) - stored[f].astype(float)).mean()))
        smalls.append(small)                                            # 정책 화면(320×240) — 손 없음 판 A2 학습 화면(10-24)
        meshes, q4 = scene_meshes(env, R, X, static)
        col = pcol.update(env.food_pieces.raw)
        for pc, mp in zip(env.food_pieces.raw, env.food_pieces.pieces):
            for (_nm, _V0, Fp, _Cp, _uv, _img), Vf in zip(mp.parts, mp.deform(X, resid=0.0)):
                meshes.append((Vf, Fp, col[pc["key"]]))
        ids, z = raycast(meshes, K, E, fwd, W, H)
        if f % args.check_every == 0 or f == N - 1:                     # 광선 지도와 그림이 같은 카메라인지: Filament 깊이와 비교
            zf = np.asarray(R.rr.render_to_depth_image(z_in_view_space=True))
            ok = np.isfinite(z) & np.isfinite(zf) & (zf > 0)
            diff = np.abs(z[ok] - zf[ok])
            align.append({"frame": f, "median_mm": round(float(np.median(diff)) * 1000, 3),
                          "p99_mm": round(float(np.percentile(diff, 99)) * 1000, 2),
                          "hit_agree": round(float((np.isfinite(z) == (np.isfinite(zf) & (zf > 0))).mean()), 4)})
        rgb.append(full)
        ids_all.append(ids.astype(np.uint8))
        z_all.append(z.astype(np.float32))
        yaw = q4[3]
        ax = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        frames_meta.append({"f": f, "t": round(f / FPS, 3), "knife_z_mm": round(float(q4[2]) * 1000, 2),
                            "knife_px": project(q4[:3], K, E),
                            "blade_ends_px": [project(q4[:3] - ax * RT.KNIFE_L / 2, K, E), project(q4[:3] + ax * RT.KNIFE_L / 2, K, E)],
                            "pieces": len(env.food_pieces.raw), "n_cuts": len(env.marks)})
        nxt = qs[min(f + 1, len(qs) - 1)]
        env.step_frame(env.kin.knife_q4(nxt)[0])
        env.update_robot(nxt)
        if f % 20 == 0:
            print(f"프레임 {f}/{N}: 재현 차이 {rep[-1]:.2f}/255, 조각 {len(env.food_pieces.raw)}, {time.time() - t0:.0f}s", flush=True)

    # 깊이: 역수(가까울수록 큼) → 영상 전체 최소·최대로 0~255(Cosmos _compute_depth_maps 와 같은 정규화), 못 맞은 곳 = 가장 먼 값
    zs = np.stack(z_all)
    zmax = float(np.nanmax(np.where(np.isfinite(zs), zs, np.nan)))
    inv = 1.0 / np.where(np.isfinite(zs), zs, zmax)
    g = ((inv - inv.min()) / (inv.max() - inv.min() + 1e-12) * 255).round().astype(np.uint8)
    depth_frames = [np.repeat(x[..., None], 3, -1) for x in g]
    ids = np.stack(ids_all)
    colors = np.zeros((256, 3), np.uint8)
    colors[1:] = pal[:255] if len(pal) >= 255 else np.resize(pal, (255, 3))
    seg_frames = [colors[x] for x in ids]
    encode(rgb, out / "rgb.mp4", 12)
    encode(depth_frames, out / "depth.mp4", 12)
    encode(seg_frames, out / "seg.mp4", 8)
    np.savez_compressed(out / "seg_ids.npz", ids=ids)
    np.savez_compressed(out / "policy_front.npz", front=np.stack(smalls))     # 무손실, 2판 npz 의 front 와 같은 만드는 법(960×720 → LANCZOS)
    np.savez_compressed(out / "depth_m.npz", z=np.where(np.isfinite(zs), zs, 0).astype(np.float16))
    specs = write_specs(out, args.ep, args.max_frames, tag)

    pick = sorted({0, N // 3, (2 * N) // 3, N - 1})
    sheet = [np.concatenate([rgb[i], depth_frames[i], seg_frames[i]], 1) for i in pick]
    Image.fromarray(np.concatenate(sheet, 0)).resize((3 * 480, len(pick) * 360)).save(out / "preview.jpg", quality=90)
    marks = [{"frame": round(m["step"] / CE.SPF, 1), "px": project([m["x"], m["y"], 0.0], K, E)} for m in env.marks]
    piece_keys = {}                                                     # 색 번호 → 그 번호를 쓴 조각 열쇠들(칼질 이력, "root" = 처음 통짜)
    for k, v in pcol.of.items():
        piece_keys.setdefault(v, []).append("_".join(map(str, k)) or "root")
    names = {i: c for i, c in enumerate(CLASSES)} | {v: ("cucumber_body" if "root" in ks else f"cucumber_slice_{v - PIECE0}")
                                                       for v, ks in piece_keys.items()}
    m = {"episode": args.ep, "look": args.look, "tag": tag, "hand": not args.no_hand, "matte": bool(args.matte), "trial": info["trial"], "task": info.get("task"), "length_m": info["length"], "frames": N, "fps": FPS,
         "size": [W, H], "camera": {k: (np.asarray(v).tolist() if k != "fov" else v) for k, v in cam.items()},
         "K": K.tolist(), "E": E.tolist(), "classes": names, "piece_keys": piece_keys, "palette": colors[:max(names) + 1].tolist(),
         "cuts": marks, "slices_mm_now": [round(x * 1000, 1) for x in env.slices()], "slices_mm_stored": info["slices_mm"],
         "render_mismatch": int(env.render_mismatch), "repro_mean_abs_255": {"mean": round(float(np.mean(rep)), 3), "max": round(float(np.max(rep)), 3)},
         "raycast_vs_filament_depth": align, "depth_rule": "inverse depth, per-video min-max 0..255, near=bright, miss=farthest",
         "specs": specs, "frames_meta": frames_meta, "wall_s": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    print(f"끝: {out} — 재현 차이 평균 {m['repro_mean_abs_255']}, 그림 어긋남 {m['render_mismatch']}, "
          f"칼질 {m['slices_mm_now']} (저장 {info['slices_mm']}), 광선 vs 그림 깊이 {align[:2]}…, {m['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
