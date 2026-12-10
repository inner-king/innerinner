"""[ours] 두부 일자 4조각 시나리오 녹화(super RTX 3060): 콘솔과 같은 로봇 궤적으로 innerinner MPM 을 풀고 프레임마다 입자를 저장.

12-11 결정(사용자 「A로 가자」): 겉면 메쉬(밀도 등위면 + 블러)는 모서리를 2~4 mm 둥글게 하고 단면을 안으로 줄여서, 녹화본은
입자 원판(innerinner 화면과 같은 서펠)으로 그림. 그래서 입자 위치 · 조각 번호 · 법선을 저장한다.

입력: --traj 폴더의 <id>.json = 콘솔 scenTrajectory(sc) 결과(static/index.html: 시작 자세 = 두부 위 12 cm → planSlices →
      sliceTrajectory). Q = 1/60 s 관절(7), T = 같은 프레임 집게 링크 4×4(행 우선, 베이스 좌표), phases.
물리 [innerinner]: innercut_live.Live.build 와 같음(같은 칼·재질·wet 3.46, 두부 놓고 0.3 s 안착), 격자만 --dx(기본 3 mm, 오프라인이라
      실시간 4 mm 보다 곱게). 칼 자세는 world_play_path 와 같이 R = T·GRASP_R, 원점 = T·KNIFE_ORIGIN, 1/60 s 마다 sim.step(auto_cut),
      끝에 0.5 s 멈춤.
법선 [innerinner, 그대로]: scripts/cutting/tofu_warp/render_w.py piece_normals_lattice — 조각마다 입자 격자 번호 공간
      (WarpTofu.lattice(), 칸 = 입자 간격)에서 tofu_cut_gs.density_normals, 두부 → 베이스 방향으로 돌림.
출력 --out/<id>/ (기본 runs/gs_synth/scenrec, 콘솔은 static/scenrec/<id>/ 로 가져감):
  parts.trp  'TRP1' | u32 N | u32 nf | u32 fps | u32 chunk(프레임) | u32 nc | f32 scale | f32 origin[3] | u8 pieces[nf] | 0 채움(4 맞춤)
             | u32 off[nc + 1] (파일 안 위치) | 청크 nc 개(각각 gzip, 콘솔은 DecompressionStream 으로 필요한 것만 풂)
     청크(풀면, 프레임 F 개): 위치 int16(좌표 = origin + 값 × scale), 프레임마다 x 줄(N) · y 줄 · z 줄.
        첫 프레임은 입자 번호 순으로 앞 입자와의 차, 나머지는 앞 프레임과의 차 → 아래 바이트 F·3N | 위 바이트 F·3N
        | 법선 int8 ×127, 프레임마다 x·y·z 줄, 첫 프레임 그대로 · 나머지 앞 프레임과의 차(256 나머지) F·3N
        | 조각 번호 u8(큰 조각부터 0, 1, …; 200 입자 아래 부스러기 255), 같은 차 F·N
  traj.json  Q(1/60 s 관절 7개), phases, 녹화 정보   ·   --index 로 index.json(목록 · 칼 · 도마) 다시 씀
  python scripts/cutting/gs_synth/mpm/innercut_rec.py [--only tofu_slice4_01] [--dx 0.003] [--fps 30]
  최종본(12-11, tofu_slice4_01d): --only tofu_slice4_01d --scenarios …/scenarios/tofu_slice4_deep.json --board-z -0.015 --knife-front 0.0375 --knife-spine 0.022
"""
import argparse
import gzip
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

import innercut_live as L

sys.path.insert(0, str(L.MOD / "dataset"))
from tofu_cut_gs import density_normals  # noqa: E402

SCALE = 5e-5            # 0.05 mm


def piece_normals_lattice(x_t, pc_, lat_lo, lat_sp, Rz):
    """[innerinner render_w.py, 그대로] 조각마다 밀도 법선을 입자 격자 번호 공간(두부 좌표, 칸 = 입자 간격)에서 구해 FK 방향으로."""
    xi = (x_t - lat_lo) / lat_sp
    nrm = torch.zeros_like(xi)
    nrm[:, 2] = 1.0
    for j in torch.unique(pc_).tolist():
        m = pc_ == j
        xs = xi[m]
        if len(xs) < 30:
            continue
        lo = torch.floor(xs.min(0).values) - 4
        n = int(float((xs.max(0).values - lo).max())) + 6
        nn, _ = density_normals(xs, lo, 1.0, n)
        nrm[m] = nn
    nrm = nrm / lat_sp
    nrm = nrm / nrm.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return nrm @ Rz.T


def encode_chunk(P, Nn, C):
    """P (F,N,3) int32 양자화 위치 · Nn (F,N,3) int8 · C (F,N) uint8 → 풀린 청크 바이트"""
    F = len(P)
    Pp = P.transpose(0, 2, 1)                                   # (F,3,N): 프레임마다 x 줄 · y 줄 · z 줄
    d = np.empty_like(Pp)
    d[0] = np.diff(Pp[0], axis=1, prepend=0)
    d[1:] = np.diff(Pp, axis=0)
    assert np.abs(d).max() < 32767
    u = d.astype(np.int16).reshape(-1).view(np.uint8).reshape(-1, 2)
    nb = Nn.transpose(0, 2, 1).astype(np.int8).view(np.uint8).astype(np.int16)
    nd = nb.copy(); nd[1:] = (nb[1:] - nb[:-1]) % 256
    cd = C.astype(np.int16).copy(); cd[1:] = (C[1:].astype(np.int16) - C[:-1]) % 256
    return u[:, 0].tobytes() + u[:, 1].tobytes() + nd.astype(np.uint8).tobytes() + cd.astype(np.uint8).tobytes()


def record(tr, a):
    live = L.Live(argparse.Namespace(model=a.model0, dx=a.dx, port=0, v_max=1, w_max_deg=90, variants=a.variants,
                                     scenarios=a.scenarios, mesh_vox=0.0024, mesh_hz=15, mesh_only=1))
    live.use_scenario(tr["id"])
    t0 = time.time()
    sim = live.build(live.centre)                       # 두부 놓고 0.3 s 안착
    T = np.asarray(tr["T"], np.float64).reshape(-1, 4, 4)
    frames = [(M[:3, :3] @ L.GRASP_R, M[:3, 3] + M[:3, :3] @ np.asarray(L.KNIFE_ORIGIN)) for M in T]
    frames += [frames[-1]] * 30                         # world_play_path 와 같이 끝에 0.5 s
    step = 60 // a.fps
    lat_lo, lat_sp = (torch.tensor(v, dtype=torch.float32, device="cuda") for v in sim.lattice())
    Rz = torch.tensor(np.asarray(sim.Rz, float), dtype=torch.float32, device="cuda")
    origin = np.array([*live.centre, 0.03], np.float64)
    buf, chunks, npc, sizes, t_nrm = [], [], [], [], 0.0
    N0 = None

    def snap():
        nonlocal N0, t_nrm
        x = sim.positions_fk()
        pc = np.asarray(sim.pieces())
        if N0 is None:
            N0 = len(x)
        assert len(x) == N0, "입자 수가 바뀜"
        ids, cnt = np.unique(pc, return_counts=True)
        big = ids[cnt >= 200][np.argsort(-cnt[cnt >= 200])]
        lab = np.full(len(pc), 255, np.uint8)
        for r, j in enumerate(big[:254]):
            lab[pc == j] = r
        npc.append(len(big)); sizes.append(sorted(cnt[cnt >= 200].tolist(), reverse=True))
        tn = time.time()
        xt = torch.tensor(sim.positions_t(), dtype=torch.float32, device="cuda")
        nrm = piece_normals_lattice(xt, torch.tensor(pc.astype(np.int64), device="cuda"), lat_lo, lat_sp, Rz).cpu().numpy()
        t_nrm += time.time() - tn
        q = np.round((x - origin) / SCALE).astype(np.int32)
        buf.append((q, np.clip(np.round(nrm * 127), -127, 127).astype(np.int8), lab))
        if len(buf) == a.chunk:
            flush()

    def flush():
        if buf:
            P, Nn, C = (np.stack([b[i] for b in buf]) for i in range(3))
            chunks.append(gzip.compress(encode_chunk(P, Nn, C), 6))
            buf.clear()
    snap()
    for i, (R, p) in enumerate(frames):
        sim.step(R, p, auto_cut=True)
        if (i + 1) % step == 0:
            snap()
    flush()
    nf = len(npc)
    head = b"TRP1" + struct.pack("<5I", N0, nf, a.fps, a.chunk, len(chunks)) + struct.pack("<4f", SCALE, *origin)
    head += np.minimum(np.array(npc), 255).astype(np.uint8).tobytes()
    head += b"\0" * ((4 - len(head) % 4) % 4)
    off = len(head) + 4 * (len(chunks) + 1) + np.concatenate([[0], np.cumsum([len(c) for c in chunks])])
    data = head + off.astype(np.uint32).tobytes() + b"".join(chunks)
    out = Path(a.out) / tr["id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "parts.trp").write_bytes(data)
    info = {"id": tr["id"], "frames": nf, "fps": a.fps, "chunk": a.chunk, "sim_frames_60hz": len(frames), "pieces_end": npc[-1],
            "piece_particles_end": sizes[-1], "particles": int(N0), "removed": 0, "dx_m": a.dx, "spacing_m": float(np.mean(sim.lattice()[1])),
            "settle_s": 0.3, "wall_s": round(time.time() - t0, 1), "normals_s": round(t_nrm, 1), "bytes": len(data),
            "model": live.model, "centre": list(live.centre), "yaw_deg": live.yaw, "size_m": [float(v) for v in live.real],
            "material": live.status["material"], "made": time.strftime("%Y-%m-%d %H:%M")}
    if a.board_z is not None:
        info |= {"board_z_robot": a.board_z, "knife_origin": list(L.KNIFE_ORIGIN), "knife_front": L.KNIFE["handle"]["front"],
                 "knife_spine": L.KNIFE["spine_above_tcp"]}
    tj = {"id": tr["id"], "fps_q": 60, "Q": [[round(v, 5) for v in q] for q in tr["Q"]], "phases": tr["phases"],
          "ik_miss_m": tr["miss"], "rec": info, "pieces": npc}
    (out / "traj.json").write_text(json.dumps(tj, ensure_ascii=False, separators=(",", ":")))
    return info


def write_index(a):
    scs = {s["id"]: s for s in json.load(open(a.scenarios))["scenarios"]}
    items = []
    for tj in sorted(Path(a.out).glob("*/traj.json")):
        info = json.load(open(tj))["rec"]
        sc = scs[info["id"]]
        items.append({k: sc.get(k) for k in ("id", "name", "size_m", "centre", "yaw_deg", "material", "target_pieces", "cuts")} |
                     {k: info[k] for k in ("pieces_end", "piece_particles_end", "frames", "fps", "particles", "dx_m", "spacing_m", "wall_s", "bytes")} |
                     {"duration_s": round((info["frames"] - 1) / info["fps"], 2), "traj_bytes": tj.stat().st_size})
    json.dump({"scenarios": items, "knife": json.loads(json.dumps(L.KNIFE)), "scene": json.loads(json.dumps(L.SCENE)),
               "note": "synth/innercut_rec.py (super RTX 3060, innerinner Warp MPM, 입자 원판)"},
              open(Path(a.out) / "index.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default=str(L.MOD / "scenarios/traj"), help="콘솔 scenTrajectory 결과 <id>.json 폴더")
    ap.add_argument("--out", default=str(L.ROOT / "runs/gs_synth/scenrec"))
    ap.add_argument("--scenarios", default=L.SCEN_JSON)
    ap.add_argument("--variants", default=L.VARIANTS)
    ap.add_argument("--dx", type=float, default=0.003)
    ap.add_argument("--fps", type=int, default=30, choices=(10, 15, 20, 30, 60))
    ap.add_argument("--chunk", type=int, default=15, help="청크당 프레임(탐색 단위)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--index", action="store_true", help="index.json 만 다시 씀")
    ap.add_argument("--knife-front", type=float, default=None, help="12-11: 쥐는 위치(TCP 가 날 뒤꿈치에서 뒤로, m) — vworld KNIFE 대신")
    ap.add_argument("--knife-spine", type=float, default=None, help="12-11: spine_above_tcp(m) — vworld KNIFE 대신")
    ap.add_argument("--board-z", type=float, default=None, help="12-11: 로봇 기준 도마 바닥 z(m). 로봇을 조리대 위로 15 mm 올림(사용자) → -0.015")
    a = ap.parse_args()
    if a.board_z is not None:
        L.SCENE["board"]["z"] = a.board_z
        print("도마 z (로봇 기준):", a.board_z, "→ 윗면", a.board_z + L.SCENE["board"]["size"][2], flush=True)
    if a.knife_front is not None or a.knife_spine is not None:     # 콘솔 scenTrajectory(sc.knife) 와 같은 쥐기로 MPM 칼 자세
        from vworld import world as VW
        if a.knife_front is not None: L.KNIFE["handle"]["front"] = a.knife_front
        if a.knife_spine is not None: L.KNIFE["spine_above_tcp"] = a.knife_spine
        h_, b_ = L.KNIFE["handle"], L.KNIFE["blade"]
        L.KNIFE_ORIGIN = (VW.TCP[0], VW.TCP[1] + b_["h"] - L.KNIFE["spine_above_tcp"], VW.TCP[2] + h_["front"])
        L.KNIFE["origin"] = L.KNIFE_ORIGIN
        print("칼 쥐기:", {k: L.KNIFE[k] for k in ("spine_above_tcp", "origin")}, "front", L.KNIFE["handle"]["front"], flush=True)
    a.model0 = str(sorted(Path(a.variants).glob("tofu_s0000_*.json"))[0])
    if not a.index:
        for f in sorted(Path(a.traj).glob("*.json")):
            tr = json.load(open(f))
            if a.only and tr["id"] != a.only:
                continue
            info = record(tr, a)
            print(info["id"], "→", info["pieces_end"], "조각", info["piece_particles_end"], "· 입자", info["particles"], "· 프레임", info["frames"],
                  f"· {info['bytes'] / 1e6:.1f} MB ·", info["wall_s"], "s (법선", info["normals_s"], "s)", flush=True)
    write_index(a)
