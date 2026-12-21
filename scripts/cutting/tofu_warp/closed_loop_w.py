"""[12-09 밤] 두부 Warp(w1) 닫힌 고리 시험(시뮬 쪽) — 떼어 둔 판의 장면(meta.json)을 Warp MPM 으로 다시 만들고, 0.1 초마다
정책 서버(scripts/cutting/tofu_warp/vla/policy_server_tofu.py, lerobot 환경)에 탑뷰·손목 화면과 관절 8 칸을 보내 받은 관절 목표로 팔을 움직여 두부를 썬다.

closed_loop_tofu.py(다른 세션의 Taichi v2 판)를 Warp 물리로 옮긴 것. 판정(find_cuts·judge)·서버 통신·정책 화면 처리는 그 파일 것을 그대로 쓴다.
  - 두부: meta 의 크기·자리·돌림·물성(E·G_c·밀도·둥근 모서리)·MPM 칸·물막 접착 세기(wet)·보정(sep_damp 등) 그대로
  - 칼질 시작(begin_cut): 생성기는 계획을 알아 첫 tilt 프레임에 시작하지만, 여기서는 칼날 가장 낮은 점이 윗면 ±4 mm 에서
    내려가는 중이고 두부 발자국 안이면 스스로 시작(WarpTofu.want_cut, 이미 있는 칼질 면 3 mm·5° 안이면 다시 시작 안 함)
  - 화면: render_w.Renderer(생성기 그림 코드 그대로, meta 의 증강 값)
  - 행동(도, 다음 0.1 초 뒤 관절 목표)을 60 Hz 6 걸음에 나눠 선형으로 옮겨 감
쓰는 법(시뮬 파이썬, 정책 서버를 먼저 띄움):
  ${PYTHON:-python3} scripts/cutting/tofu_warp/closed_loop_w.py --src data/tofu_warp/episodes_w1 --ep ep0060 --policy server --port 6100 --out <폴더>
  --policy replay(데이터 행동 그대로 — 시뮬·판정 확인용)·hold(가만히)
나오는 것: result.json(칼질 선 자리·깊이·편 두께·붙음·성공), traj.npz, video.mp4(정책이 본 탑뷰|손목 + 글자)
"""
import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
for p_ in ("scripts/cutting/tofu_gs", "scripts/cutting/tofu_warp", "scripts/cutting/tofu_warp/vla", "scripts/cutting/food"):
    sys.path.insert(0, str(ROOT / p_))
from robot import KNIFE, Kin  # noqa: E402
from gen_tofu_episode import FRAME_S, keep_above_board  # noqa: E402
from gen_tofu_episode_v2 import JOINT_LIM_DEG, TASKS, knife_from_link2  # noqa: E402
from warp_tofu import FIRM_TOFU, WarpTofu  # noqa: E402
from render_w import Renderer, piece_normals_lattice  # noqa: E402
from closed_loop_tofu import AUTH, find_cuts, judge, pack, policy_img, unpack  # noqa: E402


class SceneW:
    def __init__(self, meta, a, dev="cuda"):
        self.meta, self.dev = meta, dev
        s = float(meta["fk_per_real"])
        self.s = s
        self.tofu = [float(v) for v in meta["tofu_size_m"]]
        self.centre = np.array(meta["tofu_centre"], float)
        self.bz = float(meta["board_z"])
        psi = math.radians(float(meta["tofu_yaw_deg"]))
        self.u2 = np.array([math.cos(psi), math.sin(psi)])
        self.v2 = np.array([-math.sin(psi), math.cos(psi)])
        m = meta["material"]
        mat = dataclasses.replace(FIRM_TOFU, youngs_modulus=float(m["E_Pa"]), fracture_energy=float(m["Gc"]), density=float(m["rho"]),
                                  relaxed_modulus=float(m["relaxed_E_Pa"]), relaxation_time=float(m.get("relax_s", FIRM_TOFU.relaxation_time)))
        if m.get("food_variation"):
            mat = dataclasses.replace(mat, tensile_strength=float(m["E_Pa"]) / 10.0)
        blk = np.array(self.tofu, float) / s
        r_edge = float(meta.get("r_edge_mm", 3.0)) / 1000

        def inside(q):
            h_ = blk / 2
            r_ = min(r_edge, 0.45 * float(h_.min()))
            d_ = np.abs(q - h_) - (h_ - r_)
            return np.linalg.norm(np.maximum(d_, 0.0), axis=1) <= r_
        fx = meta.get("fixes", {})
        self.sim = WarpTofu(tuple(self.centre), float(meta["tofu_yaw_deg"]), self.tofu, self.bz, s=s, mat=mat,
                            dx=float(meta["dx_mm_real"]) / 1000, inside=inside, blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"],
                            blade_t=KNIFE["blade"]["t"], wet=meta["adhesion"].get("wet"), seed=int(meta["seed"]), device=a.sim_device,
                            top_margin=float(meta.get("top_margin_m", a.top_margin_w)), side_margin=float(meta.get("side_margin_m", 0.03)),
                            sep_damp=fx.get("sep_damp", 300.0), bounce_damp=fx.get("bounce_damp", 50.0),
                            spine_topple=fx.get("spine_topple", 4.0), spine_below=fx.get("spine_below", 0.75),
                            spine_near=fx.get("spine_near", 0.015), spine_adh_off=fx.get("spine_adh_off", True),
                            spine_non_active=fx.get("spine_non_active", True), sep_active_only=fx.get("sep_active_only", True),
                            adh_pa_cap=fx.get("adh_pa_cap", 350.0), adh_sigma_base=fx.get("adh_sigma_base", 80.0),
                            adh_tau_scale=fx.get("adh_tau_scale", 2.5), adh_one_side=fx.get("adh_one_side", True),
                            verbose=False)
        self.sim.settle(a.settle_w)
        self.kin = Kin()
        self.sag, self.roll = float(meta["sag_deg"]), float(meta["roll_deg"])
        self.L = KNIFE["blade"]["len"]
        self.s_edge = np.linspace(0, self.L, 25)
        x0 = self.sim.positions_fk()
        self.u_init = (x0[:, :2] - self.centre) @ self.u2 + self.tofu[0] / 2
        lo_, sp_ = self.sim.lattice()
        self.lat_lo = torch.tensor(lo_, device=dev, dtype=torch.float32)
        self.lat_sp = torch.tensor(sp_, device=dev, dtype=torch.float32)
        self.Rz_t = torch.tensor(self.sim.Rz, device=dev, dtype=torch.float32)
        self.ren = Renderer(self.kin, self.bz, meta["visual"], bool(meta["aug"]), self.sim.n, self.sim.spacing_fk(), int(meta["seed"]), dev=dev,
                            tofu_px=a.tofu_px, board_px=a.board_px)

    def knife(self, q7):
        Rk, pk = knife_from_link2(self.kin.fk(q7), self.sag, self.roll)
        return keep_above_board(Rk, pk, self.bz, self.L)

    def advance(self, q_from, q_to, n=6):
        fs = []
        for i in range(n):
            q = q_from + (q_to - q_from) * (i + 1) / n
            R, p, rot = self.knife(q)
            fs.append(self.sim.step(R, p, auto_cut=True))
        return R, p, rot, np.mean(fs, 0)

    def edge_geo(self, R, p):
        e = p[None] + self.s_edge[:, None] * R[:, 1][None]
        rel = e[:, :2] - self.centre
        u = rel @ self.u2 + self.tofu[0] / 2
        v = rel @ self.v2
        inside = (np.abs(v) < self.tofu[1] / 2) & (u > -0.005) & (u < self.tofu[0] + 0.005)
        if inside.any():
            return float(e[inside, 2].min() - self.bz), float(u[inside].mean()), True
        return float(e[:, 2].min() - self.bz), float(u[np.argmin(np.abs(v))]), False

    def stuck(self, cuts_u):
        xs = self.sim.positions_fk()
        up = xs[:, 2] > self.bz + self.tofu[2] + 0.004
        band = np.searchsorted(np.sort(np.asarray(cuts_u, float)), self.u_init)
        return [round(float(up[band == j].sum() / max((band == j).sum(), 1)), 3) for j in range(len(cuts_u) + 1)]

    def render(self, q7, R, p):
        dev = self.dev
        x = torch.tensor(self.sim.positions_fk(), device=dev)
        F = torch.tensor(self.sim.F_fk(), device=dev)
        pcs = torch.tensor(self.sim.pieces(), device=dev)
        x_t = torch.tensor(self.sim.positions_t().astype(np.float32), device=dev)
        nrm = piece_normals_lattice(x_t, pcs, self.lat_lo, self.lat_sp, self.Rz_t)
        return self.ren.render(x, F, pcs, R, p, q7, nrm=nrm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep", required=True)
    ap.add_argument("--src", default=str(ROOT / "data/tofu_warp/episodes_w1"))
    ap.add_argument("--task", default="own", choices=("own", "swap", "thick", "thin"))
    ap.add_argument("--policy", default="server", choices=("server", "replay", "hold"))
    ap.add_argument("--port", type=int, default=6100)
    ap.add_argument("--seed", type=int, default=0, help="정책 잡음 seed(판 seed × 1000 + 이 값)")
    ap.add_argument("--max_s", type=float, default=0.0, help="최대 길이(초). 0 = 데이터 길이 + 20 초")
    ap.add_argument("--idle_s", type=float, default=4.0, help="두부 위 2 cm 넘게 떠서 관절이 거의 안 움직인 채 이만큼이면 끝냄")
    ap.add_argument("--settle_w", type=float, default=0.5)
    ap.add_argument("--sim_device", default="cuda:0", help="Warp 물리 장치(cuda:0 | cpu — GPU 를 배치가 쓸 때 짧은 점검용)")
    ap.add_argument("--top_margin_w", type=float, default=0.07)
    ap.add_argument("--tofu_px", type=float, nargs=4, default=(466, 256, 617, 413))
    ap.add_argument("--board_px", type=float, nargs=4, default=(290, 190, 750, 515))
    ap.add_argument("--save_frames", type=int, nargs="*", default=[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    src = Path(a.src) / a.ep
    meta = json.load(open(src / "meta.json"))
    rows = [json.loads(l) for l in open(src / "states.jsonl")]
    kind = meta["kind"]
    told = {"own": kind, "swap": "thin" if kind == "thick" else "thick", "thick": "thick", "thin": "thin"}[a.task]
    task = TASKS[told]
    fps = float(meta.get("fps", 10.0))
    n_sub = int(round(1 / (fps * FRAME_S)))
    max_s = a.max_s or (len(rows) / fps + 20.0)
    sc = SceneW(meta, a)
    print(f"[{a.ep} {kind} 장면, 지시 {told}] 입자 {sc.sim.n}, dx {meta['dx_mm_real']} mm, wet {meta['adhesion'].get('wet')}, "
          f"준비 {time.time() - T0:.0f}초", flush=True)
    lim = np.radians(JOINT_LIM_DEG)
    grip8 = float(meta["grip8_deg"])
    q = np.radians(np.asarray(rows[0]["q_deg"][:7], float))
    conn = None
    if a.policy == "server":
        conn = Client(("127.0.0.1", a.port), authkey=AUTH)
        conn.send({"cmd": "reset", "seed": int(meta["seed"]) * 1000 + a.seed, "task": task})
        assert conn.recv() == "ok"
    q_cmd_data = np.radians(np.array([r["q_cmd_deg"][:7] for r in rows], float))
    R, p, rot = sc.knife(q)
    sc.sim.step(R, p, begin_cut=False, phase="move", allow_skip=False)
    vid_tmp = out / "video_raw.mp4"
    vw = cv2.VideoWriter(str(vid_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 400))
    log = dict(q=[], act=[], R=[], p=[], rot=[], low=[], aim=[], inside=[], infer_ms=[], clipped=[], force=[])
    tm = dict(sim=0.0, render=0.0, policy=0.0)
    idle, fi = 0, 0
    n_max = int(round(max_s * fps))
    stop = "max_s"
    fN = np.zeros(3)
    while True:
        t1 = time.time()
        top, wr = sc.render(q, R, p)
        if fi in a.save_frames:
            cv2.imwrite(str(out / f"frame{fi:04d}_top.jpg"), top, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out / f"frame{fi:04d}_wrist.jpg"), wr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        top_p, wr_p = policy_img(top), policy_img(wr)
        t2 = time.time()
        tm["render"] += t2 - t1
        low, aim, inside = sc.edge_geo(R, p)
        state = np.r_[np.degrees(q), grip8].astype(np.float32)
        if a.policy == "server":
            conn.send({"cmd": "act", "state": pack(state), "top": pack(top_p), "wrist": pack(wr_p)})
            act = unpack(conn.recv()).astype(float)
        elif a.policy == "replay":
            act = np.r_[np.degrees(q_cmd_data[min(fi + 1, len(rows) - 1)]), grip8]
        else:
            act = state.astype(float)
        t3 = time.time()
        tm["policy"] += t3 - t2
        q_t = np.radians(act[:7])
        q_c = np.clip(q_t, lim[:, 0], lim[:, 1])
        for k, v in (("q", np.degrees(q)), ("act", act), ("R", R), ("p", p), ("rot", rot), ("low", low), ("aim", aim), ("inside", inside),
                     ("infer_ms", (t3 - t2) * 1000), ("clipped", bool(np.any(np.abs(q_c - q_t) > 1e-6))), ("force", fN)):
            log[k].append(v)
        bar = np.zeros((40, 1280, 3), np.uint8)
        txt = (f"{a.ep} ({kind} scene)  told: {told}  t={fi / fps:5.1f}s  blade low {low / meta['fk_per_real'] * 1000:6.1f} mm  "
               f"aim {aim / meta['fk_per_real'] * 100:5.2f} cm  cuts {len(sc.sim.cut_frames)}  {a.policy}")
        cv2.putText(bar, txt, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack([top_p[:, :, ::-1], wr_p[:, :, ::-1]])]))
        fi += 1
        if fi >= n_max or (a.policy == "replay" and fi >= len(rows)):
            stop = "max_s" if a.policy != "replay" else "replay_end"
            break
        moving = float(np.degrees(np.abs(q_c - q)).max())
        idle = idle + 1 if (moving < 0.3 and low > sc.tofu[2] + 0.02) else 0
        if idle >= int(a.idle_s * fps) and fi > 30:
            stop = "idle"
            break
        R, p, rot, fN = sc.advance(q, q_c, n_sub)
        q = q_c
        tm["sim"] += time.time() - t3
        if fi % 100 == 0:
            print(f"  프레임 {fi} ({fi / fps:.0f}초): 시뮬 {tm['sim']:.0f} · 그림 {tm['render']:.0f} · 정책 {tm['policy']:.0f} 초, "
                  f"칼날 가장 낮은 점 {low / sc.s * 1000:.1f} mm(실제), 칼질 시작 {len(sc.sim.cut_frames)}", flush=True)
    vw.release()
    if conn is not None:
        conn.send({"cmd": "bye"})
        conn.close()
    lines = find_cuts(log["low"], log["aim"], log["inside"], sc.tofu[2], meta["fk_per_real"])
    res = judge(lines, told)
    stuck = sc.stuck([ln["u_fk_mm"] / 1000 for ln in lines if ln["through"]])
    wsum = sc.sim.summary()
    data_lines = np.round(np.cumsum(meta["thick_real_cm"]), 3).tolist()
    fmag = np.linalg.norm(np.array(log["force"]), axis=1)
    result = {"ep": a.ep, "scene_kind": kind, "told": told, "task": task, "policy": a.policy, "frames": fi, "sec": round(fi / fps, 1),
              "stop": stop, "lines": lines, **res, "data_cut_lines_cm": data_lines,
              "stuck_frac_by_band": stuck, "stuck_note": "정책이 끝까지 썬 선으로 나눈 띠마다(왼쪽부터, 마지막 = 남은 덩어리) 처음 윗면 + 4 mm 위 입자 비율",
              "warp": wsum, "knife_force_max_N": round(float(fmag.max()), 2) if len(fmag) else None,
              "knife_pressed_into_board_frames": int(sum(1 for r in log["rot"] if r > 0.5)),
              "joint_clipped_frames": int(sum(log["clipped"])),
              "max_joint_step_deg": round(float(np.abs(np.diff(np.array(log["q"]), axis=0)).max()), 2) if fi > 1 else None,
              "infer_ms_median": round(float(np.median(log["infer_ms"])), 1),
              "time_s": {k: round(v, 1) for k, v in tm.items()} | {"wall": round(time.time() - T0, 1)},
              "differences_from_data": "AV1 압축 없음, 칼질 시작은 높이 판정(auto_cut), 다가가기도 정책"}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    np.savez_compressed(out / "traj.npz", **{k: np.array(v) for k, v in log.items()})
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vid_tmp), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out / "video.mp4")], check=True)
        vid_tmp.unlink()
    except Exception as e:  # noqa: BLE001
        print("ffmpeg 실패 — video_raw.mp4 그대로:", e)
    print(json.dumps({k: result[k] for k in ("ep", "scene_kind", "told", "policy", "sec", "stop", "cut_through_lines", "piece_cm",
                                            "success", "stuck_frac_by_band", "time_s")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
