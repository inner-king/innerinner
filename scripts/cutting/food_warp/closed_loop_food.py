"""[12-10] 감자·생 돼지 닫힌 고리 시험(시뮬 쪽, reports/92) — 생성한 판(ep 폴더)의 장면을 WarpFood 로 다시 만들고,
0.1 초마다 정책 서버(scripts/cutting/tofu_warp/vla/policy_server_tofu.py, lerobot 환경)에 탑뷰·손목 화면과 관절 8 칸을 보내
받은 관절 목표로 팔을 움직여 썬다. 두부 closed_loop_w.py 와 같은 꼴(통신·정책 화면 처리 같음).
  - 편썰기 시험(--stage slice): 그 판 처음 장면(재료 자리·방향·재료값·손 상자)에서 정책이 처음부터.
  - 채썰기 시험(--stage julienne): 그 판 편썰기를 데이터 관절로 재생 → 생성기와 같은 규칙으로 편 쌓기 → 정책이 채썰기.
  - 칼질 시작은 생성기와 같은 auto_cut(닿기 직전 칼 면).
판정: 이번 단계에서 끝까지 썬 칼질 수, 새로 생긴 조각(200 입자 이상)의 두께(처음 자리 또는 쌓은 자리 기준 칼질 방향 폭).
  성공 = 끝까지 썬 칼질 ≥ 계획 칼질 수 − 1 이고, 새 조각 두께가 모두 2~7 mm.
쓰는 법(시뮬 파이썬, 정책 서버를 먼저 띄움):
  python scripts/cutting/food_warp/closed_loop_food.py --ep_dir <…/ep0007> --stage slice --policy server --port 6100 --out <폴더>
  --policy replay(데이터 관절 그대로 — 시뮬·판정 확인용) · hold(가만히)
"""
import argparse
import io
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
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (str(HERE), str(ROOT / "scripts/cutting/tofu_warp"), str(ROOT / "scripts/cutting/tofu_gs"), str(ROOT / "scripts/cutting/food")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from warp_food import WarpFood  # noqa: E402
from robot import KNIFE, Kin  # noqa: E402
from gen_tofu_episode import FRAME_S, keep_above_board  # noqa: E402
from gen_tofu_episode_v2 import JOINT_LIM_DEG, knife_from_link2  # noqa: E402
from render_w import Renderer, piece_normals_lattice  # noqa: E402

AUTH = b"tofu"


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def unpack(t):
    return np.frombuffer(t[2], dtype=t[0]).reshape(t[1]).copy()


def policy_img(bgr):
    """생성기 JPEG(품질 92, 640×360) → to_lerobot_food.py(PIL RGB, 640×360 쌍선형)와 같은 길."""
    small = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return np.asarray(Image.open(io.BytesIO(enc.tobytes())).convert("RGB").resize((640, 360), Image.BILINEAR))


class Scene:
    def __init__(self, ep_dir, stage, a, dev="cuda"):
        self.dev = dev
        self.ep_dir = Path(ep_dir)
        m1 = json.loads((self.ep_dir / "slice" / "meta.json").read_text())
        self.meta = json.loads((self.ep_dir / stage / "meta.json").read_text())
        self.m1 = m1
        food = m1["food"]
        self.food = food
        s = float(m1["fk_per_real"])
        self.s = s
        self.bz = float(m1["board_z"])
        side_m = float(m1.get("side_margin_m", 0.065 if food == "potato" else 0.035))
        top_m = float(m1.get("top_margin_m", 0.06))
        adh = m1.get("adhesion") or {}          # [12-10 13:50] 데이터와 같은 칼 접착(없으면 끔)
        adh_kw = {k: adh[k] for k in ("wet", "adh_release", "adh_pa_cap", "adh_sigma_base", "adh_tau_scale", "adh_one_side") if k in adh}
        adh_kw.setdefault("wet", None)
        self.sim = WarpFood(food, tuple(m1["food_centre_fk"]), float(m1["food_yaw_deg"]), self.bz, s=s, e_scale=float(m1.get("e_scale", 1.0)),
                            dx=float(m1["dx_mm_real"]) / 1000, seed=int(m1["seed"]), device=a.sim_device, side_margin=side_m,
                            top_margin=top_m, verbose=False, **adh_kw)
        self.sim.settle(a.settle_w)
        self.sim.hold_boxes([m1["hold_boxes_t_m"][0]])
        self.kin = Kin()
        self.L = KNIFE["blade"]["len"]
        self.sag, self.roll = float(m1["sag_deg"]), float(m1["roll_deg"])
        vis = m1["visual"]
        lo_, sp_ = self.sim.lattice()
        self.lat_lo = torch.tensor(lo_, device=dev, dtype=torch.float32)
        self.lat_sp = torch.tensor(sp_, device=dev, dtype=torch.float32)
        self.Rz_t = torch.tensor(self.sim.Rz, device=dev, dtype=torch.float32)
        if "sim" in vis:      # [12-10 10:10] 시뮬 장면 판(render_sim) — 데이터와 같은 카메라·도마·색
            from render_sim import SimRenderer
            self.ren = SimRenderer(self.kin, self.bz, vis, bool(m1["aug"]), self.sim.n, self.sim.spacing_fk(), int(m1["seed"]), dev=dev)
        else:
            self.ren = Renderer(self.kin, self.bz, vis, bool(m1["aug"]), self.sim.n, self.sim.spacing_fk(), int(m1["seed"]), dev=dev)
        self.ren.tofu_rgb = torch.tensor(np.clip(self.sim.colors() * np.array(vis.get("food_col", [1, 1, 1])), 0, 1), device=dev,
                                         dtype=torch.float32)
        self.cut0 = 0
        self.board_clear = float(a.board_clear)
        self.x_ref = self.sim.x_rest0_t.copy()      # 두께를 잴 기준 자리(편썰기: 처음 자리, 채썰기: 쌓은 자리)

    def knife(self, q7):
        Rk, pk = knife_from_link2(self.kin.fk(q7), self.sag, self.roll)
        return keep_above_board(Rk, pk, self.bz, self.L, clear=self.board_clear)

    def advance(self, q_from, q_to, n=6, auto_cut=True):
        fs = []
        for i in range(n):
            q = q_from + (q_to - q_from) * (i + 1) / n
            R, p, rot = self.knife(q)
            fs.append(self.sim.step(R, p, auto_cut=auto_cut))
        return R, p, rot, np.mean(fs, 0)

    def replay_slice_and_stack(self, stack_gap=0.008, settle_stack=0.3):
        """채썰기 시험 준비: 편썰기 데이터 관절(10 fps, q_deg = 흔들림 포함 실행 관절)을 6 걸음씩 이어 재생 → 편 쌓기(생성기와 같은 규칙)."""
        rows = [json.loads(l) for l in open(self.ep_dir / "slice" / "states.jsonl")]
        q = np.radians(np.asarray(rows[0]["q_deg"][:7], float))
        R, p, _ = self.knife(q)
        self.sim.step(R, p, begin_cut=False, phase="move", allow_skip=False)
        for r in rows[1:]:
            qn = np.radians(np.asarray(r["q_deg"][:7], float))
            # [12-10 08:15] 생성기와 같이 칼질 시작은 기울이기·밀기에서만(옮기기 중 공중 가짜 칼질 막기)
            R, p, _, _ = self.advance(q, qn, 6, auto_cut=r.get("phase", "push").rstrip("0123456789") in ("tilt", "push"))
            q = qn
        sim = self.sim
        pc = sim.pieces()
        ids, cnt = np.unique(pc, return_counts=True)
        body = int(ids[np.argmax(cnt)])
        sl = [int(j) for j, c in zip(ids, cnt) if j != body and c >= 200]
        blk = sim.block
        stack_gap = float(self.m1.get("stack_gap_m", stack_gap))
        st = sim.stack_pieces(sl, (-blk[0] / 2 - stack_gap - blk[2] / 2, 0.0))
        m2 = self.meta.get("stack")
        if m2:
            fp, hold2 = m2["fp_t_m"], m2["hold_t_m"]
        else:   # 시험 장면(scene_only): 생성기와 같은 규칙으로 판정 범위·손 상자
            lo, hi = st["lo"], st["hi"]
            fp = (lo[0] - 0.002, hi[0] + 0.002, lo[1] - 0.002, hi[1] + 0.002)
            jsum = sum(self.meta.get("thick_real_mm") or [4.0, 4.0, 4.0]) / 1000.0
            hold2 = (lo[0] + jsum + float(self.meta.get("hold_gap_m", 0.006)), hi[0] + 0.004, lo[1] - 0.004, hi[1] + 0.004)
        sim.set_target(fp, st["top"])
        for _ in range(int(round(settle_stack / FRAME_S))):
            sim.step(R, p, begin_cut=False, phase="move", allow_skip=False)
        sim.hold_boxes([self.m1["hold_boxes_t_m"][0], hold2])
        self.cut0 = len(sim.cut_frames)
        self.x_ref = sim.positions_t().copy()
        self.q_end_slice = q
        return dict(replayed_frames=len(rows), stacked=st["order"], stack_top_mm=round(st["top"] * 1000, 1),
                    data_stack_top_mm=round(m2["top"] * 1000, 1) if m2 else None)

    def render(self, q7, R, p):
        dev = self.dev
        x = torch.tensor(self.sim.positions_fk(), device=dev)
        F = torch.tensor(self.sim.F_fk(), device=dev)
        pcs = torch.tensor(self.sim.pieces(), device=dev)
        x_t = torch.tensor(self.sim.positions_t().astype(np.float32), device=dev)
        nrm = piece_normals_lattice(x_t, pcs, self.lat_lo, self.lat_sp, self.Rz_t)
        return self.ren.render(x, F, pcs, R, p, q7, nrm=nrm)

    def judge(self, n_plan):
        sim = self.sim
        s = sim.summary()
        comp = s["cut_complete"][self.cut0:]
        n_done = int(sum(1 for c in comp if c))
        pc = sim.pieces()
        ids, cnt = np.unique(pc, return_counts=True)
        body = int(ids[np.argmax(cnt)])
        sp = sim.spacing
        th = []
        for j, c in zip(ids.tolist(), cnt.tolist()):
            if j == body or c < 200:
                continue
            xs = self.x_ref[pc == j]
            if self.cut0 == 0:                       # 편: 처음 자리에서 x(u) 폭
                w = float(np.percentile(xs[:, 0], 98) - np.percentile(xs[:, 0], 2)) + sp
            else:                                    # 채: 쌓은 자리에서 x 폭(쌓은 더미 안 조각만)
                w = float(np.percentile(xs[:, 0], 98) - np.percentile(xs[:, 0], 2)) + sp
            th.append(round(w * 1000, 2))
        new = th if self.cut0 == 0 else [t for t in th if t < 12.0]
        ok_th = bool(new) and all(2.0 <= t <= 7.0 for t in new[: max(n_plan, 1)])
        return dict(cuts_started=len(comp), cuts_through=n_done, plan_cuts=n_plan, piece_width_mm=sorted(th),
                    success=bool(n_done >= max(n_plan - 1, 1) and ok_th))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep_dir", required=True)
    ap.add_argument("--stage", default="slice", choices=("slice", "julienne"))
    ap.add_argument("--policy", default="server", choices=("server", "replay", "hold"))
    ap.add_argument("--port", type=int, default=6100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra_s", type=float, default=15.0, help="최대 길이 = 데이터 길이 + 이 값(초)")
    ap.add_argument("--max_s", type=float, default=0.0, help="0 이 아니면 최대 길이를 이 값(초)으로 자름(짧은 점검용)")
    ap.add_argument("--idle_s", type=float, default=5.0)
    ap.add_argument("--settle_w", type=float, default=0.4)
    ap.add_argument("--sim_device", default="cuda:0")
    ap.add_argument("--board_clear", type=float, default=0.0005, help="칼날 전체 하한(도마 위 FK m) — 생성기 12-10 08:55 판과 같게")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    ep = Path(a.ep_dir)
    sc = Scene(ep, a.stage, a)
    prep = sc.replay_slice_and_stack() if a.stage == "julienne" else {}
    meta = sc.meta
    st_file = ep / a.stage / "states.jsonl"
    if st_file.exists():
        rows = [json.loads(l) for l in open(st_file)]
        data_len_s = len(rows) / float(meta.get("fps", 10.0))
    else:   # 시험 장면의 채썰기: 시작 자세 = 편썰기 계획 마지막 자세, 길이는 --max_s 또는 40 초
        last = [json.loads(l) for l in open(ep / "slice" / "states.jsonl")][-1]
        rows = [last]
        data_len_s = 40.0 - a.extra_s
    task = meta["task"]
    fps = float(meta.get("fps", 10.0))
    n_sub = int(round(1 / (fps * FRAME_S)))
    n_max = int(round((data_len_s + a.extra_s) * fps))
    if a.max_s > 0:
        n_max = min(n_max, int(round(a.max_s * fps)))
    n_plan = int(meta.get("passes", 0))
    print(f"[{ep.name} {a.stage}] {task} | 입자 {sc.sim.n}, 준비 {time.time() - T0:.0f}초 {prep}", flush=True)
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
    log = dict(q=[], act=[], infer_ms=[], clipped=[], force=[])
    tm = dict(sim=0.0, render=0.0, policy=0.0)
    idle, fi, stop = 0, 0, "max_s"
    fN = np.zeros(3)
    top_z = sc.sim.z_top
    while True:
        t1 = time.time()
        top, wr = sc.render(q, R, p)
        top_p, wr_p = policy_img(top), policy_img(wr)
        t2 = time.time()
        tm["render"] += t2 - t1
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
        for k, v in (("q", np.degrees(q)), ("act", act), ("infer_ms", (t3 - t2) * 1000), ("clipped", bool(np.any(np.abs(q_c - q_t) > 1e-6))),
                     ("force", fN)):
            log[k].append(v)
        bar = np.zeros((40, 1280, 3), np.uint8)
        low = min(e[2] for e in sc.sim.knife_pose(R, p)[1]["ends"])
        txt = (f"{ep.name} {a.stage}  t={fi / fps:5.1f}s  blade low {(low - top_z) * 1000:6.1f} mm vs top  cuts {len(sc.sim.cut_frames) - sc.cut0}"
               f"  {a.policy}")
        cv2.putText(bar, txt, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(np.vstack([bar, np.hstack([top_p[:, :, ::-1], wr_p[:, :, ::-1]])]))
        fi += 1
        if fi >= n_max or (a.policy == "replay" and fi >= len(rows)):
            stop = "max_s" if a.policy != "replay" else "replay_end"
            break
        moving = float(np.degrees(np.abs(q_c - q)).max())
        idle = idle + 1 if (moving < 0.3 and low > top_z + 0.02) else 0
        if idle >= int(a.idle_s * fps) and fi > 30:
            stop = "idle"
            break
        R, p, rot, fN = sc.advance(q, q_c, n_sub)
        q = q_c
        tm["sim"] += time.time() - t3
        if fi % 100 == 0:
            print(f"  프레임 {fi} ({fi / fps:.0f}초): 시뮬 {tm['sim']:.0f} · 그림 {tm['render']:.0f} · 정책 {tm['policy']:.0f} 초, "
                  f"칼질 {len(sc.sim.cut_frames) - sc.cut0}", flush=True)
    vw.release()
    if conn is not None:
        conn.send({"cmd": "bye"})
        conn.close()
    res = sc.judge(n_plan)
    fmag = np.linalg.norm(np.array(log["force"]), axis=1)
    result = {"ep": ep.name, "stage": a.stage, "task": task, "policy": a.policy, "frames": fi, "sec": round(fi / fps, 1), "stop": stop,
              **res, "prep": prep, "data_thick_mm": meta.get("thick_real_mm"), "knife_force_max_N": round(float(fmag.max()), 2) if len(fmag) else None,
              "joint_clipped_frames": int(sum(log["clipped"])), "infer_ms_median": round(float(np.median(log["infer_ms"])), 1),
              "warp": sc.sim.summary(), "time_s": {k: round(v, 1) for k, v in tm.items()} | {"wall": round(time.time() - T0, 1)}}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    np.savez_compressed(out / "traj.npz", **{k: np.array(v) for k, v in log.items()})
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vid_tmp), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(out / "video.mp4")], check=True)
        vid_tmp.unlink()
    except Exception as e:  # noqa: BLE001
        print("ffmpeg 실패 — video_raw.mp4 그대로:", e)
    print(json.dumps({k: result[k] for k in ("ep", "stage", "policy", "sec", "stop", "cuts_through", "plan_cuts", "piece_width_mm", "success",
                                            "time_s")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
