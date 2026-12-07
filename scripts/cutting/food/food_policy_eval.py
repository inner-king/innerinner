"""정책 닫힌 고리 평가 — food_robot_episodes.py --task_kind policy 가 부른다 (2026-11-28, 칼 접착 학습 효과 실험).

설명: docs/FOOD_CUTTING_PROGRESS_ko.md 7절, 실험 스크립트 scripts/cutting/adhesion_ablation/(우리 기록: docs/plan_2026-11-28_adhesion_ablation.md, reports/87_adhesion_ablation/).

무엇
- 정책 서버(scripts/cutting/adhesion_ablation/policy_server.py, lerobot 환경 — 팀원 policy_server.py 와 같은 통신: multiprocessing.connection,
  127.0.0.1, authkey b"tofu", 배열은 (dtype, shape, bytes))가 0.1 초(틱)마다 앞·손목 사진(224×224)과 손 상태를 받아
  다음 틱 손 자세(로봇 받침 틀: 자리 3 + 회전 두 열 6 = 9 칸, 학습 데이터 행동과 같은 꼴)를 돌려준다.
- 에피소드 준비(식재료·솔버·칼 쥐기·손 상자·화면)는 food_robot_episodes.py 의 전문가 판과 같다. 다른 것은 칼 경로(PlanFollower)
  대신 정책 명령으로 칼을 움직인다는 것 하나다. 틱 안 12 물리 단계는 앞 틱 명령 → 이번 명령을 곧게 잇는다(팀원 --mode policy 와 같음).
- 전문가 경로의 '단계 이름'(cut·dwell·withdraw·top·move·approach)에 걸려 있던 규칙은 칼 움직임으로 다시 정한다(PhaseTracker):
  ① 칼 마찰: 칼질(cut) 중 원래 값, 그 밖 --knife_friction_post(K010 = 0.1) — 전문가와 같은 규칙
  ② 솔버 고침(warp_fixes.update): 칼 옆 감쇠 시작(cut)·칼질 끝 감쇠(cut 바닥·dwell)·들 때 바깥 조각 빼기(withdraw)
  ③ 칼질 시작: 팀원 결합기 자동 규칙(날 끝이 내려오며 재료 윗면 3 mm 안 → 시작, 윗면 10 mm 위로 올라가야 다음 칼질)
  ④ 손 상자(안 보이는 손): 처음 150 ms 뒤 계획 첫 칼질 − 9 mm 에서 잡고(전문가와 같은 때·자리), 칼질 k(≥1)가 시작될 때
     실제 칼 자리 − 9 mm 로 다시 잡음(전문가는 계획 자리 − 9 mm — 칼이 계획대로 가면 같음)
  ⑤ 힘 한계(ElRobot 18.6 N): 칼질 중 내려가는 손 높이 변화에 ForceGate 몫을 곱함(팔이 그 힘 이상 못 누름). 전문가의 '멈춤 → 그 칼질 포기'는
     정책 몫이라 강제하지 않고 기록만(stall).
- 강체로 넘기기(MPM 계산 끝 → PhysX 조각, 칼에 붙은 편은 미끄러지는 접착 이음): 계획한 칼질 수만큼 칼질이 시작됐고 칼 날 끝이
  재료 윗면 + 10 mm 위에 --handoff_wait_s(1.1 s = 전문가의 top 0.6 + rest 0.5) 있었거나, 윗면 + --handoff_rise(30 mm) 위로 올라가면
  (떼기 동작을 시작하면). --policy_cut_s 가 지나면 칼이 재료 위에 있을 때 넘기고, 재료 안이면 넘기지 않고 끝낸다.
  11-29: --handoff_rise_any > 0 이면 칼질이 1번이라도 시작된 뒤 날 끝이 윗면 + 그 값 위로 크게 오르면 칼질 수와 상관없이 넘김
  (계획보다 적게 썰고 떼러 가는 정책이 입자인 채 옮겨 다니며 다른 물리를 받던 빈틈, reports/87 5-6절).
  넘긴 뒤 --policy_after_s 동안 정책이 계속 움직인다(떼기 국면, PhysX 만이라 빠름).
- 채점(outcome): 썰기(계획 편 4장마다 떨어짐·칸별 두께 ±2 mm — 전문가와 같은 slice_report, 계획 없이 조각마다 두께도),
  넘길 때 칼에 붙은 편, 끝에 칼에 남은 편·붙었던 편이 떨어진 곳(도마/탁자), 도마 치기 횟수, 칼 쥠, 솔버 터짐.
  success = success_cut(편 4장 떨어짐·두께 통과·칼 쥠·안 터짐) and success_clean(끝에 칼에 붙은 편 0, 붙었던 편 모두 도마 위).
- 기록: <out>/ep_<seed>.npz(틱마다 사진·상태·실제 명령 cmd·정책 출력 act·단계), ep_<seed>.json(outcome), ep_<seed>_phys/(MPM 프레임,
  --policy_save_phys 1 일 때), ep_<seed>.done(다 끝난 표시 — --skip_done 이 건너뜀).

시험: 정책 대신 전문가 행동을 그대로 돌려주는 서버(policy_server.py --mode replay)로 돌리면 전문가 판과 비슷한 결과가 나와야 한다
(틱 사이 곧은 잇기·단계 규칙 차이만큼 다름) — 평가 도구 자체 확인.
"""
import dataclasses
import json
import math
import time
from collections import deque
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------------------------- 통신

def pack(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def unpack(t):
    return np.frombuffer(t[2], dtype=t[0]).reshape(t[1]).copy()


class PolicyClient:
    """정책 서버와 주고받기(팀원 프로토콜 + 우리 서버만 아는 'info'·reset 의 seed)."""

    def __init__(self, port, authkey=b"tofu", retries=60):
        last = None
        for _ in range(retries):  # 서버가 체크포인트를 읽는 동안 기다림
            try:
                self.conn = Client(("127.0.0.1", int(port)), authkey=authkey)
                break
            except (ConnectionRefusedError, OSError) as e:  # noqa: PERF203
                last = e
                time.sleep(5)
        else:
            raise SystemExit(f"정책 서버(127.0.0.1:{port})에 못 붙음: {last}")
        self.n_act, self.t_act = 0, 0.0

    def info(self):
        self.conn.send({"cmd": "info"})
        r = self.conn.recv()
        return r if isinstance(r, dict) else {"reply": str(r)}

    def reset(self, seed=None):
        self.conn.send({"cmd": "reset", "seed": None if seed is None else int(seed)})
        return self.conn.recv()

    def act(self, state, front, wrist):
        t0 = time.perf_counter()
        self.conn.send({"cmd": "act", "state": pack(np.asarray(state, np.float32)), "env_state": pack(np.zeros(7, np.float32)),
                        "front": pack(np.asarray(front, np.uint8)), "wrist": pack(np.asarray(wrist, np.uint8)), "cuts_done": 0})
        a = self.conn.recv()
        self.t_act += time.perf_counter() - t0
        self.n_act += 1
        return np.frombuffer(a[2], dtype=a[0]).reshape(-1).astype(np.float64)

    def close(self):
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------------------------- 단계 이름 다시 붙이기

class PhaseTracker:
    """정책이 움직인 칼(명령 자세, 우리 좌표 q = 날 끝 가운데 x·y·z·회전, z 0 = 도마 면)로 전문가 경로의 단계 이름을 붙인다.

    전문가 경로(og_veg_cut.make_plan): approach → cut(재료 윗면 + 3.5 mm → 도마 + 0.5 mm) → dwell(50 ms) → withdraw(위로) → top → move → …
    - 칼질 시작은 결합기가 알려 줌(begin): cut<k>.
    - cut 중 가장 낮은 높이보다 rise 넘게 올라가면 withdraw<k>, 도마 + z_floor 아래로 내려가면 dwell<k>(바닥 머무름).
    - withdraw 중 재료 윗면 위에서 오르기를 멈추면 top<k>. withdraw 인데 재료 안에서 다시 내려가면 cut<k>(같은 칼질을 다시 누름).
    - 위에 있을 때: 내려가면 approach<k+1>, 옆으로 가면 move<k+1>.
    창(win 물리 단계, 120 Hz 에서 6 = 50 ms)의 높이·수평 변화로 판단한다."""

    def __init__(self, z_top, z_floor=0.0008, rise=0.0015, win=6, still_dz=0.0005, still_dxy=0.0008):
        self.z_top, self.z_floor, self.rise = float(z_top), float(z_floor), float(rise)
        self.still_dz, self.still_dxy = float(still_dz), float(still_dxy)
        self.k = -1
        self.phase = "settle"
        self.z_min = math.inf
        self.hist = deque(maxlen=int(win))
        self.n = 0
        self.changes = []  # (물리 단계, 새 단계 이름)

    def _set(self, ph):
        if ph != self.phase:
            self.phase = ph
            self.changes.append((self.n, ph))

    def begin(self, q):
        self.n += 1
        self.k += 1
        self._set(f"cut{self.k}")
        self.z_min = float(q[2])
        self.hist.clear()
        self.hist.append(np.asarray(q[:3], float))

    def update(self, q):
        self.n += 1
        p = np.asarray(q[:3], float)
        self.hist.append(p)
        ph, z = self.phase, float(p[2])
        if ph.startswith(("cut", "dwell")):
            self.z_min = min(self.z_min, z)
            if z > self.z_min + self.rise:
                self._set(f"withdraw{self.k}")
            elif ph.startswith("cut") and z <= self.z_floor:
                self._set(f"dwell{self.k}")
            return
        if len(self.hist) < self.hist.maxlen:
            return
        dz = float(self.hist[-1][2] - self.hist[0][2])
        dxy = float(np.linalg.norm(self.hist[-1][:2] - self.hist[0][:2]))
        if ph.startswith("withdraw"):
            if z < self.z_top and dz < -self.still_dz:
                self._set(f"cut{self.k}")
                self.z_min = z
            elif dz < self.still_dz and z > self.z_top:
                self._set(f"top{self.k}")
            return
        nxt = self.k + 1
        if dz < -self.still_dz:
            self._set(f"approach{nxt}")
        elif dxy > self.still_dxy:
            self._set(f"move{nxt}")
        elif ph.startswith(("approach", "move")):
            self._set(f"top{self.k}" if self.k >= 0 else "settle")


def q_our(K_world, Wm_inv):
    """월드 칼 자세(4×4, 칼 틀 = 솔버 칼 틀) → 우리 좌표 q(날 끝 가운데 x·y·z, 회전). og_veg_cut.knife_pose_our 의 거꾸로(yaw − π/2)."""
    Ko = Wm_inv @ np.asarray(K_world, float)
    return np.array([Ko[0, 3], Ko[1, 3], Ko[2, 3], math.atan2(Ko[1, 0], Ko[0, 0]) + 0.5 * math.pi])


def edge_low_z(K_world, geo, n=21):
    """칼 날 끝(칼 틀 z = edge_height(u))에서 가장 낮은 점의 월드 높이 [m]."""
    u = np.linspace(-float(geo.half_length), float(geo.half_length), n)
    try:
        zz = np.asarray(geo.edge_height(u), float)
    except Exception:  # noqa: BLE001
        zz = np.zeros_like(u)
    P = np.stack([u, np.zeros_like(u), zz, np.ones_like(u)], axis=1) @ np.asarray(K_world, float).T
    return float(P[:, 2].min())


def count_taps(edge_z, board_top, hi=0.012, lo=0.002):
    """날 끝이 도마 면 + hi 위에 있다가 + lo 아래로 내려온 횟수(도마 치기)."""
    n, armed = 0, False
    for z in edge_z:
        if z > board_top + hi:
            armed = True
        elif armed and z < board_top + lo:
            n += 1
            armed = False
    return n


def pieces_free(x_rest, labels, spacing, target_mm, col_thickness, tol_mm=2.0, min_n=30):
    """계획 없이: 몸통(가장 큰 라벨)이 아닌 조각마다 입자 수·처음 자리 x 가운데·칸별 두께. +x 끝(썰기 시작 쪽)부터."""
    x = np.asarray(x_rest, float)
    lab = np.asarray(labels)
    cnt = np.bincount(lab)
    body = int(cnt.argmax())
    out = []
    for lk in np.flatnonzero(cnt):
        if lk == body or cnt[lk] < min_n:
            continue
        m = lab == lk
        th = col_thickness(x[m], spacing)
        out.append({"label": int(lk), "n": int(cnt[lk]), "x_mm": round(1e3 * float(np.median(x[m, 0])), 2),
                    "thickness_mm": round(1e3 * th, 2) if th is not None else None,
                    "thick_ok": bool(th is not None and target_mm is not None and abs(1e3 * th - target_mm) <= tol_mm)})
    out.sort(key=lambda r: -r["x_mm"])
    small = int(sum(int(c) for i, c in enumerate(cnt) if i != body and 0 < c < min_n))
    return out, small


# ---------------------------------------------------------------------------------------------- 한 에피소드

def run_policy_episode(c):
    """닫힌 고리 에피소드 하나. c = food_robot_episodes.py 가 넘기는 이름 묶음(types.SimpleNamespace). 돌려줌: dict(outcome, K_in_E)."""
    a, run, sim, g, seed = c.a, c.run, c.sim, c.g, int(c.seed)
    T, P, FH, og = c.T, c.P, c.FH, c.og
    arm, robot, knife, geo = c.arm, c.robot, c.knife, c.knife_geo
    args_f = g["args"]
    dt = float(run.dt)
    every = int(run.every)
    hz_pol = 1.0 / (every * dt)
    ZT = float(g["ZT"])
    # 12-05 밤: --rearm_ref_D(굵은 오이 조건)면 '넘기기' 문턱(윗면 + handoff_clear·handoff_rise·handoff_rise_any)도 기준 오이(D_REF) 윗면 높이로 잰다.
    #   까닭: 정책은 30 mm 오이로 배운 높이(날 도마 위 약 44 mm)까지만 칼을 들어, 35.4 mm 오이에서 '윗면 + 10 mm = 45.4 mm' 를 1.1 초 넘지 못해
    #   칼질 4번 뒤에도 25 초 시간 끝까지 약 14 초 더 기다림(A0 s1 놓임 1009) → 그동안 칼에 붙은 편이 미끄러져 떨어질 수 있어 '칼 깨끗' 판정이 흐려짐.
    #   '재료 밖에 있나'(clear_of_food, 윗면 + 1 mm)는 실제 윗면 그대로.
    ZT_h = ZT
    if getattr(a, "rearm_ref_D", None) is not None and g.get("FOOD_VAR"):
        ZT_h = ZT - max(0.0, float(g["FOOD_VAR"]["values"]["D"]) - float(a.rearm_ref_D))
    plan_cuts = list(g.get("plan_cuts") or [])
    n_plan = len(plan_cuts)
    plan_mm = g["gmeta"].get("plan_mm")
    target_mm = float(plan_mm[0]) if plan_mm else None
    spacing = float(c.spacing)
    off = np.asarray(c.off, float)
    kf_cut = float(sim.material.knife_friction)
    kf_post = args_f.knife_friction_post
    Wm_inv = np.linalg.inv(np.asarray(c.Wm, float))
    K_in_E = np.asarray(c.K_in_E, float)
    gate, fixes, coupling, coupler = c.gate, c.fixes, c.coupling, c.coupler
    hold_follow = args_f.hold_follow
    t_grip_ms = float(c.settle_end) * float(g["step_dt"]) * 1e3
    board_top = float(c.TABLE_H + c.BOARD_T)
    out, pd = Path(c.out), Path(c.out) / f"ep_{seed:05d}_phys"
    pd.mkdir(parents=True, exist_ok=True)
    frame_every = max(1, int(round(0.04 / dt)))
    t_ep = c.t_ep

    client = c.client
    reply = client.reset(seed)
    tracker = PhaseTracker(ZT)
    run.auto = False
    run.phase = "settle"
    E_prev = np.array(run.cmd, float)
    ticks_cut_max = int(round(a.policy_cut_s * hz_pol))
    ticks_after_max = int(round(a.policy_after_s * hz_pol))
    cuts, hold_log, acts, tick_phase, attached_hist, edge_z = {}, [], [], [], [], []
    edge_z_after = []
    frames, adh = c.frames, c.adh
    frames.setdefault("phase", [])
    fz = fy = 0.0
    k_phys, t_ms, tick = 0, 0.0, 0
    gripped, converted = False, False
    above_t = 0.0
    handoff = {"done": False}
    cut_out = None
    objs, recs, glued, mon = [], [], [], None
    t_cut_wall0 = time.time()
    cap0 = (run.t_cap, run.n_cap)

    def q_act_now():
        Kc = coupling.prev
        return (np.array([*(np.asarray(Kc.origin) - off), Kc.yaw + 0.5 * math.pi]) if Kc is not None else None), Kc

    def cut_outcome(reason):
        """MPM 국면 끝(넘기기 바로 전 또는 끝냄)의 썰기 결과."""
        x_rest = np.asarray(sim.x0 - off, float)
        lab = sim.pieces()
        marks = [m_["x_mm"] / 1e3 for m_ in g["gmeta"]["marks"]][:n_plan]
        sl = c.slice_report(x_rest, lab, marks, spacing, plan_mm)
        free, small = pieces_free(x_rest, lab, spacing, target_mm, c.col_thickness)
        _cv, _co = sim.cut_v.numpy(), sim.cut_o.numpy()
        body = lab == np.bincount(lab).argmax()
        rows = run.rows
        cl = []
        for k_ in sorted(cuts):
            cc = cuts[k_]
            cl.append({"k": k_, "t0_s": round(cc["t0_ms"] * 1e-3, 3), "x_mm": round(1e3 * cc["x"], 2),
                       "z_min_cmd_mm": round(1e3 * cc["z_min"], 2),
                       "z_min_act_mm": round(1e3 * cc["z_min_act"], 2) if math.isfinite(cc["z_min_act"]) else None,
                       "fz_max_N": round(cc["fz_max"], 3), "slow_s": round(cc["slow"] * dt, 3), "stall": bool(cc.get("stall")),
                       "why": cc.get("why")})
        return {"reason": reason, "cuts_planned": n_plan, "cuts_begun": int(sim.n_cuts), "per_cut": cl,
                "slices": sl, "slices_separated": int(sum(r_["separated"] for r_ in sl)), "thickness_ok": int(sum(bool(r_["thick_ok"]) for r_ in sl)),
                "pieces_free": free, "small_fragment_particles": small, "pieces": int(len(set(lab.tolist()))),
                "stalls": int(sum(bool(cc.get("stall")) for cc in cuts.values())),
                "max_force_n": round(float(max((math.sqrt(r_.get("fx", 0) ** 2 + r_.get("fy", 0) ** 2 + r_.get("fz", 0) ** 2) for r_ in rows),
                                               default=0.0)), 3),
                "food_slide_mm": np.round(1e3 * np.median(sim.positions()[body] - np.asarray(sim.x0, float)[body], axis=0), 2).tolist(),
                "cut_planes": [{"x_mm": round(1e3 * float(_co[i][0] - off[0]), 3),
                                "tilt_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, float(_cv[i][2]))))), 3),
                                "yaw_dev_deg": round(math.degrees(math.atan2(float(_cv[i][1]), float(_cv[i][0]))), 3)} for i in range(int(sim.n_cuts))],
                "hand_grips": hold_log, "ticks": tick, "t_s": round(t_ms * 1e-3, 3), "sim_blown": bool(coupler.blown),
                "mpm_wall_s": round(time.time() - t_cut_wall0, 1)}

    def do_handoff(reason):
        nonlocal objs, recs, glued, mon
        coupler.stop()
        t_c = time.time()
        objs, recs, small, groups_p = FH.pieces_to_rigid(og, c.env.scene, sim, coupling.world_from_sim(), pd / "pieces", albedo=c.albedo,
                                                         prefix=f"ep{seed}_piece", spacing=spacing)
        unbound = []
        if run.food_view is not None and objs:
            bound = run.food_view.bind_rigid(objs, groups_p, [r_["group"] for r_ in recs])
            if getattr(a, "hide_all_rigid_visuals", 0):  # 12-07 이전 동작(투명 조각 버그 재현용)
                c.FMV.hide_rigid_visuals(og.sim.stage, objs)
            else:  # 12-07 고침: 메쉬 칸이 붙은 강체(+ 나머지 채소 그림이 붙은 강체)만 숨김 → 칸을 못 받은 조각은 볼록 껍질 그림으로 보임
                keep_hidden = {k_ for k_ in bound if k_ >= 0}
                rest_ = getattr(run.food_view, "rest", None)
                if rest_ is not None and rest_.get("body") is not None:
                    keep_hidden |= {k_ for k_, o_ in enumerate(objs) if o_ is rest_["body"]}
                c.FMV.hide_rigid_visuals(og.sim.stage, [objs[k_] for k_ in sorted(keep_hidden)])
                unbound = [recs[k_]["name"] for k_ in range(len(objs)) if k_ not in keep_hidden]
        stuck, glued, mon = c.glue_after_cut(objs, recs, c.wet, args_f)
        handoff.update(done=True, reason=reason, tick=tick, t_s=round(t_ms * 1e-3, 3), convert_s=round(time.time() - t_c, 2),
                       rigid_pieces=len(objs), small_groups_left_out=small, unbound_visible=unbound,
                       hide_all_rigid_visuals=int(getattr(a, "hide_all_rigid_visuals", 0)),
                       stuck=[{k_: v for k_, v in s_.items() if k_ not in ("cells_xz",)} for s_ in stuck],
                       glued=[gl["name"] for gl in glued], break_N=[round(float(gl["break_N"]), 4) for gl in glued])
        print(f"[policy] seed {seed}: 강체로 넘김({reason}, t {t_ms * 1e-3:.2f} s, 칼질 {sim.n_cuts}/{n_plan}) — 조각 {len(objs)}, "
              f"칼에 붙은 편 {len(glued)}, 칸 못 받은 조각(볼록 껍질로 보임) {len(unbound)}", flush=True)

    while True:
        rec = run.capture()
        tick_phase.append(run.phase)
        a9 = client.act(rec["state"], rec["front"], rec["wrist"])
        if len(a9) == 8:  # r21 을 뺀 정책(팀원 --drop-near-constant) — 0 으로 채우고 그람-슈미트
            a9 = np.append(a9, 0.0)
        acts.append(a9[:9].astype(np.float32))
        E_tgt = arm.base @ P.pose9(a9[:9])
        E_tgt = P.limit_step(E_prev, E_tgt, float(a.policy_max_step[0]), float(a.policy_max_step[1]))
        E_exec = E_prev
        for j in range(1, every + 1):
            E_des = T.interpolate(E_prev, E_tgt, j / every)
            if not converted:
                ph = tracker.phase
                slow = False
                if gate is not None and ph.startswith("cut") and E_des[2, 3] < E_exec[2, 3]:
                    r_ = gate.rate()
                    if r_ < 1.0:  # ⑤ 힘 한계: 내려가는 몫만 줄임
                        E_des = E_des.copy()
                        E_des[2, 3] = E_exec[2, 3] + r_ * (E_des[2, 3] - E_exec[2, 3])
                        slow = True
                K_cmd = E_des @ K_in_E
                q = q_our(K_cmd, Wm_inv)
                if kf_post is not None:  # ① 칼 마찰(전문가와 같은 단계 규칙)
                    kf_want = kf_cut if ph.startswith(("cut", "bsaw", "start", "settle")) else kf_post
                    if sim.material.knife_friction != kf_want:
                        sim.material = dataclasses.replace(sim.material, knife_friction=kf_want)
                run.phase = ph
                n0 = int(sim.n_cuts)
                run.step(E_des, T.CLOSE, K_cmd=K_cmd, extra={"pol_tick": tick})
                k_phys += 1
                t_ms += dt * 1e3
                row = run.rows[-1]
                if row.get("advanced"):
                    fz, fy = float(row.get("fz", 0.0)), float(row.get("fy", 0.0))
                if int(sim.n_cuts) > n0:  # ③ 결합기가 칼질을 시작함
                    tracker.begin(q)
                    k_ = tracker.k
                    if gate is not None:  # 시간 = 물리 단계 수(ForceGate step_dt = dt — 11-28 PlanFollower 고침과 같은 단위)
                        gate.start_cut(k_, float(q[2]), int(k_phys))
                    cuts[k_] = dict(t0_ms=t_ms, x=float(q[0]), z_min=float(q[2]), z_min_act=math.inf, fz_max=0.0, slow=0, n=0)
                    if fixes is not None and hold_follow is not None and k_ >= 1:  # ④ 손 상자 따라 물러남
                        fixes.hold_box = g["hand_box"](float(q[0]) - hold_follow)
                        hold_log.append((int(t_ms), f"follow{k_}", fixes.grip()))
                else:
                    tracker.update(q)
                if not gripped and t_ms >= t_grip_ms and fixes is not None:  # ④ 처음 잡기(전문가 settle 끝과 같은 때)
                    if hold_follow is not None and plan_cuts:
                        fixes.hold_box = g["hand_box"](plan_cuts[0] - hold_follow)
                    hold_log.append((int(t_ms), "settle", fixes.grip()))
                    gripped = True
                if gate is not None:
                    gate.push_force(fz)
                ph2 = tracker.phase
                cc = cuts.get(tracker.k)
                q_act, Kc = q_act_now()
                if cc is not None and ph2.startswith(("cut", "dwell")):
                    cc["z_min"] = min(cc["z_min"], float(q[2]))
                    if q_act is not None:
                        cc["z_min_act"] = min(cc["z_min_act"], float(q_act[2]))
                if cc is not None and ph2.startswith("cut"):
                    cc["fz_max"] = max(cc["fz_max"], fz)
                    cc["n"] += 1
                    cc["slow"] += int(slow)
                    if gate is not None and not cc.get("stall"):
                        st_, why = gate.note(float(q[2]), int(k_phys), slow)
                        if st_:
                            cc.update(stall=True, why=why, t_stall_ms=t_ms)
                if fixes is not None:  # ② 솔버 고침
                    fixes.update(int(t_ms), ph2, False, q)
                    if fixes.adhesion is not None:
                        adh.append(fixes.adhesion_read())
                if k_phys % frame_every == 0:
                    frames["x"].append((sim.positions() - off).astype(np.float32))
                    frames["lab"].append(sim.pieces().astype(np.int8))
                    frames["step"].append(int(tick))
                    frames["t"].append(t_ms * 1e-3)
                    frames["q"].append((q_act if q_act is not None else q).astype(np.float64))
                    frames["q_cmd"].append(np.asarray(q, np.float64))
                    frames["pr"].append([float(Kc.pitch), float(Kc.roll)] if Kc is not None else [np.nan, np.nan])
                    frames["phase"].append(ph2)
                edge_z.append(edge_low_z(run.knife_pose(), geo))
            else:
                run.phase = "after"
                run.step(E_des, T.CLOSE, K_cmd=E_des @ K_in_E)
                k_phys += 1
                t_ms += dt * 1e3
                ez = edge_low_z(run.knife_pose(), geo)
                edge_z.append(ez)
                edge_z_after.append(ez)
            E_exec = E_des
        E_prev = E_exec
        tick += 1
        if not converted:
            if coupler.blown:
                cut_out = cut_outcome("sim_blown")
                break
            zq = float(q_our(E_prev @ K_in_E, Wm_inv)[2])
            above = zq > ZT_h + a.handoff_clear
            clear_of_food = zq > ZT + 0.001  # 시간 다 됨: 날 끝 가운데가 재료 윗면보다 위면 넘김(시작 자리는 윗면 + 8.5 mm 라 handoff_clear 10 mm 보다 낮음)
            done_cuts = int(sim.n_cuts) >= n_plan > 0
            above_t = above_t + 1.0 / hz_pol if (done_cuts and above) else 0.0
            rise = done_cuts and zq > ZT_h + a.handoff_rise
            rise_any = a.handoff_rise_any > 0 and int(sim.n_cuts) >= 1 and zq > ZT_h + a.handoff_rise_any
            if (done_cuts and above_t >= a.handoff_wait_s) or rise or rise_any or (tick >= ticks_cut_max and clear_of_food):
                why = "rise" if rise else ("rise_any" if rise_any else ("cuts_done" if done_cuts and above_t >= a.handoff_wait_s else "timeout_above"))
                cut_out = cut_outcome(why)
                do_handoff(why)
                converted = True
                tracker.phase = "after"
            elif tick >= ticks_cut_max:
                cut_out = cut_outcome("timeout_in_food")
                break
        else:
            attached_hist.append(len(mon.attached()) if mon is not None else 0)
            if len(attached_hist) >= ticks_after_max:
                break

    # ---- 끝: 채점
    held = robot.is_grasping(arm.arm, candidate_obj=knife) == run.grasp_true
    drift = max((r_.get("hand_drift_mm", 0.0) for r_ in run.rows), default=0.0)
    still = set(mon.attached()) if mon is not None else set()
    where, finals = [], []
    if objs:
        Pall = c.piece_points(objs, recs, range(len(objs)))
        for i_, P_ in enumerate(Pall):
            c_ = P_.mean(axis=0)
            on_board = bool(abs(c_[0]) < 0.17 and abs(c_[1]) < 0.12 and P_[:, 2].min() < c.ZB + 0.03)
            finals.append({"name": recs[i_]["name"], "centre_xyz": np.round(c_, 4).tolist(), "on_board": on_board})
        gk = {gl["name"]: gl["k"] for gl in glued}
        for gl in glued:
            fin = finals[gk[gl["name"]]]
            where.append("knife" if gl["name"] in still else ("board" if fin["on_board"] else "table"))
    sc = cut_out or {}
    sl = sc.get("slices") or []
    success_cut = bool(held and not sc.get("sim_blown") and len(sl) == n_plan and n_plan > 0
                       and all(r_["separated"] and r_["thick_ok"] for r_ in sl))
    n_glued = len(glued)
    success_clean = bool(handoff["done"] and len(still) == 0 and all(w_ == "board" for w_ in where))
    taps = count_taps(edge_z_after, board_top)
    o = {"seed": seed, "mode": "policy", "level": {"adhesion": args_f.adhesion, "wet": getattr(args_f, "wet", None), "glue": a.glue,
                                                   "glue_model": a.glue_model},
         "cut": cut_out, "handoff": handoff,
         "after": {"ticks": len(attached_hist), "attached_hist": attached_hist, "glued": n_glued, "attached_end": len(still),
                   "where": where, "on_board": int(sum(w_ == "board" for w_ in where)), "taps": taps,
                   "pieces_off_board": int(sum(not f_["on_board"] for f_ in finals)), "pieces_final": finals,
                   "monitor": mon.summary() if mon is not None and hasattr(mon, "summary") else None},
         "held": bool(held), "hand_drift_mm_max": round(float(drift), 3), "success_cut": success_cut, "success_clean": success_clean,
         "success": bool(success_cut and success_clean), "ticks": tick, "t_s": round(t_ms * 1e-3, 3),
         "policy": {"reply_reset": str(reply), "n_act": client.n_act, "act_ms_mean": round(1e3 * client.t_act / max(client.n_act, 1), 1)},
         "capture": {"n": run.n_cap - cap0[1], "s": round(run.t_cap - cap0[0], 1)}, "wall_s": round(time.time() - t_ep, 1)}
    if handoff["done"] and n_glued == 0:  # 붙은 편이 없으면 떼기 할 일이 없음 — 쓸데없이 도마를 쳤는지만 봄
        o["after"]["note"] = "넘길 때 칼에 붙은 편 없음"

    # ---- 저장
    R = run.rec
    task = c.task
    info = {"seed": seed, "mode": "policy", "look": c.look_ep, "task": task, "veg": args_f.veg, "plan_mm": plan_mm, "outcome": o,
            "knife_in_eef": K_in_E.tolist(), "food_argv": c.food_argv, "policy_port": a.policy_port,
            "tracker_changes": tracker.changes[:400]}
    # 12-05 시험 환경 넓히기: 놓임(오이 방향·옮김)·식재료 뽑기·물막을 판 기록에 남김(분석이 seed 로 다시 셈하지 않게)
    try:
        Wm_ = np.asarray(c.Wm, float)
        info["place"] = {"yaw_deg": round(math.degrees(math.atan2(Wm_[1, 0], Wm_[0, 0])), 3),
                         "shift_mm": [round(1e3 * float(v), 3) for v in (np.asarray(c.Woff, float) - np.asarray(c.g["W_OFF"], float))[:2]]}
        info["food_variation"] = c.g.get("FOOD_VAR")
        info["wet"] = c.wet
        info["rearm_height_m"] = round(float(coupling.rearm_height), 5)
        info["handoff_top_m"] = round(float(ZT_h), 5)  # 12-05 밤: 넘기기 문턱을 잰 윗면 높이(굵은 오이 조건만 실제 윗면 food_top_m 보다 낮음)
        info["food_top_m"] = round(float(ZT), 5)  # 12-05: 다시 칼질 받는 문턱(윗면 위, 기본 0.01 — --rearm_ref_D 로 굵은 오이만 낮춤)
    except Exception as e_:  # 기록 덤 — 안 되면 빼고 저장
        print(f"[policy] 놓임 기록 생략: {e_}", flush=True)
    np.savez_compressed(out / f"ep_{seed:05d}.npz", images_front=np.stack([r_["front"] for r_ in R]), images_wrist=np.stack([r_["wrist"] for r_ in R]),
                        state=np.stack([r_["state"] for r_ in R]), cmd=np.stack([r_["cmd"] for r_ in R]), act=np.stack(acts),
                        t=np.array([r_["t"] for r_ in R]), tick_phase=np.array(tick_phase), edge_z=np.array(edge_z, np.float32),
                        attached=np.array(attached_hist, np.int16), handoff_tick=np.int32(handoff.get("tick", -1)))
    (out / f"ep_{seed:05d}.json").write_text(json.dumps(info, indent=1, default=float))
    if a.policy_save_phys and frames["x"]:
        st = np.array(frames["step"], np.int64)
        meta = dict(g["gmeta"])
        meta.update({"solver": "teammate Warp MPM in OmniGibson process (food_policy_eval.py, policy drives the knife)",
                     "particle_size": spacing, "dx": args_f.dx, "veg": args_f.veg, "world_offset": np.asarray(c.Woff, float).tolist()})
        SH = g.get("SH")
        if SH:
            meta.update({"shape": args_f.shape, "food_mesh": SH["source"], "food_xform": SH["xform"], "pre_trims": SH["pre_planes"],
                         "pre_splits": [], "color_in_source_frame": bool(SH.get("stack", False)), "bounds": SH["bounds"]})
            if SH.get("colors"):
                meta.update({"colors": SH["colors"], "category": SH.get("veg", args_f.veg), "layers": SH.get("layers"), "shell": SH.get("shell")})
        x_rest = (sim.x0 - off).astype(np.float32)
        np.savez_compressed(pd / "frames.npz", x=np.array(frames["x"]), lab=np.array(frames["lab"]), step=st, t=np.array(frames["t"]),
                            q=np.array(frames["q"]), q_cmd=np.array(frames["q_cmd"]), pr=np.array(frames["pr"], float),
                            phase=np.array(frames["phase"]), x_rest=x_rest, mat=np.zeros(len(x_rest), np.int8),
                            meta=json.dumps(meta, ensure_ascii=False, default=float))
        np.savez_compressed(pd / "log.npz", adh_og=np.array(adh, float) if adh else np.zeros((0, 2)))
    print(f"[policy] seed {seed}: " + json.dumps({"success": o["success"], "cut": success_cut, "clean": success_clean,
                                                 "slices_sep": sc.get("slices_separated"), "thick_ok": sc.get("thickness_ok"),
                                                 "handoff": handoff.get("reason"), "glued": n_glued, "attached_end": len(still),
                                                 "taps": taps, "ticks": tick, "wall_s": o["wall_s"]}, ensure_ascii=False), flush=True)

    # ---- 치우기(다음 에피소드 준비)
    if glued:
        FH.unglue(og, glued)
    run.post_step = None
    if not converted:
        coupler.stop()
    if run.food_view is not None:
        run.food_view.hide()
        run.food_view = None
    if objs:
        og.sim.batch_remove_objects(objs)
    run.auto = True
    run.rec, run.cmd_steps = None, None
    run.rows = []
    if a.overview and getattr(run, "overview_dir", None) is not None:
        run.overview_every = 0
    if not held or drift > 3.0:  # 칼을 놓쳤거나 손 안에서 밀렸으면 다시 쥠(다음 에피소드의 칼–손 관계를 같게)
        for _ in range(10):
            run.step(arm.eef(), T.OPEN)
        grasp = c.grasp_fn()
        K_in_E = np.asarray(grasp["knife_in_eef"], float)
        run.K_in_E = K_in_E
        print(f"[policy] seed {seed}: 칼 다시 쥠(쥠 {held}, 손 안 밀림 최대 {drift:.1f} mm) → {grasp.get('held')}", flush=True)
    up = run.knife_pose()
    up[2, 3] += 0.08
    T.move_knife(run, K_in_E, up, T.CLOSE, speed=0.10, settle=0.2, phase="lift")
    (out / f"ep_{seed:05d}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return {"outcome": o, "K_in_E": K_in_E}
