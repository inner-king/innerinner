"""시험 환경 넓히기(12-05) 집계·점검 공통 — 판 기록 읽기, 계획 없는 썰기 판정(cut_only.py 와 같은 규칙), 칼 방향 튐 셈."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]  # 저장소 뿌리(scripts/cutting/adhesion_ablation/div_eval/ 에서 넷 위)
EVAL = ROOT / "Data/adh_main/eval"
MIN_N, TOL = 500, 2.0                       # cut_only.py 와 같음
AFFECTED = (1010, 1014, 1017, 1018)         # 12-05 사원수 부호 버그로 칼 방향이 튄 놓임(L084 는 L084q 로 다시 돌림)
REPRO = (1005,)                              # 12-05 저녁: 재현 시험 겸 — A1c s2 만 넘긴 뒤·들기 전 뒤집힌 묶음 틱 1개, 나머지 5 정책은 입력이 고침 전과 같아 같은 결과가 나와야
# 12-05 밤(사용자 결정으로 축소): 칼 안 튄 놓임 16개 중 지름·넓힌 방향이 크게 바뀌는 5개(1009 = 가장 굵은 35.4 mm 를 맨 앞에).
#   처음 설계(놓임 20개를 방향 순으로 하나 건너 10개)는 DIV_SEEDS_V1 — 시험 판·factor_values 옛 표가 이것을 씀
DIV_SEEDS = (1009, 1015, 1002, 1004, 1008)
DIV_SEEDS_V1 = (1009, 1001, 1008, 1005, 1016, 1000, 1015, 1013, 1018, 1010)
MAIN_SEEDS = tuple(range(1000, 1020))       # 본 실험 놓임 20개
ARMS = ("A0", "A1c", "A1")
# 12-05 밤: 시뮬이 판마다 비트까지 같지 않음(같은 장면·정책·seed 다시 돌려도 첫 틱부터 아주 조금 다름) → 튐 놓임이 아닌 8개도 L084q 로 다시 돌려
#   본 실험 L084 와 '다시 재기 일치율'을 잼(이 놓임들은 고침이 칼 들기 전 입력을 바꾸지 않으므로 차이 = 판마다 흔들림)
RETEST = tuple(s for s in DIV_SEEDS_V1 if s not in AFFECTED)   # (축소로 안 씀 — 기준 다시 돌리기를 건너뜀)


def free_slices(free):
    ps = sorted((p for p in free if p["n"] >= MIN_N and p.get("thickness_mm") is not None), key=lambda p: -p["x_mm"])
    out = []
    for p in ps:
        if out and abs(out[-1]["x_mm"] - p["x_mm"]) < 0.5 * min(out[-1]["thickness_mm"], p["thickness_mm"]):
            if p["n"] > out[-1]["n"]:
                out[-1] = dict(p, n=p["n"] + out[-1]["n"])
            else:
                out[-1]["n"] += p["n"]
            continue
        out.append(dict(p))
    return out


def judge_free(oc):
    """계획 없는 썰기(12-04 미리 정한 주 판정): 끝부터 편 4장, 편마다 3 ± 2 mm, 이어져 있음, 칼 쥠, 안 터짐."""
    c = oc.get("cut") or {}
    sl = free_slices(c.get("pieces_free") or [])[:4]
    ok = len(sl) == 4 and all(abs(p["thickness_mm"] - 3.0) <= TOL for p in sl)
    if ok:
        for a, b in zip(sl, sl[1:]):
            if a["x_mm"] - b["x_mm"] > 0.5 * (a["thickness_mm"] + b["thickness_mm"]) + 1.5:
                ok = False
    ok = ok and bool(oc.get("held")) and not c.get("sim_blown")
    return ok, sl


def rot6_yaw(v):
    a = np.asarray(v[3:6], float)
    a = a / np.linalg.norm(a)
    return math.degrees(math.atan2(a[1], a[0]))


def place_yaw(seed, yaw_deg=15.0, shift=0.01):
    r = np.random.default_rng(seed)
    sh = r.uniform(-shift, shift, 2)
    return float(r.uniform(-yaw_deg, yaw_deg)), (1e3 * sh).tolist()


def episode(folder, seed):
    """판 하나 → dict(없으면 None). folder = EVAL/<모델>/<수준>."""
    f = folder / f"ep_{seed:05d}.json"
    if not f.exists() or not (folder / f"ep_{seed:05d}.done").exists():
        return None
    info = json.loads(f.read_text())
    oc = info["outcome"]
    c = oc.get("cut") or {}
    ok, sl = judge_free(oc)
    r = dict(cut_free=bool(ok), cut_rule=bool(oc.get("success_cut")), clean=bool(oc.get("success_clean")),
             success=bool(oc.get("success")), free_clean=bool(ok) and bool(oc.get("success_clean")),
             cuts_begun=int(c.get("cuts_begun") or 0), th4=[round(p["thickness_mm"], 2) for p in sl], blown=bool(c.get("sim_blown")),
             reason=c.get("reason"), attached_end=(oc.get("after") or {}).get("attached_end"), wall_s=oc.get("wall_s"))
    lk = (info.get("look") or {}).get("cam") or {}
    r["cam_dpos_mm"] = [round(1e3 * v, 1) for v in lk.get("front_dpos", [0, 0, 0])]
    r["cam_dlook_mm"] = [round(1e3 * v, 1) for v in lk.get("front_dlook", [0, 0, 0])]
    pl = info.get("place") or {}
    r["place_yaw"] = pl.get("yaw_deg")
    r["shift_mm"] = pl.get("shift_mm")
    fv = info.get("food_variation") or {}
    fvv = fv.get("values") or fv  # food_variation.sample 꼴: 뽑은 값은 "values" 안(12-05 처음 판은 fv["D"] 를 읽어 늘 None 이던 것 고침)
    r["D_mm"] = round(1e3 * fvv["D"], 2) if fvv.get("D") else None
    r["wet"] = (oc.get("level") or {}).get("wet")
    r["glue"] = (oc.get("level") or {}).get("glue")
    rh = info.get("rearm_height_m")  # 12-05 밤: 다시 칼질 받는 문턱(윗면 위) — 굵은 오이 조건만 --rearm_ref_D 로 낮춤, 없으면 기본 10 mm
    r["rearm_mm"] = round(1e3 * rh, 2) if rh is not None else None
    # 칼 방향 튐(넘기기 전, 한 틱 5° 넘게) · 부호 고침 횟수
    z = folder / f"ep_{seed:05d}.npz"
    if z.exists():
        d = np.load(z)
        h = int(d["handoff_tick"]) if int(d["handoff_tick"]) > 0 else len(d["act"])
        ya = np.array([rot6_yaw(a) for a in d["act"][:h]])
        r["yaw_jumps"] = int((np.abs(np.diff(ya)) > 5.0).sum()) if len(ya) > 1 else 0
        r["qneg_ticks"] = int((d["state"][:h, 12] < 0).sum())
    st = folder / "server_ticks.jsonl"
    if st.exists():
        n = 0
        for ln in open(st):
            if f'"seed": {seed},' in ln and '"qfix": 1' in ln:
                n += 1
        r["qfix_calls"] = n
    return r
