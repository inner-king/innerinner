"""[ours] innerinner 두부 MPM 을 super(RTX 3060)에서 실시간으로 돌려 콘솔 「가상 월드」에 물리 엔진으로 붙인다.

콘솔은 /ws_world(우리 Taichi MPM, vworld/world.py) 대신 이 서버에 붙는다(브라우저 → SSH 터널 localhost:8790 → super:8790).
주고받는 것은 vworld 와 같다:
  받음(text JSON): world_scenario {id} (synth/innercut_scen.py 시나리오) · world_start · world_stop · world_reset · world_place {centre} · world_knife {T: 집게 링크 4×4, 행 우선, 베이스 좌표}
  보냄(binary)   : u32 N | f32[N*3] 입자 xyz(베이스, m) | u8[N] flags(bit0 = 잘린 뒤 다른 조각) | pad 4 | u32 V | u32 T |
                   f32[V*3] 겉면 꼭짓점 | i8[V*3] 법선 | pad 4 | u32[T*3] 삼각형   (vworld/world.py 와 같은 꼴)
  보냄(text JSON): {"type": "status", ...} 0.5 초마다 — 콘솔이 S.vworld 대신 읽음

물리 [innerinner, 그대로]: scripts/cutting/tofu_warp/warp_tofu.py WarpTofu
  = simfoundry/cutting/mpm.py(Warp MLS-MPM, 조각별 격자 장, 에너지 균형 균열) + food/warp_fixes.py(칼 접착·감쇠).
두부 [innerinner]: food/food_variation.py 의 두부 모델(가운데 값 seed 0: 83.8 × 49.8 × 28.2 mm, E 27.0 kPa, G_c 3.2 J/m², ρ 1071).
우리 것: 이 서버, 콘솔 장면(도마 윗면 z 0.012, 두부 가운데 (0.098, 0.20) — vworld/world.py SCENE, k1207 가우시안과 같은 자리),
  칼(vworld KNIFE: 17 × 4 cm, 쥐는 자세), 축척 1(콘솔 베이스 좌표 = 실제 m), 칼 속도 제한, warp_fastlaunch.

속도(super, 12-10 측정): dx 2 mm 입자 117,600 = 실시간의 4%, 3 mm 35,112 = 15%, 4 mm 14,700 = 36~41%.
  GPU 시간 대부분이 _p2g·_xm_p2g(입자 → 격자). 그래서 기본 dx 4 mm. 시뮬이 실시간보다 느리므로 칼은 두부 가까이(윗면 + 3 cm 안)에서
  시뮬 시간 기준 --v_max(기본 0.10 m/s)로 콘솔 칼을 따라간다(그 밖에서는 바로 옮김). 그만큼 화면의 두부가 칼보다 늦는다(status lag_mm).

실행(innerinner 저장소 루트, CUDA GPU):
  python scripts/cutting/gs_synth/mpm/innercut_live.py [--dx 0.004] [--port 8790]
"""
import argparse
import asyncio
import dataclasses
import json
import math
import os
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent                    # scripts/cutting/gs_synth/mpm
MOD = HERE.parent                                         # scripts/cutting/gs_synth (vworld/ · dataset/ · scenarios/)
ROOT = Path(os.environ.get("INNERINNER_ROOT", HERE.parents[3]))   # innerinner 저장소 루트
for p_ in ("scripts/cutting/tofu_warp", "scripts/cutting/tofu_gs", "scripts/cutting/food", "."):
    sys.path.insert(0, str(ROOT / p_))
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MOD))         # warp_fastlaunch · vworld (arm_viewer 12-11 사본)
VARIANTS = str(ROOT / "Data/food/variants")                         # food/food_variation.py 가 만든 두부 변형(.json · .obj · _occ.npz)
SCEN_JSON = str(MOD / "scenarios/tofu_slice4.json")

import warp as wp  # noqa: E402
import warp_fastlaunch  # noqa: E402

warp_fastlaunch.install()
from warp_tofu import FIRM_TOFU, WarpTofu  # noqa: E402
from vworld.world import KNIFE, KNIFE_ORIGIN, SCENE, tofu_surface  # noqa: E402

GRASP_R = np.asarray(KNIFE["grasp_R"], float)
FRAME_S = 1 / 60


def tofu_model(path):
    """food_variation.py 두부 json → (크기 실제 m, inside(q) 상자 좌표, 재료)"""
    shp = json.load(open(path))
    lo, hi = np.array(shp["bounds"][0]), np.array(shp["bounds"][1])
    real = hi - lo
    occ_p = Path(shp["occ"])
    if not occ_p.exists():                       # 생성기가 다른 폴더에 적은 경로: json 옆에서 찾음
        occ_p = Path(path).with_name(occ_p.name)
    oc = np.load(occ_p)
    occ = np.unpackbits(oc["occ"])[:int(np.prod(oc["shape"]))].reshape(tuple(oc["shape"])).astype(bool)
    h = float(oc["h"])

    def inside(q):
        i = np.floor(q / h).astype(np.int64)
        ok = np.all((i >= 0) & (i < np.array(occ.shape)), axis=1)
        r = np.zeros(len(q), bool)
        r[ok] = occ[i[ok, 0], i[ok, 1], i[ok, 2]]
        return r
    v = shp["variation"]["values"]
    mat = dataclasses.replace(FIRM_TOFU, youngs_modulus=float(v["E"]), fracture_energy=float(v["Gc"]), density=float(v["rho"]),
                              relaxed_modulus=0.0, relaxation_time=0.0, tensile_strength=float(v["E"]) / 10.0)
    return real, inside, mat, Path(path).name


def slerp_R(Ra, Rb, max_ang):
    """Ra → Rb 로 최대 max_ang(rad)만큼 돌린 회전"""
    dR = Rb @ Ra.T
    c = np.clip((np.trace(dR) - 1) / 2, -1, 1)
    ang = math.acos(c)
    if ang <= max_ang or ang < 1e-9:
        return Rb
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * math.sin(ang))
    a = max_ang
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K) @ Ra


def rot_frac(Ra, Rb, w):
    """Ra → Rb 회전의 w(0~1) 만큼"""
    dR = Rb @ Ra.T
    ang = math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
    return slerp_R(Ra, Rb, ang * w + 1e-12)


def scenario_path(sc, board_z, size):
    """[ours] 시나리오 칼질을 1/60 s 프레임 [(R, 칼 원점(날 뒤꿈치), 단계 이름)] 로. 칼질마다 synth/innercut_scen.py 검증과 같은 움직임:
    윗면 3 cm 위 → 0.06 m/s 로 1 cm 위까지 → 0.03 m/s 로 내리며 칼날 방향 ±1.5 cm 톱질(0.8 Hz) → 도마 위 1.5 mm 에서 0.3 s → 0.05 m/s 로 들기.
    칼질 사이는 윗면 3 cm 위에서 0.5 s 동안 돌려 옮김(두부에 안 닿음). 칼날 수평 · 날 아래 · 칼날 가운데가 두부 가운데 위."""
    top = board_z + size[2]
    psi = math.radians(sc["yaw_deg"])
    u, v, z = np.array([math.cos(psi), math.sin(psi), 0.0]), np.array([-math.sin(psi), math.cos(psi), 0.0]), np.array([0.0, 0.0, 1.0])
    c = np.array([*sc["centre"], 0.0])
    Lb = KNIFE["blade"]["len"]
    out, n = [], len(sc["cuts"])
    for ci, cut in enumerate(sc["cuts"]):
        d = v if cut["along"] == "y" else u
        cc = c + (u if cut["along"] == "y" else v) * float(cut.get("offset_m", 0.0))   # 칼질 선: 가운데에서 칼날 법선 쪽으로
        R = np.c_[np.cross(d, z), d, z]
        heel = lambda zz, saw, d=d, cc=cc: cc + d * (saw - 0.5 * Lb) + z * zz   # noqa: E731
        tag = f"칼질 {ci + 1}/{n} · {cut['name']}"
        h = top + 0.03
        if out:                                                    # 앞 칼질 끝 자세에서 돌려 옮기기
            R0, p0, _ = out[-1]
            for k in range(1, 31):
                w = k / 30
                out.append((rot_frac(R0, R, w), p0 + (heel(h, 0.0) - p0) * w, tag + " · 옮기기"))
        else:
            for _ in range(20):
                out.append((R, heel(h, 0.0), tag + " · 위"))
        while h > top + 0.01:
            out.append((R, heel(h, 0.0), tag + " · 내려가기")); h -= 0.06 * FRAME_S
        t = 0.0
        while h > board_z + 0.0015:
            out.append((R, heel(h, 0.015 * math.sin(2 * math.pi * 0.8 * t)), tag + " · 톱질하며 자르기"))
            h -= 0.03 * FRAME_S; t += FRAME_S
        for _ in range(int(0.3 / FRAME_S)):
            out.append((R, heel(board_z + 0.0015, 0.015 * math.sin(2 * math.pi * 0.8 * t)), tag + " · 도마에 닿음")); t += FRAME_S
        while h < top + 0.03:
            out.append((R, heel(h, 0.0), tag + " · 들기")); h += 0.05 * FRAME_S
    for _ in range(30):
        out.append((out[-1][0], out[-1][1], "끝"))
    return out


class Live:
    def __init__(self, a):
        self.a = a
        self.real, self.inside, self.mat, self.model = tofu_model(a.model)
        self.board_z = SCENE["board"]["z"] + SCENE["board"]["size"][2]
        self.centre = tuple(SCENE["tofu"]["centre"])
        self.yaw = 0.0
        self.scen_file = Path(getattr(a, "scenarios", SCEN_JSON))
        self.scen = None
        self.play, self.play_i = None, 0
        self.kpose, self.kidx, self.play_mode = np.zeros(12, np.float32), -1, "knife"
        self.scene = json.loads(json.dumps(SCENE))
        self.scene["tofu"]["size"] = [round(float(v), 4) for v in self.real]
        self.scene["tofu"]["centre"] = list(self.centre)
        self.lock = threading.Lock()
        self.packet, self.seq = None, 0
        self.target = None                     # (R, p, 받은 시각)
        self.cmds = []
        self.stop = threading.Event()
        self.thread = None
        self.status = {"type": "status", "backend": "innerinner", "running": False, "starting": False, "error": None,
                       "particles": 0, "cracked": 0, "removed": 0, "hz": 0.0, "sim_speed": 0.0, "knife": KNIFE,
                       "knife_origin": KNIFE_ORIGIN, "scene": self.scene, "knife_fresh": False, "pieces": 0,
                       "force_N": 0.0, "lag_mm": 0.0, "dx_mm": a.dx * 1e3, "model": self.model,
                       "material": {"E_kPa": round(self.mat.youngs_modulus / 1e3, 1), "Gc": round(self.mat.fracture_energy, 2),
                                    "rho": round(self.mat.density), "nu": self.mat.poisson_ratio},
                       "gpu": "RTX 3060 (super)", "scenario": None, "play": {"on": False, "i": 0, "n": 0, "phase": "", "mode": ""}, "scenarios": self.scenario_list()}

    # ------------------------------------------------------------------ 시나리오(synth/innercut_scen.py)
    def scenario_list(self):
        try:
            mt = self.scen_file.stat().st_mtime
            if getattr(self, "_scen_mt", None) == mt:
                return self._scen_cache
            d = json.load(open(self.scen_file))
        except Exception:  # noqa: BLE001
            return []
        out = [{k: sc.get(k) for k in ("id", "name", "size_m", "centre", "yaw_deg", "material", "target_pieces", "cuts")} |
                {"check_pieces": (sc.get("check") or {}).get("pieces")} for sc in d["scenarios"]]
        self._scen_mt, self._scen_cache = mt, out
        return out

    def use_scenario(self, sid):
        d = json.load(open(self.scen_file))
        sc = next(x for x in d["scenarios"] if x["id"] == sid)
        self.real, self.inside, self.mat, self.model = tofu_model(str(Path(self.a.variants) / sc["model"]))
        self.centre, self.yaw, self.scen = tuple(sc["centre"]), float(sc["yaw_deg"]), sc
        self.scene["tofu"].update(size=[round(float(v), 4) for v in self.real], centre=list(self.centre), yaw_deg=self.yaw)
        self.status.update(model=self.model, scenario=sid, scenarios=self.scenario_list(),
                           material={"E_kPa": round(self.mat.youngs_modulus / 1e3, 1), "Gc": round(self.mat.fracture_energy, 2),
                                     "rho": round(self.mat.density), "nu": self.mat.poisson_ratio})

    # ------------------------------------------------------------------ 명령
    def command(self, c):
        t = c.get("type")
        if t == "world_play":                   # 시나리오를 처음부터: 두부 새로 놓고 칼질 재생
            sid = c.get("id") or (self.scen or {}).get("id")
            if not sid:
                return
            if self.thread and self.thread.is_alive():
                self.cmds += [("scenario", sid), ("play", None)]
            else:
                self.use_scenario(sid)
                self.cmds.append(("play", None))
                self.command({"type": "world_start"})
        elif t == "world_play_path":            # 콘솔이 IK 로 만든 로봇 궤적: 프레임(1/60 s)마다 집게 링크 4×4(행 우선) — 두부 새로 놓고 재생
            T = np.asarray(c["T"], np.float64).reshape(-1, 4, 4)
            ph = sorted(c.get("phases") or [[0, ""]])
            frames, j = [], 0
            for i, M in enumerate(T):
                while j + 1 < len(ph) and ph[j + 1][0] <= i:
                    j += 1
                frames.append((M[:3, :3] @ GRASP_R, M[:3, 3] + M[:3, :3] @ np.asarray(KNIFE_ORIGIN), ph[j][1]))
            for _ in range(30):
                frames.append((frames[-1][0], frames[-1][1], "끝"))
            if self.thread and self.thread.is_alive():
                self.cmds += [("scenario", c["id"]), ("play", frames)]
            else:
                self.use_scenario(c["id"])
                self.cmds.append(("play", frames))
                self.command({"type": "world_start"})
        elif t == "world_stop_play":
            self.play = None
            self.status["play"] = {"on": False, "i": 0, "n": 0, "phase": "멈춤"}
        elif t == "world_scenario":               # 시나리오의 두부를 그 자리·방향에 놓음(안 돌고 있으면 시작)
            if self.thread and self.thread.is_alive():
                self.cmds.append(("scenario", c["id"]))
            else:
                self.use_scenario(c["id"])
                self.command({"type": "world_start"})
        elif t == "world_start":
            if not (self.thread and self.thread.is_alive()):
                self.stop.clear()
                self.status.update(starting=True, error=None)
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()
        elif t == "world_stop":
            self.stop.set()
        elif t == "world_reset":
            self.cmds.append(("place", self.centre))
        elif t == "world_place":
            b, f = SCENE["board"], self.real
            if c.get("centre"):
                cx, cy = map(float, c["centre"])
            else:
                rng = np.random.default_rng()
                hx, hy = b["size"][0] / 2 - f[0] / 2 - 0.015, b["size"][1] / 2 - f[1] / 2 - 0.015
                cx, cy = b["centre"][0] + rng.uniform(-hx, hx), b["centre"][1] + rng.uniform(-hy, hy)
            self.cmds.append(("place", (round(cx, 4), round(cy, 4))))
        elif t == "world_knife":
            M = np.asarray(c["T"], np.float64).reshape(4, 4)
            self.target = (M[:3, :3] @ GRASP_R, M[:3, 3] + M[:3, :3] @ np.asarray(KNIFE_ORIGIN), time.time())

    # ------------------------------------------------------------------ 물리 스레드
    def build(self, centre):
        self.centre = tuple(centre)
        self.scene["tofu"]["centre"] = list(self.centre)
        b = KNIFE["blade"]
        sim = WarpTofu(self.centre, self.yaw, tuple(self.real), self.board_z, s=1.0, mat=self.mat, dx=self.a.dx, inside=self.inside,
                       blade_len=b["len"], blade_h=b["h"], blade_t=b["t"], wet=3.46, seed=0, device="cuda:0",
                       top_margin=0.05, side_margin=0.03, fast=False, verbose=False)
        sim.settle(0.3)
        return sim

    def run(self):
        try:
            sim = self.build(self.centre)
            self.status.update(running=True, starting=False, particles=int(sim.n))
            threading.Thread(target=self.mesher, args=(sim,), daemon=True).start()
            kR, kp = np.eye(3), np.array([*self.centre, 0.3])
            t_hz, n_hz, sim_t, wall0 = time.time(), 0, 0.0, time.time()
            v_max, w_max = self.a.v_max * FRAME_S, math.radians(self.a.w_max_deg) * FRAME_S
            while not self.stop.is_set():
                while self.cmds:
                    k, arg = self.cmds.pop(0)
                    if k in ("place", "scenario"):
                        self.status.update(starting=True)
                        if k == "scenario":
                            self.use_scenario(arg)
                            arg = self.centre
                        self.play = None
                        sim = self.build(arg)
                        self.mesh_sim = sim
                        self.status.update(starting=False, particles=int(sim.n))
                    elif k == "play" and self.scen:
                        self.play = arg if arg is not None else scenario_path(self.scen, self.board_z, self.real)
                        self.play_mode, self.play_i = ("robot" if arg is not None else "knife"), 0
                        wall0, sim_t = time.time(), 0.0
                tgt = self.target
                if self.play is not None:                  # 시나리오 재생: 칼은 스크립트(콘솔 칼은 무시)
                    if self.play_i < len(self.play):
                        kR, kp, ph = self.play[self.play_i]
                        self.play_i += 1
                        self.status["play"] = {"on": True, "i": self.play_i, "n": len(self.play), "phase": ph, "mode": self.play_mode}
                    else:
                        self.play = None
                        self.status["play"] = {"on": False, "i": 0, "n": 0, "phase": "끝"}
                    tgt = None
                if tgt is not None:
                    R, p, _ = tgt
                    near = min(p[2], kp[2]) < self.board_z + self.real[2] + 0.03 + KNIFE["blade"]["h"] and \
                        np.linalg.norm((p - np.array([*self.centre, 0]))[:2]) < 0.25
                    if near:                      # 두부 가까이: 시뮬 시간 기준 속도 제한
                        d = p - kp
                        n = np.linalg.norm(d)
                        kp = kp + d * min(1.0, v_max / max(n, 1e-9))
                        kR = slerp_R(kR, R, w_max)
                    else:
                        kR, kp = R, p
                    lag = float(np.linalg.norm(p - kp))
                else:
                    lag = 0.0
                f = sim.step(kR, kp, auto_cut=True)
                sim_t += FRAME_S
                n_hz += 1
                ahead = sim_t - (time.time() - wall0)    # 실시간보다 빨리 가지 않음(칼이 멀어 물리를 건너뛸 때)
                if ahead > 0:
                    time.sleep(ahead)
                elif ahead < -0.1:                       # 느릴 때 밀린 시간은 쌓지 않음
                    wall0 = time.time() - sim_t - 0.1
                x = sim.positions_fk()
                pc = sim.pieces()
                with self.lock:
                    self.x, self.pc, self.seq = x, pc, self.seq + 1
                    self.kpose = np.r_[kR.ravel(), kp].astype(np.float32)
                    self.kidx = self.play_i - 1 if self.play is not None else -1
                    self.mesh_sim = sim
                now = time.time()
                if now - t_hz > 0.5:
                    self.status.update(hz=round(n_hz / (now - t_hz), 1), sim_speed=round(n_hz * FRAME_S / (now - t_hz), 3),
                                       pieces=int((np.unique(pc, return_counts=True)[1] >= 200).sum()), cracked=int(sim.sim.n_cuts),
                                       force_N=round(float(np.linalg.norm(f)), 3), lag_mm=round(lag * 1e3, 1),
                                       knife_fresh=bool(tgt is not None and now - tgt[2] < 1.0), sim_knife=np.r_[kR.ravel(), kp].round(5).tolist())
                    self.status["scenarios"] = self.scenario_list()
                    t_hz, n_hz = now, 0
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.status.update(error=f"{type(e).__name__}: {e}")
        finally:
            self.status.update(running=False, starting=False)

    def surface_by_piece(self, x, pc, sp):
        """[ours] 조각마다 따로 겉면(vworld tofu_surface)을 만들어 합침: 붙어 있는 조각 사이에도 자른 틈이 보이게(12-11, 일자 4조각).
        200 입자 아래 부스러기는 뺌."""
        ids, cnt = np.unique(pc, return_counts=True)
        V, N, T, o = [], [], [], 0
        for k in ids[cnt >= 200]:
            m = tofu_surface(x[pc == k], sp, vox=self.a.mesh_vox, sigma=1.0)
            if m is None:
                continue
            V.append(m[0]); N.append(m[1]); T.append(m[2] + o); o += len(m[0])
        if not V:
            return None
        return np.concatenate(V), np.concatenate(N), np.concatenate(T).astype(np.uint32)

    def mesher(self, sim0):
        """겉면(vworld tofu_surface: 입자 밀도 → 마칭 큐브)을 최신 입자로 다시 만들고 보낼 묶음을 만든다"""
        last, t_mesh = -1, 0.0
        sp = self.a.dx / 2                             # 입자 간격(칸당 8 개)
        while not self.stop.is_set():
            with self.lock:
                seq = self.seq
                x, pc = (self.x, self.pc) if seq > 0 else (None, None)
                kpose, kidx = self.kpose.copy(), self.kidx
            if x is None or seq == last:
                time.sleep(0.01)
                continue
            last = seq
            keep = time.time() - t_mesh < 1 / self.a.mesh_hz    # 겉면은 mesh_hz, 그 사이는 「그대로」(V 0, T 1)
            m = None
            if not keep:
                t_mesh = time.time()
                try:
                    m = self.surface_by_piece(x, pc, sp)
                except Exception:  # noqa: BLE001
                    m = None
            if self.a.mesh_only and not keep and m is not None:   # [12-11] Mac↔super 터널이 0.47 MB/s: 겉면이 있으면 입자는 안 보냄
                x, pc = x[:0], pc[:0]
            elif self.a.mesh_only and keep:
                x, pc = x[:0], pc[:0]
            n = len(x)
            fl = (pc > 0).astype(np.uint8)
            head = struct.pack("<I", n) + x.astype(np.float32).tobytes() + fl.tobytes()
            head += b"\0" * ((4 - len(head) % 4) % 4)
            if keep:
                body = struct.pack("<II", 0, 1)
            elif m is None:
                body = struct.pack("<II", 0, 0)
            else:
                V, N_, T = m
                body = struct.pack("<II", len(V), len(T)) + V.astype(np.float32).tobytes() + N_.astype(np.int8).tobytes()
                body += b"\0" * ((4 - (len(head) + len(body)) % 4) % 4)
                body += T.astype(np.uint32).tobytes()
            body += b"KNF2" + kpose.astype(np.float32).tobytes() + struct.pack("<i", kidx)   # 끝 56 바이트: 시뮬 칼 자세(R 행 우선 9 +
            #                                                    원점 3, 베이스 좌표) + 재생 프레임 번호(재생 아니면 −1)
            with self.lock:
                self.packet = (seq, head + body)


async def main_async(a):
    from websockets.asyncio.server import serve
    live = Live(a)
    print(f"[live] 두부 {np.round(live.real * 1e3, 1).tolist()} mm ({live.model}), dx {a.dx * 1e3:.1f} mm, 포트 {a.port}", flush=True)

    async def handler(ws):
        sent = -1
        stream = ws.request.path.startswith("/stream")    # 입자 묶음은 /stream 연결에만, 명령·상태는 어느 연결이나

        async def reader():
            async for msg in ws:
                if isinstance(msg, str):
                    live.command(json.loads(msg))
        rt = asyncio.create_task(reader())
        t_st = 0.0
        try:
            while not rt.done():
                now = time.time()
                if now - t_st > 0.5:
                    await ws.send(json.dumps(live.status, ensure_ascii=False))
                    t_st = now
                with live.lock:
                    pk = live.packet
                if stream and pk and pk[0] != sent and live.status["running"]:
                    sent = pk[0]
                    await ws.send(pk[1])
                await asyncio.sleep(1 / 30)
        except Exception:  # noqa: BLE001
            pass
        finally:
            rt.cancel()
    async with serve(handler, "127.0.0.1", a.port, max_size=None, compression="deflate"):
        await asyncio.Future()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="두부 변형 json (기본: --variants 의 tofu_s0000_*.json)")
    ap.add_argument("--dx", type=float, default=0.004)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--variants", default=VARIANTS)
    ap.add_argument("--mesh_vox", type=float, default=0.0024, help="겉면 복셀(m). 터널이 느려 2.4 mm(입자 간격 × 1.2)")
    ap.add_argument("--mesh_hz", type=float, default=15.0)
    ap.add_argument("--mesh_only", type=int, default=1, help="1: 겉면이 있으면 입자 좌표는 안 보냄(터널 대역 절약)")
    ap.add_argument("--scenarios", default=SCEN_JSON)
    ap.add_argument("--v_max", type=float, default=0.10, help="두부 근처 칼 최대 속도(시뮬 시간, m/s)")
    ap.add_argument("--w_max_deg", type=float, default=90.0, help="두부 근처 칼 최대 회전 속도(시뮬 시간, °/s)")
    a = ap.parse_args()
    if a.model is None:
        a.model = str(sorted(Path(a.variants).glob("tofu_s0000_*.json"))[0])
    asyncio.run(main_async(a))
