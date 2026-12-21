"""[ours] 가상 월드: a cutting board with a block of tofu (MPM, vworld/mpm_tofu.py) in front of the robot,
and a kitchen knife held in the gripper.

Frame: the robot base frame (URDF): z up, +y forward, table at z = 0 (the base's underside).
The knife pose comes from the console (it knows which robot the world follows: the teleop's virtual
robot or the real one) as the gripper link pose; the knife sits in it at a fixed grasp (KNIFE below).
Everything Taichi runs on this module's own thread (one GPU context, kernels launched from one thread).

Stream: /ws_world sends u32 N | f32[N*3] xyz (base frame, m) | u8[N] flags (bit0 = cracked) | pad to 4 bytes |
        u32 V | u32 T | f32[V*3] surface vertices | i8[V*3] normals (×127) | pad to 4 | u32[T*3] triangles, ≈30 Hz.
The surface (tofu_surface) is meshed on its own thread from the newest particles, so it may lag them by a frame.
"""
import queue
import threading
import time

import numpy as np

def tofu_surface(x, spacing, vox=0.0011, sigma=1.1):
    """[ours] the tofu's skin from its particles: particle density on a 1.1 mm grid (trilinear splat), Gaussian blur
    (σ 1.1 voxels), marching cubes at half the bulk density. A cut slot one particle wide stays open where the halves
    have moved apart; where they still touch the skin closes over it (as real cut halves look).
    x: N×3 (m). Returns (V×3 float32 vertices, V×3 int8 normals, T×3 uint32 triangles) or None."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    if len(x) < 8:
        return None
    lo = x.min(0) - 4 * vox
    g = (x - lo) / vox
    shape = tuple((np.ceil(g.max(0)).astype(int) + 5).tolist())
    d = np.zeros(shape, np.float32)
    i0 = np.floor(g).astype(np.int64); f = g - i0
    for dx in (0, 1):
        wx = f[:, 0] if dx else 1 - f[:, 0]
        for dy in (0, 1):
            wy = f[:, 1] if dy else 1 - f[:, 1]
            for dz in (0, 1):
                wz = f[:, 2] if dz else 1 - f[:, 2]
                np.add.at(d, (i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz), wx * wy * wz)
    d = gaussian_filter(d, sigma)
    bulk = (vox / spacing) ** 3                       # particles per voxel inside the block
    try:
        v, t, n, _ = marching_cubes(d, 0.5 * bulk)      # default "descent": the object is the denser side
    except (ValueError, RuntimeError):
        return None
    v = (v * vox + lo).astype(np.float32)
    n = np.clip(n * 127, -127, 127).astype(np.int8)
    return v, n, t[:, ::-1].astype(np.uint32)            # counter-clockwise seen from outside = three.js front faces (checked)


# Knife frame (what the MPM cuts with): origin at the heel on the edge; x = blade normal (thickness),
# y = along the blade (heel → tip), z = edge → spine. The handle runs from the heel back along −y.
# Grasp, in the Gripper_Base_v1_1 link frame (the jaws close along its x, +y points out of the jaws, +z is the
# wrist camera's side): held like a fist holds it. The handle lies across the jaws (along the link's z), clamped
# at the TCP (elrobot.xml site "tcp") just behind the bolster; the blade leaves the camera's side (link +z) and
# its edge faces the fingertips (link +y); the handle's butt points away from the camera. Gripper pointing down →
# blade level, edge down.
TCP = (0.0018, 0.0904, 0.0028)
KNIFE = {
    "handle": {"len": 0.10, "h": 0.022, "t": 0.016, "front": 0.060},  # TCP sits `front` behind the heel, mid-height of the handle
    # (12-11 사용자 「칼도 살짝 더 뒤를 잡아야해」: 0.015 → 0.060, 집게가 손잡이 가운데쯤. 12-08 실제 쥐기는 0.0375 — knife-recon 손목 녹화 맞춤)
    "blade": {"len": 0.17, "h": 0.04, "t": 0.0015},
    "spine_above_tcp": 0.022,                                         # handle top level with the spine
    # (12-11 사용자 「칼을 그리퍼 가장 깊숙히 넣어」: 0.011 → 0.022. 실측 칼 메쉬(knife_real.glb, 손잡이 윗면 z 51.7 mm)를
    #  q8 77.58°·front 0.060 에서 칼 +z(손바닥 쪽)로 쏜 광선: Gripper_Base 까지 11.46 mm → 11.0 mm 넣고 0.46 mm 남김.
    #  상자 칼은 손잡이 윗면이 손바닥에서 1.3 mm. 옆 집게 패드와는 이동 전과 같이 ≤ 0.75 mm 닿음)
    # knife axes in the link frame (columns): x_k = x, y_k = z, z_k = −y
    "grasp_R": [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
}
_h, _b = KNIFE["handle"], KNIFE["blade"]
# heel-on-edge in the link frame: from the TCP, `front` along +z (toward the blade) and (h − spine) along +y (edge side)
KNIFE_ORIGIN = (TCP[0], TCP[1] + _b["h"] - KNIFE["spine_above_tcp"], TCP[2] + _h["front"])
KNIFE["origin"] = KNIFE_ORIGIN
_GRASP_R = __import__("numpy").asarray(KNIFE["grasp_R"])
SCENE = {
    "board": {"size": (0.30, 0.21, 0.012), "centre": (0.098, 0.20), "z": 0.0},      # the real board in the iPhone GS
                                                                       # (k1207_base3 = T_level + 0.143 m up so the counter is z 0:
                                                                       # the robot stands on the counter), top view 2026-12-08    # on the table, under the blade's middle: with the fist
                                                                       # grasp (blade from the camera side) the blade's middle is 0.10 m
                                                                       # past the TCP, and the gripper reaches straight down at ≈ 0.20 m (IK)
    "tofu": {"size": (0.07, 0.05, 0.04), "centre": (0.098, 0.20)},       # x across the slices, y along the blade; centre moves
                                                                       # with 「두부 아무 데나」 (world_place)
}
FRAME_S = 1 / 60
STREAM_HZ = 30
MESH_HZ = 12                                   # tofu surface updates (each ≈ 0.6 MB): more only loaded the page


class VirtualWorld:
    def __init__(self, log=print):
        self.log = log
        self.status = {"running": False, "starting": False, "error": None, "particles": 0, "cracked": 0, "removed": 0,
                       "hz": 0.0, "sim_speed": 0.0, "knife": KNIFE, "knife_origin": KNIFE_ORIGIN, "scene": SCENE,
                       "knife_fresh": False, "material": {}}
        self.lock = threading.Lock()
        self.packet, self.seq = None, 0
        self.cmds = queue.Queue()
        self._knife = None                     # (R 3×3 knife axes in base frame, p 3 heel-on-edge, wall time)
        self._thread = None
        self._stop = threading.Event()
        self._mesh_in, self._mesh_out, self._mesh_seq = None, b"\0" * 8, 0   # newest particles for the mesher / its last
                                                                          # surface (bytes) and its number
        self._mesh_ev = threading.Event()
        self.viewers = 0                       # open /ws_world streams (server.py); none → the simulation pauses

    # ---- from the console (any thread)
    def handle(self, c):
        t = c["type"]
        if t == "world_start":
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self.status.update(starting=True, error=None)
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        elif t == "world_stop":
            self._stop.set()
        elif t == "world_reset":
            self.cmds.put("reset")
        elif t == "world_place":               # tofu at a given centre, or a random one inside the board (margin 1.5 cm)
            b, f = SCENE["board"], SCENE["tofu"]["size"]
            if c.get("centre"):
                cx, cy = map(float, c["centre"])
            else:
                rng = np.random.default_rng()
                hx, hy = b["size"][0] / 2 - f[0] / 2 - 0.015, b["size"][1] / 2 - f[1] / 2 - 0.015
                cx, cy = b["centre"][0] + rng.uniform(-hx, hx), b["centre"][1] + rng.uniform(-hy, hy)
            self.cmds.put(("place", (round(cx, 4), round(cy, 4))))
        elif t == "world_knife":               # gripper link pose in the base frame, row-major 4×4
            M = np.asarray(c["T"], np.float64).reshape(4, 4)
            p = M[:3, 3] + M[:3, :3] @ np.asarray(KNIFE_ORIGIN)
            R = M[:3, :3] @ _GRASP_R
            self._knife = (R, p, time.time())
        else:
            raise RuntimeError(f"알 수 없는 월드 명령 {t}")

    def latest(self):
        with self.lock:
            return self.seq, self.packet

    def _mesher(self, spacing):
        """[ours] surface thread: meshes the newest particles whenever new ones arrive (≈20 ms a mesh on the CPU)"""
        while not self._stop.is_set():
            t0 = time.time()
            if not self._mesh_ev.wait(0.5):
                continue
            self._mesh_ev.clear()
            x = self._mesh_in
            try:
                m = tofu_surface(x, spacing)
            except Exception as e:                   # never stop the world for the skin
                self.log(f"두부 표면 메시 실패: {e}")
                m = None
            if m is None:
                self._mesh_out = b"\0" * 8
                continue
            v, n, t = m
            b = np.array([len(v), len(t)], np.uint32).tobytes() + v.tobytes() + n.tobytes()
            self._mesh_out = b + b"\0" * (-len(b) % 4) + t.tobytes()
            self._mesh_seq += 1
            time.sleep(max(0.0, 1 / MESH_HZ - (time.time() - t0)))

    # ---- world thread
    def _run(self):
        try:
            from vworld.mpm_tofu import TofuMPM
            b = SCENE["board"]
            sim = TofuMPM(centre=SCENE["tofu"]["centre"], floor_z=b.get("z", 0.0) + b["size"][2], tofu=SCENE["tofu"]["size"],
                          blade_len=KNIFE["blade"]["len"], blade_h=KNIFE["blade"]["h"], blade_t=KNIFE["blade"]["t"])
            sim.step_frame(FRAME_S)            # compiles the kernels (≈1 s cached, ≈50 s the very first time)
        except Exception as e:
            self.status.update(running=False, starting=False, error=f"MPM 시작 실패: {e}")
            self.log(f"가상 월드 시작 실패: {e}")
            return
        self.status.update(running=True, starting=False, particles=sim.np, material=sim.material)
        threading.Thread(target=self._mesher, args=(sim._spacing,), daemon=True).start()
        self.log(f"가상 월드 시작: 두부 입자 {sim.np:,}개 (격자 {sim.dx * 1000:.2f} mm)")
        last_pub, n_frames, t_rate = 0.0, 0, time.time()
        sim_s = 0.0
        while not self._stop.is_set():
            if self.viewers <= 0:              # nobody watching: keep the GPU for the page (state is kept, resumes as is)
                self.status.update(hz=0.0, sim_speed=0.0, paused=True)
                time.sleep(0.1)
                t_rate, n_frames, sim_s = time.time(), 0, 0.0
                continue
            self.status["paused"] = False
            t0 = time.time()
            try:
                while True:
                    cmd = self.cmds.get_nowait()
                    if cmd == "reset":
                        sim.reset()
                        self.log("가상 월드: 두부 다시 놓음")
                    elif cmd[0] == "place":
                        sim.place(cmd[1]); SCENE["tofu"]["centre"] = cmd[1]
                        self.log(f"가상 월드: 두부를 ({cmd[1][0] * 100:.1f}, {cmd[1][1] * 100:.1f}) cm에 놓음")
            except queue.Empty:
                pass
            k = self._knife
            self.status["knife_fresh"] = bool(k and t0 - k[2] < 0.5)
            if k:
                sim.set_knife(k[0], k[1], FRAME_S)   # a pose that stopped arriving = the knife holds still
            else:
                sim.knife_off()
            # a full frame of substeps every loop: when the GPU is slower than real time the loop rate drops
            # (each loop still takes the newest knife pose). Capping substeps to the wall clock instead
            # spiralled down (fixed per-frame cost over fewer substeps looked like a dearer substep).
            n = sim.step_frame(FRAME_S)
            sim_s += n * sim.dt
            if t0 - last_pub >= 1 / STREAM_HZ:
                last_pub = t0
                x, fl = sim.particles()
                self._mesh_in = x; self._mesh_ev.set()
                pkt = np.array([len(x)], np.uint32).tobytes() + x.astype(np.float32).tobytes() + fl.tobytes()
                ms = self._mesh_seq                      # a new surface only when there is one (else V 0, T 1: keep the last)
                pkt += b"\0" * (-len(pkt) % 4) + (self._mesh_out if ms != getattr(self, "_mesh_sent", -1)
                                                   else np.array([0, 1], np.uint32).tobytes())
                self._mesh_sent = ms
                with self.lock:
                    self.packet, self.seq = pkt, self.seq + 1
                self.status.update(cracked=int(fl.sum()), removed=sim.np - len(x))
            n_frames += 1
            if t0 - t_rate >= 1.0:
                wall = t0 - t_rate
                self.status.update(hz=round(n_frames / wall, 1), sim_speed=round(sim_s / wall, 2))
                n_frames, t_rate, sim_s = 0, t0, 0.0
            time.sleep(max(0.0, FRAME_S - (time.time() - t0)))
        self.status.update(running=False, hz=0.0, sim_speed=0.0)
        with self.lock:
            self.packet = None
        self.log("가상 월드 정지")
