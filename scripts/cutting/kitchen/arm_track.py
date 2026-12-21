"""ElRobot 팔이 reports/61 칼 궤적을 '그림으로만' 따라가게 관절을 푼다 (12-10, reports/93 — 사용자 추가 요구 "팔은 elrobot").

  python scripts/cutting/kitchen/arm_track.py <mesh 폴더(Data/food_runs/<식재료>/mesh)> --out <npz> [--psi auto|각도]

- 물리는 건드리지 않는다: 칼 자세 = mesh.npz 의 Q(프레임마다 x, y, 날 끝 z, yaw) + mesh.json knife_roll_deg(og_mesh_render.set_frame 과 같은 식).
- 로봇 = 팀원 MuJoCo 모형 third_party/arm_viewer_20261208/elrobot_mujoco/elrobot.xml(관절 7 + 집게), IK = 팀원 arm_gs.ik_link(감쇠 최소제곱, 관절 한계 안).
- 칼 쥐기: 집게 링크(Gripper_Base_v1_1)의 TCP(팀원 vworld/world.py, 링크 좌표 (0.0018, 0.0904, 0.0028))를 우리 칼 손잡이 앞쪽
  (손잡이 앞끝에서 --grip_in m 안, 높이 가운데)에 두고, 칼 축은 팀원 grasp_R 규약(링크 x = 칼 두께, 링크 z = 날 방향, 링크 −y = 위)을 따른다.
  우리 칼 좌표(simfoundry KnifePose: u = 날 방향(끝 +), v = 두께, w = 위) → 팀원 칼 좌표(x = −v, y = u, z = w).
- 로봇 받침 자리 = 한빈 setup.json robot_base(세계 −0.366, −0.190, 0.15, yaw −10.5°), 도마 = board_levelled_by_shape(−0.201, 0.013), 윗면 0.0105.
  우리 장면 좌표 L(도마 윗면 한가운데 = 원점)에서 로봇 자리는 우리 도마를 놓는 돌림 ψ(--place 의 넷째 값)에 따라 바뀐다:
  base_L = R(−ψ)(base_W − board_W), yaw_L = yaw_W − ψ. --psi auto 면 ψ 후보(15° 간격)마다 성긴 프레임으로 IK 를 풀어 가장 잘 맞는 ψ 를 고른다.
- 나오는 것(npz): psi_deg, base_L(4), q(n, 10), err_mm, err_deg, at_limit(n, 7), 보이는 기하(링크 메시 꼭짓점·삼각형·색)와
  프레임마다 기하 자세 geom_T(n, G, 4, 4, L 좌표), 손목 카메라 자세 wrist_T(n, 4, 4, L 좌표, USD 카메라 꼴 −z 를 봄)와 화각.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party/arm_viewer_20261208"
sys.path.insert(0, str(TP / "arm_viewer/synth"))
sys.path.insert(0, str(TP / "arm_viewer"))

ap = argparse.ArgumentParser()
ap.add_argument("mesh")
ap.add_argument("--out", required=True)
ap.add_argument("--psi", default="auto", help="우리 도마 돌림 ψ°(--place 넷째 값). auto = 후보 중 IK 가 가장 잘 맞는 것")
ap.add_argument("--psi_step", type=float, default=15.0)
ap.add_argument("--psi_pref", type=float, default=179.4, help="auto 일 때 잘 맞는 후보(점수 < 1) 중 이 값(한빈 도마 돌림)에 가장 가까운 것을 고름")
ap.add_argument("--shift", default="0,0", help="재료·도마를 L 좌표에서 이만큼 옮긴 것으로 보고 풂(= 로봇을 반대로 옮김) x,y [m]")
ap.add_argument("--robot_base", default="-0.36596134814244685,-0.18957445768112707,0.15,-0.18364014726046474",
                help="한빈 세계 로봇 받침 x,y,z,yaw(rad) — setup.json robot_files.robot_base.content")
ap.add_argument("--board", default="-0.2009997933772593,0.013274714366833355,0.010485558998066781",
                help="한빈 세계 도마 가운데 x,y 와 윗면 z — scene_changes.board_levelled_by_shape.pos·board_top_m")
ap.add_argument("--grip_in", type=float, default=0.003, help="TCP 를 손잡이 앞끝(칼등받이 쪽)에서 이만큼 손잡이 안쪽에 둠 [m]. 기본 0.003 = TCP 가 칼 뒤꿈치 1.5 cm 뒤(팀원 KNIFE handle.front, 실물 쥐는 자리)")
ap.add_argument("--jaw", type=float, default=0.0155, help="집게 턱 관절(rev_motor_08_1 = −값, 08_2 = +값, 범위 0~0.0255) — 0.0155 면 TCP 높이에서 턱 사이 2.0 cm(우리 칼 손잡이 두께). 그림용")
ap.add_argument("--coarse", type=int, default=12, help="ψ 고를 때 쓰는 프레임 간격")
args = ap.parse_args()

import mujoco  # noqa: E402
from arm_gs import ik_link  # noqa: E402
from vworld.world import KNIFE as KN, TCP  # noqa: E402

mdir = Path(args.mesh)
info = json.loads((mdir / "mesh.json").read_text())
Q = np.load(mdir / "mesh.npz")["Q"].astype(float)
k = info["knife"]
HL, HEIGHT = k["length"] / 2, k["height"]
ROLL = math.radians(float(info.get("knife_roll_deg", 0.0)))
BOLSTER, HANDLE_H = 0.012, 0.025                       # simfoundry og_cosim: 칼등받이 길이·손잡이 높이
top = HEIGHT - 0.001
GRIP_K = np.array([-HL - BOLSTER - args.grip_in, 0.0, top - 0.5 * HANDLE_H])   # 우리 칼 좌표(u, v, w)
GRASP_R = np.asarray(KN["grasp_R"], float)
TCP = np.asarray(TCP, float)


def knife_axes(yaw, roll):
    """simfoundry.cutting.knife._axes(pitch 0)"""
    e_u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    e_w = np.array([0.0, 0.0, 1.0])
    e_v = np.cross(e_w, e_u)
    cr, sr = math.cos(roll), math.sin(roll)
    e_v, e_w = cr * e_v + sr * e_w, -sr * e_v + cr * e_w
    return e_u, e_v, e_w


def link_targets_L():
    """프레임마다 집게 링크 목표 자세(L 좌표 4×4)"""
    T = np.zeros((len(Q), 4, 4))
    for f, q in enumerate(Q):
        u, v, w = knife_axes(q[3] - math.pi / 2, ROLL)
        Rk = np.stack([u, v, w], 1)                    # 우리 칼 축(열)
        grip = q[:3] + Rk @ GRIP_K
        R_team = np.stack([-v, u, w], 1)               # 팀원 칼 축(열): x 두께, y 날 방향, z 위
        R_link = R_team @ GRASP_R.T
        T[f] = np.eye(4)
        T[f, :3, :3] = R_link
        T[f, :3, 3] = grip - R_link @ TCP
    return T


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


rb = [float(v) for v in args.robot_base.split(",")]
bd = [float(v) for v in args.board.split(",")]
shift = np.array([float(v) for v in args.shift.split(",")] + [0.0])


def base_L(psi_deg):
    psi = math.radians(psi_deg)
    d = np.array([rb[0] - bd[0], rb[1] - bd[1], rb[2] - bd[2]])
    p = rotz(-psi) @ d - shift
    T = np.eye(4)
    T[:3, :3] = rotz(rb[3] - psi)
    T[:3, 3] = p
    return T


class K:
    pass


kin = K()
kin.m = mujoco.MjModel.from_xml_path(str(TP / "elrobot_mujoco/elrobot.xml"))
kin.d = mujoco.MjData(kin.m)
kin.bid = kin.m.body("Gripper_Base_v1_1").id
lo, hi = kin.m.jnt_range[:7, 0], kin.m.jnt_range[:7, 1]
Q_HOME = np.array([-0.9502216932474775, 0.7179649542845633, -0.4, -0.2994765006342193, 0.025196045989827727, 1.5300522125384322,
                   1.0431123694891276])  # 한빈 q_home0(칼 들고 도마 위)
TL = link_targets_L()


def solve(psi_deg, frames, seed=Q_HOME):
    Tb = base_L(psi_deg)
    Tinv = np.linalg.inv(Tb)
    qs, ep, ea = [], [], []
    q = np.asarray(seed, float)
    for f in frames:
        q, e_m, e_d = ik_link(kin, Tinv @ TL[f], q, iters=200, restarts=4, rng=np.random.default_rng(f))
        qs.append(q.copy()); ep.append(e_m * 1000); ea.append(e_d)
    return np.array(qs), np.array(ep), np.array(ea)


if args.psi == "auto":
    sub = list(range(0, len(Q), args.coarse))
    cand = []
    for psi in np.arange(0.0, 360.0, args.psi_step):
        _, ep, ea = solve(psi, sub)
        score = float(np.percentile(ep, 95) + 2.0 * np.percentile(ea, 95))
        cand.append((score, float(psi), float(ep.max()), float(ea.max())))
        print(f"psi {psi:5.1f}: 위치 오차 최대 {ep.max():7.2f} mm, 각도 최대 {ea.max():6.2f}°, 점수 {score:.2f}", flush=True)
    good = [c for c in cand if c[0] < 1.0]
    pick = min(good, key=lambda c: abs((c[1] - args.psi_pref + 180) % 360 - 180)) if good else min(cand)
    psi = pick[1]
else:
    psi, cand = float(args.psi), []
q7, ep, ea = solve(psi, range(len(Q)))
at_lim = (q7 <= lo + 1e-3) | (q7 >= hi - 1e-3)
qfull = np.zeros((len(Q), kin.m.nq))
qfull[:, :7] = q7
qfull[:, 7] = 2.2028 * args.jaw / 0.0255   # 기어(그림용, 팀원 gear_closed_rad 비례)
qfull[:, 8], qfull[:, 9] = -args.jaw, args.jaw

# 보이는 기하(그림용 group 2 메시)와 프레임마다 자세
m, d = kin.m, kin.d
vis = [g for g in range(m.ngeom) if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
Tb = base_L(psi)
G = len(vis)
geom_T = np.zeros((len(Q), G, 4, 4), np.float32)
cams = json.load(open(TP / "arm_viewer/calibrations/cameras.json"))["wrist"]
T_link_cam = np.asarray(cams["T_link_cam"], float)
T_link_cam[:3, :3] = T_link_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])      # opencv(z 앞, y 아래) → USD 카메라(−z 앞, y 위)
wrist_hfov = math.degrees(2 * math.atan(cams["w"] / 2 / cams["K"][0][0]))
wrist_T = np.zeros((len(Q), 4, 4), np.float32)
link_err_check = []
for f in range(len(Q)):
    d.qpos[:] = qfull[f]
    mujoco.mj_kinematics(m, d)
    for i, g in enumerate(vis):
        T = np.eye(4)
        T[:3, :3] = d.geom_xmat[g].reshape(3, 3)
        T[:3, 3] = d.geom_xpos[g]
        geom_T[f, i] = Tb @ T
    Tl = np.eye(4)
    Tl[:3, :3] = d.xmat[kin.bid].reshape(3, 3)
    Tl[:3, 3] = d.xpos[kin.bid]
    wrist_T[f] = Tb @ Tl @ T_link_cam
geoms = {}
for i, g in enumerate(vis):
    mid = m.geom_dataid[g]
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    geoms[f"g{i}_V"] = m.mesh_vert[va:va + vn].astype(np.float32)
    geoms[f"g{i}_F"] = m.mesh_face[fa:fa + fn].astype(np.int32)
    geoms[f"g{i}_rgba"] = (m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]).astype(np.float32)
names = [m.body(m.geom_bodyid[g]).name for g in vis]
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, psi_deg=psi, base_L=Tb.astype(np.float32), q=qfull.astype(np.float32), err_mm=ep, err_deg=ea,
                    at_limit=at_lim, geom_T=geom_T, wrist_T=wrist_T, wrist_hfov=wrist_hfov, n_geoms=G, **geoms)
summary = dict(mesh=str(mdir), psi_deg=psi, psi_ok=[c[1] for c in cand if c[0] < 1.0], frames=len(Q), base_L=Tb[:3, 3].round(4).tolist(),
               base_yaw_L_deg=round(math.degrees(rb[3]) - psi, 2), shift=args.shift, grip_in=args.grip_in,
               err_mm=dict(max=round(float(ep.max()), 3), p95=round(float(np.percentile(ep, 95)), 3), median=round(float(np.median(ep)), 3),
                           frames_over_1mm=int((ep > 1).sum()), frames_over_5mm=int((ep > 5).sum())),
               err_deg=dict(max=round(float(ea.max()), 3), p95=round(float(np.percentile(ea, 95)), 3), frames_over_1deg=int((ea > 1).sum())),
               at_limit_frames_per_joint=at_lim.sum(0).tolist(), q_range_deg=[[round(math.degrees(a), 1), round(math.degrees(b), 1)]
                                                                               for a, b in zip(q7.min(0), q7.max(0))],
               joint_limits_deg=[[round(math.degrees(a), 1), round(math.degrees(b), 1)] for a, b in zip(lo, hi)],
               psi_candidates=[dict(psi=c[1], score=round(c[0], 2), err_mm_max=round(c[2], 2), err_deg_max=round(c[3], 2)) for c in sorted(cand, key=lambda c: c[1])],
               wrist_hfov_deg=round(wrist_hfov, 2), geoms=names)
out.with_suffix(".json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps({k_: summary[k_] for k_ in ("psi_deg", "base_L", "err_mm", "err_deg", "at_limit_frames_per_joint", "q_range_deg")}, ensure_ascii=False))
