"""칼 접착 학습 효과 실험(2026-11-28)의 정책 서버 — food_robot_episodes.py --task_kind policy 가 0.1 초마다 묻는다.

계획: docs/plan_2026-11-28_adhesion_ablation.md. lerobot 환경에서 돈다:
  python scripts/cutting/adhesion_ablation/policy_server.py --ckpt <출력>/checkpoints/last/pretrained_model --port 6000
통신은 팀원 innerinner scripts/cutting/policy/policy_server.py 와 같다(multiprocessing.connection, 127.0.0.1, authkey b"tofu",
배열 (dtype.str, shape, bytes)): {"cmd": "reset"[, "seed"]} → "ok", {"cmd": "act", "state", "front", "wrist", …} → 행동 9 칸.
우리 것만: {"cmd": "info"} → 설정 dict, reset 의 seed 로 확산 잡음(SmolVLA·π0.5 흐름 맞춤 표본)을 에피소드마다 같게.

팀원 서버와 다른 점
- 과제 문장을 --task 로(팀원 서버는 두부 문장이 박혀 있음).
- 12-05 --quat_fix 1(기본): 상태의 손 사원수(끝 4 칸 x·y·z·w)가 x < 0 이고 w < 0.01 이면 부호를 뒤집어(−q, 같은 자세) 넣는다.
  기록기(matrix_to_quat_xyzw, w ≥ 0)는 칼날이 아래를 향한 자세(w ≈ 0)에서 아주 작은 기울기에도 부호를 바꿔 x 칸이 +0.99 ↔ −0.99 로 뒤집히는데,
  A0·A1c 학습 시연에는 뒤집힌 표기가 없어 그 틱에 새 묶음을 예측하면 칼이 18~22° 돌았다(docs/analysis_2026-12-05_yaw_jump_quaternion.md).
  A0·A1c 학습 프레임은 이 규칙으로 하나도 안 바뀐다(A1 은 떼기 부분 593 프레임이 다름). 12-05 이전 평가는 이 고침 없이 돌렸다(--quat_fix 0 과 같음).
  12-05 저녁: 고침은 '칼을 들기 전'에만 쓴다(칼질 1번 뒤 손 z > --lift_z 가 한 번이라도 되면 그 판 끝까지 끔, reset 때 다시 켬).
  학습 시연(A0·A1c·A1 각 99개)에서 들기 전 틱 약 1만 1천 개는 x < 0 이 0 개, A1 의 든 뒤(떼기) 6541 틱은 x < 0 이 2748 개(두 부호 다 배움)라서,
  든 뒤까지 고치면 A1 떼기 입력을 오히려 학습과 다르게 바꿈(reports/87_adhesion_ablation/div_eval/quat_train_check.txt).
- 카메라 이름 바꾸기: SmolVLA 는 학습 때 front→camera1, wrist→camera2 로 바꿔 배움(--rename_map). 체크포인트 입력 이름을 보고 저절로 맞춘다.
- --mode replay: 전문가 에피소드(scripts/cutting/adhesion_ablation/merge_episodes.py 가 만든 ep_<seed>.npz)의 행동(cmd[i+1])을 그대로 돌려줌 — 평가 도구 확인용.
- --mode hold: 지금 손 자세를 그대로 돌려줌(가만히) — 연결 시험·기준선.
- --encoding v2(11-29 pilot2): encoding.py 표현 — 상태에 '지금까지 끝낸 칼질 수'를 붙이고(손 z 로 셈, reset 마다 0), 손 자리를 asinh 로 압축,
  정책이 낸 행동의 손 자리는 다시 mm 로 풀어 돌려줌. 이 표현으로 만든 데이터(build_v2.py)로 학습한 체크포인트에만 쓴다(상태 10 칸).
- --encoding v3(11-30 pilot3): 상태 11 칸(칼질 수 문턱 155 mm + 마지막 칼질 바닥에서 옮긴 y), 행동 손 자리 = 묶음을 예측한 틱의 손 자리에 대한
  상대 이동(압축). 행동 대기열이 비어 새 묶음을 예측하는 틱의 손 자리를 기준으로 기억했다가 그 묶음의 행동마다 더해 절대 자리로 돌려줌.
  build_v2.py --encoding v3 + train_rel.py 로 학습한 체크포인트에만.
"""
import argparse
import json
import time
from multiprocessing.connection import Listener
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoding as ENC  # noqa: E402

TASK = "slice the cucumber into 3 mm slices, then knock off any slices stuck to the knife"


def unpack(t):
    return np.frombuffer(t[2], dtype=t[0]).reshape(t[1]).copy()


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def quat_xyzw_to_matrix(q):
    x, y, z, w = (float(v) for v in np.asarray(q, float) / np.linalg.norm(q))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def hold_action(state):
    """상태 16(관절 7 · 손가락 2 · 손 자리 3 · 사원수 xyzw 4) 또는 9 → 지금 손 자세 9 칸(자리 + 회전 두 열)."""
    s = np.asarray(state, float)
    p, q = s[-7:-4], s[-4:]
    R = quat_xyzw_to_matrix(q)
    return np.concatenate([p, R[:, 0], R[:, 1]]).astype(np.float32)


class Replay:
    """전문가 행동 되돌려주기: 데이터 행동 = 다음 틱 명령(cmd[i+1], 끝은 자기 자신)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.act, self.i = None, 0

    def reset(self, seed):
        f = self.folder / f"ep_{int(seed):05d}.npz"
        if not f.exists():
            raise FileNotFoundError(f"replay: {f} 없음")
        cmd = np.load(f)["cmd"].astype(np.float32)
        self.act = np.concatenate([cmd[1:], cmd[-1:]], axis=0)
        self.i = 0
        return f"replay {f.name} ({len(self.act)} 틱)"

    def __call__(self, msg):
        a = self.act[min(self.i, len(self.act) - 1)]
        self.i += 1
        return a


class Policy:
    """LeRobot 체크포인트(SmolVLA·ACT·π0.5 — 저장된 config 의 type 으로)."""

    def __init__(self, ckpt, device, task, n_action_steps=None, rename=None, encoding=None, n_exec_lift=0, lift_z=0.200, quat_fix=True):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = device
        if n_action_steps is not None:  # 추론 때만의 선택(묶음 크기는 그대로) — 몇 틱 쓰고 다시 예측할지
            cfg.n_action_steps = int(n_action_steps)
        self.policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=ckpt,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.feats = set(self.policy.config.input_features)
        self.state_dim = self._state_dim()
        self.encoding = encoding
        self.counter = ENC.CutCounter() if encoding == "v2" else None
        self.tracker = ENC.CutTracker() if encoding == "v3" else None
        self.ref = None  # v3: 지금 행동 묶음을 예측한 틱의 손 자리(m)
        need = {"v2": 10, "v3": 11}
        if encoding in need and self.state_dim != need[encoding]:
            raise SystemExit(f"--encoding {encoding} 는 상태 {need[encoding]} 칸 체크포인트에만 — 이 체크포인트는 {self.state_dim} 칸")
        if encoding is None and self.state_dim in (10, 11):
            raise SystemExit(f"상태 {self.state_dim} 칸 체크포인트 = encoding.py 표현 — --encoding v2(10 칸)·v3(11 칸)을 줄 것")
        if encoding == "v3" and not hasattr(self.policy, "_queues"):
            raise SystemExit("--encoding v3 는 행동 대기열(_queues)이 있는 정책(SmolVLA)에만")
        self.task = task
        self.cam = {}
        for cam, alt in (("front", "camera1"), ("wrist", "camera2")):
            k = f"observation.images.{cam}"
            if rename and k in rename:
                self.cam[cam] = rename[k]
            elif k in self.feats:
                self.cam[cam] = k
            elif f"observation.images.{alt}" in self.feats:
                self.cam[cam] = f"observation.images.{alt}"
        self.n_exec_base = int(cfg.n_action_steps)
        self.n_exec_lift = int(n_exec_lift or 0)   # 0 = 끔(지금까지와 같음)
        self.lift_z = float(lift_z)
        self.exec_switches = []   # (그때 손 z mm, 새 실행 틱 수) — 확인용
        self.last_cnt = 0
        self.quat_fix = bool(quat_fix)   # 12-05: 사원수 부호 고정(위 머리말)
        self.lifted = False              # 12-05 저녁: 칼을 든 뒤(칼질 1번 뒤 z > lift_z, 판 끝까지 유지)면 부호 고침 끔
        self.last_qfix = False
        self.n_qfix = 0
        self.info = {"type": cfg.type, "chunk_size": getattr(cfg, "chunk_size", None), "n_action_steps": cfg.n_action_steps,
                     "n_exec_lift": self.n_exec_lift, "lift_z": self.lift_z,
                     "inputs": sorted(self.feats), "camera_map": self.cam, "state_dim": self.state_dim, "task": task, "ckpt": str(ckpt),
                     "device": device, "encoding": encoding, "quat_fix": self.quat_fix, "quat_fix_scope": "before_lift"}

    def _state_dim(self):
        """상태 칸 수 = 정규화 통계의 길이. SmolVLA 는 저장된 config 의 observation.state 모양이 바탕 모델 값(6)으로 남는다
        (docs/vla_setup.md 4장 — 통계는 우리 9 칸) → config 대신 통계를 본다. 통계가 없으면 config 값."""
        for st in getattr(self.pre, "steps", []):
            ts = getattr(st, "_tensor_stats", None) or {}
            s = ts.get("observation.state") if hasattr(ts, "get") else None
            if s:
                v = s.get("mean", next(iter(s.values())))
                return int(v.reshape(-1).shape[0])
        return int(self.policy.config.input_features["observation.state"].shape[0])

    def prime(self, states):
        """진단용: 지금 틱보다 앞선 상태들(T, 16 또는 9)을 넣어 칼질 수를 맞춤(평가에서는 틱마다 저절로)."""
        if self.counter is not None:
            for st in np.asarray(states, float):
                self.counter.update(st[-5])  # 끝 9 칸 = [손가락2, x, y, z, 사원수4] → z 는 끝에서 5번째
        if self.tracker is not None:
            for st in np.asarray(states, float):
                self.last_cnt, _ = self.tracker.update(st[-7:-4])
                if float(st[-5]) > self.lift_z and self.last_cnt >= 1:
                    self.lifted = True

    def reset(self, seed):
        if self.counter is not None:
            self.counter.reset()
        if self.tracker is not None:
            self.tracker.reset()
        self.ref = None
        self.last_cnt = 0
        self.lifted = False
        if getattr(self, "n_exec_base", None):   # 12-01: 판마다 원래 실행 길이로(떼기 때 늘린 값이 남지 않게)
            self.policy.config.n_action_steps = self.n_exec_base
        self.policy.reset()
        if seed is not None:
            self.torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2 ** 32))
        return "ok"

    def __call__(self, msg):
        torch = self.torch
        obs = {"task": self.task}
        if "observation.state" in self.feats:
            st = unpack(msg["state"])
            self.last_qfix = False
            if len(st) >= 5 and float(st[-5]) > self.lift_z and self.last_cnt >= 1:   # 끝 9 칸 = [손가락2, x, y, z, 사원수4] → z 는 끝에서 5번째
                self.lifted = True   # 칼질 수는 지난 틱 값(v3). v2·그 밖은 last_cnt 가 늘 0 이라 늘 '들기 전'
            if self.quat_fix and not self.lifted and len(st) >= 4 and st[-4] < 0 and st[-1] < 0.01:   # 끝 4 칸 = 손 사원수 x·y·z·w
                st = st.copy()
                st[-4:] = -st[-4:]
                self.last_qfix = True
                self.n_qfix += 1
            if self.encoding == "v2":
                st9 = st[len(st) - 9:]
                s10 = ENC.encode_state9(st9, self.counter.update(st9[4]))
                obs["observation.state"] = torch.from_numpy(s10).float()
            elif self.encoding == "v3":
                st9 = st[len(st) - 9:]
                cnt, dy = self.tracker.update(st9[2:5])
                self.last_cnt = cnt
                obs["observation.state"] = torch.from_numpy(ENC.encode_state_v3(st9, cnt, dy)).float()
                if len(self.policy._queues["action"]) == 0:  # 이번 호출에서 새 묶음을 예측 → 기준 손 자리
                    self.ref = np.asarray(st9[2:5], float).copy()
            else:
                n = self.state_dim
                obs["observation.state"] = torch.from_numpy(st[len(st) - n:]).float()  # 끝 n(9) 칸 = 손가락 2 · 손 자리 3 · 사원수 4(데이터 STATE 와 같음)
        for cam, key in self.cam.items():
            obs[key] = torch.from_numpy(unpack(msg[cam])).permute(2, 0, 1).float() / 255.0
        if self.n_exec_lift and self.tracker is not None and len(self.policy._queues["action"]) == 0:
            # 12-01: 칼을 들어 올린 뒤(손 z > lift_z)에는 묶음을 더 길게 실행. 떼기 시연에는 겨눈 채 4 틱 멈추는 구간이 있어,
            # 10 틱마다 다시 계획하면 '조금 더 기다렸다 친다'가 되풀이되며 내려치기가 실행 구간 밖으로 밀림(pilot_diag/tap_probe.py).
            # 대기열이 빌 때만 바꾼다(lerobot SmolVLA 는 reset 때 deque(maxlen=n_action_steps) 를 만들고 채울 때 그 수만큼 넣음).
            stz = unpack(msg["state"])
            z = float(stz[len(stz) - 9:][4])
            n = self.n_exec_lift if (z > self.lift_z and self.last_cnt >= 1) else self.n_exec_base   # 칼질 전 다가가기(z 높음)는 빼려고 칼질 1번 이상
            if n != self.policy.config.n_action_steps:
                from collections import deque
                self.policy.config.n_action_steps = n
                self.policy._queues["action"] = deque(maxlen=n)
                self.exec_switches.append((round(z * 1e3, 1), n))
        with torch.inference_mode():
            act = self.post(self.policy.select_action(self.pre(obs)))
        a = act.reshape(-1).float().cpu().numpy()
        if self.encoding == "v3":
            return ENC.rel_to_actions(a, self.ref)
        return ENC.decode_actions(a) if self.encoding == "v2" else a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="policy", choices=["policy", "replay", "hold"])
    ap.add_argument("--ckpt", default=None, help="policy: <출력>/checkpoints/<스텝>/pretrained_model")
    ap.add_argument("--replay_dir", default=None, help="replay: merge_episodes.py 가 만든 폴더(ep_<seed>.npz)")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--n_action_steps", type=int, default=10, help="policy: 묶음에서 몇 틱을 쓰고 다시 예측할지(0 = 체크포인트 값)")
    ap.add_argument("--rename_map", default=None, help='policy: 카메라 이름 바꾸기 JSON(기본: 체크포인트 입력을 보고 front→camera1, wrist→camera2)')
    ap.add_argument("--log", default=None, help="틱마다 한 줄(JSON) 기록 파일(행동·추론 시간)")
    ap.add_argument("--encoding", default=None, choices=["v2", "v3"],
                    help="v2: encoding.py 표현(칼질 수 + 손 자리 압축) — build_v2.py 데이터로 학습한 것 / v3: 묶음 상대 이동 + 옮긴 y(train_rel.py)")
    ap.add_argument("--n_exec_lift", type=int, default=0,
                    help="12-01: v3 에서 칼질 1번 뒤 손 z > --lift_z 면 묶음을 이만큼 실행(0 = 끔). 떼기 내려치기가 다시 계획 때 밀리는 것 막기")
    ap.add_argument("--lift_z", type=float, default=0.200, help="--n_exec_lift 를 켜는 손 높이(m, 도마 틀). 썰기 중 손은 0.113~0.160")
    ap.add_argument("--quat_fix", type=int, default=1, help="12-05: 1 = 손 사원수 부호 고정(x < 0 이고 w < 0.01 이면 −q, 칼을 들기 전에만), 0 = 예전처럼 그대로")
    args = ap.parse_args()
    if args.mode == "policy":
        if not args.ckpt:
            ap.error("--mode policy 는 --ckpt 가 필요")
        rename = json.loads(args.rename_map) if args.rename_map else None
        model = Policy(args.ckpt, args.device, args.task, args.n_action_steps or None, rename, args.encoding, args.n_exec_lift, args.lift_z,
                       quat_fix=bool(args.quat_fix))
        info = dict(model.info, mode="policy")
    elif args.mode == "replay":
        if not args.replay_dir:
            ap.error("--mode replay 는 --replay_dir 가 필요")
        model = Replay(args.replay_dir)
        info = {"mode": "replay", "replay_dir": str(args.replay_dir)}
    else:
        model = None
        info = {"mode": "hold"}
    info.update(port=args.port, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print("[policy_server]", json.dumps(info, ensure_ascii=False), flush=True)
    logf = open(args.log, "a") if args.log else None
    with Listener(("127.0.0.1", args.port), authkey=b"tofu") as listener:
        print("ready", flush=True)
        while True:
            conn = listener.accept()
            n, t_inf, seed = 0, 0.0, None
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, ConnectionResetError):
                    break
                cmd = msg.get("cmd")
                if cmd == "info":
                    conn.send(info)
                    continue
                if cmd == "reset":
                    seed = msg.get("seed")
                    r = model.reset(seed) if model is not None else "ok"
                    print(f"[policy_server] reset seed {seed}: {r}", flush=True)
                    conn.send(str(r))
                    n = 0
                    continue
                t0 = time.perf_counter()
                a = model(msg) if model is not None else hold_action(unpack(msg["state"]))
                dt = time.perf_counter() - t0
                t_inf += dt
                n += 1
                if logf is not None:
                    rec = {"seed": seed, "i": n, "ms": round(1e3 * dt, 2), "act": [round(float(v), 5) for v in a]}
                    if getattr(model, "counter", None) is not None:
                        rec["cuts_done"] = model.counter.count
                    if getattr(model, "tracker", None) is not None:
                        rec["cuts_done"] = model.tracker.count
                        rec["ref"] = [round(float(v), 5) for v in model.ref]
                        rec["n_exec"] = int(model.policy.config.n_action_steps)
                    if getattr(model, "last_qfix", False):
                        rec["qfix"] = 1   # 12-05: 이 틱에 사원수 부호를 고쳐 넣음
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                conn.send(pack(np.asarray(a, np.float32).reshape(-1)))
            print(f"[policy_server] 연결 끝: 행동 {n}번, 평균 {1e3 * t_inf / max(n, 1):.1f} ms", flush=True)


if __name__ == "__main__":
    main()
