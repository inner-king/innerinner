"""[12-09] 두부 v2 정책 서버 — closed_loop_tofu.py(시뮬)가 0.1 초마다 묻는다. lerobot 파이썬(Colab /content/venv)에서 돈다.
통신: multiprocessing.connection(127.0.0.1, authkey b"tofu"), 배열 = (dtype.str, shape, bytes).
  {"cmd": "reset", "seed", "task"} → "ok"   (판마다: 행동 대기열 비우기, 잡음 seed, 지시문)
  {"cmd": "act", "state"(8, 도), "top"(360×640×3 RGB uint8), "wrist"(같음)} → 행동 8 칸(도, 다음 0.1 초 뒤 관절 목표)
  {"cmd": "info"} → 설정 dict,  {"cmd": "bye"} → 이 연결 끝(서버는 다음 연결을 기다림),  {"cmd": "shutdown"} → 서버 끝
SmolVLA 는 묶음 50 틱(5 초)을 예측하고 그중 --n_action_steps 틱을 쓴 뒤 다시 예측한다(기본 10 = 1 초마다, 칼 접착 실험과 같음).
카메라 이름 바꾸기(top→camera1, wrist→camera2)는 체크포인트의 전처리 단계가 한다.
  /content/venv/bin/python policy_server_tofu.py --ckpt <run>/checkpoints/last/pretrained_model --port 6100
"""
import argparse
import json
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

AUTH = b"tofu"


def unpack(t):
    return np.frombuffer(t[2], dtype=t[0]).reshape(t[1]).copy()


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


class TofuPolicy:
    def __init__(self, ckpt, device, n_action_steps):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = device
        if n_action_steps:
            cfg.n_action_steps = int(n_action_steps)
        self.policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=ckpt,
                                                       preprocessor_overrides={"device_processor": {"device": device}})
        self.task = None
        self.info = {"type": cfg.type, "chunk_size": getattr(cfg, "chunk_size", None), "n_action_steps": cfg.n_action_steps,
                     "ckpt": str(ckpt), "device": device, "inputs": sorted(self.policy.config.input_features)}

    def reset(self, seed, task):
        self.task = task
        self.policy.reset()
        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2 ** 32))
        return "ok"

    @torch.inference_mode()
    def act(self, msg):
        obs = {"task": self.task,
               "observation.state": torch.from_numpy(unpack(msg["state"]).astype(np.float32)),
               "observation.images.top": torch.from_numpy(unpack(msg["top"])).permute(2, 0, 1).float() / 255.0,
               "observation.images.wrist": torch.from_numpy(unpack(msg["wrist"])).permute(2, 0, 1).float() / 255.0}
        a = self.post(self.policy.select_action(self.pre(obs)))
        return a.reshape(-1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=6100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_action_steps", type=int, default=10)
    ap.add_argument("--log", default=None, help="틱마다 한 줄(JSON): 추론 시간·행동")
    a = ap.parse_args()
    pol = TofuPolicy(a.ckpt, a.device, a.n_action_steps)
    print(json.dumps(pol.info, ensure_ascii=False), flush=True)
    logf = open(a.log, "a") if a.log else None
    with Listener(("127.0.0.1", a.port), authkey=AUTH) as lst:
        print(f"기다림 127.0.0.1:{a.port}", flush=True)
        while True:
            conn = lst.accept()
            n = 0
            try:
                while True:
                    msg = conn.recv()
                    cmd = msg.get("cmd")
                    if cmd == "reset":
                        conn.send(pol.reset(msg.get("seed"), msg.get("task")))
                        print(f"reset seed {msg.get('seed')} · {msg.get('task')}", flush=True)
                    elif cmd == "act":
                        t0 = time.time()
                        act = pol.act(msg)
                        conn.send(pack(act.astype(np.float32)))
                        n += 1
                        if logf:
                            logf.write(json.dumps({"n": n, "ms": round((time.time() - t0) * 1000, 1),
                                                   "act": np.round(act, 2).tolist()}) + "\n")
                    elif cmd == "info":
                        conn.send(pol.info)
                    elif cmd == "bye":
                        break
                    elif cmd == "shutdown":
                        conn.close()
                        return
            except EOFError:
                pass
            conn.close()
            print(f"연결 끝(행동 {n} 번)", flush=True)


if __name__ == "__main__":
    main()
