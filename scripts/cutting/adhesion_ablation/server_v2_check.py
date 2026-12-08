"""2차 시범 정책 서버(--encoding v2) 확인 — 전문가 기록의 상태·화면을 틱마다 보내고, 돌려받은 행동이 mm 범위인지·칼질 수가 맞는지 본다(GPU 없음).

  $LR scripts/cutting/adhesion_ablation/server_v2_check.py --ckpt <2차 체크포인트> --ep Data/adh/merged_ref/L084/ep_01000.npz [--every 1]
  ($LR = lerobot 0.6.1 환경의 python. 전문가 기록은 reference.sh 가 만듦. a2_chain.sh 의 짧은 시험이 --encoding v3 로 부름)
  3차(v3) 체크포인트: --encoding v3 (칼질 수는 encoding.tracker_series 와 비교, 서버 기록에 묶음 기준 손 자리 'ref' 도 있는지 봄)
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/cutting/adhesion_ablation"))
import encoding as E  # noqa: E402
from policy_server import pack, unpack  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ep", default="Data/adh/merged_ref/L084/ep_01000.npz")
    ap.add_argument("--port", type=int, default=6011)
    ap.add_argument("--every", type=int, default=1, help="몇 틱마다 보낼지(칼질 수 확인은 1)")
    ap.add_argument("--encoding", default="v2", choices=["v2", "v3"])
    a = ap.parse_args()
    log = Path(tempfile.mkdtemp()) / "ticks.jsonl"
    srv = subprocess.Popen([sys.executable, str(ROOT / "scripts/cutting/adhesion_ablation/policy_server.py"), "--mode", "policy", "--ckpt", a.ckpt, "--encoding", a.encoding,
                            "--device", "cpu", "--port", str(a.port), "--n_action_steps", "10", "--log", str(log)],
                           stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        for line in srv.stdout:
            print(line.rstrip()[:200])
            if line.startswith("ready"):
                break
        z = np.load(ROOT / a.ep, allow_pickle=True)
        st, fr, wr = z["state"], z["images_front"], z["images_wrist"]
        conn = Client(("127.0.0.1", a.port), authkey=b"tofu")
        conn.send({"cmd": "reset", "seed": 1000})
        print("reset →", conn.recv())
        acts = []
        t0 = time.time()
        for i in range(0, len(st), a.every):
            conn.send({"cmd": "act", "state": pack(st[i]), "front": pack(fr[i]), "wrist": pack(wr[i])})
            acts.append(unpack(conn.recv()))
        conn.close()
        A = np.stack(acts)
        print(f"{len(A)} 틱 {time.time() - t0:.0f}초. 행동 x {1e3 * A[:, 0].min():.0f}~{1e3 * A[:, 0].max():.0f} · y {1e3 * A[:, 1].min():.0f}~{1e3 * A[:, 1].max():.0f}"
              f" · z {1e3 * A[:, 2].min():.0f}~{1e3 * A[:, 2].max():.0f} mm (전문가 x 503~588, y −29~82, z 113~281)")
        recs = [json.loads(l) for l in log.read_text().splitlines()]
        cnt = [r.get("cuts_done") for r in recs]
        if a.encoding == "v3":
            exp = E.tracker_series(st[::a.every, 9:12])[0].astype(int).tolist()
            refs = {tuple(r["ref"]) for r in recs if r.get("ref")}
            print(f"묶음 기준 손 자리 {len(refs)} 가지(새 묶음마다 바뀜 — 묶음 실행 10 틱이면 약 틱 수 / 10)")
        else:
            exp = E.cuts_done_series(st[::a.every, 11]).astype(int).tolist()
        print("서버 칼질 수 = 데이터 변환 칼질 수:", cnt == exp, "| 끝 값", cnt[-1])
    finally:
        srv.terminate()


if __name__ == "__main__":
    main()
