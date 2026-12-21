"""두부 합성 에피소드(gen_tofu_episode.py 결과 폴더들) → LeRobot v3 데이터셋 (lerobot 환경에서 실행, 12-08).

  들어가는 것: <src>/ep*/ (top/%04d.jpg, wrist/%04d.jpg = 원본 카메라 꼴 1280×720, states.jsonl, meta.json)
  하는 일   : 프레임마다 observation.images.top / .wrist(--h×--w 로 줄임), observation.state = 관절 8개,
              action = 다음 프레임 관절(마지막 프레임은 그대로), task = 지시문
              (12-08 밤 v2: states.jsonl 에 q_cmd_deg 가 있으면 action = 다음 프레임 q_cmd(흔들어 넣기 DART 의 흔들림 없는
               계획 관절), meta.json 에 task 가 있으면 판마다 그 지시문(얇게/두껍게). --src 는 여러 폴더 가능)
  나오는 것 : <root>/ (LeRobot v3: data/, videos/, meta/), source_episodes.json
관절 단위: 기본은 실제 녹화(states.jsonl q_deg, leader_v1 보정)와 같은 '도'. --radians 면 라디안.
  ${LEROBOT_PY:-python3} scripts/cutting/tofu_gs/to_lerobot.py --src data/tofu_gs/episodes --root data/lerobot/tofu_gs
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINTS = [f"rev_motor_0{i}" for i in range(1, 9)]          # 8번 = 집게(실제 녹화와 같은 이름 순서)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, nargs="+")
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default="local/elrobot_tofu_gs")
    ap.add_argument("--h", type=int, default=360)
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--task", default="Cut the tofu on the cutting board with the knife.", help="meta.json 에 task 가 없을 때")
    ap.add_argument("--task_override", default=None, help="모든 판에 이 지시문")
    ap.add_argument("--radians", action="store_true")
    a = ap.parse_args()
    feats = {
        "observation.images.top": {"dtype": "video", "shape": (a.h, a.w, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (a.h, a.w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (8,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (8,), "names": JOINTS},
    }
    eps = [p for src in a.src for p in sorted(Path(src).glob("ep*")) if (p / "meta.json").exists()]
    fps = json.load(open(eps[0] / "meta.json"))["fps"]
    root = Path(a.root)
    if root.exists():
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=int(round(fps)), features=feats, root=root,
                               robot_type="elrobot_follower", use_videos=True)
    used = []
    for ep in eps:
        rows = [json.loads(l) for l in open(ep / "states.jsonl")]
        q = np.array([r["q_deg"] for r in rows], np.float32)
        if a.radians:
            q = np.radians(q).astype(np.float32)
        meta = json.load(open(ep / "meta.json"))
        task = a.task_override or meta.get("task", a.task)
        if "q_cmd_deg" in rows[0]:
            qc = np.array([r["q_cmd_deg"] for r in rows], np.float32)
            if a.radians:
                qc = np.radians(qc).astype(np.float32)
            act = np.vstack([qc[1:], qc[-1:]])
        else:
            act = np.vstack([q[1:], q[-1:]])
        for i, r in enumerate(rows):
            top = np.asarray(Image.open(ep / f"top/{r['i']:04d}.jpg").convert("RGB").resize((a.w, a.h), Image.BILINEAR))
            wr = np.asarray(Image.open(ep / f"wrist/{r['i']:04d}.jpg").convert("RGB").resize((a.w, a.h), Image.BILINEAR))
            ds.add_frame({"observation.images.top": top, "observation.images.wrist": wr,
                          "observation.state": q[i], "action": act[i], "task": task})
        ds.save_episode()
        used.append({"src": str(ep), "kind": meta.get("kind"), "task": task, "frames": len(rows)})
        print(f"{ep}: {len(rows)} 프레임, {task}", flush=True)
    ds.finalize()
    (root / "source_episodes.json").write_text(json.dumps({"src": a.src, "episodes": used,
                                                           "units": "rad" if a.radians else "deg (leader_v1, 실제 녹화와 같음)"},
                                                          ensure_ascii=False))
    print(f"저장: {root} (에피소드 {ds.meta.total_episodes}, 프레임 {ds.meta.total_frames})")


if __name__ == "__main__":
    main()
