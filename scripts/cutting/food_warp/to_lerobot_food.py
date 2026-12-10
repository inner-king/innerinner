"""[12-10] 감자·돼지 합성 에피소드(gen_food_episode_w.py 결과) → LeRobot v3 데이터셋 (lerobot 환경에서 실행, reports/92).

scripts/cutting/tofu_gs/to_lerobot.py(두부)와 같은 꼴이다. 다른 점은 에피소드를 찾는 법뿐이다:
  <src>/**/<단계>/meta.json (단계 = slice·julienne) 을 모두 찾아 한 에피소드씩 넣는다(한 판 = 편썰기 + 채썰기 두 에피소드).
  observation.images.top / .wrist(--h×--w), observation.state = 관절 8개(도), action = 다음 프레임 q_cmd(흔들림 없는 계획 관절),
  task = meta.json 의 task(과제마다 다른 지시문).
  ${LEROBOT_PY:-python3} scripts/cutting/food_warp/to_lerobot_food.py --src <에피소드 폴더들> --root <출력> --repo_id local/food_potato
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINTS = [f"rev_motor_0{i}" for i in range(1, 9)]


def find_eps(srcs, tasks=None, min_frames=20):
    eps = []
    for src in srcs:
        for m in sorted(Path(src).rglob("meta.json")):
            d = m.parent
            if d.name not in ("slice", "julienne") or not (d / "states.jsonl").exists():
                continue
            meta = json.loads(m.read_text())
            if tasks and meta.get("task_key") not in tasks:
                continue
            if meta.get("frames", 0) < min_frames:
                continue
            eps.append(d)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, nargs="+")
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default="local/food_potato")
    ap.add_argument("--tasks", nargs="*", default=None, help="넣을 과제(task_key), 예: potato_slice potato_julienne")
    ap.add_argument("--exclude", nargs="*", default=(), help="뺄 에피소드 폴더(거르기 탈락)")
    ap.add_argument("--h", type=int, default=360)
    ap.add_argument("--w", type=int, default=640)
    a = ap.parse_args()
    feats = {
        "observation.images.top": {"dtype": "video", "shape": (a.h, a.w, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (a.h, a.w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (8,), "names": JOINTS},
        "action": {"dtype": "float32", "shape": (8,), "names": JOINTS},
    }
    ex = {str(Path(e).resolve()) for e in a.exclude}
    eps = [e for e in find_eps(a.src, a.tasks) if str(e.resolve()) not in ex]
    if not eps:
        raise SystemExit("에피소드 없음")
    fps = json.load(open(eps[0] / "meta.json"))["fps"]
    root = Path(a.root)
    if root.exists():
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=int(round(fps)), features=feats, root=root,
                               robot_type="elrobot_follower", use_videos=True)
    used = []
    for ep in eps:
        rows = [json.loads(l) for l in open(ep / "states.jsonl")]
        meta = json.load(open(ep / "meta.json"))
        q = np.array([r["q_deg"] for r in rows], np.float32)
        qc = np.array([r["q_cmd_deg"] for r in rows], np.float32)
        act = np.vstack([qc[1:], qc[-1:]])
        for i, r in enumerate(rows):
            top = np.asarray(Image.open(ep / f"top/{r['i']:04d}.jpg").convert("RGB").resize((a.w, a.h), Image.BILINEAR))
            wr = np.asarray(Image.open(ep / f"wrist/{r['i']:04d}.jpg").convert("RGB").resize((a.w, a.h), Image.BILINEAR))
            ds.add_frame({"observation.images.top": top, "observation.images.wrist": wr,
                          "observation.state": q[i], "action": act[i], "task": meta["task"]})
        ds.save_episode()
        used.append({"src": str(ep), "task_key": meta.get("task_key"), "task": meta["task"], "frames": len(rows), "seed": meta.get("seed")})
        print(f"{ep}: {len(rows)} 프레임, {meta['task']}", flush=True)
    ds.finalize()
    (root / "source_episodes.json").write_text(json.dumps({"src": a.src, "episodes": used, "units": "deg (leader_v1, 실제 녹화와 같음)"},
                                                          ensure_ascii=False, indent=1))
    print(f"저장: {root} (에피소드 {ds.meta.total_episodes}, 프레임 {ds.meta.total_frames})")


if __name__ == "__main__":
    main()
