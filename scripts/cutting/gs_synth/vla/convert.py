"""tofu_raw/<id>/{top,wrist}.mp4 + joints_30fps.csv → LeRobotDataset (/content/tofu_lerobot)
관측: observation.images.top/wrist (288,512,3) uint8, observation.state (7,) rad
행동: action (7,) = 다음 프레임 관절 (마지막 프레임은 그대로)
"""
import csv, shutil
from pathlib import Path
import cv2, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

RAW, OUT = Path("/content/tofu_raw"), Path("/content/tofu_lerobot")
H, W = 288, 512
TASK = "slice the tofu into four pieces with the knife"
J = [f"q{i}" for i in range(1, 8)]
if OUT.exists():
    shutil.rmtree(OUT)
feat = {
    "observation.images.top": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (7,), "names": J},
    "action": {"dtype": "float32", "shape": (7,), "names": J},
}
ds = LeRobotDataset.create(repo_id="local/tofu_slice", fps=30, features=feat, root=OUT,
                           robot_type="elrobot", use_videos=True, image_writer_threads=8)


def frames(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA))
    return out


for ep in sorted(RAW.iterdir()):
    q = np.array([[float(r[k]) for k in J] for r in csv.DictReader(open(ep / "joints_30fps.csv"))], np.float32)
    top, wr = frames(ep / "top.mp4"), frames(ep / "wrist.mp4")
    n = min(len(q), len(top), len(wr))
    assert n == len(q) == len(top) == len(wr), (ep.name, len(q), len(top), len(wr))
    for k in range(n):
        ds.add_frame({"observation.images.top": top[k], "observation.images.wrist": wr[k],
                      "observation.state": q[k], "action": q[min(k + 1, n - 1)], "task": TASK})
    ds.save_episode()
    print(ep.name, n, "frames", flush=True)
ds.finalize()
print("DONE", ds.num_episodes, "episodes", ds.num_frames, "frames")
