"""시뮬 10개(tofu_raw) + 실기 2개(real_raw + real_segments.json) → LeRobotDataset (/content/tofu_mix_lerobot)
관측: observation.images.top/wrist (288,512,3), observation.state (7,) rad / 행동: action = 다음 프레임 관절
실기: 정지 구간 압축 뒤 남은 프레임만, 영상 프레임 k(30 fps) ↔ 관절 보간값
"""
import csv, json, os, shutil
from pathlib import Path
import cv2, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

os.nice(10)                                   # 돌고 있는 학습의 데이터 로더보다 뒤로
RAW, REAL, OUT = Path("/content/tofu_raw"), Path("/content/real_raw"), Path("/content/tofu_mix_lerobot")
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
ds = LeRobotDataset.create(repo_id="local/tofu_mix", fps=30, features=feat, root=OUT,
                           robot_type="elrobot", use_videos=True, image_writer_threads=4)


def read_all(p, want=None):
    """want = 필요한 프레임 번호 집합(없으면 전부). 크기가 다르면 512×288로."""
    cap, out, k = cv2.VideoCapture(str(p)), {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if want is None or k in want:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            out[k] = f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        k += 1
    return out, k


def add_episode(top, wr, q):
    n = len(q)
    for i in range(n):
        ds.add_frame({"observation.images.top": top[i], "observation.images.wrist": wr[i],
                      "observation.state": q[i], "action": q[min(i + 1, n - 1)], "task": TASK})
    ds.save_episode()


for ep in sorted(RAW.iterdir()):                       # 시뮬 10개
    q = np.array([[float(r[k]) for k in J] for r in csv.DictReader(open(ep / "joints_30fps.csv"))], np.float32)
    top, nt = read_all(ep / "top.mp4"); wr, nw = read_all(ep / "wrist.mp4")
    assert nt == nw == len(q), (ep.name, nt, nw, len(q))
    add_episode([top[i] for i in range(nt)], [wr[i] for i in range(nw)], q)
    print(ep.name, len(q), flush=True)

seg = json.load(open("/content/real_segments.json"))["frames"]
for name, fr in seg.items():                           # 실기 2개
    top, wr = [], []
    for rec in dict.fromkeys(f["rec"] for f in fr):    # 녹화 순서대로
        want = {f["k"] for f in fr if f["rec"] == rec}
        t, nt = read_all(REAL / rec / "top.mp4", want); w, nw = read_all(REAL / rec / "wrist.mp4", want)
        miss = [k for k in sorted(want) if k not in t or k not in w]
        assert not miss, (name, rec, len(miss), miss[:5], nt, nw)
        ks = [f["k"] for f in fr if f["rec"] == rec]
        top += [t[k] for k in ks]; wr += [w[k] for k in ks]
    q = np.array([f["q"] for f in fr], np.float32)
    add_episode(top, wr, q)
    print(name, len(q), flush=True)

ds.finalize()
print("DONE", ds.num_episodes, "episodes", ds.num_frames, "frames")
