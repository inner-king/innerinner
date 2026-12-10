"""로컬 점검·데이터셋 묶기 시험(10-15): 1·2차 시험의 **실제 Cosmos 3 Nano 결과**(reports/15_cosmos_transfer/1014_1745_nano/*.mp4, git 밖)를
Colab 세트 폴더 모양으로 꾸며 qc_dataset.py → build_lerobot_cosmos.py 를 끝까지 돌리고 결과를 확인한다.
- ep011_blue  = A3(윤곽만) 결과: ep011 의 배정 겉모습(K=1)이라 학습 데이터셋에 들어가야 한다.
- ep011_home  = A1(조건 4개) 결과: 배정 밖(시험 묶음에서만 만든 겉모습) → 기본으로는 빠져야 한다(--extra 면 들어감).
- ep004_<배정> = A2(조건 4개, 0.5cm 시험용) 결과: 시험용 데이터셋(cosmos 만)에 들어가야 한다.
  ~/miniconda3/envs/lerobot/bin/python -I local_test_build.py <작업 폴더(지우고 새로 만듦)>
qc_dataset.py 는 cutsim 환경으로 부른다(1·2차 점검과 같은 환경).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

S = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import cosmos_dataset as DS  # noqa: E402
import looks as LK  # noqa: E402

shutil.rmtree(S, ignore_errors=True)
gen = S / "gen/v2_nano_edge480_s35"
(gen / "videos").mkdir(parents=True)
cfg = DS.config("nano", "edge", "480", 35)
(gen / "config.json").write_text(json.dumps(cfg | {"runs": [{"stage": "full", "looks": LK.TRAIN_LOOKS, "k": 1, "held_extra": LK.HELD_EXTRA}]},
                                            indent=1))
SPL = {s: json.loads(f.read_text())["episodes"] for s, f in {"train": ROOT / "data/lerobot/elrobot_cucumber_v2/source_episodes.json",
                                                             "held": ROOT / "data/lerobot/elrobot_cucumber_v2_held/source_episodes.json"}.items()}
t_train, t_held = LK.assign_table(LK.TRAIN_LOOKS, SPL["train"]), LK.assign_table(LK.TRAIN_LOOKS, SPL["held"])
R = ROOT / "reports/15_cosmos_transfer/1014_1745_nano"
items = [("ep011_" + t_train[11][0], R / "ep011_c3_edge_480.mp4", 11, "train", 135),
         ("ep011_home", R / "ep011_c3_multi_480.mp4", 11, "train", 135),
         (f"ep004_{t_held[4][0]}", R / "ep004_c3_multi_480.mp4", 4, "held", 114),
         (f"ep004_{LK.HELD_EXTRA[0]}", R / "ep004_c3_multi_480.mp4", 4, "held", 114)]     # 10-24 처음 보는 주방(같은 영상으로 흉내)
assert items[0][0] != "ep011_home"
for name, src, ep, s, n in items:
    shutil.copy(src, gen / "videos" / f"{name}.mp4")
    look = name.split("_", 1)[1]
    DS._write_json(gen / "jobs" / f"{name}.json", {"name": name, "ep": ep, "look": look, "seed": LK.seed_of(ep, look), "frames": n,
                                                   "fps": 25.0, "set": s, "task": None, "cfg": cfg["name"], "status": "success",
                                                   "minutes": 3.0, "attempts": 0})
CUT = Path.home() / "miniconda3/envs/cutsim/bin/python"
LER = Path.home() / "miniconda3/envs/lerobot/bin/python"
print("######## qc_dataset.py (cutsim)")
subprocess.run([str(CUT), "-I", str(HERE.parent / "qc_dataset.py"), "--gen", str(gen)], check=True)
qc = json.loads((gen / "qc/qc.json").read_text())
for name, *_ in items:
    print(name, qc[name]["label"], qc[name]["struct"], qc[name]["struct_ratio"], qc[name]["knife_ratio"])
assert all(qc[n]["label"] == "ok" for n, *_ in items), "실제 Nano 결과는 ok 여야 한다(reports/15: 상한과 같음)"
print("######## build_lerobot_cosmos.py (lerobot) — 학습용 mix, ep011 만")
B = HERE.parent / "build_lerobot_cosmos.py"
subprocess.run([str(LER), "-I", str(B), "--gen", str(gen), "--split", "train", "--mode", "mix", "--eps", "11", "--root", str(S / "ds_mix")], check=True)
subprocess.run([str(LER), "-I", str(B), "--gen", str(gen), "--split", "train", "--mode", "mix", "--eps", "11", "--extra", "--root", str(S / "ds_extra")],
               check=True)
subprocess.run([str(LER), "-I", str(B), "--gen", str(gen), "--split", "held", "--mode", "cosmos", "--eps", "4", "--root", str(S / "ds_held")], check=True)
rows = json.loads((S / "ds_mix/cosmos_episodes.json").read_text())
assert [r["kind"] for r in rows] == ["sim", "cosmos"] and rows[1]["name"] == items[0][0], rows
assert len(json.loads((S / "ds_extra/cosmos_episodes.json").read_text())) == 3
held = json.loads((S / "ds_held/cosmos_episodes.json").read_text())
assert [r["kind"] for r in held] == ["cosmos"] and held[0]["src_ep"] == 4 and held[0]["look"] == t_held[4][0], held
subprocess.run([str(LER), "-I", str(B), "--gen", str(gen), "--split", "held", "--mode", "cosmos", "--eps", "4", "--look_set", "extra",
                "--root", str(S / "ds_held_new")], check=True)
new = json.loads((S / "ds_held_new/cosmos_episodes.json").read_text())
assert [(r["kind"], r["look"]) for r in new] == [("cosmos", LK.HELD_EXTRA[0])], new
print("######## 데이터셋 읽기 확인(LeRobotDataset)")
code = f"""
import json, numpy as np, sys
sys.path.insert(0, {str(HERE.parent)!r})
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import build_lerobot_cosmos as B
ds = LeRobotDataset("local/ds_mix", root={str(S / 'ds_mix')!r})
print("에피소드", ds.meta.total_episodes, "프레임", ds.meta.total_frames, "특징", list(ds.meta.features)[:6])
src = np.load({str(ROOT / 'data/sim_demos/elrobot_cucumber_v2/ep011.npz')!r})
n = len(src["state"])
assert ds.meta.total_episodes == 2 and ds.meta.total_frames == 2 * n
f0, f1 = ds[0], ds[n + 60]                      # 시뮬판 첫 프레임, Cosmos 판 60번째 프레임
img_sim = (f0["observation.images.front"].permute(1, 2, 0).numpy() * 255).round()
img_cos = (f1["observation.images.front"].permute(1, 2, 0).numpy() * 255).round()
want = B.cosmos_front({str(gen / 'videos' / (items[0][0] + '.mp4'))!r}, n)[60].astype(float)
print("시뮬판 front 와 npz 차이(AV1 압축)", round(float(np.abs(img_sim - src["front"][0]).mean()), 2),
      "| Cosmos 판 front 와 변환 결과 차이(AV1 압축)", round(float(np.abs(img_cos - want).mean()), 2))
assert np.allclose(f1["observation.state"].numpy(), src["state"][60]) and np.allclose(f1["action"].numpy(), src["action"][60])
assert float(np.abs(img_cos - want).mean()) < 6 and float(np.abs(img_cos - src["front"][60]).mean()) > 6
wr = (f1["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).round()
print("Cosmos 판 wrist 와 npz wrist 차이(AV1 압축)", round(float(np.abs(wr - src["wrist"][60]).mean()), 2))
print("지시문", f1["task"])
"""
subprocess.run([str(LER), "-I", "-c", code], check=True)
print("\n✅ 점검·묶기 시험 통과")
