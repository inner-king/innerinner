"""학습 데이터 생성 노트북(cosmos_dataset_colab.ipynb) 로컬 흐름 시험(10-15). 셀 코드를 그대로 실행하고 /content 경로·설치·GPU·HF 확인만 가짜로 바꾼다.
가짜 Cosmos 3(fake_cosmos3: 입력을 줄이고 가운데 잘라 옮김, 진짜와 같은 로그 줄) / 가짜 2.5(fake_cosmos: 입력 복사)로 돈다.
시나리오: ① pilot(Nano, 묶음 4개씩) ② 6번 셀 다시(이어 하기 → 모두 건너뜀) ③ full + 실패 하나(FAKE_FAIL)·중단 하나(FAKE_CRASH)
④ STOP 파일 ⑤ t25 pilot(2.5 경로). 끝에 Drive 흉내 폴더의 기록을 assert 로 확인한다.
  ~/miniconda3/envs/cutsim/bin/python -I local_test_dataset.py <작업 폴더(지우고 새로 만듦)> <노트북> <upload 폴더>
"""
import json, os, shutil, sys, zipfile
from pathlib import Path
S, NB, UP = map(Path, sys.argv[1:4])
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
shutil.rmtree(S, ignore_errors=True)
DRV = S / "drive/MyDrive/cutting-vla/cosmos"
(DRV / "dataset_inputs_nh").mkdir(parents=True)
for z in UP.glob("cosmos_ds_*.zip"):
    shutil.copy(z, DRV / "dataset_inputs_nh")
with zipfile.ZipFile(DRV / "dataset_inputs_nh/cosmos_ds_inputs_test.zip", "w") as z:     # full 시험용: 시험용(held) 시연 3개
    for ep in (4, 31, 121):
        for f in ("rgb.mp4", "depth.mp4", "seg.mp4", "meta.json"):
            z.write(ROOT / f"data/cosmos/ep{ep:03d}/{f}", f"ep{ep:03d}/{f}")
fk = S / "fakepkg/google/colab"
fk.mkdir(parents=True)
(S / "fakepkg/google/__init__.py").write_text("")
(fk / "__init__.py").write_text("")
(fk / "drive.py").write_text("def mount(p, **k):\n    print('(가짜) drive.mount', p)\n")
(fk / "userdata.py").write_text("def get(k):\n    return 'dummy-token'\n")
sys.path.insert(0, str(S / "fakepkg"))
os.environ["COSMOS_CONTENT"] = str(S / "content")
os.environ["FAKE_SLEEP"] = "0.2"
REP = [("/content/drive/MyDrive/cutting-vla/cosmos", str(DRV)), ("/content/cosmos_ds_code", str(S / "content/cosmos_ds_code")),
       ("/content/cosmos-framework", str(HERE / "fake_cosmos3")), ("/content/cosmos-transfer2.5", str(HERE / "fake_cosmos"))]
CELLS = ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
TAG = json.loads((UP / "episodes.json").read_text()).get("tag", "v2")     # 10-24: 손 없음 판은 v2nh → 세트 이름이 v2nh_…
HAND = json.loads((UP / "episodes.json").read_text()).get("hand", True)


def patch(ns):
    CC, DS = ns["CC"], ns["DS"]
    CC.gpu_info = lambda: {"name": "NVIDIA A100-SXM4-80GB(가짜)", "mem_gb": 80.0, "driver": "580.82.07"}
    DS.check_access = lambda tok, model: True
    CC.install3 = lambda **k: {"py": sys.executable, "ld_clear": False, "group": "fake"}
    CC.install = lambda **k: sys.executable


def run(ns, settings="", which=range(len(CELLS)), title=""):
    print(f"\n################ {title}")
    for i in which:
        src = CELLS[i]
        for a, b in REP:
            src = src.replace(a, b)
        if i == 0:
            src += "\n" + settings
        print(f"======== 셀 {i + 1}")
        exec(compile(src, f"cell{i + 1}", "exec"), ns)
        if i == 1:
            patch(ns)


ns = {}
ALL = [i for i, c in enumerate(CELLS) if not c.startswith(("# ── 6s.", "# ── 8."))]   # 10-24: 6s(이어 받기)·8(반납)은 local_test_stream.py
run(ns, "BATCH = 4", which=ALL, title="① pilot(Nano)")
run(ns, "BATCH = 4", which=[0, 5], title="② 이어 하기(6번 셀 다시)")
LK = ns["LK"]
held = sorted(e for e, v in ns["EPIS"].items() if v["set"] == "held")
tab = LK.assign_table(ns["LOOKS"], held)
f_fail, f_crash = f"ep004_{tab[4][0]}", f"ep031_{tab[31][0]}"
os.environ["FAKE_FAIL"], os.environ["FAKE_CRASH"] = f_fail, f_crash
run(ns, 'STAGE = "full"\nBATCH = 2', title=f"③ full + 실패 {f_fail} + 중단 {f_crash}")
del os.environ["FAKE_FAIL"], os.environ["FAKE_CRASH"]
DS = ns["DS"]
d35 = DRV / f"dataset/{TAG}_nano_edge480_s35"
(d35 / "STOP").write_text("")
run(ns, 'STAGE = "full"\nRETRY_FAILED = True', which=[0, 1, 5], title="④ STOP 파일이 있으면 바로 멈춤")
(d35 / "STOP").unlink()
run(ns, 'STAGE = "full"\nRETRY_FAILED = True', which=[0, 1, 2, 3, 4, 5], title="④' STOP 지우고 두 번 실패한 것 다시(RETRY_FAILED)")
run(ns, 'MODEL, CONTROL = "t25", "sim"\nBATCH = 3', which=ALL, title="⑤ t25 pilot(2.5 경로)")

# ── 확인 ──
recs = DS.load_records(d35)
st = {n: r["status"] for n, r in recs.items()}
pil = [f"ep011_{lk}" for lk in ns["LOOKS"] + ns["HELD_EXTRA"]]        # 10-24: 시험 묶음에 처음 보는 주방도 ep011 로
assert all(st.get(f"ep{e:03d}_{lk}") == "success" for e in (4, 31, 121) for lk in ns["HELD_EXTRA"]), st   # 시험용에만 한 벌 더
assert not any(n.endswith(tuple(f"_{lk}" for lk in ns["HELD_EXTRA"])) for n, r in recs.items()
               if r["set"] == "train" and r["ep"] != 11), "처음 보는 주방이 학습용 시연에 들어감"
assert json.loads((d35 / "config.json").read_text())["runs"][-1]["held_extra"] == ns["HELD_EXTRA"]
assert all(st.get(n) == "success" for n in pil), st
assert all((d35 / "videos" / f"{n}.mp4").exists() for n in pil)
assert st[f_fail] == "success" and recs[f_fail]["attempts"] >= 2, recs[f_fail]       # 두 번 실패 → RETRY_FAILED 로 성공
assert st[f_crash] == "success", recs[f_crash]
assert all(r.get("qc", {}).get("label") == "ok" for r in recs.values() if r["status"] == "success"), [(n, r.get("qc")) for n, r in recs.items()]
r20 = DS.load_records(DRV / f"dataset/{TAG}_nano_edge480_s20")
if ns.get("PILOT_STEPS_TEST"):   # 10-24 부터 기본은 None(20단계 비교 안 함)
    assert len(r20) == 1 and list(r20.values())[0]["status"] == "success", r20
r25 = DS.load_records(DRV / f"dataset/{TAG}_t25_sim480_s20")
assert len(r25) >= 6 and all(r["status"] == "success" for r in r25.values()), r25
spec = json.loads((d35 / "specs" / "ep011_home.json").read_text())
keys3 = set(json.loads((ROOT / "data/cosmos/ep011/spec3_edge_480.json").read_text()))
assert set(spec["spec"]) == keys3, (set(spec["spec"]) ^ keys3)             # 1·2차에 실제 프레임워크 검사기를 통과한 설정과 같은 항목
if HAND:   # 손 있는 판만 10-15 시험 글과 글자까지 같다. 손 없음 판은 손 주제가 빠지고 껍질 문구가 바뀐다
    assert spec["prompt"] == json.loads((ROOT / "data/cosmos/ep011/prompt3_home_480.json").read_text())
else:
    assert len(spec["prompt"]["subjects"]) == 2 and "Matte" in spec["prompt"]["subjects"][1]["appearance_details"], spec["prompt"]["subjects"]
print("\n✅ 모든 확인 통과:", {k: sum(1 for v in DS.load_records(DRV / f'dataset/{k}').values() if v['status'] == 'success')
                              for k in (f'{TAG}_nano_edge480_s35', f'{TAG}_nano_edge480_s20', f'{TAG}_t25_sim480_s20')})
print("Drive 흉내 폴더:", sorted(p.name for p in d35.iterdir()), "previews:", sorted(p.name for p in (d35 / "previews").iterdir()))
