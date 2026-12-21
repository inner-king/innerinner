"""6s 셀(이어 받으며 만들기) 로컬 흐름 시험(10-24). local_test_dataset.py 와 같은 가짜(Colab·설치·GPU·HF, 가짜 Cosmos 3)로
셀 1~5 → 6s 를 그대로 실행하고, 입력 묶음이 늦게 도착하는 것은 다른 스레드가 Drive 흉내 폴더에 zip 을 하나씩 넣어 흉내 낸다.
시나리오: ① 묶음이 나눠 도착 + 중간에 풀기 오류 한 번 → 새 입력이 WAIT_MIN 동안 없어 멈춤 → 요약 사진 → 반납
② STOP 파일 → 반납 없이 멈춤 ③ 시연 목록을 도착한 것만으로 줄이면 "입력이 다 왔고 남은 작업 없음" 으로 멈춤 → 반납
  ~/miniconda3/envs/cutsim/bin/python -I local_test_stream.py <작업 폴더(지우고 새로 만듦)> <노트북> <upload 폴더(nh)>
"""
import json, os, shutil, sys, threading, time
from pathlib import Path
S, NB, UP = map(Path, sys.argv[1:4])
HERE = Path(__file__).resolve().parent
shutil.rmtree(S, ignore_errors=True)
DRV = S / "drive/MyDrive/cutting-vla/cosmos"
IN = DRV / "dataset_inputs_nh"
IN.mkdir(parents=True)
for f in ("cosmos_ds_code.zip", "cosmos_ds_inputs_pilot.zip", "cosmos_ds_inputs_part01.zip"):
    shutil.copy(UP / f, IN)
LATE = sorted(UP.glob("cosmos_ds_inputs_part0[2-4].zip"))       # 늦게 도착하는 묶음
assert len(LATE) == 3, LATE
fk = S / "fakepkg/google/colab"
fk.mkdir(parents=True)
(S / "fakepkg/google/__init__.py").write_text("")
(fk / "__init__.py").write_text("")
(fk / "drive.py").write_text("def mount(p, **k):\n    print('(가짜) drive.mount', p)\n")
(fk / "userdata.py").write_text("def get(k):\n    return 'dummy-token'\n")
(fk / "runtime.py").write_text(f"def unassign():\n    open({str(S / 'unassigned')!r}, 'a').write('x')\n    print('(가짜) 반납')\n")
sys.path.insert(0, str(S / "fakepkg"))
os.environ["COSMOS_CONTENT"] = str(S / "content")
os.environ["FAKE_SLEEP"] = "0.05"
REP = [("/content/drive/MyDrive/cutting-vla/cosmos", str(DRV)), ("/content/cosmos_ds_code", str(S / "content/cosmos_ds_code")),
       ("/content/cosmos-framework", str(HERE / "fake_cosmos3")),
       ("WAIT_MIN = 45 ", "WAIT_MIN = 0.15"), ("time.sleep(120)", "time.sleep(0.5)"), ("time.sleep(60)", "time.sleep(0.2)")]
CELLS = ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
I6S = next(i for i, c in enumerate(CELLS) if c.startswith("# ── 6s."))


def patch(ns):
    CC, DS = ns["CC"], ns["DS"]
    CC.gpu_info = lambda: {"name": "NVIDIA RTX PRO 6000 Blackwell(가짜)", "mem_gb": 95.6, "driver": "580.82.07"}
    DS.check_access = lambda tok, model: True
    CC.install3 = lambda **k: {"py": sys.executable, "ld_clear": False, "group": "fake"}


def run(ns, which, settings="", title=""):
    print(f"\n################ {title}")
    for i in which:
        src = CELLS[i]
        for a, b in REP:
            src = src.replace(a, b)
        if i == 0:
            src += "\n" + settings
        print(f"======== 셀 {i + 1 if i < I6S else ('6s' if i == I6S else i)}")
        exec(compile(src, f"cell{i}", "exec"), ns)
        if i == 1:
            patch(ns)


def feeder():      # 묶음 하나씩 1.5초 간격으로 도착
    for z in LATE:
        time.sleep(1.5)
        shutil.copy(z, IN)
        print(f"(도착) {z.name}", flush=True)


ns = {}
run(ns, range(5), 'STAGE = "full"\nBATCH = 4', "준비: 셀 1~5")
DS = ns["DS"]
real_unpack, calls = DS.unpack_inputs, {"n": 0}


def flaky(*a, **k):    # 두 번째 풀기에서 한 번만 오류(Drive 읽기 오류 흉내)
    calls["n"] += 1
    if calls["n"] == 2:
        raise OSError("가짜 Drive 읽기 오류")
    return real_unpack(*a, **k)


DS.unpack_inputs = flaky
th = threading.Thread(target=feeder)
th.start()
t0 = time.time()
run(ns, [I6S], title="① 나눠 도착 + 오류 한 번 → 기다림 시간 초과로 멈춤 → 반납")
th.join()
DS.unpack_inputs = real_unpack
d = DRV / "dataset/v2nh_nano_edge480_s35"
recs = DS.load_records(d)
eps = {int(p.name[2:5]) for p in (S / "content/cosmos_ds_in").glob("ep[0-9][0-9][0-9]")}
assert len(eps) == 20, eps                                                  # 시험 묶음 4 + 묶음 4개 × 4
want = {j["name"] for j in ns["jobs"]}
assert len(want) == 20 and all(recs.get(n, {}).get("status") == "success" for n in want), (len(want), {n: recs.get(n, {}).get("status") for n in want})
assert "없음" in (d / "stream_end.txt").read_text() and "기다림" not in (d / "stream_end.txt").read_text(), (d / "stream_end.txt").read_text()
assert (S / "unassigned").read_text() == "x"
assert list((d / "previews").glob("stream_*.jpg")), "요약 사진 없음"
assert len(json.loads((d / "config.json").read_text())["runs"]) == 1        # 실행 기록은 셀마다 한 번
print(f"① 통과 ({time.time() - t0:.0f}초): 작업 {len(want)}개 성공, 끝 = {(d / 'stream_end.txt').read_text().strip()}")

(d / "STOP").write_text("")
run(ns, [I6S], title="② STOP 파일 → 반납 없이 멈춤")
assert "STOP" in (d / "stream_end.txt").read_text() and (S / "unassigned").read_text() == "x"
(d / "STOP").unlink()
print("② 통과")

ns["EPIS"] = {ep: e for ep, e in ns["EPIS"].items() if ep in eps}          # 시연 목록 = 도착한 것만 → '다 왔음' 으로 끝나야 한다
run(ns, [I6S], title="③ 입력이 다 왔고 남은 작업 없음 → 반납")
assert "다 왔고" in (d / "stream_end.txt").read_text() and (S / "unassigned").read_text() == "xx"
print("③ 통과\n\n✅ 6s 셀 시험 모두 통과")
