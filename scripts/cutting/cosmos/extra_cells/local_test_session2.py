"""2차 노트북(cosmos_session2_colab.ipynb) 로컬 흐름 시험(10-15): 셀 코드를 그대로 실행하되 /content 경로·설치·GPU 확인만 가짜로.
  python local_test_session2.py <작업 폴더: content/drive/MyDrive/cutting-vla/cosmos/session2_cosmos_inputs.zip 과 fakepkg/google/colab 가 있어야 함> <노트북> <extra_cells 폴더>
import json, sys, time
from pathlib import Path
S = Path(sys.argv[1]); NB = Path(sys.argv[2]); CEL = Path(sys.argv[3])
sys.path.insert(0, str(S / "fakepkg"))
nb = json.loads(NB.read_text())
rep = [("/content/drive/MyDrive/cutting-vla/cosmos", str(S / "content/drive/MyDrive/cutting-vla/cosmos")),
       ("/content/cosmos-framework", str(CEL / "fake_cosmos3")), ("/content/cosmos-transfer2.5", str(CEL / "fake_cosmos")),
       ("/content/cosmos_in", str(S / "content/cosmos_in")), ("/content/cosmos_out", str(S / "content/cosmos_out")),
       ("/content/hf_cache", str(S / "content/hf_cache"))]
ns = {}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    for a, b in rep:
        src = src.replace(a, b)
    if i == 1:   # 설정 셀: 모든 시험 켜기
        src = src.replace('NANO = ["A1", "A2", "A3", "A4"]', 'NANO = ["A1", "A2", "A3", "A4", "A5"]').replace('EDGE = []', 'EDGE = ["E1"]').replace('DISTILL = []', 'DISTILL = ["D1"]')
    print(f"\n######## 셀 {i}")
    exec(compile(src, f"cell{i}", "exec"), ns)
    if i == 1:   # 설치·GPU·접근 확인은 가짜로(로컬 8GB GPU, 실제 설치 안 함)
        CC = ns["CC"]
        CC.check_gpu = lambda *a, **k: {"name": "fake", "mem_gb": 80, "driver": "580.0"}
        CC.check_access = lambda tok: True
        CC.install3 = lambda **k: {"py": sys.executable, "ld_clear": False, "group": "fake"}
        CC.install = lambda **k: sys.executable
        CC.free_disk = lambda paths: print("(시험) free_disk 건너뜀:", [str(p) for p in paths])
        CC.disk_free_gb = lambda *a: 10.0      # 일부러 모자라게 → 6번 셀 정리 경로도 시험
    time.sleep(1.1)
