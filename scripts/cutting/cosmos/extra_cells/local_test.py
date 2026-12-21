"""Colab 추가 셀(extra_cells/cell_*.py) 로컬 흐름 시험(10-15): 가짜 Cosmos(입력 복사)로 셀 코드를 그대로 실행, 경로만 바꿔 끼운다.
  python local_test.py <작업 폴더(sim/cosmos_in/ep011 이 있어야 함)> cell_low.py ...  — 셀 파일은 이 폴더, 가짜 Cosmos 는 fake_cosmos/examples/inference.py"""
import sys, time
from pathlib import Path
S = Path(sys.argv[1]); cells = sys.argv[2:]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cosmos_colab as CC
ns = {"CC": CC, "time": time, "Path": Path, "IN": S / "sim/cosmos_in", "INPUTS": S / "sim/cosmos_in/ep011", "DRIVE_DIR": str(S / "sim/drive"),
      "PY": sys.executable, "TOKEN": "dummy"}
for c in cells:
    code = (HERE / c).read_text().replace("/content/cosmos-transfer2.5", str(HERE / "fake_cosmos")).replace("/content/cosmos_out", str(S / "sim/out")) \
        .replace("/content/hf_cache", str(S / "sim/hf"))
    print(f"===== {c}")
    exec(compile(code, c, "exec"), ns)
    time.sleep(61)   # 실행 이름(분 단위)이 겹치지 않게
