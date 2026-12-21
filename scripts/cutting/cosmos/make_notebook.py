"""Colab 노트북 cosmos_transfer_colab.ipynb 를 만든다(손으로 고치지 말고 이 파일을 고쳐 다시 만든다).
  python3 scripts/cutting/cosmos/make_notebook.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "cosmos_transfer_colab.ipynb"

MD0 = """# Cosmos-Transfer2.5 시험: 시뮬 오이 썰기 영상 → 실사 같은 영상 (2판 시연 ep011)

우리 시뮬 화면(front 카메라 960×720, 25fps, 135프레임)을 NVIDIA **Cosmos-Transfer2.5-2B** 에 넣어, 모양·움직임은 그대로 두고 겉모습만 실사처럼 다시 그리게 한다.
모델은 **그대로 쓴다(미세조정 없음)**. 자세한 설명: 저장소 `docs/cosmos_transfer.md`.

**시작 전 체크리스트**
1. Hugging Face 에 로그인해서 아래 세 페이지에서 **사용 동의(Agree and access)** — 토큰을 만들 계정과 같은 계정으로:
   [Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B) ·
   [Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)(영상 토크나이저) ·
   [Cosmos-Guardrail1](https://huggingface.co/nvidia/Cosmos-Guardrail1)(안전 필터)
2. 왼쪽 **열쇠 아이콘(보안 비밀)** 에 `HF_TOKEN` = Read 권한 토큰, '노트북 액세스' 켜기.
3. **런타임 유형: H100 또는 A100(‘고용량 RAM’ 을 켜야 80GB 판)**. L4·T4·A100 40GB 는 메모리(약 65GB 필요) 부족.
4. 입력 묶음 `ep011_cosmos_inputs.zip` 을 Drive `MyDrive/cutting-vla/cosmos/` 에 올려 둔다(없으면 1번 셀이 이 컴퓨터에서 직접 올리는 창을 띄움).
5. 셀을 위에서부터 하나씩. 첫 실행은 설치 10~20분 + 모델 내려받기 약 50GB. **다 끝나면 런타임 연결 해제**(켜 두면 컴퓨팅 단위가 계속 나감).

**시간(추정)**: 공식 표 기준 H100 PCIe 에서 93프레임 한 묶음 약 4.4분(물체 구분 조건 하나). 우리 영상은 135프레임 = 묶음 2개라 조합 하나에
약 9분 이상(여러 조건을 함께 쓰면 더 걸릴 수 있음), 4개면 약 40분~1시간. A100 은 더 느림(미측정). `QUICK = True` 면 앞 93프레임만(절반).

**안전 필터**: 켠 채로 돈다. NVIDIA Open Model License(2025-10-24) 2.1 은 비슷한 안전 장치 없이 필터를 끄면 사용 권리가 자동 종료된다고 정한다.
메모리를 아끼려고 필터 모델만 CPU 로 내린다. 결과를 공개할 때는 "Built on NVIDIA Cosmos" 표기가 필요하다(3.2)."""

C1 = """# ── 설정 ──
RUNS = ["sim_home", "auto_home", "free_home", "free_lab"]   # 돌릴 조합(중요한 순서). 시간이 없으면 앞의 1~2개만 남긴다
QUICK = False                  # True: 앞 93프레임(묶음 1개)만 → 시간 절반
DRIVE_DIR = "/content/drive/MyDrive/cutting-vla/cosmos"
ZIP_NAME = "ep011_cosmos_inputs.zip"
EP = "ep011"

import shutil, sys, time, zipfile
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
Path(DRIVE_DIR).mkdir(parents=True, exist_ok=True)
zp = Path(DRIVE_DIR) / ZIP_NAME
if not zp.exists():
    print(f"Drive 에 {zp} 가 없어 이 컴퓨터에서 직접 올립니다(파일 선택 창에서 {ZIP_NAME} 고르기).")
    from google.colab import files
    up = files.upload()
    zp = Path("/content") / next(iter(up))
IN = Path("/content/cosmos_in")
shutil.rmtree(IN, ignore_errors=True)
zipfile.ZipFile(zp).extractall(IN)
sys.path.insert(0, str(IN))
import cosmos_colab as CC
INPUTS = IN / EP
print("입력:", sorted(p.name for p in INPUTS.iterdir()))"""

C2 = """# GPU 확인: 70GB 미만이면 멈춤. 드라이버 580 이상이면 CUDA 13 판, 아니면 CUDA 12.8 + 파이썬 3.10 으로 설치한다
G = CC.check_gpu()"""

C3 = """# Hugging Face 접근 권한 확인(파일 머리만 요청). 🔴 가 있으면 그 페이지에서 사용 동의 후 이 셀을 다시
TOKEN = CC.hf_token()
assert CC.check_access(TOKEN), "사용 동의가 안 된 저장소가 있습니다(위 🔴 링크)."
"""

C4 = """# 설치(공식 setup.md 의 uv 방식, 커밋 고정). 첫 회 10~20분
PY = CC.install(driver=G["driver"])"""

C5 = """# 실행: 모델을 한 번 올리고 조합들을 차례로. 진행 줄만 보이고 전체 로그는 run.log. 1분마다 끝난 결과를 Drive 로 복사
RUN = time.strftime("%m%d_%H%M") + ("_quick" if QUICK else "")
specs = CC.pick_specs(INPUTS, RUNS, max_frames=93 if QUICK else None)
OUT_LOCAL, OUT_DRIVE = f"/content/cosmos_out/{RUN}", f"{DRIVE_DIR}/outputs/{RUN}"
info = CC.run(PY, "/content/cosmos-transfer2.5", specs, OUT_LOCAL, OUT_DRIVE, TOKEN)"""

C6 = """# 미리보기: 줄 = 시점(15%·50%·85%·끝), 칸 = 시뮬 입력 | 결과들. Drive 에도 저장
from IPython.display import Image, display
p = CC.preview(INPUTS, OUT_LOCAL)
CC._copy(OUT_LOCAL, OUT_DRIVE)
display(Image(str(p), width=1400))
print("Drive:", OUT_DRIVE)"""

MD7 = """**끝나면**
1. **런타임 → 런타임 연결 해제 및 삭제** (켜 두면 컴퓨팅 단위가 계속 나감).
2. 로컬에서 결과 받기(읽기 전용 rclone 원격 `gdrive:` 로 됨):
   `rclone copy gdrive:cutting-vla/cosmos/outputs/<RUN> reports/15_cosmos_transfer/<RUN>`
3. 점검(칼자국·조각 경계가 지켜졌는지, 깜빡임):
   `~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/check_outputs.py --gen reports/15_cosmos_transfer/<RUN>`"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c |= {"execution_count": None, "outputs": []}
    return c


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": [cell(MD0, "markdown"), cell(C1), cell(C2), cell(C3), cell(C4), cell(C5), cell(C6), cell(MD7, "markdown")]}
for c in nb["cells"]:
    c["id"] = f"c{nb['cells'].index(c)}"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(OUT)
