"""Colab 노트북 tofu_colab.ipynb 를 만든다 — 두부 합성 데이터 v2(reports/89)로 SmolVLA 학습 → 시험(오프라인·닫힌 고리).
셀은 여기서 고치고 다시 만든다. upload_tofu.sh 가 만들어 Drive 에 함께 올린다. 계산은 tofu_colab.py 함수가 한다.
  python3 scripts/cutting/tofu_warp/vla/make_tofu_notebook.py [출력 경로]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("tofu_colab.ipynb")

CELLS = [
    ("md", """# 두부 합성 데이터 v2 → SmolVLA 학습·시험 (lerobot 0.6.1)

실제 부엌 탑뷰·손목 화면에 MPM 두부를 합성한 ElRobot 시연 160판(두껍게 80 · 얇게 80)으로 SmolVLA 를 학습한다.
과제마다 8판(DART 4 + 없음 4)은 시험용으로 떼어 둔다(`code/split_v2.json`) — 학습 중 2000 스텝마다 검증 손실, 학습 뒤 오프라인·닫힌 고리 시험.

| 셀 | 하는 일 | 시간 |
|---|---|---|
| 1 설정 | 실행 차례·설정 | - |
| 2 Drive·런타임 | Drive 연결, 코드 불러오기, GPU 확인 | 1분 |
| 3 환경 설치 | 로컬과 같은 판의 패키지(`/content/venv`) | 3~6분 |
| 4 데이터·모델 | 데이터 풀기·한 프레임 읽기, SmolVLA 바탕 모델 받기 | 2~5분 |
| 5 속도 시험 | 100 스텝 → 스텝당 초 → 학습 시간 어림 | 약 3분 |
| 6 본 학습 | 곁 스레드에서 학습(셀은 바로 돌아옴). 체크포인트 5000 스텝마다 Drive 로 | L4 약 2.5 시간 |
| 7 지켜보기 | 마지막 진행 줄 | - |
| 8 마무리 | Drive 비우고 런타임 반납 | 1분 |

GPU: L4 또는 G4. T4 는 쓰지 않는다(bf16 계산 장치 없음). 시험 셀은 Claude 가 MCP 로 뒤에 더한다."""),
    ("code", """# 1. 설정
DRIVE_DIR = "/content/drive/MyDrive/colab_tofu"
QUEUE = [("v2", "smolvla", 1000)]   # (데이터 판, 정책, 학습 seed)
import os
os.environ["TOFU_DRIVE"] = DRIVE_DIR"""),
    ("code", """# 2. Drive 연결 · 코드 불러오기 · 런타임 확인
from google.colab import drive
drive.mount("/content/drive")
import importlib, shutil, sys
shutil.copytree(f"{DRIVE_DIR}/code", "/content/tofu_code", dirs_exist_ok=True)  # 이 세션의 코드 판 고정
sys.path.insert(0, "/content/tofu_code")
import tofu_colab as T
if not (T._STATE.get("thread") and T._STATE["thread"].is_alive()):  # 학습이 돌 때 다시 불러오면 손잡이를 잃는다
    importlib.reload(T)
CFG = dict(T.DEFAULT)
INFO = T.check_runtime()
print(CFG)"""),
    ("code", """# 3. 파이썬 환경 설치(/content/venv, 로컬 conda lerobot 과 같은 판) — 세션마다 한 번
T.install_env()"""),
    ("code", """# 4. 데이터 풀기 · SmolVLA 바탕 모델 미리 받기(공개 모델, 토큰 필요 없음)
T.restore_data(["v2"])
T.prefetch_models()"""),
    ("code", """# 5. 속도 시험 — 본 학습과 같은 설정(배치 32)으로 100 스텝 → 스텝당 초 → 시간 어림
SM = T.smoke(CFG, arm="v2", steps=100)"""),
    ("code", """# 6. 본 학습 — 곁 스레드(셀은 바로 돌아옴). 끊기면 2~4 → 6: Drive 의 마지막 상태에서 이어 한다.
T.start_queue(QUEUE, CFG)
T.status(QUEUE)"""),
    ("code", """# 7. 지켜보기 — 마지막 진행 줄(학습은 셀과 상관없이 계속)
T.monitor(every=60, n=1)
T.status(QUEUE)"""),
    ("code", """# 8. 마무리 — 모든 시험까지 끝난 뒤. Drive 쓰기를 비우고 런타임 연결을 끊는다(켜 두면 CU 가 계속 나감).
T.status(QUEUE)
T.finish(unassign=True)"""),
]


def main():
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4", "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        c = {"cell_type": "markdown" if kind == "md" else "code", "id": f"t{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print(OUT)


if __name__ == "__main__":
    main()
