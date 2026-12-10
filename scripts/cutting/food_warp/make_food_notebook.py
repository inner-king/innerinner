"""[12-10] 감자·돼지 Colab 노트북 만들기 (reports/92). GPU 종류마다 하나: outputs/colab_upload_food/nb/food_<GPU>.ipynb
'모두 실행'이면 Drive 연결 → 도우미 → 설치·꾸러미 → 일 기다리기(serve). 로컬에서 Drive jobs/<일꾼>.json 을 써 주면 생성 시작.
  python3 scripts/cutting/food_warp/make_food_notebook.py   (upload_food.sh 가 부름)
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/colab_upload_food/nb")
CELLS = [
    ("md", "# 감자·생 돼지 썰기 데이터 생성 + SmolVLA 학습 (food_warp)\n"
           "'런타임 → 모두 실행' 후 **Drive 연결 허용**만 눌러 주세요. 마지막 셀이 일을 기다립니다(로컬 Claude 가 일을 나눠 줌)."),
    ("code", "# 1. Drive 연결(허용 창을 눌러 주세요)\nfrom google.colab import drive\ndrive.mount('/content/drive')"),
    ("code", "# 2. 도우미 불러오기·GPU 확인\nimport sys, importlib\nsys.path.insert(0, '/content/drive/MyDrive/colab_food/code')\n"
             "import food_colab as F\nimportlib.reload(F)\nF.check()"),
    ("code", "# 3. 시뮬 환경 설치·꾸러미 풀기(처음 5~10분)\nF.setup()"),
    ("code", "# 4. 일 기다리기(Drive jobs/<일꾼>.json). 셀을 멈춰도 뒤에서 도는 생성은 계속됩니다.\nF.serve()"),
    ("code", "# (손으로) 상태 보기\nF.status()"),
    ("code", "# (손으로) 학습: 데이터가 모인 뒤\n# F.install_lerobot(); F.convert('potato_v1', ['potato']); run = F.train('potato_v1', steps=20000)"),
    ("code", "# (손으로) 끝나면 런타임 반납\n# F.finish()"),
]


def make(gpu):
    cells = []
    for kind, src in CELLS:
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"nbformat": 4, "nbformat_minor": 0, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": gpu, "machine_shape": "hm"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"food_{gpu}.ipynb"
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    return p


if __name__ == "__main__":
    for g in ("L4", "A100"):
        print(make(g))
