"""2차 Colab 노트북 cosmos_session2_colab.ipynb 를 만든다(10-15). 손으로 고치지 말고 이 파일을 고쳐 다시 만든다.
한 런타임에서: (A) Cosmos 3(Nano) 맞비교 → (B) Cosmos-Transfer2.5 추가 시험. 시험 목록·이유는 docs/cosmos_transfer.md 0-4.
  python3 scripts/cutting/cosmos/make_notebook2.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "cosmos_session2_colab.ipynb"

MD0 = """# Cosmos 2차 시험: Cosmos 3(Nano) 맞비교 + Transfer2.5 추가 시험 (한 런타임에서)

모델은 그대로 쓴다(미세조정 없음). 자세한 이유·판단 기준: 저장소 `docs/cosmos_transfer.md` 0-4절, 1차 결과 `reports/15_cosmos_transfer/README.md`.

**시작 전 체크리스트**
1. **런타임 유형: H100(권장) 또는 A100 80GB(‘고용량 RAM’ 켜기)**. 디스크는 첫 셀에서 확인한다(두 모델 합쳐 약 130GB 필요, 모자라면 중간에 앞 모델 파일을 지움).
2. 왼쪽 열쇠 아이콘 `HF_TOKEN`(1차와 같은 것). 새로 동의할 곳은 없다: Cosmos3-Nano 는 동의 불필요, 안전 필터·Transfer2.5 는 1차에 동의함.
3. Drive `내 드라이브/cutting-vla/cosmos/` 에 **`session2_cosmos_inputs.zip`** 을 올려 둔다(시연 5개 입력 + 도우미 + 설정 파일).
4. 아래 1번 셀에서 **돌릴 시험 번호를 고르고**, 셀을 위에서부터 차례로(한꺼번에 실행해 두면 순서대로 돈다).
5. 결과는 끝나는 대로 Drive `cutting-vla/cosmos/outputs/<시각>_nano`·`_t25` 등으로 1분마다 복사된다. **다 끝나면 런타임 연결 해제.**

**시험 목록** (시간은 A100 추정 — H100 은 약 0.6배. 공식 표가 없거나 조건이 달라 실제와 다를 수 있다)

| 번호 | 모델 | 입력 | 무엇을 보나 | 시간(추정) |
|---|---|---|---|---|
| A1 | Cosmos3-Nano | ep011(2cm) 조건 4개 480p | 1차 Transfer2.5 480p·720p 와 맞비교(같은 입력·같은 가중치·35단계) | 10~15분 |
| A2 | Cosmos3-Nano | ep004(0.5cm) 조건 4개 480p | **얇은 조각(약 7mm)도 지키나** | 9~13분 |
| A3 | Cosmos3-Nano | ep011 윤곽 하나 480p | 조건 하나로 싸게 해도 되나 | 3~5분 |
| A4 | Cosmos3-Nano | ep011 **보정 전 겉모습** 조건 4개 480p | 보정한 입력(A1)과 결과가 다른가 | 10~15분 |
| A5 (선택) | Cosmos3-Nano | ep011 조건 4개 720p | 해상도를 올리면 나아지나 | 50분 이상 |
| E1 (선택) | Cosmos3-Edge 4B | ep011 윤곽 하나 480p | 경량판으로도 되나(조건 변환 지원이 공식 문서에 없음 — 안 되면 넘어감) | 5분 + 9GB |
| B1 | Transfer2.5 | ep004(0.5cm) sim_home 480p | A2 와 맞비교(얇은 조각) | 약 5분 |
| B2 | Transfer2.5 | ep011 **보정 전** sim_home 480p | 1차 `1014_1610_480`(보정함)과 비교 | 약 6분 |
| B3 | Transfer2.5 | ep011 **보정 전** auto_home 480p | 우리 RGB 만 쓰는 설정에서 보정 효과 | 약 5분 |
| B4 | Transfer2.5 | ep011 보정함 auto_home 480p | B3 의 짝 | 약 5분 |
| B5·B6 | Transfer2.5 | ep031(2cm)·ep121(1.5cm) sim_home 480p | 학습에 안 쓴 시연의 '실사 같은 시험 화면' | 각 약 6분 |
| B7 | Transfer2.5 | ep011 sim_home **256**(320×256) | 더 낮은 해상도 | 약 2분 |
| B8 | Transfer2.5 | ep011 sim_home 480p **20단계** | 단계 줄이기 | 약 3.5분 |
| D1 (선택) | Transfer2.5 증류판 | ep011 윤곽 하나 4단계, 93프레임 | 가장 가벼운 판 | 약 5분 + 내려받기 |

기본 선택(A1~A4, B1~B8) 합계: 설치 2번(각 10~20분) + 내려받기 2번(각 약 6분) + 생성 약 80분 ≈ **A100 약 2시간, H100 약 1시간 20분**(추정).

**안전 필터**는 켠 채로 돈다(필터 모델만 CPU 로). Transfer2.5 는 NVIDIA Open Model License 2.1, Cosmos 3 는 OpenMDW-1.1."""

C1 = """# ── 1. 설정: 돌릴 시험 번호(빼려면 지운다) ──
NANO = ["A1", "A2", "A3", "A4"]     # Cosmos3-Nano — 모델 한 번 올려 차례로. "A5"(720p) 는 오래 걸림
EDGE = []                           # ["E1"]: Cosmos3-Edge 4B 경량판(시험용)
T25 = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]   # Cosmos-Transfer2.5 — 모델 한 번 올려 차례로
DISTILL = []                        # ["D1"]: Transfer2.5 증류 윤곽판
DRIVE_DIR = "/content/drive/MyDrive/cutting-vla/cosmos"
ZIP_NAME = "session2_cosmos_inputs.zip"

EXPS = {   # 시험 번호 → (입력 폴더, 설정 파일)
    "A1": ("ep011", "spec3_multi_480.json"), "A2": ("ep004", "spec3_multi_480.json"), "A3": ("ep011", "spec3_edge_480.json"),
    "A4": ("ep011plain", "spec3_multi_480.json"), "A5": ("ep011", "spec3_multi_720.json"), "E1": ("ep011", "spec3_edge_480.json"),
    "B1": ("ep004", "spec_sim_home_480.json"), "B2": ("ep011plain", "spec_sim_home_480.json"), "B3": ("ep011plain", "spec_auto_home_480.json"),
    "B4": ("ep011", "spec_auto_home_480.json"), "B5": ("ep031", "spec_sim_home_480.json"), "B6": ("ep121", "spec_sim_home_480.json"),
    "B7": ("ep011", "spec_sim_home_256.json"), "B8": ("ep011", "spec_sim_home_480_s20.json"), "D1": ("ep011", "spec_edge_distilled.json"),
}

import shutil, sys, time, zipfile
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
zp = Path(DRIVE_DIR) / ZIP_NAME
assert zp.exists(), f"Drive 에 {zp} 가 없습니다 — session2_cosmos_inputs.zip 을 cutting-vla/cosmos/ 에 올려 주세요."
IN = Path("/content/cosmos_in")
shutil.rmtree(IN, ignore_errors=True)
zipfile.ZipFile(zp).extractall(IN)
sys.path.insert(0, str(IN))
import importlib, cosmos_colab as CC
importlib.reload(CC)
SPEC = {k: IN / d / f for k, (d, f) in EXPS.items()}
missing = [k for k in NANO + EDGE + T25 + DISTILL if not SPEC[k].exists()]
assert not missing, f"설정 파일 없음: {missing}"
print("입력:", sorted(p.name for p in IN.iterdir() if p.is_dir() and p.name.startswith("ep")), "| 고른 시험:", NANO + EDGE + T25 + DISTILL)"""

C2 = """# ── 2. GPU·디스크 확인 ──
G = CC.check_gpu()                  # 70GB 미만이면 멈춤(Transfer2.5 가 약 65GB 필요. Nano 만이면 32GB)
print(f"남은 디스크 {CC.disk_free_gb()}GB (두 모델 합쳐 약 130GB 필요 — 모자라면 6번 셀이 앞 모델 파일을 지운다)")"""

C3 = """# ── 3. Hugging Face 접근 확인(Transfer2.5·토크나이저·안전 필터 — 1차에 동의함. Cosmos3-Nano 는 동의 불필요) ──
TOKEN = CC.hf_token()
assert CC.check_access(TOKEN), "사용 동의가 안 된 저장소가 있습니다(위 🔴 링크)."
"""

MD_A = """## A. Cosmos 3 (Nano) — 설치 10~20분 + 첫 실행 때 모델 약 45GB 내려받기
설치가 실패하면 그 줄을 보내 주시고, 1번 셀에서 `NANO = []`, `EDGE = []` 로 바꿔 B 로 넘어가도 된다."""

C4 = """# ── 4. Cosmos 3 실행 도구 설치(cosmos-framework, 커밋 고정, 파이썬 3.13) ──
INST3 = CC.install3(driver=G["driver"]) if (NANO or EDGE) else None
print(INST3)"""

C5 = """# ── 5. Cosmos3-Nano 실행(고른 A 시험을 차례로) + 3-Edge(선택) ──
for ids, ckpt, tag in ((NANO, "Cosmos3-Nano", "nano"), (EDGE, "nvidia/Cosmos3-Edge", "edge3")):
    if not ids:
        continue
    RUN = time.strftime("%m%d_%H%M") + "_" + tag
    OUT_LOCAL, OUT_DRIVE = f"/content/cosmos_out/{RUN}", f"{DRIVE_DIR}/outputs/{RUN}"
    print(f"\\n=== {tag}: {ids} → {OUT_DRIVE}")
    info = CC.run3(INST3, "/content/cosmos-framework", [SPEC[k] for k in ids], OUT_LOCAL, OUT_DRIVE, TOKEN, ckpt=ckpt)"""

C6 = """# ── 6. 디스크 정리(B 에 필요한 약 60GB 가 없으면 Cosmos 3 모델·패키지를 지운다. 결과는 이미 Drive 에 있음) ──
need = 60 if (T25 or DISTILL) else 0
print(f"남은 디스크 {CC.disk_free_gb()}GB, B 에 필요 약 {need}GB")
if CC.disk_free_gb() < need:
    hub = Path("/content/hf_cache/hub")
    CC.free_disk([hub / "models--nvidia--Cosmos3-Nano", hub / "models--nvidia--Cosmos3-Edge", hub / "models--Wan-AI--Wan2.2-TI2V-5B",
                  "/content/cosmos-framework/.venv", Path.home() / ".cache/uv"])"""

MD_B = """## B. Cosmos-Transfer2.5 — 설치 10~20분 + 첫 실행 때 모델 약 43GB 내려받기(안전 필터는 A 와 같이 씀)"""

C7 = """# ── 7. Transfer2.5 설치(1차와 같은 판) ──
PY = CC.install(driver=G["driver"]) if (T25 or DISTILL) else None"""

C8 = """# ── 8. Transfer2.5 실행(고른 B 시험을 차례로) + 증류판(선택) ──
for ids, extra_args, extra_env, tag in ((T25, (), None, "t25"),
                                        (DISTILL, ("--model=edge/distilled",), {"COSMOS_EXPERIMENTAL_CHECKPOINTS": "1"}, "distill")):
    if not ids:
        continue
    RUN = time.strftime("%m%d_%H%M") + "_" + tag
    OUT_LOCAL, OUT_DRIVE = f"/content/cosmos_out/{RUN}", f"{DRIVE_DIR}/outputs/{RUN}"
    print(f"\\n=== {tag}: {ids} → {OUT_DRIVE}")
    info = CC.run(PY, "/content/cosmos-transfer2.5", [SPEC[k] for k in ids], OUT_LOCAL, OUT_DRIVE, TOKEN,
                  extra_args=extra_args, extra_env=extra_env)"""

C9 = """# ── 9. 정리: Drive 에 남은 결과 ──
for d in sorted(Path(DRIVE_DIR, "outputs").iterdir()):
    mp4 = [p.name for p in d.glob("*.mp4") if "_control_" not in p.name]
    print(d.name, len(mp4), "개:", mp4[:8])
print("\\n다 끝났으면: 런타임 → 런타임 연결 해제 및 삭제")"""

MD_END = """**끝나면**: 런타임 연결 해제. 로컬은 백그라운드 감시가 새 결과 폴더를 `reports/15_cosmos_transfer/<RUN>` 으로 받아 점검한다
(`check_outputs.py` — Cosmos 3 의 736×544 결과는 `fit_to_sim` 으로 시뮬 좌표에 맞춤, `tools/stability_check.py`, `policy_sensitivity.py`)."""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c |= {"execution_count": None, "outputs": []}
    return c


cells = [cell(MD0, "markdown"), cell(C1), cell(C2), cell(C3), cell(MD_A, "markdown"), cell(C4), cell(C5), cell(C6),
         cell(MD_B, "markdown"), cell(C7), cell(C8), cell(C9), cell(MD_END, "markdown")]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": cells}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"s2c{i}"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(OUT)
