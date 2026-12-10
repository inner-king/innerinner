"""학습 데이터 생성 Colab 노트북 cosmos_dataset_colab.ipynb 를 만든다(10-15). 손으로 고치지 말고 이 파일을 고쳐 다시 만든다.
쓰는 법·권장 설정의 이유: docs/cosmos_dataset.md.
  python3 scripts/cutting/cosmos/make_notebook_dataset.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "cosmos_dataset_colab.ipynb"

MD0 = """# Cosmos 로 학습 데이터 만들기: 2판 시연의 front 카메라를 실사처럼 (시험 묶음 → 전체)

시뮬 오이 썰기 시연(2판, 학습용 108개 + 시험용 12개)의 **front 카메라 영상만** 실사처럼 다시 그린다. 모양·움직임·칼질은 시뮬 그대로,
겉모습(장소·도마·조명·손)은 글 설명으로 바꾼다. 관절·동작 정답·wrist 화면은 손대지 않고, 로컬에서 LeRobot 데이터셋으로 묶는다.
자세한 이유와 다음 단계: 저장소 `docs/cosmos_dataset.md`. 1·2차 시험 결과: `reports/15_cosmos_transfer/README.md`.

**권장 설정(1번 셀 기본값)과 이유** — 숫자는 1·2차 시험(A100 80GB, ep011)
| 항목 | 값 | 이유 |
|---|---|---|
| 모델 | **Cosmos3-Nano** (`cosmos-framework` 7cfaf78 고정) | 칼자국 0.882 = 해상도 상한, 칼 윤곽 0.898(2.5 480p 0.840), 135프레임을 한 번에(이음매 없음), 0.5cm 조각 색이 안 바뀜, 사용 동의 불필요 |
| 조건 | **윤곽 하나**(Canny medium, 1.0) | 조건 4개와 같은 품질에 시간 36%(3.0분 대 8.4분), 깊이·구분 지도 없이 우리 RGB 만 |
| 해상도·단계 | **480(736×544)**, **35단계** | 정책 화면 320×240 의 2배 이상. 720 은 3~4배 느림. 20단계는 시험 묶음에서 비교 |
| 겉모습 | 글 설명 6개 × 시연마다 1개(고르게 배정) | 윤곽 조건엔 테두리만 있어 도마·벽·조명은 글로 바뀐다. "home" 만 시험한 글이라 나머지는 시험 묶음에서 확인 |
| 처음 보는 주방 | 일곱째 `brick` 을 시험용 12개에만 한 벌 더(10-24) | 시험 화면이 학습과 같은 화풍만이면 실물(처음 보는 주방)보다 쉽다 |

**시작 전 체크리스트**
1. 런타임 유형 **H100(빠름) 또는 A100 80GB**. 끝나면 꼭 **런타임 연결 해제**(쓰는 동안 컴퓨팅 단위가 듦).
2. 왼쪽 열쇠 아이콘 `HF_TOKEN`(1·2차와 같은 것). 새 사용 동의 없음(안전 필터 `Cosmos-Guardrail1` 은 1차에 동의함).
3. Drive `내 드라이브/cutting-vla/cosmos/dataset_inputs/` 에 로컬 `outputs/cosmos_dataset_upload/` 의 zip 들
   (`cosmos_ds_code.zip` + `cosmos_ds_inputs_*.zip`)을 올린다. 시험 묶음만 할 때는 `cosmos_ds_inputs_pilot.zip` 하나면 된다.
4. **먼저 `STAGE = "pilot"`**(A100 약 35분) → 7번 셀 사진을 보고 → `STAGE = "full"` 로 바꿔 2번 셀부터 다시(설치는 그대로 남음).

**이어 하기·멈추기**
- 결과는 작업이 하나 끝날 때마다 Drive `cutting-vla/cosmos/dataset/<세트>/videos/` 에 저장된다. 런타임이 끊기면 1~6번 셀을 다시 돌리면
  끝난 것은 건너뛰고 이어 한다(설치 10~20분·내려받기 약 5분은 다시 든다).
- 멈추기: 셀 중지 버튼(진행 중인 영상 하나만 잃음), 또는 Drive 세트 폴더에 `STOP` 이라는 빈 파일을 만들면 지금 묶음이 끝난 뒤 멈춘다.
- **입력을 나눠 올리는 동안 돌릴 때(10-24)**: 6번 대신 **6s 번**. 로컬 `stream_upload.sh` 가 다시 그린 시연을 4개 묶음으로 올리면 새로 온 것만 이어 만들고,
  다 끝나면 요약 사진을 Drive `previews/stream_*.jpg` 에 남기고 **런타임을 스스로 반납**한다(8번 셀과 같은 명령).

**안전 필터**는 켠 채로 돈다(필터 모델만 CPU 로). Cosmos 3 는 OpenMDW-1.1(결과물 사용 제한 없음), Transfer2.5 는 NVIDIA Open Model License."""

C1 = """# ── 1. 설정 (권장값. 바꾸면 결과가 다른 세트 폴더에 따로 쌓여 섞이지 않는다) ──
STAGE = "pilot"            # "pilot" = 시험 묶음(ep011 × 겉모습 7개 + 0.5cm·사선·가장 긴 시연, A100 약 40분)
                           # "full"  = 전체(학습용 108 + 시험용 12 + 시험용 12 × 처음 보는 주방, A100 약 6.6시간 · H100 약 4시간 추정)
MODEL, CONTROL = "nano", "edge"   # 권장. 대안: ("nano", "multi") 조건 4개 / ("t25", "sim") Transfer2.5 480p 20단계 / ("t25", "auto")
RES = "480"                # "480" 권장. "720" 은 3~4배 느림(Nano 720 은 안 해 봄)
STEPS = None               # None = 시험한 값(nano 35, t25 20)
LOOKS = ["home", "lab", "marble2", "steel", "slate", "blue"]  # 겉모습(looks.py). 10-24 marble → marble2(갈색 번짐 고침)
HELD_EXTRA = ["brick2"]    # 시험용 12개에만 한 벌 더 만드는 '학습에 없는 주방'(10-24). 시험 묶음에선 ep011 로 사진만 본다. 안 하려면 []
K = 1                      # 시연 하나에 겉모습 몇 개(2 면 시간 두 배)
SETS = ["train", "held"]   # held = 학습에서 뺀 시험용 12개(열린 고리 채점용 '실사 같은 시험 화면')
PILOT_STEPS_TEST = None    # 시험 묶음에서 ep011 을 이 단계 수로 한 번 더(속도·품질 비교). 10-24 에 20단계를 재 봐서(2.77분, 10%) 이제 안 함
SHOW = True                # 7번 셀에서 사진을 셀에 띄울지(Claude 가 MCP 로 돌릴 땐 False — 큰 출력이 연결을 끊음)
BATCH = 40                 # 프로세스 하나에 작업 몇 개(묶음마다 모델 올리기·첫 영상 준비 약 4분)
MAX_HOURS = 20             # 이 시간이 지나면 새 묶음을 시작하지 않음(Colab 세션 한도 전에 깔끔히 멈추기)
RETRY_FAILED = False       # True 면 두 번 실패해 건너뛴 작업도 다시 해 본다
SHARD = None               # 런타임 여러 개로 나눌 때 (k, n): 작업 목록의 k 번째부터 n 개마다 하나씩(10-24). 다 끝나면 None 으로 한 번 더 돌려 빠진 것 확인
DRIVE_DIR = "/content/drive/MyDrive/cutting-vla/cosmos"
IN_DIR = DRIVE_DIR + "/dataset_inputs_nh"   # 10-24 손 없음·무광·학습 72개 판. 10-15 손 있는 판은 "/dataset_inputs"
"""

C2 = """# ── 2. Drive 연결 → 도우미·입력 풀기 → 작업 목록 ──
import importlib, shutil, sys, time, zipfile
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
code_zip = Path(IN_DIR) / "cosmos_ds_code.zip"
assert code_zip.exists(), f"{code_zip} 가 없습니다 — 로컬 outputs/cosmos_dataset_upload/ 의 zip 들을 {IN_DIR} 에 올려 주세요."
CODE = Path("/content/cosmos_ds_code")
shutil.rmtree(CODE, ignore_errors=True)
zipfile.ZipFile(code_zip).extractall(CODE)
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
import cosmos_colab as CC, looks as LK, cosmos_dataset as DS
for _m in (CC, LK, DS):
    importlib.reload(_m)
EPIS, EPMETA = DS.load_episodes(CODE / "episodes.json")
LK.HAND = EPMETA.get("hand", True)          # 손 없음 판이면 글 설명에서 손을 빼고 껍질 질감 문구를 쓴다
print("판", EPMETA.get("tag"), "손", LK.HAND, "시연", len(EPIS))
INPUTS = DS.unpack_inputs(IN_DIR)
PLAN = DS.plan(STAGE, MODEL, CONTROL, RES, STEPS, EPIS, INPUTS, LOOKS, K, SETS, PILOT_STEPS_TEST, EPMETA.get("tag", "v2"), HELD_EXTRA)
for cfg, jobs in PLAN:
    est, measured = DS.estimate_min(cfg, jobs)
    print(f"세트 {cfg['name']} ({STAGE}): 작업 {len(jobs)}개, 프레임 {sum(j['frames'] for j in jobs)}, "
          f"예상 생성 A100 {est / 60:.1f}시간 · H100 {est * DS.H100 / 60:.1f}시간({'실측 기반' if measured else '추정'}) + 묶음마다 약 4분")
    print("   ", [j["name"] for j in jobs[:10]], "…" if len(jobs) > 10 else "")"""

C3 = """# ── 3. GPU·디스크 확인 ──
G = DS.check_gpu(MODEL)
print(f"남은 디스크 {CC.disk_free_gb()}GB (모델 약 45~50GB + 결과 몇 GB)")"""

C4 = """# ── 4. Hugging Face 접근 확인(안전 필터 저장소 — 1차에 동의함. Cosmos3-Nano 는 동의 불필요) ──
TOKEN = CC.hf_token()
assert DS.check_access(TOKEN, MODEL), "사용 동의가 안 된 저장소가 있습니다(위 🔴 링크)."
"""

C5 = """# ── 5. 설치(첫 회 10~20분, 같은 런타임이면 확인만). 커밋 고정: 1·2차 시험과 같은 판 ──
if MODEL == "nano":
    INST = CC.install3(driver=G["driver"]) | {"repo": "/content/cosmos-framework"}
else:
    INST = {"py": CC.install(driver=G["driver"]), "repo": "/content/cosmos-transfer2.5"}
print(INST)"""

C6 = """# ── 6. 생성(끝난 작업은 건너뜀 → 끊기면 1~6번을 다시 돌리면 이어짐). 첫 묶음은 모델 내려받기 약 5분 ──
for cfg, jobs in PLAN:
    d = DS.prepare_ds(DRIVE_DIR, cfg, LOOKS, K, STAGE, HELD_EXTRA)
    if SHARD:
        jobs = [j for i, j in enumerate(jobs) if i % SHARD[1] == SHARD[0]]
        print(f"나눔 {SHARD}: 작업 {len(jobs)}개")
    left = DS.todo(jobs, d, retry_failed=RETRY_FAILED)
    if left:
        DS.run(cfg, left, INST, TOKEN, DRIVE_DIR, batch=BATCH, max_hours=MAX_HOURS)
print(f"남은 디스크 {CC.disk_free_gb()}GB")"""

C7 = """# ── 7. 결과 보기: 상태·점검 요약 + 사진(시뮬 | 결과 3시점). pilot 이면 겉모습마다 한 줄 ──
from IPython.display import Image, display
for cfg, jobs in PLAN:
    d = DS.ds_dir(DRIVE_DIR, cfg)
    recs = DS.summary(d, jobs)
    order = {j["name"]: i for i, j in enumerate(jobs)}
    recs = sorted(recs, key=lambda r: order.get(r["name"], 1e9))
    if STAGE == "full":     # 확인할 것(check·fail) 먼저, 그다음 겉모습마다 하나
        bad = [r for r in recs if r.get("qc", {}).get("label") in ("check", "fail")]
        seen, good = set(), []
        for r in recs:
            if r["status"] == "success" and r["look"] not in seen:
                seen.add(r["look"]); good.append(r)
        recs = bad[:10] + good
    p = DS.sheet(recs, d, d / "previews" / f"{STAGE}_{time.strftime('%m%d_%H%M')}.jpg", INPUTS)
    if p:   # SHOW=False 면 그림을 셀에 안 띄운다 — MCP 로 돌릴 때 큰 그림 출력이 연결의 1MB 한도를 넘겨 끊었다(10-24)
        print(p)
        if globals().get("SHOW", True):
            display(Image(str(p), width=1400))"""

C6S = """# ── 6s. (10-24) 이어 받으며 만들기 — 6번 대신. 로컬이 다시 그린 입력을 4개 묶음으로 올리는 동안 새로 온 시연만 풀어 돌리고,
#        다 끝나면(또는 새 입력이 WAIT_MIN 분 동안 없거나 오류가 이어지면) 요약 사진을 Drive 에 남기고 런타임을 반납한다.
# 멈추기: Drive 세트 폴더에 STOP 파일(지금 묶음이 끝난 뒤 멈춤, 반납은 안 함 — 고쳐서 다시 돌릴 때) 또는 셀 중지
import contextlib, io, traceback
WAIT_MIN = 45        # 로컬 다시 그리기는 시연 하나 약 3분 → 4개 묶음이 약 12분마다 온다
UNASSIGN = True      # 끝나면 런타임 반납(지켜보는 사람 없이 GPU 비용이 나가지 않게)
kst = lambda: time.strftime("%m-%d %H:%M", time.gmtime(time.time() + 9 * 3600))   # noqa: E731  Colab 시계는 UTC


def quiet(f, *a, **k):   # 기다리는 동안 2분마다 도는 풀기·목록 출력은 숨긴다
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


cfg = PLAN[0][0]
d = DS.prepare_ds(DRIVE_DIR, cfg, LOOKS, K, STAGE, HELD_EXTRA)
t_last, n_in, errs, why = time.time(), 0, 0, ""
while True:
    try:
        if (d / "STOP").exists():
            why, UNASSIGN = "STOP 파일(지우고 다시 돌리면 이어짐)", False
            break
        INPUTS = quiet(DS.unpack_inputs, IN_DIR)
        if len(INPUTS) > n_in:
            n_in, t_last = len(INPUTS), time.time()
        cfg, jobs = quiet(DS.plan, STAGE, MODEL, CONTROL, RES, STEPS, EPIS, INPUTS, LOOKS, K, SETS, PILOT_STEPS_TEST,
                          EPMETA.get("tag", "v2"), HELD_EXTRA)[0]
        left = quiet(DS.todo, jobs, d, retry_failed=RETRY_FAILED)
        if left:
            print(kst(), f"입력 시연 {n_in}/{len(EPIS)}, 작업 {len(jobs)}개 중 남은 {len(left)}개 시작", flush=True)
            done = DS.run(cfg, left, INST, TOKEN, DRIVE_DIR, batch=BATCH, max_hours=MAX_HOURS)
            errs = 0 if done else errs + 1          # 하나도 못 끝냈으면(모델이 안 뜸 등) 오류로 센다
            t_last = time.time()
        elif n_in >= len(EPIS):
            why = "입력이 다 왔고 남은 작업 없음"
            break
        elif time.time() - t_last > WAIT_MIN * 60:
            why = f"새 입력이 {WAIT_MIN}분 동안 없음(로컬 다시 그리기·올리기 확인)"
            break
        else:
            print(kst(), f"입력 시연 {n_in}/{len(EPIS)} — 새 입력 기다림", flush=True)
            time.sleep(120)
    except Exception:
        errs += 1
        traceback.print_exc()
        time.sleep(60)
    if errs >= 3:
        why = "오류가 3번 이어짐"
        break
print("=== 멈춤:", why, kst(), flush=True)
try:                       # 7번 셀(전체)과 같은 요약 사진 — 셀에는 안 띄우고 Drive previews/ 에만
    recs = DS.summary(d, jobs)
    bad = [r for r in recs if r.get("qc", {}).get("label") in ("check", "fail")]
    seen, good = set(), []
    for r in recs:
        if r["status"] == "success" and r["look"] not in seen:
            seen.add(r["look"]); good.append(r)
    print(DS.sheet(bad[:10] + good, d, d / "previews" / f"stream_{time.strftime('%m%d_%H%M')}.jpg", INPUTS))
except Exception:
    traceback.print_exc()
(d / "stream_end.txt").write_text(f"{kst()} {why}\\n")
if UNASSIGN:
    print("런타임 반납", kst(), flush=True)
    from google.colab import runtime
    runtime.unassign()"""

C8 = """# ── 8. (10-24) 끝나면 런타임 반납 — 쓰지 않는 GPU 에 컴퓨팅 단위가 나가지 않게. 안 되면(오류) 런타임 > 연결 해제 및 런타임 삭제 ──
import time
print("런타임 반납 시도", time.strftime("%m-%d %H:%M:%S"), flush=True)
from google.colab import runtime
runtime.unassign()"""

MD_END = """**다음(로컬)** — 자세히 `docs/cosmos_dataset.md` 3장
1. 받기: `rclone copy gdrive:cutting-vla/cosmos/dataset/<세트> data/cosmos_dataset/<세트>`
2. 자세한 점검(칼자국·칼 자리, 물체 번호 지도 사용): `qc_dataset.py --gen data/cosmos_dataset/<세트>`
3. LeRobot 데이터셋으로: `build_lerobot_cosmos.py` (10-24 2×2: 학습 `--mode cosmos`, 시험 `--split held --mode cosmos [--look_set extra]`)

**다 끝났으면: 런타임 → 런타임 연결 해제 및 삭제.**"""


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c |= {"execution_count": None, "outputs": []}
    return c


cells = [cell(MD0, "markdown"), cell(C1), cell(C2), cell(C3), cell(C4), cell(C5), cell(C6), cell(C6S), cell(C7), cell(C8), cell(MD_END, "markdown")]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": cells}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"ds{i}"
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(OUT)
