#!/bin/bash
# A2 = 안 붙는 시연과 붙는 시연을 반씩 섞어 배운 정책 (2026-12-07)
#   설명: docs/FOOD_CUTTING_PROGRESS_ko.md 11절, 결과: Data/adh_results/adh_sweep/(summary.txt 의 A2 줄·'새 정책 A2 짝 비교')
#   12-07 결정: 새 시연을 만들지 않고 기존 시연(A0 안 붙음 + A1 여러 세기로 붙음)만 써서, 반반으로 시작한다.
#   (common.sh 의 ARM_R[A2](log 균등 넓은 접착, 11-28 선택안)와는 다른 것 — 그것은 쓰지 않았다.)
# 시연(새 시뮬 없음): 본 실험이 A0·A1·A1c 학습에 쓴 같은 놓임 99개(seed 0~99 중 A1 에서 버려진 58 뺌)를 한 번씩 —
#   짝수 seed 49개 → A0 시연(접착 끔, 안 붙음), 홀수 seed 50개 → A1 시연(판마다 로그정규 세기로 붙음 + 도마 내리치기 떼기).
#   그래서 시연 수·놓임은 A0·A1·A1c 와 같고, 다른 것은 '놓임마다 어느 쪽 시연을 썼나'뿐이다. 목록·판마다 세기: Data/adh_main/merged/A2/mix.json
# 학습: A0·A1·A1c 와 같음 — SmolVLA, v3 표현(train_rel.py), 배치 16, 25 에폭, 정규화 = A0·A1 공통 통계 복사, 학습 seed 1·2.
# 평가: 접착 세기 넓히기(sweep_chain.sh)와 똑같음 — L0·L060 × 놓임 1000~1004, 투명 조각 고친 코드(--hide_all_rigid_visuals 0, 결과 폴더 _vf),
#   넘기기 --handoff_rise_any 0.06, 정책 서버 CPU + --n_exec_lift 25(overrides.sh). 정리는 adh_sweep/sweep_summary.py(summary.txt 에 A2 줄·짝 비교가 붙음).
# 차례: a2_data(띄우면 바로, CPU 만, nice 19) → (WAIT_PID 체인이 끝날 때까지 기다림) → a2_smoke(40 스텝 + 서버 v3)
#       → train_A2_s1 → eval_a2_s1(10판) → train_A2_s2 → eval_a2_s2(10판) → 빠진 판 채우기 → 정리
# 시간(작성자 RTX 5060 8 GB 실측): 데이터 약 10분, 학습 seed 하나 4.2~4.7시간(초당 1.35~1.51 스텝), 평가 10판 약 1.5시간(판당 약 8.9분) → 합 약 12시간.
# 띄우기(이 파일을 쓴 호출과 다른 호출에서):
#   WAIT_PID=<먼저 돌던 체인 pid> setsid nohup bash scripts/cutting/adhesion_ablation/a2_chain.sh >> Data/adh_main/logs/a2_chain.log 2>&1 < /dev/null &
#   (학습 중 잠자기 막기는 train_local.sh 가 systemd-inhibit 로 한다. 거부되는 셸에서는 막기 없이 돌므로, 그때는 컴퓨터가 잠들지 않게 따로 설정할 것)
# 설정 바꾸기: 돌고 있을 때 이 파일을 고치지 않는다 — Data/adh_main/a2_overrides.sh 에 변수(SKIP_STAGES·SEEDS·A2_LEVELS·A2_SEEDS)를 적으면 단계·블록마다 다시 읽음.
# 멈추기: 단계 사이 = touch Data/adh_main/STOP_A2 / 바로 = pgrep -af 로 pid 를 확인해 kill <pid>
#         (체인 a2_chain.sh → 학습 train_local.sh·train_rel.py, 또는 평가 eval.sh·food_robot_episodes.py·policy_server.py).
#         pkill -f 는 다른 셸의 대기 명령줄까지 맞을 수 있어 쓰지 않는다.
# 이어 하기: 그냥 다시 띄우면 됨(단계 표시 Data/adh_main/stage_<단계>.done, 평가는 .done 건너뜀, 학습은 마지막 체크포인트에서).
# 환경 변수: LR = lerobot 0.6.1 python(시연 고르기·데이터셋·학습·서버), CS = numpy·matplotlib 가 있는 python(정리). PYB·SIMFOUNDRY_* 는 README.
set -u
cd "$(dirname "$0")/../../.."
export ADH=Data/adh_main
export SCENE="--fast3 --shift 0.01 --yaw_deg 15 --look real --tap_tick 1"   # 빠른 솔버 복사본은 SIMFOUNDRY_FAST3_PATH(README)
OUTR=outputs/adh_main
L=$ADH/logs
RES=${REP:-Data/adh_results}/adh_sweep
LR=${LR:-python}   # lerobot 0.6.1 환경의 python
CS=${CS:-python}   # numpy·matplotlib 만 있으면 됨(정리 스크립트)
mkdir -p $L $ADH/eval $OUTR $RES
OVR=$ADH/overrides.sh          # 본 실험과 같은 서버 설정(export SRV_EXTRA="--n_exec_lift 25")
OVR5=$ADH/a2_overrides.sh

# ---- 기본값(바꾸려면 OVR5)
EPOCHS=25; SAVE_EPOCHS=5; BATCH=16
A2_LEVELS="L0 L060"; A2_SEEDS="1000 1001 1002 1003 1004"
EXTRA_POLICY="--handoff_rise_any 0.06 --hide_all_rigid_visuals 0"   # sweep_chain.sh 와 같음
SEEDS="1 2"
SKIP_STAGES=""
WAIT_PID=${WAIT_PID:-}

reload() { [ -f $OVR ] && source $OVR; [ -f $OVR5 ] && source $OVR5; return 0; }
stop_check() { [ -f $ADH/STOP_A2 ] && { echo "######## STOP_A2 파일 → 끝냄 $(date '+%F %T')"; exit 0; }; reload; }
stage() {
  stop_check
  if [[ " $SKIP_STAGES " == *" $1 "* ]]; then echo "######## $1 건너뜀"; return 1; fi
  if [ -f $ADH/stage_$1.done ]; then echo "######## $1 이미 끝남"; return 1; fi
  echo "######## $1 시작 $(date '+%F %T')"
}
fin() { touch $ADH/stage_$1.done; echo "######## $1 끝 $(date '+%F %T')"; }
plan() { $LR -c "import json; print(json.load(open('$ADH/train_plan_a2.json'))['A2']['$1'])"; }
nwant() { echo $(( $(echo $A2_LEVELS | wc -w) * $(echo $A2_SEEDS | wc -w) )); }
ndone() { local n=0 lv; for lv in $A2_LEVELS; do n=$((n + $(ls $ADH/eval/A2_smolvla_s$1_vf/$lv/ep_*.done 2>/dev/null | wc -l))); done; echo $n; }
ev() {  # ev <학습 seed> — sweep_chain.sh 의 ev 와 같은 인자
  MODELS="A2_smolvla_s$1" LEVELS="$A2_LEVELS" SEED_LIST="$A2_SEEDS" CKPT_ROOT=$OUTR DEVICE=cpu ENCODING=v3 EXTRA_POLICY="$EXTRA_POLICY" \
    TAG_SUFFIX=_vf bash scripts/cutting/adhesion_ablation/eval.sh >> $L/a2_eval.log 2>&1
}
summ() {
  $CS scripts/cutting/adhesion_ablation/adh_sweep/sweep_summary.py --out_dir $RES > /dev/null 2>> $L/sweep_summary.log || echo "  (정리 실패 — $L/sweep_summary.log)"
  sed -n '/^## 새 정책 A2/,/^$/p' $RES/summary.txt | sed 's/^/    /'
}

echo "######## A2 시작 $(date '+%F %T') pid $$ WAIT_PID=${WAIT_PID:-없음}"
reload
echo "  SCENE=$SCENE SRV_EXTRA=${SRV_EXTRA:-} EXTRA_POLICY=$EXTRA_POLICY"
echo "  평가 수준 $A2_LEVELS · 놓임 $A2_SEEDS · 학습 seed $SEEDS"

# ---- 1. 시연 고르기(짝수 A0 + 홀수 A1) → v3 LeRobot → 정규화 복사·학습 계획 (CPU 만 — 접착 세기 넓히기가 도는 중에도 됨, nice 19)
if stage a2_data; then
  nice -n 19 $LR - "$ADH" <<'EOF' || { echo "!! A2 고르기 실패 → 멈춤"; exit 1; }
import collections, json, sys, time
from pathlib import Path
adh = Path(sys.argv[1])
def acc(arm):
    return {int(Path(p).stem.split("_")[1]): p for p in (adh / f"merged/{arm}/accepted.txt").read_text().split() if p}
def man(arm):
    return {e["seed"]: e for e in json.loads((adh / f"merged/{arm}/manifest.json").read_text())["episodes"]}
a0, a1, m0, m1 = acc("A0"), acc("A1"), man("A0"), man("A1")
assert set(a0) == set(a1) and len(a0) == 99, ("A0·A1 받아들인 seed 가 다름", len(a0), len(a1))
eps = []
for s in sorted(a0):
    arm, p, m = ("A0", a0[s], m0[s]) if s % 2 == 0 else ("A1", a1[s], m1[s])
    assert m.get("accepted") and Path(p).exists() and Path(p).with_suffix(".json").exists(), (arm, s)
    eps.append({"seed": s, "from": arm, "npz": p, "wet": m.get("wet"), "glued": m.get("glued"), "taps": m.get("taps"),
                "ticks_cut": m["ticks_cut"], "ticks_unstick": m["ticks_unstick"]})
tasks = {json.loads(Path(e["npz"]).with_suffix(".json").read_text()).get("task") for e in eps}
assert len(tasks) == 1, ("지시문이 섞임", tasks)
e0 = [e for e in eps if e["from"] == "A0"]
e1 = [e for e in eps if e["from"] == "A1"]
assert all(not e["glued"] and e["ticks_unstick"] == 0 for e in e0), "A0 쪽에 붙은 편·떼기가 있음"
frames = sum(e["ticks_cut"] + e["ticks_unstick"] for e in eps)
out = adh / "merged/A2"
out.mkdir(parents=True, exist_ok=True)
(out / "accepted.txt").write_text("\n".join(e["npz"] for e in eps) + "\n")
mix = {"made": time.strftime("%F %T"),
       "rule": "본 실험 A0·A1·A1c 와 같은 놓임 99개(seed 0~99, 58 뺌): 짝수 seed → A0 시연(안 붙음), 홀수 seed → A1 시연(붙음 + 떼기)",
       "decision": "12-07: 기존 시연(A0 + A1)만으로, 반반으로 시작 — docs/FOOD_CUTTING_PROGRESS_ko.md 11절",
       "n_A0": len(e0), "n_A1": len(e1), "frames_expected": frames, "task": next(iter(tasks)), "episodes": eps}
(out / "mix.json").write_text(json.dumps(mix, indent=1, ensure_ascii=False))
w = [e["wet"] for e in e1]
g = collections.Counter(e["glued"] for e in e1)
print(f"  A2 고름 {len(eps)} 판 = A0 짝수 {len(e0)} + A1 홀수 {len(e1)}, 예상 프레임 {frames} "
      f"(A0 쪽 {sum(e['ticks_cut'] for e in e0)}, A1 쪽 썰기 {sum(e['ticks_cut'] for e in e1)} + 떼기 {sum(e['ticks_unstick'] for e in e1)})")
print(f"  A1 쪽 세기 0.7 아래 {sum(x < 0.7 for x in w)} · 0.7~1.0 {sum(0.7 <= x < 1.0 for x in w)} · 1.0 이상 {sum(x >= 1.0 for x in w)}, "
      f"붙은 편 {dict(sorted(g.items()))}, 전문가가 친 횟수 합 {sum(e['taps'] or 0 for e in e1)}")
EOF
  nice -n 19 $LR scripts/cutting/adhesion_ablation/build_v2.py --src_adh $ADH --out_adh $ADH --arms A2 --encoding v3 > $L/build_v3_a2.log 2>&1 \
    || { echo "!! A2 v3 데이터셋 실패 → 멈춤"; tail -5 $L/build_v3_a2.log; exit 1; }
  grep "^\[build_v2\]" $L/build_v3_a2.log | cut -c1-250
  $LR - "$ADH" "$EPOCHS" "$SAVE_EPOCHS" "$BATCH" <<'EOF' || { echo "!! 정규화 복사·학습 계획 실패 → 멈춤"; exit 1; }
import json, math, shutil, sys
from pathlib import Path
adh, ep, sep, b = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
src = json.loads((adh / "lerobot/adh_A0/meta/stats.json").read_text())
chk = json.loads((adh / "lerobot/adh_A1/meta/stats.json").read_text())
assert src["observation.state"] == chk["observation.state"] and src["action"] == chk["action"], "A0·A1 공통 통계가 다름"
d = adh / "lerobot/adh_A2/meta"
p, bak = d / "stats.json", d / "stats.per_arm.json"
if not bak.exists():
    shutil.copy(p, bak)
s = json.loads(p.read_text())
for c in ("observation.state", "action"):
    for k, v in src[c].items():
        if k in s[c]:
            s[c][k] = v
p.write_text(json.dumps(s, indent=4))
info = json.loads((d / "info.json").read_text())
f = info["total_frames"]
mix = json.loads((adh / "merged/A2/mix.json").read_text())
assert info["total_episodes"] == len(mix["episodes"]) == 99, ("판 수", info["total_episodes"], len(mix["episodes"]))
assert f == mix["frames_expected"], ("프레임 수가 예상과 다름", f, mix["frames_expected"])
plan = {"epochs": ep, "save_epochs": sep, "batch": b,
        "A2": {"episodes": info["total_episodes"], "frames": f, "steps": int(math.ceil(f * ep / b / 100.0)) * 100,
               "save": max(100, int(round(f * sep / b / 100.0)) * 100)}}
(adh / "train_plan_a2.json").write_text(json.dumps(plan, indent=1))
print("  정규화 = A0·A1 공통 통계 복사, 학습 계획", json.dumps(plan))
EOF
  fin a2_data
fi

# ---- 2. 접착 세기 넓히기 체인이 끝날 때까지(GPU 하나에 시뮬·학습을 함께 돌리지 않음). 학습 직전에 train_local.sh 의 wait_gpu 가 한 번 더 봄
if [ -n "$WAIT_PID" ]; then
  echo "######## 접착 세기 넓히기 체인(pid $WAIT_PID)이 끝날 때까지 기다림 $(date '+%F %T')"
  while [ -r /proc/$WAIT_PID/cmdline ] && tr '\0' ' ' < /proc/$WAIT_PID/cmdline 2>/dev/null | grep -q "sweep_chain"; do
    [ -f $ADH/STOP_A2 ] && { echo "######## STOP_A2 파일 → 끝냄 $(date '+%F %T')"; exit 0; }
    sleep 60
  done
  echo "######## 기다림 끝 $(date '+%F %T')"
fi

# ---- 3. 짧은 시험: 40 스텝 학습 + 정책 서버 v3 확인
if stage a2_smoke; then
  rm -rf $OUTR/smoke_a2
  ADH=$ADH OUT_ROOT=$OUTR/smoke_a2 ARM=A2 SEED=1 STEPS=40 BATCH=$BATCH SAVE=40 ENCODING=v3 bash scripts/cutting/adhesion_ablation/train_local.sh > $L/a2_smoke_train.log 2>&1
  rc=$?
  grep -E "실행기|systemd-inhibit|train_rel|학습 끝|Traceback|Error" $L/a2_smoke_train.log | tail -6 | cut -c1-250
  [ $rc = 0 ] || { echo "!! 시험 학습 실패 → 멈춤"; exit 1; }
  grep -q "^\[train_rel\] 상대 이동 행동 적용" $L/a2_smoke_train.log || { echo "!! 상대 이동 데이터셋이 안 붙음 → 멈춤"; exit 1; }
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 $LR scripts/cutting/adhesion_ablation/server_v2_check.py --encoding v3 \
    --ckpt $OUTR/smoke_a2/A2_smolvla_s1/checkpoints/last/pretrained_model --port 6012 --every 1 > $L/a2_smoke_server.log 2>&1
  rc=$?
  tail -4 $L/a2_smoke_server.log | cut -c1-250
  { [ $rc = 0 ] && grep -q "데이터 변환 칼질 수: True" $L/a2_smoke_server.log; } || { echo "!! 서버 v3 확인 실패 → 멈춤"; exit 1; }
  fin a2_smoke
fi

# ---- 4. 학습 seed 마다: 학습 → 평가 10판(첫 답이 빨리 나오게 seed 1 평가를 seed 2 학습보다 먼저)
for sd in $SEEDS; do
  if stage train_A2_s$sd; then
    st=$(plan steps); sv=$(plan save)
    echo "  학습 A2 seed $sd: 스텝 $st, 저장 $sv 마다 (프레임 $(plan frames))"
    ADH=$ADH OUT_ROOT=$OUTR ARM=A2 SEED=$sd STEPS=$st BATCH=$BATCH SAVE=$sv ENCODING=v3 \
      bash scripts/cutting/adhesion_ablation/train_local.sh >> $OUTR/A2_smolvla_s$sd.log 2>&1
    rc=$?
    echo "  학습 A2 seed $sd 끝 코드 $rc $(date '+%F %T')"
    [ $rc = 0 ] || { echo "!! 학습 실패 → 멈춤"; exit 1; }
    fin train_A2_s$sd
  fi
  if stage eval_a2_s$sd; then
    ev $sd
    n=$(ndone $sd)
    echo "  평가 A2 seed $sd 끝 $(date '+%F %T') — 끝난 판 $n/$(nwant)"
    summ
    if [ $n -ge $(nwant) ]; then fin eval_a2_s$sd; else echo "  !! 빠진 판 있음 → 끝에 한 번 더 채움"; fi
  fi
done

# ---- 5. 빠진 판 채우기(서버가 죽는 등으로 못 끝낸 판만 — eval.sh 가 .done 있는 판은 건너뜀) → 정리
for sd in $SEEDS; do
  n=$(ndone $sd)
  if [ $n -lt $(nwant) ] && [ -f $OUTR/A2_smolvla_s$sd/checkpoints/last/pretrained_model/config.json ]; then
    stop_check
    echo "######## 빠진 판 채우기 seed $sd ($n/$(nwant)) $(date '+%F %T')"
    ev $sd
    [ $(ndone $sd) -ge $(nwant) ] && fin eval_a2_s$sd
  fi
done
echo "######## A2 정리 $(date '+%F %T')"
summ
echo "######## A2 모두 끝 $(date '+%F %T') — 정리 $RES/summary.txt"
