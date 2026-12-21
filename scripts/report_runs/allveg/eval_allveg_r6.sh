#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# r4 (teammate 12-19 15:0x; teammate's independent audit allveg_merge_check_B, medium): r3 checked server_precision.json (ok, cuda) only inside
#   run_part, right after a part; after a restart next_part / cell_done / recount_cell read only eval.log's end line, so a part stopped by die 42 (FP32 or
#   CPU server) counted as finished and went into the recount and the judge. r4: (1) precision_ok <part dir> = server_precision.json ok true and device
#   cuda; every pass, before next_part / n_done / cell_done, every part of a ready policy that has its end line must be precision_ok, else STOP rc=44;
#   cell_done also requires it; recount_cell and finish() check the parts of every cell they count (an old recount file included) -> rc 44.
#   (2) the policy server's md5 is pinned (SRV_MD5 8141b257, the teammate PASS value), not only logged. (3) ready_<pol>.json must carry "proof": the
#   local copy of the training's PRECISION_PROOF_<pol>_main.json (train_allveg_r2.sh); the chain reads it before the policy's first use: basename,
#   ok true, accelerator_mixed_precision bf16, policy_type = <pol>, else STOP rc=26; its md5 goes to chain.log. Nothing else changes.
# r6 (teammate 12-19 15:0x; teammate's rule (i) after the zucchini ceiling FAIL): the wrapper is run_eval_allveg_r4.sh (caf7da61; r3 + one change in
#   ceiling_ok: an original FAIL counts as passed only with 5 repeats, PASS >= 3, under RULE_zucchini_ceiling_rep_r1_ko.md 7e6da8a6; then it prints
#   "CEILING_BASIS: original FAIL + repeats n/5 ..."). The chain logs that line per cell (cells/<pol>_<veg>.ceiling.out keeps it too), so the report's
#   [사후] note has its record; an original PASS logs "ceiling basis: original PASS". Nothing else changes.
# r5 (teammate 12-19 15:1x; teammate's r4 review, advice): a recount file outlives its part folders. If a bad part folder is moved aside by hand
#   after rc 44, the cell's old recount (written from the bad part by r3, or left from before) was still used: recount_cell returns early on an
#   existing file and finish() checked only the folders that exist. r5 stops with rc 45 (stale recount: move it aside) when run_part is about to run a
#   part of a cell that already has a recount file, and when finish() finds a recount file for a cell that is not complete. Lines from teammate.
# All-vegetable policy evaluation chain, r2 (teammate, 12-18; PLAN_policy_r1_ko.md 2cdfe3fe §5, §8, addendum A 7b76a673).
# r3 (12-19 01:3x) [사후] = r2 (cc85dfc1) plus teammate's fixed rows (PLAN_demo_r1 §4, keys "<veg>_gap2" with "fix_of": "<veg>"): the wrapper is
# run_eval_allveg_r3.sh (f5066e9a; r2 with only the rows file allveg_rows_r1.json -> allveg_rows_r2.json, which keeps r1's six rows), and SmolVLA's
# --task names the vegetable as rows[key].get("fix_of") or key read from that same allveg_rows_r2.json (merge_allveg_r3.py writes the dataset's
# text with the same rule), so carrot_gap2 is evaluated with "cut the carrot on the board into 3 pieces". Keys, folders, E files and ceilings stay
# the row key. Nothing else changes.
# r2 = eval_allveg_r1.sh as teammate reviewed it (23a4b340, task check with os._exit included) plus (teammate review): judge_allveg_r2.py
# (warnings for duplicates / disagreements); when no part fits but a policy is not ready yet and the deadline has not passed, wait for it
# instead of ending (its parts may fit, SmolVLA being 0.7 x DP); the wrapper's per-chunk time limit per policy, --per-chunk-min [손] DP 120 / SmolVLA 90 (plan §8
# upper estimates 8 and 5 min/episode x 10 x 1.5; the wrapper's default 75 could cut a DP chunk, teammate A). ${SERVER} only, one evaluation at a time.
# Each part = one --seed-start chunk of teammate's run_eval_allveg_r2.sh (3b615513; r1 0d243b77 + --per-chunk-min, teammate PASS), which starts the policy server itself through
# --server-script alt_policy_server_r2.py on cuda, takes GPU_LOCK itself and refuses a busy GPU (rc 2) or < 12 GB available RAM (rc 7).
# Per cell (policy, vegetable), before its first part, the 12-10 chain's checks (alt_eval_chain_r1.sh e26405fc): --check-ceiling, --check-ckpt,
# --dry-run, compare_eval_args_r2.py against the vegetable's demonstration chunk setup.json (ALL EQUAL or stop).
# After each part: <part>/server_precision.json must say ok true and device cuda, and eval.log must end "end: 10 episodes" (else the chain stops;
# a failed part is reported before anything is fixed).
# EVAL_N (§8, once, before any outcome is read): after the first part of the first DP cell, the time from that part's "chunk 900 ... start" to the
# mtime of its 5th episode record (ep_00904.json), / 5, x 1.25 = DP minutes per episode (Isaac boot included, so on the slow side);
# SmolVLA = 0.7 x DP. finish = max(now + DP remaining, SmolVLA ready) + SmolVLA remaining, SmolVLA ready = its ready file's time if present,
# else inputs.smolvla_ready_estimate [손]. finish <= deadline -> 20 (parts 900 and 910), else 10 (part 900 only). Written to EVAL_N_DECISION_r1.txt
# (never rewritten: an existing file is read). Outcomes are never read by this script before the judge at the end.
# Order (§8): vegetables in inputs order; the next cell is that of the READY policy with fewer finished vegetables (tie: diffusion). A part starts
# only if now + 10 x its per-episode minutes <= deadline; if the chosen policy's part does not fit, the other policy's is tried; none fits -> end.
# A policy is ready when $EV/ready_<pol>.json exists: {"ckpt": ".../checkpoints/<step>/pretrained_model", "ds": "<merged dataset root>"}.
# Per finished cell: recount_eval_r3.py --mode veg (cd85bb35) -> $EV/recount/<pol>_<veg>.json. At the end: cells.json and judge_allveg_r1.py.
# usage: eval_allveg_r3.sh <inputs json>
#   inputs: {"worktree": WT, "deadline": "2026-12-20 09:00", "smolvla_ready_estimate": "YYYY-MM-DD HH:MM", "posthoc": {"zucchini": "<why>"},
#            "vegetables": [{"key": "cucumber", "e_json": E, "setup_json": <demo chunk setup.json>}, ...]}   (order = the plan's order)
# Logs: $EV/chain.log, $EV/cells/<pol>_<veg>.{ceiling,check,dry,cmp}.out, $EV/cells/<pol>_<veg>_<S>.run.out, $EV/timing.tsv.
set -u
IN=$(realpath -e -- "${1:?usage: eval_allveg_r3.sh <inputs json>}") || exit 1
AV=${LOGS}/final_veg/policy_design/allveg
EV=$AV/eval
FV=${LOGS}/onearm_dice_policy/allveg_r1
DR=${LOGS}/one_arm_elrobot/dice_runner
WRAP=$FV/run_eval_allveg_r4.sh; WRAP_MD5=caf7da61  # r6
ROWS=$FV/allveg_rows_r2.json  # r3: the rows file the wrapper r3 reads
SRV=$DR/alt_policy_server_r2.py; SRV_MD5=8141b257  # r4: pinned
CMP=$DR/compare_eval_args_r2.py
RECOUNT=${LOGS}/onearm_dice_policy/bg_diversity_team/recount_eval_r3.py; RECOUNT_MD5=cd85bb35
JUDGE=$AV/judge_allveg_r2.py
PY=${CONDA}/envs/simfoundry/bin/python
LOCK=${LOGS}/GPU_LOCK
DECISION=$EV/EVAL_N_DECISION_r1.txt
mkdir -p "$EV/cells" "$EV/recount"
L=$EV/chain.log
log() { echo "[$(date +%F_%T)] $*" | tee -a "$L"; }
die() { log "STOP rc=$1: $2"; exit "$1"; }

[ "$(md5sum "$WRAP" | cut -c1-8)" = "$WRAP_MD5" ] || die 1 "$WRAP md5 is not $WRAP_MD5"
[ "$(md5sum "$RECOUNT" | cut -c1-8)" = "$RECOUNT_MD5" ] || die 1 "$RECOUNT md5 is not $RECOUNT_MD5"
[ "$(md5sum "$SRV" | cut -c1-8)" = "$SRV_MD5" ] || die 1 "$SRV md5 is not $SRV_MD5"  # r4
read -r WT DEADLINE_S SM_EST_S < <("$PY" -I -c "
import json, sys, time
d = json.load(open(sys.argv[1]))
ts = lambda s: int(time.mktime(time.strptime(s, '%Y-%m-%d %H:%M')))
print(d['worktree'], ts(d['deadline']), ts(d['smolvla_ready_estimate']))" "$IN") || die 1 "inputs: worktree, deadline, smolvla_ready_estimate"
mapfile -t VEGS < <("$PY" -I -c "import json,sys; [print(v['key']) for v in json.load(open(sys.argv[1]))['vegetables']]" "$IN")
[ "${#VEGS[@]}" -ge 1 ] || die 1 "inputs: no vegetables"
[ -f "$ROWS" ] || die 1 "no $ROWS"
declare -A TNAME=()  # r3: the vegetable's name in the task text, rows[key].get("fix_of") or key
for v in "${VEGS[@]}"; do
  TNAME[$v]=$("$PY" -I -c "import json,sys; r=json.load(open(sys.argv[1]))['rows']; k=sys.argv[2]; print(r[k].get('fix_of') or k) if k in r else sys.exit(1)" "$ROWS" "$v") \
    || die 1 "inputs: $v is not a row of $ROWS"
done
veg_field() { "$PY" -I -c "import json,sys; print(next(v[sys.argv[3]] for v in json.load(open(sys.argv[1]))['vegetables'] if v['key'] == sys.argv[2]))" "$IN" "$1" "$2"; }
for v in "${VEGS[@]}"; do for f in e_json setup_json; do p=$(veg_field "$v" "$f") && [ -f "$p" ] || die 1 "inputs: $v $f missing ($p)"; done; done
log "chain start pid $$ inputs $IN md5 $(md5sum "$IN" | cut -c1-32) worktree $WT deadline $(date -d @"$DEADLINE_S" +%F_%R) vegetables ${VEGS[*]}"
log "rows $ROWS md5 $(md5sum "$ROWS" | cut -c1-8) task names: $(for v in "${VEGS[@]}"; do printf '%s=%s ' "$v" "${TNAME[$v]}"; done)"
log "wrapper $WRAP_MD5 server $(md5sum "$SRV" | cut -c1-8) compare $(md5sum "$CMP" | cut -c1-8) recount $RECOUNT_MD5 judge $(md5sum "$JUDGE" | cut -c1-8)"

WPID=""
trap '[ -n "$WPID" ] && kill "$WPID" 2>/dev/null' EXIT

ready() { [ -f "$EV/ready_$1.json" ]; }
rfield() { "$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$EV/ready_$1.json" "$2"; }
wrap_args() {  # <pol> <veg>: the wrapper's arguments for one cell
  local pol=$1 veg=$2
  A=("$veg" "$WT" kitchen_mesh "$(rfield "$pol" ckpt)" "$(rfield "$pol" ds)" "$(veg_field "$veg" e_json)" v5b_visual
     --device cuda --server-script "$SRV" --hf-hub-cache ${HF_HOME}/hub)
  if [ "$pol" = diffusion ]; then A+=(--server-env "PYTHONPATH=${DATA}/dp_eval_pylib_r1" --per-chunk-min 120)
  else A+=(--task "cut the ${TNAME[$veg]} on the board into 3 pieces" --n-action-steps 50 --per-chunk-min 90); fi
}
declare -A PD=()
fill_pd() {  # <pol>: the folder the wrapper names for each part (its own --check-ckpt output), once per policy: it md5s the checkpoint each call
  local v s
  [ -n "${PD[$1|${VEGS[0]}|900]:-}" ] && return 0
  check_proof "$1"  # r4
  for v in "${VEGS[@]}"; do for s in 900 910; do
    wrap_args "$1" "$v"
    PD[$1|$v|$s]=$(LC_ALL=C CUDA_VISIBLE_DEVICES= bash "$WRAP" "${A[@]}" --seed-start "$s" --check-ckpt 2>/dev/null | grep -o 'out=[^ ]*' | cut -c5-)
    [ -n "${PD[$1|$v|$s]}" ] || die 20 "$1 $v $s: the wrapper's --check-ckpt names no folder (run it by hand)"
  done; done
  log "$1 ready: $(md5sum "$EV/ready_$1.json" | cut -c1-32) ckpt $(rfield "$1" ckpt) ds $(rfield "$1" ds); part folders e.g. ${PD[$1|${VEGS[0]}|900]}"
}
part_dir() { echo "${PD[$1|$2|$3]}"; }
precision_ok() {  # r4: <part dir> -> 0 when its server_precision.json says ok true and device cuda
  "$PY" -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r.get('ok') is True and r.get('device') == 'cuda' else 1)" "$1/server_precision.json" 2>/dev/null
}
check_proof() {  # r4: <pol>: the training's precision proof named by ready_<pol>.json ("proof"), read before the policy is used
  local p
  p=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1])).get('proof') or '')" "$EV/ready_$1.json") || die 26 "$1: ready_$1.json unreadable"
  [ -n "$p" ] && [ -f "$p" ] || die 26 "$1: ready_$1.json has no \"proof\" or the file is missing ($p)"
  [ "$(basename "$p")" = "PRECISION_PROOF_$1_main.json" ] || die 26 "$1: proof $p is not PRECISION_PROOF_$1_main.json"
  "$PY" -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r.get('ok') is True and r.get('accelerator_mixed_precision') == 'bf16' and r.get('policy_type') == sys.argv[2] else 1)" "$p" "$1" \
    || die 26 "$1: proof $p is not ok / bf16 / policy_type $1"
  log "$1 training precision proof ok (bf16, $1): $p md5 $(md5sum "$p" | cut -c1-32)"
}
assert_parts_precision() {  # r4: <pol> [<veg>]: every part with its end line (of one cell, or of all the policy's cells) must be precision_ok
  local v s d vs=("${VEGS[@]}"); [ -n "${2:-}" ] && vs=("$2")
  for v in "${vs[@]}"; do for s in 900 910; do
    d=$(part_dir "$1" "$v" "$s"); [ -n "$d" ] || continue
    part_done "$d" || continue
    precision_ok "$d" || die 44 "$1 $v part $s: has its end line but server_precision.json is missing, not ok or not cuda ($d); not counted (report before anything else)"
  done; done
}
part_done() { [ -f "$1/eval.log" ] && grep -q '^end: 10 episodes of kitchen_mesh' "$1/eval.log"; }

N=""; T_DP=""
read_decision() { [ -f "$DECISION" ] && read -r N T_DP < <(grep -m1 '^DECISION' "$DECISION" | awk '{print $2, $3}'); }
read_decision
parts_of() { if [ "$N" = 10 ]; then echo 900; else echo 900 910; fi; }  # before the decision: 900, then 910 only once N = 20
cell_done() {  # <pol> <veg>
  local s d
  [ -n "$N" ] || return 1
  for s in $(parts_of); do d=$(part_dir "$1" "$2" "$s"); [ -n "$d" ] && part_done "$d" && precision_ok "$d" || return 1; done  # r4: + precision_ok
}
n_done() { local c=0 v; for v in "${VEGS[@]}"; do cell_done "$1" "$v" && c=$((c + 1)); done; echo $c; }
next_part() {  # <pol>: "<veg> <S>" of the policy's next unfinished part, empty when all its cells are done
  local v s d
  for v in "${VEGS[@]}"; do
    for s in 900 910; do
      [ "$s" = 910 ] && [ "$N" != 20 ] && continue
      d=$(part_dir "$1" "$v" "$s")
      part_done "$d" && continue
      [ -e "$d" ] && { echo "HALF $v $s $d"; return; }
      echo "$v $s"; return
    done
  done
}
min_per_ep() {  # <pol>: decided minutes per episode (x 1.25 already); empty before the decision
  [ -n "$T_DP" ] || return
  if [ "$1" = diffusion ]; then echo "$T_DP"; else awk -v t="$T_DP" 'BEGIN { printf "%.3f", 0.7 * t }'; fi
}
fits() {  # <pol>: a 10-episode part started now ends by the deadline
  local m; m=$(min_per_ep "$1"); [ -n "$m" ] || return 0
  awk -v now="$(date +%s)" -v m="$m" -v dl="$DEADLINE_S" 'BEGIN { exit !(now + 10 * m * 60 <= dl) }'
}
gpu_free() { [ ! -e "$LOCK" ] && [ -z "$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -v -i -E 'comfy|ollama')" ]; }
wait_gpu() {  # logs once per wait what holds the GPU (a previous part's server that has not exited yet shows here too), then polls
  gpu_free && return 0
  log "waiting for the GPU: lock [$(head -c 160 "$LOCK" 2>/dev/null)] apps [$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader | tr '\n' ';' | cut -c1-240)]"
  until gpu_free; do sleep 60; done
  log "GPU free"
}
LPY=${LOGS}/tofu_policy/envs/lerobot/bin/python

checked_cell() {  # <pol> <veg>: the 12-10 checks, once per cell (an existing .cmp.out with ALL EQUAL and rc 0 is not redone)
  local pol=$1 veg=$2 b=$EV/cells/$1_$2 rc
  [ -f "$b.cmp.ok" ] && return 0
  wrap_args "$pol" "$veg"
  LC_ALL=C CUDA_VISIBLE_DEVICES= bash "$WRAP" "${A[@]}" --check-ceiling > "$b.ceiling.out" 2>&1; rc=$?
  log "$pol $veg check-ceiling rc=$rc; ceiling basis: $(grep -m1 '^CEILING_BASIS' "$b.ceiling.out" || { [ $rc -eq 0 ] && echo 'original PASS' || echo 'refused'; })"; [ $rc -eq 0 ] || die 21 "$pol $veg ceiling not PASS ($(tail -1 "$b.ceiling.out" | cut -c1-160))"
  LC_ALL=C CUDA_VISIBLE_DEVICES= bash "$WRAP" "${A[@]}" --check-ckpt > "$b.check.out" 2>&1; rc=$?
  log "$pol $veg check-ckpt rc=$rc $(grep -o 'ck_md5=[0-9a-f]* dataset_match=[^ ]*' "$b.check.out")"; [ $rc -eq 0 ] || die 22 "$pol $veg check-ckpt"
  LC_ALL=C CUDA_VISIBLE_DEVICES= bash "$WRAP" "${A[@]}" --dry-run > "$b.dry.out" 2>&1; rc=$?
  log "$pol $veg dry-run rc=$rc $(grep -m1 '^SERVER_HOOK' "$b.dry.out" | cut -c1-200)"; [ $rc -eq 0 ] || die 23 "$pol $veg dry-run"
  (cd /tmp && CUDA_VISIBLE_DEVICES= "$PY" -I "$CMP" "$b.dry.out" "$(veg_field "$veg" setup_json)" "$WT") > "$b.cmp.out" 2>&1; rc=$?
  log "$pol $veg compare rc=$rc $(tail -1 "$b.cmp.out" | cut -c1-120)"; [ $rc -eq 0 ] || die 24 "$pol $veg compare"
  # os._exit below: pyarrow aborted ("terminate called without an active exception") in 3 of 30 plain exits of this check, 0 of 60 with os._exit
  if [ "$pol" = smolvla ]; then  # the wrapper does not check that --task is the text the dataset was trained with (teammate 12-18)
    CUDA_VISIBLE_DEVICES= "$LPY" -I -c "
import os, sys, pandas as pd
t = pd.read_parquet(sys.argv[1] + '/dice_base/meta/tasks.parquet')
os._exit(0 if sys.argv[2] in t.index.tolist() else 1)" "$(rfield "$pol" ds)" "cut the ${TNAME[$veg]} on the board into 3 pieces" \
      || die 25 "$pol $veg: task 'cut the ${TNAME[$veg]} on the board into 3 pieces' is not in $(rfield "$pol" ds)/dice_base/meta/tasks.parquet"
    log "$pol $veg task text found in the dataset's tasks.parquet"
  fi
  touch "$b.cmp.ok"
}

decide() {  # once, after the first DP part (diffusion, first vegetable, 900)
  local d=$1 t0 t5 per remdp20 remsm20 remdp10 remsm10 smr now f20 f10
  t0=$(grep -m1 '^chunk 900 count 10 start' "$d/eval.log" | awk '{print $6}' | tr _ ' ')
  [ -n "$t0" ] && [ -f "$d/chunk_00900/ep_00904.json" ] || die 30 "decision: no chunk start or no ep_00904.json in $d"
  t0=$(date -d "$t0" +%s); t5=$(stat -c %Y "$d/chunk_00900/ep_00904.json")
  per=$(awk -v a="$t0" -v b="$t5" 'BEGIN { printf "%.3f", (b - a) / 60 / 5 * 1.25 }')
  now=$(date +%s); smr=$SM_EST_S; local smsrc='inputs.smolvla_ready_estimate [손]'
  ready smolvla && { smr=$(stat -c %Y "$EV/ready_smolvla.json"); smsrc='ready file'; }
  # remaining episodes after this part: DP 6 x n - 10, SmolVLA 6 x n
  local nv=${#VEGS[@]}
  f20=$(awk -v now="$now" -v p="$per" -v smr="$smr" -v nv="$nv" 'BEGIN { dp = now + (nv*20-10)*p*60; s = (dp > smr ? dp : smr); printf "%d", s + nv*20*0.7*p*60 }')
  f10=$(awk -v now="$now" -v p="$per" -v smr="$smr" -v nv="$nv" 'BEGIN { dp = now + (nv*10-10)*p*60; s = (dp > smr ? dp : smr); printf "%d", s + nv*10*0.7*p*60 }')
  if [ "$f20" -le "$DEADLINE_S" ]; then N=20; else N=10; fi
  {
    echo "DECISION $N $per"
    echo "rule: PLAN_policy_r1_ko.md §8 (2cdfe3fe): first five episode times of the first DP cell, mean + 25 %; SmolVLA = 0.7 x DP; outcomes not read"
    echo "part $d"
    echo "chunk start $(date -d @"$t0" +%F_%T), ep_00904.json mtime $(date -d @"$t5" +%F_%T): $(( (t5 - t0) )) s / 5 episodes"
    echo "DP min/episode (x1.25) $per, SmolVLA $(awk -v p="$per" 'BEGIN { printf "%.3f", 0.7 * p }')"
    echo "SmolVLA ready $(date -d @"$smr" +%F_%R) ($smsrc)"
    echo "now $(date -d @"$now" +%F_%T), deadline $(date -d @"$DEADLINE_S" +%F_%R), vegetables $nv"
    echo "finish with 20: $(date -d @"$f20" +%F_%R); with 10: $(date -d @"$f10" +%F_%R)"
    [ "$N" = 10 ] && [ "$f10" -gt "$DEADLINE_S" ] && echo "10 does not fit either: parts run in the plan's order while they fit; the rest is 안 끝남"
    echo "written $(date +%F_%T) by eval_allveg_r1.sh pid $$"
  } > "$DECISION.tmp" && ( set -o noclobber; cat "$DECISION.tmp" > "$DECISION" ) || die 31 "$DECISION exists or cannot be written"
  rm -f "$DECISION.tmp"; T_DP=$per
  log "EVAL_N decided: N=$N DP ${per} min/episode, file $DECISION md5 $(md5sum "$DECISION" | cut -c1-32)"
}

run_part() {  # <pol> <veg> <S>
  local pol=$1 veg=$2 s=$3 d rc t0 out=$EV/cells/$1_$2_$3.run.out k=0
  d=$(part_dir "$pol" "$veg" "$s")
  [ -e "$EV/recount/${pol}_$veg.json" ] && die 45 "$pol $veg part $s: a recount file exists for a cell with an unfinished part (stale: move it aside)"  # r5
  while :; do
    wait_gpu
    fits "$pol" || return 5
    wrap_args "$pol" "$veg"
    t0=$(date +%s); log "$pol $veg part $s start (try $((k + 1))) -> $d"
    LC_ALL=C bash "$WRAP" "${A[@]}" --seed-start "$s" >> "$out" 2>&1 &
    WPID=$!
    ( while kill -0 "$WPID" 2>/dev/null; do  # whole-card memory while the part runs (runner + our server), for the 12 GB check
        echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | head -1)" >> "$EV/cells/$1_$2_$3.gpumem"; sleep 60; done ) &
    MPID=$!
    wait "$WPID"; rc=$?; WPID=""; kill "$MPID" 2>/dev/null; wait "$MPID" 2>/dev/null
    case $rc in
      2) [ -d "$d" ] && rmdir "$d" 2>/dev/null; log "$pol $veg part $s: GPU busy or locked at start (rc 2), waiting"; k=$((k + 1)); sleep 60; continue ;;
      7) log "$pol $veg part $s: available memory < 12 GB (rc 7), waiting"; k=$((k + 1)); sleep 300; continue ;;
    esac
    break
  done
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$pol" "$veg" "$s" "$(date -d @"$t0" +%F_%T)" "$(date +%F_%T)" "$rc" >> "$EV/timing.tsv"
  [ $rc -eq 0 ] || die 40 "$pol $veg part $s wrapper rc=$rc (see $out and $d/eval.log)"
  part_done "$d" || die 41 "$pol $veg part $s: eval.log does not end with 10 episodes"
  "$PY" -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r.get('ok') is True and r.get('device') == 'cuda' else 1)" "$d/server_precision.json" \
    || die 42 "$pol $veg part $s: server_precision.json missing, not ok or not cuda ($d)"
  log "$pol $veg part $s done; precision ok, cuda; $(grep -m1 -o '"cuda_max_allocated_mib": [0-9.]*' "$d/server_precision.json") $(grep -m1 -o '"cuda_max_reserved_mib": [0-9.]*' "$d/server_precision.json"); card peak used $(awk '{gsub(",", "", $2); if ($2 > m) m = $2} END {print m + 0}' "$EV/cells/$1_$2_$3.gpumem" 2>/dev/null) MiB of 12288"
}

recount_cell() {  # <pol> <veg>
  local o=$EV/recount/$1_$2.json dirs=() s
  assert_parts_precision "$1" "$2"  # r4: before an existing recount file is trusted, too
  [ -f "$o" ] && return 0
  for s in $(parts_of); do dirs+=("$(part_dir "$1" "$2" "$s")"); done
  CUDA_VISIBLE_DEVICES= "$PY" -I "$RECOUNT" --mode veg "$o" "${dirs[@]}" > "$o.out" 2>&1 || die 50 "recount $1 $2 failed ($o.out)"
  log "$1 $2 recount written $o md5 $(md5sum "$o" | cut -c1-32)"
}

finish() {
  local cj=$EV/cells_final.json oj=$EV/judge_final.json p v
  for p in diffusion smolvla; do  # r4: every recount file the judge will read: its parts precision_ok
    for v in "${VEGS[@]}"; do
      [ -f "$EV/recount/${p}_$v.json" ] || continue
      ready "$p" || die 44 "$p $v: a recount file exists but the policy is not ready (its parts cannot be checked)"
      fill_pd "$p"; assert_parts_precision "$p" "$v"
      cell_done "$p" "$v" || die 45 "$p $v: a recount file exists but the cell is not complete (stale: move it aside)"  # r5
    done
  done
  "$PY" -I - "$IN" "$EV" "${N:-20}" "$cj" "${VEGS[@]}" <<'PYEOF' || die 60 "cells.json"
import json, sys
from pathlib import Path
inp, ev, n, out, vegs = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5:]
cells = {p: {v: (str(ev / "recount" / f"{p}_{v}.json") if (ev / "recount" / f"{p}_{v}.json").is_file() else None) for v in vegs}
         for p in ("diffusion", "smolvla")}
if out.exists():
    sys.exit(f"{out} exists")
out.write_text(json.dumps({"n": int(n), "order": vegs, "posthoc": json.load(open(inp)).get("posthoc", {}), "cells": cells}, indent=1, ensure_ascii=False))
PYEOF
  CUDA_VISIBLE_DEVICES= "$PY" -I "$JUDGE" "$cj" "$oj" > "$EV/judge_final.out" 2>&1 || die 61 "judge failed ($EV/judge_final.out)"
  log "judge written $oj md5 $(md5sum "$oj" | cut -c1-32)"
}

while :; do
  read_decision
  if [ -z "$N" ] && ready diffusion; then fill_pd diffusion; assert_parts_precision diffusion; part_done "$(part_dir diffusion "${VEGS[0]}" 900)" && decide "$(part_dir diffusion "${VEGS[0]}" 900)"; fi  # r4: + assert (the decision's timing part too)
  cand=(); RDY=()  # one readiness snapshot per pass: a ready file written mid-pass is used in the next pass, never only half of this one
  for pol in diffusion smolvla; do ready "$pol" && RDY+=("$pol"); done
  for pol in "${RDY[@]}"; do
    fill_pd "$pol"
    assert_parts_precision "$pol"  # r4: in this shell, before next_part / n_done / cell_done
    np=$(next_part "$pol")
    case "$np" in HALF*) die 43 "$pol: a part folder exists without its end line: ${np#HALF } (report before anything else)" ;; esac
    [ -n "$np" ] && cand+=("$(n_done "$pol") $pol $np")
  done
  if [ "${#cand[@]}" -eq 0 ]; then
    if [ "${#RDY[@]}" -eq 2 ]; then log "all cells done"; break; fi
    [ "$(date +%s)" -lt "$DEADLINE_S" ] || { log "deadline: a policy never became ready"; break; }
    sleep 300; continue
  fi
  [ -n "$N" ] || [ "$(printf '%s\n' "${cand[@]}" | grep -c ' diffusion ')" -ge 1 ] || { log "waiting: the decision needs the first DP part"; sleep 300; continue; }
  # order: fewer finished vegetables first, tie -> diffusion (sort: count, then the name; "diffusion" < "smolvla")
  mapfile -t cand < <(printf '%s\n' "${cand[@]}" | sort -k1,1n -k2,2)
  [ -n "$N" ] || mapfile -t cand < <(printf '%s\n' "${cand[@]}" | grep ' diffusion ')
  ran=0
  for c in "${cand[@]}"; do
    read -r _ pol veg s <<< "$c"
    fits "$pol" || { log "$pol $veg part $s does not fit before the deadline"; continue; }
    checked_cell "$pol" "$veg"
    run_part "$pol" "$veg" "$s"; rc=$?
    [ $rc -eq 5 ] && { log "$pol $veg part $s no longer fits after waiting for the GPU"; continue; }
    ran=1
    first=$(part_dir diffusion "${VEGS[0]}" 900)  # the decision is always made from this part, also after a restart
    if [ -z "$N" ] && [ -n "$first" ] && part_done "$first"; then decide "$first"; fi
    cell_done "$pol" "$veg" && recount_cell "$pol" "$veg"
    break
  done
  if [ $ran -eq 0 ]; then
    if [ "${#RDY[@]}" -lt 2 ] && [ "$(date +%s)" -lt "$DEADLINE_S" ]; then
      [ "${NOFIT_LOGGED:-}" = 1 ] || log "no ready policy's part fits before the deadline; waiting for the other policy"
      NOFIT_LOGGED=1; sleep 300; continue
    fi
    log "no part fits before the deadline: end"; break
  fi
done
finish
log "chain end"
