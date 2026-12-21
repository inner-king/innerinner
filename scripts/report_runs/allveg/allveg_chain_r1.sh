#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# All-vegetable demonstrations, the night's chain (teammate, 2026-12-18; DECISIONS_coord_r1_ko.md 8f22a89d item 7): after E1's GPU work
# (its log says "RUNS DONE", or its script is gone), CPU rows (allveg_rows_r1.py) -> step 0 plan-only x4 + warm-up (P=1) -> every plan clear
# -> step 1 pilots carrot, onion alone (P=1) -> step 2 the same rows' seeds 5-9 side by side (P=2) -> the timing -> step 3 potato, garlic
# pilots with P=2 when two processes gave >= 1.3x, else P=1. Any failure stops the chain (nothing else is started). STOP file honoured.
# usage: allveg_chain_r1.sh <E1 script pid>        log: allveg_chain_r1.log
set -u
X=$(cd "$(dirname "$0")" && pwd); LOG=$X/allveg_chain_r1.log; E1P=${1:?E1 pid}
E1LOG=${LOGS}/onearm_dice_policy/exp_e1_blind_r1/blind_run_r5.log
TREE=${REPO}; PY=${CONDA}/envs/simfoundry/bin/python
say() { echo "[$(date +%F_%T)] $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
say "chain start pid $$, waiting for E1 (pid $E1P) to finish its GPU work"
until grep -q 'RUNS DONE' "$E1LOG" || ! kill -0 "$E1P" 2>/dev/null; do [ -e "$X/STOP" ] && stop "STOP file"; sleep 30; done
say "E1: $(grep -E 'RUNS DONE|STOP' "$E1LOG" | tail -1 | cut -c1-160)"
[ -e "$X/allveg_rows_r1.json" ] || { (cd "$X" && CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -I allveg_rows_r1.py "$TREE") >> "$LOG" 2>&1 || stop "allveg_rows_r1.py"; }
say "rows $(md5sum < "$X/allveg_rows_r1.json" | cut -c1-8); carrot args $(md5sum < "$X/args/foodmatrix_args_carrot_jiwoo_v2_allveg_r1.txt" | cut -c1-8)"
bash "$X/allveg_run_r1.sh" "$X/jobs/step0_planonly_warmup.txt" 1 || stop "step 0 rc $?"
for v in carrot onion potato garlic; do  # the newest plan-only folder of each row: both seeds plan_clear
  d=$(ls -dt "$X"/runs/${v}_plan-only_s00000_* 2>/dev/null | head -1); [ -n "$d" ] || stop "$v: no plan-only folder"
  for s in 00000 00001; do grep -q '"plan_clear": true' "$d/plan_$s.json" 2>/dev/null && ! grep -q '"plan_clear": false' "$d/plan_$s.json" || stop "$v plan $s not clear ($d)"; done
done
say "plan-only: all four clear"
bash "$X/allveg_run_r1.sh" "$X/jobs/step1_pilot_alone.txt" 1 || stop "step 1 rc $?"
bash "$X/allveg_run_r1.sh" "$X/jobs/step2_pair_test.txt" 2 || stop "step 2 rc $?"
T=$(python3 -I - "$X/runs" <<'PYEOF'
import glob, json, sys
def walls(pat):
    w = []
    for d in sorted(glob.glob(sys.argv[1] + "/" + pat)):
        for f in sorted(glob.glob(d + "/ep_*.json")):
            if "_track" in f: continue
            w.append(json.load(open(f))["outcome"]["wall_s"])
    return w
alone = walls("carrot_episode_s00000_*") + walls("onion_episode_s00000_*")
pair = walls("carrot_episode_s00005_*") + walls("onion_episode_s00005_*")
a, p = sum(alone) / max(len(alone), 1), sum(pair) / max(len(pair), 1)
sp = 2 * a / p if p else 0
print(f"{sp:.2f} alone_mean {a:.0f} s n {len(alone)} pair_mean {p:.0f} s n {len(pair)}")
PYEOF
)
say "timing: two-process speed-up $T"
SP=${T%% *}; P3=1; python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 1.3 else 1)" "$SP" && P3=2
say "step 3 with P=$P3"
bash "$X/allveg_run_r1.sh" "$X/jobs/step3_pilots.txt" "$P3" || stop "step 3 rc $?"
say "CHAIN DONE"
