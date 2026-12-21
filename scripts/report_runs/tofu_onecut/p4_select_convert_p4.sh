#!/usr/bin/env bash
# Proposal-4 (control C0) selection, conversion and data check (p4/plan_ko.md, md5 532dfdf67b7d1be39bfc94b8dbe37483), CPU only.
# Selection: select_demos.py with IGNORE_DIG=1, the rule of the P2 demos (the pinned worktree's copy is identical to the
# tofu_policy/scripts copy that judged them). Conversion: the pinned converter (ffa310e) with P2's command
# word for word, only the list and the output differ (--list takes every listed episode; the success filter is --src's).
# Then check_p4.py: >= 170 episodes, no noise key, the same plans as the P3 demos (draw, cook knife <= 0.01 mm), across < 8 %.
set -u
R=${LOGS}/tofu_policy
D=${LOGS}/final_veg/policy_design/p4
WT=${REPO}
SF=${CONDA}/envs/simfoundry/bin/python
L=$R/envs/lerobot/bin/python
log() { echo "$(date +%T) $*"; }

RUNS=$(ls -d $R/runs_p4/c0_* 2>/dev/null | grep -v '\.log$')
[ -n "$RUNS" ] || { log "no runs_p4/c0_* folders"; exit 1; }
for r in $RUNS; do
  grep -q '^exit=0' $r.log 2>/dev/null || { log "$r did not end with exit=0: $(grep '^exit=' $r.log)"; exit 1; }
done
# the seeds must be exactly 0-179, once each (the P2 seeds)
n=$(ls $RUNS | grep -c '^ep_.*\.json$'); u=$(ls $RUNS | grep '^ep_.*\.json$' | sort -u | wc -l)
want=$(seq -f "ep_%05g.json" 0 179 | sort); have=$(ls $RUNS | grep '^ep_.*\.json$' | sort)
[ "$n" = 180 ] && [ "$u" = 180 ] && [ "$want" = "$have" ] || { log "episodes are not seeds 0-179 once each ($n files, $u distinct)"; exit 1; }
rmdir $D/ds 2>/dev/null
[ -e $D/ds ] && { log "ds exists, not overwritten"; exit 1; }
mkdir -p $D/logs $D/demos_c0
CUDA_VISIBLE_DEVICES= IGNORE_DIG=1 $SF $WT/scripts/cutting/policy/select_demos.py \
  --runs $RUNS \
  --out $D/demos_c0 --sheet $D/../figs/fig12a_c0_demo_sheet.png > $D/logs/select.log 2>&1 || { log "select failed"; exit 1; }
log "select: $(head -1 $D/logs/select.log)"
cd $WT || exit 1
date +%T > $D/logs/convert_start.txt
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$WT nice -n 5 $L scripts/cutting/policy/npz_to_lerobot.py \
  --list $D/demos_c0/accepted.txt --root $D/ds --kinds image --skip-ticks 2 --vcodec h264 --action-height log-support \
  --eps-mm 1.0 > $D/logs/convert.log 2>&1
rc=$?  # before any command substitution
echo "exit=$rc $(date +%T)" >> $D/logs/convert.log
[ $rc = 0 ] || { log "convert failed rc=$rc"; exit 1; }
log "convert: $(grep '^image ' $D/logs/convert.log)"
CUDA_VISIBLE_DEVICES= $SF $D/check_p4.py $D/demos_c0/accepted.txt $D/ds > $D/logs/check_data.out 2>&1
rc=$?
log "data check rc=$rc: $(python3 -c "import json; d=json.load(open('$D/logs/check_data.json')); print({k: d[k] for k in ('episodes', 'episodes_ok', 'noise_keys', 'draw_differs', 'cook_max_mm', 'across_ok', 'pass')}, 'across', round(d['across_c0']['share_gt2'], 4))")"
