#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Detached follow-up of the SmolVLA main training on Colab hwveg (teammate, 12-20): copy every save to ${SERVER}, and after the training write
# eval/ready_smolvla.json for eval_allveg_r6.sh. Runs outside any Claude session (the sessions stopped twice on 12-19).
# usage: fetch_smolvla_r1.sh <STEPS> <SAVE_FREQ> <give up at "YYYY-MM-DD HH:MM">
# Intermediate saves: the whole step folder (training_state too, for a resume); the previous intermediate copy is removed only after the next one is
#   verified. Final save: pretrained_model only. A save is taken only once checkpoints/last names it or a later step (lerobot moves last after saving).
# ready_smolvla.json is written only if ALL hold: log ends TRAIN-smolvla_main-DONE rc=0; no nan/inf loss or grad; last = STEPS; sha256 of every file
#   equal on the VM and here; proof ok / bf16 / smolvla; fingerprint present; the wrapper's --check-ckpt rc 0. Otherwise STOP, no ready file.
# A failed ssh is retried at the next poll. Never stops the runtime. Log: <T>/fetch_smolvla_r1.log, last line FETCH-DONE or STOP.
# TEST_* variables point the same code at the 600-step measure run (tests only).
set -u
STEPS=${1:?}; FREQ=${2:?}; GIVEUP=$(date -d "${3:?}" +%s) || exit 1
AV=${LOGS}/final_veg/policy_design/allveg
W=${LOGS}/hw_colab_allveg_20261219
FV=${LOGS}/onearm_dice_policy/allveg_r1
T=${TEST_T:-$AV/train_r1}
READY=${TEST_READY:-$AV/eval/ready_smolvla.json}
RRUN=${TEST_RRUN:-/content/out/train/smolvla_allveg}
RTAG=${TEST_RTAG:-smolvla_main}
RPROOF=${TEST_RPROOF:-/content/out/PRECISION_PROOF_smolvla_main.json}
POLL=${TEST_POLL:-240}
PY=${CONDA}/envs/simfoundry/bin/python
RLOG=/content/out/train_$RTAG.log
C=$T/ckpt/smolvla; L=$T/fetch_smolvla_r1.log
mkdir -p "$C/checkpoints" "$T/sv_run"
log() { echo "[$(date +%F_%T)] $*" >> "$L"; }
die() { log "STOP $*"; exit 1; }
SSHC="ssh -F $W/ssh_config_hwveg -o BatchMode=yes -o ConnectTimeout=200"
rem() { timeout 600 flock -w 300 "$W/locks/ssh_hwveg.lock" $SSHC hwveg "$1" < /dev/null 2>> "$T/sv_run/ssh.err"; }
get() { timeout 1800 flock -w 300 "$W/locks/ssh_hwveg.lock" rsync -a --partial -e "$SSHC" "hwveg:$1" "$2" 2>> "$T/sv_run/ssh.err"; }
# fetch <6-digit step> <subpath: . or pretrained_model>: copy and verify. 1 = connection trouble (retry), 2 = contents differ
fetch() {
  local rd=$RRUN/out/checkpoints/$1/$2 ld=$C/checkpoints/$1/$2 s=$T/sv_run/$1.sha256
  mkdir -p "$ld"
  rem "cd $rd && find . -type f | sort | xargs sha256sum" > "$s.tmp" && [ -s "$s.tmp" ] || return 1
  get "$rd/" "$ld/" || return 1
  mv "$s.tmp" "$s"
  [ -n "${TEST_TAMPER:-}" ] && echo x >> "$ld/$TEST_TAMPER"
  (cd "$ld" && sha256sum -c --quiet "$s" >> "$L" 2>&1) || return 2
  [ "$(find "$ld" -type f | wc -l)" = "$(wc -l < "$s")" ] || return 2
  log "step $1 $2 copied, $(wc -l < "$s") files sha256 equal, $(du -sh "$ld" | cut -f1)"
}
log "start pid $$ steps $STEPS save_freq $FREQ give up $3 run $RRUN"
FINAL=$(printf %06d "$STEPS"); prev=""; fails=0
while :; do
  [ "$(date +%s)" -lt "$GIVEUP" ] || die "gave up at $(date +%R): the training or the copy did not finish"
  st=$(rem "readlink $RRUN/out/checkpoints/last || echo none; tail -n 1 $RLOG | tr '\r' '\n' | tail -n 1 | cut -c1-120")
  if [ -z "$st" ]; then fails=$((fails + 1)); log "poll failed ($fails in a row)"; sleep "$POLL"; continue; fi
  fails=0; last=$(head -1 <<< "$st"); tail1=$(tail -n +2 <<< "$st"); log "last=$last | $tail1"
  case $tail1 in
    "TRAIN-$RTAG-DONE rc=0 "*) [ "$last" = "$FINAL" ] || die "training ended rc 0 but last=$last, not $FINAL"; break ;;
    "TRAIN-$RTAG-DONE"*) die "training failed: $tail1" ;;
  esac
  if [[ "$last" =~ ^[0-9]{6}$ ]] && [ "$last" != "$FINAL" ] && [ "$last" != "$prev" ]; then
    fetch "$last" .; rc=$?
    if [ $rc -eq 0 ]; then [ -n "$prev" ] && rm -rf "${C:?}/checkpoints/${prev:?}" && log "removed the older intermediate copy $prev"; prev=$last
    else log "step $last copy rc $rc, retry at the next poll"; fi
  fi
  sleep "$POLL"
done
until fetch "$FINAL" pretrained_model; do rc=$?
  [ $rc -eq 2 ] && die "final checkpoint: sha256 differs from the VM"
  [ "$(date +%s)" -lt "$GIVEUP" ] || die "gave up copying the final checkpoint"
  log "final copy failed, retry"; sleep 60
done
for f in "$RLOG" "$RPROOF" "$RRUN/out/dataset_fingerprint.json" "$RRUN/out/runtime_versions.txt"; do
  for k in 1 2 3 4 5; do get "$f" "$T/sv_run/" && break; sleep 60; done
  [ -s "$T/sv_run/$(basename "$f")" ] || die "could not copy $f"
done
[ "$(LC_ALL=C grep -aciE '(loss|grdn):(nan|inf)' "$T/sv_run/train_$RTAG.log")" = 0 ] || die "nan/inf in the training log"
cp "$T/sv_run/dataset_fingerprint.json" "$T/sv_run/runtime_versions.txt" "$C/" || die "cp"
ln -sfn "$FINAL" "$C/checkpoints/last"
PROOF=$T/PRECISION_PROOF_smolvla_main.json
[ -e "$PROOF" ] && die "$PROOF exists already"
cp "$T/sv_run/$(basename "$RPROOF")" "$PROOF" || die "cp proof"
"$PY" -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r.get('ok') is True and r.get('accelerator_mixed_precision') == 'bf16' and r.get('policy_type') == 'smolvla' else 1)" "$PROOF" || die "precision proof is not ok / bf16 / smolvla"
CK=$C/checkpoints/$FINAL/pretrained_model; DS=$AV/ds_merged_final_r1/orig
CUDA_VISIBLE_DEVICES= bash "$FV/run_eval_allveg_r4.sh" cucumber ${REPO} kitchen_mesh \
  "$CK" "$DS" "$FV/selections/cucumber_20261219_003542/E_cucumber.json" v5b_visual --device cuda \
  --server-script ${LOGS}/one_arm_elrobot/dice_runner/alt_policy_server_r2.py --hf-hub-cache ${HF_HOME}/hub \
  --task "cut the cucumber on the board into 3 pieces" --n-action-steps 50 --per-chunk-min 90 --seed-start 900 --check-ckpt > "$T/sv_run/check_ckpt.out" 2>&1 \
  || die "the wrapper refuses the checkpoint: $(tail -1 "$T/sv_run/check_ckpt.out" | cut -c1-200)"
"$PY" -I -c "
import json, os, sys
out, ck, ds, proof = sys.argv[1:]
tmp = out + '.tmp'
json.dump({'ckpt': ck, 'ds': ds, 'proof': proof}, open(tmp, 'w'), indent=1)
os.link(tmp, out)  # fails if the ready file exists
os.unlink(tmp)" "$READY" "$CK" "$DS" "$PROOF" || die "could not write $READY (exists?)"
log "ready written $READY md5 $(md5sum "$READY" | cut -c1-32); proof md5 $(md5sum "$PROOF" | cut -c1-32); versions md5 $(md5sum "$C/runtime_versions.txt" | cut -c1-32)"
log "FETCH-DONE"
