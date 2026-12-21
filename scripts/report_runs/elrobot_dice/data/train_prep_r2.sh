#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Automates TRAIN_RUNBOOK r6 sections 1-4 (CPU only, taskset -c 12-13, nice -n 19):
#   §1  Validate kitchen_mesh (b=0) and kitchen_p1 (b=1) final selections (and optionally run dice_select.py with --run-select)
#       -> build train_list.txt (150), holdout_list.txt (6), c2_train12_list.txt (6)
#   §2  Compute e.json via eval_episode_s.py
#   §3  Convert ds_main, ds_main_holdout, ds_c2_train12_smoke via dice_to_lerobot.py (--e-file)
#   §4  Verify all dataset invariants (episodes, frames, end_pad, episode_sources, markers, 7-col state, state std)
#       and record md5/sha256 in $RB/log/.
#
# usage:
#   train_prep_r2.sh [OPTIONS] [SEL_B0 SEL_B1]
# options:
#   --run-select          Run dice_select.py from TP_SEL_WT (floor_plane, DEMO_SHA7) on chunk_* dirs only before §1 checks.
#   --out-dir DIR         Output root (default: ${LOGS}/onearm_dice_policy/train_main).
#   --test-smoke-n N      TEST-ONLY: bypass §1 final/quota stops, build trimmed synthetic selections of N train episodes
#                         per background under $OUT_DIR/smoke_selections/ (never writes to demos/), and run real
#                         eval_episode_s.py + dice_to_lerobot.py + §4 checks. Requires --out-dir basename to contain 'smoke'.
#   --allow-dirty-wt      TEST-ONLY: skip git clean check on WT.
set -euo pipefail

WT=${TP_WT:-${REPO}}
EVAL_SHA=${TP_EVAL_SHA:-ab2b39b5a0da3c05fea4fa8e89f6efa92c641552}
SEL_WT=${TP_SEL_WT:-${REPO}}
DR=${TP_DR:-${LOGS}/one_arm_elrobot/dice_runner}
DEMOS=${TP_DEMOS:-$DR/demos}
RB=${TP_RB:-${LOGS}/onearm_dice_policy/train_main}
PY=${TP_PY:-${CONDA}/envs/simfoundry/bin/python}
LB=${TP_LB:-${LOGS}/tofu_policy/envs/lerobot/bin}
KNIFE=${TP_KNIFE:-v5b_visual}
DEMO_SHA7=${TP_DEMO_SHA7:-7b9f741}
BASE_SHA_PREFIX=${TP_BASE_SHA_PREFIX:-62ba25e0}
MIN_AVAIL_GB=${TP_MIN_AVAIL_GB:-20}
CPU_SET=${TP_CPU_SET:-12-13}

RUN_SELECT=0
TEST_SMOKE_N=0
ALLOW_DIRTY_WT=0
POSITIONAL=()

while [ $# -gt 0 ]; do
  case "$1" in
    --run-select) RUN_SELECT=1; shift ;;
    --out-dir) RB=${2:?missing --out-dir value}; shift 2 ;;
    --test-smoke-n) TEST_SMOKE_N=${2:?missing --test-smoke-n value}; shift 2 ;;
    --allow-dirty-wt) ALLOW_DIRTY_WT=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    -*)
      echo "train_prep_r1.sh: unknown option $1" >&2
      exit 1
      ;;
    *)
      POSITIONAL+=("$1"); shift ;;
  esac
done

if [ "${#POSITIONAL[@]}" -ne 0 ] && [ "${#POSITIONAL[@]}" -ne 2 ]; then
  echo "train_prep_r1.sh: pass either 0 or 2 selection paths (got ${#POSITIONAL[@]})" >&2
  exit 1
fi
if [ "$TEST_SMOKE_N" -ne 0 ]; then
  case "$TEST_SMOKE_N" in
    ''|*[!0-9]*) echo "train_prep_r1.sh: --test-smoke-n must be a positive integer (got $TEST_SMOKE_N)" >&2; exit 1 ;;
  esac
  if [ "$TEST_SMOKE_N" -lt 1 ]; then
    echo "train_prep_r1.sh: --test-smoke-n must be >= 1" >&2; exit 1
  fi
  case "$(basename -- "$RB")" in
    *smoke*) ;;
    *) echo "train_prep_r1.sh: --test-smoke-n requires --out-dir basename to contain 'smoke' (got $RB)" >&2; exit 1 ;;
  esac
  if [ "$RUN_SELECT" -eq 1 ]; then
    echo "train_prep_r1.sh: --run-select cannot be combined with --test-smoke-n" >&2; exit 1
  fi
fi

run_cpu() {
  CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c "$CPU_SET" env -u GIT_DIR "$@"
}

mkdir -p "$RB/log"
PREP_LOG="$RB/log/train_prep_r2.log"
log() {
  echo "[$(date +%F_%T)] $*" | tee -a "$PREP_LOG"
}

log "train_prep_r2 start (WT=$WT, EVAL_SHA=$EVAL_SHA, SEL_WT=$SEL_WT, RB=$RB, KNIFE=$KNIFE, CPU=$CPU_SET, test_smoke_n=$TEST_SMOKE_N)"

# §0 pre-checks
if [ "$ALLOW_DIRTY_WT" -eq 0 ]; then
  [ -d "$WT" ] || { log "STOP(§0): WT missing: $WT"; exit 4; }
  WT_SHA=$(git -C "$WT" rev-parse HEAD 2>/dev/null || true)
  [ -n "$WT_SHA" ] || { log "STOP(§0): WT is not a git repo: $WT"; exit 4; }
  if [ "$WT_SHA" != "$EVAL_SHA" ]; then
    log "STOP(§0): WT HEAD $WT_SHA != EVAL_SHA $EVAL_SHA"
    exit 4
  fi
  if [ -n "$(git -C "$WT" status --porcelain)" ]; then
    log "STOP(§0): WT is dirty: $WT"
    exit 4
  fi
  log "§0 WT clean & pinned: $WT ($WT_SHA)"
fi

AVAIL_GB=${TP_FAKE_AVAIL_GB:-$(df -BG --output=avail / | tail -n 1 | tr -dc 0-9)}
if [ -z "$AVAIL_GB" ] || [ "$AVAIL_GB" -lt "$MIN_AVAIL_GB" ]; then
  log "STOP(§0): disk avail ${AVAIL_GB:-?} GB < ${MIN_AVAIL_GB} GB"
  exit 7
fi
log "§0 disk avail: ${AVAIL_GB} GB (>= ${MIN_AVAIL_GB} GB)"

# Optional §1 dice_select.py run (only when explicitly requested after A P1 finishes)
SEL0_FROM_RUN=""
SEL1_FROM_RUN=""
if [ "$RUN_SELECT" -eq 1 ]; then
  [ -d "$SEL_WT" ] || { log "STOP(§1): SEL_WT missing: $SEL_WT"; exit 4; }
  SEL_WT_SHA=$(git -C "$SEL_WT" rev-parse HEAD 2>/dev/null || true)
  if [ -z "$SEL_WT_SHA" ] || [ "${SEL_WT_SHA:0:7}" != "$DEMO_SHA7" ]; then
    log "STOP(§1): SEL_WT HEAD ${SEL_WT_SHA:-<none>} does not start with DEMO_SHA7 $DEMO_SHA7"
    exit 4
  fi
  if [ -n "$(git -C "$SEL_WT" status --porcelain)" ]; then
    log "STOP(§1): SEL_WT is dirty: $SEL_WT"
    exit 4
  fi
  log "§1 SEL_WT clean & pinned: $SEL_WT ($SEL_WT_SHA)"
  for bg in kitchen_mesh kitchen_p1; do
    case "$bg" in
      kitchen_mesh) b=0 ;;
      kitchen_p1) b=1 ;;
    esac
    D="$DEMOS/demo_${DEMO_SHA7}_${bg}_${KNIFE}"
    [ -d "$D" ] || { log "STOP(§1): demo dir missing: $D"; exit 6; }
    dirs=()
    for d in "$D"/chunk_*; do [ -d "$d" ] && dirs+=("$d"); done
    [ "${#dirs[@]}" -gt 0 ] || { log "STOP(§1): no chunk_* directories in $D"; exit 6; }
    n_safety_log=$(find "$D" -maxdepth 1 -type f -name 'chunk_*.safety.log' | wc -l)
    log "§1 $bg: chunk_dirs=${#dirs[@]} safety_logs=$n_safety_log"
    (cd "$SEL_WT" && run_cpu "$PY" scripts/cutting/policy/dice_select.py \
      --board-gap-mm -1.0 --knife "$KNIFE" --background-index "$b" "$D/selection" "${dirs[@]}") \
      2>&1 | tee "$RB/log/select_${bg}.log"
    sel_out=$(tail -n 1 "$RB/log/select_${bg}.log")
    [ -f "$sel_out" ] || { log "STOP(§1): dice_select.py did not output a selection file for $bg (last line: $sel_out)"; exit 6; }
    if [ "$bg" = "kitchen_mesh" ]; then SEL0_FROM_RUN="$sel_out"; else SEL1_FROM_RUN="$sel_out"; fi
  done
fi

# Resolve SEL0 (kitchen_mesh) and SEL1 (kitchen_p1)
latest_sel() {
  local d="$1"
  [ -d "$d/selection" ] || return 0
  find "$d/selection" -maxdepth 1 -type f -name 'selection_*.json' 2>/dev/null | sort | tail -n 1
}

if [ "${#POSITIONAL[@]}" -eq 2 ]; then
  SEL0=${POSITIONAL[0]}
  SEL1=${POSITIONAL[1]}
elif [ "$RUN_SELECT" -eq 1 ]; then
  SEL0="$SEL0_FROM_RUN"
  SEL1="$SEL1_FROM_RUN"
else
  SEL0=$(latest_sel "$DEMOS/demo_${DEMO_SHA7}_kitchen_mesh_${KNIFE}")
  SEL1=$(latest_sel "$DEMOS/demo_${DEMO_SHA7}_kitchen_p1_${KNIFE}")
fi
[ -f "${SEL0:-}" ] || { log "STOP(§1): missing kitchen_mesh selection: ${SEL0:-<none>}"; exit 6; }
[ -f "${SEL1:-}" ] || { log "STOP(§1): missing kitchen_p1 selection: ${SEL1:-<none>}"; exit 6; }
log "§1 selections: SEL0=$SEL0 SEL1=$SEL1"

# §1 validation (and in --test-smoke-n mode, build trimmed synthetic selections under $RB/smoke_selections/)
if [ "$TEST_SMOKE_N" -eq 0 ]; then
  run_cpu "$PY" -I - "$SEL0" "$SEL1" "$RB" "$DEMO_SHA7" <<'PYEOF' 2>&1 | tee -a "$PREP_LOG"
import json
import sys
from pathlib import Path

sel0_p, sel1_p, rb_p, demo_sha7 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
docs = []
for expected_b, p in ((0, sel0_p), (1, sel1_p)):
    doc = json.loads(p.read_text(encoding="utf-8"))
    b = doc.get("background_index")
    if b != expected_b:
        sys.exit(f"STOP(§1): {p}: background_index={b!r}, expected {expected_b}")
    status = doc.get("status")
    if status == "provisional":
        sys.exit(f"STOP(§1): {p}: status is 'provisional' (accepted={doc.get('counts', {}).get('accepted')}, train={doc.get('train_count')}, holdout={doc.get('holdout_count')})")
    if status == "final_short":
        sys.exit(f"STOP(§1): {p}: status is 'final_short' (train_count={doc.get('train_count')}, holdout_count={doc.get('holdout_count')} — report to teammate)")
    if status != "final":
        sys.exit(f"STOP(§1): {p}: unexpected status={status!r}, expected 'final'")
    if doc.get("train_count") != 75 or doc.get("holdout_count") != 3:
        sys.exit(f"STOP(§1): {p}: train_count={doc.get('train_count')} holdout_count={doc.get('holdout_count')} (expected 75 / 3)")
    if not doc.get("max_episode_s"):
        sys.exit(f"STOP(§1): {p}: max_episode_s is null")
    code = doc.get("code") or {}
    commit = str(code.get("commit") or "")
    if not commit:
        sys.exit(f"STOP(§1): {p}: code.commit is missing")
    if commit[:7] != demo_sha7:
        sys.exit(f"STOP(§1): {p}: code.commit={commit!r} prefix {commit[:7]!r} != DEMO_SHA7 {demo_sha7!r}")
    if code.get("dirty") is not False:
        sys.exit(f"STOP(§1): {p}: code.dirty is {code.get('dirty')!r}, expected False")
    # Matching accepted_<time>.txt and holdout_<time>.txt
    name = p.name
    if not (name.startswith("selection_") and name.endswith(".json")):
        sys.exit(f"STOP(§1): {p}: unexpected filename (expected selection_<time>.json)")
    stamp = name[len("selection_"):-len(".json")]
    acc_txt = p.parent / f"accepted_{stamp}.txt"
    ho_txt = p.parent / f"holdout_{stamp}.txt"
    if not acc_txt.is_file():
        sys.exit(f"STOP(§1): missing {acc_txt}")
    if not ho_txt.is_file():
        sys.exit(f"STOP(§1): missing {ho_txt}")
    acc_lines = [ln.strip() for ln in acc_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_lines = [ln.strip() for ln in ho_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(acc_lines) != 75:
        sys.exit(f"STOP(§1): {acc_txt} has {len(acc_lines)} lines, expected 75")
    if len(ho_lines) != 3:
        sys.exit(f"STOP(§1): {ho_txt} has {len(ho_lines)} lines, expected 3")
    ratio = doc.get("acceptance_ratio")
    if ratio is not None and ratio < 0.7:
        print(f"WARN(§1): {p} acceptance_ratio={ratio:.4f} < 0.7 (proceeding per r6 §1)")
    docs.append((p, doc, acc_lines, ho_lines))

# Cross-selection agreement: commit, eval_rule_r10_md5
c0, c1 = docs[0][1]["code"]["commit"], docs[1][1]["code"]["commit"]
if c0 != c1:
    sys.exit(f"STOP(§1): code.commit mismatch: {c0} vs {c1}")
r0, r1 = docs[0][1].get("eval_rule_r10_md5"), docs[1][1].get("eval_rule_r10_md5")
if not r0 or r0 != r1:
    sys.exit(f"STOP(§1): eval_rule_r10_md5 mismatch: {r0!r} vs {r1!r}")

# Check ALL chunk setup.json across both demo dirs (and all referenced episodes) for floor_plane_visible.value==False and skybox.mode=='og'
setup_paths = set()
for p, doc, _, _ in docs:
    demo_dir = p.parent.parent
    for sp in sorted(demo_dir.glob("chunk_*/setup.json")):
        setup_paths.add(sp)
    for row in doc.get("rows", []):
        ep = row.get("episode_json")
        if ep:
            setup_paths.add(Path(ep).parent / "setup.json")
if not setup_paths:
    sys.exit("STOP(§1): no chunk setup.json files found")
for sp in sorted(setup_paths):
    if not sp.is_file():
        sys.exit(f"STOP(§1): missing setup.json: {sp}")
    sd = json.loads(sp.read_text(encoding="utf-8"))
    fpv = sd.get("floor_plane_visible")
    fpv_val = fpv.get("value") if isinstance(fpv, dict) else None
    sky = sd.get("skybox")
    sky_mode = sky.get("mode") if isinstance(sky, dict) else None
    if fpv_val is not False:
        sys.exit(f"STOP(§1): {sp}: floor_plane_visible.value={fpv_val!r}, expected False")
    if sky_mode != "og":
        sys.exit(f"STOP(§1): {sp}: skybox.mode={sky_mode!r}, expected 'og'")

train_list = docs[0][2] + docs[1][2]
holdout_list = docs[0][3] + docs[1][3]
c2_list = docs[0][2][:3] + docs[1][2][:3]
(rb_p / "train_list.txt").write_text("\n".join(train_list) + "\n", encoding="utf-8")
(rb_p / "holdout_list.txt").write_text("\n".join(holdout_list) + "\n", encoding="utf-8")
(rb_p / "c2_train12_list.txt").write_text("\n".join(c2_list) + "\n", encoding="utf-8")
print(f"§1 OK: commit={c0[:7]} dirty=False rule_md5={r0} setups_checked={len(setup_paths)} train={len(train_list)} holdout={len(holdout_list)} c2={len(c2_list)}")
PYEOF
  SEL0_USE="$SEL0"
  SEL1_USE="$SEL1"
  EXPECTED_TRAIN=150
  EXPECTED_TRAIN_PER_BG=75
  EXPECTED_HOLDOUT=6
  EXPECTED_C2=6
  DS_TRAIN_NAME="ds_main"
  DS_TRAIN_EXTRA=()
else
  log "§1 TEST-SMOKE mode (--test-smoke-n $TEST_SMOKE_N): building trimmed real-data selections in $RB/smoke_selections/"
  mkdir -p "$RB/smoke_selections"
  run_cpu "$PY" -I - "$SEL0" "$SEL1" "$RB" "$TEST_SMOKE_N" "$WT" <<'PYEOF' 2>&1 | tee -a "$PREP_LOG"
import json
import sys
from pathlib import Path

sel0_p, sel1_p, rb_p, n_per_bg, wt_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
sys.path[:0] = [str(wt_p / "scripts/cutting/policy"), str(wt_p / "scripts/cutting")]
import demo_selection as DS

train_list, holdout_list, c2_list = [], [], []
for expected_b, p in ((0, sel0_p), (1, sel1_p)):
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("background_index") != expected_b:
        sys.exit(f"STOP(smoke): {p}: background_index={doc.get('background_index')}, expected {expected_b}")
    acc_train = [r for r in doc.get("rows", []) if r.get("state") == "accepted" and r.get("role") == "train"]
    acc_ho = [r for r in doc.get("rows", []) if r.get("state") == "accepted" and r.get("role") == "holdout"]
    if len(acc_train) < n_per_bg + (0 if acc_ho else 1):
        sys.exit(f"STOP(smoke): {p}: not enough accepted train rows ({len(acc_train)}) for smoke n={n_per_bg}")
    picked_train = acc_train[:n_per_bg]
    if acc_ho:
        picked_ho = acc_ho[:1]
    else:
        # provisional selection has 0 holdout rows: designate the next accepted row as holdout in the synthetic copy only
        ho_row = dict(acc_train[n_per_bg])
        ho_row["role"] = "holdout"
        picked_ho = [ho_row]
    # Recompute max_episode_s over picked_train using real npz lengths
    best = None
    for r in picked_train:
        s = DS.episode_length_s(r["npz"])
        if best is None or s > best[0]:
            best = (s, r)
    out_doc = dict(doc)
    out_doc["status"] = "final"
    out_doc["train_count"] = len(picked_train)
    out_doc["holdout_count"] = len(picked_ho)
    out_doc["max_episode_s"] = {"s": best[0], "seed": best[1]["seed"], "npz_sha256": best[1]["npz_sha256"]}
    out_doc["rows"] = picked_train + picked_ho
    out_sel = rb_p / "smoke_selections" / f"selection_b{expected_b}.json"
    out_sel.write_text(json.dumps(out_doc, indent=1) + "\n", encoding="utf-8")
    train_list.extend(r["npz"] for r in picked_train)
    holdout_list.extend(r["npz"] for r in picked_ho)
    c2_list.extend(r["npz"] for r in picked_train[:min(2, len(picked_train))])
    print(f"smoke selection b={expected_b}: {out_sel} train={len(picked_train)} holdout={len(picked_ho)} max_s={best[0]:.3f} (seed {best[1]['seed']})")

(rb_p / "train_list.txt").write_text("\n".join(train_list) + "\n", encoding="utf-8")
(rb_p / "holdout_list.txt").write_text("\n".join(holdout_list) + "\n", encoding="utf-8")
(rb_p / "c2_train12_list.txt").write_text("\n".join(c2_list) + "\n", encoding="utf-8")
PYEOF
  SEL0_USE="$RB/smoke_selections/selection_b0.json"
  SEL1_USE="$RB/smoke_selections/selection_b1.json"
  EXPECTED_TRAIN=$((TEST_SMOKE_N * 2))
  EXPECTED_TRAIN_PER_BG="$TEST_SMOKE_N"
  EXPECTED_HOLDOUT=2
  EXPECTED_C2=$(( (TEST_SMOKE_N < 2 ? TEST_SMOKE_N : 2) * 2 ))
  DS_TRAIN_NAME="ds_main_smoke"
  DS_TRAIN_EXTRA=(--smoke)
fi

md5sum "$SEL0_USE" "$SEL1_USE" | tee "$RB/log/selections.md5"

# §2 e.json
log "§2 running eval_episode_s.py -> $RB/e.json"
(cd "$WT" && run_cpu "$PY" scripts/cutting/policy/eval_episode_s.py \
  --selection "$SEL0_USE" "$SEL1_USE" --out "$RB/e.json") 2>&1 | tee "$RB/log/e.log"
sha256sum "$RB/e.json" | tee "$RB/log/e.sha256"

run_cpu "$PY" -I - "$RB/e.json" "$KNIFE" "$BASE_SHA_PREFIX" "$DEMO_SHA7" <<'PYEOF' 2>&1 | tee -a "$PREP_LOG"
import json
import sys
from pathlib import Path

ep, knife, base_pref, demo_sha7 = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
doc = json.loads(ep.read_text(encoding="utf-8"))
e_s = doc["E_s"]
ticks = doc["ticks"]
longest_s = doc["longest"]["s"]
if abs(e_s - (longest_s + 5.0)) > 1e-6:
    sys.exit(f"STOP(§2): E_s={e_s} != longest.s+5.0 ({longest_s + 5.0})")
if ticks != int(round(e_s * 10)):
    sys.exit(f"STOP(§2): ticks={ticks} != round(E_s*10)={int(round(e_s * 10))}")
c = doc.get("common") or {}
if c.get("knife") != knife:
    sys.exit(f"STOP(§2): common.knife={c.get('knife')!r}, expected {knife!r}")
if abs(float(c.get("dice_board_gap_mm")) - (-1.0)) > 1e-9:
    sys.exit(f"STOP(§2): common.dice_board_gap_mm={c.get('dice_board_gap_mm')!r}, expected -1.0")
if not str(c.get("base_sha256", "")).startswith(base_pref):
    sys.exit(f"STOP(§2): common.base_sha256={c.get('base_sha256')!r}, expected prefix {base_pref}")
e_commit = str(c.get("commit") or "")
if e_commit[:7] != demo_sha7:
    sys.exit(f"STOP(§2): common.commit={e_commit!r} prefix {e_commit[:7]!r} != DEMO_SHA7 {demo_sha7!r}")
if e_s > 40.0:
    print(f"WARN(§2): E_s={e_s} > 40.0 s (+10 s over 30.0 s reference; report to teammate)")
print(f"§2 OK: E_s={e_s} ticks={ticks} commit={e_commit[:7]} longest=b{doc['longest']['background_index']}/seed{doc['longest']['seed']}({longest_s}s) holdout_longer_than_E={len(doc.get('holdout_longer_than_E') or [])}")
PYEOF

# §3 Three datasets (CPU 12-13, 2 cores)
COMMON_CONV=(--selection "$SEL0_USE" --selection "$SEL1_USE" --variant base --e-file "$RB/e.json" --knife "$KNIFE")

log "§3 converting train dataset -> $RB/$DS_TRAIN_NAME"
(cd "$WT/scripts/cutting/policy" && run_cpu "$LB/python" dice_to_lerobot.py \
  --list "$RB/train_list.txt" --root "$RB/$DS_TRAIN_NAME" "${COMMON_CONV[@]}" "${DS_TRAIN_EXTRA[@]}") \
  2>&1 | tee "$RB/log/convert_train.log"

log "§3 converting holdout dataset -> $RB/ds_main_holdout"
(cd "$WT/scripts/cutting/policy" && run_cpu "$LB/python" dice_to_lerobot.py \
  --list "$RB/holdout_list.txt" --root "$RB/ds_main_holdout" "${COMMON_CONV[@]}" --holdout) \
  2>&1 | tee "$RB/log/convert_holdout.log"

log "§3 converting c2 smoke dataset -> $RB/ds_c2_train12_smoke"
(cd "$WT/scripts/cutting/policy" && run_cpu "$LB/python" dice_to_lerobot.py \
  --list "$RB/c2_train12_list.txt" --root "$RB/ds_c2_train12_smoke" "${COMMON_CONV[@]}" --smoke) \
  2>&1 | tee "$RB/log/convert_c2.log"

# §4 Automatic verification table
log "§4 verifying datasets"
run_cpu "$PY" -I - "$RB" "$DS_TRAIN_NAME" "$EXPECTED_TRAIN" "$EXPECTED_TRAIN_PER_BG" "$EXPECTED_HOLDOUT" "$EXPECTED_C2" "$TEST_SMOKE_N" <<'PYEOF' 2>&1 | tee -a "$PREP_LOG"
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

rb = Path(sys.argv[1])
ds_train_name = sys.argv[2]
exp_train = int(sys.argv[3])
exp_train_per_bg = int(sys.argv[4])
exp_holdout = int(sys.argv[5])
exp_c2 = int(sys.argv[6])
is_smoke = int(sys.argv[7]) != 0

e_path = rb / "e.json"
e_doc = json.loads(e_path.read_text(encoding="utf-8"))
e_sha = hashlib.sha256(e_path.read_bytes()).hexdigest()
target_ticks = int(e_doc["ticks"])
skip_ticks = 5
frames_per_ep = target_ticks - skip_ticks

STD_MIN = 1e-4

def check_one(kind, root_name, log_name, exp_eps_base, exp_role, want_smoke, want_holdout, check_bg_split):
    meta = rb / root_name / "dice_base" / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    end_pad = json.loads((meta / "end_pad.json").read_text(encoding="utf-8"))
    sources = json.loads((meta / "episode_sources.json").read_text(encoding="utf-8"))
    jstate = json.loads((meta / "elrobot_joint_state.json").read_text(encoding="utf-8"))
    has_smoke = (meta / "smoke.json").is_file()
    has_holdout = (meta / "holdout.json").is_file()

    if has_smoke != want_smoke:
        sys.exit(f"STOP(§4): {root_name}: smoke.json exists={has_smoke}, expected {want_smoke}")
    if has_holdout != want_holdout:
        sys.exit(f"STOP(§4): {root_name}: holdout.json exists={has_holdout}, expected {want_holdout}")

    left_out = 0
    if want_holdout:
        hdoc = json.loads((meta / "holdout.json").read_text(encoding="utf-8"))
        left_out = int(hdoc.get("left_out", 0))
        if left_out > 0:
            print(f"REPORT(§4): {root_name} left_out={left_out} (proceeding per decision 3)")
    exp_eps = exp_eps_base - left_out
    tot_eps = int(info["total_episodes"])
    tot_frames = int(info["total_frames"])
    if tot_eps != exp_eps:
        sys.exit(f"STOP(§4): {root_name}: total_episodes={tot_eps}, expected {exp_eps}")
    if tot_frames != exp_eps * frames_per_ep:
        sys.exit(f"STOP(§4): {root_name}: total_frames={tot_frames}, expected {exp_eps * frames_per_ep} ({exp_eps}*{frames_per_ep})")

    if end_pad.get("source") != "--e-file":
        sys.exit(f"STOP(§4): {root_name}: end_pad.source={end_pad.get('source')!r}, expected '--e-file'")
    if (end_pad.get("e_file") or {}).get("sha256") != e_sha:
        sys.exit(f"STOP(§4): {root_name}: end_pad.e_file.sha256 mismatch")
    if end_pad.get("target_ticks") != target_ticks:
        sys.exit(f"STOP(§4): {root_name}: end_pad.target_ticks={end_pad.get('target_ticks')}, expected {target_ticks}")
    if not isinstance(end_pad.get("pad_share"), (int, float)):
        sys.exit(f"STOP(§4): {root_name}: end_pad.pad_share missing/invalid")

    if len(sources) != exp_eps:
        sys.exit(f"STOP(§4): {root_name}: episode_sources len={len(sources)}, expected {exp_eps}")
    bg_counts = {}
    for idx, row in sources.items():
        if row.get("role") != exp_role:
            sys.exit(f"STOP(§4): {root_name}: episode {idx} role={row.get('role')!r}, expected {exp_role!r}")
        bg = row.get("background")
        bg_counts[bg] = bg_counts.get(bg, 0) + 1
    if check_bg_split:
        if bg_counts.get("kitchen_mesh") != exp_train_per_bg or bg_counts.get("kitchen_p1") != exp_train_per_bg:
            sys.exit(f"STOP(§4): {root_name}: background split={bg_counts}, expected {exp_train_per_bg} each")

    state_names = jstate.get("state_names") or []
    if len(state_names) != 7 or jstate.get("keep_fingers") is not False:
        sys.exit(f"STOP(§4): {root_name}: elrobot_joint_state len={len(state_names)} keep_fingers={jstate.get('keep_fingers')} (expected 7, False)")

    log_txt = (rb / "log" / log_name).read_text(encoding="utf-8")
    m = re.findall(r"state std per column:\s*(\[[^\]]+\])", log_txt)
    if not m:
        sys.exit(f"STOP(§4): {root_name}: 'state std per column' not found in {log_name}")
    stds = ast.literal_eval(m[-1])
    if len(stds) != 7:
        sys.exit(f"STOP(§4): {root_name}: state std has {len(stds)} cols, expected 7")
    near_zero = [(i, v) for i, v in enumerate(stds) if abs(float(v)) < STD_MIN]
    if near_zero:
        sys.exit(f"STOP(§4): {root_name}: near-zero state std columns (< {STD_MIN}): {near_zero}")

    print(f"§4 OK [{kind}]: eps={tot_eps} frames={tot_frames} ({frames_per_ep}/ep) pad_share={end_pad['pad_share']:.4f} bg={bg_counts} min_std={min(stds):.6f}")

check_one("train", ds_train_name, "convert_train.log", exp_train, "train", is_smoke, False, True)
check_one("holdout", "ds_main_holdout", "convert_holdout.log", exp_holdout, "holdout", False, True, False)
check_one("c2", "ds_c2_train12_smoke", "convert_c2.log", exp_c2, "train", True, False, False)
PYEOF

# Record md5 and sha256 of generated artifacts
ARTIFACTS=(
  "$RB/train_list.txt"
  "$RB/holdout_list.txt"
  "$RB/c2_train12_list.txt"
  "$RB/e.json"
  "$RB/$DS_TRAIN_NAME/dice_base/meta/info.json"
  "$RB/$DS_TRAIN_NAME/dice_base/meta/end_pad.json"
  "$RB/$DS_TRAIN_NAME/dice_base/meta/episode_sources.json"
  "$RB/$DS_TRAIN_NAME/dice_base/meta/elrobot_joint_state.json"
  "$RB/ds_main_holdout/dice_base/meta/info.json"
  "$RB/ds_main_holdout/dice_base/meta/holdout.json"
  "$RB/ds_c2_train12_smoke/dice_base/meta/info.json"
  "$RB/ds_c2_train12_smoke/dice_base/meta/smoke.json"
)
md5sum "${ARTIFACTS[@]}" > "$RB/log/prep_artifacts.md5"
sha256sum "${ARTIFACTS[@]}" > "$RB/log/prep_artifacts.sha256"
log "train_prep_r2 DONE rc=0 (hashes in $RB/log/prep_artifacts.{md5,sha256})"
