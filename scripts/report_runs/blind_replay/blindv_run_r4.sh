#!/usr/bin/env bash
# E1V blind replay of cucumber, garlic and potato_gap2 (teammate, 2026-12-20; RULE_E1V r1 20e78ecd, r2 60384c23, r3 24d15588). A copy of exp_e1_blind_r1/blind_run_r5.sh (ce483259).
# One fixed joint path per food, fed to the policy evaluation's own seeds by replay_server.py: the runner, its arguments and the judge are the policy evaluation's;
# only the server differs (it never reads the cameras).
# usage: blindv_run_r4.sh all | check     (check: every command line through the runner's CPU stub up to the simulator, no GPU, no lock)
# all: waits until the policy evaluation chain (eval_allveg_r6.sh) has ended, binds its finished parts, then per food a nominal demonstration and 3 self-replays
#   (not accepted or FAIL: the fallback path once, the accepted demonstration nearest to the centre, with its own control; FAIL again stops that food only), then the
#   foods' 20 seeds in order, then the summary.
# Kept from r5: a TERM stops the runner's scope before the lock goes; a GPU process from outside our scope makes us stop our own scope at once (finished episodes stay,
#   the unfinished seed runs again and that is not its one retry); <chunk>.server.json; a crashed or timed-out seed is run once more, then counts as a failure;
#   argcheck, served, followcheck, a run that exits 0 without a record, and a STOP file stop everything.
# Changed: (a) chain_state / wait_chain: the start waits for the chain.log line "chain end" as the last word of the last "chain start", no chain process, and
#   cells_final.json and judge_final.json, three times 60 s apart. A chain that stopped or died is said once in the log and waited for (it may be started again); never
#   started over. (b) take_lock waits while any chain process lives, so a chain started again later goes first. Disks (rule r2 section 4): / at most
#   85 % and /data at least 15 GB to start (else it waits and says so); over 90 % or under 10 GB before a run stops everything.
#   (c) ${SERVER} only, no warm-up run (that was for a server new to the scenes), no E0. (d) the pinned files (LOCK_r4.txt) are checked before and after the wait.
#   (e) a chunk's time limit is 100 min (r5: 75; the evaluation's own was 120).
#   (f) a demonstration or control process that leaves no record (a crash) is run once more, as a seed is (E1 rule r1 section 5, E1V rule r3 section 1.3).
#   (g) only a verdict leads to the fallback path: a demonstration that is "rejected" or longer than E_s, a control that says FAIL. A safety step that left no record is run once
#   more (CPU), then stops everything; so does any other answer of the tools (pending, an exception).
set -u
X=$(cd "$(dirname "$0")" && pwd); T=$X/blindv_tools_r4.py
PY=${CONDA}/envs/simfoundry/bin/python
R=${LOGS}/tofu_policy
LOCK=${LOGS}/GPU_LOCK; LOG=$X/blindv_run_r4.log; RUNS=$X/runs
EV=${LOGS}/final_veg/policy_design/allveg/eval; VEGS=(cucumber garlic potato_gap2)
export LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1; unset GIT_DIR
say() { echo "[$(date +%F_%T)] $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
tool() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c 22-23 "$PY" "$T" "$@"; }
val() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$X/conditions.json" "$1" "$2"; }
LINE=; SERVER=; UNIT=; NUNIT=0; YIELDED=; YDIR=; CLEAR=1; HOST=
case " $(hostname -I) " in *" ${IP} "*) HOST=${SERVER} ;; esac
${USER}() {  # any ${USER} job, also a script that still waits: an argument that starts with its folder (not a shell command that only mentions it), or it works there
  { grep -lzE '^${HOME}/${USER}(/|$)' /proc/[0-9]*/cmdline; find /proc -maxdepth 2 -name cwd \( -lname '${HOME}/${USER}' -o -lname '${HOME}/${USER}/*' \); } 2>/dev/null | cut -d/ -f3 | sort -un
}
unit_alive() { [ -n "$UNIT" ] && case "$(systemctl --user is-active "$UNIT.scope" 2>/dev/null)" in active|activating|deactivating) return 0 ;; *) return 1 ;; esac; }
drop_lock() {  # never while the runner's scope still has processes
  local i; if unit_alive; then systemctl --user stop "$UNIT.scope" 2>/dev/null; for i in $(seq 60); do unit_alive || break; sleep 1; done; fi
  unit_alive && { say "GPU_LOCK kept: $UNIT.scope is still running"; LINE=; return; }
  [ -n "$LINE" ] && [ "$(cat "$LOCK" 2>/dev/null)" = "$LINE" ] && rm -f "$LOCK"; LINE=
}
trap 'drop_lock; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null' EXIT
trap 'say "signal"; exit 143' TERM INT HUP
gpu_apps() { local p; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do [ -d "/proc/$p" ] || continue; ps -o args= -p "$p" 2>/dev/null | grep -q -i -E 'comfyui|ollama' || echo "$p"; done; }
foreign() { local p; ${USER}; for p in $(gpu_apps); do grep -qF "/$UNIT.scope" "/proc/$p/cgroup" 2>/dev/null || { [ -d "/proc/$p" ] && echo "$p"; }; done; }
set_aside() {  # what a yielded run left, kept under runs/yielded/N; YDIR = that folder
  local n=1; while [ -e "$RUNS/yielded/$n" ]; do n=$((n + 1)); done; YDIR=$RUNS/yielded/$n; mkdir -p "$YDIR"; [ $# = 0 ] || mv -- "$@" "$YDIR/" || stop "set aside $*"
}
scoped() {  # minutes log command...: in its own scope, in the background so that a signal to this script is handled at once; its exit code. YIELDED=1: stopped for another GPU job
  local m=$1 l=$2 rp f; shift 2; YIELDED=; NUNIT=$((NUNIT + 1)); UNIT=e1vblind-$$-$NUNIT
  timeout -k 60 $((m * 60)) systemd-run --user --scope -q --unit "$UNIT" -p MemoryMax=16G -p MemorySwapMax=0 "$@" >> "$l" 2>&1 &
  rp=$!
  while kill -0 $rp 2>/dev/null; do
    f=$(foreign)
    if [ -n "$f" ]; then
      YIELDED=1; CLEAR=4; systemctl --user kill -s KILL "$UNIT.scope"; say "YIELD to $(ps -o pid=,user=,args= -p "$(echo $f | tr ' ' ,)" 2>/dev/null | cut -c1-120 | tr '\n' ';')"; break
    fi
    sleep 3 & wait $!
  done
  wait $rp
}
chain_procs() { grep -lzE '^(.*/)?(run_)?eval_allveg_r[0-9]+\.sh$' /proc/[0-9]*/cmdline 2>/dev/null | cut -d/ -f3; }  # an argument that IS the script, not a command that mentions it
chain_state() {  # running | ended | "stopped <its last line>", from the last "chain start" on
  [ -n "$(chain_procs)" ] && { echo running; return; }
  local l; l=$(awk '/\] chain start pid / {l = ""} {l = $0} END {print l}' "$EV/chain.log" 2>/dev/null)
  case "$l" in *'] chain end') [ -s "$EV/cells_final.json" ] && [ -s "$EV/judge_final.json" ] && echo ended || echo "stopped without its final files: $l" ;; *) echo "stopped $l" ;; esac
}
wait_chain() {
  local st said= c=0
  say "waiting for the policy evaluation chain: $(chain_state)"
  while [ $c -lt 3 ]; do
    [ -e "$X/STOP" ] && stop "STOP file"
    st=$(chain_state)
    case "$st" in
      ended) c=$((c + 1)) ;;
      stopped*) c=0; [ "$st" = "$said" ] || { sleep "$POLL"; [ "$(chain_state)" = "$st" ] && { say "CHAIN NOT ENDED ($st): not started, still waiting"; said=$st; }; } ;;
      *) c=0 ;;
    esac
    [ $c -ge 3 ] || sleep "$POLL"
  done
  say "CHAIN ENDED $(tail -1 "$EV/chain.log")"
}
disk() {  # most % of /, least GB free on /data: empty when there is room
  local a u; a=$(df --output=avail -BG /data | tail -1 | tr -dc 0-9); u=$(df --output=pcent / | tail -1 | tr -dc 0-9)
  [ "${u:-100}" -le "$1" ] && [ "${a:-0}" -ge "$2" ] || echo "/ ${u} % used, /data ${a} GB free (limits $1 %, $2 GB)"
}
wait_disk() { local d w=0; while d=$(disk 85 15); [ -n "$d" ]; do [ -e "$X/STOP" ] && stop "STOP file"; [ $w = 0 ] && say "NO ROOM ($d): not started, still waiting"; w=1; sleep "$POLL"; done; }
take_lock() {  # what, minutes: waits for a free card, and no evaluation chain, then takes the lock
  local w= y c=0  # CLEAR: free checks in a row, 20 s apart (4 after a yield)
  while :; do
    [ -e "$X/STOP" ] && stop "STOP file"
    if [ ! -e "$LOCK" ] && [ -z "$(gpu_apps)" ] && [ -z "$(${USER})" ] && [ -z "$(chain_procs)" ]; then c=$((c + 1)); else c=0; fi
    if [ $c -ge $CLEAR ]; then
      local d; d=$(disk 90 10); [ -z "$d" ] || stop "no room: $d"
      LINE="teammate | E1V 눈 감은 재생 $1 | start $(date +%F_%H:%M) | max $2 min"
      ( set -o noclobber; echo "$LINE" > "$LOCK" ) 2>/dev/null && { CLEAR=1; return 0; }
      LINE=; c=0
    fi
    y="lock [$(cat "$LOCK" 2>/dev/null)] processes [$(for p in $(gpu_apps) $(${USER}) $(chain_procs); do ps -o pid=,args= -p "$p" | cut -c1-100; done | tr '\n' ';')]"
    [ "$y" = "$w" ] || [ "$y" = "lock [] processes []" ] || say "waiting for the GPU: $y"; w=$y; sleep 20  # said again when what blocks it changes
  done
}
server_json() { printf '{"server": "%s", "gpu": "%s", "start": "%s"}\n' "$HOST" "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)" "$(date +%FT%T)" > "$1.server.json"; }
runner() {  # cond out-dir minutes log args...
  local k=$1 d=$2 m=$3 l=$4 wt; shift 4; wt=$(val "$k" tree)
  [ "$(git -C "$wt" rev-parse HEAD)" = "$(val "$k" commit)" ] && [ -z "$(git -C "$wt" status --porcelain)" ] || stop "$wt is not the pinned commit, clean"
  server_json "$d"
  scoped "$m" "$l" env -C "$wt" CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
    OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$wt" "$PY" scripts/cutting/tofu_policy_episodes.py "$@" --out "$d"
}
safety() {  # cond dir
  ( cd "$(val "$1" tree)" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 16-23 nice -n 19 "$PY" scripts/cutting/safety_posthoc.py "$2" ) >> "$2.safety.log" 2>&1
}
pathf() { if [ -f "$X/paths/${1}_fallback.txt" ]; then echo "$X/paths/${1}_fallback.txt"; else echo "$X/paths/$1.txt"; fi; }  # the path in use
policy_run() {  # cond dir seed count minutes [--nominal]: the replay server and the runner; the runner's exit code in RC
  local k=$1 d=$2 s=$3 n=$4 m=$5 port npz; shift 5; npz=$(cut -d' ' -f1 "$(pathf "$k")")
  local ET; ET=$(val "$k" tree)/scripts/cutting/policy
  mapfile -t TOK < <(tool tokens "$k" policy); [ "${#TOK[@]}" -gt 40 ] || stop "tokens of $k"
  port=$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  CUDA_VISIBLE_DEVICES= taskset -c 22-23 "$PY" "$ET/replay_server.py" --episode "$npz" --port "$port" --log "$d.replay.json" > "$d.server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 120); do grep -q ': ready' "$d.server.log" && break; kill -0 $SERVER 2>/dev/null || break; sleep 0.5; done
  grep -q ': ready' "$d.server.log" || stop "the replay server of $k did not start"
  runner "$k" "$d" "$m" "$d.log" "${TOK[@]}" --policy-port "$port" --seeds "$s" "$n" "$@"; RC=$?
  sleep 2; kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; SERVER=
}
safe() {  # cond dir: the safety step, once more when an episode has no record, then stop
  safety "$1" "$2"; [ -z "$(tool nosafety "$2" 2>&1)" ] && return 0
  say "no safety record in $2: the safety step again"; safety "$1" "$2"; [ -z "$(tool nosafety "$2" 2>&1)" ] || stop "no safety record, twice: $(tool nosafety "$2" 2>&1 | tr '\n' ' ' | cut -c1-300)"
}
attempt() {  # label lock-minutes dir command...: one process, again whole when another GPU job made it yield; the command sets RC
  local what=$1 m=$2 d=$3; shift 3; [ -e "$d" ] && stop "$d exists"
  while :; do take_lock "$what" "$m"; say "$what start"; "$@"; drop_lock; say "$what exit $RC"; [ -n "$YIELDED" ] || break; set_aside "$d"*; done
}
demo_run() { mapfile -t TOK < <(tool tokens "$1" demo); [ "${#TOK[@]}" -gt 40 ] || stop "tokens of $1"; runner "$1" "$2" 15 "$2.log" "${TOK[@]}" --nominal --seeds 0 1; RC=$?; }
nominal() {  # cond: the nominal demonstration and its control; 1 and the reason in nominal_failed/ when the rule's fallback is due
  local k=$1 t d out v why="$X/nominal_failed/$1.txt"
  for t in "" _t2; do d=$RUNS/demo_$k$t; attempt "demo $k$t" 20 "$d" demo_run "$k" "$d"; ls "$d" 2>/dev/null | grep -qE '^(ep|skipped)_[0-9]{5}\.json$' && break; done
  [ -f "$d/setup.json" ] && { tool argcheck "$k" "$d" demo >> "$LOG" 2>&1 || stop "argcheck of the demo of $k"; }
  ls "$d" 2>/dev/null | grep -qE '^(ep|skipped)_[0-9]{5}\.json$' || { echo "demo: no record twice (exit $RC)" > "$why"; return 1; }
  safe "$k" "$d"; out=$(tool demo "$k" "$d" 2>&1 | tail -1)
  [ -f "$out" ] || case "$out" in
    "REFUSED: the nominal demonstration is not accepted: rejected: "* | "REFUSED: demo "*" s is longer than E_s "*) echo "demo: $out" > "$why"; return 1 ;;
    *) stop "the demonstration of $k has no verdict: $out" ;; esac
  echo "$out $(sha256sum "$out" | cut -c1-64)" > "$X/paths/$k.txt"; say "path $k: $(cat "$X/paths/$k.txt")"
  for t in "" _t2; do d=$RUNS/control_$k$t; attempt "control $k$t" 35 "$d" policy_run "$k" "$d" "$((1000 * $(val "$k" b)))" 3 30 --nominal; [ "$(neps "$d")" = 3 ] && break; done
  [ -f "$d/setup.json" ] && { tool argcheck "$k" "$d" control >> "$LOG" 2>&1 || stop "argcheck of control $k"; }
  [ "$(neps "$d")" = 3 ] || { echo "control: not three records, twice (exit $RC)" > "$why"; return 1; }
  [ $RC = 0 ] && { tool served "$k" "$d" "$d.replay.json" >> "$LOG" 2>&1 || stop "served of control $k"; }
  say "$(tool followcheck "$k" "$d" 2>&1 | tail -1)"
  safe "$k" "$d"; v=$(tool control "$k" "$d" 2>&1 | tail -1); say "$v"
  case "$v" in "PASS "*) return 0 ;; "FAIL "*) echo "control: $v" > "$why"; return 1 ;; *) stop "the control of $k has no verdict" ;; esac
}
fallback() {  # cond: the fallback path, once, and its control: "--seeds S-1 2" in three processes, the second episode of each is judged
  local k=$1 S i t d out v D=(); S=$(val "$k" fallback_seed); say "FALLBACK $k seed $S, for: $(cut -c1-300 "$X/nominal_failed/$k.txt")"
  out=$(tool fallback "$k" 2>&1 | tail -1); [ -f "$out" ] || stop "the fallback demonstration of $k: $out"
  echo "$out $(sha256sum "$out" | cut -c1-64)" > "$X/paths/${k}_fallback.txt"; say "fallback path $k: $(cat "$X/paths/${k}_fallback.txt")"
  for i in 1 2 3; do
    for t in "" _t2; do d=$RUNS/control_fb_${k}_$i$t; attempt "control_fb $k $i$t" 25 "$d" policy_run "$k" "$d" $((S - 1)) 2 20; [ "$(neps "$d")" = 2 ] && break; done
    [ -f "$d/setup.json" ] && { tool argcheck "$k" "$d" control_fb >> "$LOG" 2>&1 || stop "argcheck of $d"; }
    if [ "$(neps "$d")" = 2 ]; then [ $RC = 0 ] && { tool served "$k" "$d" "$d.replay.json" >> "$LOG" 2>&1 || stop "served of $d"; }; safe "$k" "$d"; else say "$d: no two records, twice: a failure"; mkdir -p "$d.none"; d=$d.none; fi
    D+=("$d")
  done
  v=$(tool control_fb "$k" "${D[@]}" 2>&1 | tail -1); say "$v"; case "$v" in "PASS "*) ;; "FAIL "*) echo "재생 대조를 하지 못함. nominal: $(cat "$X/nominal_failed/$k.txt") | fallback: $v" > "$X/stopped/$k.txt" ;; *) stop "the fallback control of $k has no verdict" ;; esac
}
neps() { ls "$1" 2>/dev/null | grep -c -E '^ep_[0-9]{5}\.json$'; }
after_yield() {  # chunk folder: an episode cut off while it was written goes aside; a chunk without a finished episode goes aside whole
  local b=(); [ -n "$YIELDED" ] || return 0
  set_aside; mapfile -t b < <(tool badjson "$1"); [ "${#b[@]}" = 0 ] || mv -- "${b[@]}" "$YDIR/" || stop "set aside ${b[*]}"
  [ "$(neps "$1")" -gt 0 ] || { [ ! -e "$1" ] || mv -- "$1" "$YDIR/" || stop "set aside $1"; }
}
blind() {  # cond: its 20 seeds
  local k=$1 s last n d miss v prev=-1 t=1 y=; [ -e "$X/stopped/$k.txt" ] && { say "blind $k skipped: $(cat "$X/stopped/$k.txt")"; return; }
  s=$(val "$k" first_seed); last=$((s + 19)); mkdir -p "$RUNS/blind_$k"
  while [ "$s" -le "$last" ]; do
    n=10; [ $((s + n - 1)) -gt "$last" ] && n=$((last - s + 1))
    d=$RUNS/blind_$k/chunk_$(printf %05d "$s")$([ $t = 1 ] || echo _t$t)$y; [ -e "$d" ] && stop "$d exists"
    take_lock "$k $s+$n" 110; say "blind $k $s+$n start"; policy_run "$k" "$d" "$s" "$n" 100; drop_lock; say "blind $k $s+$n exit $RC"; after_yield "$d"
    if [ -f "$d/setup.json" ]; then tool argcheck "$k" "$d" blind >> "$LOG" 2>&1 || stop "argcheck of $d"; safety "$k" "$d" & fi
    [ "$(neps "$d")" -gt 0 ] && { v=$(tool followcheck "$k" "$d" 2>&1 | tail -1); say "$v"; case "$v" in "FOLLOW OK"*) ;; *) stop "$d does not follow the path" ;; esac; }
    miss=-1; for ((i = s; i < s + n; i++)); do [ -f "$d/ep_$(printf %05d "$i").json" ] || { miss=$i; break; }; done
    if [ $miss = -1 ]; then
      [ $RC = 0 ] && { tool served "$k" "$d" "$d.replay.json" >> "$LOG" 2>&1 || stop "served of $d"; }
      s=$((s + n)); t=1; prev=-1; y=
    elif [ -n "$YIELDED" ]; then say "yielded at seed $miss: again, not its retry"; s=$miss; y=_y$(basename "$YDIR")
    elif [ $RC = 0 ]; then stop "$d exited 0 without a record of seed $miss"
    elif [ $miss = $prev ]; then say "seed $miss failed twice: counted as a failure"; echo "$k $miss" >> "$X/twice_failed.txt"; s=$((miss + 1)); t=1; prev=-1
    else say "seed $miss has no record (exit $RC): once more"; prev=$miss; s=$miss; t=2; fi
  done
}
case "${1:-}" in
check)
  for k in "${VEGS[@]}"; do for kind in demo control blind; do
    wt=$(val $k tree); mapfile -t TOK < <(tool tokens $k $([ $kind = demo ] && echo demo || echo policy))
    A=("${TOK[@]}"); [ $kind = blind ] && A+=(--policy-port 12345 --seeds "$(val $k first_seed)" 10)
    [ $kind = control ] && A+=(--policy-port 12345 --nominal --seeds 0 3); [ $kind = demo ] && A+=(--nominal --seeds 0 1)
    ( cd "$wt" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH="$wt" taskset -c 22-23 nice -n 19 "$PY" -c "
import sys; sys.path[:0] = ['tests', 'scripts/cutting']
import onearm_stub_env as OS
from onearm_generator_harness import Stop, run_to_environment
def env(configs): raise Stop()
try:
    cap = run_to_environment(OS.GEN, sys.argv[1:], name='e1v_check', environment=env); a = cap['args']
    print('CHECK OK', a.mode, a.background, 'dice', a.dice, 'E', a.episode_s, 'seeds', a.seeds, 'nominal', a.nominal, 'draw', OS.GEN.draw(a.seeds[0], a) if hasattr(OS.GEN, 'draw') else '')
except SystemExit as e: print('CHECK REFUSED:', e); sys.exit(1)
" "${A[@]}" --out "$X/check/out_${k}_$kind" 2>&1 | tail -1 | sed "s/^/$k $kind: /" ); done; done ;;
all)
  [ "$HOST" = ${SERVER} ] || { echo "not ${SERVER}: $(hostname -I)" >&2; exit 2; }
  exec 9> "$X/.run.lock"; flock -n 9 || { echo "already running" >&2; exit 2; }
  pins() { ( cd "$X" && md5sum --quiet -c LOCK_r4.txt ) >> "$LOG" 2>&1 || stop "a pinned file changed (LOCK_r4.txt)"; }
  POLL=60; pins; say "start pid $$ script $(md5sum < "$0" | cut -c1-8) tools $(md5sum < "$T" | cut -c1-8) rule $(md5sum < "$X/RULE_E1V_r3_coord_ko.md" | cut -c1-8) on $HOST"
  wait_chain; wait_disk; pins
  [ -s "$X/policies.json" ] || { v=$(tool bind 2>&1 | tail -1); say "$v"; case "$v" in BOUND*) ;; *) stop "bind" ;; esac; }
  for k in "${VEGS[@]}"; do [ -e "$X/stopped/$k.txt" ] && { say "control $k skipped: $(cat "$X/stopped/$k.txt")"; continue; }; nominal "$k" || fallback "$k"; done
  say "CONTROLS DONE; stopped: $(cd "$X/stopped" && grep -H . * 2>/dev/null | tr '\n' ';')"
  for k in "${VEGS[@]}"; do blind "$k"; done
  wait; for k in "${VEGS[@]}"; do for d in "$RUNS/blind_$k"/chunk_*/; do [ -d "$d" ] || continue; d=${d%/}; [ -z "$(tool nosafety "$d" 2>&1)" ] || { say "no safety record in $d: the safety step again"; safe "$k" "$d"; }; done; done
  say "RUNS DONE; stopped: $(cd "$X/stopped" && grep -H . * 2>/dev/null | tr '\n' ';')"
  tool summary "$X/summary_e1v_r4.json" >> "$LOG" 2>&1 || stop "summary"
  say "ALL DONE" ;;
*) echo "usage: $0 all | check" >&2; exit 1 ;;
esac
