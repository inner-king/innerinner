#!/usr/bin/env bash
# r5 (12-18, teammate's review of r4, before any GPU run): a process that works in ${USER}'s top folder itself counts too; a runner that ignores TERM at its time limit is killed
#   60 s later; the wait line names what blocks the card.
# r4 (12-18, before any GPU run): the server is told by its address (${SERVER} and ${SERVER} are both called "super"), and a ${USER} script that only waits for the card counts as a
#   ${USER} job: it never shows as a GPU process, so r3 would have kept it waiting. The tools are still blind_tools_r3.py.
# r3 (12-18, before any GPU run; RULE_E1_r2_ko.md): for ${SERVER}. A GPU process from outside our scope (${USER}) makes us stop our own scope at once; finished episodes stay, the
#   unfinished seed is run again and that is not its one retry; a yielded demonstration or control is set aside whole and repeated. One warm-up run first, never judged.
#   <chunk>.server.json names the server. The E1 summary runs on ${SERVER} (the policy runs are there). Also: a chunk that died before its first episode is a crash, not a path fault.
# r2 (12-18, teammate's review of r1, rule unchanged): a TERM stops the runner's scope before the lock goes (a); ComfyUI / Ollama are told by their command line (b);
#   a run that exits 0 without a record stops everything (c); Holm over the rule's five (d) and a missing safety record stops the summary (e), both in the tools.
# E1 blind replay (teammate, 2026-12-18; RULE_E1_r1_ko.md, changed by RULE_E1_r3_ko.md). One fixed joint path per food, fed to the policy evaluation's own seeds by
# replay_server.py: the runner, its arguments and the judge are the policy evaluation's; only the server differs (it never reads the cameras).
# usage: blind_run_r5.sh all | check        (check: every command line through the runner's CPU stub up to the simulator, no GPU, no lock)
# Order: controls (a nominal demonstration + 3 self-replays per food and for E0; a FAIL stops that one only), dicing 40, E0 50 (Franka single cut), the foods 60.
# Stops everything: exit code of argcheck or served, a run that does not follow its path (followcheck), a STOP file, /data under 10 GB. A crashed or timed-out seed is run once more, then counts as a failure.
set -u
X=$(cd "$(dirname "$0")" && pwd); T=$X/blind_tools_r3.py
PY=${CONDA}/envs/simfoundry/bin/python
R=${LOGS}/tofu_policy
LOCK=${LOGS}/GPU_LOCK; LOG=$X/blind_run_r5.log; RUNS=$X/runs
export PYTHONDONTWRITEBYTECODE=1; unset GIT_DIR
say() { echo "[$(date +%F_%T)] $*" | tee -a "$LOG"; }
stop() { say "STOP: $*"; exit 1; }
tool() { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 taskset -c 22-23 "$PY" "$T" "$@"; }
val() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])" "$X/conditions.json" "$1" "$2"; }
LINE=; SERVER=; UNIT=; NUNIT=0; YIELDED=; YDIR=; CLEAR=1; HOST=
case " $(hostname -I) " in *" ${IP} "*) HOST=${SERVER} ;; *" ${IP} "*) HOST=${SERVER} ;; esac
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
  local m=$1 l=$2 rp f; shift 2; YIELDED=; NUNIT=$((NUNIT + 1)); UNIT=e1blind-$$-$NUNIT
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
take_lock() {  # what, minutes: waits for a free card, then takes the lock
  local w=0 c=0  # CLEAR: free checks in a row, 20 s apart (4 after a yield)
  while :; do
    [ -e "$X/STOP" ] && stop "STOP file"
    if [ ! -e "$LOCK" ] && [ -z "$(gpu_apps)" ] && [ -z "$(${USER})" ]; then c=$((c + 1)); else c=0; fi
    if [ $c -ge $CLEAR ]; then
      LINE="teammate | E1 눈 감은 재생 $1 | start $(date +%F_%H:%M) | max $2 min"
      ( set -o noclobber; echo "$LINE" > "$LOCK" ) 2>/dev/null && { CLEAR=1; return 0; }
      LINE=; c=0
    fi
    [ $w = 0 ] && say "waiting for the GPU: lock [$(cat "$LOCK" 2>/dev/null)] processes [$(for p in $(gpu_apps) $(${USER}); do ps -o pid=,args= -p "$p" | cut -c1-100; done | tr '\n' ';')]"; w=1; sleep 20
  done
}
server_json() { printf '{"server": "%s", "gpu": "%s", "start": "%s"}\n' "$HOST" "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)" "$(date +%FT%T)" > "$1.server.json"; }
runner() {  # cond out-dir minutes log args...
  local k=$1 d=$2 m=$3 l=$4 wt; shift 4; wt=$(val "$k" tree)
  [ "$(git -C "$wt" rev-parse HEAD)" = "$(val "$k" commit)" ] && [ -z "$(git -C "$wt" status --porcelain)" ] || stop "$wt is not the pinned commit, clean"
  [ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -ge 10 ] || stop "/data under 10 GB"
  server_json "$d"
  scoped "$m" "$l" env -C "$wt" CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
    OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH="$wt" "$PY" scripts/cutting/tofu_policy_episodes.py "$@" --out "$d"
}
safety() {  # cond dir
  ( cd "$(val "$1" tree)" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 16-23 nice -n 19 "$PY" scripts/cutting/safety_posthoc.py "$2" ) >> "$2.safety.log" 2>&1
}
policy_run() {  # cond dir seed count minutes [--nominal]: the replay server and the runner; the runner's exit code in RC
  local k=$1 d=$2 s=$3 n=$4 m=$5 port npz; shift 5; npz=$(cut -d' ' -f1 "$X/paths/$(val "$k" path).txt")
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
control() {  # cond: the food's nominal demonstration (once per path), then three self-replays
  local k=$1 p d; p=$(val "$k" path)
  if [ ! -s "$X/paths/$p.txt" ]; then
    d=$RUNS/demo_$p; [ -e "$d" ] && stop "$d exists"
    mapfile -t TOK < <(tool tokens "$p" demo); [ "${#TOK[@]}" -gt 40 ] || stop "tokens of $p"
    while :; do
      take_lock "시연 $p" 20; say "demo $p start"; runner "$p" "$d" 15 "$d.log" "${TOK[@]}" --nominal --seeds 0 1; RC=$?; drop_lock; say "demo $p exit $RC"
      [ -n "$YIELDED" ] || break; set_aside "$d"*; done
    [ $RC = 0 ] || { echo "demo exit $RC" > "$X/stopped/$p.txt"; return; }
    tool argcheck "$p" "$d" demo >> "$LOG" 2>&1 || stop "argcheck of the demo of $p"
    safety "$p" "$d"
    local out; out=$(tool demo "$p" "$d" 2>&1 | tail -1)
    [ -f "$out" ] || { echo "demo: $out" > "$X/stopped/$p.txt"; say "$p: $out"; return; }
    echo "$out $(sha256sum "$out" | cut -c1-64)" > "$X/paths/$p.txt"; say "path $p: $(cat "$X/paths/$p.txt")"
  fi
  d=$RUNS/control_$k; [ -e "$d" ] && stop "$d exists"
  while :; do
    take_lock "양성 대조 $k" 35; say "control $k start"; policy_run "$k" "$d" "$((1000 * $(val "$k" b)))" 3 30 --nominal; drop_lock; say "control $k exit $RC"
    [ -n "$YIELDED" ] || break; set_aside "$d"*; done
  [ $RC = 0 ] || { echo "control exit $RC" > "$X/stopped/$k.txt"; return; }
  tool argcheck "$k" "$d" control >> "$LOG" 2>&1 || stop "argcheck of control $k"
  tool served "$k" "$d" "$d.replay.json" >> "$LOG" 2>&1 || stop "served of control $k"
  say "$(tool followcheck "$k" "$d" e1 2>&1 | tail -1)"
  safety "$k" "$d"; local v; v=$(tool control "$k" "$d" 2>&1 | tail -1); say "$v"
  case "$v" in PASS*) ;; *) echo "$v" > "$X/stopped/$k.txt" ;; esac
}
neps() { ls "$1" 2>/dev/null | grep -c -E '^ep_[0-9]{5}\.json$'; }
after_yield() {  # chunk folder: an episode cut off while it was written goes aside; a chunk without a finished episode goes aside whole
  local b=(); [ -n "$YIELDED" ] || return 0
  set_aside; mapfile -t b < <(tool badjson "$1"); [ "${#b[@]}" = 0 ] || mv -- "${b[@]}" "$YDIR/" || stop "set aside ${b[*]}"
  [ "$(neps "$1")" -gt 0 ] || { [ ! -e "$1" ] || mv -- "$1" "$YDIR/" || stop "set aside $1"; }
}
blind() {  # cond: its 20 seeds
  local k=$1 s last n d miss v prev=-1 t=1 y=; [ -e "$X/stopped/$k.txt" ] && { say "blind $k skipped: $(cat "$X/stopped/$k.txt")"; return; }
  [ "$k" = tofu_p1 ] && [ -e "$X/stopped/tofu_mesh.txt" ] && [ ! -s "$X/paths/tofu_mesh.txt" ] && { say "blind $k skipped: no path"; return; }
  s=$(val "$k" first_seed); last=$((s + 19)); mkdir -p "$RUNS/blind_$k"
  while [ "$s" -le "$last" ]; do
    n=10; [ $((s + n - 1)) -gt "$last" ] && n=$((last - s + 1))
    d=$RUNS/blind_$k/chunk_$(printf %05d "$s")$([ $t = 1 ] || echo _t$t)$y; [ -e "$d" ] && stop "$d exists"
    take_lock "$k $s+$n" 80; say "blind $k $s+$n start"; policy_run "$k" "$d" "$s" "$n" 75; drop_lock; say "blind $k $s+$n exit $RC"; after_yield "$d"
    if [ -f "$d/setup.json" ]; then tool argcheck "$k" "$d" blind >> "$LOG" 2>&1 || stop "argcheck of $d"; safety "$k" "$d" & fi
    [ "$(neps "$d")" -gt 0 ] && { v=$(tool followcheck "$k" "$d" e1 2>&1 | tail -1); say "$v"; case "$v" in "FOLLOW OK"*) ;; *) stop "$d does not follow the path" ;; esac; }
    miss=-1; for ((i = s; i < s + n; i++)); do [ -f "$d/ep_$(printf %05d "$i").json" ] || { miss=$i; break; }; done
    if [ $miss = -1 ]; then
      [ $RC = 0 ] && { tool served "$k" "$d" "$d.replay.json" >> "$LOG" 2>&1 || stop "served of $d"; }
      s=$((s + n)); t=1; prev=-1; y=
    elif [ -n "$YIELDED" ]; then say "yielded at seed $miss: again, not its retry"; s=$miss; y=_y$(basename "$YDIR")
    elif [ $RC = 0 ]; then stop "$d exited 0 without a record of seed $miss"
    elif [ $miss = $prev ]; then say "seed $miss failed twice: counted as a failure"; s=$((miss + 1)); t=1; prev=-1
    else say "seed $miss has no record (exit $RC): once more"; prev=$miss; s=$miss; t=2; fi
  done
}
E0T=${LOGS}/twoarm/t2_v0/tree_ffa310e_control
e0_runner() {  # out minutes args...
  local d=$1 m=$2; shift 2
  [ "$(git -C $E0T rev-parse --short=7 HEAD)" = ffa310e ] && [ -z "$(git -C $E0T status --porcelain)" ] || stop "$E0T is not ffa310e, clean"
  mapfile -t TOK < <(tool e0_tokens); [ "${#TOK[@]}" -gt 15 ] || stop "tokens of e0"
  server_json "$d"
  scoped "$m" "$d.log" env -C $E0T CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=${HOME}/work/compat_libs/lib OMNIGIBSON_DATA_PATH=$R/datasets_lidar OMNIGIBSON_HEADLESS=1 \
    OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONPATH=$E0T "$PY" scripts/cutting/tofu_policy_episodes.py "$@" "${TOK[@]}" --out "$d"
}
e0_controls() {
  local d=$RUNS/demo_e0 out v; [ -e "$d" ] && stop "$d exists"
  while :; do
    take_lock "E0 시연" 15; say "demo e0 start"; e0_runner "$d" 12 --mode expert --nominal --seeds 998 2; RC=$?; drop_lock; say "demo e0 exit $RC"
    [ -n "$YIELDED" ] || break; set_aside "$d"*; done
  [ $RC = 0 ] || { echo "demo exit $RC" > "$X/stopped/e0.txt"; return; }
  tool e0_args "$d" demo >> "$LOG" 2>&1 || stop "arguments of the e0 demo"
  out=$(tool e0_demo "$d" 2>&1 | tail -1); [ -f "$out" ] || { echo "demo: $out" > "$X/stopped/e0.txt"; say "e0: $out"; return; }
  echo "$out $(sha256sum "$out" | cut -c1-64)" > "$X/paths/e0.txt"; say "path e0: $(cat "$X/paths/e0.txt")"
  d=$RUNS/control_e0; [ -e "$d" ] && stop "$d exists"
  while :; do
    take_lock "E0 양성 대조" 20; say "control e0 start"; e0_runner "$d" 15 --mode blind --blind-from "$out" --nominal --seeds 0 3; RC=$?; drop_lock; say "control e0 exit $RC"
    [ -n "$YIELDED" ] || break; set_aside "$d"*; done
  [ $RC = 0 ] || { echo "control exit $RC" > "$X/stopped/e0.txt"; return; }
  tool e0_args "$d" control >> "$LOG" 2>&1 || stop "arguments of the e0 control"
  v=$(tool e0_control "$d" 2>&1 | tail -1); say "$v"; case "$v" in PASS*) ;; *) echo "$v" > "$X/stopped/e0.txt" ;; esac
}
e0_blind() {  # seeds 1000-1049 in two processes of 25, as in October; a missing seed once more
  local s=1000 n d v miss i prev=-1 t=1 npz y=; [ -e "$X/stopped/e0.txt" ] && { say "blind e0 skipped: $(cat "$X/stopped/e0.txt")"; return; }
  npz=$(cut -d' ' -f1 "$X/paths/e0.txt"); mkdir -p "$RUNS/blind_e0"
  while [ $s -le 1049 ]; do
    n=25; [ $((s + n)) -gt 1050 ] && n=$((1050 - s)); d=$RUNS/blind_e0/chunk_$(printf %05d $s)$([ $t = 1 ] || echo _t$t)$y; [ -e "$d" ] && stop "$d exists"
    take_lock "E0 $s+$n" 50; say "blind e0 $s+$n start"; e0_runner "$d" 45 --mode blind --blind-from "$npz" --seeds $s $n; RC=$?; drop_lock; say "blind e0 $s+$n exit $RC"; after_yield "$d"
    if [ -f "$d/setup.json" ]; then
      tool e0_args "$d" blind >> "$LOG" 2>&1 || stop "arguments of $d"
      [ "$(neps "$d")" -gt 0 ] && v=$(tool followcheck e0 "$d" e0 2>&1 | tail -1) && { say "$v"; case "$v" in "FOLLOW OK"*) ;; *) echo "$v" > "$X/stopped/e0.txt"; return ;; esac; }
    fi
    miss=-1; for ((i = s; i < s + n; i++)); do [ -f "$d/ep_$(printf %05d $i).json" ] || { miss=$i; break; }; done
    if [ $miss = -1 ]; then s=$((s + n)); t=1; prev=-1; y=
    elif [ -n "$YIELDED" ]; then say "yielded at seed $miss: again, not its retry"; s=$miss; y=_y$(basename "$YDIR")
    elif [ $RC = 0 ]; then stop "$d exited 0 without a record of seed $miss"
    elif [ $miss = $prev ]; then say "seed $miss failed twice: counted as a failure"; s=$((miss + 1)); t=1; prev=-1
    else say "seed $miss has no record (exit $RC): once more"; prev=$miss; s=$miss; t=2; fi
  done
  tool e0_summary "$X/summary_e0_r1.json" >> "$LOG" 2>&1 || stop "e0 summary"; say "E0 DONE $(tail -1 "$LOG")"
}
case "${1:-}" in
check)
  for k in tofu_mesh tofu_p1 luncheon box zucchini; do for kind in demo control blind; do
    [ "$k $kind" = "tofu_p1 demo" ] && continue
    wt=$(val $k tree); mapfile -t TOK < <(tool tokens $k $([ $kind = demo ] && echo demo || echo policy))
    A=("${TOK[@]}"); [ $kind = blind ] && A+=(--policy-port 12345 --seeds "$(val $k first_seed)" 10)
    [ $kind = control ] && A+=(--policy-port 12345 --nominal --seeds 0 3); [ $kind = demo ] && A+=(--nominal --seeds 0 1)
    ( cd "$wt" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH="$wt" taskset -c 22-23 nice -n 19 "$PY" -c "
import sys; sys.path[:0] = ['tests', 'scripts/cutting']
import onearm_stub_env as OS
from onearm_generator_harness import Stop, run_to_environment
def env(configs): raise Stop()
try:
    cap = run_to_environment(OS.GEN, sys.argv[1:], name='e1_check', environment=env); a = cap['args']
    print('CHECK OK', a.mode, a.background, 'dice', a.dice, 'E', a.episode_s, 'seeds', a.seeds, 'nominal', a.nominal, 'draw', OS.GEN.draw(a.seeds[0], a) if hasattr(OS.GEN, 'draw') else '')
except SystemExit as e: print('CHECK REFUSED:', e); sys.exit(1)
" "${A[@]}" --out "$X/check/out_${k}_$kind" 2>&1 | tail -1 | sed "s/^/$k $kind: /" ); done; done ;;
all)
  [ -n "$HOST" ] || { echo "unknown server: $(hostname -I)" >&2; exit 2; }
  exec 9> "$X/.run.lock"; flock -n 9 || { echo "already running" >&2; exit 2; }
  say "start pid $$ script $(md5sum < "$0" | cut -c1-8) tools $(md5sum < "$T" | cut -c1-8) rule $(md5sum < "$X/RULE_E1_r3_ko.md" | cut -c1-8) on $HOST"
  w=$RUNS/warmup_$HOST
  if [ ! -e "$w" ]; then mapfile -t TOK < <(tool tokens tofu_mesh demo); while :; do
    take_lock "첫 렌더 예열" 25; say "warm-up start"; runner tofu_mesh "$w" 20 "$w.log" "${TOK[@]}" --nominal --seeds 0 1; RC=$?; drop_lock; say "warm-up exit $RC (not a result)"
    [ -n "$YIELDED" ] || break; set_aside "$w"*; done
    [ $RC = 0 ] || stop "warm-up exit $RC"; fi
  for k in tofu_mesh tofu_p1 luncheon box zucchini; do
    [ $k = tofu_p1 ] && [ ! -s "$X/paths/tofu_mesh.txt" ] && { echo "no path" > "$X/stopped/tofu_p1.txt"; continue; }
    control $k; done
  e0_controls; say "CONTROLS DONE; stopped: $(cd "$X/stopped" && grep -H . * 2>/dev/null | tr '\n' ';')"
  for k in tofu_mesh tofu_p1; do blind $k; done; say "DICING DONE"
  e0_blind
  for k in luncheon box zucchini; do blind $k; done
  wait; say "RUNS DONE; stopped: $(cd "$X/stopped" && grep -H . * 2>/dev/null | tr '\n' ';')"
  [ -d "$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['box']['policies']['act_v1'])" "$X/conditions.json")" ] || { say "ALL DONE; the E1 summary runs on ${SERVER}"; exit 0; }
  tool summary "$X/summary_e1_r1.json" >> "$LOG" 2>&1 || stop "summary"
  say "ALL DONE" ;;
*) echo "usage: $0 all | check" >&2; exit 1 ;;
esac
