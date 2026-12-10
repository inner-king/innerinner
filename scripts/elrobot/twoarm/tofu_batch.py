# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tofu batch's rules (coder 1, 2026-11-14): the schedule, each episode's environment, the stop rules and the result table. Pure: no
simulator, no GPU, and no episode runs here. run_tofu_batch.sh runs one episode at a time under gpu_run.sh (the GPU lock) and asks this
module between them, through these subcommands:

    start   writes the batch folder's config; the folder must be new
    plan    prints the schedule, one "index seed sigma" line per episode
    next    prints "go", or "stop: <reason>" (exit 3) when the batch must not start its next episode
    env     prints the arguments of `env` for one episode, one per line
    note    appends one episode's exit status and seconds to batch_status.jsonl
    finish  writes batch_result.json (a row per planned episode, the refused seeds, the stop); exit 3 when the batch stopped, else 0

The stop rules (the coordinator's, 2026-11-14):
- At once, at the first episode that shows it: an episode that crashed (no record, not refused, a nonzero exit) or was not started by the
  GPU lock (75); a made episode that exited nonzero after writing its record (an exception); a record whose record_errors is not an empty
  dict, whose outcome is not a dict, or whose outcome.unchecked is not empty. A cell the record should have and does not means the code
  path that writes it is missing, and every later episode would miss it too. Named failures (arm_collision, a failed cut) are kept as
  labels: they neither count nor stop.
- At once: a made episode whose outcome.failures holds camera_invalid (black or flat camera frames). Other failure names do not stop.
- Counted: the press stops, that is the made episodes whose record names a stop (stopped is not None) and the made episodes whose press
  gate failed (the gate's name is then the stopped value too). More than press_control.STOP_GATE_FAILURES stop the batch. gate_failures
  is reported beside them.
- The first episode's record must say layout_pinned true; the later episodes take their pin from it. A seed the runner refuses
  (skipped_seeds.json) is a row, not a stop.
"""

import argparse, os
import json
import math
import re
import sys
from pathlib import Path

import plan_gap
import press_control

CLEAN_SEEDS = tuple(range(0, 10))  # sigma 0 mm
NOISY_SEEDS = tuple(range(10, 20))  # sigma NOISY_SIGMA_MM
NOISY_SIGMA_MM = 10.0
COMPAT_LIB = (os.environ.get("SIMFOUNDRY_COMPAT_LIBS", "compat_libs") + '/lib')  # Isaac Sim's libraries: the LD_LIBRARY_PATH of the milestone and crash-check runs
CONFIG_FILE = "batch_config.json"
STATUS_FILE = "batch_status.jsonl"
RESULT_FILE = "batch_result.json"
GPU_REFUSED = 75  # gpu_run.sh's status when it does not start the job (a lock held, or the GPU busy or unreadable)
_HEX64 = re.compile(r"[0-9a-f]{64}")

# The runner's environment (episode_tofu.py reads each name with os.environ), by who sets it. The test
# test_elrobot_tofu_batch.py fails when the runner reads a name that none of these groups classifies.
OWNED = ("SEED", "SIGMA_MM", "DIAG", "LAYOUT_SHA256", "RUN_LOG")  # every episode gets these from the batch
OPTIONAL = ("PRESS_K_NMM", "TOFU_LEFT_KP")  # set when the batch was started with them; PRESS_K_NMM goes to every episode
# The runner's defaults: a value exported in the caller's shell must not change the batch. The guard's two switches (B6) are unset for
# every episode too: CAMERA_GUARD_ONLY makes a run write only its guard record and exit 0 (no episode.json), and WRIST_MOUNTS_JSON is
# refused by a run that makes data.
UNSET = ("CUT_MM", "FORCE_PER_MM_N", "PRESS_TICKS_CAP", "FF_ROUTE", "TOFU_LOOK", "KNIFE_FF_SCALE", "ARM_ARMATURE",
         "SOLVER_POS_ITER", "RENDERS_PER_TICK", "CAMERA_GUARD_ONLY", "WRIST_MOUNTS_JSON")
LEFT_TO_RUNNER = ("OMNIGIBSON_HEADLESS",)  # the runner sets its own default (setdefault)


def episode_name(seed):
    """The episode's folder under the batch folder, which is the runner's NAME argument."""
    return f"s{int(seed)}"


def schedule(clean_seeds=CLEAN_SEEDS, noisy_seeds=NOISY_SEEDS, noisy_sigma_mm=NOISY_SIGMA_MM):
    """The batch's episodes in order: the clean seeds at sigma 0, then the noisy seeds at noisy_sigma_mm.

    Returns:
        A list of {"index", "seed", "sigma_mm"} dicts, with indices 0 to n - 1.

    Raises:
        ValueError: when a seed repeats (two episodes would share a folder).
    """
    pairs = [(int(s), 0.0) for s in clean_seeds] + [(int(s), float(noisy_sigma_mm)) for s in noisy_seeds]
    seeds = [seed for seed, _ in pairs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"the schedule repeats a seed: {seeds}")
    return [{"index": i, "seed": seed, "sigma_mm": sigma} for i, (seed, sigma) in enumerate(pairs)]


def make_config(layout_sha256, press_k_nmm=None, tofu_left_kp=None, episodes=None):
    """The batch's settings, checked once when the batch starts.

    Args:
        layout_sha256: the sha256 of the layout file that the GO names (64 lowercase hex digits). Every episode pins it (LAYOUT_SHA256).
        press_k_nmm: the GO's frozen stiffness (N/mm): the kp 20 first episode's press.summary.k_measured_N_mm, measured outside the batch.
            Every episode, episode 0 included, plans from it. None: PRESS_K_NMM is unset and each episode takes the first-episode plan.
        tofu_left_kp: the TOFU_LEFT_KP value that the GO names. None: the variable is not set.
        episodes: the schedule; None: schedule().

    Returns:
        The config as a JSON-plain dict.

    Raises:
        ValueError: for a malformed pin, a stiffness that is not a positive finite number, or a left-kp value that is not one token.
    """
    if not isinstance(layout_sha256, str) or not _HEX64.fullmatch(layout_sha256):
        raise ValueError(f"the layout pin must be 64 lowercase hex digits, not {layout_sha256!r}")
    return {"layout_sha256": layout_sha256,
            "press_k_nmm": None if press_k_nmm is None else _positive(press_k_nmm, "PRESS_K_NMM"),
            "tofu_left_kp": None if tofu_left_kp is None else _one_token(tofu_left_kp, "TOFU_LEFT_KP"),
            "schedule": schedule() if episodes is None else episodes}


def _positive(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, not {value!r}") from None
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{name} must be a positive finite number, not {value!r}")
    return number


def _one_token(value, name):
    text = str(value)
    if text.split() != [text]:  # one non-empty token: no space, tab or newline
        raise ValueError(f"{name} must be one non-empty token without spaces, not {value!r}")
    return text


def episode_env_args(config, entry, run_log, first_record=None):
    """The arguments of `env` for one episode: `-u NAME` for each runner variable the batch leaves at its default, then NAME=VALUE for the
    batch's own. A frozen stiffness in the config (the kp 20 first episode's K, measured outside the batch) is given to every episode,
    episode 0 included. Without one, PRESS_K_NMM is unset and every episode takes the runner's first-episode plan. Each later episode
    needs the first record to say layout_pinned true: the batch's pin is the first episode's, and an episode run without it would not
    say what the batch says.

    Raises:
        ValueError: when a later episode has no first record, or the first record does not say layout_pinned true.
    """
    index = int(entry["index"])
    if index > 0 and (first_record is None or first_record.get("layout_pinned") is not True):
        raise ValueError(f"episode {index} is refused: the first episode's record does not say layout_pinned true")
    assigned = {"SEED": str(entry["seed"]), "SIGMA_MM": f"{entry['sigma_mm']:g}", "DIAG": "0",
                "LAYOUT_SHA256": config["layout_sha256"], "RUN_LOG": str(run_log), "LD_LIBRARY_PATH": COMPAT_LIB}
    unset = list(UNSET)
    if config.get("press_k_nmm") is not None:  # the frozen stiffness reaches every episode, episode 0 included
        assigned["PRESS_K_NMM"] = repr(float(config["press_k_nmm"]))
    else:
        unset.append("PRESS_K_NMM")
    if config.get("tofu_left_kp") is not None:
        assigned["TOFU_LEFT_KP"] = config["tofu_left_kp"]
    else:
        unset.append("TOFU_LEFT_KP")
    args = []
    for name in unset:
        args += ["-u", name]
    return args + [f"{name}={value}" for name, value in assigned.items()]


def gate_failed(record):
    """True when the episode's press gate ran and did not pass (press.gate.passed false)."""
    gate = (record.get("press") or {}).get("gate")
    return gate is not None and not gate.get("passed")


def press_stop(record):
    """True for a made episode the press ended before its end: its record names a stop (stopped is not None), or its press gate failed.
    A failed gate sets stopped to the gate's name in the runner, so it counts once whichever way it is read."""
    return record.get("stopped") is not None or gate_failed(record)


def press_stop_count(records):
    """The number the stop rule counts: the press stops among the made episodes (records: seed -> record)."""
    return sum(1 for record in records.values() if press_stop(record))


def episode_status(note, record, refusal):
    """What became of one planned episode.

    made: its episode.json exists (the runner writes it before it exits, whatever the exit status). refused: the runner's seed rule refused
    the seed (skipped_seeds.json holds it, and no folder is made). not_run: the wrapper has no note for it. gpu_refused: gpu_run.sh did not
    start the job. crashed: no record and no refusal, with an exit status that is not gpu_run.sh's refusal.
    """
    if record is not None:
        return "made"
    if refusal is not None:
        return "refused"
    if note is None:
        return "not_run"
    if int(note["rc"]) == GPU_REFUSED:
        return "gpu_refused"
    return "crashed"


def record_problem(record):
    """Why a made episode's record does not let the batch go on, or None.

    The cells: record_errors (a dict of name -> {first_error, count}, {} when no record-only computation failed) and outcome (the
    evaluator's dict, whose unchecked cell says which kinds could not be judged, and why). A cell that is missing is a problem too.
    """
    errors = record.get("record_errors")
    if not isinstance(errors, dict):
        return "its record has no record_errors cell (the code path that writes it is missing)"
    if errors:
        name, entry = next(iter(errors.items()))
        first = entry.get("first_error", entry) if isinstance(entry, dict) else entry
        return f"record_errors {name}: {first}"
    outcome = record.get("outcome")
    if not isinstance(outcome, dict):
        return "its record has no outcome dict (the evaluator is not wired into this runner)"
    unchecked = outcome.get("unchecked")
    if not isinstance(unchecked, (dict, list)):
        return "outcome has no unchecked cell (the evaluator's output is incomplete)"
    if unchecked:
        if isinstance(unchecked, dict):
            kind, reason = next(iter(unchecked.items()))
            return f"outcome.unchecked {kind}: {reason}"
        return f"outcome.unchecked: {unchecked[0]}"
    return None


def stop_reason(config, notes, records, refusals):
    """Why the batch must not start its next episode, or None while it may go on.

    The episodes already run are checked in order, and the first one that shows a stop ends the check: a crash, a GPU refusal, an exception
    after the record, a record problem (record_errors, outcome, outcome.unchecked), a camera_invalid failure, or a first episode without
    the layout pin. After them, more press stops than press_control.STOP_GATE_FAILURES stop the batch.

    Args:
        config: the batch's config (make_config's dict).
        notes: the wrapper's notes by episode index.
        records: the made episodes' records by seed.
        refusals: the runner's refused seeds by seed.
    """
    for entry in config["schedule"]:
        note = notes.get(entry["index"])
        if note is None:
            break  # the episodes run in order: the first one without a note is the next to run
        seed = entry["seed"]
        record = records.get(seed)
        status = episode_status(note, record, refusals.get(seed))
        rc = int(note["rc"])
        where = f"{episode_name(seed)} (episode {entry['index']})"
        if status in ("crashed", "gpu_refused"):
            return f"{status}: {episode_name(seed)} (episode {entry['index']}, exit {rc})"
        if status == "made" and rc != 0:
            return f"{where} exited {rc} after its record was written (an exception)"
        if status == "made":
            problem = record_problem(record)
            if problem is not None:
                return f"{where}: {problem}"
            # The camera guard judged a frame black or flat, so the episode's images cannot be trusted. The v1 batch once ran black
            # frames through all its episodes; unlike a named failure, this one stops the batch at once.
            if "camera_invalid" in (record["outcome"].get("failures") or []):
                return f"camera_invalid: {where}"
        if entry["index"] == 0 and (record is None or record.get("layout_pinned") is not True):
            return (f"the first episode ({episode_name(seed)}, {status}) has no layout pin: "
                    "its episode.json must say layout_pinned true")
    count = press_stop_count(records)
    if press_control.batch_must_stop(count):
        return f"{count} press stops (controller stops and failed gates), more than {press_control.STOP_GATE_FAILURES}"
    return None


def result_rows(config, notes, records, refusals):
    """One row per planned episode, in order. A made episode carries what its record says (its stop, its stop source, failure names,
    success, cut, gate and pin); a refused one carries the runner's reason; every row has its status, its exit status and seconds when
    the wrapper ran it, and the generator commit its record names (None when it names none)."""
    rows = []
    for entry in config["schedule"]:
        seed = entry["seed"]
        note = notes.get(entry["index"])
        record = records.get(seed)
        refusal = refusals.get(seed)
        row = {"index": entry["index"], "seed": seed, "sigma_mm": entry["sigma_mm"], "name": episode_name(seed),
               "status": episode_status(note, record, refusal),
               "rc": None if note is None else int(note["rc"]), "seconds": None if note is None else note.get("seconds"),
               "generator_commit": None if record is None else record.get("generator_commit")}
        if refusal is not None:
            row["refusal"] = refusal.get("reason")
        if record is not None:
            row.update({"stopped": record.get("stopped"), "stop_source": record.get("stop_source"),
                        "press_stop": press_stop(record), "gate_failed": gate_failed(record),
                        "failure": record.get("failure"), "failures": list(record.get("failures") or []),
                        "success": record.get("success"), "cut_occurred": record.get("cut_occurred"),
                        "layout_pinned": record.get("layout_pinned"),
                        "plan_source": (record.get("press") or {}).get("plan_source")})
        rows.append(row)
    return rows


def counts(rows):
    """The batch's totals: the episodes of each status, the successes, the made episodes that did not succeed, the gate failures, and the
    press stops (the stop rule's count) with their stop_source breakdown ('unrecorded' for a record that predates the field)."""
    made = [row for row in rows if row["status"] == "made"]
    out = {"planned": len(rows)}
    for status in ("made", "refused", "crashed", "gpu_refused", "not_run"):
        out[status] = sum(1 for row in rows if row["status"] == status)
    out["success"] = sum(1 for row in made if row["success"] is True)
    out["failed"] = len(made) - out["success"]
    out["gate_failures"] = sum(1 for row in made if row["gate_failed"])
    stops = [row for row in made if row["press_stop"]]
    out["press_stops"] = len(stops)
    by_source = {}
    for row in stops:
        key = row["stop_source"] or "unrecorded"
        by_source[key] = by_source.get(key, 0) + 1
    out["press_stops_by_source"] = dict(sorted(by_source.items()))
    return out


def generator_commits(rows):
    """The generator commits the rows' records name, sorted and without repeats. One entry means every episode ran on the same commit;
    more means the episodes did not, and the batch's rows cannot be read as one code's."""
    return sorted({row["generator_commit"] for row in rows if row["generator_commit"] is not None}, key=str)


def batch_result(config, notes, records, refusals, skipped):
    """The batch's result: its settings, totals, the stop (or the reason the batch did not run every episode), the refused seeds, the
    generator commits and the rows. A batch whose episodes all ran and whose stop rules did not fire has stop.stopped false."""
    rows = result_rows(config, notes, records, refusals)
    reason = stop_reason(config, notes, records, refusals)
    if reason is None and any(row["status"] == "not_run" for row in rows):
        first = next(row["index"] for row in rows if row["status"] == "not_run")
        reason = f"the batch ended before episode {first}: no run was recorded for it (see the wrapper's output)"
    return {"config": {key: config[key] for key in ("layout_sha256", "press_k_nmm", "tofu_left_kp")},
            "counts": counts(rows), "stop": {"stopped": reason is not None, "reason": reason},
            "generator_commits": generator_commits(rows), "skipped": skipped, "rows": rows}


def _config(batch_dir):
    path = Path(batch_dir) / CONFIG_FILE
    if not path.exists():
        raise ValueError(f"{batch_dir} has no {CONFIG_FILE}: start the batch first")
    return json.loads(path.read_text(encoding="utf-8"))


def _entry(config, index):
    for entry in config["schedule"]:
        if entry["index"] == index:
            return entry
    raise ValueError(f"the schedule has no episode {index}")


def _notes(batch_dir):
    notes = {}
    path = Path(batch_dir) / STATUS_FILE
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                note = json.loads(line)
                notes[int(note["index"])] = note
    return notes


def read_state(batch_dir):
    """The batch folder's state: its config, the wrapper's notes by index, the made episodes' records by seed, the refused seeds by seed and
    the summary of the refused seeds (plan_gap.summarize_skips, the runner's own summary)."""
    config = _config(batch_dir)
    records = {}
    for entry in config["schedule"]:
        path = Path(batch_dir) / episode_name(entry["seed"]) / "episode.json"
        if path.exists():
            records[entry["seed"]] = json.loads(path.read_text(encoding="utf-8"))
    refusals = {}
    skipped = plan_gap.summarize_skips([])
    skipped_path = Path(batch_dir) / plan_gap.SKIPPED_SEEDS_FILE
    if skipped_path.exists():
        payload = json.loads(skipped_path.read_text(encoding="utf-8"))
        for record in payload["skipped"]:
            refusals[int(record["seed"])] = record
        skipped = plan_gap.summarize_skips(payload["skipped"])
    return config, _notes(batch_dir), records, refusals, skipped


def start(batch_dir, layout_sha256, press_k_nmm=None, tofu_left_kp=None):
    """Writes the batch folder's config. The folder must be new: no config, status, result or skipped-seed file, and no episode folder of
    the schedule, so that a batch never mixes its records with an earlier run's. The runner writes into the folder it is given.

    Raises:
        ValueError: for a malformed setting, or a folder that is not new.
    """
    batch = Path(batch_dir)
    config = make_config(layout_sha256, press_k_nmm, tofu_left_kp)
    taken = [name for name in (CONFIG_FILE, STATUS_FILE, RESULT_FILE, plan_gap.SKIPPED_SEEDS_FILE) if (batch / name).exists()]
    taken += [episode_name(entry["seed"]) for entry in config["schedule"] if (batch / episode_name(entry["seed"])).exists()]
    if taken:
        raise ValueError(f"the batch folder {batch} is not new ({', '.join(taken)} already there): start a new folder")
    batch.mkdir(parents=True, exist_ok=True)
    (batch / CONFIG_FILE).write_text(json.dumps(config, indent=1), encoding="utf-8")
    return config


def note(batch_dir, index, rc, seconds):
    """Appends one episode's exit status and wall-clock seconds to the status file, one JSON line. An episode has one note.

    Raises:
        ValueError: when the episode already has a note, or the schedule has no such episode.
    """
    entry = _entry(_config(batch_dir), int(index))
    if int(index) in _notes(batch_dir):
        raise ValueError(f"episode {index} already has a note: a batch runs each episode once")
    line = {"index": entry["index"], "seed": entry["seed"], "sigma_mm": entry["sigma_mm"], "rc": int(rc), "seconds": int(seconds)}
    with (Path(batch_dir) / STATUS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")
    return line


def verdict(batch_dir):
    """"go", or "stop: <reason>": whether the wrapper may start the next episode."""
    config, notes, records, refusals, _ = read_state(batch_dir)
    reason = stop_reason(config, notes, records, refusals)
    return "go" if reason is None else f"stop: {reason}"


def env_args_for(batch_dir, index, run_log):
    """The `env` arguments for one episode of the batch (episode_env_args), with the first episode's record read from the batch folder."""
    config, _, records, _, _ = read_state(batch_dir)
    first = records.get(config["schedule"][0]["seed"])
    return episode_env_args(config, _entry(config, int(index)), run_log, first)


def plan_lines(batch_dir):
    """The schedule, one "index seed sigma" line per episode, for the wrapper's loop."""
    return [f"{entry['index']} {entry['seed']} {entry['sigma_mm']:g}" for entry in _config(batch_dir)["schedule"]]


def finish(batch_dir):
    """Writes batch_result.json in the batch folder and returns it."""
    config, notes, records, refusals, skipped = read_state(batch_dir)
    result = batch_result(config, notes, records, refusals, skipped)
    (Path(batch_dir) / RESULT_FILE).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def _parser():
    parser = argparse.ArgumentParser(description="The tofu batch's rules (see the module docstring).")
    commands = parser.add_subparsers(dest="command", required=True)
    start_cmd = commands.add_parser("start", help="write the batch folder's config (the folder must be new)")
    start_cmd.add_argument("--batch", required=True, help="the batch folder (new)")
    start_cmd.add_argument("--layout-sha256", required=True, help="the sha256 of the layout file that the GO names")
    start_cmd.add_argument("--press-k-nmm", help="the GO's frozen stiffness (N/mm): the kp 20 first episode's "
                                                 "press.summary.k_measured_N_mm, measured outside the batch; every episode, episode 0 "
                                                 "included, plans from it")
    start_cmd.add_argument("--tofu-left-kp", help="the TOFU_LEFT_KP value that the GO names (not set when omitted)")
    for name, help_text in (("plan", "print the schedule"), ("next", "print go, or stop before the next episode"),
                            ("finish", "write batch_result.json (exit 3 when the batch stopped)")):
        commands.add_parser(name, help=help_text).add_argument("--batch", required=True)
    env_cmd = commands.add_parser("env", help="print the env arguments of one episode")
    env_cmd.add_argument("--batch", required=True)
    env_cmd.add_argument("--index", type=int, required=True)
    env_cmd.add_argument("--run-log", required=True)
    note_cmd = commands.add_parser("note", help="append one episode's exit status and seconds")
    note_cmd.add_argument("--batch", required=True)
    note_cmd.add_argument("--index", type=int, required=True)
    note_cmd.add_argument("--rc", type=int, required=True)
    note_cmd.add_argument("--seconds", type=int, required=True)
    return parser


def main(argv=None):
    """The command line (see the module docstring). Exit: 0 done, or go, or a finished batch that did not stop; 3 a stop (from next, or
    from finish of a stopped batch); 2 refused (the message says why)."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "start":
            start(args.batch, args.layout_sha256, args.press_k_nmm, args.tofu_left_kp)
            return 0
        if args.command == "plan":
            print("\n".join(plan_lines(args.batch)))
            return 0
        if args.command == "env":
            print("\n".join(env_args_for(args.batch, args.index, args.run_log)))
            return 0
        if args.command == "note":
            note(args.batch, args.index, args.rc, args.seconds)
            return 0
        if args.command == "next":
            answer = verdict(args.batch)
            print(answer)
            return 0 if answer == "go" else 3
        result = finish(args.batch)
        c = result["counts"]
        print(f"{args.batch}: {c['made']} made ({c['success']} success, {c['failed']} not), {c['refused']} refused, "
              f"{c['crashed']} crashed, {c['gpu_refused']} gpu refused, {c['not_run']} not run; gate failures {c['gate_failures']}, "
              f"press stops {c['press_stops']}; stop: {result['stop']['reason'] or 'none'}")
        return 3 if result["stop"]["stopped"] else 0
    except ValueError as err:
        print(f"refused: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
