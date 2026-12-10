# SPDX-License-Identifier: Apache-2.0
"""Early run notes: the G1 items and each kept-prop pose record are written to run_notes.json as soon as they are read (T2 runner, episode_t2.py).

Why: the run notes used to be written once, after the episode record. A run that stopped between a reading and the end (the slot 2 run stopped at
the background names, rc 1) left no trace of the readings it had already made. Each group is now merged into the file where it is read, so the file
on disk shows what was read before a stop. The last write at the end of the run replaces the file with the whole notes (episode_t2.py), so the
early values are the same ones: nothing is stored twice with different content.

Scope: this module only merges keys into run_notes.json. It reads nothing from the simulator and decides nothing; a write that fails is printed and
the run goes on (the same rule as the provenance record, t2_start_guard.write_provenance_record).
"""

import json
import os
from pathlib import Path


def merge(run_dir, updates, marker, guard_only=False):
    """Sets the keys of ``updates`` in run_dir/run_notes.json (the file's other keys stay), and prints ``t2-notes: <marker> written``.

    Args:
        run_dir: the episode folder (its run_notes.json). None, or a guard-only run (``guard_only`` true), writes nothing: the guard-only run has
            its own record (the camera guard JSON and its provenance file).
        updates: {key: value}, JSON-serialisable (anything else is written as its str, like the final notes).
        marker: the name printed in the log line, so the log shows what reached the disk before a stop.

    Returns:
        True when the file was written; False otherwise (guard-only, no folder, or a failed write, which is printed).
    """
    if guard_only or run_dir is None:
        return False
    path = Path(run_dir) / "run_notes.json"
    try:
        body = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(body, dict):
            raise ValueError("the notes are not a JSON object")
    except (OSError, ValueError) as err:
        print(f"t2-notes: {path} not read ({type(err).__name__}: {err}); the notes start again", flush=True)
        body = {}
    body.update(updates)
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(body, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)  # the file is replaced in one step: a stop during the write leaves the previous notes whole
    except OSError as err:
        print(f"t2-notes: {marker} not written to {path}: {type(err).__name__}: {err}", flush=True)
        return False
    print(f"t2-notes: {marker} written", flush=True)
    return True
