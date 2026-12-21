#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""dice_to_lerobot.py (or dp224_convert_r1.py around it) taking the all-vegetable E file (teammate, 12-19; allveg/PLAN_policy_r1_ko.md §2).

Why: the pinned converter (436e58b) accepts --e-file only with schema "eval_episode_s/v1" (dice_to_lerobot.py:74, :232), while teammate's E_<veg>.json
is eval_episode_s.compute's document with only the schema renamed to "allveg_episode_s/v1" (allveg_episode_s_r1.py:35), and the evaluation wrapper
(run_eval_allveg_r2.sh) accepts only that name. So training and evaluation read ONE E file, this process sets the converter module's E_SCHEMA to
"allveg_episode_s/v1" after the module is executed and before main() runs. Nothing else changes: every other converter check (the E's selections sha256
against --selection, its knife against --knife, the end pad itself) runs as written, and meta/end_pad.json records source "--e-file" with this file's
sha256. The converter file is not edited. The E file must carry exactly "allveg_episode_s/v1" (checked here before the converter runs).
Exit: SystemExit's code through os._exit after flushing (pyarrow can abort a plain interpreter exit in the lerobot env, rc 134).
usage: d2l_allveg_e_r1.py <worktree> orig  <dice_to_lerobot.py arguments...>
       d2l_allveg_e_r1.py <worktree> dp224 <dp224_convert_r1.py path> <dice_to_lerobot.py arguments...>"""
import importlib.machinery
import importlib.util
import json
import os
import runpy
import sys
import traceback
from pathlib import Path

ALLVEG = "allveg_episode_s/v1"


def _exit(code):
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _code(e):
    return 0 if e.code is None else e.code if isinstance(e.code, int) else (print(e.code, file=sys.stderr) or 1)


def _snap(module):
    return {k: id(v) for k, v in vars(module).items()}


def patch(module):
    """Set E_SCHEMA and prove it is the only module attribute that changed (identity of every value, keys added or removed)."""
    assert module.E_SCHEMA == "eval_episode_s/v1", module.E_SCHEMA
    before = _snap(module)
    module.E_SCHEMA = ALLVEG
    after = _snap(module)
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    if changed != ["E_SCHEMA"]:
        raise SystemExit(f"refused: the patch changed {changed}, not only E_SCHEMA")
    print(f"d2l_allveg_e_r1: E_SCHEMA set to {ALLVEG} for this process ({module.__file__}); attributes changed: {changed} of {len(after)}", flush=True)


def main():
    wt = Path(sys.argv[1]).resolve()
    mode = sys.argv[2]
    if mode not in ("orig", "dp224"):
        sys.exit(f"refused: mode {mode!r}, not orig or dp224")
    rest = sys.argv[3:]
    d2l_args = rest[1:] if mode == "dp224" else rest
    if "--e-file" not in d2l_args:
        sys.exit("refused: no --e-file (this shim exists only to take the all-vegetable E file)")
    e_path = Path(d2l_args[d2l_args.index("--e-file") + 1])
    schema = json.loads(e_path.read_text()).get("schema")
    if schema != ALLVEG:
        sys.exit(f"refused: {e_path} schema {schema!r}, not {ALLVEG}")
    policy_dir = wt / "scripts" / "cutting" / "policy"
    patched = []
    if mode == "orig":
        sys.path[:0] = [str(policy_dir), str(wt / "scripts" / "cutting"), str(wt)]
        spec = importlib.util.spec_from_file_location("dice_to_lerobot", policy_dir / "dice_to_lerobot.py")
        d2l = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(d2l)
        patch(d2l)
        return d2l.main(d2l_args)
    real = importlib.machinery.SourceFileLoader.exec_module
    target = (policy_dir / "dice_to_lerobot.py").resolve()

    def exec_module(self, module):  # dp224_convert_r1.py loads the converter itself: patch it right after it is executed
        real(self, module)
        if Path(getattr(module, "__file__", "") or "").resolve() == target:
            patch(module)
            patched.append(module)

    importlib.machinery.SourceFileLoader.exec_module = exec_module
    dp = Path(rest[0]).resolve()
    sys.argv = [str(dp), str(wt)] + d2l_args
    try:
        runpy.run_path(str(dp), run_name="__main__")
    except SystemExit as e:
        if not patched:
            print("d2l_allveg_e_r1: the converter was never loaded through the patched loader", file=sys.stderr)
            return 3
        raise
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit as e:
        rc = _code(e)
    except BaseException:
        traceback.print_exc()
        rc = 1
    _exit(_code(SystemExit(rc)))  # main()'s return read as sys.exit(main()) reads it: None -> 0 (the converter's main returns None)
