# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Starts OmniGibson headless with no scene, and prints the package paths, versions and the empty-scene count.

This is the first GPU check of the ElRobot work (coder 2, 2026-11-12). Run it under the GPU locks:

  gpu_run.sh --what "elrobot smoke" --max-min 15 -- \
    python -I -B /path/to/real2sim/innerinner/.claude/worktrees/codelead-elrobot-import/scripts/elrobot/smoke_env.py

This script puts its worktree first on sys.path itself, before it imports simfoundry. It stops with exit 3 if simfoundry
comes from anywhere else (the simfoundry env points at the old clone).
The data path and the appdata path are the defaults: this script sets neither (the appdata of the old clone is reused).
"""

import importlib.metadata
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
sys.path.insert(0, str(WORKTREE))  # before the simfoundry import below


def main():
    os.environ["OMNIGIBSON_HEADLESS"] = "true"  # read by OmniGibson at import time

    import simfoundry  # light: its __init__ only computes paths

    sim_file = Path(simfoundry.__file__).resolve()
    print(f"simfoundry.__file__ = {sim_file}", flush=True)
    if WORKTREE not in sim_file.parents:
        print(f"refused: simfoundry comes from {sim_file}, not from the worktree {WORKTREE}", flush=True)
        return 3

    import omnigibson as og  # boots Kit: this is the GPU part

    from omnigibson.macros import gm

    print(f"omnigibson.__file__ = {og.__file__}", flush=True)
    print(f"omnigibson version = {og.__version__}", flush=True)
    print(f"isaacsim version = {importlib.metadata.version('isaacsim')}", flush=True)
    print(f"gm.DATA_PATH = {gm.DATA_PATH}", flush=True)
    print(f"gm.APPDATA_PATH = {gm.APPDATA_PATH}", flush=True)
    print(f"gm.HEADLESS = {gm.HEADLESS}", flush=True)
    print(f"python = {sys.executable}; time {time.strftime('%F %T')}", flush=True)

    og.launch()
    print(f"launched: scenes loaded = {len(og.sim.scenes)} (0 means an empty scene)", flush=True)
    # printed before shutdown: when Kit is running, og.shutdown() ends the process, so a line after it is never reached
    print("smoke ok", flush=True)
    og.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
