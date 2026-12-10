# SPDX-License-Identifier: Apache-2.0
"""The dry run of the T2 runner (scripts/elrobot/twoarm/episode_t2.py with T2_DRY_RUN=1): the pinned inputs are read, then the run stops before
OmniGibson is imported, prints "dry run ok" and exits 0 (subprocess, the real inputs, the slot environment; no simulator starts, no GPU is used).

A tripwire import hook is installed in the subprocess: any import of omnigibson raises, so a dry run that reaches the import fails with a
traceback and a nonzero exit, and never boots the simulator. The runner exits 0 only on its own dry-run success; any other exception is nonzero.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
COPY = TWOARM / "episode_t2.py"
USD3 = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda')
KNIFE = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda')
KITCHEN_DATA_ROOT = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/datasets_lidar')
LAYOUT = ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/layout.json'
))

HARNESS = r"""
import importlib.abc, runpy, sys
class Tripwire(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "omnigibson" or name.startswith("omnigibson."):
            raise ImportError("TRIPWIRE: omnigibson must not be imported in a dry run")
        return None
sys.meta_path.insert(0, Tripwire())
copy = sys.argv[1]
sys.argv = sys.argv[1:]  # the runner reads its own arguments from sys.argv[1:]
runpy.run_path(copy, run_name="__main__")
"""


def _run_dry(tmp_path, out, env_overrides=None, copy=COPY):
    harness = tmp_path / "dry_harness.py"
    harness.write_text(HARNESS, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("OMNIGIBSON_DATA_PATH", "CAMERA_GUARD_ONLY", "WRIST_MOUNTS_JSON")}
    # the slot's environment: the same PYTHONPATH, OMNIGIBSON_DATA_PATH, V_CUT_M_S and LD_LIBRARY_PATH the slot command gives
    env.update({"PYTHONPATH": f"{ROOT}{os.pathsep}{TWOARM}", "OMNIGIBSON_DATA_PATH": KITCHEN_DATA_ROOT, "V_CUT_M_S": "0.03",
                "T2_DRY_RUN": "1", "LD_LIBRARY_PATH": (os.environ.get("SIMFOUNDRY_COMPAT_LIBS", "compat_libs") + '/lib'), "CUDA_VISIBLE_DEVICES": ""})
    env.update(env_overrides or {})
    return subprocess.run([sys.executable, str(harness), str(copy), USD3, KNIFE, LAYOUT, str(out), "dry"],
                          capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=900)


def test_the_dry_run_reads_the_pinned_inputs_stops_before_omnigibson_and_exits_0(tmp_path):
    out = tmp_path / "out"
    done = _run_dry(tmp_path, out)
    assert done.returncode == 0, done.stderr[-3000:]
    assert "dry run ok: the pinned inputs were read; omnigibson in sys.modules: False" in done.stdout, done.stdout[-2000:]
    assert "TRIPWIRE" not in done.stderr and "Traceback" not in done.stderr, done.stderr[-2000:]
    assert not out.exists(), "a dry run writes nothing to the output folder"


def _mutant_copy(tmp_path, transform):
    """A mutant of the draft, next to it in the twoarm folder (the runner finds its helper files and the worktree from its own location); removed
    when the test ends."""
    text = COPY.read_text(encoding="utf-8")
    mutant = TWOARM / f"episode_t2_mutant_{tmp_path.name}.py"
    mutant.write_text(transform(text), encoding="utf-8")
    return mutant


def test_a_dry_run_that_reaches_the_omnigibson_import_fails_by_the_tripwire(tmp_path):
    """The mutant: the stop removed, so the run goes on to the import. The tripwire fails it and nothing boots."""
    stop = '    if os.environ.get("T2_DRY_RUN") == "1":  # a dry run stops here, before OmniGibson is imported; the pinned inputs above were read'

    def no_stop(text):
        assert text.count(stop) == 1
        return text.replace(stop, '    if False:  # the mutant')

    mutant = _mutant_copy(tmp_path, no_stop)
    try:
        done = _run_dry(tmp_path, tmp_path / "out", copy=mutant)
    finally:
        mutant.unlink()
    assert done.returncode != 0
    assert "TRIPWIRE" in done.stderr


def test_a_wrong_mount_pin_stops_the_dry_run_before_the_import(tmp_path):
    """The mutant: a wrong wrist-mount sha256 in the draft. The reading refuses, nothing boots, and the refusal names the file."""
    pin = '"0819a558d362ef0d655a5ac92199af1444ac64ce224d2d76f22cfbd3441dd4ef"'

    def bad_pin(text):
        assert text.count(pin) == 1
        return text.replace(pin, '"' + "0" * 64 + '"')

    mutant = _mutant_copy(tmp_path, bad_pin)
    try:
        done = _run_dry(tmp_path, tmp_path / "out", copy=mutant)
    finally:
        mutant.unlink()
    assert done.returncode != 0
    assert "refused: the T2 wrist mount file" in done.stderr and "wrist_mounts.json" in done.stderr
    assert "TRIPWIRE" not in done.stderr
