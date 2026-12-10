# SPDX-License-Identifier: Apache-2.0
"""The provenance a T2 run writes (scripts/elrobot/twoarm: t2_start_guard.run_record, episode_t2.py): the solver files, omnigibson, the process's
LD_LIBRARY_PATH and PYTHONPATH as the process saw them, the md5 of gpu_run.sh in the run tree, and the wrist mount file's path and sha256 with the
fact that its status field is not read. A normal run keeps it in run_notes.json; a guard-only run, which writes no run notes, keeps it in
provenance_<NAME>.json beside the camera-guard JSON.
"""

import ast, os
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_start_guard as G  # noqa: E402

COPY = TWOARM / "episode_t2.py"
GPU_RUN_MD5_VERIFIED = "49fb6e58867c4a9fc9b7d849e4dc1791"  # scrub-induced pin update (was 065858ba...: the wrapper with the authors' paths); the wrapper  # the wrapper slot 1 was launched with (its md5 in the slot 1 env file)
MOUNT_PATH = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/wrist_mounts_real_sq34_20261114/wrist_mounts.json')
MOUNT_SHA = "0819a558d362ef0d655a5ac92199af1444ac64ce224d2d76f22cfbd3441dd4ef"


def _record(environ):
    prov = {"worktree": str(ROOT), "package": str(ROOT / "simfoundry" / "__init__.py"), "solver": {}}
    return G.run_record(prov, ROOT, MOUNT_PATH, MOUNT_SHA, environ, None)


def test_the_record_carries_the_process_environment_as_the_process_saw_it():
    rec = _record({"LD_LIBRARY_PATH": (os.environ.get("SIMFOUNDRY_COMPAT_LIBS", "compat_libs") + '/lib'), "PYTHONPATH": "/x:/y"})
    assert rec["ld_library_path"] == (os.environ.get("SIMFOUNDRY_COMPAT_LIBS", "compat_libs") + '/lib') and rec["pythonpath"] == "/x:/y"
    assert _record({})["ld_library_path"] is None  # unset is recorded as unset, not guessed


def test_the_record_names_the_wrist_mount_file_and_says_its_status_field_is_not_read():
    rec = _record({})
    assert rec["wrist_mount"]["path"] == MOUNT_PATH and rec["wrist_mount"]["sha256"] == MOUNT_SHA
    assert rec["wrist_mount"]["status_field"].startswith("not read by the loader")


def test_the_gpu_run_md5_is_the_tree_file_and_is_the_wrapper_the_slot_was_launched_with():
    rec = _record({})
    actual = hashlib.md5((ROOT / "scripts" / "elrobot" / "gpu_run.sh").read_bytes()).hexdigest()
    assert rec["gpu_run_sh_md5"] == actual
    assert actual == GPU_RUN_MD5_VERIFIED, "gpu_run.sh changed: the slot wrapper's md5 is the record's, so update it on purpose"


def test_the_omnigibson_part_is_the_recorded_one_and_never_raises():
    rec = G.run_record({"solver": {}}, ROOT, MOUNT_PATH, MOUNT_SHA, {}, SimpleNamespace(__file__=None))
    assert rec["omnigibson"]["reason"] == "omnigibson has no __file__"


def test_the_record_is_written_early_and_at_the_end_by_the_one_writer():
    """The early write (after the imports are confirmed), the guard-only replacement, and the run's notes each take the record; the guard-only
    run's file has the one writer, write_provenance_record (test_elrobot_t2_early_provenance.py checks the order)."""
    tree = ast.parse(COPY.read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "run_record"]
    assert len(calls) == 3, "the early write, the guard-only replacement and the run's notes each take the record"
    text = COPY.read_text(encoding="utf-8")
    assert "prov_json" not in text, "the guard-only record has no second path"
    assert "t2_start_guard.run_record(PROVENANCE, WORKTREE, WRIST_MOUNT_PATH, WRIST_MOUNT_SHA256, os.environ," in text
