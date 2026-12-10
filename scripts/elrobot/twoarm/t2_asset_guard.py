# SPDX-License-Identifier: Apache-2.0
"""The T2 asset guard: the data root is set by the runner itself, the kept objects of the kitchen scene are shown to be the
files the scene was built from, and the ElRobot files the T2 build reads are pinned, all before any physics starts.

Why: the T1 runner left OMNIGIBSON_DATA_PATH to the launcher, so a run without it read the default datasets (V0: the
cutting board ysnvwn.usd of another md5 02187def).

What is checked:
  * OMNIGIBSON_DATA_PATH is set in code to the data root and the root must be a folder (no fallback).
  * The scene's objects that the T2 build does not load (RUNNER_REMOVES: the Franka arm, the knife, the tofu box) are left
    out of the verdict. Each one is named in the record with its reason and its status in the scene check, so nothing is
    dropped silently. The runner's own removal list must equal RUNNER_REMOVES (a difference stops the run).
  * Every other object (the cutting board, the vegetables, the tray, the pot, the drain plug, the background mesh) must be
    OK: MISMATCH, MISSING or (strict) UNCHECKED stops the run before physics, with asset_identity's message.
  * The ElRobot USD files are pinned by their full sha256 (ROBOT_PINS); a different file stops the run.

The scene JSON is not changed, and asset_identity.py is not changed. Physics is not started here.
"""

import hashlib
import os
import sys

from simfoundry.utils import asset_identity as AI

KITCHEN_SCENE = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar')
KITCHEN_DATA_ROOT = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/datasets_lidar')  # gen_lidar.sh's root (11-04)

# The scene's objects the T2 build does not load, and why. The runner's removal list must equal this set.
RUNNER_REMOVES = ("robot0", "iter_0", "iter_4")
REMOVED_REASONS = {
    "robot0": "the Franka arm of the scene: the two ElRobots replace it on the pedestals (T2 build)",
    "iter_0": "the knife of the scene: the T2 build makes the knife from its own asset (knife_wrist.usda, pinned below)",
    "iter_4": "the tofu box of the scene: the tofu is MPM particles in the solver (design D6), not a PhysX object",
}

# The ElRobot files the T2 build reads, pinned by their full sha256 (computed 2026-11-15 from the files of the T1 v2 batch,
# whose mtime is 11-13; no earlier pin of these files is recorded in the repository).
ROBOT_PINS = {
    "usd_no_knife": ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda'),
                     "5dea0618059d46e0fb18a496c6a680b90139b1e1e2e844ec8c54a33560f6c889"),
    "knife_usd": ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda'),
                  "a9800a3b276a5cb531f032becb570bd8052212e3090475fd2de1f6d55ffd1071"),
}


class DataRootError(RuntimeError):
    """The data root the runner was given is not a folder."""


class RobotPinError(RuntimeError):
    """An ElRobot file is missing or differs from its pin."""


class RemovedSetError(RuntimeError):
    """The runner's removal list differs from RUNNER_REMOVES."""


def set_data_root(root):
    """Sets OMNIGIBSON_DATA_PATH to root for this process. There is no fallback: a missing folder stops the run.

    OmniGibson reads the variable when it is imported (gm.DATA_PATH), so when omnigibson is already imported with another
    root the run stops here instead of reading the other assets.
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise DataRootError(f"the data root {root} is not a folder: the run does not start")
    if "omnigibson" in sys.modules:
        gm = getattr(getattr(sys.modules["omnigibson"], "macros", None), "gm", None)
        current = getattr(gm, "DATA_PATH", None)
        if current is not None and os.path.abspath(str(current)) != root:
            raise DataRootError(f"omnigibson is already imported with DATA_PATH {current}, not {root}: the run does not start")
    os.environ["OMNIGIBSON_DATA_PATH"] = root
    return root


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_robot_pins(pins=None):
    """The ElRobot files, each checked against its pin. Returns the record; raises RobotPinError on a missing or different file."""
    pins = ROBOT_PINS if pins is None else pins
    out = {}
    for name, (path, want) in pins.items():
        if not os.path.isfile(path):
            raise RobotPinError(f"{name}: {path} is missing: the run does not start")
        got = _sha256(path)
        if got != want:
            raise RobotPinError(f"{name}: {path} has sha256 {got}, pinned {want}: the run does not start")
        out[name] = {"path": path, "sha256": got, "pinned": want, "ok": True}
    return out


def knife_usd_sha256(guard_record):
    """The sha256 of the knife USD, as the guard checked it against its pin (the guard record's robot_pins entry for the knife file).

    The run's record of the knife states this hash (t2_mpm_tofu.run_knife_record), so it comes from the guard's check of the file the scene
    loads, not from a constant.
    """
    return guard_record["robot_pins"]["knife_usd"]["sha256"]


def check_kept_objects(scene=KITCHEN_SCENE, data_root=KITCHEN_DATA_ROOT, removed=RUNNER_REMOVES, extra_paths=None):
    """The scene's objects checked against data_root, the removed ones left out of the verdict but recorded.

    Returns:
        (report, excluded): the AssetReport of the kept objects, and the excluded objects' records (name, reason, status).

    Raises:
        AI.AssetIdentityError: a kept object is MISMATCH, MISSING, or (strict) UNCHECKED.
    """
    full = AI.check_scene_assets(scene, data_root, extra_paths=extra_paths)
    removed = tuple(removed)
    missing_in_scene = sorted(set(removed) - {o.name for o in full.objects})
    if missing_in_scene:
        raise AI.AssetIdentityError(f"the removed objects are not in the scene: {missing_in_scene}")
    excluded = [dict(name=o.name, class_name=o.class_name, status=o.status, reason=REMOVED_REASONS.get(o.name, ""),
                     why_excluded=f"removed by the T2 build: {REMOVED_REASONS.get(o.name, o.name)}")
                for o in full.objects if o.name in removed]
    kept = [o for o in full.objects if o.name not in removed]
    report = AI.AssetReport(scene=full.scene, data_root=full.data_root, objects=kept, environment=full.environment)
    if report.problems:
        raise AI.AssetIdentityError(f"asset identity check failed: {AI.describe(report.problems[0])}")
    if report.unchecked:
        first = next(o for o in kept if o.name == report.unchecked[0])
        raise AI.AssetIdentityError(f"asset identity check is not complete (strict): {AI.describe(first)}")
    return report, excluded


def guard(scene=KITCHEN_SCENE, data_root=KITCHEN_DATA_ROOT, runner_removes=RUNNER_REMOVES, extra_paths=None):
    """Sets the data root, checks the runner's removal list, the kept objects and the ElRobot pins; returns the record.

    Raises:
        RemovedSetError: runner_removes differs from RUNNER_REMOVES.
        DataRootError, AI.AssetIdentityError, RobotPinError: as above; each stops the run before physics.
    """
    if set(runner_removes) != set(RUNNER_REMOVES):
        raise RemovedSetError(f"the runner removes {sorted(runner_removes)}, but the guard's list is {sorted(RUNNER_REMOVES)}")
    root = set_data_root(data_root)
    report, excluded = check_kept_objects(scene, root, RUNNER_REMOVES, extra_paths)
    return {"data_root": root, "environment": report.environment, "excluded": excluded,
            "kept": report.records, "robot_pins": check_robot_pins()}
