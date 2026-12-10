# SPDX-License-Identifier: Apache-2.0
"""The real pinned inputs of a T2 run, read by the runner's own loaders, before OmniGibson boots (scripts/elrobot/twoarm).

Why: the first slot-1 run was refused by a wrist-mount reader that no test had ever given the pinned file (the file had the right sha256 but the
wrong format). This gate reads every input the runner takes before the simulator boots, from its real pinned path, through the runner's own
function, and checks that the file exists, matches its pin where one is stated, and loads without an exception. A file that is missing is a
failure, not a skip: the gate is meant to run on the machine where the runs are made.
"""

import ast
import hashlib
import json
import os
import sys
from pathlib import Path
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402

import pytest

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
COPY = TWOARM / "episode_t2.py"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _draft_constant(name):
    """A module-level literal of the draft, read from its syntax tree (the draft is a script: importing it runs it)."""
    for node in ast.parse(COPY.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return SL.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level constant of the draft")


def _check(name, path, pin, load):
    """One input: None when the file exists, matches its pin (when given) and loads; else the message that names it."""
    p = Path(path)
    if not p.is_file():
        return f"{name}: {path} does not exist"
    if pin is not None and _sha256(p) != pin:
        return f"{name}: {path} has sha256 {_sha256(p)}, pinned {pin}"
    try:
        load()
    except Exception as err:  # noqa: BLE001 - the message names the input, the path and the cause
        return f"{name}: {path} does not load through the runner's loader ({type(err).__name__}: {err})"
    return None


# The checks run in a fresh interpreter: the asset guard must see no OmniGibson in the process (its data root is set before the import), and a
# loader such as t2_scene_apply.edited_scene imports OmniGibson, so the checks must not share a process with other tests.
_CHECKS = r"""
import json, os, sys, hashlib
from pathlib import Path
TWOARM = Path(sys.argv[1])
sys.path.insert(0, str(TWOARM))
ROOT = TWOARM.parents[1]
from pathlib import Path as P
def _sha256(path): return hashlib.sha256(P(path).read_bytes()).hexdigest()
def _check(name, path, pin, load):
    p = P(path)
    if not p.is_file():
        return f"{name}: {path} does not exist"
    if pin is not None and _sha256(p) != pin:
        return f"{name}: {path} has sha256 {_sha256(p)}, pinned {pin}"
    try:
        load()
    except Exception as err:
        return f"{name}: {path} does not load through the runner's loader ({type(err).__name__}: {err})"
    return None
import ast
sys.path.insert(0, str(TWOARM.parents[2] / "tests"))
import scrubbed_literals as SL
def _draft_constant(name):
    for node in ast.parse((TWOARM / "episode_t2.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return SL.literal_eval(node.value)
    raise AssertionError(f"{name} is not a module-level constant of the draft")
problems = []
import t2_asset_guard
try:
    guard = t2_asset_guard.guard()  # first: the kept objects, the ElRobot USD pins, and the data root (before any OmniGibson import here)
    if guard["data_root"] != os.path.abspath(t2_asset_guard.KITCHEN_DATA_ROOT):
        problems.append(f"asset guard: the data root is {guard['data_root']}, not {t2_asset_guard.KITCHEN_DATA_ROOT}")
except Exception as err:
    problems.append(f"asset guard (t2_asset_guard.guard): {type(err).__name__}: {err}")
try:
    t2_asset_guard.check_robot_pins()
except Exception as err:
    problems.append(f"ElRobot USD pins (t2_asset_guard.check_robot_pins): {type(err).__name__}: {err}")
import knife_blade, knife_mount, t2_kitchen, t2_knife_path, t2_layout, t2_scene_apply, t2_scene_calls, t2_slice, t2_visual_probe
import wrist_mount as wm
mount_path = _draft_constant("WRIST_MOUNT_PATH")
mount_sha = _draft_constant("WRIST_MOUNT_SHA256")
layout_pinned = t2_layout.load_pinned_layout()
checks = [
    _check("wrist mounts (draft WRIST_MOUNT_PATH, pinned)", mount_path, mount_sha, lambda: wm.load_pinned_fixed_mounts(mount_path, mount_sha)),
    _check("T2 layout (t2_layout.LAYOUT, pinned)", t2_layout.LAYOUT, t2_layout.LAYOUT_SHA256, t2_layout.load_pinned_layout),
    _check("T2 layout, the full reader (load_t2_layout)", t2_layout.LAYOUT, t2_layout.LAYOUT_SHA256, t2_layout.load_t2_layout),
    _check("plan both (t2_layout.PLAN_BOTH, pinned): top rows", t2_layout.PLAN_BOTH, t2_layout.PLAN_BOTH_SHA256, lambda: t2_layout.load_plan_rows(64, "top")),
    _check("plan both: bound rows", t2_layout.PLAN_BOTH, t2_layout.PLAN_BOTH_SHA256, lambda: t2_layout.load_plan_rows(64, "bound")),
    _check("plan both: order rule", t2_layout.PLAN_BOTH, t2_layout.PLAN_BOTH_SHA256, t2_layout.plan_order_check),
    _check("plan both: slice thickness json", t2_layout.PLAN_BOTH, t2_layout.PLAN_BOTH_SHA256, t2_slice.load_plan_json),
    _check("kitchen cart (t2_kitchen.CART_FILE, pinned)", t2_kitchen.CART_FILE, t2_kitchen.CART_SHA256, lambda: json.loads(t2_kitchen.CART_FILE.read_bytes())),
    _check("kitchen scene JSON (t2_kitchen.SCENE_FILE, pinned), edited", t2_kitchen.SCENE_FILE, t2_kitchen.SCENE_FILE_SHA256,
           lambda: t2_scene_apply.edited_scene(layout_pinned[0])),
    _check("knife frame (t2_knife_path.KNIFE_FRAME, pinned)", t2_knife_path.KNIFE_FRAME, t2_knife_path.KNIFE_FRAME_SHA256, t2_knife_path.load_t_knife),
    _check("knife mount (knife_mount.load_knife_mount, as the draft calls it)", t2_knife_path.KNIFE_FRAME, None,
           lambda: knife_mount.load_knife_mount(t2_knife_path.KNIFE_FRAME)),
    _check("blade samples (clearance_points.npz)", TWOARM / "clearance_points.npz", None, lambda: knife_blade.load_blade_samples(TWOARM / "clearance_points.npz")),
    _check("collider hulls (collider_hulls.npz)", TWOARM / "collider_hulls.npz", None,
           lambda: t2_visual_probe.part_planes_from_hulls(TWOARM / "collider_hulls.npz")),
    _check("board shape (t2_scene_calls.BOARD_SHAPE_FILE)", t2_scene_calls.BOARD_SHAPE_FILE, None, t2_scene_calls.load_board_shape),
]
problems += [c for c in checks if c]
print(json.dumps(problems))
"""


def test_every_input_the_runner_reads_before_the_boot_is_present_pinned_and_loads(tmp_path):
    import subprocess
    script = tmp_path / "checks.py"
    script.write_text(_CHECKS, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("OMNIGIBSON_DATA_PATH",)}
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{TWOARM}"
    done = subprocess.run([sys.executable, str(script), str(TWOARM)], capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    problems = json.loads(done.stdout.strip().splitlines()[-1])
    assert not problems, "the runner's pinned inputs are not all readable:\n  " + "\n  ".join(problems)


def test_the_draft_names_the_knife_frame_the_knife_path_module_pins():
    import t2_knife_path
    # scrub-induced: the draft writes the path as os.environ.get("SIMFOUNDRY_LOGS", ...) + "/twoarm/...": its tail is what it pins
    base = os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs")
    assert t2_knife_path.KNIFE_FRAME.startswith(base)
    assert f"'{t2_knife_path.KNIFE_FRAME[len(base):]}'" in COPY.read_text(encoding="utf-8")
