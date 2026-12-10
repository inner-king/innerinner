# SPDX-License-Identifier: Apache-2.0
"""The stub dry run (scripts/elrobot/twoarm/dry_run_stub.py): the draft's main() on the real pinned inputs reaches its first simulator call.

Three configurations, each a subprocess: the two cut speeds and the camera-guard-only run. Each must reach the simulator call (og.Environment, in
make_env, block "O environment") and exit 0, with the progress markers before it printed and the markers after it not. Three mutants of the
draft, each committed in a temporary worktree (the runner refuses a dirty tree), must each fail: a top-level read of right_poses (this bug), a wrong
wrist-mount pin, and a simulator attribute the stub does not have (the stub is strict). The temporary worktree is removed afterwards.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
COPY = TWOARM / "episode_t2.py"
STUB = TWOARM / "dry_run_stub.py"
USD3 = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v3/objects/robot/elrobot/usd/elrobot.usda')
KNIFE = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_usd/final/elrobot_b1_007_v4_knife/objects/robot/elrobot/usd/knife_wrist.usda')
LAYOUT = ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout_kitchen/stage2_board80_y0102_20261115/y0102_D020_psi180_lat30_lean20_d22/layout.json'
))
MOUNT_PIN = '"0819a558d362ef0d655a5ac92199af1444ac64ce224d2d76f22cfbd3441dd4ef"'


def _env(tree, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("T2_DRY_RUN", "CAMERA_GUARD_ONLY", "WRIST_MOUNTS_JSON", "V_CUT_M_S")}
    env.update({"PYTHONPATH": f"{tree}{os.pathsep}{tree / 'scripts' / 'elrobot' / 'twoarm'}",
                "OMNIGIBSON_DATA_PATH": (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/datasets_lidar'),
                "LD_LIBRARY_PATH": (os.environ.get("SIMFOUNDRY_COMPAT_LIBS", "compat_libs") + '/lib'), "CUDA_VISIBLE_DEVICES": ""})
    env.update(extra)
    return env


def _run(tree, out, **extra):
    stub = tree / "scripts" / "elrobot" / "twoarm" / "dry_run_stub.py"
    return subprocess.run([sys.executable, str(stub), USD3, KNIFE, LAYOUT, str(out), "stub"], capture_output=True, text=True,
                          cwd=str(tree), env=_env(tree, **extra), timeout=900)


def _make_env_line():
    for node in ast.walk(ast.parse(COPY.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and "make_env" in ast.unparse(node.value.func):
            return node.lineno
    raise AssertionError("the draft has no make_env assignment")


@pytest.mark.parametrize("extra", [
    {"V_CUT_M_S": "0.03"},
    {"V_CUT_M_S": "0.075"},
    {"V_CUT_M_S": "0.03", "CAMERA_GUARD_ONLY": "1"},
], ids=["speed-0.03", "speed-0.075", "guard-only-0.03"])
def test_the_draft_reaches_the_first_simulator_call_in_the_environment_block_with_the_markers_before_it(tmp_path, extra):
    out = tmp_path / "out"
    done = _run(ROOT, out, **extra)
    assert done.returncode == 0, done.stderr[-3000:]
    line = _make_env_line()
    assert f"reached the first simulator call at episode_t2.py line {line} in block 'O environment'" in done.stdout, done.stdout[-1500:]
    assert "t2-phase: start guard passed" in done.stdout and "t2-phase: omnigibson imported" in done.stdout, done.stdout
    assert "t2-phase: environment created" not in done.stdout, "the marker after the simulator call must not print"
    assert not out.exists(), "a dry run writes nothing to the output folder"


def _mutant_run(tmp_path, transform, target="scripts/elrobot/twoarm/episode_t2.py", **extra):
    """The draft (or the file named by target) with one change, committed in a temporary worktree of HEAD; the stub runs from that worktree."""
    tree = tmp_path / "tree"
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(tree), "HEAD"], check=True, capture_output=True)
    try:
        copy = tree / target
        copy.write_text(transform(copy.read_text(encoding="utf-8")), encoding="utf-8")
        subprocess.run(["git", "-C", str(tree), "commit", "-q", "-am", "mutant"], check=True, capture_output=True)
        return _run(tree, tmp_path / "out", **extra)
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(tree)], check=False, capture_output=True)


def _insert_before_make_env(text, line_text):
    anchor = "    env = t2_scene_apply.make_env("
    assert text.count(anchor) == 1
    return text.replace(anchor, line_text + "\n" + anchor)


def test_a_top_level_right_poses_read_before_the_environment_fails_by_its_key_error(tmp_path):
    done = _mutant_run(tmp_path, lambda t: _insert_before_make_env(t, '    _probe = t2_layout.load_t2_layout()["right_poses"]  # the mutant'),
                       V_CUT_M_S="0.03")
    assert done.returncode != 0 and "KeyError: 'right_poses'" in done.stderr
    assert "reached the first simulator call" not in done.stdout


def test_a_wrong_wrist_mount_pin_fails_before_the_import_by_its_refusal(tmp_path):
    def wrong_pin(text):
        assert text.count(MOUNT_PIN) == 1
        return text.replace(MOUNT_PIN, '"' + "0" * 64 + '"')

    done = _mutant_run(tmp_path, wrong_pin, V_CUT_M_S="0.03")
    assert done.returncode != 0 and "refused: the T2 wrist mount file" in done.stderr
    assert "t2-phase: omnigibson imported" not in done.stdout


def test_a_simulator_attribute_the_stub_does_not_have_fails_the_stub_run(tmp_path):
    done = _mutant_run(tmp_path, lambda t: _insert_before_make_env(t, "    og.sim.step_physics()"), V_CUT_M_S="0.03")
    assert done.returncode != 0 and "is not part of the stub" in done.stderr
    assert "reached the first simulator call" not in done.stdout


def _insert_after(text, anchor, line_text):
    assert text.count(anchor) == 1, anchor
    return text.replace(anchor, anchor + line_text + "\n")


WARP_GATE = "'warp' is in sys.modules at the import of omnigibson"


def test_a_solver_import_at_module_level_binds_warp_before_kit_and_the_stub_refuses_at_the_import_of_omnigibson(tmp_path):
    """The slot 1 failure's cause: a solver module imported before Kit binds the pip warp. The gate sees it at the first OmniGibson import."""
    done = _mutant_run(tmp_path, lambda t: _insert_after(t, "import t2_particles\n", "import t2_mpm_tofu  # the mutant: a module-level solver import"),
                       V_CUT_M_S="0.03")
    assert done.returncode != 0 and WARP_GATE in done.stderr, done.stderr[-2000:]
    assert "reached the first simulator call" not in done.stdout


def test_the_old_import_module_start_guard_binds_warp_before_kit_and_the_stub_refuses_at_the_import_of_omnigibson(tmp_path):
    """The start guard as it was (an import of each solver file, not a find_spec): the same gate refuses it."""
    def old_guard(text):
        anchor = "spec = importlib.util.find_spec(name)"
        assert text.count(anchor) == 1, anchor
        return text.replace(anchor, "spec = importlib.import_module(name).__spec__  # the mutant: the old import")

    done = _mutant_run(tmp_path, old_guard, target="scripts/elrobot/twoarm/t2_start_guard.py", V_CUT_M_S="0.03")
    assert done.returncode != 0 and WARP_GATE in done.stderr, done.stderr[-2000:]
    assert "reached the first simulator call" not in done.stdout
