# SPDX-License-Identifier: Apache-2.0
"""The Franka path of the one-arm generator is unchanged: franka inputs unchanged, against b8255ea.

What is compared: the arguments as parsed (only the two new keys are added), the config passed to og.launch and og.Environment, the knife's USD
path and the robot's placement that edit_scene receives, and each seed's draw. The baseline is b8255ea's generator, read from git, run through
the same stubs (tests/onearm_generator_harness.py). This is an input comparison, not an output one: the GPU run does not reproduce bit for bit
(research 3's NOTES 10-27), so no output is compared here.
"""

import json, os
import subprocess
from pathlib import Path

import pytest

from onearm_generator_harness import run_to_environment

REPO = Path(__file__).resolve().parents[1]
BASELINE_REV = "b8255ea"
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar'))
PHOTO = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/kitchen_full_f20293.png'))
SOURCE_EPISODE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/runs_lidar/gen_a/ep_00000.json'))


def _git_show(path):
    return subprocess.run(["git", "show", f"{BASELINE_REV}:{path}"], cwd=REPO, check=True, capture_output=True).stdout


def _baseline_dir(tmp_path):
    """b8255ea's generator and T module, in a folder of their own (the T module is the same file as this tree's: checked below)."""
    d = tmp_path / "baseline"
    d.mkdir()
    for name in ("tofu_policy_episodes.py", "tofu_og_cut.py"):
        (d / name).write_bytes(_git_show(f"scripts/cutting/{name}"))
    return d / "tofu_policy_episodes.py"


def _argv(out, seeds=(0, 2)):
    return ["--mode", "expert", "--seeds", str(seeds[0]), str(seeds[1]), "--dx", "4.0e-3", "--robot-standoff", "0.60",
            "--robot-side", "stage14", "--food-on-board", "--level-board", "--food-height", "0.03", "--fit-support", "tray",
            "--clear", "--scene", str(SCENE), "--photo", str(PHOTO), "--visual-background", "none", "--out", str(out)]


def _norm(x):
    return json.loads(json.dumps(x, default=str, sort_keys=True))


@pytest.fixture(scope="module")
def inputs_of_both(tmp_path_factory):
    if not SCENE.is_dir() or not PHOTO.is_file():
        pytest.skip("the scene and photo of the source run are not on this machine")
    tmp = tmp_path_factory.mktemp("identity")
    out = tmp / "out"
    base = run_to_environment(_baseline_dir(tmp), _argv(out), name="gen_franka_baseline")
    new = run_to_environment(REPO / "scripts" / "cutting" / "tofu_policy_episodes.py", _argv(out), name="gen_franka_new")
    return base, new


def test_the_tofu_og_cut_module_the_generators_import_is_the_baseline_one():
    diff = subprocess.run(["git", "diff", "--quiet", BASELINE_REV, "--", "scripts/cutting/tofu_og_cut.py"], cwd=REPO)
    assert diff.returncode == 0, "tofu_og_cut.py changed since b8255ea: the baseline comparison would not be the same module"


def test_the_franka_config_and_launch_are_the_baseline_ones(inputs_of_both):
    base, new = inputs_of_both
    assert _norm(new["launch"]) == _norm(base["launch"])
    assert _norm(new["configs"]) == _norm(base["configs"])
    assert "robots" not in new["configs"] and new["configs"]["scene"]["include_robots"] is True


def test_the_franka_knife_path_and_placement_are_the_baseline_ones(inputs_of_both):
    base, new = inputs_of_both
    assert _norm(new["edit_calls"]) == _norm(base["edit_calls"])
    assert new["edit_calls"][0]["knife_usd"].endswith("/knife/chef_knife.usd")


def test_the_franka_draws_are_the_baseline_ones_and_the_source_episodes_draw_is_one_of_them(inputs_of_both):
    base, new = inputs_of_both
    assert _norm(new["draw"]) == _norm(base["draw"])
    if SOURCE_EPISODE.is_file():
        recorded = json.loads(SOURCE_EPISODE.read_text(encoding="utf-8"))["draw"]
        assert _norm(new["draw"][0]) == _norm(recorded)  # the seed-0 draw of the recorded episode, exactly


def test_the_franka_setup_args_gain_only_the_two_robot_keys(inputs_of_both):
    base, new = inputs_of_both
    b, n = _norm(base["setup_args"]), _norm(new["setup_args"])
    assert set(n) - set(b) == {"robot", "robot_base_json"}
    assert n["robot"] == "franka" and n["robot_base_json"] is None
    assert {k: v for k, v in n.items() if k in b} == b


def test_a_changed_franka_value_is_caught(tmp_path):
    """A mutant of the generator with one Franka value changed (the physics rate): its config must differ from the baseline's."""
    if not SCENE.is_dir() or not PHOTO.is_file():
        pytest.skip("the scene and photo of the source run are not on this machine")
    base_path = _baseline_dir(tmp_path)
    base = run_to_environment(base_path, _argv(tmp_path / "out"), name="gen_franka_baseline_m")
    src = (REPO / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    old = '"--physics-hz", type=float, default=120.0'
    assert src.count(old) == 1
    mutant_dir = tmp_path / "mutant"
    mutant_dir.mkdir()
    (mutant_dir / "tofu_policy_episodes.py").write_text(src.replace(old, '"--physics-hz", type=float, default=121.0'), encoding="utf-8")
    mutant = run_to_environment(mutant_dir / "tofu_policy_episodes.py", _argv(tmp_path / "out"), name="gen_franka_mutant")
    assert _norm(mutant["configs"]) != _norm(base["configs"])  # the mutant is caught by the config comparison
