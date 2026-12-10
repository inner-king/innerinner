# SPDX-License-Identifier: Apache-2.0
"""--background in the one-arm generator: what the simulator is given for each name, what is refused, and what a stub episode records.

What is checked:

- without the flag, the configs, launch arguments, setup.json arguments and episode keys are those of the base commit (5e2d0e9), for the
  Franka and the ElRobot;
- kitchen_mesh is the 5c mesh (the same config as --visual-background none); kitchen_p1 is the packaged splat (the same config as the
  default); a stub episode records the run's background (its files, removals, and the episode's draws) in setup.json and ep json;
- the four replaced backgrounds are refused before the environment (their placement rule is not frozen), and so is a conflict of names.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting")]

import background_apply as BA  # noqa: E402
import backgrounds as BG  # noqa: E402
import onearm_stub_env as OS  # noqa: E402
from onearm_generator_harness import Stop, configs_without_floor, drop_floor_if_flagged, drop_knife, run_to_environment, without_knife  # noqa: E402
from test_onearm_elrobot_generator import _argv  # noqa: E402
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate

GEN = OS.GEN
BASE_COMMIT = "5e2d0e9"  # the state before --background (the span fix): the flagless run must be that state's


def _base_generator(tmp_path):
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:scripts/cutting/tofu_policy_episodes.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    p = tmp_path / "base_generator" / "tofu_policy_episodes.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src, encoding="utf-8")
    return p


def _plain(obj):
    return json.dumps(obj, sort_keys=True, default=str)


def _argv_default_visual(out, *extra):
    """The standard argv without its --visual-background none: the packaged splat is the default."""
    a = _argv(out, *extra)
    i = a.index("--visual-background")
    del a[i:i + 2]
    return a


def _elrobot_episode_argv(out, base, *extra):
    return _argv(out, "--robot", "elrobot", "--robot-base-json", str(base), "--seeds", "0", "1", *extra)


def _refused_before_the_environment(argv):
    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit):
        run_to_environment(GEN, argv, name="gen_background_refused", environment=environment)
    return built


# ---- without the flag: the base's own ----

def test_without_the_flag_the_franka_and_elrobot_configs_and_setup_arguments_are_the_bases(tmp_path, base_file):
    out = tmp_path / "out"
    for argv in (_argv(out), _argv(out, "--robot", "elrobot", "--robot-base-json", str(base_file))):
        cur = run_to_environment(GEN, argv, name="gen_background_cur")
        base = run_to_environment(_base_generator(tmp_path), without_knife(argv), name="gen_background_base")  # the base has no --knife
        assert _plain(configs_without_floor(cur["configs"], argv)) == _plain(configs_without_floor(base["configs"], argv)), \
            "the config changed without --background"
        assert _plain(drop_floor_if_flagged(drop_knife(cur["setup_args"]), argv)) == _plain(base["setup_args"])
        assert "background" not in cur["setup_args"]


def test_without_the_flag_the_episode_keys_are_the_bases(tmp_path, base_file):
    cur_argv = _elrobot_episode_argv(tmp_path / "cur", base_file)
    cur = OS.run_to_episode(cur_argv, name="gen_background_ep_cur")
    base = OS.run_to_episode(without_knife(_elrobot_episode_argv(tmp_path / "base", base_file)), generator_path=_base_generator(tmp_path),
                             name="gen_background_ep_base")
    assert set(drop_floor_if_flagged(drop_knife(cur["episode"]), cur_argv)) == set(base["episode"]) and "background" not in cur["episode"]
    assert sorted(np.load(cur["npz"]).files) == sorted(np.load(base["npz"]).files)


# ---- the names ----

def test_kitchen_mesh_is_the_five_c_mesh_the_same_config_as_visual_background_none(tmp_path):
    out = tmp_path / "out"
    mesh = run_to_environment(GEN, _argv_default_visual(out, "--background", "kitchen_mesh"), name="gen_background_mesh")
    none = run_to_environment(GEN, _argv(out), name="gen_background_none")  # the standard argv: --visual-background none
    assert _plain(mesh["configs"]) == _plain(none["configs"])


SPLAT_FILES = ("PD_slab4_bg.usdz", "align_v4b.json")


def _splat_here():
    import os

    root = Path(os.environ.get("SIMFOUNDRY_VISUAL_BACKGROUND_ROOT", ROOT / "Data" / "visual_background"))
    return all((root / name).is_file() for name in SPLAT_FILES)


@pytest.mark.skipif(not _splat_here(), reason="the packaged splat's files are not on this machine (SIMFOUNDRY_VISUAL_BACKGROUND_ROOT)")
def test_kitchen_p1_is_the_packaged_splat_the_same_config_as_the_default(tmp_path):
    out = tmp_path / "out"
    p1 = run_to_environment(GEN, _argv_default_visual(out, "--background", "kitchen_p1"), name="gen_background_p1")
    default = run_to_environment(GEN, _argv_default_visual(out), name="gen_background_default")
    assert _plain(p1["configs"]) == _plain(default["configs"])


@pytest.mark.parametrize("name", ["mailbox", "droid1_norobot", "throwaway", "droid2", "droid2_0", "droid2_270"])
def test_a_replaced_background_is_refused_before_the_environment(tmp_path, name):
    assert _refused_before_the_environment(_argv_default_visual(tmp_path / "out", "--background", name)) == []


def test_kitchen_p1_with_visual_background_none_is_a_conflict_refused_before_the_environment(tmp_path):
    assert _refused_before_the_environment(_argv(tmp_path / "out", "--background", "kitchen_p1")) == []  # the standard argv has none


def test_kitchen_mesh_with_another_visual_background_is_a_conflict(tmp_path):
    other = tmp_path / "other_spec.json"
    other.write_text("{}", encoding="utf-8")
    assert _refused_before_the_environment(_argv_default_visual(tmp_path / "out", "--background", "kitchen_mesh",
                                                                "--visual-background", str(other))) == []


# ---- a stub episode records the run's background, and its draws for the episode ----

def _stub_mesh(monkeypatch, tmp_path):
    """The stub's stage has no 5c mesh: the root is a name and the tint is recorded as written (the real tint is CPU-tested in
    test_background_apply.py and test_mesh_tint_usd.py)."""
    monkeypatch.setattr(BA, "mesh_root", lambda scene, background_id: "/World/scene_0/mesh_background_0")
    monkeypatch.setattr(BA, "apply_mesh_tint", lambda stage, root, tint, out_dir, tag, layer_dir=None: [
        {"surface": "/World/scene_0/mesh_background_0/material/surface", "mode": "texture", "texture": "/x/basecolor", "source": "/x/b.png",
         "tinted_png": str(tmp_path / "t.png"), "md5": "0" * 32}])


def test_a_stub_episode_records_the_background_in_setup_and_the_episode(tmp_path, base_file, monkeypatch):
    # the stub's stage has no 5c material: the test gives the apply two fake material prims (the apply itself is the real one)
    _stub_mesh(monkeypatch, tmp_path)
    cap = OS.run_to_episode(_elrobot_episode_argv(tmp_path / "out", base_file, "--background", "kitchen_mesh"), name="gen_background_ep")
    assert cap["episode"] is not None
    bg = cap["episode"]["background"]
    assert bg["id"] == "kitchen_mesh" and bg["files"] == [] and bg["removed"] == []
    assert bg["applied"] == {"lighting": True, "mesh_hue": True, "plate": False}  # read back; the plate is not placed yet
    assert bg["read_back"]["lighting"]["intensity"] == pytest.approx(bg["lighting"]["intensity"])
    assert set(bg["lighting"]) >= {"intensity", "colour_temperature_k", "colour_rgb", "intensity_multiplier"} and bg["seed"] == 0
    setup = json.loads((tmp_path / "out" / "setup.json").read_text(encoding="utf-8"))
    assert setup["background"]["id"] == "kitchen_mesh" and setup["args"]["background"] == "kitchen_mesh"
    assert setup["background"]["background_z_offset_m"] == 0.0
    assert setup["background"]["gpu_verified"] is False  # the GPU check of the skybox, the tint and the plate has not been run
    base_keys = sorted(np.load(cap["npz"]).files)
    flagless = OS.run_to_episode(_elrobot_episode_argv(tmp_path / "flagless", base_file), name="gen_background_ep_flagless")
    assert sorted(np.load(flagless["npz"]).files) == base_keys  # the record changes no array


def test_the_episode_draws_are_the_draws_of_its_own_seed(tmp_path, base_file, monkeypatch):
    _stub_mesh(monkeypatch, tmp_path)
    cap = OS.run_to_episode(_elrobot_episode_argv(tmp_path / "out", base_file, "--background", "kitchen_mesh"), name="gen_background_draws")
    assert cap["episode"]["background"]["lighting"] == BG.sample_lighting(0)  # the episode's seed is 0: its own draw, not the process's
