# SPDX-License-Identifier: Apache-2.0
"""--top-camera in the one-arm generator, on the stub: what the simulator is given, what a stub episode writes, what is refused.

What is checked:

- without the flag, the configs, the launch arguments, setup.json's arguments and the episode's keys are those of the base commit (47d8b4e),
  for the Franka and the ElRobot;
- with the flag, the top sensor is the file's own placement and lens, the front and wrist sensors are the base's, the episode records
  images_top and the file's identity, and the converter's keys are still there;
- a file the checks refuse, a --top-size without the file, and a simulator camera that is not the file's stop before the episode;
- the read-back gate is not a no-op: the mutant without it accepts the wrong camera the test refuses.
"""

import functools, os
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting")]

import onearm_stub_env as OS  # noqa: E402
from onearm_generator_harness import Stop, configs_without_floor, drop_floor_if_flagged, drop_knife, run_to_environment, without_knife  # noqa: E402
from test_onearm_elrobot_generator import SCENE, _argv  # noqa: E402
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate
from top_camera_fixture import camera_json, write  # noqa: E402

GEN = OS.GEN
BASE_COMMIT = "47d8b4e"
REAL_CAMERA = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/topdown_camera_20261128_204306.json'))
SCENE_JSON = SCENE / "s14_og/reconstructed_og_scene.json"  # the generator's T.SCENE_JSON, under the scene folder it is given


@functools.lru_cache(maxsize=None)
def _scene_sha():
    return hashlib.sha256(SCENE_JSON.read_bytes()).hexdigest()


def good(**kw):
    """The fixture camera, fitted in the scene the generator tests run (its scene hash is that scene's)."""
    return camera_json(scene_sha=_scene_sha(), **kw)


def _base_generator(tmp_path):
    """The generator as the base commit has it, written where the harness can load it (its own sibling imports are the same)."""
    src = subprocess.run(["git", "show", f"{BASE_COMMIT}:scripts/cutting/tofu_policy_episodes.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    p = tmp_path / "base_generator" / "tofu_policy_episodes.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src, encoding="utf-8")
    return p


def _plain(obj):
    return json.dumps(obj, sort_keys=True, default=str)


def _elrobot_argv(out, base, *extra):
    return _argv(out, "--robot", "elrobot", "--robot-base-json", str(base), *extra)


def _episode_argv(out, base, *extra):
    """One episode: the stub models one episode's environment (its food points are read once), so the episode tests run seed 0 alone."""
    return _elrobot_argv(out, base, "--seeds", "0", "1", *extra)


def _refused_before_the_environment(argv, tmp_path):
    """Runs the generator up to the environment; it must refuse (SystemExit) and never build the environment."""
    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit):
        run_to_environment(GEN, argv, name="gen_top_refused", environment=environment)
    return built


# ---- without the flag: the base's own configs, launch, setup and episode keys ----

def test_without_the_flag_the_franka_configs_and_setup_arguments_are_the_base_commits(tmp_path):
    out = tmp_path / "out"  # the same out for both runs: --out is one of the recorded arguments
    cur = run_to_environment(GEN, _argv(out), name="gen_top_franka_cur")
    base = run_to_environment(_base_generator(tmp_path), _argv(out), name="gen_top_franka_base")
    assert cur["configs"] is not None and base["configs"] is not None
    assert _plain(cur["configs"]) == _plain(base["configs"]), "the franka config changed without --top-camera"
    assert _plain(cur["launch"]) == _plain(base["launch"])
    assert _plain(drop_knife(cur["setup_args"])) == _plain(base["setup_args"]), "setup.json's arguments changed without --top-camera"
    assert not any(k.startswith("top") for k in cur["setup_args"]), "a --top- argument is recorded without the flag"


def test_without_the_flag_the_elrobot_configs_and_setup_arguments_are_the_base_commits(tmp_path, base_file):
    out = tmp_path / "out"
    argv = _elrobot_argv(out, base_file)
    cur = run_to_environment(GEN, argv, name="gen_top_el_cur")
    base = run_to_environment(_base_generator(tmp_path), without_knife(argv), name="gen_top_el_base")  # no --knife in the base
    assert _plain(configs_without_floor(cur["configs"], argv)) == _plain(configs_without_floor(base["configs"], argv)), \
        "the ElRobot config changed without --top-camera"
    assert _plain(drop_floor_if_flagged(drop_knife(cur["setup_args"]), argv)) == _plain(base["setup_args"])


def test_without_the_flag_the_episode_keys_are_the_base_commits(tmp_path, base_file):
    cur_argv = _episode_argv(tmp_path / "cur", base_file)
    cur = OS.run_to_episode(cur_argv, name="gen_top_ep_cur")
    base = OS.run_to_episode(without_knife(_episode_argv(tmp_path / "base", base_file)), generator_path=_base_generator(tmp_path),
                             name="gen_top_ep_base")
    assert cur["episode"] is not None and base["episode"] is not None
    assert set(drop_floor_if_flagged(drop_knife(cur["episode"]), cur_argv)) == set(base["episode"]), \
        "episode json keys changed without --top-camera"
    assert sorted(np.load(cur["npz"]).files) == sorted(np.load(base["npz"]).files), "npz keys changed without --top-camera"


# ---- with the flag: the sensor, the setup record, the episode's images and identity ----

def test_the_top_sensor_is_the_files_placement_and_lens_and_the_front_and_wrist_are_the_bases(tmp_path):
    path = write(tmp_path / "top.json", good())
    cur = run_to_environment(GEN, _argv(tmp_path / "out", "--top-camera", str(path)), name="gen_top_sensor")
    base = run_to_environment(_base_generator(tmp_path), _argv(tmp_path / "out"), name="gen_top_sensor_base")
    by_name = {s["name"]: s for s in cur["configs"]["env"]["external_sensors"]}
    base_by_name = {s["name"]: s for s in base["configs"]["env"]["external_sensors"]}
    assert set(by_name) == set(base_by_name) | {"top"}
    for name in base_by_name:
        assert _plain(by_name[name]) == _plain(base_by_name[name]), f"the {name} sensor changed"
    top = by_name["top"]
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert top["position"] == doc["position"] and top["orientation"] == doc["orientation"], "the top pose is not the file's own"
    assert top["sensor_kwargs"]["image_width"] == 304 and top["sensor_kwargs"]["image_height"] == 224
    assert top["sensor_kwargs"]["horizontal_aperture"] == 20.995
    assert top["sensor_kwargs"]["focal_length"] == pytest.approx(20.995 / (2 * np.tan(np.radians(doc["hfov_deg"] / 2))), rel=1e-12)
    assert Path(cur["setup_args"]["top_camera"]) == path and cur["setup_args"]["top_size"] is None  # recorded with the flag


def test_a_stub_episode_with_the_top_camera_records_its_images_and_identity_and_the_converters_keys(tmp_path, base_file):
    path = write(tmp_path / "top.json", good())
    cap = OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--top-camera", str(path)), name="gen_top_episode")
    assert cap["episode"] is not None and cap["npz"] is not None
    z = np.load(cap["npz"])
    T = z["images_front"].shape[0]
    assert z["images_top"].shape == (T, 224, 304, 3) and z["images_top"].dtype == np.uint8
    assert len(np.unique(z["images_top"][:, 0, 0, 0])) > 1, "the top frames are all one picture"
    for key in ("cmd", "state", "block", "images_front", "images_wrist"):  # what npz_to_lerobot.py reads
        assert key in z.files
    info = cap["episode"]["top_camera"]
    assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert info["render_size"] == [304, 224] and info["path"] == str(path)
    setup = json.loads((tmp_path / "out" / "setup.json").read_text(encoding="utf-8"))
    assert setup["top_camera"]["sha256"] == info["sha256"]
    assert setup["top_camera"]["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    assert setup["top_camera"]["content"]["hfov_deg"] == 58.0
    rb = setup["top_camera"]["readback"]  # the stub's camera is the file's by construction: the gate's numbers are ~0
    assert max(rb["fx"], rb["fy"], rb["cx"], rb["cy"]) < 0.5 and rb["position_mm"] < 0.1 and rb["rotation_deg"] < 0.01, rb


def test_the_top_camera_is_read_on_the_stub_camera_once_per_tick(tmp_path, base_file):
    path = write(tmp_path / "top.json", good())
    cap = OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--top-camera", str(path)), name="gen_top_reads")
    T = np.load(cap["npz"])["images_front"].shape[0]
    # the read-back gate uses camera_parameters, not get_obs: each recorded tick reads the top's frame exactly once
    assert cap["cams"]["top"].reads == T


def test_the_policy_mode_sends_the_front_and_wrist_only():
    src = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    assert not re.search(r"""tick\[\s*["']top["']\s*\]""", src), "the policy's observation reads the top frame"


# ---- refusals before the environment ----

def test_a_top_size_without_the_file_is_refused_before_the_environment(tmp_path):
    assert _refused_before_the_environment(_argv(tmp_path / "out", "--top-size", "304", "224"), tmp_path) == []


def test_a_file_the_checks_refuse_is_refused_before_the_environment(tmp_path):
    bad = write(tmp_path / "bad.json", good(uv_fit_offset=(0.0, 1.0)))  # the fit is off the sensor's model
    assert _refused_before_the_environment(_argv(tmp_path / "out", "--top-camera", str(bad)), tmp_path) == []
    odd = write(tmp_path / "odd.json", good(hfov_deg=60.0))  # a horizontal field the vertical and focal fields do not match
    assert _refused_before_the_environment(_argv(tmp_path / "out", "--top-camera", str(odd)), tmp_path) == []


def test_a_render_size_that_changes_the_screen_ratio_is_refused_before_the_environment(tmp_path):
    path = write(tmp_path / "top.json", good())
    argv = _argv(tmp_path / "out", "--top-camera", str(path), "--top-size", "306", "224")
    assert _refused_before_the_environment(argv, tmp_path) == []


# ---- the read-back gate: the simulator's camera against the file ----

def _wrong_focal_camera(monkeypatch, extra_px):
    """The stub's top camera with its focal length off by ``extra_px``: the simulator's lens is not the file's."""
    original = OS.FakeCamera.camera_parameters.fget

    def wrong(self):
        params = original(self)
        if self.name == "top":
            fx = self._config_focal * self.width / self.horizontal_aperture  # the stub's own lens, as its projection carries it
            P = np.asarray(params["cameraProjection"], float).reshape(4, 4)
            P[0, 0] = 2 * (fx + extra_px) / self.width
            params = dict(params, cameraProjection=P.reshape(-1).tolist())
        return params

    monkeypatch.setattr(OS.FakeCamera, "camera_parameters", property(wrong))


def test_the_gate_refuses_a_simulator_camera_whose_focal_is_not_the_files(tmp_path, base_file, monkeypatch):
    path = write(tmp_path / "top.json", good())
    _wrong_focal_camera(monkeypatch, extra_px=3.0)
    with pytest.raises(SystemExit, match="refused.*not the JSON's"):
        OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--top-camera", str(path)), name="gen_top_gate_wrong")


def test_the_gate_passes_the_stub_camera_that_is_the_files(tmp_path, base_file):
    path = write(tmp_path / "top.json", good())
    cap = OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--top-camera", str(path)), name="gen_top_gate_good")
    assert cap["episode"] is not None


def test_mutant_without_the_read_back_gate_accepts_the_wrong_camera_the_test_refuses(tmp_path, base_file, monkeypatch):
    """Control: with the gate's call disabled the wrong camera runs, so the refusal test above is what catches the missing gate."""
    src = GEN.read_text(encoding="utf-8")
    anchor = '            top_readback = TC.check_readback(topcam, T.np_(cp["cameraViewTransform"]), T.np_(cp["cameraProjection"]),'
    assert src.count(anchor) == 1, "the gate's anchor is not unique"
    d = tmp_path / "mutant"
    d.mkdir()
    mutant = d / "tofu_policy_episodes.py"
    mutant.write_text(src.replace(anchor, anchor.replace("top_readback = TC.check_readback(", "top_readback = None and TC.check_readback("),
                                  1), encoding="utf-8")
    path = write(tmp_path / "top.json", good())
    _wrong_focal_camera(monkeypatch, extra_px=3.0)
    cap = OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--top-camera", str(path)), generator_path=mutant,
                            name="gen_top_gate_mutant")
    assert cap["episode"] is not None, "the mutant should run the episode: that is what makes the gate's refusal the control"
    with pytest.raises(SystemExit):  # the good generator refuses the same camera, so the test above would fail on the mutant
        OS.run_to_episode(_episode_argv(tmp_path / "out2", base_file, "--top-camera", str(path)), name="gen_top_gate_good2")


def test_a_camera_fitted_in_another_scene_is_refused_before_the_environment(tmp_path):
    other = write(tmp_path / "other_scene.json", camera_json(scene_sha="2" * 64))
    assert _refused_before_the_environment(_argv(tmp_path / "out", "--top-camera", str(other)), tmp_path) == []


@pytest.mark.skipif(not REAL_CAMERA.is_file(), reason="research 3's camera file is not on this machine")
def test_the_real_camera_file_builds_the_top_sensor_at_its_own_pose_and_the_render_size(tmp_path):
    cap = run_to_environment(GEN, _argv(tmp_path / "out", "--top-camera", str(REAL_CAMERA)), name="gen_top_real_file")
    top = next(x for x in cap["configs"]["env"]["external_sensors"] if x["name"] == "top")
    doc = json.loads(REAL_CAMERA.read_text(encoding="utf-8"))
    assert top["position"] == doc["position"] and top["orientation"] == doc["orientation"]
    assert (top["sensor_kwargs"]["image_width"], top["sensor_kwargs"]["image_height"]) == (1179, 867)
