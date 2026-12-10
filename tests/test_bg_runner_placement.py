# SPDX-License-Identifier: Apache-2.0
"""A replaced background in the one-arm generator: the placement file's refusal checks, the scene dict's edit and the records
(CODER_BRIEF_bg_runner). The writer is tested in test_bg_write_placement.py.

The generator runs on the CPU stub up to og.Environment (and one stub episode), with placement documents built for the run's own
files.
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest
from scipy.spatial.transform import Rotation as Rot

pytest.importorskip("torch")  # the generator's stub (onearm_stub_env) needs it: the simfoundry environment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting")]

import background_placement as BP  # noqa: E402
import backgrounds as BG  # noqa: E402
import onearm_stub_env as OS  # noqa: E402
from onearm_generator_harness import Stop, configs_without_floor, drop_floor_if_flagged, drop_knife, run_to_environment, without_knife  # noqa: E402
from test_backgrounds_generator import _plain  # noqa: E402
from test_onearm_elrobot_generator import SCENE, _argv  # noqa: E402
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate
from top_camera_fixture import camera_json, write  # noqa: E402

GEN = OS.GEN
SCENE_JSON = SCENE / "s14_og/reconstructed_og_scene.json"
REPLACED = ("mailbox", "droid1_norobot", "throwaway", "droid2", "droid2_0", "droid2_270")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ the generator
class Run:
    """The generator's inputs for a replaced background: the base file, a top camera fitted in the test scene, a stand-in USD and
    usdz, and a placement document made from those files."""

    def __init__(self, tmp, base, background="mailbox", trial=True):
        self.tmp, self.background = tmp, background
        self.base = tmp / "robot_base.json"
        self.base.write_bytes(Path(base).read_bytes())
        self.camera = write(tmp / "top.json", camera_json(scene_sha=sha(SCENE_JSON)))
        self.usd, self.usdz = tmp / "placed_bg.usd", tmp / "placed_bg.usdz"
        self.usd.write_bytes(b"placed usd stand-in")
        self.usdz.write_bytes(b"placed usdz stand-in")
        R = Rot.from_euler("xyz", [0.01, -0.02, 1.3])
        entry = lambda p: {"path": str(p), "sha256": sha(p)}  # noqa: E731
        self.doc = {
            "schema": "bg_placement/v1", "background_id": background, "trial": trial, "psi_deg": 0.0, "c_star_xy": [0.1, 0.2],
            "c_g_xy": [-0.1986, 0.0099], "h_m": -0.01994, "dz_m": 0.01994, "z_offset_m": BG.z_offset_m(background),
            "R_new": R.as_matrix().tolist(), "t_new": [0.3, -0.4, 0.01994], "pos": [0.3, -0.4, 0.01994],
            "ori_xyzw": R.as_quat().tolist(), "conditions": {}, "tool": {},
            "inputs": {"usd": entry(self.usd), "usd_layers": [entry(self.usdz)], "robot_base_json": entry(self.base),
                       "top_camera_json": entry(self.camera), "scene_json": entry(SCENE_JSON)}}

    def placement(self, doc=None, name="mailbox_TRIAL.json"):
        path = self.tmp / name
        path.write_text(json.dumps(self.doc if doc is None else doc))
        return path

    def argv(self, placement, out="out", *extra):
        return _argv(self.tmp / out, "--robot", "elrobot", "--robot-base-json", str(self.base), "--top-camera", str(self.camera),
                     "--background", self.background, "--background-placement", str(placement), *extra)


def _refusal(argv):
    """The generator's refusal message; the environment must never be built."""
    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit) as err:
        run_to_environment(GEN, argv, name="gen_placement_refused", environment=environment)
    assert built == []
    return str(err.value.code)


def _scene_of(cap):
    return cap["configs"]["scene"]["scene_file"]


@pytest.mark.parametrize("background", REPLACED)
def test_a_placed_background_gives_the_environment_its_usd_pose_and_takes_the_kitchen_objects_out(tmp_path, base_file, background):
    run = Run(tmp_path, base_file, background)
    cap = run_to_environment(GEN, run.argv(run.placement()), name="gen_placement_ok")
    flagless_argv = [a for a in run.argv(run.placement(name="x.json"))]
    i = flagless_argv.index("--background")
    del flagless_argv[i:i + 4]
    flagless = run_to_environment(GEN, flagless_argv, name="gen_placement_flagless")
    scene, before = _scene_of(cap), _scene_of(flagless)
    mesh = scene["objects_info"]["init_info"]["mesh_background_0"]["args"]
    assert mesh["usd_path"] == str(run.usd) and mesh["visual_only"] is True and mesh["fixed_base"] is True
    assert mesh["expected_file_hash"] == hashlib.md5(run.usd.read_bytes()).hexdigest()
    root = scene["state"]["registry"]["object_registry"]["mesh_background_0"]["root_link"]
    assert root["pos"] == run.doc["pos"] and root["ori"] == run.doc["ori_xyzw"]  # the file's pose, nothing added (C's offset too)
    assert root["lin_vel"] == [0.0, 0.0, 0.0] and root["ang_vel"] == [0.0, 0.0, 0.0]
    kitchen = json.loads(SCENE_JSON.read_text())["objects_info"]["init_info"]
    removed = [r["name"] for r in BG.removed_objects(kitchen, background)]
    assert removed, "the test scene holds kitchen objects to take out"
    for name in removed:
        assert name not in scene["objects_info"]["init_info"] and name not in scene["state"]["registry"]["object_registry"]
        assert name in before["objects_info"]["init_info"]  # the control: without the background they are there
    # every other object, the board among them, is the flagless run's, entry and pose
    keep = set(before["objects_info"]["init_info"]) - set(removed) - {"mesh_background_0"}
    assert keep == set(scene["objects_info"]["init_info"]) - {"mesh_background_0"}
    for name in keep:
        assert _plain(scene["objects_info"]["init_info"][name]) == _plain(before["objects_info"]["init_info"][name]), name
        assert _plain(scene["state"]["registry"]["object_registry"][name]) == _plain(
            before["state"]["registry"]["object_registry"][name]), name
    rest = lambda c: _plain({k: v for k, v in c["configs"].items() if k != "scene"})  # noqa: E731
    assert rest(cap) == rest(flagless)  # the robot, the pedestal, the cameras and the physics are the same


def test_the_kitchen_and_franka_configs_are_the_base_commits(tmp_path, base_file):
    out = tmp_path / "out"
    elrobot = ["--robot", "elrobot", "--robot-base-json", str(base_file)]
    kitchen = _argv(out, *elrobot, "--background", "kitchen_mesh")
    for argv in (_argv(out), _argv(out, *elrobot), kitchen):
        cur = run_to_environment(GEN, argv, name="gen_placement_cur")
        base = run_to_environment(_base_generator_241(tmp_path), without_knife(argv), name="gen_placement_base")  # the base has no --knife
        assert _plain(configs_without_floor(cur["configs"], argv)) == _plain(configs_without_floor(base["configs"], argv))
        assert _plain(drop_floor_if_flagged(drop_knife(cur["setup_args"]), argv)) == _plain(base["setup_args"])


def _base_generator_241(tmp_path):
    import subprocess

    src = subprocess.run(["git", "show", "241444b:scripts/cutting/tofu_policy_episodes.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    p = tmp_path / "base241" / "tofu_policy_episodes.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src, encoding="utf-8")
    return p


# ---- the refusals: the control is the same run with the unchanged document ----

def test_the_unchanged_document_is_accepted(tmp_path, base_file):
    run = Run(tmp_path, base_file)
    assert run_to_environment(GEN, run.argv(run.placement()), name="gen_placement_control")["configs"] is not None


@pytest.mark.parametrize("change, names", [
    (lambda d: d.update(background_id="droid2"), "the run's --background"),
    (lambda d: d["inputs"]["robot_base_json"].update(sha256="0" * 64), "robot_base_json"),
    (lambda d: d["inputs"]["top_camera_json"].update(sha256="0" * 64), "top_camera_json"),
    (lambda d: d["inputs"]["scene_json"].update(sha256="0" * 64), "scene_json"),
    (lambda d: d["inputs"]["usd"].update(sha256="0" * 64), "usd:"),
    (lambda d: d["inputs"]["usd_layers"][0].update(sha256="0" * 64), "usd_layer 0"),
    (lambda d: d.update(schema="bg_placement/v2"), "schema"),
    (lambda d: d.pop("trial"), "missing keys"),
    (lambda d: d.update(ori_xyzw=[d["ori_xyzw"][3], *d["ori_xyzw"][:3]]), "xyzw"),
    (lambda d: d.update(dz_m=d["dz_m"] + 0.02), "h + dz"),
], ids=["background", "base", "camera", "scene", "usd", "usdz", "schema", "trial_key", "wxyz", "top"])
def test_one_changed_value_is_refused_before_the_environment(tmp_path, base_file, change, names):
    run = Run(tmp_path, base_file)
    doc = copy.deepcopy(run.doc)
    change(doc)
    assert names in _refusal(run.argv(run.placement(doc)))


@pytest.mark.parametrize("which", ["base", "usd", "usdz"])
def test_a_file_changed_by_one_byte_is_refused_with_the_trial_file(tmp_path, base_file, which):
    run = Run(tmp_path, base_file)
    placement = run.placement()
    assert run.doc["trial"] is True
    target = {"base": run.base, "usd": run.usd, "usdz": run.usdz}[which]
    target.write_bytes(target.read_bytes() + b" ")  # one byte; the base stays the same JSON
    message = _refusal(run.argv(placement))
    assert "sha256" in message and {"base": "robot_base_json", "usd": "usd:", "usdz": "usd_layer"}[which] in message


@pytest.mark.parametrize("background", REPLACED)
def test_a_replaced_background_without_its_placement_is_refused(tmp_path, base_file, background):
    run = Run(tmp_path, base_file, background)
    argv = run.argv(run.placement())
    i = argv.index("--background-placement")
    del argv[i:i + 2]
    assert "--background-placement" in _refusal(argv)


@pytest.mark.parametrize("extra", [["--background", "kitchen_mesh"], []], ids=["kitchen", "no_background"])
def test_a_placement_for_no_replaced_background_is_refused(tmp_path, base_file, extra):
    run = Run(tmp_path, base_file)
    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(run.base), "--background-placement",
                 str(run.placement()), *extra)
    assert "--background-placement" in _refusal(argv)


@pytest.mark.parametrize("drop", ["--top-camera", "--robot"])
def test_a_replaced_background_needs_the_elrobot_and_the_top_camera(tmp_path, base_file, drop):
    run = Run(tmp_path, base_file)
    argv = run.argv(run.placement())
    i = argv.index(drop)
    del argv[i:i + 2]
    if drop == "--robot":  # the Franka's run: no base file and no knife either
        i = argv.index("--robot-base-json")
        del argv[i:i + 2]
        argv[:] = without_knife(argv)
    assert "--top-camera" in _refusal(argv)


def test_another_visual_background_with_a_replaced_one_is_a_conflict(tmp_path, base_file):
    run = Run(tmp_path, base_file)
    other = tmp_path / "other_spec.json"
    other.write_text("{}")
    argv = run.argv(run.placement())
    argv[argv.index("--visual-background") + 1] = str(other)
    assert "two backgrounds" in _refusal(argv)


def test_the_default_splat_is_not_put_over_a_placed_background(tmp_path, base_file):
    run = Run(tmp_path, base_file)
    argv = run.argv(run.placement())
    i = argv.index("--visual-background")
    del argv[i:i + 2]  # the default is the packaged splat, which would take mesh_background_0 out
    cap = run_to_environment(GEN, argv, name="gen_placement_default_visual")
    assert _scene_of(cap)["objects_info"]["init_info"]["mesh_background_0"]["args"]["usd_path"] == str(run.usd)
    assert "gs_background" not in _scene_of(cap)["objects_info"]["init_info"]


@pytest.mark.parametrize("trial", [True, False])
def test_a_trial_placement_is_announced_in_the_first_line(tmp_path, base_file, capsys, trial):
    run = Run(tmp_path, base_file, trial=trial)
    capsys.readouterr()
    run_to_environment(GEN, run.argv(run.placement()), name="gen_placement_trial_line")
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    if trial:
        assert lines[0].startswith("[eps] TRIAL background placement")
    else:
        assert not any("TRIAL" in line for line in lines)


@pytest.mark.parametrize("trial", [True, False])
def test_a_stub_episode_records_the_placement_in_setup_and_the_episode(tmp_path, base_file, trial):
    # the apply is the real one: no 5c mesh is looked for off kitchen_mesh, and the skybox is the stub's
    run = Run(tmp_path, base_file, "droid1_norobot", trial=trial)
    placement = run.placement()
    cap = OS.run_to_episode(run.argv(placement, "out", "--seeds", "0", "1"), name="gen_placement_episode")
    assert cap["episode"] is not None
    setup = json.loads((tmp_path / "out" / "setup.json").read_text())
    bg = setup["background"]
    p = bg["placement"]
    assert p["path"] == str(placement) and p["sha256"] == sha(placement) and p["trial"] is trial
    assert p["checks"]["robot_base_json"] == sha(run.base) and p["checks"]["usd"] == sha(run.usd)
    assert bg["background_mesh_in_obstacles"] is False
    assert bg["background_z_offset_m"] == 0.020  # D3 1.7's key: recorded; the pose is the placement's
    kitchen = json.loads(SCENE_JSON.read_text())["objects_info"]["init_info"]
    assert bg["removed"] == BG.removed_objects(kitchen, "droid1_norobot")  # D3 1.6's key
    assert [f["role"] for f in bg["files"]] == ["background_usd", "background_usd_layer"]
    assert setup["scene_changes"]["background_placement"]["removed"] == [r["name"] for r in bg["removed"]]
    assert setup["args"]["background_placement"] == str(placement)
    assert cap["episode"]["background"]["placement"]["sha256"] == sha(placement)
    assert cap["episode"]["background"]["applied"] == {"lighting": True, "mesh_hue": False, "plate": False}  # no hue off the 5c mesh


@pytest.mark.parametrize("broken, names", [
    (lambda s: s["objects_info"]["init_info"].pop("mesh_background_0"), "no mesh_background_0"),
    (lambda s: s["objects_info"]["init_info"]["mesh_background_0"]["args"].update(visual_only=False), "visual_only"),
    (lambda s: s["state"]["registry"]["object_registry"].pop("iter_x"), "not in the scene"),
])
def test_the_scene_edit_refuses_a_scene_it_does_not_fit(tmp_path, broken, names):
    usd = tmp_path / "a.usd"
    usd.write_bytes(b"x")
    scene = {"objects_info": {"init_info": {"mesh_background_0": {"args": {"visual_only": True}}, "iter_x": {"args": {}}}},
             "state": {"registry": {"object_registry": {"mesh_background_0": {"root_link": {}}, "iter_x": {"root_link": {}}}}}}
    broken(scene)
    with pytest.raises(BP.PlacementError, match=names):
        BP.apply_to_scene(scene, {"usd_path": str(usd), "pos": [0, 0, 0], "ori_xyzw": [0, 0, 0, 1]}, [{"name": "iter_x"}])
