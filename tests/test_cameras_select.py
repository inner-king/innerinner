# SPDX-License-Identifier: Apache-2.0
"""--cameras in the one-arm generator: which cameras are made, recorded and sent to the policy.

What is checked:

- parse_cameras accepts the combinations it verifies and refuses the rest (a name twice, an unknown name, top without --top-camera,
  --top-camera without top, no wrist);
- policy_act_message with the default cameras is the base's act message (the same keys, order and pickle bytes); with top and wrist it
  names them and adds the "cameras" list; the top camera is never sent by default;
- without --cameras the configs, launch arguments, setup.json arguments and episode keys are those of the base commit (253a434), for the
  Franka and the ElRobot;
- with --cameras top,wrist there is no front sensor in the config, and a stub episode records images_top and images_wrist and no
  images_front;
- refusals stop before the environment; and three mutants (front always made, the message's front and wrist fixed, the npz's keys fixed)
  each fail the checks that the good generator passes.
"""

import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting")]

import onearm_stub_env as OS  # noqa: E402
import tofu_policy_episodes as P  # noqa: E402
from onearm_generator_harness import Stop, configs_without_floor, drop_floor_if_flagged, drop_knife, run_to_environment, without_knife  # noqa: E402
from test_onearm_elrobot_generator import _argv  # noqa: E402
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate
from test_top_camera_generator import REAL_CAMERA, SCENE_JSON, good  # noqa: E402
from top_camera_fixture import write  # noqa: E402

GEN = OS.GEN
BASE_COMMIT = "253a434"  # the top camera's commit: the state --cameras must leave unchanged without the flag


def _base_generator(tmp_path):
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
    """One episode: the stub models one episode's food points, so the episode tests run seed 0 alone."""
    return _elrobot_argv(out, base, "--seeds", "0", "1", *extra)


def _refused_before_the_environment(argv):
    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit):
        run_to_environment(GEN, argv, name="gen_cameras_refused", environment=environment)
    return built


# ---- parse_cameras: what is accepted, what is refused ----

@pytest.mark.parametrize("text, top, expected", [
    ("front,wrist", False, ("front", "wrist")),
    ("wrist,front", False, ("wrist", "front")),
    ("top,wrist", True, ("top", "wrist")),
    ("front,wrist,top", True, ("front", "wrist", "top")),
    ("wrist", False, ("wrist",)),  # front may be left out
])
def test_the_names_it_verifies_are_accepted_in_the_order_given(text, top, expected):
    assert P.parse_cameras(text, top) == expected


@pytest.mark.parametrize("text, top, message", [
    ("", False, "empty name"),
    ("front,,wrist", False, "empty name"),
    ("front,lidar", False, "unknown camera 'lidar'"),
    ("front,wrist,wrist", False, "named twice"),
    ("top,wrist", False, "needs --top-camera"),
    ("front,wrist", True, "must name top"),
    ("front", False, "must name wrist"),
])
def test_the_combinations_it_does_not_verify_are_refused(text, top, message):
    with pytest.raises(P.CameraError, match=message):
        P.parse_cameras(text, top)


# ---- policy_act_message: the default is the base's message, the names sent are the ones named ----

def _tick(seed=0):
    rng = np.random.default_rng(seed)
    return {"front": rng.integers(0, 255, (4, 5, 3), dtype=np.uint8), "wrist": rng.integers(0, 255, (4, 5, 3), dtype=np.uint8),
            "top": rng.integers(0, 255, (4, 5, 3), dtype=np.uint8), "cuts_done": 2}


def _base_message(tick, state, env_state, cuts_done):
    """The base's literal (main's conn.send before --cameras), written out here."""
    return {"cmd": "act", "state": P.pack(state), "env_state": P.pack(env_state), "front": P.pack(tick["front"]),
            "wrist": P.pack(tick["wrist"]), "cuts_done": int(cuts_done)}


def test_the_default_act_message_is_the_bases_message_with_the_same_bytes():
    tick, state, env = _tick(), np.arange(9, dtype=np.float32), np.arange(4, dtype=np.float32)
    now = P.policy_act_message(tick, state, env, tick["cuts_done"])
    base = _base_message(tick, state, env, tick["cuts_done"])
    assert list(now) == list(base), "the keys or their order differ from the base's message"
    assert pickle.dumps(now) == pickle.dumps(base), "the default message's bytes differ from the base's"


def test_the_top_camera_is_never_sent_by_default_and_the_named_cameras_are_sent_with_their_list():
    tick, state, env = _tick(), np.arange(9, dtype=np.float32), np.arange(4, dtype=np.float32)
    default = P.policy_act_message(tick, state, env, 2)  # the default send set is front and wrist
    assert "top" not in default and "cameras" not in default
    tw = P.policy_act_message(tick, state, env, 2, ("top", "wrist"))
    assert list(tw) == ["cmd", "state", "env_state", "top", "wrist", "cameras", "cuts_done"]
    assert tw["cameras"] == ["top", "wrist"] and "front" not in tw
    assert np.array_equal(np.frombuffer(tw["top"][2], np.uint8).reshape(4, 5, 3), tick["top"])


def test_a_set_of_front_and_wrist_in_another_order_sends_no_list():
    tick, state, env = _tick(), np.arange(9, dtype=np.float32), np.arange(4, dtype=np.float32)
    msg = P.policy_act_message(tick, state, env, 2, ("wrist", "front"))
    assert "cameras" not in msg and list(msg)[3:5] == ["wrist", "front"]


def test_the_policy_sends_the_cameras_the_generator_chose():
    src = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    assert "policy_act_message(tick, state, blk_now.astype(np.float32), tick[\"cuts_done\"], send_cams)" in src


# ---- without --cameras: the base's configs, launch, setup and episode keys ----

def test_without_the_flag_the_franka_and_elrobot_configs_and_setup_arguments_are_the_bases(tmp_path, base_file):
    out = tmp_path / "out"
    for argv in (_argv(out), _elrobot_argv(out, base_file)):
        cur = run_to_environment(GEN, argv, name="gen_cameras_cur")
        base = run_to_environment(_base_generator(tmp_path), without_knife(argv), name="gen_cameras_base")  # the base has no --knife
        assert _plain(configs_without_floor(cur["configs"], argv)) == _plain(configs_without_floor(base["configs"], argv)), \
            "the config changed without --cameras"
        assert _plain(drop_floor_if_flagged(drop_knife(cur["setup_args"]), argv)) == _plain(base["setup_args"]), \
            "setup.json's arguments changed without --cameras"
        assert "cameras" not in cur["setup_args"], "--cameras is recorded without the flag"


def test_without_the_flag_the_episode_keys_are_the_bases(tmp_path, base_file):
    cur_argv = _episode_argv(tmp_path / "cur", base_file)
    cur = OS.run_to_episode(cur_argv, name="gen_cameras_ep_cur")
    base = OS.run_to_episode(without_knife(_episode_argv(tmp_path / "base", base_file)), generator_path=_base_generator(tmp_path),
                             name="gen_cameras_ep_base")
    assert set(drop_floor_if_flagged(drop_knife(cur["episode"]), cur_argv)) == set(base["episode"])
    assert sorted(np.load(cur["npz"]).files) == sorted(np.load(base["npz"]).files)


# ---- with --cameras top,wrist ----

def test_top_and_wrist_have_no_front_sensor_in_the_config(tmp_path):
    cam = write(tmp_path / "top.json", good())
    cap = run_to_environment(GEN, _argv(tmp_path / "out", "--cameras", "top,wrist", "--top-camera", str(cam)), name="gen_cameras_tw")
    names = [s["name"] for s in cap["configs"]["env"]["external_sensors"]]
    assert "front" not in names and set(names) == {"wrist", "top"}


def test_a_stub_episode_with_top_and_wrist_records_those_two_and_no_front(tmp_path, base_file):
    cam = write(tmp_path / "top.json", good())
    cap = OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--cameras", "top,wrist", "--top-camera", str(cam)),
                            name="gen_cameras_tw_episode")
    assert cap["episode"] is not None and cap["npz"] is not None
    z = np.load(cap["npz"])
    T = z["images_wrist"].shape[0]
    assert "images_front" not in z.files and "images_top" in z.files and "images_wrist" in z.files
    assert z["images_top"].shape == (T, 224, 304, 3) and z["images_wrist"].shape == (T, 224, 224, 3)
    assert cap["episode"]["top_camera"]["sha256"] == hashlib.sha256(cam.read_bytes()).hexdigest()
    setup = json.loads((tmp_path / "out" / "setup.json").read_text(encoding="utf-8"))
    assert setup["args"]["cameras"] == "top,wrist"
    assert cap["cams"]["top"].reads == T, "the top camera is read once per tick (in capture)"
    assert "front" not in cap["cams"]


def test_the_cameras_flag_is_recorded_in_setup_when_it_is_given(tmp_path):
    cap = run_to_environment(GEN, _argv(tmp_path / "out", "--cameras", "front,wrist"), name="gen_cameras_fw")
    assert cap["setup_args"]["cameras"] == "front,wrist"


# ---- refusals before the environment ----

@pytest.mark.parametrize("extra", [
    ["--cameras", "top,wrist"],  # top without --top-camera
    ["--cameras", "front,lidar"],
    ["--cameras", "front"],  # no wrist
    ["--cameras", "front,wrist,wrist"],
    ["--cameras", "front,wrist", "--top-camera", str(REAL_CAMERA)],  # --top-camera without top
])
def test_a_camera_list_the_generator_does_not_verify_is_refused_before_the_environment(tmp_path, extra):
    if "--top-camera" in extra and not REAL_CAMERA.is_file():
        pytest.skip("research 3's camera file is not on this machine")
    assert _refused_before_the_environment(_argv(tmp_path / "out", *extra)) == []


# ---- mutants: each one must fail a check the good generator passes ----

def _mutant(tmp_path, old, new):
    src = GEN.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the mutant's anchor is not unique: {old!r}"
    d = tmp_path / "mutant"
    d.mkdir(exist_ok=True)
    path = d / "tofu_policy_episodes.py"
    path.write_text(src.replace(old, new), encoding="utf-8")
    return path


def test_mutant_front_made_anyway_is_caught_by_the_no_front_sensor_check(tmp_path):
    cam = write(tmp_path / "top.json", good())
    argv = _argv(tmp_path / "out", "--cameras", "top,wrist", "--top-camera", str(cam))
    good_names = [s["name"] for s in run_to_environment(GEN, argv, name="gen_cameras_good")["configs"]["env"]["external_sensors"]]
    assert "front" not in good_names
    mutant = _mutant(tmp_path, 'for n, p, q in (("front", eye, T.look_at(eye, centre_w)), ("wrist", eye, T.look_at(eye, centre_w)))\n               if n in cam_names]',
                     'for n, p, q in (("front", eye, T.look_at(eye, centre_w)), ("wrist", eye, T.look_at(eye, centre_w)))]')
    mut_names = [s["name"] for s in run_to_environment(mutant, argv, name="gen_cameras_mutant_front")["configs"]["env"]["external_sensors"]]
    assert "front" in mut_names, "the mutant should make the front sensor: that is what the check above catches"
    with pytest.raises(AssertionError):
        assert "front" not in mut_names


def _functions(text, names):
    """The named top-level functions of a module's source, as one module (the generator itself is not run again)."""
    import ast

    tree = ast.parse(text)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert [n.name for n in keep] == list(names)
    return ast.Module(body=keep, type_ignores=[])


def test_mutant_message_with_front_and_wrist_fixed_is_caught_by_the_top_message_check(tmp_path):
    text = Path(P.__file__).read_text(encoding="utf-8")
    anchor = "    for n in send_cams:\n        msg[n] = pack(tick[n])\n"
    assert text.count(anchor) == 1
    mutant_text = text.replace(anchor, '    for n in ("front", "wrist"):\n        msg[n] = pack(tick[n])\n')
    ns = {"np": np}
    exec(compile(_functions(mutant_text, ("pack", "policy_act_message")), "mutant", "exec"), ns)  # noqa: S102 - the mutant's two functions
    tick, state, env = _tick(), np.arange(9, dtype=np.float32), np.arange(4, dtype=np.float32)
    assert "top" not in ns["policy_act_message"](tick, state, env, 2, ("top", "wrist"))  # the mutant's message has no top
    with pytest.raises(AssertionError):
        assert "top" in ns["policy_act_message"](tick, state, env, 2, ("top", "wrist"))  # the test above, on the mutant: fails


def test_mutant_npz_with_front_and_wrist_fixed_fails_on_a_top_and_wrist_episode(tmp_path, base_file):
    cam = write(tmp_path / "top.json", good())
    mutant = _mutant(tmp_path, "**{f\"images_{n}\": np.stack([r[n] for r in R]) for n in cam_names},",
                     "images_front=np.stack([r['front'] for r in R]), images_wrist=np.stack([r['wrist'] for r in R]),")
    with pytest.raises(KeyError):  # the mutant writes front, which a top and wrist tick does not have: the good run records none of it
        OS.run_to_episode(_episode_argv(tmp_path / "out", base_file, "--cameras", "top,wrist", "--top-camera", str(cam)),
                          generator_path=mutant, name="gen_cameras_mutant_npz")
    good_cap = OS.run_to_episode(_episode_argv(tmp_path / "out2", base_file, "--cameras", "top,wrist", "--top-camera", str(cam)),
                                 name="gen_cameras_good_npz")
    assert "images_front" not in np.load(good_cap["npz"]).files


# ---- the policy mode's ticks: capture() is called outside step(), so the top frame must come from capture() itself ----

def test_ticks_captured_outside_a_step_as_the_policy_mode_does_each_record_the_top_frame(tmp_path):
    """The policy loop calls run.capture() directly (no step, so no per-step read). Every such tick must carry the top frame, and the
    episode's npz must hold one per tick; the policy message still sends the default cameras only."""
    from test_tofu_policy_probe import FRONT_LENS, WRIST_LENS, _episode_run, _FakeCam
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)

    def cam(position, lens):
        return _FakeCam(torch.from_numpy(rng.integers(0, 256, (6, 8, 4), dtype=np.uint8)),
                        torch.from_numpy(rng.integers(0, 5, (6, 8), dtype=np.int64)),
                        torch.from_numpy(rng.integers(0, 3, (6, 8), dtype=np.int64)), position, lens)

    cams = {"front": cam([0.5, 0.0, 0.5], FRONT_LENS), "wrist": cam([0.0, 0.0, 0.0], WRIST_LENS), "top": cam([0.0, 0.0, 1.0], FRONT_LENS)}
    run = _episode_run(cams)
    run.cam_names = ("front", "wrist", "top")
    for _ in range(4):
        run.capture()
    assert len(run.rec) == 4 and all("top" in r and "front" in r and "wrist" in r for r in run.rec)
    assert cams["top"].reads == 4, "the top camera is read once per capture"
    expected = cams["top"]._obs["rgb"][:, :, :3].numpy()
    assert all(np.array_equal(r["top"], expected) for r in run.rec)
    npz = tmp_path / "ticks.npz"
    P.write_episode_npz(npz, run.rec, [], [np.eye(4, dtype=np.float32)] * 4, np.zeros(7, np.float32), None, None, False,
                        cam_names=("front", "wrist", "top"))
    z = np.load(npz)
    assert z["images_top"].shape == (4, 6, 8, 3) and "images_front" in z.files and "images_wrist" in z.files
    msg = P.policy_act_message(run.rec[-1], np.zeros(9, np.float32), np.zeros(4, np.float32), 0)
    assert "top" not in msg and "cameras" not in msg


# ---- camera_sets: the cameras made and the cameras the policy is sent, in the three cases the policy must keep apart ----

@pytest.mark.parametrize("cameras, top, expected", [
    (None, False, (("front", "wrist"), ("front", "wrist"))),  # no flag: the base's cameras, and the policy's two
    (None, True, (("front", "wrist", "top"), ("front", "wrist"))),  # --top-camera only: the top is made and recorded, never sent
    ("top,wrist", True, (("top", "wrist"), ("top", "wrist"))),  # --cameras names them: the policy is sent those
])
def test_the_three_camera_cases_are_made_and_sent_as_the_policy_needs(cameras, top, expected):
    assert P.camera_sets(cameras, top) == expected


def test_the_generator_takes_both_sets_from_camera_sets():
    src = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    assert "cam_names, send_cams = camera_sets(args.cameras, topcam is not None)" in src


def _camera_sets_mutant(old, new):
    """camera_sets, parse_cameras, CAMERA_NAMES and CameraError with one line replaced (the generator is not run)."""
    import ast as _ast

    text = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the mutant's anchor is not unique: {old!r}"
    tree = _ast.parse(text.replace(old, new))
    names = {"camera_sets", "parse_cameras"}
    keep = [n for n in tree.body if (isinstance(n, _ast.FunctionDef) and n.name in names)
            or (isinstance(n, _ast.ClassDef) and n.name == "CameraError")
            or (isinstance(n, _ast.Assign) and any(getattr(t, "id", "") == "CAMERA_NAMES" for t in n.targets))]
    ns = {}
    exec(compile(_ast.Module(body=keep, type_ignores=[]), "mutant", "exec"), ns)  # noqa: S102 - the mutant's own definitions
    return ns["camera_sets"]


def test_mutant_the_policy_sent_the_cameras_made_without_the_flag_is_caught_by_the_top_only_case():
    """The mutant of the review: without --cameras the policy is sent the cameras made (the top included). The top-only case catches it."""
    mutant = _camera_sets_mutant('        return ("front", "wrist") + (("top",) if top_camera else ()), ("front", "wrist")',
                                 '        made = ("front", "wrist") + (("top",) if top_camera else ())\n        return made, made')
    assert P.camera_sets(None, True)[1] == ("front", "wrist")  # the good function sends the policy front and wrist only
    assert mutant(None, True)[1] != ("front", "wrist"), "the mutant sends the top: the check above rejects it"


def test_mutant_the_named_cameras_are_not_the_ones_sent_is_caught_by_the_named_case():
    mutant = _camera_sets_mutant("    names = parse_cameras(cameras, top_camera)\n    return names, names",
                                 '    names = parse_cameras(cameras, top_camera)\n    return names, ("front", "wrist")')
    assert mutant("top,wrist", True)[1] != ("top", "wrist")
    assert P.camera_sets("top,wrist", True)[1] == ("top", "wrist")
