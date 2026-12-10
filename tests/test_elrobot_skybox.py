# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""--skybox {og, neutral} (2026-12-03): the ElRobot's runs state the dome's texture. neutral is a grey of the board luminance of sky.jpg
(neutral_sky.py) in the place of the blue picture, so the drawn colour temperature reaches the board; the picture is made here and
recorded. Required for --robot elrobot, recorded in setup.json and each episode, one value per bundle at the second door and in a dataset;
the Franka's runs keep OmniGibson's sky and refuse the flag."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate (a fixture)

SKY = Path("/data/datasets/behavior-1k/omnigibson-robot-assets/models/background/sky.jpg")


# ---- the picture ----

def test_the_neutral_picture_is_one_grey_the_same_bytes_every_time(tmp_path):
    import numpy as np
    from PIL import Image

    import neutral_sky as N

    a, b = N.write_neutral_sky(tmp_path / "a" / "sky.png"), N.write_neutral_sky(tmp_path / "b.png")
    assert a["sha256"] == b["sha256"] == hashlib.sha256((tmp_path / "b.png").read_bytes()).hexdigest()
    px = np.asarray(Image.open(tmp_path / "b.png").convert("RGB"))
    assert px.shape[:2] == (N.SIZE[1], N.SIZE[0]) and (px == N.GREY_8BIT).all(), "one grey, three equal channels"
    assert a["grey_8bit"] == 176 and a["linear"] == pytest.approx(0.4341, abs=2e-4) and a["source_luminance_linear"] == 0.43198
    assert abs(a["linear"] - a["source_luminance_linear"]) / a["source_luminance_linear"] < 0.01, "the 8-bit grey is within 1 % of the target"


def test_the_grey_is_the_board_luminance_of_the_blue_sky_where_that_picture_is_on_this_machine():
    """The constant is a measurement of sky.jpg: the irradiance on an upward face, rows weighted by cos(theta) sin(theta) over the upper
    hemisphere (research 3's report and the module's text). Measured again here."""
    if not SKY.is_file():
        pytest.skip("sky.jpg is not on this machine")
    import numpy as np
    from PIL import Image

    import neutral_sky as N

    im = np.asarray(Image.open(SKY).convert("RGB")).astype(np.float64) / 255
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    y = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).mean(axis=1)
    theta = (np.arange(len(y)) + 0.5) / len(y) * np.pi
    up = theta < np.pi / 2
    w = np.cos(theta[up]) * np.sin(theta[up])
    assert float((y[up] * w).sum() / w.sum()) == pytest.approx(N.LUMINANCE_LIN, abs=2e-5)
    rgb = (lin.mean(axis=1)[up] * w[:, None]).sum(axis=0) / w.sum()
    assert rgb[2] / rgb[0] > 2.0, "the premise: the og sky is blue (the reason for the neutral one)"


def test_the_dome_texture_reads_back_as_an_asset_path_in_at_signs():
    """OmniGibson's texture_file_path getter is str(Sdf.AssetPath), '@<path>@' (checked with pxr); the runner's read-back check strips it."""
    import neutral_sky as N

    assert N.asset_path("@/tmp/x/neutral_sky.png@") == "/tmp/x/neutral_sky.png"
    assert N.asset_path("/tmp/x/neutral_sky.png") == "/tmp/x/neutral_sky.png"
    assert N.asset_path("@") == "@" and N.asset_path("") == ""
    try:
        from pxr import Sdf
    except ImportError:
        return
    assert N.asset_path(str(Sdf.AssetPath("/tmp/x/a.png"))) == "/tmp/x/a.png"


# ---- the runner ----

def _to_environment(argv, name):
    from onearm_generator_harness import Stop, run_to_environment
    import onearm_stub_env as OS

    def environment(configs):
        raise Stop()

    try:
        cap = run_to_environment(OS.GEN, argv, name=name, environment=environment)
    except SystemExit as err:
        return err, None
    return None, cap


def _needs_scene():
    pytest.importorskip("torch")
    from test_onearm_elrobot_generator import SCENE

    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")


def test_the_elrobot_needs_the_flag_and_the_franka_refuses_it(tmp_path, capsys, base_file):
    _needs_scene()
    from test_onearm_elrobot_generator import _argv

    robot = ("--robot", "elrobot", "--robot-base-json", str(base_file))
    err, _ = _to_environment(_argv(tmp_path / "a", *robot, sky=None), "gen_sky_none")
    assert err is not None and "needs --skybox og or neutral (no default)" in capsys.readouterr().err
    err, _ = _to_environment(_argv(tmp_path / "b", *robot, "--skybox", "blue"), "gen_sky_bad")
    assert err is not None and "invalid choice: 'blue'" in capsys.readouterr().err
    for mode in ("og", "neutral"):
        err, cap = _to_environment(_argv(tmp_path / mode, *robot, sky=mode), f"gen_sky_{mode}")
        assert err is None and cap["args"].skybox == mode
    err, _ = _to_environment(_argv(tmp_path / "f", "--skybox", "og"), "gen_sky_franka")
    assert err is not None and "--skybox needs --robot elrobot" in capsys.readouterr().err


def test_the_records_name_the_sky_and_the_franka_setup_has_no_skybox_key():
    import types

    import tofu_policy_episodes as T

    assert T.skybox_record(types.SimpleNamespace(skybox="og")) == {"mode": "og", "source": "CLI"}
    rec = T.skybox_record(types.SimpleNamespace(skybox="neutral", neutral_sky_record={"sha256": "x"}))
    assert rec == {"mode": "neutral", "source": "CLI", "neutral": {"sha256": "x"}}
    franka = T.setup_args(types.SimpleNamespace(skybox=None, neutral_sky_record=None, visual_background=None))
    assert "skybox" not in franka and "neutral_sky_record" not in franka, "a Franka run writes the setup.json it wrote before"
    el = T.setup_args(types.SimpleNamespace(skybox="neutral", neutral_sky_record={"sha256": "x"}, visual_background=None))
    assert el["skybox"] == "neutral" and "neutral_sky_record" not in el, "the grey's record is setup.json's skybox, not an argument twice"


# ---- the second door and the converter ----

def _ep(path, mode, sha=None):
    info = {"robot": "elrobot", "mode": "policy", "knife": "v4_handmade",
            "draw_range": {"range": {"shift_m": 0.01, "yaw_deg": 15.0, "start_jitter_m": 0.02, "tilt_deg": [20.0, 40.0],
                                     "descend_m_s": [0.05, 0.1]}, "source": "base json dice.draw"}}
    if mode is not None:
        info["skybox"] = {"mode": mode, "source": "CLI", **({} if sha is None else {"neutral": {"sha256": sha}})}
    return path, info


def test_the_second_door_reads_one_sky_per_bundle():
    import draw_gate as DG

    DG.check_bundle([_ep("a", "neutral", "a" * 64), _ep("b", "neutral", "a" * 64)], knife="v4_handmade")
    DG.check_bundle([_ep("a", None), _ep("b", None)], knife="v4_handmade")  # records from before: one value of their own
    for other in (_ep("b", "og"), _ep("b", None), _ep("b", "neutral", "b" * 64)):
        with pytest.raises(DG.DrawGateError, match="sky was different"):
            DG.check_bundle([_ep("a", "neutral", "a" * 64), other], knife="v4_handmade")


def test_the_converter_refuses_runs_of_two_skies(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("d2l_sky", REPO / "scripts" / "cutting" / "policy" / "dice_to_lerobot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paths = []
    for name, sky in (("ra", {"mode": "og", "source": "CLI"}), ("rb", {"mode": "neutral", "source": "CLI", "neutral": {"sha256": "c" * 64}})):
        d = tmp_path / name
        d.mkdir()
        (d / "setup.json").write_text(json.dumps({"knife": {"key": "v4_handmade"}, "skybox": sky}))
        paths.append(d / "ep_00000.npz")
    mod.check_knife(paths[:1], "v4_handmade")
    with pytest.raises(SystemExit, match="sky was different"):
        mod.check_knife(paths, "v4_handmade")
