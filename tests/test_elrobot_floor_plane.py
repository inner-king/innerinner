# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""--floor-plane-visible (2026-12-03): the ElRobot's runs state whether OmniGibson's floor plane is drawn. The plane lies at z 0, the
counter's top in these scenes, so a drawn one covered every part of a mesh background below it (the white areas of the top camera).
Required for --robot elrobot, recorded in setup.json and each episode, one value per bundle at the second door and in a dataset; the
Franka's runs are as before."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate (a fixture)

pytest.importorskip("torch")


def _gen():
    import onearm_stub_env as OS

    return OS


def _to_environment(argv, name):
    """(the refusal's SystemExit or None, the captured configs) of the generator on the stub up to og.Environment."""
    from onearm_generator_harness import Stop, run_to_environment

    def environment(configs):
        raise Stop()

    try:
        cap = run_to_environment(_gen().GEN, argv, name=name, environment=environment)
    except SystemExit as err:
        return err, None
    return None, cap


def _needs_scene():
    from test_onearm_elrobot_generator import SCENE

    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")


def test_the_elrobot_needs_the_flag_and_the_config_takes_it(tmp_path, capsys, base_file):
    _needs_scene()
    from test_onearm_elrobot_generator import _argv

    robot = ("--robot", "elrobot", "--robot-base-json", str(base_file))
    err, _ = _to_environment(_argv(tmp_path / "a", *robot, floor=None), "gen_floor_none")
    assert err is not None and "needs --floor-plane-visible 0 or 1 (no default)" in capsys.readouterr().err
    for value, want in (("0", False), ("1", True)):
        err, cap = _to_environment(_argv(tmp_path / f"v{value}", *robot, floor=value), f"gen_floor_{value}")
        assert err is None and cap["configs"]["scene"]["floor_plane_visible"] is want
        assert cap["configs"]["scene"]["use_floor_plane"] is True, "the plane's collision stays: only its drawing is chosen"


def test_the_franka_draws_the_plane_as_before_and_refuses_the_flag(tmp_path, capsys):
    _needs_scene()
    from test_onearm_elrobot_generator import _argv

    err, cap = _to_environment(_argv(tmp_path / "f"), "gen_floor_franka")
    assert err is None and cap["configs"]["scene"]["floor_plane_visible"] is True
    err, _ = _to_environment(_argv(tmp_path / "g", "--floor-plane-visible", "0"), "gen_floor_franka_flag")
    assert err is not None and "--floor-plane-visible needs --robot elrobot" in capsys.readouterr().err


def test_the_flag_and_a_visual_background_that_disagree_are_refused():
    import types

    import tofu_policy_episodes as T  # noqa: F401 - the module's helper only; nothing runs

    bg = types.SimpleNamespace(name="p1", floor_plane_visible=False)
    assert T.floor_plane_visible(types.SimpleNamespace(floor_plane_visible=0), bg) is False
    assert T.floor_plane_visible(types.SimpleNamespace(floor_plane_visible=None), bg) is False, "the Franka: the spec, as before"
    assert T.floor_plane_visible(types.SimpleNamespace(floor_plane_visible=None), None) is True, "the Franka without a spec: drawn"
    with pytest.raises(SystemExit, match="says floor_plane_visible False"):
        T.floor_plane_visible(types.SimpleNamespace(floor_plane_visible=1), bg)
    assert T.floor_plane_record(types.SimpleNamespace(floor_plane_visible=0)) == {"value": False, "source": "CLI", "collision": True}


def _ep(path, value):
    info = {"robot": "elrobot", "mode": "policy", "knife": "v4_handmade",
            "draw_range": {"range": {"shift_m": 0.01, "yaw_deg": 15.0, "start_jitter_m": 0.02, "tilt_deg": [20.0, 40.0],
                                     "descend_m_s": [0.05, 0.1]}, "source": "base json dice.draw"}}
    if value is not None:
        info["floor_plane_visible"] = {"value": value, "source": "CLI", "collision": True}
    return path, info


def test_the_second_door_reads_one_floor_value_per_bundle(tmp_path):
    import draw_gate as DG

    DG.check_bundle([_ep("a", False), _ep("b", False)], knife="v4_handmade")
    for other in (True, None):
        with pytest.raises(DG.DrawGateError, match="floor plane was drawn differently"):
            DG.check_bundle([_ep("a", False), _ep("b", other)], knife="v4_handmade")
    DG.check_bundle([_ep("a", None), _ep("b", None)], knife="v4_handmade")  # records from before: one value of their own


def test_the_converter_refuses_runs_of_two_floor_values(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("d2l_floor", REPO / "scripts" / "cutting" / "policy" / "dice_to_lerobot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paths = []
    for name, value in (("ra", False), ("rb", True)):
        d = tmp_path / name
        d.mkdir()
        (d / "setup.json").write_text(json.dumps({"knife": {"key": "v4_handmade"},
                                                  "floor_plane_visible": {"value": value, "source": "CLI", "collision": True}}))
        paths.append(d / "ep_00000.npz")
    mod.check_knife(paths[:1], "v4_handmade")
    with pytest.raises(SystemExit, match="floor plane was drawn differently"):
        mod.check_knife(paths, "v4_handmade")


REAL_PRE_FLAG = Path(__file__).resolve().parent / "data" / "floor_plane" / "ep_00952_pre_flag.json"  # a real episode json from before 12-03 (knife v5_visual)


def test_a_real_episode_from_before_the_flag_is_one_unrecorded_value_and_a_flagged_one_beside_it_is_refused():
    """The second door on a copy of a real record (not a made-up one): it has no floor record, so it is its own value."""
    import draw_gate as DG

    real = json.loads(REAL_PRE_FLAG.read_text())
    assert "floor_plane_visible" not in real, "the premise: this record was written before the flag"
    DG.check_bundle([(REAL_PRE_FLAG, real), (REAL_PRE_FLAG, real)], board_gap_mm=-1.0, knife="v5_visual")
    flagged = dict(real, floor_plane_visible={"value": True, "source": "CLI", "collision": True})
    with pytest.raises(DG.DrawGateError, match="drawn differently"):
        DG.check_bundle([(REAL_PRE_FLAG, real), (Path("flagged.json"), flagged)], board_gap_mm=-1.0, knife="v5_visual")


def test_a_stub_episode_and_its_setup_record_the_flag_they_were_run_with(tmp_path):
    """Both files carry {value, source CLI, collision True}: the second door reads the episode, the converter the setup."""
    pytest.importorskip("warp")
    import test_elrobot_plan_budget as PB

    for value, want in (("1", True), ("0", False)):
        cap = PB._stub(tmp_path / value, "--floor-plane-visible", value, seeds=(0, 1))
        setup = json.loads((cap["out"] / "setup.json").read_text())
        eps = [json.loads(p.read_text()) for p in sorted(cap["out"].glob("ep_*.json"))]
        record = {"value": want, "source": "CLI", "collision": True}
        assert eps and setup["floor_plane_visible"] == record
        assert all(ep["floor_plane_visible"] == record for ep in eps)


def test_the_franka_setup_record_has_no_floor_key_not_even_a_null(tmp_path):
    """The Franka's setup.json is the base's bytes: no floor record, and not ``"floor_plane_visible": null`` either (setup_args skips an
    unstated option). The comparisons with the base strip this key only for an ElRobot's argv (drop_floor_if_flagged), so this one sees it."""
    _needs_scene()
    from test_onearm_elrobot_generator import _argv

    err, cap = _to_environment(_argv(tmp_path / "f"), "gen_floor_franka_setup")
    assert err is None and cap["setup_args"] is not None
    assert "floor_plane_visible" not in cap["setup_args"], "a Franka setup.json gained the flag's key"
