# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot one-arm runner's knives (scripts/cutting/elrobot_knife.py): the bundle of five pins, --knife, the record in setup.json and
the episodes, the hulls the checks read, the second door, and the test of a new knife's USD (knife_visual_check.py)."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]

import elrobot_knife_keys as KK  # noqa: E402  (pure python)

V4 = KK.DEFAULT_KEY


def _knife():
    pytest.importorskip("torch")  # t2_asset_guard reads simfoundry.utils
    import elrobot_knife as EK

    return EK


# ------------------------------------------------------------------------------------------------ the bundle

def test_the_names_are_the_registrys_and_the_default_is_the_v4_knife():
    EK = _knife()
    assert tuple(EK.KNIFES) == KK.KEYS == ("v4_handmade", "v5_visual", "v5b_visual", "v6_real245", "v7_realfit") and EK.DEFAULT_KEY == V4 == "v4_handmade"


def test_the_v4_entry_is_the_constants_the_two_arm_scripts_read_not_a_copy():
    EK = _knife()
    import elrobot_hand as EH
    import elrobot_onearm as EO
    import elrobot_self_eye as SE
    import t2_asset_guard as AG
    import t2_knife_geometry as G
    import t2_knife_path as KP

    e = EK.get(V4)
    assert (e["usd"]["path"], e["usd"]["sha256"]) == tuple(AG.ROBOT_PINS["knife_usd"]) == (EO.KNIFE_USD_PATH, EO.KNIFE_USD_SHA256)
    assert (e["mount"]["path"], e["mount"]["sha256"]) == (KP.KNIFE_FRAME, KP.KNIFE_FRAME_SHA256) == (EO.KNIFE_MOUNT_PATH, EO.KNIFE_MOUNT_SHA256)
    assert e["mpm"]["geometry"] is G.T2_KNIFE is EO.T2_KNIFE and np.array_equal(e["mpm"]["knife_in_link"], G.KNIFE_IN_LINK) and e["mpm"]["knife_in_link"] is EO.KNIFE_IN_LINK
    assert (Path(e["hand_points"]["path"]), e["hand_points"]["sha256"]) == (EH.POINTS_FILE, EH.POINTS_SHA256)
    assert Path(e["hulls"]["path"]) == SE.HULLS == REPO / "scripts" / "elrobot" / "twoarm" / "collider_hulls.npz"
    assert e["textures"] == {}


def test_every_pin_of_the_v4_knife_hashes_its_file():
    EK = _knife()
    e = EK.get(V4)
    assert EK.check_file(e["hulls"]) == e["hulls"]["sha256"] == EK.HULLS_V4_SHA256
    assert EK.check_file(e["hand_points"]) == e["hand_points"]["sha256"] and EK.check_textures(e) == {}
    for what in ("usd", "mount"):
        if not Path(e[what]["path"]).is_file():
            pytest.skip(f"{e[what]['path']} is not on this machine")
        assert EK.check_file(e[what]) == e[what]["sha256"]


def test_v5_visual_is_v4s_physics_by_reference_and_its_own_usd_and_textures_pinned():
    EK = _knife()
    v4, v5 = EK.get("v4_handmade"), EK.get("v5_visual")
    for k in ("mount", "mpm", "hulls", "hand_points"):
        assert v5[k] is v4[k], f"{k}: the same object, not a copy"
    assert v5["usd"] is not v4["usd"] and v5["usd"]["path"] != v4["usd"]["path"] and v5["usd"]["path"].endswith("knife_v5/asset/knife_wrist_v5_visual.usda")
    assert v5["usd"]["sha256"] == "7de9b501ab56b0950d5700d46c0f1cc8730de2c7e6f36b788df7c01a73dba4d3"
    assert sorted(v5["textures"]) == ["blade_albedo.png", "blade_normal.png", "blade_roughness.png", "handle_steel_albedo.png",
                                      "handle_steel_metallic.png", "handle_steel_roughness.png"]
    assert all(len(p["sha256"]) == 64 and Path(p["path"]).parent == Path(v5["usd"]["path"]).parent / "textures" for p in v5["textures"].values())
    r = EK.record("v5_visual")
    assert r["usd_sha256"] == v5["usd"]["sha256"] and r["textures_sha256"] == {n: p["sha256"] for n, p in v5["textures"].items()}
    assert r["hulls_sha256"] == EK.record(V4)["hulls_sha256"] and r["mpm"] == EK.record(V4)["mpm"]


def test_the_v5_files_are_the_pinned_ones_where_they_are_on_this_machine():
    EK = _knife()
    v5 = EK.get("v5_visual")
    if not Path(v5["usd"]["path"]).is_file():
        pytest.skip("research 3's knife_v5 folder is not on this machine")
    assert EK.check_file(v5["usd"]) == v5["usd"]["sha256"] and set(EK.check_textures(v5)) == set(v5["textures"])


def test_a_pin_that_is_not_set_or_a_texture_that_changed_stops_a_knife(tmp_path, monkeypatch):
    EK = _knife()
    v5 = EK.get("v5_visual")
    with pytest.raises(EK.KnifeError, match="no sha256 pinned yet"):
        EK.check_file({"path": v5["usd"]["path"], "sha256": None}, "the knife's USD")
    tex = tmp_path / "tex.png"
    tex.write_bytes(b"png")
    bad = dict(v5, textures={"tex.png": {"path": str(tex), "sha256": "0" * 64}})
    with pytest.raises(EK.KnifeError, match="texture tex.png"):
        EK.check_textures(bad)


def test_an_unknown_key_a_changed_file_and_a_missing_file_are_refused(tmp_path):
    EK = _knife()
    with pytest.raises(EK.KnifeError, match="unknown knife 'v9'"):
        EK.get("v9")
    f = tmp_path / "f.bin"
    f.write_bytes(b"abc")
    pin = {"path": str(f), "sha256": hashlib.sha256(b"abc").hexdigest()}
    assert EK.check_file(pin) == pin["sha256"]
    f.write_bytes(b"abd")
    with pytest.raises(EK.KnifeError, match="is not the pinned"):
        EK.check_file(pin)
    with pytest.raises(EK.KnifeError, match="cannot be read"):
        EK.check_file({"path": str(tmp_path / "none"), "sha256": "0" * 64})


def test_the_record_is_the_pins_and_the_solvers_knife():
    EK = _knife()
    import dataclasses

    r = EK.record(V4)
    e = EK.get(V4)
    assert r["key"] == V4 and (r["usd_sha256"], r["mount_sha256"], r["hulls_sha256"], r["hand_points_sha256"]) == tuple(
        e[k]["sha256"] for k in ("usd", "mount", "hulls", "hand_points"))
    assert r["mpm"]["geometry"] == dataclasses.asdict(e["mpm"]["geometry"]) and r["mpm"]["knife_in_link"][0] == [1.0, 0.0, 0.0, 0.08]
    assert r["textures_sha256"] == {} and EK.record(None) == r and json.loads(json.dumps(r)) == r


def test_a_record_names_its_knife_and_an_old_one_is_the_v4_knife():
    assert KK.key_of({}) == V4 and KK.key_of({"knife": None}) == V4
    assert KK.key_of({"knife": "v5_visual"}) == "v5_visual" and KK.key_of({"knife": {"key": "v5_visual", "usd_sha256": "x"}}) == "v5_visual"
    assert KK.key_of(None) == V4


# ------------------------------------------------------------------------------------------------ the hulls of a key

def _fake_knife(tmp_path, monkeypatch, key="fake_long"):
    """A knife whose hull file is the v4's with the knife parts moved 20 mm down: every other pin is v4's."""
    EK = _knife()
    src = np.load(EK.get(V4)["hulls"]["path"])
    arrays = {k: src[k] for k in src.files}
    for k in src.files:
        if k.startswith("knife_") and (k.endswith("_points") or k.endswith("__center")):
            arrays[k] = src[k] + np.array([0.0, 0.0, -0.02])
    hulls = tmp_path / "collider_hulls_fake.npz"
    np.savez(hulls, **arrays)
    entry = dict(EK.get(V4), hulls={"path": str(hulls), "sha256": hashlib.sha256(hulls.read_bytes()).hexdigest()})
    monkeypatch.setitem(EK.KNIFES, key, entry)
    return EK, entry


def test_the_default_and_the_v4_key_read_one_geometry_and_another_knife_reads_its_own_hulls(tmp_path, monkeypatch):
    EK, entry = _fake_knife(tmp_path, monkeypatch)
    import elrobot_self_eye as SE

    assert SE.geometry() is SE.geometry(V4), "the same cache entry: the two-arm file"
    fake = SE.geometry("fake_long")
    assert fake is not SE.geometry(V4)
    part = next(iter(SE.geometry(V4)["knife"]))
    assert not np.array_equal(fake["knife"][part].points, SE.geometry(V4)["knife"][part].points)
    assert SE.hulls_of("fake_long") == entry["hulls"]["path"] and SE.hulls_of() == str(SE.HULLS)


def test_the_gate_measures_a_unit_with_its_knifes_hulls(tmp_path, monkeypatch):
    """UnitGate.check measures each unit as self_eye does, with the hulls of the gate's knife: the unit's record holds the distance."""
    EK, _ = _fake_knife(tmp_path, monkeypatch)
    import elrobot_self_eye as SE

    paths, mounts = _paths_and_mounts()
    q = paths[next(iter(paths))][:40]
    records = {}
    for key in (None, "fake_long"):
        gate = SE.UnitGate(lambda q_, E: E, mounts[0], mounts[1], mounts[2], mounts[3], mode="record", knife=key)
        gate.check("unit", q, [f"p{i}" for i in range(len(q))], q[0])
        records[key] = gate._units[-1]["knife_self"]["mm"]
    assert records[None] != records["fake_long"], records


def test_a_hull_file_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    EK, entry = _fake_knife(tmp_path, monkeypatch, key="fake_bad")
    Path(entry["hulls"]["path"]).write_bytes(b"changed")
    import elrobot_self_eye as SE

    with pytest.raises(EK.KnifeError, match="the knife's hulls"):
        SE.geometry("fake_bad")


def _paths_and_mounts():
    DATA = REPO / "tests" / "data"
    ref = json.loads((DATA / "self_eye_reference_v9b3.json").read_text())
    return dict(np.load(DATA / ref["paths_npz"])), (np.array(ref["B"]), np.array(ref["T_G_knife"]), np.array(ref["T_G_cam"]), ref["pedestal_v9"])


def test_the_checks_measure_with_the_hulls_of_the_knife_they_are_given(tmp_path, monkeypatch):
    EK, _ = _fake_knife(tmp_path, monkeypatch)
    import elrobot_self_eye as SE

    paths, mounts = _paths_and_mounts()
    q = paths[next(iter(paths))][:40]
    base = SE.self_eye(q, *mounts)
    assert SE.self_eye(q, *mounts, knife=V4) == base, "the v4 key is the default"
    other = SE.self_eye(q, *mounts, knife="fake_long")
    assert other["knife_self"] != base["knife_self"], "the knife parts moved: another distance"
    assert SE.h_ped(q, mounts[0], mounts[1], mounts[3], knife="fake_long") != SE.h_ped(q, mounts[0], mounts[1], mounts[3])
    gate = SE.UnitGate(lambda q_, E: q_, mounts[0], mounts[1], mounts[2], mounts[3], knife="fake_long")
    assert gate.knife == "fake_long" and SE.UnitGate(lambda q_, E: q_, *mounts).knife is None
    assert SE.setup_record("stop", knife="fake_long")["md5"]["collider_hulls_fake.npz"]


# ------------------------------------------------------------------------------------------------ safety_posthoc reads the recorded knife

def _smoke3_run(tmp_path):
    from test_elrobot_safety import _smoke3_copy

    return _smoke3_copy(tmp_path)


def _setup_with(run, knife):
    setup = json.loads((run / "setup.json").read_text())
    if knife is None:
        setup.pop("knife", None)
    else:
        setup["knife"] = knife
    (run / "setup.json").write_text(json.dumps(setup))


def test_safety_measures_a_run_with_the_hulls_of_the_knife_it_recorded(tmp_path, monkeypatch):
    EK, entry = _fake_knife(tmp_path, monkeypatch)
    import safety_posthoc as SP

    run = _smoke3_run(tmp_path)
    _setup_with(run, None)  # a run from before the knives were keyed: the v4 knife
    old = SP.run_inputs(run)
    assert old["knife"] == V4
    q = np.load(run / "ep_00000.npz")["step_q"][::25]
    base = SP.measure(q, old)
    _setup_with(run, EK.record("fake_long"))
    fake_inputs = SP.run_inputs(run)
    assert fake_inputs["knife"] == "fake_long"
    other = SP.measure(q, fake_inputs)
    assert other["h_ped"]["mm"] != base["h_ped"]["mm"], "another knife's hulls: another distance to the pedestal"
    assert SP.record(run / "ep_00000.npz", fake_inputs, 0)["knife"] == "fake_long"


def test_safety_measures_the_knife_self_distance_with_the_hulls_of_the_inputs_knife(tmp_path, monkeypatch):
    """The reference paths of the rule's tool (no contact in them): the same inputs but for the knife key, the knife-self minimum differs."""
    _fake_knife(tmp_path, monkeypatch)
    import safety_posthoc as SP
    from test_elrobot_safety import _inputs

    paths, _ = _paths_and_mounts()
    q = paths[next(iter(paths))][:40]
    base = SP.measure(q, _inputs())
    assert SP.measure(q, {**_inputs(), "knife": V4})["knife_self"] == base["knife_self"], "the v4 key is the default"
    other = SP.measure(q, {**_inputs(), "knife": "fake_long"})
    assert other["knife_self"]["mm"] != base["knife_self"]["mm"] and other["h_ped"]["mm"] != base["h_ped"]["mm"]


@pytest.mark.parametrize("bad", ["unknown key", "hulls sha"])
def test_a_run_whose_recorded_knife_is_not_this_codes_is_not_measured(tmp_path, monkeypatch, bad):
    EK, _ = _fake_knife(tmp_path, monkeypatch)
    import safety_posthoc as SP

    run = _smoke3_run(tmp_path)
    record = EK.record("fake_long")
    if bad == "unknown key":
        record["key"] = "v9_nothing"
    else:
        record["hulls_sha256"] = "0" * 64
    _setup_with(run, record)
    with pytest.raises(SP.SafetyError):
        SP.run_inputs(run)


# ------------------------------------------------------------------------------------------------ the second door

def _with_knife(folder, key):
    for j in Path(folder).glob("ep_*.json"):
        info = json.loads(j.read_text())
        info["knife"] = key
        j.write_text(json.dumps(info))


def _bundle(tmp_path, name="a", key=None):
    from test_dice_board_gap import _episodes

    folder = _episodes(tmp_path / name, [1.0, 1.0])
    if key is not None:
        _with_knife(folder, key)
    return folder


@pytest.mark.parametrize("tool", ("select_demos", "eval_summary", "dice_select", "dice_eval_summary"))
def test_every_tool_needs_the_knife_and_refuses_another(tmp_path, monkeypatch, capsys, tool):
    from test_dice_board_gap import _refused

    runs = [_bundle(tmp_path)]
    _refused(tool, runs, tmp_path / "o1", monkeypatch, capsys, "--knife KEY (no default", gap=1.0, knife=None)
    _refused(tool, [_bundle(tmp_path, "b", "v5_visual")], tmp_path / "o2", monkeypatch, capsys, "the episode's knife is 'v5_visual', not --knife 'v4_handmade'", gap=1.0)
    _refused(tool, runs, tmp_path / "o3", monkeypatch, capsys, "--knife 'v9' is not a knife", gap=1.0, knife="v9")


@pytest.mark.parametrize("tool", ("select_demos", "eval_summary", "dice_select", "dice_eval_summary"))
def test_an_old_record_is_the_v4_knife_and_a_keyed_one_is_read_with_its_key(tmp_path, monkeypatch, capsys, tool):
    from test_dice_board_gap import _call

    _call(tool, [_bundle(tmp_path)], tmp_path / "o1", monkeypatch, gap=1.0)  # no knife key in the records: v4
    assert capsys.readouterr().out
    _call(tool, [_bundle(tmp_path, "k", "v4_handmade")], tmp_path / "o2", monkeypatch, gap=1.0)
    assert capsys.readouterr().out


def test_episodes_of_two_knives_are_never_read_together_and_a_franka_bundle_needs_no_knife(tmp_path):
    import draw_gate as DG

    ep = json.loads(next((_bundle(tmp_path)).glob("ep_*.json")).read_text())
    other = dict(ep, knife="v5_visual")
    DG.check_bundle([("a", ep)], board_gap_mm=1.0, knife="v4_handmade")
    DG.check_bundle([("a", dict(ep, knife="v4_handmade"))], board_gap_mm=1.0, knife="v4_handmade")
    with pytest.raises(DG.DrawGateError, match="two knives"):
        DG.check_bundle([("a", ep), ("b", other)], board_gap_mm=1.0, knife="v4_handmade")
    with pytest.raises(DG.DrawGateError, match="two knives"):
        DG.check_bundle([("a", ep), ("b", other)], board_gap_mm=1.0, knife="v5_visual")
    DG.check_bundle([("f", {"robot": "franka", "mode": "dice"})])
    DG.check_bundle([("f", {"robot": "franka", "mode": "dice"})], knife="v4_handmade")


def test_a_policy_episode_needs_the_knife_too(tmp_path):
    import draw_gate as DG

    ep = json.loads(next((_bundle(tmp_path)).glob("ep_*.json")).read_text())
    ep["mode"] = "policy"
    with pytest.raises(DG.DrawGateError, match="--knife KEY"):
        DG.check_bundle([("p", ep)])
    DG.check_bundle([("p", ep)], knife="v4_handmade")


# ------------------------------------------------------------------------------------------------ the runner
from test_onearm_scene_drive import base_file  # noqa: F401,E402 - the base file of the ElRobot's candidate (a fixture)

def _before_the_environment(argv):
    """Runs the generator on the stub up to the environment: SystemExit is the refusal, and the environment was never built."""
    import onearm_stub_env as OS
    from onearm_generator_harness import Stop, run_to_environment

    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit):
        run_to_environment(OS.GEN, argv, name="gen_knife_refused", environment=environment)
    return built


def test_the_runner_has_no_default_knife_and_refuses_before_the_environment(tmp_path, capsys, base_file):
    from test_onearm_elrobot_generator import _argv

    robot = ("--robot", "elrobot", "--robot-base-json", str(base_file))
    assert _before_the_environment(_argv(tmp_path / "a", *robot, knife=None)) == []
    assert "--robot elrobot needs --knife KEY (no default; one of v4_handmade, v5_visual, v5b_visual, v6_real245, v7_realfit)" in capsys.readouterr().err
    assert _before_the_environment(_argv(tmp_path / "b", *robot, "--knife", "nope")) == []
    assert "invalid choice: 'nope'" in capsys.readouterr().err
    import elrobot_knife as EK

    unpinned = dict(EK.get("v5_visual"), usd={"path": EK.get("v5_visual")["usd"]["path"], "sha256": None})
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(EK.KNIFES, "v5_visual", unpinned)
        assert _before_the_environment(_argv(tmp_path / "c", *robot, "--knife", "v5_visual")) == []
    assert "no sha256 pinned yet" in capsys.readouterr().err, "a knife whose files are not pinned is not run"
    assert _before_the_environment(_argv(tmp_path / "d", "--knife", "v4_handmade")) == []
    assert "--knife needs --robot elrobot" in capsys.readouterr().err


def test_a_knife_file_that_is_not_the_pinned_one_is_refused_before_the_environment(tmp_path, capsys, base_file, monkeypatch):
    from test_onearm_elrobot_generator import _argv

    import elrobot_knife as EK

    copy = tmp_path / "hand_points.npz"
    shutil.copy(EK.get(V4)["hand_points"]["path"], copy)
    copy.write_bytes(copy.read_bytes() + b"x")
    monkeypatch.setitem(EK.KNIFES, V4, dict(EK.get(V4), hand_points={"path": str(copy), "sha256": EK.get(V4)["hand_points"]["sha256"]}))
    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file))
    assert _before_the_environment(argv) == []
    assert "the knife's hand points" in capsys.readouterr().err


@pytest.fixture(scope="module")
def stub_dice_run(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("warp")
    import elrobot_zcap_control as Z
    import onearm_stub_env as SE
    import test_elrobot_dice_stub_episode as STUB

    if not (Z.available() and STUB.CAM.is_file()):
        pytest.skip("the v8a files, the boardfit scene or the camera are not here")
    tmp = tmp_path_factory.mktemp("knife_run")
    with pytest.MonkeyPatch.context() as mp:
        STUB.no_self_eye_bar.__wrapped__(mp)
        STUB.tracker_calls.__wrapped__(mp)
        argv = Z.argv(tmp / "out", seeds=(0, 1)) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist"]
        assert argv[argv.index("--knife") + 1] == V4
        cap = SE.run_to_episode(argv, name="gen_knife_run")
    return cap, tmp / "out"


def test_the_run_records_its_knife_in_setup_json_and_every_episode(stub_dice_run):
    import elrobot_knife as EK

    cap, out = stub_dice_run
    setup = cap["setup"]
    assert setup["knife"] == EK.record(V4) and setup["args"]["knife"] == V4
    e = EK.get(V4)
    assert setup["robot_files"]["knife_usd"] == {"path": e["usd"]["path"], "sha256": e["usd"]["sha256"]}
    assert setup["robot_files"]["knife_mount"]["path"] == e["mount"]["path"]
    assert setup["hand_model"]["points_sha256"] == e["hand_points"]["sha256"] and setup["hand_model"]["points"] == "elrobot_hand_points.npz"
    assert "collider_hulls.npz" in setup["self_eye"]["md5"]
    info = json.loads((out / "ep_00000.json").read_text())
    assert info["knife"] == V4 and cap["episode"]["knife"] == V4


def test_the_run_used_the_knife_the_bundle_names(stub_dice_run):
    """The solver was built with the entry's KnifeGeometry and the planner's knife frame is the entry's."""
    import elrobot_knife as EK

    cap, _ = stub_dice_run
    e = EK.get(V4)
    assert cap["setup"]["knife"]["mpm"]["geometry"]["spine_taper"] == e["mpm"]["geometry"].taper


# ------------------------------------------------------------------------------------------------ the test of a new knife's USD

def _check():
    pytest.importorskip("scipy")
    import knife_visual_check as V

    return V


def _v4_usd():
    EK = _knife()
    path = Path(EK.get(V4)["usd"]["path"])
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    return EK, path


def _derived(tmp_path, name, edit, pins=None):
    """A copy of the v4 USD, edited as text, and its sha256 (the edge reading refuses a file that is not the one pinned)."""
    EK, v4 = _v4_usd()
    text = edit(v4.read_text())
    path = tmp_path / name / "knife_wrist.usda"
    path.parent.mkdir()
    path.write_text(text)
    return v4, path, hashlib.sha256(path.read_bytes()).hexdigest()


def _scale_points(text, scope, mesh, fn):
    """The points of ``scope``'s mesh ``mesh`` through ``fn`` (an (n, 3) array in, one out)."""
    import re as _re

    start = text.index(f'def Xform "{scope}"')
    m = _re.search(rf'def Mesh "{mesh}"', text[start:])
    a = start + m.start()
    pm = _re.search(r"point3f\[\] points = \[(.*?)\]", text[a:], _re.S)
    pts = np.array([[float(v) for v in t.split(",")] for t in _re.findall(r"\(([^()]*)\)", pm.group(1))])
    new = fn(pts)
    body = ", ".join("(" + ", ".join(repr(float(v)) for v in row) + ")" for row in new)
    return text[: a + pm.start(1)] + body + text[a + pm.end(1):]


def test_the_v4_usd_against_itself_meets_every_condition_with_the_tolerances_in_force():
    V = _check()
    EK, v4 = _v4_usd()
    e = EK.get(V4)
    r = V.check(v4, v4, e["usd"]["sha256"], e["textures"])
    assert r["ok"] is True and r["recorded_not_judged"] == []
    c = r["conditions"]
    assert c["outline"]["tolerance_mm"] == {"blade": 0.05, "bolster": 0.0, "handle": 0.0} and c["outline"]["worst_outside_mm"] < 1e-9
    assert c["edge_d1"]["max_vertex_mm"] < 1e-5 and c["edge_d1"]["tolerance_mm"] == 0.1 and c["prims"]["visual_meshes"] == ["blade", "bolster", "handle"]
    assert c["physics_bytes"] == {"ok": True, "collisions_identical": True, "link_header_identical": True} and c["textures"]["named"] == []


def test_the_v5_usd_of_research_3_meets_the_conditions_and_its_blade_is_023_mm_outside():
    """Measured on 2026-12-03: the blade 0.0234 mm outside the old hulls (the new edge follows T2_KNIFE's curve, the old visual edge was a 5 mm
    polyline), the bolster and the handle at 0. The tolerances 0.05 / 0 / 0 were decided after seeing it (the coordinator): a post-hoc choice."""
    V = _check()
    EK, v4 = _v4_usd()
    e = EK.get("v5_visual")
    if not Path(e["usd"]["path"]).is_file():
        pytest.skip("research 3's knife_v5 folder is not on this machine")
    r = V.check(e["usd"]["path"], v4, e["usd"]["sha256"], e["textures"])
    assert r["ok"] is True, {k: c for k, c in r["conditions"].items() if not c["ok"]}
    by = r["conditions"]["outline"]["by_mesh_mm"]
    assert by["blade"] == pytest.approx(0.0234, abs=2e-4) and by["bolster"] == 0.0 and by["handle"] < 1e-6
    assert r["conditions"]["edge_d1"]["max_midpoint_mm"] < 0.01 and r["conditions"]["textures"]["named"] == sorted(e["textures"])
    # the same file with the tolerance of the blade at 0 mm does not pass: the value is what the 0.05 allows, not a rounding
    zero = V.check(e["usd"]["path"], v4, e["usd"]["sha256"], e["textures"], outline_tol_mm={"blade": 0.0, "bolster": 0.0, "handle": 0.0})
    assert zero["conditions"]["outline"]["ok"] is False and zero["ok"] is False


def test_a_tolerance_left_open_records_the_outline_and_judges_the_rest():
    V = _check()
    EK, v4 = _v4_usd()
    e = EK.get(V4)
    r = V.check(v4, v4, e["usd"]["sha256"], e["textures"], outline_tol_mm=None)
    assert r["conditions"]["outline"]["ok"] is None and r["recorded_not_judged"] == ["outline"] and r["ok"] is True


def test_a_visual_vertex_outside_the_hull_fails_by_mesh_with_the_blade_allowed_more(tmp_path):
    """Every vertex of a mesh lifted by ``mm``: its worst distance outside is that, and the mesh's own tolerance judges it (the blade 0.05, the
    bolster and the handle 0)."""
    V = _check()
    for mesh, mm, expect in (("blade", 0.03, True), ("blade", 0.07, False), ("bolster", 0.03, False), ("handle", 0.03, False)):
        v4, path, sha = _derived(tmp_path, f"{mesh}{mm}", lambda t, mesh=mesh, mm=mm: _scale_points(
            t, "visuals", mesh, lambda p: p + np.array([0.0, 0.0, 1e-3 * mm])))
        r = V.check(path, v4, sha, {})["conditions"]["outline"]
        assert r["by_mesh_mm"][mesh] == pytest.approx(mm, abs=0.005), (mesh, mm, r)
        assert r["ok"] is expect, (mesh, mm, r)


def test_a_vertex_5_mm_out_fails_the_outline_whatever_the_mesh(tmp_path):
    V = _check()
    for mesh in ("blade", "bolster", "handle"):
        v4, path, sha = _derived(tmp_path, f"far_{mesh}", lambda t, mesh=mesh: _scale_points(t, "visuals", mesh, lambda p: p + np.array([0.0, 0.005, 0.0])))
        r = V.check(path, v4, sha, {})["conditions"]["outline"]
        assert r["ok"] is False and r["by_mesh_mm"][mesh] > 1.0


def test_a_blade_edge_off_the_solvers_curve_fails_d1(tmp_path):
    V = _check()
    v4, path, sha = _derived(tmp_path, "d1", lambda t: _scale_points(t, "visuals", "blade", lambda p: p + np.array([0.0, 0.0, 0.3e-3])))
    r = V.check(path, v4, sha, {})["conditions"]
    assert r["edge_d1"]["ok"] is False and r["edge_d1"]["max_vertex_mm"] == pytest.approx(0.3, abs=1e-3)


def test_a_file_that_is_not_the_pinned_one_is_not_read(tmp_path):
    V = _check()
    v4, path, sha = _derived(tmp_path, "pin", lambda t: t)
    with pytest.raises(ValueError, match="is not the pinned knife USD"):
        V.check(path, v4, "0" * 64, {})


def test_prims_must_be_blade_bolster_handle_with_identity_transforms(tmp_path):
    V = _check()
    v4, path, sha = _derived(tmp_path, "renamed", lambda t: t.replace('def Mesh "bolster"', 'def Mesh "bolster_2"', 1))
    c = V.check(path, v4, sha, {})["conditions"]["prims"]
    assert c["ok"] is False and any("visuals/bolster" in p for p in c["problems"])
    handle = 'def Mesh "handle" (\n                prepend apiSchemas = ["MaterialBindingAPI"]\n            )\n            {'
    v4, path, sha = _derived(tmp_path, "moved", lambda t: t.replace(handle, handle + "\n                double3 xformOp:translate = (0, 0, 0.001)", 1))
    c = V.check(path, v4, sha, {})["conditions"]["prims"]
    assert c["ok"] is False and any("transform" in p for p in c["problems"])


def test_the_physics_bytes_must_be_the_references(tmp_path):
    V = _check()
    cases = {"mass": lambda t: t.replace("float physics:mass = 0.18", "float physics:mass = 0.19"),
             "collision": lambda t: _scale_points(t, "collisions", "handle", lambda p: p + 1e-6),
             "api": lambda t: t.replace('prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]', 'prepend apiSchemas = ["PhysicsRigidBodyAPI"]')}
    for name, edit in cases.items():
        v4, path, sha = _derived(tmp_path, name, edit)
        c = V.check(path, v4, sha, {})["conditions"]["physics_bytes"]
        assert c["ok"] is False, name
        assert (c["link_header_identical"], c["collisions_identical"]) == ((False, True) if name in ("mass", "api") else (True, False)), name


def test_a_texture_the_usd_names_must_be_pinned_and_each_pin_must_hash_its_file(tmp_path):
    V = _check()
    png = tmp_path / "tex" / "handle.png"
    png.parent.mkdir()
    png.write_bytes(b"png bytes")
    sha = hashlib.sha256(b"png bytes").hexdigest()
    v4, path, usd_sha = _derived(tmp_path, "tx", lambda t: t.replace("def Scope \"Looks\"", 'def Scope "Looks"', 1) + '\n# asset: @./handle.png@\n')
    shutil.copy(png, path.parent / "handle.png")
    pins = {"handle.png": {"path": str(path.parent / "handle.png"), "sha256": sha}}
    assert V.check(path, v4, usd_sha, pins)["conditions"]["textures"]["ok"] is True
    unpinned = V.check(path, v4, usd_sha, {})["conditions"]["textures"]
    assert unpinned["ok"] is False and "handle.png is named by the USD and not pinned" in unpinned["problems"][0]
    wrong = V.check(path, v4, usd_sha, {"handle.png": {"path": pins["handle.png"]["path"], "sha256": "0" * 64}})["conditions"]["textures"]
    assert wrong["ok"] is False and "is not the pinned" in wrong["problems"][0]
    extra = V.check(path, v4, usd_sha, {**pins, "other.png": {"path": str(png), "sha256": sha}})["conditions"]["textures"]
    assert extra["ok"] is False and "pinned and the USD does not name it" in extra["problems"][0]


def _fake_other(tmp_path, monkeypatch, **changes):
    pytest.importorskip("torch")
    pytest.importorskip("warp")
    import dataclasses

    import elrobot_knife as EK
    import elrobot_zcap_control as Z
    import test_elrobot_dice_stub_episode as STUB

    if not (Z.available() and STUB.CAM.is_file()):
        pytest.skip("the v8a files, the boardfit scene or the camera are not here")
    _, moved = _fake_knife(tmp_path, monkeypatch)  # a hull file with the knife parts 20 mm lower
    v4 = EK.get(V4)
    link = np.array(v4["mpm"]["knife_in_link"], dtype=float)
    link[0, 3] += changes.get("link_x", 0.0)
    points = tmp_path / "hand_points_copy.npz"
    src = np.load(v4["hand_points"]["path"])
    arrays = {k: src[k] for k in src.files}
    mirror = np.array([-1.0, 1.0, 1.0])  # the hand on the other side of the knife frame's origin: the plan's tie-break reads its centre
    arrays["hand_points_knife_frame"] = src["hand_points_knife_frame"] * mirror
    arrays["hand_centroid"] = src["hand_centroid"] * mirror
    np.savez(points, **arrays)
    entry = dict(v4, mpm={"geometry": dataclasses.replace(v4["mpm"]["geometry"], spine_taper=0.12), "knife_in_link": link},
                 hand_points={"path": str(points), "sha256": hashlib.sha256(points.read_bytes()).hexdigest()}, hulls=moved["hulls"])
    monkeypatch.setitem(EK.KNIFES, "fake_other", entry)
    STUB.no_self_eye_bar.__wrapped__(monkeypatch)
    STUB.tracker_calls.__wrapped__(monkeypatch)
    argv = Z.argv(tmp_path / "out", seeds=(0, 1)) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist"]
    argv[argv.index("--knife") + 1] = "fake_other"
    return entry, argv


def test_a_run_of_another_knife_builds_the_solver_and_reads_the_points_and_hulls_from_that_knifes_entry(tmp_path, monkeypatch, stub_dice_run):
    """The v4 knife's values and the entry's are equal, so a run of v4 cannot tell where they came from: a knife with other values can. The
    entry (a copy of v4's with the solver's taper, the hand points' file and the hulls changed) is what the solver is built with, what the
    hand points are read from, what the self and eye gate measures with and what setup.json records."""
    import elrobot_knife as EK
    import onearm_stub_env as SE

    import elrobot_hand as EH

    entry, argv = _fake_other(tmp_path, monkeypatch)
    loaded, real_load = [], EH.load_points

    def load_points(path=EH.POINTS_FILE, sha256=EH.POINTS_SHA256):
        loaded.append((str(path), sha256))
        return real_load(path, sha256)

    monkeypatch.setattr(EH, "load_points", load_points)
    cap = SE.run_to_episode(argv, name="gen_knife_other")
    assert cap["solver_knives"][0] == entry["mpm"]["geometry"] and cap["solver_knives"][0].taper == 0.12
    setup = cap["setup"]
    assert setup["knife"]["key"] == "fake_other" and setup["knife"]["mpm"]["geometry"]["spine_taper"] == 0.12
    assert setup["hand_model"]["points"] == "hand_points_copy.npz" and cap["episode"]["knife"] == "fake_other"
    assert "collider_hulls_fake.npz" in setup["self_eye"]["md5"], "the gate's record names this knife's hull file"
    assert setup["hand_model"]["points_sha256"] == entry["hand_points"]["sha256"] != EK.get(V4)["hand_points"]["sha256"]
    assert loaded == [(entry["hand_points"]["path"], entry["hand_points"]["sha256"])], "the points were read from this knife's file and pin"
    default_units = {u["unit"]: u["knife_self"]["mm"] for u in stub_dice_run[0]["episode"]["self_eye"]}
    units = {u["unit"]: u["knife_self"]["mm"] for u in cap["episode"]["self_eye"]}
    assert set(units) == set(default_units) and units != default_units, "the gate measured the knife parts of this knife's hulls"


def test_the_knife_frame_in_the_link_comes_from_the_entry_so_another_one_misses_the_bases_home(tmp_path, monkeypatch):
    """The base file's q_home0 puts the v4 knife frame at the nominal home to 0.1 mm. An entry whose knife frame is 1 mm further along the
    link puts it 1.0000 mm off: the home check (check_home0) reads the entry's frame, and the run is refused before the simulator."""
    import onearm_stub_env as SE

    _, argv = _fake_other(tmp_path, monkeypatch, link_x=0.001)
    with pytest.raises(SystemExit, match=r"misses the nominal home0 by 1\.0000 mm"):
        SE.run_to_episode(argv, name="gen_knife_link")


def test_the_thickness_record_is_zero_for_v4_against_itself_and_has_the_v5_values_and_judges_nothing():
    V = _check()
    EK, v4 = _v4_usd()
    e4 = EK.get(V4)
    r4 = V.check(v4, v4, e4["usd"]["sha256"], {})
    rec = r4["records"]["thickness"]
    assert rec["largest_abs_diff_max_mm"] == 0.0 and rec["largest_abs_diff_edge_mm"] == 0.0 and rec["edge_height_mm"] == 1.2
    row = next(r for r in rec["rows"] if abs(r["x"] - 0.04) < 1e-9)
    assert row["max_mm"] == pytest.approx(1.87) and row["edge_mm"] == pytest.approx(0.4 + (1.87 - 0.4) * 1.2 / 45, abs=1e-3), "v4: the wedge's own numbers"
    e5 = EK.get("v5_visual")
    if not Path(e5["usd"]["path"]).is_file():
        pytest.skip("research 3's knife_v5 folder is not on this machine")
    r5 = V.check(e5["usd"]["path"], v4, e5["usd"]["sha256"], e5["textures"])
    t5 = r5["records"]["thickness"]
    row = next(r for r in t5["rows"] if abs(r["x"] - 0.04) < 1e-9)
    assert row["max_mm"] == pytest.approx(1.7054, abs=2e-3) and row["ref_max_mm"] == pytest.approx(1.87) and row["diff_max_mm"] == pytest.approx(-0.1646, abs=2e-3)
    assert row["edge_mm"] == pytest.approx(0.3992, abs=2e-3) and -0.21 < t5["mean_diff_max_mm"] < -0.05 and len(t5["rows"]) == 161
    assert r5["ok"] is True and "thickness" not in r5["conditions"], "a record: no condition reads it"


def test_v5b_visual_is_v4s_physics_by_reference_and_its_own_usd_and_textures_pinned():
    """v5b (the demonstrations' knife, coordinator 12-03): v5's geometry with other blade textures; only the USD and textures are its own."""
    EK = _knife()
    v4, v5, v5b = EK.get("v4_handmade"), EK.get("v5_visual"), EK.get("v5b_visual")
    for k in ("mount", "mpm", "hulls", "hand_points"):
        assert v5b[k] is v4[k], f"{k}: the same object, not a copy"
    assert v5b["usd"]["path"].endswith("knife_v5/asset_v5b/knife_wrist_v5b_visual.usda") and v5b["usd"]["path"] != v5["usd"]["path"]
    assert v5b["usd"]["sha256"] == "74f19c696f2c722faed507c6fe4b0355b0fa51d2969edafeb35e3e29e61042d5"
    assert sorted(v5b["textures"]) == sorted(v5["textures"])
    assert all(Path(p["path"]).parent == Path(v5b["usd"]["path"]).parent / "textures" for p in v5b["textures"].values())
    changed = {n for n in v5b["textures"] if v5b["textures"][n]["sha256"] != v5["textures"][n]["sha256"]}
    assert changed == {"blade_albedo.png", "blade_roughness.png"}, "v5b changes the blade's texture values only"
    r = EK.record("v5b_visual")
    assert r["usd_sha256"] == v5b["usd"]["sha256"] and r["hulls_sha256"] == EK.record(V4)["hulls_sha256"] and r["mpm"] == EK.record(V4)["mpm"]


def test_the_v5b_usd_of_research_3_meets_the_conditions_where_it_is_on_this_machine():
    V = _check()
    EK, v4 = _v4_usd()
    e = EK.get("v5b_visual")
    if not Path(e["usd"]["path"]).is_file():
        pytest.skip("research 3's knife_v5/asset_v5b folder is not on this machine")
    assert EK.check_file(e["usd"]) == e["usd"]["sha256"] and set(EK.check_textures(e)) == set(e["textures"])
    r = V.check(e["usd"]["path"], v4, e["usd"]["sha256"], e["textures"])
    assert r["ok"] is True, {k: c for k, c in r["conditions"].items() if not c["ok"]}
    by = r["conditions"]["outline"]["by_mesh_mm"]
    assert by["blade"] == pytest.approx(0.0234, abs=2e-4) and by["bolster"] == 0.0 and by["handle"] < 1e-6
