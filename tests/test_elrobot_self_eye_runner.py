# SPDX-License-Identifier: Apache-2.0
"""The knife-self and eye gate in the one-arm generator, on the CPU stub (onearm_stub_env), with the dice arguments of the D3 smoke
and the v8a base file. Its second direction turns the knife through base_link, so a unit comes under the bar after the first cut.

What is checked: stop ends the episode at that unit without running it; record runs every unit and says the same; the joints the
gate measured are the joint commands the arm then sent, compared for equality; a refusal before the first recorded step writes the
episode's JSON without arrays and the run goes on; a refused move to home0 stops the run; setup.json, the episode and the time split.
"""

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # the generator's stub: the simfoundry environment

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]

import elrobot_self_eye as SEC  # noqa: E402
import elrobot_zcap_control as Z  # noqa: E402
import onearm_stub_env as OS  # noqa: E402
import test_elrobot_dice_stub_episode as STUB  # noqa: E402
from onearm_generator_harness import Stop, run_to_environment  # noqa: E402

pytestmark = pytest.mark.skipif(not (Z.available() and STUB.CAM.is_file()),
                                reason="the v8a files, the boardfit scene or the camera are not here")
TIMING_KEYS = {"plan_s", "physics_s", "render_s", "write_s", "other_s", "self_eye_s", "total_s"}


def _argv(out, *extra, seeds=(0, 1)):
    return Z.argv(out, seeds=seeds) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist", *extra]


def _run(tmp, *extra, refuse_calls=(), seeds=(0, 1), name="gen_self_eye"):
    """One run of the stub dice. ``refuse_calls``: the gate's check calls (1 = the move to home0) that are put under the bar whatever
    they measure. Returns the harness's capture with ``checks``: each check's unit, measured joints, and whether it raised."""
    checks = []
    real_check, real_under = SEC.UnitGate.check, SEC.under_bar

    def check(gate, unit, E_poses, labels, q0, **kw):
        n = len(checks) + 1
        if n in refuse_calls:
            SEC.under_bar = lambda m: ("(i)", "knife_self", {**m["knife_self"], "mm": 1.0, "label": unit}, "forced")
        entry = {"unit": unit, "end_lift": kw.get("end_lift", False), "refused": False}
        checks.append(entry)
        try:
            real_check(gate, unit, E_poses, labels, q0, **kw)
        except SEC.SelfEyeRejected:
            entry["refused"] = True
            raise
        finally:
            entry["q"] = gate.last_q.copy()
            SEC.under_bar = real_under

    with pytest.MonkeyPatch.context() as mp:
        STUB.tracker_calls.__wrapped__(mp)
        mp.setattr(SEC.UnitGate, "check", check)
        # a second episode hides the first one's food points; the stub's points have no prim (the older stub runs have one episode)
        prim = types.SimpleNamespace(SetActive=lambda on: None)
        mp.setattr(OS.FakeFoodPoints, "points", types.SimpleNamespace(GetPrim=lambda: prim), raising=False)
        cap = OS.run_to_episode(_argv(tmp / "out", *extra, seeds=seeds), name=name)
    cap["checks"], cap["out"] = checks, tmp / "out"
    return cap


def _find(solves, q, start):
    """The index in the arm's solves where the block q sits, equal in every bit, at or after start; None if nowhere."""
    first = np.flatnonzero((solves[start:] == q[0]).all(axis=1)) + start
    return next((int(i) for i in first if i + len(q) <= len(solves) and np.array_equal(solves[i:i + len(q)], q)), None)


def _assert_measured_is_run(cap):
    """Every unit that ran is a block of the arm's own solves, in order, equal bit for bit; a refused unit is not among them."""
    solves = np.array(cap["solves"])
    at = 0
    for c in cap["checks"]:
        if c["refused"]:
            assert _find(solves, c["q"], 0) is None, f"the refused {c['unit']} was run"
            continue
        i = _find(solves, c["q"], at)
        assert i is not None, f"the measured joints of {c['unit']} are not what the arm sent"
        at = i + len(c["q"])
    return at


@pytest.fixture(scope="module")
def stopped(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("stop"), name="gen_self_eye_stop")


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("record"), "--self-eye-gate", "record", name="gen_self_eye_record")


# ---- stop ----

def test_stop_ends_the_episode_at_the_unit_under_the_bar_without_running_it(stopped):
    ep = stopped["episode"]
    o = ep["outcome"]
    r = o["rule_self_eye"]
    assert re.fullmatch(r"\(i\) knife_self 0\.0 mm base_link \(turn, turn\)", r["why"]), r["why"]
    assert r["ok"] is False and r["gate"] == "stop" and r["refused_unit"] == "turn" and r["units_under_bar"] == ["turn"]
    assert o["success"] is False and o["dice_basic"] is False and o["dice_strict"] is False
    assert ep["self_eye"][-1]["unit"] == "turn" and ep["self_eye"][-1]["run"] is False
    assert all(u["run"] for u in ep["self_eye"][:-1])
    assert [u["phase"] for u in ep["retime"]][-1] != "turn", "the refused unit is not among the units run"
    assert len(ep["retime"]) == len(ep["self_eye"]), "the move to home0's retime record is the first episode's, as before the gate"
    assert "strokes" not in o["dice_plan"] and r["end_lift"] is None
    assert [c["refused"] for c in stopped["checks"]].count(True) == 1 and stopped["checks"][-1]["refused"]
    z = np.load(stopped["npz"])
    assert o["physics_steps"] == len(z["steps"]) == len(z["step_q"]) > 0


def test_stop_what_ran_is_what_was_measured(stopped):
    _assert_measured_is_run(stopped)
    z = np.load(stopped["npz"])
    ran = [c for c in stopped["checks"][2:] if not c["refused"]]  # after the move to home0 and the episode's home: the recorded units
    assert np.array_equal(np.concatenate([c["q"] for c in ran]).astype(np.float32), z["joint_cmd_steps"])


def test_the_readings_of_a_refused_episode_look_like_a_success_and_no_tool_takes_it(stopped, tmp_path, monkeypatch, capsys):
    o = stopped["episode"]["outcome"]
    assert o["cut_complete"] is True and o["connected_pieces"] == 2 and o["second_piece_frac"] == 0.5  # the case, from the stub
    sys.path.insert(0, str(REPO / "scripts" / "cutting" / "policy"))
    import demo_selection as DS  # the ElRobot's demonstration picking (it replaced dice_select's keeping of every strict episode)

    row = DS.judge({"kind": "episode", "path": stopped["out"] / "ep_00000.json", "info": stopped["episode"], "setup": stopped["setup"]})
    assert row["state"] == "rejected" and row["reason"] == "self_eye_refused", "the readings say success; the gate's refusal wins, by name"
    spec = importlib.util.spec_from_file_location("select_demos_runner", REPO / "scripts" / "cutting" / "policy" / "select_demos.py")
    sel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sel)
    got = sel.judge(stopped["out"] / "ep_00000.json")
    assert got["accepted"] is False and any(w.startswith("self_eye (i)") for w in got["why"])


def test_setup_json_says_which_gate_and_which_files(stopped, recorded):
    for cap, mode in ((stopped, "stop"), (recorded, "record")):
        s = cap["setup"]["self_eye"]
        assert s["gate"] == mode and (s["self_mm"], s["eye_mm"]) == (10.0, 10.0) and s["background_mesh_in_obstacles"] is False
        assert s["scene"] == "재지 않음" and "elrobot_self_eye.py" in s["md5"]
    assert "self_eye_gate" not in stopped["setup"]["args"] and recorded["setup"]["args"]["self_eye_gate"] == "record"


def test_the_time_split_is_in_the_outcome_and_the_json_on_disk(stopped, recorded):
    for cap in (stopped, recorded):
        t = cap["episode"]["outcome"]["timing"]
        assert set(t) == TIMING_KEYS | {"boot_s"} and all(v >= 0 for v in t.values()), t
        assert sum(t[k] for k in ("boot_s", "plan_s", "physics_s", "render_s", "write_s", "other_s")) == pytest.approx(
            t["total_s"], abs=0.01)
        units = cap["episode"]["self_eye"]
        assert sum(u["seconds"] for u in units) <= t["self_eye_s"] + 0.01 <= t["plan_s"] + 0.02, t
        rows_wall = t["physics_s"]
        assert rows_wall > 0.0 and t["render_s"] > 0.0 and t["write_s"] > 0.0


# ---- record ----

def test_record_runs_every_unit_and_says_what_stop_said(stopped, recorded):
    o = recorded["episode"]["outcome"]
    r = o["rule_self_eye"]
    assert r["why"] == stopped["episode"]["outcome"]["rule_self_eye"]["why"] and r["ok"] is False and r["gate"] == "record"
    assert r["refused_unit"] is None and r["units_under_bar"][0] == "turn" and len(r["units_under_bar"]) > 1
    assert all(u["run"] for u in recorded["episode"]["self_eye"]) and not any(c["refused"] for c in recorded["checks"])
    assert len(o["dice_plan"]["strokes"]) == 6 and o["physics_steps"] > stopped["episode"]["outcome"]["physics_steps"]
    assert o["success"] is False and o["dice_basic"] is False


def test_record_the_end_lift_is_measured_and_what_ran_is_what_was_measured(recorded):
    end = _assert_measured_is_run(recorded)
    assert end > 0
    z = np.load(recorded["npz"])
    assert np.array_equal(np.concatenate([c["q"] for c in recorded["checks"][2:]]).astype(np.float32), z["joint_cmd_steps"])
    last = recorded["checks"][-1]
    assert last["end_lift"] is True and [c["end_lift"] for c in recorded["checks"]].count(True) == 1
    r = recorded["episode"]["outcome"]["rule_self_eye"]
    assert r["end_lift"]["poses"] == len(last["q"]) and r["end_lift_under_bar"] is False
    assert r["units"] == len(recorded["episode"]["self_eye"]) - 1


# ---- refusals before the first recorded step ----

@pytest.mark.parametrize("call, unit", [(2, "home"), (3, "lift")], ids=["the-episodes-home", "the-first-dice-unit"])
def test_a_refusal_before_the_first_recorded_step_writes_the_json_alone_and_the_run_goes_on(tmp_path, call, unit):
    cap = _run(tmp_path, refuse_calls=(call,), seeds=(0, 2), name=f"gen_self_eye_early_{call}")
    first = json.loads((cap["out"] / "ep_00000.json").read_text())
    o = first["outcome"]
    assert o["success"] is False and o["dice_basic"] is False and o["rule_self_eye"]["why"] == f"(i) knife_self 1.0 mm forced ({unit}, {unit})"
    assert o["physics_steps"] == 0 and not (cap["out"] / "ep_00000.npz").exists() and set(o["timing"]) == TIMING_KEYS | {"boot_s"}
    assert [json.loads(line)["seed"] for line in (cap["out"] / "episodes.jsonl").read_text().splitlines()] == [0, 1]
    second = json.loads((cap["out"] / "ep_00001.json").read_text())  # the next seed starts clean
    assert second["self_eye"][0]["unit"] == "home" and second["self_eye"][0]["end_lift"] is False
    assert not any(u["end_lift"] for u in second["self_eye"]) and "boot_s" not in second["outcome"]["timing"]
    assert len(second["self_eye"]) > len(first["self_eye"]) and (cap["out"] / "ep_00001.npz").is_file()
    _assert_measured_is_run(cap)
    from onearm_generator_harness import OLD_DRAW

    want = {"range": OLD_DRAW, "source": "base json dice.draw"}  # the draw ranges: in setup.json and in both episodes, the refused one too
    assert cap["setup"]["dice_draw"] == want and first["draw_range"] == want and second["draw_range"] == want


def test_a_refused_move_to_home0_stops_the_run(tmp_path):
    with pytest.raises(SystemExit, match=r"refused: the move to home0 before the first episode: \(i\) knife_self 1\.0 mm forced"):
        _run(tmp_path, refuse_calls=(1,), name="gen_self_eye_home0")
    assert not (tmp_path / "out" / "ep_00000.json").exists()


# ---- the option ----

def _without_the_robot(a):
    """The Franka's arguments: --robot and the two base options go, with their values."""
    out, skip = [], False
    for x in a:
        if skip:
            skip = False
        elif x in ("--robot", "--robot-base-json", "--robot-base-rule"):
            skip = True
        else:
            out.append(x)
    return out


def _as_expert(a):
    i = a.index("--mode")
    return a[:i + 1] + ["expert"] + a[i + 2:]


@pytest.mark.parametrize("change, words", [(_without_the_robot, "--self-eye-gate needs --robot elrobot"),
                                           (_as_expert, "--self-eye-gate is the dice's: --mode dice")], ids=["franka", "expert"])
def test_the_option_is_the_elrobot_dices(tmp_path, capsys, change, words):
    built = []

    def environment(configs):
        built.append(configs)
        raise Stop()

    with pytest.raises(SystemExit) as err:
        run_to_environment(OS.GEN, change(_argv(tmp_path / "out", "--self-eye-gate", "record")), name="gen_self_eye_option",
                           environment=environment)
    assert err.value.code == 2 and built == [] and words in capsys.readouterr().err


# ---- two episodes of one process ----

def test_the_episode_after_a_refused_one_starts_clean_in_the_runner(tmp_path, monkeypatch):
    """The first episode's home move is put under the bar; every other check says clear. The second episode of the same process is
    ok, with nothing of the first in its summary."""
    monkeypatch.setattr(SEC, "under_bar", lambda measured: None)  # _run puts the forced call under the bar, then restores this
    cap = _run(tmp_path, refuse_calls=(2,), seeds=(0, 2), name="gen_self_eye_two_episodes")
    first = json.loads((cap["out"] / "ep_00000.json").read_text())["outcome"]
    assert first["rule_self_eye"]["ok"] is False and first["success"] is False, "the premise"
    second = json.loads((cap["out"] / "ep_00001.json").read_text())
    r = second["outcome"]["rule_self_eye"]
    assert r["ok"] is True and r["why"] is None and r["refused_unit"] is None and r["units_under_bar"] == []
    assert r["units"] == len([u for u in second["self_eye"] if not u["end_lift"]]) > 0
    assert (cap["out"] / "ep_00001.npz").is_file() and len(second["outcome"]["dice_plan"]["strokes"]) == 6
