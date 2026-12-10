# SPDX-License-Identifier: Apache-2.0
"""elrobot_self_eye: the values against the placement rule's tool, the gate's rules, the time split and the tools that read the
records. Pure (numpy, scipy): both environments. The runner's wiring is in test_elrobot_self_eye_runner.py.

The expected values in tests/data/self_eye_reference_v9b3.json are the rule tool's (path_check_v9c.dists), written once by
scripts/cutting/tools/self_eye_reference.py. They are compared for equality: no tolerance.
"""

import hashlib
import importlib.util
import io
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
import elrobot_self_eye as SEC  # noqa: E402
import elrobot_timing as TM  # noqa: E402

pytestmark = pytest.mark.skipif(not SEC.elrobot_kin.URDF.is_file(), reason="the ElRobot's URDF is not on this machine")

DATA = REPO / "tests" / "data"
REF = json.loads((DATA / "self_eye_reference_v9b3.json").read_text())
PATHS = DATA / REF["paths_npz"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrubbed_literals as SL  # noqa: E402
V9B3 = Path(SL.data_path(REF["base_json"]["path"]))


@pytest.fixture(scope="module")
def paths():
    assert hashlib.sha256(PATHS.read_bytes()).hexdigest() == REF["paths_npz_sha256"]
    return dict(np.load(PATHS))


def _mounts():
    return np.array(REF["B"]), np.array(REF["T_G_knife"]), np.array(REF["T_G_cam"]), REF["pedestal_v9"]


# ---- the values against the rule's tool ----

@pytest.mark.parametrize("case", list(REF["cases"]))
def test_the_minima_equal_the_rule_tools(paths, case):
    want = REF["cases"][case]
    got = SEC.self_eye(paths[case], *_mounts())
    assert got["poses_measured"] == want["poses"] == len(paths[case])
    assert {k: got["knife_self"][k] for k in ("mm", "pose", "link", "knife_part")} == \
        {k: want["knife_self"][k] for k in ("mm", "pose", "link", "knife_part")}
    assert {k: got["eye"][k] for k in ("mm", "pose", "mesh")} == {k: want["eye"][k] for k in ("mm", "pose", "mesh")}


def test_the_reference_holds_the_cases_that_matter():
    """Values over the bar, contacts, and non-zero values under the bar for both checks; whole paths' knife_self is v9b4's too."""
    knife = [c["knife_self"]["mm"] for c in REF["cases"].values()]
    eye = [c["eye"]["mm"] for c in REF["cases"].values()]
    assert any(v == 0.0 for v in knife) and any(0.0 < v < 10.0 for v in knife) and any(v > 10.0 for v in knife)
    assert any(v == 0.0 for v in eye) and any(0.0 < v < 10.0 for v in eye) and any(v > 10.0 for v in eye)
    whole = [c for c in REF["cases"].values() if c["source"]["cut"] is None and not c["source"]["synthetic"]]
    assert len(whole) == 4 and all(c["v9b4_knife_self"] == {k: c["knife_self"][k] for k in c["v9b4_knife_self"]} for c in whole)
    assert REF["digest_ref"]["same_input"] is True and REF["pedestal_v9"] == REF["pedestal_v3"]


def test_the_constants_are_the_rule_tools():
    assert np.array_equal(SEC.CAM_PTS, np.array(REF["CAM_PTS"]))
    assert sorted(SEC.geometry()["hand"]) == REF["hand_links"]
    assert list(SEC.geometry()["own"]) == REF["own_links"]  # the order too: a tie goes to the link met first
    assert (SEC.SELF_MM, SEC.EYE_MM) == (REF["self_mm"], REF["eye_mm"])


def test_the_runners_base_mounts_and_box_are_the_rule_tools():
    pytest.importorskip("torch")  # elrobot_onearm reads simfoundry.utils through its guard
    import elrobot_onearm as EO

    for path in (V9B3, Path(EO.KNIFE_MOUNT_PATH), Path(EO.WRIST_MOUNT_PATH)):
        if not path.is_file():
            pytest.skip(f"{path} is not on this machine")
    base = EO.load_base(V9B3)
    assert base["sha256"] == REF["base_json"]["sha256"]
    assert np.array_equal(EO.base_pose(base["pos_m"], base["yaw_rad"]), np.array(REF["B"]))
    assert np.array_equal(EO.load_knife_mount_pinned()["T"], np.array(REF["T_G_knife"]))
    assert np.array_equal(EO.right_wrist_mount()[0], np.array(REF["T_G_cam"]))
    box = EO.pedestal_box_entry(base["pos_m"], base["yaw_rad"])[3]
    assert [box["lo"].tolist(), box["hi"].tolist()] == REF["pedestal_v3"]


def test_without_a_box_the_eye_is_measured_against_the_links_only(paths):
    B, K, C, box = _mounts()
    q = paths["synthetic_to_contact"][:5]
    near = [np.array(box[0]) - 5.0, np.array(box[1]) + 5.0]  # a box that holds the eye: 0 mm
    assert SEC.self_eye(q, B, K, C, near)["eye"] == {"mm": 0.0, "pose": 0, "mesh": "pedestal"}
    assert SEC.self_eye(q, B, K, C, None)["eye"]["mesh"] in SEC.geometry()["own"]


def test_an_empty_path_and_a_scene_clearance(paths):
    got = SEC.self_eye(np.zeros((0, 7)), *_mounts())
    assert got["knife_self"]["mm"] is None and got["eye"]["mm"] is None and got["scene"] == "재지 않음"
    with pytest.raises(NotImplementedError):
        SEC.self_eye(paths["synthetic_to_contact"][:1], *_mounts(), scene_clearance=lambda eyes: (0.0, "x"))


# ---- the gate ----

def _gate(mode="stop"):
    return SEC.UnitGate(lambda q, E: E, *_mounts(), mode=mode)  # the "hand targets" are joints: the solve gives them back


def _unit(gate, unit, q, **kw):
    gate.check(unit, list(q), [unit] * len(q), np.zeros(7), **kw)


@pytest.fixture(scope="module")
def pieces(paths):
    """A path over both bars, and one whose knife comes to 0 mm from base_link (the -90 turn)."""
    return paths["C1_s2"][1700:1900], paths["C2_s0"][1440:1520]


def test_the_joints_are_solved_one_from_the_other_from_the_arms_joints():
    seen = []

    def solve(q, E):
        seen.append(q.copy())
        return q + E[0, 0]

    gate = SEC.UnitGate(solve, *_mounts())
    E = [np.full((4, 4), v) for v in (1.0, 2.0, 4.0)]
    out = gate.joints(E, np.arange(7.0))
    assert np.array_equal(out, np.arange(7.0) + np.array([[1.0], [3.0], [7.0]]))
    assert np.array_equal(seen[0], np.arange(7.0)) and np.array_equal(seen[2], np.arange(7.0) + 3.0)


def test_a_clean_unit_runs_and_a_unit_under_the_bar_is_refused_with_the_rules_line(pieces):
    clean, contact = pieces
    gate = _gate()
    _unit(gate, "stroke", clean)
    assert not gate.refused
    with pytest.raises(SEC.SelfEyeRejected) as err:
        _unit(gate, "turn", contact)
    assert re.fullmatch(r"\(i\) knife_self 0\.0 mm base_link \(turn, turn\)", err.value.why) and err.value.unit == "turn"
    assert gate.refused
    summary, units = gate.take()
    assert summary["ok"] is False and summary["why"] == err.value.why and summary["gate"] == "stop"
    assert summary["refused_unit"] == "turn" and summary["units_under_bar"] == ["turn"] and summary["units"] == 2
    assert summary["knife_self"]["mm"] == 0.0 and summary["knife_self"]["unit"] == "turn"
    assert [(u["unit"], u["run"]) for u in units] == [("stroke", True), ("turn", False)]
    assert all(u["seconds"] > 0 for u in units) and summary["seconds"] == pytest.approx(sum(u["seconds"] for u in units), abs=2e-3)
    assert not gate.refused and gate.take()[0]["units"] == 0  # take() starts the gate again


def test_the_record_gate_runs_every_unit_and_says_the_same(pieces):
    clean, contact = pieces
    gate = _gate("record")
    for unit, q in (("turn", contact), ("approach", contact[-5:]), ("stroke", clean)):
        _unit(gate, unit, q)
    summary, units = gate.take()
    assert summary["ok"] is False and summary["gate"] == "record" and summary["refused_unit"] is None
    assert summary["why"] == "(i) knife_self 0.0 mm base_link (turn, turn)"  # the first unit under the bar
    assert summary["units_under_bar"] == ["turn", "approach"] and all(u["run"] for u in units) and len(units) == 3
    with pytest.raises(ValueError):
        _gate("off")


def test_the_end_lift_is_recorded_and_never_refused(pieces):
    clean, contact = pieces
    gate = _gate()
    _unit(gate, "stroke", clean)
    _unit(gate, "lift", contact, end_lift=True)
    summary, units = gate.take()
    assert summary["ok"] is True and summary["why"] is None and summary["units"] == 1
    assert summary["end_lift_under_bar"] is True and summary["end_lift"]["knife_self"]["mm"] == 0.0
    assert summary["knife_self"]["mm"] > 10.0, "the episode's minima are the retimed units'; the end lift's are kept apart"
    assert units[-1]["end_lift"] is True and units[-1]["run"] is True
    gate = _gate()
    _unit(gate, "lift", clean, end_lift=True)
    assert gate.take()[0]["end_lift_under_bar"] is False
    assert _gate().take()[0]["end_lift_under_bar"] is None


def test_the_bar_is_on_the_rounded_value_and_knife_self_comes_first():
    def m(k, e):
        return {"knife_self": {"mm": k, "link": "L"}, "eye": {"mm": e, "mesh": "M"}}

    assert SEC.under_bar(m(10.0, 10.0)) is None and SEC.under_bar(m(None, None)) is None
    assert SEC.under_bar(m(9.999, 50.0))[:2] == ("(i)", "knife_self")
    assert SEC.under_bar(m(50.0, 9.999))[:2] == ("(ii)", "eye")
    assert SEC.under_bar(m(1.0, 1.0))[:2] == ("(i)", "knife_self")


@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize("dicing", [True, False])
def test_an_episode_with_a_unit_under_the_bar_fails(ok, dicing):
    outcome = {"success": True, "dice_basic": True, "dice_strict": True, "cut_complete": True}
    SEC.apply_to_outcome(outcome, {"ok": ok, "why": None if ok else "(i)"}, dicing)
    assert outcome["rule_self_eye"]["ok"] is ok and outcome["success"] is ok and outcome["cut_complete"] is True
    assert (outcome["dice_basic"], outcome["dice_strict"]) == ((ok, ok) if dicing else (True, True))


def test_the_setup_record_names_the_bars_the_gate_and_the_files():
    r = SEC.setup_record("record")
    assert r["gate"] == "record" and (r["self_mm"], r["eye_mm"]) == (10.0, 10.0) and r["background_mesh_in_obstacles"] is False
    assert "never selected" in r["gate_record"] and "the runner" in r["why_format"] and r["scene"] == "재지 않음"
    for name in ("collider_hulls.npz", "convex_distance.py", "exact_clearance.py", "arm_ik.py", "elrobot_kin.py", "elrobot_self_eye.py",
                 "elrobot_follower.urdf"):
        assert re.fullmatch(r"[0-9a-f]{32}", r["md5"][name]), name


# ---- a refused episode's record and the tools that read the records ----

def _tool(name):
    spec = importlib.util.spec_from_file_location(f"{name}_self_eye", REPO / "scripts" / "cutting" / "policy" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _refused(folder, pieces, seed=0):
    """An episode refused before its first recorded step, as the runner writes it."""
    folder.mkdir(parents=True, exist_ok=True)
    gate = _gate()
    with pytest.raises(SEC.SelfEyeRejected):
        _unit(gate, "home", pieces[1])
    log = io.StringIO()
    from onearm_generator_harness import OLD_DRAW

    SEC.write_refused_episode(folder, log, {"seed": seed, "mode": "dice", "draw": {}, "robot": "elrobot", "dice_board_gap_mm": 1.0,
                                            "draw_range": {"range": OLD_DRAW, "source": "base json dice.draw"}}, gate, True,
                              timing={"plan_s": 1.0})
    j = folder / f"ep_{seed:05d}.json"
    assert json.loads(log.getvalue()) == json.loads(j.read_text()) and not j.with_suffix(".npz").exists()
    return j


def _first_cut_then_refused(folder, seed=1, rule=True):
    """The case the stub dice episode gave: the first cut is through, two pieces of 50/50, then the turn is refused. Its readings are
    a success's; only rule_self_eye says otherwise (with ``rule`` False the key is left out: the control)."""
    folder.mkdir(parents=True, exist_ok=True)
    outcome = {"n_cuts": 1, "cut_complete": True, "connected_pieces": 2, "second_piece_frac": 0.5, "edge_min_above_board_mm": 6.0,
               "board_moved_mm": 0.0, "held": True, "hand_drift_deg": 0.0, "success": not rule, "sim_blown": False}
    if rule:
        outcome["rule_self_eye"] = {"ok": False, "why": "(i) knife_self 0.0 mm base_link (turn, turn)"}
    steps = np.zeros((10, 10), dtype=np.float32)
    steps[:, 5] = 0.5
    state = np.zeros((10, 16), dtype=np.float32)
    state[:, 15] = 1.0
    j = folder / f"ep_{seed:05d}.json"
    np.savez(j.with_suffix(".npz"), steps=steps, state=state, t=np.arange(10) * 0.01, block=np.zeros(7, np.float32))
    j.write_text(json.dumps({"seed": seed, "draw": {}, "outcome": outcome, "order_in_process": seed}))
    return j


def test_the_refused_episodes_record(tmp_path, pieces):
    info = json.loads(_refused(tmp_path, pieces).read_text())
    o = info["outcome"]
    assert o["success"] is False and o["dice_basic"] is False and o["dice_strict"] is False and o["physics_steps"] == 0
    assert o["rule_self_eye"]["why"] == "(i) knife_self 0.0 mm base_link (home, home)" and o["timing"] == {"plan_s": 1.0}
    assert info["self_eye"][0]["run"] is False


def test_select_demos_rejects_both_kinds_and_accepts_the_same_readings_without_the_rule(tmp_path, pieces):
    pytest.importorskip("PIL")
    sel = _tool("select_demos")
    control = sel.judge(_first_cut_then_refused(tmp_path / "control", rule=False))
    assert control["accepted"] is True, "the readings alone are a success: the control"
    cut = sel.judge(_first_cut_then_refused(tmp_path / "run"))
    assert cut["accepted"] is False and cut["why"] == ["self_eye (i) knife_self 0.0 mm base_link (turn, turn)"]
    gone = sel.judge(_refused(tmp_path / "run", pieces))
    assert gone["accepted"] is False and gone["ticks"] == 0 and gone["why"][0].startswith("self_eye (i)")


def test_select_demos_main_counts_a_refused_episode_without_arrays_and_still_draws_nothing_of_it(tmp_path, pieces, monkeypatch, capsys):
    pytest.importorskip("PIL")
    sel = _tool("select_demos")
    _refused(tmp_path / "run", pieces)
    monkeypatch.setattr(sys, "argv", ["select_demos.py", "--runs", str(tmp_path / "run"), "--out", str(tmp_path / "out"), "--board-gap-mm", "1.0", "--knife", "v4_handmade"])
    sel.main()
    assert "episodes 1, accepted 0" in capsys.readouterr().out
    assert (tmp_path / "out" / "accepted.txt").read_text() == ""


def test_select_demos_still_stops_on_missing_arrays_that_no_rule_explains(tmp_path):
    pytest.importorskip("PIL")
    sel = _tool("select_demos")
    j = _first_cut_then_refused(tmp_path, rule=False)
    j.with_suffix(".npz").unlink()
    with pytest.raises(FileNotFoundError):
        sel.judge(j)


def test_eval_summary_counts_both_kinds_as_failures(tmp_path, pieces):
    ev = _tool("eval_summary")
    _refused(tmp_path / "run", pieces)
    _first_cut_then_refused(tmp_path / "run")
    row = ev.run_row(tmp_path / "run")
    assert row["n"] == 2 and row["basic"] == 0 and row["strict"] == 0 and row["kinds"]["self_eye"] == 2
    _first_cut_then_refused(tmp_path / "control", rule=False)
    assert ev.run_row(tmp_path / "control")["basic"] == 1
    only = tmp_path / "only"
    _refused(only, pieces)
    assert ev.run_row(only)["basic"] == 0


def test_the_picking_rejects_a_refused_episode_without_arrays_by_name(tmp_path, pieces):
    """The demonstration picking (policy/demo_selection.py, which replaced dice_select's keeping of every strict episode for the ElRobot)
    reads the gate's refusal as a rejection, with no npz to hash and no recomputed verdict to compare with."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cutting" / "policy"))
    import demo_selection as DS

    j = _refused(tmp_path / "run", pieces)
    row = DS.judge({"kind": "episode", "path": j, "info": json.loads(j.read_text()), "setup": {}})
    assert row["state"] == "rejected" and row["reason"] == "self_eye_refused" and row["npz"] is None


def test_npz_to_lerobot_leaves_out_a_refused_episode_with_all(tmp_path, pieces, monkeypatch):
    n2l = _tool("npz_to_lerobot")
    for name in ("lerobot", "lerobot.datasets", "lerobot.datasets.lerobot_dataset"):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(LeRobotDataset=None))
    _refused(tmp_path / "run", pieces)
    with pytest.raises(SystemExit, match="no episodes"):
        n2l.main(["--src", str(tmp_path / "run"), "--root", str(tmp_path / "ds"), "--all"])


# ---- the time split ----

def test_the_time_split_adds_up_and_boot_is_the_first_episodes_only():
    now = [100.0]
    t = TM.EpisodeTiming(clock=lambda: now[0])
    for part, s in (("plan_s", 5.0), ("physics_s", 3.0), ("render_s", 2.0), ("self_eye_s", 4.0), ("plan_s", 1.0)):
        t.add(part, s)
    now[0] = 104.0
    t.since("write_s", 103.0)
    now[0] = 120.0
    later = t.record()
    assert later == {"plan_s": 6.0, "physics_s": 3.0, "render_s": 2.0, "write_s": 1.0, "other_s": 8.0, "self_eye_s": 4.0,
                     "total_s": 20.0}
    first = t.record(boot_s=30.0)
    assert first["boot_s"] == 30.0 and first["total_s"] == 50.0 and first["other_s"] == 8.0
    assert sum(first[k] for k in ("boot_s", "plan_s", "physics_s", "render_s", "write_s", "other_s")) == pytest.approx(first["total_s"])
    with pytest.raises(KeyError):
        t.add("solver_s", 1.0)


def test_the_process_age_is_this_processes():
    import time

    a = TM.process_age_s()
    time.sleep(0.3)
    assert 0.0 < a < 24 * 3600 and TM.process_age_s() - a == pytest.approx(0.3, abs=0.15)


# ---- the next episode of the same process, and a path far from every link ----

@pytest.mark.parametrize("mode", ["stop", "record"])
def test_the_gate_keeps_nothing_of_the_episode_before(pieces, mode):
    """One gate serves every episode of a process: after take(), an episode whose units all pass is ok, whatever the one before did."""
    clean, contact = pieces
    gate = _gate(mode)
    _unit(gate, "stroke", clean)
    if mode == "stop":
        with pytest.raises(SEC.SelfEyeRejected):
            _unit(gate, "turn", contact)
    else:
        _unit(gate, "turn", contact)
    _unit(gate, "lift", contact, end_lift=True)
    first, _ = gate.take()
    assert first["ok"] is False and first["why"] and first["units_under_bar"] == ["turn"], "the premise: the first episode fails"
    _unit(gate, "stroke", clean)
    _unit(gate, "stroke", clean)
    second, units = gate.take()
    assert second["ok"] is True and second["why"] is None and second["refused_unit"] is None and second["units_under_bar"] == []
    assert second["units"] == 2 and len(units) == 2 and second["end_lift"] is None and second["end_lift_under_bar"] is None
    assert second["knife_self"]["mm"] > 10.0 and not gate.refused
    outcome = {"success": True, "dice_basic": True, "dice_strict": True}
    SEC.apply_to_outcome(outcome, second, True)
    assert outcome["success"] is True and outcome["dice_basic"] is True and outcome["dice_strict"] is True


FAR = json.loads((DATA / "self_eye_reference_far.json").read_text())


def test_a_knife_far_from_every_link_is_measured_exactly_as_the_rule_tool_does():
    """Every sphere bound on this path is over 10 mm, so knife_self is measured only because the running minimum (not the bar alone)
    is above the bounds: a check against the bar alone would measure nothing here."""
    g = SEC.geometry()
    B, T_k = np.array(REF["B"]), np.array(REF["T_G_knife"])
    q = np.array(FAR["q"])
    for pose in q:
        Tl, _ = g["robot"].fk(SEC.arm_ik._joints(pose))
        K = B @ Tl["Gripper_Base_v1_1"] @ T_k
        bounds = [np.linalg.norm(K[:3, :3] @ k.center + K[:3, 3] - ((B @ Tl[n])[:3, :3] @ p.center + (B @ Tl[n])[:3, 3]))
                  - k.radius - p.radius for k in g["knife"].values() for n, p in g["own"].items()]
        assert min(bounds) > 0.010, "the premise: no bound under the bar"
    got = SEC.self_eye(q, *_mounts())
    assert {k: got["knife_self"][k] for k in ("mm", "pose", "link", "knife_part")} == FAR["knife_self"] and got["knife_self"]["mm"] > 10.0
    assert {k: got["eye"][k] for k in ("mm", "pose", "mesh")} == FAR["eye"]
