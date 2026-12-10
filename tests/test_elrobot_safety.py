# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's safety measurement after a run (safety_posthoc.py) and the tools that read it (policy/safety_verdict.py).

h_ped is compared for equality with the rule tool's values (path_check_v9c.dists) on the reference paths. The smoke3 episode,
copied to a temporary folder (the original is never written to), must give the minima and the intervals the earlier per-step
measurement recorded. The readers count an ElRobot episode without a record of its arrays as no verdict, never as a pass.
"""

import hashlib, os
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]
import elrobot_self_eye as SE  # noqa: E402
import safety_verdict as SV  # noqa: E402

pytestmark = pytest.mark.skipif(not SE.elrobot_kin.URDF.is_file(), reason="the ElRobot's URDF is not on this machine")

DATA = REPO / "tests" / "data"
REF = json.loads((DATA / "self_eye_reference_v9b3.json").read_text())
SMOKE3 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/runs/smoke3_0d7c84b_seed0'))
SMOKE3_REF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/plumbing_prep_20261201/smoke3_step_q_self_eye_v9b3.json'))


@pytest.fixture(scope="module")
def paths():
    return dict(np.load(DATA / REF["paths_npz"]))


def _mounts():
    return np.array(REF["B"]), np.array(REF["T_G_knife"]), REF["pedestal_v9"]


def test_the_installation_links_are_the_ones_only_the_first_joint_moves():
    excluded = SE.installation_links()
    assert "base_link" in excluded and "Joint_01_1" in excluded
    assert all(len(SE.chain_revolute(n)) <= 1 for n in excluded)
    assert all(len(SE.chain_revolute(n)) >= 2 for n in SE.geometry()["links"] if n not in excluded)


@pytest.mark.parametrize("case", list(REF["cases"]))
def test_h_ped_equals_the_rule_tools(paths, case):
    B, K, box = _mounts()
    got = SE.h_ped(paths[case], B, K, box)
    assert got == REF["cases"][case]["h_ped"]


def test_h_ped_above_10_mm_is_the_bound_and_under_it_the_exact_distance(paths):
    """The reference holds values on both sides of 10 mm only if a path comes near the box; the rule's two branches are checked
    on a box moved under the knife."""
    B, K, box = _mounts()
    q = paths["C1_s2"][:1]
    far = SE.h_ped(q, B, K, box)
    assert far["mm"] > 10.0
    Tl, _ = SE.geometry()["robot"].fk(__import__("arm_ik")._joints(q[0]))
    tip = (B @ Tl["Gripper_Base_v1_1"] @ K)[:3, 3]
    centre = np.linalg.inv(B)[:3, :3] @ (tip - B[:3, 3])
    near = SE.h_ped(q, B, K, (centre - 0.002, centre + 0.002))
    assert near["mm"] == 0.0, near
    assert SE.h_ped(np.zeros((0, 7)), B, K, box) == {"mm": None, "pose": None, "part": None}


# ---- the measurement ----

def _posthoc():
    pytest.importorskip("torch")
    import safety_posthoc as SP

    return SP


def test_the_intervals_split_on_the_bar_and_on_the_name():
    SP = _posthoc()
    values = [20.0, 5.0, 4.0, 3.0, 12.0, 0.0, 0.0, 9.0, None, 1.0]
    names = ["a", "a", "a", "b", "b", "b", "b", "b", "b", "a"]
    assert SP.intervals(values, names, 10.0) == [{"steps": [1, 2], "name": "a", "min_mm": 4.0},
                                                 {"steps": [3, 3], "name": "b", "min_mm": 3.0},
                                                 {"steps": [5, 7], "name": "b", "min_mm": 0.0},
                                                 {"steps": [9, 9], "name": "a", "min_mm": 1.0}]
    assert [r["steps"] for r in SP.intervals(values, names, 0.5)] == [[5, 6]]


def _inputs():
    return {"B": np.array(REF["B"]), "T_G_knife": np.array(REF["T_G_knife"]), "T_G_cam": np.array(REF["T_G_cam"]),
            "ped": REF["pedestal_v9"], "base": {"path": "x", "sha256": "y"}}


def test_the_measures_are_the_references_minima_and_say_a_contact(paths):
    SP = _posthoc()
    q = paths["C2_s0_before_knife_self"]
    m = SP.measure(q, _inputs())
    want = REF["cases"]["C2_s0_before_knife_self"]
    assert m["knife_self"]["mm"] == want["knife_self"]["mm"] and m["knife_self"]["link"] == want["knife_self"]["link"]
    assert m["knife_self"]["step"] == want["knife_self"]["pose"] and m["eye"]["mm"] == want["eye"]["mm"]
    assert m["h_ped"] == {"mm": want["h_ped"]["mm"], "step": want["h_ped"]["pose"], "part": want["h_ped"]["part"],
                          "excluded_links": list(SE.installation_links())}
    assert m["safety_contact"] is False and not any(m["contact"].values())
    m2 = SP.measure(paths["C2_s0"][1500:1520], _inputs())
    assert m2["contact"]["knife_self"] is True and m2["safety_contact"] is True and m2["knife_self"]["step"] == 11
    assert m2["knife_self"]["under_mm"]["0.5"][0]["steps"][0] == 11
    for bad in (np.zeros((0, 7)), np.zeros((3, 6)), np.full((2, 7), np.nan)):
        with pytest.raises(SP.SafetyError):
            SP.measure(bad, _inputs())


def test_the_eye_is_measured_against_the_box_too(paths):
    """A box that holds the camera's eye: the eye's minimum is 0 mm on the box, a contact. Without the box it would be a link."""
    SP = _posthoc()
    q = paths["synthetic_to_contact"][:1]
    inputs = _inputs()
    Tl, _ = SE.geometry()["robot"].fk(__import__("arm_ik")._joints(q[0]))
    cam = inputs["B"] @ Tl["Gripper_Base_v1_1"] @ inputs["T_G_cam"]
    centre = np.linalg.inv(inputs["B"])[:3, :3] @ (cam[:3, 3] - inputs["B"][:3, 3])
    m = SP.measure(q, {**inputs, "ped": (centre - 0.02, centre + 0.02)})
    assert m["eye"]["mm"] == 0.0 and m["eye"]["mesh"] == "pedestal" and m["contact"]["eye"] and m["safety_contact"]


def test_h_ped_alone_at_0_mm_is_a_contact_too(paths, monkeypatch):
    SP = _posthoc()
    monkeypatch.setattr(SE, "h_ped", lambda *a, **k: {"mm": 0.0, "pose": 1, "part": "Joint_01_1"})
    m = SP.measure(paths["C1_s2"][:3], _inputs())
    assert m["contact"] == {"knife_self": False, "eye": False, "h_ped": True} and m["safety_contact"] is True


def _smoke3_copy(tmp_path):
    for f in (SMOKE3 / "setup.json", SMOKE3 / "ep_00000.json", SMOKE3 / "ep_00000.npz", SMOKE3_REF):
        if not f.is_file():
            pytest.skip(f"{f} is not on this machine")
    run = tmp_path / "smoke3_copy"
    run.mkdir()
    for name in ("setup.json", "ep_00000.json", "ep_00000.npz"):
        shutil.copy(SMOKE3 / name, run / name)
    return run


def test_smoke3_gives_the_minima_and_intervals_the_earlier_measurement_recorded(tmp_path, capsys):
    SP = _posthoc()
    run = _smoke3_copy(tmp_path)
    assert SP.main([str(run)]) == 0
    doc = json.loads((run / "safety_ep_00000.json").read_text())
    ref = json.loads(SMOKE3_REF.read_text())
    per = ref["per_step"]
    for key, values in (("knife_self", per["knife_self_mm"]), ("eye", per["eye_mm"])):
        assert doc[key]["mm"] == min(values) and doc[key]["step"] == values.index(min(values))
    assert doc["knife_self"]["link"] == per["knife_self_link"][doc["knife_self"]["step"]]
    assert [(r["steps"], r["name"], r["min_mm"]) for r in doc["knife_self"]["under_mm"]["10"]] == \
        [(r["steps"], r["link"], r["knife_self_mm_min"]) for r in ref["under_10mm_runs"]]
    assert [(r["steps"], r["name"]) for r in doc["knife_self"]["under_mm"]["0.5"]] == \
        [(r["steps"], r["link"]) for r in ref["under_0p5mm_runs"]]
    assert doc["steps_measured"] == ref["steps_n"] and doc["safety_contact"] is True and doc["contact"]["knife_self"] is True
    assert doc["npz_sha256"] == ref["inputs"]["npz_sha256"] and doc["base"]["sha256"] == ref["inputs"]["base_sha256"]
    assert doc["definition"].startswith("EVAL_RULE r4: safety_contact")
    assert doc["schema"] == SP.SCHEMA and set(doc["md5"]) == {"elrobot_self_eye.py", "safety_posthoc.py"}
    state, reason = SV.verdict(run / "ep_00000.json", json.loads((run / "ep_00000.json").read_text()))
    assert state == SV.CONTACT and "knife_self 0 mm" in reason
    before = (run / "safety_ep_00000.json").read_bytes()
    assert SP.measure_new(run, set()) == 0 and (run / "safety_ep_00000.json").read_bytes() == before, "never written again"
    assert "1 record(s) written" in capsys.readouterr().out


def test_a_base_that_is_not_the_runs_is_not_measured(tmp_path):
    SP = _posthoc()
    run = _smoke3_copy(tmp_path)
    setup = json.loads((run / "setup.json").read_text())
    setup["robot_files"]["robot_base"]["sha256"] = "0" * 64
    (run / "setup.json").write_text(json.dumps(setup))
    lines = []
    assert SP.measure_new(run, set(), log=lines.append) == 0 and not (run / "safety_ep_00000.json").exists()
    assert "is not the run's" in lines[0]
    for key in ("knife_mount", "wrist_mount"):
        broken = json.loads((SMOKE3 / "setup.json").read_text())
        broken["robot_files"][key]["T_sha256" if key == "knife_mount" else "sha256"] = "0" * 64
        (run / "setup.json").write_text(json.dumps(broken))
        with pytest.raises(SP.SafetyError):
            SP.run_inputs(run)


def test_a_record_is_written_once_and_never_over(tmp_path):
    SP = _posthoc()
    target = tmp_path / "safety_ep_00000.json"
    SP.write_once(target, {"a": 1})
    with pytest.raises(FileExistsError):
        SP.write_once(target, {"a": 2})
    assert json.loads(target.read_text()) == {"a": 1} and list(tmp_path.iterdir()) == [target]


def test_the_watch_measures_each_episode_once_it_closes_and_stops_when_idle(tmp_path, monkeypatch):
    SP = _posthoc()
    run = tmp_path / "run"
    run.mkdir()
    made = []
    monkeypatch.setattr(SP, "run_inputs", lambda d: {})
    monkeypatch.setattr(SP, "record", lambda npz, inputs, seed: {"schema": SP.SCHEMA, "safety_contact": False,
                                                                  "knife_self": {"mm": 1}, "eye": {"mm": 1}, "h_ped": {"mm": 1},
                                                                  "steps_measured": 1, "seconds": 0.0, "seed": seed})
    clock = [0.0]
    monkeypatch.setattr(SP.time, "monotonic", lambda: clock[0])

    def sleep(s):
        clock[0] += 1.0
        k = len(made)
        if k == 0:  # an episode being written: its JSON is not whole yet
            np.savez(run / "ep_00000.npz", x=1)
            (run / "ep_00000.json").write_text('{"robot": "elrobot", "se')
        elif k == 1:  # now whole
            (run / "ep_00000.json").write_text('{"robot": "elrobot", "seed": 0}')
        elif k == 2:  # a Franka episode, and one without arrays
            np.savez(run / "ep_00001.npz", x=1)
            (run / "ep_00001.json").write_text('{"robot": "franka", "seed": 1}')
            (run / "ep_00002.json").write_text('{"robot": "elrobot", "seed": 2}')
        made.append(s)

    monkeypatch.setattr(SP.time, "sleep", sleep)
    assert SP.main([str(run), "--watch", "--poll-s", "0.1", "--idle-exit-s", "3"]) == 0
    assert sorted(p.name for p in run.glob("safety_*.json")) == ["safety_ep_00000.json"]
    assert len(made) < 10, "it stopped after the idle time"


# ---- the verdict and the tools that read it ----

def _episode(folder, seed, robot="elrobot", safety="clean"):
    """A good dice episode (its readings pass every rule) with the safety record ``safety``: clean, contact, none or stale."""
    folder.mkdir(parents=True, exist_ok=True)
    outcome = {"cut_complete": True, "connected_pieces": 2, "second_piece_frac": 0.5, "edge_min_above_board_mm": 6.0,
               "board_moved_mm": 0.0, "held": True, "hand_drift_deg": 0.0, "success": True, "sim_blown": False, "n_cuts": 1,
               "dice_basic": True, "dice_strict": True}
    steps = np.zeros((10, 10), dtype=np.float32)
    steps[:, 5] = 0.5
    state = np.zeros((10, 16), dtype=np.float32)
    state[:, 15] = 1.0
    j = folder / f"ep_{seed:05d}.json"
    np.savez(j.with_suffix(".npz"), steps=steps, state=state, t=np.arange(10) * 0.01, block=np.zeros(7, np.float32))
    info = {"seed": seed, "draw": {}, "outcome": outcome, "order_in_process": seed}
    if robot is not None:
        info["robot"] = robot
    if robot == "elrobot":  # the generator's record, which the tools that read episodes together ask for (policy/draw_gate.py)
        from onearm_generator_harness import OLD_DRAW

        info["draw_range"] = {"range": OLD_DRAW, "source": "base json dice.draw"}
    j.write_text(json.dumps(info))
    if safety != "none":
        sha = hashlib.sha256(j.with_suffix(".npz").read_bytes()).hexdigest()
        hit = safety == "contact"
        doc = {"schema": SV.SCHEMA, "npz_sha256": "0" * 64 if safety == "stale" else sha, "safety_contact": hit,
               "contact": {"knife_self": hit, "eye": False, "h_ped": False}, "knife_self": {"step": 4}, "eye": {"step": 0},
               "h_ped": {"step": 0}}
        SV.record_path(j).write_text(json.dumps(doc))
    return j


STATES = [("elrobot", "clean", SV.CLEAN), ("elrobot", "contact", SV.CONTACT), ("elrobot", "none", SV.NO_VERDICT),
          ("elrobot", "stale", SV.NO_VERDICT), ("franka", "none", SV.NOT_APPLICABLE), (None, "none", SV.NOT_APPLICABLE)]


@pytest.mark.parametrize("robot, safety, state", STATES)
def test_the_verdict(tmp_path, robot, safety, state):
    j = _episode(tmp_path, 0, robot, safety)
    got, reason = SV.verdict(j, json.loads(j.read_text()))
    assert got == state and (reason == "") == (state in (SV.CLEAN, SV.NOT_APPLICABLE))
    assert SV.counts_as_pass(got) == (state in (SV.CLEAN, SV.NOT_APPLICABLE))


def test_a_broken_record_is_no_verdict(tmp_path):
    j = _episode(tmp_path, 0, safety="clean")
    for text in ("{", json.dumps({"schema": "x"}), json.dumps({"schema": SV.SCHEMA, "safety_contact": "no"})):
        SV.record_path(j).write_text(text)
        assert SV.verdict(j, json.loads(j.read_text()))[0] == SV.NO_VERDICT


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"{name}_safety", REPO / "scripts" / "cutting" / "policy" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("robot, safety, state", STATES)
def test_select_demos_and_eval_summary_pass_only_a_clean_or_other_robot_episode(tmp_path, robot, safety, state):
    ok = state in (SV.CLEAN, SV.NOT_APPLICABLE)
    j = _episode(tmp_path / "run", 0, robot, safety)
    ev = _tool("eval_summary")
    s = ev.score(j)
    assert s["basic"] is ok and s["strict"] is ok
    assert (state in s["kinds"]) is (not ok)
    pytest.importorskip("PIL")
    got = _tool("select_demos").judge(j)
    assert got["accepted"] is ok, got["why"]
    if not ok:
        assert got["why"][-1].startswith(state + ": ")


def test_dice_select_picks_nothing_for_the_elrobot_without_an_index_and_reads_a_franka_run_as_before(tmp_path, monkeypatch, capsys):
    """An ElRobot's demonstrations are picked per background by demo_selection.py (tests/test_demo_selection.py: a contact is rejected, no
    record is pending); dice_select no longer keeps every strict episode of them. A Franka run is read as it was."""
    run = tmp_path / "run"
    for seed, safety in enumerate(("clean", "contact", "none", "stale")):
        _episode(run, seed, "elrobot", safety)
    ds = _tool("dice_select")
    monkeypatch.setattr(sys, "argv", ["dice_select.py", "--knife", "v4_handmade", str(tmp_path / "out"), str(run)])
    with pytest.raises(SystemExit, match="--background-index 0-3"):
        ds.main()
    assert not (tmp_path / "out").exists()
    franka = tmp_path / "franka"
    _episode(franka, 0, "franka", "none")
    monkeypatch.setattr(sys, "argv", ["dice_select.py", str(tmp_path / "out2"), str(franka)])
    ds.main()
    out = capsys.readouterr().out
    assert "episodes 1, strict 1, basic 1" in out and "safety" not in out


@pytest.mark.parametrize("robot, safety, want", [("elrobot", "clean", "PASS"), ("elrobot", "contact", "FAIL"),
                                                 ("elrobot", "none", "자료 없음"), ("franka", "none", None)])
def test_the_d3_judge_reads_the_safety_record(tmp_path, robot, safety, want):
    pytest.importorskip("torch")
    sys.path.insert(0, str(REPO / "scripts" / "elrobot" / "twoarm"))
    import d3_smoke_judge as J

    j = _episode(tmp_path, 0, robot, safety)
    rows = J.safety_rows(j, json.loads(j.read_text()))
    assert [r["state"] for r in rows] == ([] if want is None else [want])
    res = J.judge_episode(tmp_path, j, {"args": {}})
    got = {r["code"]: r["state"] for r in res["rows"]}
    assert got.get("2.8") == want


def test_the_dice_evaluation_summary_counts_only_clean_elrobot_episodes_and_skips_the_records(tmp_path, capsys, monkeypatch):
    run = tmp_path / "run"
    for seed, safety in enumerate(("clean", "contact", "none")):
        j = _episode(run, seed, "elrobot", safety)
        info = json.loads(j.read_text())
        info["outcome"]["dice"] = {"planned_cuts": 8, "expected_pieces": 25, "cut_complete": [True] * 8, "n_cuts": 8,
                                   "pieces_over_tenth": 25, "mass_cv": 0.1, "ratio_min": 0.6, "ratio_max": 1.2}
        info["outcome"].update(other_objects_moved_mm={"iter_2": 0.5}, max_force_n=1.5, wall_s=10.0)
        j.write_text(json.dumps(info))
    spec = importlib.util.spec_from_file_location("dice_eval_summary_safety",
                                                  REPO / "scripts" / "cutting" / "dice_eval" / "dice_eval_summary.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["dice_eval_summary.py", "--knife", "v4_handmade", f"x={run}"])
    mod.main()
    out = capsys.readouterr().out
    assert "### x (3 episodes)" in out and "**x**: basic 1/3" in out and "strict 1/3" in out and "phys 1/3" in out
    assert "**x** safety: contact 1, no verdict 1, no contact 1" in out


def test_a_search_for_the_episodes_never_takes_a_safety_record(tmp_path, monkeypatch, capsys):
    """The record's name does not start with ep_: in a folder with records, ep_*.json finds the episodes alone, for the tools here
    and for the ones outside the repository."""
    run = tmp_path / "run"
    for seed in range(2):
        _episode(run, seed, "elrobot", "clean")
    assert SV.record_path(run / "ep_00001.json") == run / "safety_ep_00001.json"
    assert len(list(run.glob("safety_ep_*.json"))) == 2, "the premise: the records are there"
    assert sorted(p.name for p in run.glob("ep_*.json")) == ["ep_00000.json", "ep_00001.json"]
    assert _tool("eval_summary").run_row(run)["n"] == 2
    pytest.importorskip("PIL")
    monkeypatch.setattr(sys, "argv", ["select_demos.py", "--runs", str(run), "--out", str(tmp_path / "out2"), "--knife", "v4_handmade"])
    _tool("select_demos").main()
    assert "episodes 2, accepted 2" in capsys.readouterr().out
