# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's draw ranges come from its base file (dice.draw, elrobot_draw.py), and the tools that read episodes together refuse
what did not (policy/draw_gate.py). CPU only: the runner's tests run main() up to og.Environment (onearm_generator_harness)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
CUTTING = REPO / "scripts" / "cutting"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(CUTTING), str(CUTTING / "policy"), str(CUTTING / "bg_placement")]

import draw_gate as DG  # noqa: E402
import elrobot_draw as DR  # noqa: E402
import elrobot_onearm as E  # noqa: E402
import trial_bases  # noqa: E402
from onearm_generator_harness import run_to_environment  # noqa: E402
from test_onearm_elrobot_generator import (CANDIDATE_POS, CANDIDATE_YAW, GEN, LIFT, PHOTO, SCENE, _argv,  # noqa: E402
                                           _home0_probe)

OLD = {"shift_m": 0.02, "yaw_deg": 20.0, "start_jitter_m": 0.02, "tilt_deg": [20.0, 40.0], "descend_m_s": [0.05, 0.10]}
PLAN = {"shift_m": 0.01, "yaw_deg": 15.0, "start_jitter_m": 0.02, "tilt_deg": [20.0, 40.0], "descend_m_s": [0.05, 0.10]}
#: every one of the five differs from the generator's default, so a range not read from the base file shows
ALL_DIFFER = {"shift_m": 0.011, "yaw_deg": 14.0, "start_jitter_m": 0.013, "tilt_deg": [25.0, 35.0], "descend_m_s": [0.06, 0.09]}


def _content(draw="absent", **more):
    doc = {"pos_m": [0.2, 0.0, 0.1], "yaw_rad": 0.3, "q_home0": [0.1] * 7, "lift_m": 0.05, **more}
    if draw != "absent":
        doc["dice"] = {"draw": draw}
    return doc


def _write(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------ the base file's key


def test_the_base_file_gives_its_five_ranges_and_none_without_the_key(tmp_path):
    assert E.load_base(_write(tmp_path / "a.json", _content()))["draw"] is None
    whole = _content({**PLAN, "yaw_deg": 15, "shift_m": 0})
    got = E.load_base(_write(tmp_path / "b.json", whole))["draw"]
    assert got == {**PLAN, "shift_m": 0.0} and isinstance(got["yaw_deg"], float)


@pytest.mark.parametrize("change, words", [
    (None, "must be an object"), ([1, 2], "must be an object"),
    ({k: v for k, v in PLAN.items() if k != "tilt_deg"}, "missing: tilt_deg"), ({**PLAN, "extra": 1}, "not known: extra"),
    ({**PLAN, "shift_m": -0.01}, "dice.draw.shift_m must be a finite number >= 0, not -0.01"),
    ({**PLAN, "yaw_deg": float("nan")}, "dice.draw.yaw_deg"), ({**PLAN, "start_jitter_m": float("inf")}, "start_jitter_m"),
    ({**PLAN, "shift_m": "0.01"}, "dice.draw.shift_m must be a finite number >= 0, not '0.01'"),
    ({**PLAN, "yaw_deg": True}, "dice.draw.yaw_deg must be a finite number >= 0, not True"),
    ({**PLAN, "shift_m": None}, "dice.draw.shift_m must be a finite number >= 0, not None"),
    ({**PLAN, "tilt_deg": [40.0, 20.0]}, "dice.draw.tilt_deg must be two finite numbers"),
    ({**PLAN, "tilt_deg": [20.0]}, "dice.draw.tilt_deg"), ({**PLAN, "tilt_deg": 30.0}, "dice.draw.tilt_deg"),
    ({**PLAN, "tilt_deg": [20.0, float("nan")]}, "dice.draw.tilt_deg"), ({**PLAN, "tilt_deg": [False, True]}, "tilt_deg"),
    ({**PLAN, "descend_m_s": [0.0, 0.1]}, "dice.draw.descend_m_s must have lo > 0"),
    ({**PLAN, "descend_m_s": ["0.05", "0.1"]}, "dice.draw.descend_m_s"),
])
def test_a_bad_range_is_refused_with_its_key_and_value(tmp_path, change, words):
    with pytest.raises(E.BaseError) as err:
        E.load_base(_write(tmp_path / "base.json", _content(change)))
    assert words in str(err.value) and "base.json" in str(err.value)


# ------------------------------------------------------------ bind


def _parsed(rng):
    return {arg: rng[key] for key, arg, _ in DR.FIELDS}


NOTHING = {arg: None for arg in DR.ARGS}


def test_without_a_command_line_value_the_base_files_ranges_are_used_and_recorded():
    values, record = DR.bind(ALL_DIFFER, "0" * 64, "base.json", NOTHING, _parsed(OLD))
    assert values == _parsed(ALL_DIFFER) and record == {"range": ALL_DIFFER, "source": "base json dice.draw"}


def test_the_same_values_on_the_command_line_pass():
    values, record = DR.bind(ALL_DIFFER, "0" * 64, "base.json", _parsed(ALL_DIFFER), _parsed(ALL_DIFFER))
    assert values == _parsed(ALL_DIFFER) and record["source"] == DR.SOURCE_BASE


@pytest.mark.parametrize("key, arg, option", DR.FIELDS)
def test_a_different_command_line_value_is_refused_with_both_values(key, arg, option):
    given = {**NOTHING, arg: OLD[key]}
    with pytest.raises(DR.DrawError) as err:
        DR.bind(ALL_DIFFER, "0" * 64, "/x/base.json", given, _parsed(OLD))
    message = str(err.value)
    assert f"{option} {OLD[key]} differs from the base file's dice.draw.{key} {ALL_DIFFER[key]}" in message
    assert "/x/base.json" in message


def test_a_value_near_the_base_files_is_still_refused():
    with pytest.raises(DR.DrawError, match="--shift"):
        DR.bind(PLAN, "0" * 64, "base.json", {**NOTHING, "shift": 0.0100000001}, _parsed(PLAN))


def test_a_base_without_the_key_is_refused_unless_it_is_a_trial_base():
    with pytest.raises(DR.DrawError) as err:
        DR.bind(None, "0123456789abcdef" * 4, "/x/final.json", _parsed(PLAN), _parsed(PLAN))
    message = str(err.value)
    assert "/x/final.json" in message and "sha256 0123456789ab…" in message and "not a TRIAL base" in message
    (trial,) = trial_bases.TRIAL_BASE_SHA256
    values, record = DR.bind(None, trial, "v9b3.json", {**NOTHING, "shift": 0.01}, _parsed({**OLD, "shift_m": 0.01}))
    assert values == _parsed({**OLD, "shift_m": 0.01})
    assert record == {"range": {**OLD, "shift_m": 0.01}, "source": "CLI (TRIAL 받침, 키 없음)"}


def test_one_list_of_trial_bases_for_the_placement_writer_and_the_draw():
    import write_placement as W

    assert W.TRIAL_BASE_SHA256 is trial_bases.TRIAL_BASE_SHA256 and DR.TRIAL_BASE_SHA256 is trial_bases.TRIAL_BASE_SHA256
    assert "a06ee70a66a8538535742471e716ceadb497fb5977982cb1f9400a96833fb14d" in trial_bases.TRIAL_BASE_SHA256


# ------------------------------------------------------------ the runner, up to og.Environment


@pytest.fixture(scope="module")
def candidate(tmp_path_factory):
    """Research 3's candidate base content, with q_home0 = the inverse kinematics answer for the generator's own home0."""
    pytest.importorskip("torch")  # the runner's stubbed run reads the solver module (warp) and the stub environment (torch)
    pytest.importorskip("warp")
    if not SCENE.is_dir() or not PHOTO.is_file():
        pytest.skip("the scene and photo of the source run are not on this machine")
    tmp = tmp_path_factory.mktemp("draw")
    with pytest.MonkeyPatch.context() as mp:
        home0 = _home0_probe(tmp, mp)
    out = E.plan_joints(home0[None], CANDIDATE_POS, CANDIDATE_YAW, [0.0] * 7)
    return {"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW, "q_home0": out["q"][0].tolist(), "lift_m": LIFT}


def _run(tmp_path, content, *extra, name="gen_draw", mode="expert", trial=False, monkeypatch=None, robot=True):
    base = _write(tmp_path / "base.json", content)
    if trial:
        monkeypatch.setattr(DR, "TRIAL_BASE_SHA256", (_sha(base),))
    robot_args = ("--robot", "elrobot", "--robot-base-json", str(base)) if robot else ()
    argv = _argv(tmp_path / "out", *robot_args, *extra)
    argv[argv.index("--mode") + 1] = mode
    argv[argv.index("--seeds") + 2] = "5"
    return run_to_environment(GEN, argv, name=name)


def _with(candidate, draw):
    return {**candidate, "dice": {"draw": draw, "first_deg": 0, "second_deg": -90}}


@pytest.mark.parametrize("mode", ["expert", "dice"])
def test_the_run_draws_from_the_base_files_ranges(tmp_path, candidate, monkeypatch, mode):
    """The same seeds: with the plan's ranges against the old ones, the shift is halved, the turn is 3/4, the other three are the same."""
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    old = _run(tmp_path / "old", candidate, mode=mode, trial=True, monkeypatch=monkeypatch)["draw"]
    new = _run(tmp_path / "new", _with(candidate, PLAN), mode=mode)["draw"]
    assert len(new) == 5
    for seed in new:
        assert new[seed]["shift_m"] == [0.5 * v for v in old[seed]["shift_m"]]
        assert new[seed]["yaw_deg"] == pytest.approx(0.75 * old[seed]["yaw_deg"], rel=1e-12)
        for key in ("start_m", "tilt_deg", "descend_m_s"):
            assert new[seed][key] == old[seed][key], key


def test_every_one_of_the_five_ranges_is_the_base_files(tmp_path, candidate):
    run = _run(tmp_path, _with(candidate, ALL_DIFFER))
    gen, args = run["generator_module"], run["args"]
    assert {key: getattr(args, arg) for key, arg, _ in DR.FIELDS} == ALL_DIFFER
    wanted = SimpleNamespace(nominal=False, **_parsed(ALL_DIFFER))
    assert run["draw"] == {seed: gen.draw(seed, wanted) for seed in run["draw"]}
    assert {key: run["setup_args"][arg] for key, arg, _ in DR.FIELDS} == ALL_DIFFER


def test_the_run_takes_the_base_files_values_when_they_are_repeated(tmp_path, candidate):
    run = _run(tmp_path, _with(candidate, ALL_DIFFER), "--shift", "0.011", "--yaw-deg", "14", "--start-jitter", "0.013",
               "--tilt-deg", "25", "35", "--descend", "0.06", "0.09")
    assert {key: getattr(run["args"], arg) for key, arg, _ in DR.FIELDS} == ALL_DIFFER


@pytest.mark.parametrize("extra, words", [
    (("--shift", "0.02"), "--shift 0.02 differs from the base file's dice.draw.shift_m 0.01"),
    (("--tilt-deg", "20", "41"), "--tilt-deg [20.0, 41.0] differs from the base file's dice.draw.tilt_deg [20.0, 40.0]"),
    (("--yaw-d", "20"), "--yaw-deg 20.0 differs"),  # argparse's shortened spelling is the same option
    (("--shift=0.02",), "--shift 0.02 differs"),
])
def test_the_run_refuses_another_value_on_the_command_line(tmp_path, candidate, capsys, extra, words):
    with pytest.raises(SystemExit):
        _run(tmp_path, _with(candidate, PLAN), *extra)
    err = capsys.readouterr().err
    assert words in err and str(tmp_path / "base.json") in err


@pytest.mark.parametrize("mode, extra", [("expert", ()), ("dice", ()), ("expert", ("--nominal",)),
                                         ("expert", ("--shift", "0.01", "--yaw-deg", "15"))])
def test_the_run_refuses_a_final_base_without_the_key(tmp_path, candidate, capsys, mode, extra):
    with pytest.raises(SystemExit):
        _run(tmp_path, candidate, *extra, mode=mode)
    err = capsys.readouterr().err
    assert "has no dice.draw and is not a TRIAL base" in err and _sha(tmp_path / "base.json")[:12] in err


def test_a_trial_base_without_the_key_runs_on_the_command_line(tmp_path, candidate, monkeypatch):
    run = _run(tmp_path, candidate, "--shift", "0.01", "--yaw-deg", "15", trial=True, monkeypatch=monkeypatch)
    assert {key: getattr(run["args"], arg) for key, arg, _ in DR.FIELDS} == PLAN


def test_nominal_draws_nothing_from_the_ranges_and_still_checks_them(tmp_path, candidate, capsys):
    (tmp_path / "ok").mkdir()
    run = _run(tmp_path / "ok", _with(candidate, ALL_DIFFER), "--nominal")
    fixed = {"shift_m": [0.0, 0.0], "yaw_deg": 0.0, "start_m": [0.0, 0.0, 0.0], "tilt_deg": 30.0, "descend_m_s": 0.08}
    assert all(d == fixed for d in run["draw"].values())
    assert run["args"].shift == 0.011, "the premise: the ranges are bound under --nominal too"
    with pytest.raises(SystemExit):
        _run(tmp_path, _with(candidate, ALL_DIFFER), "--nominal", "--shift", "0.02")
    assert "--shift 0.02 differs" in capsys.readouterr().err


def test_a_franka_run_keeps_the_generators_defaults(tmp_path, candidate):
    run = _run(tmp_path, candidate, robot=False)
    assert {key: getattr(run["args"], arg) for key, arg, _ in DR.FIELDS} == OLD


# ------------------------------------------------------------ the second door: the four tools


def _record(rng=PLAN, source=DR.SOURCE_BASE):
    return {"range": rng, "source": source}


def _episodes(folder, *records, robot="elrobot"):
    """A run folder with one complete episode per record (None: the episode has no draw_range)."""
    from test_elrobot_safety import _episode

    for seed, record in enumerate(records):
        j = _episode(folder, seed, robot, "clean" if robot == "elrobot" else "none")
        info = json.loads(j.read_text())
        info.pop("draw_range", None)
        if record is not None:
            info["draw_range"] = record
        info["outcome"]["dice"] = {"planned_cuts": 8, "expected_pieces": 25, "cut_complete": [True] * 8, "n_cuts": 8,
                                   "pieces_over_tenth": 25, "mass_cv": 0.1, "ratio_min": 0.6, "ratio_max": 1.2}
        info["outcome"].update(other_objects_moved_mm={"iter_2": 0.5}, max_force_n=1.5, wall_s=10.0)
        j.write_text(json.dumps(info))
    return folder


TOOLS = ("select_demos", "eval_summary", "dice_select", "dice_eval_summary")


def _tool(name):
    folder = CUTTING / ("dice_eval" if name == "dice_eval_summary" else "policy")
    spec = importlib.util.spec_from_file_location(f"{name}_draw", folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call(name, runs, out, monkeypatch, trial=False):
    """One call of the tool on the run folders; what it writes goes under ``out``."""
    flag = (["--trial"] if trial else []) + ["--knife", "v4_handmade"]
    if name == "select_demos":
        pytest.importorskip("PIL")
        argv = ["--runs", *map(str, runs), "--out", str(out), *flag]
    elif name == "dice_select":
        import demo_selection  # the ElRobot's picking starts after the second door: here it only says it was reached

        monkeypatch.setattr(demo_selection, "run", lambda out, runs, b, trial=False, board_gap=None, when=None, knife=None, quota=None: print("picked"))
        argv = [*flag, "--background-index", "0", str(out), *map(str, runs)]
    else:  # the summaries: one label per run folder, all of one call
        argv = [*flag, *(f"r{k}={d}" for k, d in enumerate(runs))]
        monkeypatch.setenv("EVAL_SUMMARY_OUT", str(out / "eval_summary.json"))
    mod = _tool(name)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *argv])
    mod.main()


def _refused(name, runs, out, monkeypatch, capsys, words, trial=False):
    with pytest.raises(SystemExit) as err:
        _call(name, runs, out, monkeypatch, trial)
    assert str(err.value).startswith("refused: ") and words in str(err.value), err.value
    assert capsys.readouterr().out == "" and not out.exists(), "nothing printed or written"


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_reads_one_record_of_the_base_file(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", _record(), _record()), _episodes(tmp_path / "b", _record())]
    _call(name, runs, tmp_path / "out", monkeypatch)
    assert capsys.readouterr().out


@pytest.mark.parametrize("name", TOOLS)
@pytest.mark.parametrize("trial", [False, True])
def test_a_tool_refuses_two_different_records_across_its_runs(tmp_path, monkeypatch, capsys, name, trial):
    runs = [_episodes(tmp_path / "a", _record()), _episodes(tmp_path / "b", _record({**PLAN, "yaw_deg": 20.0}))]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "different draw_range", trial=trial)


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_reads_a_trial_record_only_with_the_flag(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", _record(source=DR.SOURCE_TRIAL))]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "only with --trial")
    _call(name, runs, tmp_path / "out", monkeypatch, trial=True)
    assert capsys.readouterr().out


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_refuses_a_trial_record_beside_a_base_record_even_with_the_flag(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", _record(), _record(source=DR.SOURCE_TRIAL))]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "different draw_range", trial=True)


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_refuses_an_elrobot_episode_without_a_record(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "a", _record(), None)]
    _refused(name, runs, tmp_path / "out", monkeypatch, capsys, "범위 기록 없음", trial=True)


@pytest.mark.parametrize("name", TOOLS)
def test_a_tool_leaves_other_robots_out_of_the_comparison(tmp_path, monkeypatch, capsys, name):
    runs = [_episodes(tmp_path / "f", None, robot="franka"), _episodes(tmp_path / "e", _record(), _record()),
            _episodes(tmp_path / "old", None, robot=None)]
    if name == "dice_select":  # the ElRobot's picking takes no other robot's episodes at all: the index is the ElRobot's
        with pytest.raises(SystemExit, match="other robots' episodes"):
            _call(name, runs, tmp_path / "out", monkeypatch)
        return
    _call(name, runs, tmp_path / "out", monkeypatch)
    assert capsys.readouterr().out


@pytest.mark.parametrize("record", [{"range": PLAN}, {**_record(), "more": 1}, _record(source="CLI"), "base",
                                    _record({k: v for k, v in PLAN.items() if k != "yaw_deg"})])
def test_a_record_that_is_not_the_generators_is_refused_even_with_the_flag(record):
    with pytest.raises(DG.DrawGateError):
        DG.check_bundle([("ep_00000.json", {"robot": "elrobot", "draw_range": record})], trial=True)


# ------------------------------------------------------------ the record of a whole dice episode (the stub environment)

def _stub_episode(tmp_path, base, *extra):
    """The stub dice episode (test_elrobot_dice_stub_episode) on the given base file; returns the harness's capture."""
    pytest.importorskip("torch")
    pytest.importorskip("warp")
    import elrobot_self_eye
    import elrobot_zcap_control as Z
    import onearm_stub_env as SE
    import test_elrobot_dice_stub_episode as STUB

    if not (Z.available() and STUB.CAM.is_file()):
        pytest.skip("the v8a files, the boardfit scene or the camera are not here")
    argv = Z.argv(tmp_path / "out", seeds=(0, 1), base_json=base) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist", *extra]
    with pytest.MonkeyPatch.context() as mp:
        STUB.tracker_calls.__wrapped__(mp)
        mp.setattr(elrobot_self_eye, "under_bar", lambda measured: None)  # the v8a base's turn passes through base_link: not this test's
        return SE.run_to_episode(argv, name="gen_draw_record")


def _v8a_without_draw(tmp_path, **draw):
    import elrobot_zcap_control as Z

    doc = json.loads(Z.drawn_base_json().read_text())
    if draw:
        doc["dice"]["draw"] = draw["draw"]
    else:
        del doc["dice"]["draw"]
    return _write(tmp_path / "v8a_base.json", doc)


def test_the_episode_and_setup_name_the_base_files_ranges(tmp_path):
    cap = _stub_episode(tmp_path, _v8a_without_draw(tmp_path, draw=ALL_DIFFER))
    want = {"range": ALL_DIFFER, "source": "base json dice.draw"}
    assert cap["setup"]["dice_draw"] == want and cap["episode"]["draw_range"] == want
    assert {key: cap["setup"]["args"][arg] for key, arg, _ in DR.FIELDS} == ALL_DIFFER


def test_the_episode_of_a_trial_base_names_the_command_line_as_the_source(tmp_path, monkeypatch):
    base = _v8a_without_draw(tmp_path)
    monkeypatch.setattr(DR, "TRIAL_BASE_SHA256", (_sha(base),))
    cap = _stub_episode(tmp_path, base, "--shift", "0.01", "--yaw-deg", "15")
    want = {"range": {**OLD, "shift_m": 0.01, "yaw_deg": 15.0}, "source": "CLI (TRIAL 받침, 키 없음)"}
    assert cap["setup"]["dice_draw"] == want and cap["episode"]["draw_range"] == want
