# SPDX-License-Identifier: Apache-2.0
"""The dicing evaluation tools (scripts/cutting/dice_eval/).

- The summary reproduces the recorded 4+4 numbers (research3's summary tables, at the precision those tables print) on the
  existing research-3 episodes; it skips when those folders are not on this machine.
- The summary reads the cut and piece counts from each episode's outcome.dice record, and refuses a run whose episodes
  disagree on them or lack them. Nothing is defaulted to 8 or 25.
- The run script takes every number of a run as an option: --dry-run prints its two commands without starting anything,
  and a missing option is refused. It uses the repository's policy server and runner, not research-3's paths.
- research-3's originals are not changed (their md5s are recorded here).
"""

import hashlib, os
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "scripts" / "cutting" / "dice_eval"
RESEARCH3 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy'))
DICE = RESEARCH3 / "dice"
SUMMARY_ORIGINAL_MD5 = "de23baefe02f5c0b1d033aa321d6f7bb"  # research3/scripts/dice_eval_summary.py
RUN_ORIGINAL_MD5 = "cb9b49d49bf4342b3062abad80ff77ee"  # research3/scripts/dice_eval.sh

# (run folder) -> the recorded row. Values as printed in summary_all.md and report_dice_ko.md.
RECORDED = {
    "plan_4x4_dx4": {"cv": 0.1639, "ratio": ("0.60", "1.18"), "others": 1.4, "force": 1.95, "wall": 149, "sim_s": 28.52},
    "m_4x4_dx3": {"cv": 0.1191, "ratio": ("0.71", "1.20"), "others": 1.2, "force": 1.48, "wall": 756, "sim_s": 28.51},
    "m_4x4_dx2.5": {"cv": 0.169, "ratio": ("0.59", "1.22"), "others": 1.3, "force": 1.33, "wall": 2038, "sim_s": 28.54},
}
RECORDED_SEEDS = {  # r_4x4_dx4_s1: seed 1, 2, 3
    "cv": [0.1633, 0.1641, 0.1658],
    "ratio": [("0.61", "1.18"), ("0.60", "1.18"), ("0.60", "1.18")],
    "others": [1.3, 0.7, 0.8],
    "force": [1.88, 1.92, 1.85],
    "wall": [1474, 544, 152],
    "sim_s": [28.67, 28.64, 28.64],
}


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _load_summary():
    spec = importlib.util.spec_from_file_location("dice_eval_summary", HERE / "dice_eval_summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _episodes(folder):
    return sorted(p for p in Path(folder).glob("ep_*.json") if not p.name.endswith("_track.json"))


def _check(row, raw_sim_s, rec):
    assert round(row["cv"], 4) == rec["cv"]
    assert (f"{row['ratio_min']:.2f}", f"{row['ratio_max']:.2f}") == rec["ratio"]
    assert round(max(row["others"] or 0.0, 0.0), 1) == rec["others"]
    assert round(row["force"], 2) == rec["force"]
    assert round(row["wall"]) == rec["wall"]
    assert round(raw_sim_s, 2) == rec["sim_s"]


def _synthetic_episode(folder, seed, planned=8, expected=25, drop=()):
    """A minimal episode record with the fields the summary reads (no research-3 files needed)."""
    dice = {"planned_cuts": planned, "expected_pieces": expected, "cut_complete": [True] * planned, "n_cuts": planned,
            "pieces_over_tenth": expected, "mass_cv": 0.1, "ratio_min": 0.6, "ratio_max": 1.2, "all_cuts_complete": True}
    for key in drop:
        dice.pop(key)
    outcome = {"dice": dice, "board_moved_mm": 0.0, "other_objects_moved_mm": {"iter_2": 0.5}, "max_force_n": 1.5, "wall_s": 100.0,
               "dice_basic": True, "dice_strict": True, "held": True, "sim_blown": False}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"ep_{seed:05d}.json").write_text(json.dumps({"seed": seed, "outcome": outcome}))


@pytest.mark.skipif(not (DICE / "plan_4x4_dx4").exists(), reason="research3's 4+4 result folders are not on this machine")
def test_the_summary_reproduces_the_recorded_4x4_numbers():
    summary = _load_summary()
    for folder, rec in RECORDED.items():
        (ep,) = _episodes(DICE / folder)
        row = summary.row(ep)
        raw = json.loads(ep.read_text())["outcome"]["sim_time_s"]
        _check(row, raw, rec)
        assert row["cuts"] == "8/8" and row["pieces"] == 25 and row["planned"] == 8 and row["expected"] == 25
        assert row["basic"] and row["strict"]
    seeds = _episodes(DICE / "r_4x4_dx4_s1")
    assert len(seeds) == 3
    for i, ep in enumerate(seeds):
        row = summary.row(ep)
        raw = json.loads(ep.read_text())["outcome"]["sim_time_s"]
        _check(row, raw, {k: RECORDED_SEEDS[k][i] for k in RECORDED_SEEDS})
        assert row["cuts"] == "8/8" and row["pieces"] == 25 and row["basic"] and row["strict"]


@pytest.mark.skipif(not (DICE / "plan_4x4_dx4").exists(), reason="research3's 4+4 result folders are not on this machine")
def test_the_command_line_prints_the_aggregate_for_the_4x4_run():
    out = subprocess.run([sys.executable, str(HERE / "dice_eval_summary.py"), f"4+4 dx4={DICE / 'plan_4x4_dx4'}"],
                         check=True, capture_output=True, text=True).stdout
    assert "### 4+4 dx4 (1 episodes)" in out and "(of 25)" in out
    assert "**4+4 dx4**: basic 1/1" in out and "of 8 (min 8" in out
    assert "strict 1/1" in out and "simulator blown up in 0 episode(s)" in out


def test_the_summary_takes_the_counts_from_the_episodes_and_prints_them(tmp_path):
    summary = _load_summary()
    _synthetic_episode(tmp_path / "run3x3", 0, planned=6, expected=16)
    _synthetic_episode(tmp_path / "run3x3", 1, planned=6, expected=16)
    out = subprocess.run([sys.executable, str(HERE / "dice_eval_summary.py"), f"3+3={tmp_path / 'run3x3'}"],
                         check=True, capture_output=True, text=True).stdout
    assert "(of 16)" in out and "of 6 (min 6" in out
    assert summary.row(tmp_path / "run3x3" / "ep_00000.json")["planned"] == 6


def test_a_run_whose_episodes_disagree_on_the_counts_is_refused(tmp_path):
    _synthetic_episode(tmp_path / "mixed", 0, planned=8, expected=25)
    _synthetic_episode(tmp_path / "mixed", 1, planned=6, expected=16)
    res = subprocess.run([sys.executable, str(HERE / "dice_eval_summary.py"), f"mixed={tmp_path / 'mixed'}"],
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert "disagree" in res.stderr and "not mixed" in res.stderr


def test_an_episode_without_the_counts_is_refused_not_defaulted(tmp_path):
    _synthetic_episode(tmp_path / "bare", 0, drop=("planned_cuts",))
    res = subprocess.run([sys.executable, str(HERE / "dice_eval_summary.py"), f"bare={tmp_path / 'bare'}"],
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert "has no planned_cuts" in res.stderr


def test_the_run_script_dry_run_prints_both_commands_with_the_options_given(tmp_path):
    script = HERE / "dice_eval.sh"
    args = ["--scene", str(tmp_path / "scene"), "--photo", str(tmp_path / "photo.png"), "--out-root", str(tmp_path / "out"),
            "--omnigibson-data", str(tmp_path / "data"), "--ckpt", str(tmp_path / "ckpt"), "--variant", "A",
            "--name", "t", "--first", "1", "--count", "2", "--port", "6999", "--k1", "3", "--k2", "3",
            "--episode-s", "12", "--dx", "0.003", "--robot-standoff", "0.6", "--food-thickness-mm", "23",
            "--food-thickness-source", "src", "--food-density", "1100", "--food-density-source", "dsrc",
            "--food-mass-source", "msrc", "--server-python", "/usr/bin/python3", "--python", "/usr/bin/python3",
            "--dry-run", "--", "--food-shape", "box"]
    out = subprocess.run(["bash", str(script), *args], check=True, capture_output=True, text=True).stdout
    assert "scripts/cutting/policy/policy_server.py" in out
    assert "scripts/cutting/tofu_policy_episodes.py" in out
    assert "--dice 3 3" in out and "--episode-s 12" in out and "--dx 0.003" in out
    assert "--scene " + str(tmp_path / "scene") in out and "--food-shape box" in out
    assert not (tmp_path / "out").exists()  # nothing was started or written


def test_the_run_script_refuses_a_missing_option():
    res = subprocess.run(["bash", str(HERE / "dice_eval.sh"), "--variant", "A", "--dry-run"], capture_output=True, text=True)
    assert res.returncode == 2
    assert "missing:" in res.stderr and "EPS" in res.stderr and "K1" in res.stderr


def test_the_run_script_has_no_research3_path_in_its_code():
    text = (HERE / "dice_eval.sh").read_text()
    assert "research3" not in text
    subprocess.run(["bash", "-n", str(HERE / "dice_eval.sh")], check=True)


@pytest.mark.skipif(not (RESEARCH3 / "scripts" / "dice_eval_summary.py").exists(), reason="research3's originals are not on this machine")
def test_research3_originals_are_unchanged():
    assert _md5(RESEARCH3 / "scripts" / "dice_eval_summary.py") == SUMMARY_ORIGINAL_MD5
    assert _md5(RESEARCH3 / "scripts" / "dice_eval.sh") == RUN_ORIGINAL_MD5


@pytest.mark.parametrize("how", ["dropped", "null"])
def test_an_episode_without_the_expected_pieces_is_refused_not_defaulted(tmp_path, how):
    """The count test above drops planned_cuts only; the expected pieces are refused the same way, never taken as a 4+4 run's 25."""
    _synthetic_episode(tmp_path / "bare", 0, drop=("expected_pieces",))
    if how == "null":
        path = tmp_path / "bare" / "ep_00000.json"
        record = json.loads(path.read_text())
        record["outcome"]["dice"]["expected_pieces"] = None
        path.write_text(json.dumps(record))
    res = subprocess.run([sys.executable, str(HERE / "dice_eval_summary.py"), f"bare={tmp_path / 'bare'}"],
                         capture_output=True, text=True)
    assert res.returncode != 0
    assert "has no expected_pieces" in res.stderr and res.stdout == ""
    with pytest.raises(SystemExit, match="has no expected_pieces"):
        _load_summary().row(tmp_path / "bare" / "ep_00000.json")


@pytest.mark.parametrize("k, n, low, high", [
    (10, 20, 0.2993, 0.7007),  # the 95 % Wilson score interval, z 1.96: textbook values
    (0, 10, 0.0000, 0.2775),
    (10, 10, 0.7225, 1.0000),
])
def test_the_wilson_interval_has_its_textbook_values(k, n, low, high):
    got = _load_summary().wilson(k, n)
    assert got == (pytest.approx(low, abs=5e-5), pytest.approx(high, abs=5e-5))
