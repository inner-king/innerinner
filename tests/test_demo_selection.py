# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot's demonstrations picked as the evaluation rule says (policy/demo_selection.py, EVAL_RULE r10 section 3), on the CPU.

The state machine (order, quota, holdout, pending, missing, provisional, final_short) is tested on judged rows made up for the purpose; the
judging of one episode on made-up episodes with npz files, safety records and camera frames; one whole pick end to end; and the converter's
door (dice_to_lerobot's check of its list against the selection)."""

import hashlib, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "cutting" / "policy")]

import demo_selection as DS  # noqa: E402
import safety_verdict as SV  # noqa: E402

OLD_DRAW = {"shift_m": 0.02, "yaw_deg": 20.0, "start_jitter_m": 0.02, "tilt_deg": [20.0, 40.0], "descend_m_s": [0.05, 0.10]}
DRAW_RANGE = {"range": OLD_DRAW, "source": "base json dice.draw"}


# ------------------------------------------------------------ made-up runs

def make_run(folder, background="kitchen_mesh", gate="stop"):
    folder.mkdir(parents=True, exist_ok=True)
    setup = {"args": {"robot": "elrobot", "mode": "dice", "background": background, "max_hand_drift_deg": 5.0, "max_board_move_mm": 2.0},
             "self_eye": {"gate": gate}}
    (folder / "setup.json").write_text(json.dumps(setup))
    return folder


def _frames(kind, n=4):
    rng = np.random.default_rng(0)
    if kind == "good":
        return rng.integers(40, 200, (n, 16, 16, 3), dtype=np.uint8)
    return np.zeros((n, 16, 16, 3), dtype=np.uint8)  # black


def add_episode(folder, seed, *, basic=True, held=True, sim_blown=False, safety="clean", top="good", wrist="good", n_cuts=6,
                n_ticks=20, tick=0.1, recorded_basic=None, self_eye_ok=True, refused=None, draw_range=DRAW_RANGE, strict=False):
    """One made-up ElRobot dice episode: ep_<seed>.json and .npz, and its safety record (clean, contact, none or stale)."""
    folder.mkdir(parents=True, exist_ok=True)
    complete = basic and n_cuts == 6
    dice = {"all_cuts_complete": complete, "pieces_over_tenth": 25 if basic else 10, "expected_pieces": 25, "planned_cuts": 6,
            "n_cuts": n_cuts, "ratio_min": 0.8, "ratio_max": 1.2, "crumbs_mass_frac": 0.0, "escaped_frac": 0.0}
    recorded = (basic and complete) if recorded_basic is None else recorded_basic
    outcome = {"held": held, "sim_blown": sim_blown, "hand_drift_deg": 0.0, "board_moved_mm": 0.0, "dice_basic": recorded,
               "dice_strict": strict, "dice": dice, "rule_self_eye": {"ok": self_eye_ok}, "success": False}
    if refused is not None:
        outcome["refused"] = refused
    info = {"seed": seed, "mode": "dice", "robot": "elrobot", "draw": {}, "outcome": outcome, "order_in_process": 0,
            "dice_board_gap_mm": 1.0}
    if draw_range is not None:
        info["draw_range"] = draw_range
    j = folder / f"ep_{seed:05d}.json"
    arrays = {"t": np.arange(n_ticks) * tick}
    if top is not None:
        arrays["images_top"] = _frames(top)
    if wrist is not None:
        arrays["images_wrist"] = _frames(wrist)
    np.savez(j.with_suffix(".npz"), **arrays)
    j.write_text(json.dumps(info))
    if safety != "none":
        sha = hashlib.sha256(j.with_suffix(".npz").read_bytes()).hexdigest()
        hit = safety == "contact"
        SV.record_path(j).write_text(json.dumps({"schema": SV.SCHEMA, "npz_sha256": "0" * 64 if safety == "stale" else sha,
                                                 "safety_contact": hit, "contact": {"knife_self": hit, "eye": False, "h_ped": False},
                                                 "knife_self": {"step": 4}, "eye": {"step": 0}, "h_ped": {"step": 0}}))
    return j


def skipped(folder, seed):
    (folder / f"skipped_{seed:05d}.json").write_text(json.dumps({"seed": seed, "reason": "plan_clear false", "draw": {}}))


def _judge(path):
    return DS.judge({"kind": "episode", "path": path, "info": json.loads(path.read_text()),
                     "setup": json.loads((path.parent / "setup.json").read_text())})


@pytest.fixture(autouse=True)
def _needs_torch():
    pytest.importorskip("torch")  # d3_smoke_judge, whose item 2.1 and item 3 the picking shares, imports the generator


# ------------------------------------------------------------ one episode

def test_a_good_episode_is_accepted(tmp_path):
    run = make_run(tmp_path / "run")
    row = _judge(add_episode(run, 0))
    assert row["state"] == "accepted" and row["reason"] is None and row["safety"] == SV.CLEAN
    assert row["n_cuts"] == 6 and row["over_cuts"] == 0 and len(row["npz_sha256"]) == 64


def test_basic_is_the_criterion_and_strict_is_not(tmp_path):
    """basic True and strict False is accepted (dice_select kept only strict)."""
    run = make_run(tmp_path / "run")
    assert _judge(add_episode(run, 0, basic=True, strict=False))["state"] == "accepted"
    row = _judge(add_episode(run, 1, basic=False))
    assert row["state"] == "rejected" and row["reason"] == "basic"


def test_a_record_that_disagrees_with_the_recomputed_basic_stops_the_tool(tmp_path):
    run = make_run(tmp_path / "run")
    j = add_episode(run, 7, basic=True, recorded_basic=False)  # the record says False, the dice block says basic
    with pytest.raises(SystemExit) as err:
        _judge(j)
    text = str(err.value)
    assert text.startswith("refused: ") and "seed 7" in text and "dice_basic False" in text and "recomputed value is True" in text
    j = add_episode(run, 8, basic=False, recorded_basic=True)
    with pytest.raises(SystemExit, match="dice_basic True.*recomputed value is False"):
        _judge(j)


@pytest.mark.parametrize("kwargs, reason", [
    ({"held": False}, "held"), ({"sim_blown": True}, "sim_blown"), ({"safety": "contact"}, "safety_contact"),
    ({"top": "bad"}, "camera_top"), ({"wrist": "bad"}, "camera_wrist"), ({"top": None}, "camera_missing"),
    ({"wrist": None}, "camera_missing"), ({"basic": False}, "basic"),
])
def test_each_failure_is_rejected_with_its_reason(tmp_path, kwargs, reason):
    run = make_run(tmp_path / "run")
    row = _judge(add_episode(run, 0, **kwargs))
    assert row["state"] == "rejected" and row["reason"] == reason


def test_the_first_reason_of_the_order_wins(tmp_path):
    """The order is sim_blown (the runner writes no dice verdict for it), basic, held, safety_contact, the cameras: a contact with a bad frame is the contact, and a missing safety
    record with a bad frame is the frame (the record could not change that)."""
    run = make_run(tmp_path / "run")
    assert _judge(add_episode(run, 0, safety="contact", top="bad"))["reason"] == "safety_contact"
    row = _judge(add_episode(run, 1, safety="none", top="bad"))
    assert row["state"] == "rejected" and row["reason"] == "camera_top"
    assert _judge(add_episode(run, 2, basic=False, held=False, safety="contact"))["reason"] == "basic"
    assert _judge(add_episode(run, 3, held=False, sim_blown=True))["reason"] == "sim_blown", "a blown solver has no verdict to read first"
    assert _judge(add_episode(run, 4, top="bad", wrist="bad"))["reason"] == "camera_top"


def test_no_safety_verdict_is_pending_unless_something_else_rejects_it(tmp_path):
    run = make_run(tmp_path / "run")
    for seed, kw in enumerate(({"safety": "none"}, {"safety": "stale"})):
        row = _judge(add_episode(run, seed, **kw))
        assert row["state"] == "pending" and row["safety"] == SV.NO_VERDICT
    row = _judge(add_episode(run, 5, safety="none", held=False))
    assert row["state"] == "rejected" and row["reason"] == "held", "not held: rejected whatever the record will say"
    row = _judge(add_episode(run, 6, safety="none", basic=False))
    assert row["state"] == "rejected" and row["reason"] == "basic"


def test_the_unit_gate_and_the_plan_budget_refusals_are_rejections_not_mismatches(tmp_path):
    """A refused episode's record says dice_basic False whatever its dice block says: it is rejected by name, and does not stop the tool."""
    run = make_run(tmp_path / "run")
    j = add_episode(run, 0, basic=True, recorded_basic=False, self_eye_ok=False)
    assert _judge(j)["reason"] == "self_eye_refused"
    refused = {"reason": "plan_budget", "budget_s": 300.0, "plan_s": 301.0, "unit": "turn", "phase": "turn_candidates", "where": "retime_turn"}
    j = add_episode(run, 1, basic=True, recorded_basic=False, refused=refused)
    row = _judge(j)
    assert row["state"] == "rejected" and row["reason"] == "plan_budget"
    # a refusal before the first recorded step: no npz and no dice block
    (run / "ep_00003.json").write_text(json.dumps({"seed": 3, "robot": "elrobot", "draw_range": DRAW_RANGE,
                                                  "outcome": {"success": False, "refused": refused}}))
    row = _judge(run / "ep_00003.json")
    assert row["state"] == "rejected" and row["reason"] == "plan_budget" and row["npz"] is None


def test_an_episode_without_a_dice_block_and_no_refusal_stops_the_tool(tmp_path):
    run = make_run(tmp_path / "run")
    (run / "ep_00000.json").write_text(json.dumps({"seed": 0, "robot": "elrobot", "draw_range": DRAW_RANGE, "outcome": {"success": False}}))
    with pytest.raises(SystemExit, match="no outcome.dice"):
        _judge(run / "ep_00000.json")


def test_cuts_past_the_plan_are_recorded_and_the_episode_is_rejected_as_not_basic(tmp_path):
    run = make_run(tmp_path / "run")
    row = _judge(add_episode(run, 0, basic=True, n_cuts=7))
    assert row["state"] == "rejected" and row["reason"] == "basic" and row["n_cuts"] == 7 and row["over_cuts"] == 1
    row = _judge(add_episode(run, 1, basic=True, n_cuts=5))
    assert row["state"] == "rejected" and row["n_cuts"] == 5 and row["over_cuts"] == 0, "fewer cuts is not 'over'"


def test_a_skipped_seed_is_rejected_for_its_plan(tmp_path):
    run = make_run(tmp_path / "run")
    skipped(run, 4)
    rec = DS.collect([run], 0)[4]
    row = DS.judge(rec)
    assert row["state"] == "rejected" and row["reason"] == "skipped_unclear_plan"


# ------------------------------------------------------------ the state machine on made-up rows

def _rows(states):
    """records and a judge for seeds 1000 b + i with the given states (None: no record)."""
    def judge(rec):
        return {"seed": rec["seed"], "state": states[rec["seed"]][0], "reason": states[rec["seed"]][1], "role": None, "episode_json": "e",
                "npz": f"/x/{rec['seed']}.npz", "npz_sha256": f"{rec['seed']:064x}", "n_cuts": 6, "over_cuts": 1 if rec["seed"] % 10 == 0 else 0,
                "safety": None}

    return {s: {"seed": s, "path": Path(f"/x/ep_{s}.json")} for s, v in states.items() if v is not None}, judge


def _select(states, b=0, length=lambda p: 1.0):
    records, judge = _rows(states)
    return DS.select(records, b, judge_fn=judge, length_fn=length)


def _all(n_accepted, b=0, **at):
    """Every seed of the range recorded: ``n_accepted`` first accepted seeds spread over the range, the rest rejected; ``at`` overrides."""
    states = {1000 * b + i: ("rejected", "basic") for i in range(500)}
    k = 0
    for s in sorted(states):
        if k < n_accepted and s % 3 != 1:  # every third is rejected
            states[s] = ("accepted", None)
            k += 1
    states.update({1000 * b + int(i): v for i, v in at.items()})
    return states


def test_the_first_78_accepted_seeds_in_seed_order_are_picked_75_train_then_3_holdout():
    states = _all(90)
    doc = _select(states)
    accepted = [s for s in sorted(states) if states[s][0] == "accepted"]
    train = [r["seed"] for r in doc["rows"] if r["role"] == "train"]
    hold = [r["seed"] for r in doc["rows"] if r["role"] == "holdout"]
    assert train == accepted[:75] and hold == accepted[75:78]
    assert doc["status"] == "final" and doc["train_count"] == 75 and doc["holdout_count"] == 3
    after = [r["seed"] for r in doc["rows"] if r["state"] == "after_quota"]
    assert after == [s for s in sorted(states) if s > accepted[77]], "past the cut, only noted"
    assert doc["counts"]["accepted"] == 78 and doc["seed_range"] == [0, 499]
    assert [r["seed"] for r in doc["rows"]] == sorted(r["seed"] for r in doc["rows"]), "in seed order, never in another"


def test_the_cut_is_the_78th_accepted_and_nothing_after_it_is_judged():
    seen = []
    states = _all(90)
    records, judge = _rows(states)

    def spy(rec):
        seen.append(rec["seed"])
        return judge(rec)

    doc = DS.select(records, 0, judge_fn=spy, length_fn=lambda path: 1.0)
    cut = max(r["seed"] for r in doc["rows"] if r["role"])
    assert max(seen) == cut and sorted(seen) == seen


def test_a_background_other_than_zero_has_its_own_range():
    doc = _select(_all(80, b=2), b=2)
    assert doc["seed_range"] == [2000, 2499] and doc["status"] == "final" and doc["background_index"] == 2


def test_the_acceptance_ratio_and_the_cuts_past_the_plan_are_counted():
    doc = _select(_all(80))
    c = doc["counts"]
    assert doc["acceptance_ratio"] == c["accepted"] / (c["accepted"] + c["rejected"])
    assert doc["over_cut_episodes"] == sum(bool(r["over_cuts"]) for r in doc["rows"] if r["state"] in ("accepted", "rejected", "pending"))
    assert doc["over_cut_episodes"] > 0


def test_a_pending_seed_before_the_cut_makes_the_pick_provisional():
    states = _all(90)
    first = sorted(s for s in states if states[s][0] == "accepted")[9]  # the 10th accepted seed
    states[first] = ("pending", "no safety record")
    doc = _select(states)
    assert doc["status"] == "provisional" and doc["counts"]["pending"] == 1
    assert doc["max_episode_s"] is None and doc["max_episode_s_holdout"] is None
    assert doc["train_count"] == 75, "the pending seed is not counted: the pick goes on to the next accepted ones"


def test_a_pending_seed_that_becomes_accepted_brings_the_cut_forward_and_makes_it_final():
    states = _all(90)
    accepted = sorted(s for s in states if states[s][0] == "accepted")
    states[accepted[9]] = ("pending", "x")
    before = _select(states)
    assert before["status"] == "provisional"
    after_pending = [r["seed"] for r in before["rows"] if r["role"] == "holdout"]
    states[accepted[9]] = ("accepted", None)  # its record arrived: clean
    after = _select(states)
    assert after["status"] == "final"
    assert [r["seed"] for r in after["rows"] if r["role"] == "train"] == accepted[:75]
    assert [r["seed"] for r in after["rows"] if r["role"] == "holdout"] == accepted[75:78]
    assert after_pending[-1] == accepted[78], "before: one seed further on, the 78th counted without the pending one"
    assert accepted[78] in [r["seed"] for r in after["rows"] if r["state"] == "after_quota"], "it falls to after_quota"


def test_a_pending_seed_after_the_cut_does_not_matter():
    states = _all(90)
    accepted = sorted(s for s in states if states[s][0] == "accepted")
    states[accepted[80]] = ("pending", "x")
    doc = _select(states)
    assert doc["status"] == "final" and doc["counts"]["pending"] == 0


def test_a_seed_without_a_record_before_a_recorded_one_is_missing_and_the_pick_provisional():
    states = _all(90)
    accepted = sorted(s for s in states if states[s][0] == "accepted")
    states[accepted[20]] = None
    doc = _select(states)
    assert doc["status"] == "provisional" and doc["counts"]["missing"] == 1
    assert [r["state"] for r in doc["rows"] if r["seed"] == accepted[20]] == ["missing"]


def test_a_run_that_has_not_got_to_the_end_of_the_range_is_provisional_not_short():
    states = {s: v for s, v in _all(60).items() if s < 300}  # 60 accepted so far, seeds 300 ... 499 not run
    doc = _select(states)
    assert doc["status"] == "provisional" and doc["counts"]["not_run"] == 200 and doc["counts"]["missing"] == 0
    assert doc["train_count"] == 60 and doc["holdout_count"] == 0


def test_a_range_that_gives_fewer_than_78_is_final_short_and_the_training_75_fill_first():
    doc = _select(_all(60))
    assert doc["status"] == "final_short" and doc["train_count"] == 60 and doc["holdout_count"] == 0
    doc = _select(_all(76))
    assert doc["status"] == "final_short" and doc["train_count"] == 75 and doc["holdout_count"] == 1
    doc = _select(_all(78))
    assert doc["status"] == "final" and doc["train_count"] == 75 and doc["holdout_count"] == 3


def test_max_episode_s_is_the_longest_train_episode_and_the_holdout_has_its_own():
    states = _all(80)
    accepted = sorted(s for s in states if states[s][0] == "accepted")
    lengths = {f"/x/{s}.npz": 1.0 + 0.001 * k for k, s in enumerate(accepted)}
    lengths[f"/x/{accepted[30]}.npz"] = 9.5  # the longest train episode
    lengths[f"/x/{accepted[76]}.npz"] = 12.0  # a longer holdout one
    doc = _select(states, length=lambda p: lengths.get(p, 1.0))
    assert doc["max_episode_s"] == {"s": 9.5, "seed": accepted[30], "npz_sha256": f"{accepted[30]:064x}"}
    assert doc["max_episode_s_holdout"] == {"s": 12.0, "seed": accepted[76], "npz_sha256": f"{accepted[76]:064x}"}


def test_an_episodes_length_is_its_last_tick_less_the_first_plus_one_tick(tmp_path):
    for n, tick in ((10, 0.1), (25, 0.1), (7, 0.05)):
        run = make_run(tmp_path / f"r{n}")
        j = add_episode(run, 0, n_ticks=n, tick=tick)
        assert DS.episode_length_s(j.with_suffix(".npz")) == pytest.approx(n * tick)
    np.savez(tmp_path / "one.npz", t=np.zeros(1))
    with pytest.raises(SystemExit, match="fewer than two ticks"):
        DS.episode_length_s(tmp_path / "one.npz")


def test_the_three_longest_made_up_lengths_give_the_maximum_and_its_seed(tmp_path):
    """Seeds 0-74 train, 75-77 holdout, 78-80 past the cut: the longest train episode is seed 1, the longest holdout one is seed 76, and
    a longer episode past the cut counts for neither."""
    run = make_run(tmp_path / "run")
    for seed, ticks in ((0, 10), (1, 30), (2, 20)):
        add_episode(run, seed, n_ticks=ticks)
    for seed in range(3, 75):
        add_episode(run, seed, n_ticks=5)
    for seed, ticks in ((75, 12), (76, 50), (77, 8), (78, 90), (79, 90), (80, 90)):
        add_episode(run, seed, n_ticks=ticks)
    doc = DS.select(DS.collect([run], 0), 0)
    assert doc["status"] == "final" and doc["train_count"] == 75 and doc["holdout_count"] == 3
    assert doc["max_episode_s"]["seed"] == 1 and doc["max_episode_s"]["s"] == pytest.approx(3.0)
    assert doc["max_episode_s_holdout"]["seed"] == 76 and doc["max_episode_s_holdout"]["s"] == pytest.approx(5.0)


# ------------------------------------------------------------ what the tool refuses before it picks

def test_a_seed_outside_the_range_a_wrong_background_and_a_duplicate_are_refused(tmp_path):
    run = make_run(tmp_path / "run")
    add_episode(run, 500)  # background 0 is 0-499
    with pytest.raises(SystemExit, match="not in 0..499"):
        DS.collect([run], 0)
    other = make_run(tmp_path / "other", background="mailbox")
    add_episode(other, 2005)
    with pytest.raises(SystemExit, match="'mailbox', not the one of --background-index 0"):
        DS.collect([other], 0)
    assert 2005 in DS.collect([other], 2)
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    add_episode(a, 3)
    add_episode(b, 3)
    with pytest.raises(SystemExit, match="seed 3 is recorded twice"):
        DS.collect([a, b], 0)
    with pytest.raises(SystemExit, match="--background-index is 0-4"):
        DS.collect([a], 5)


def test_dprime_background_index_4_collects_and_selects_in_4000_range(tmp_path):
    """EVAL_RULE r14: D' (droid2_270) is background 4 with seed range 4000..4499 (including ceiling seeds 4000..4004)."""
    run = make_run(tmp_path / "dprime", background="droid2_270")
    add_episode(run, 4000)
    add_episode(run, 4004)
    recs = DS.collect([run], 4)
    assert sorted(recs) == [4000, 4004]
    assert DS.judge(recs[4000])["state"] == "accepted"
    with pytest.raises(SystemExit, match="'droid2_270', not the one of --background-index 2"):
        DS.collect([run], 2)
    bad_seed = make_run(tmp_path / "dprime_bad", background="droid2_270")
    add_episode(bad_seed, 4500)
    with pytest.raises(SystemExit, match="not in 4000..4499"):
        DS.collect([bad_seed], 4)
    doc = _select(_all(80, b=4), b=4)
    assert doc["seed_range"] == [4000, 4499] and doc["status"] == "final" and doc["background_index"] == 4


def test_a_run_with_the_unit_gate_in_record_mode_picks_nothing(tmp_path):
    run = make_run(tmp_path / "run", gate="record")
    add_episode(run, 0)
    with pytest.raises(SystemExit, match="'record', not 'stop'.*plumbing"):
        DS.collect([run], 0)
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade")
    assert not out.exists(), "nothing is written"


def test_other_robots_and_other_modes_are_refused(tmp_path):
    run = make_run(tmp_path / "run")
    setup = json.loads((run / "setup.json").read_text())
    setup["args"]["robot"] = "franka"
    (run / "setup.json").write_text(json.dumps(setup))
    add_episode(run, 0)
    with pytest.raises(SystemExit, match="not an ElRobot dice run"):
        DS.collect([run], 0)


def test_the_second_door_applies_to_the_picks_episodes(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    add_episode(a, 0)
    add_episode(b, 1, draw_range={"range": {**OLD_DRAW, "yaw_deg": 15.0}, "source": "base json dice.draw"})
    with pytest.raises(SystemExit, match="different draw_range"):
        DS.run(tmp_path / "out", [a, b], 0, board_gap=1.0, knife="v4_handmade")
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------ a whole pick, and its files

def _whole_pick(tmp_path, n=82, pending_seed=None):
    run = make_run(tmp_path / "run")
    for seed in range(n):
        kw = {"safety": "none"} if seed == pending_seed else {}
        add_episode(run, seed, n_ticks=10 + seed % 7, **kw)
    return run


def test_a_whole_pick_writes_the_selection_the_train_list_and_the_holdout_list(tmp_path, capsys):
    run = _whole_pick(tmp_path)
    for seed in (30, 31):  # a rejected one among them
        add_episode(run, seed, basic=False)
    out = tmp_path / "out"
    path = DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade", when=__import__("datetime").datetime(2026, 12, 2, 18, 0, 0))
    assert path == out / "selection_20261202_180000.json"
    doc = json.loads(path.read_text())
    assert doc["status"] == "final" and doc["eval_rule_r10_md5"] == DS.R10_MD5 and doc["code"]["generator_sha256"]
    train = (out / "accepted_20261202_180000.txt").read_text().split()
    hold = (out / "holdout_20261202_180000.txt").read_text().split()
    assert len(train) == 75 and len(hold) == 3 and not set(train) & set(hold)
    assert train == [r["npz"] for r in doc["rows"] if r["role"] == "train"]
    assert [r["state"] for r in doc["rows"] if r["seed"] in (30, 31)] == ["rejected", "rejected"] and doc["counts"]["rejected"] == 2
    assert doc["max_episode_s"]["s"] == pytest.approx(max(DS.episode_length_s(p) for p in train))
    assert doc["max_episode_s_holdout"]["s"] == pytest.approx(max(DS.episode_length_s(p) for p in hold))
    assert "background 0: final" in capsys.readouterr().out


def test_a_provisional_pick_writes_the_selection_only(tmp_path):
    run = _whole_pick(tmp_path, n=82, pending_seed=5)
    out = tmp_path / "out"
    path = DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade")
    assert sorted(p.name for p in out.iterdir()) == [path.name]
    assert json.loads(path.read_text())["status"] == "provisional"


def test_a_selection_is_never_written_over_a_file(tmp_path):
    run = _whole_pick(tmp_path, n=3)
    out = tmp_path / "out"
    when = __import__("datetime").datetime(2026, 12, 2, 18, 0, 0)
    first = DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade", when=when)
    before = first.read_bytes()
    with pytest.raises(SystemExit, match="exists"):
        DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade", when=when)
    assert first.read_bytes() == before


def test_rerunning_after_the_safety_records_arrive_picks_again_by_the_same_rule(tmp_path):
    run = _whole_pick(tmp_path, n=82, pending_seed=5)
    out = tmp_path / "out"
    when = __import__("datetime").datetime
    first = json.loads(DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade", when=when(2026, 12, 2, 18, 0, 0)).read_text())
    assert first["status"] == "provisional"
    add_episode(run, 5, n_ticks=10 + 5 % 7)  # the record for seed 5
    second = json.loads(DS.run(out, [run], 0, board_gap=1.0, knife="v4_handmade", when=when(2026, 12, 2, 18, 0, 1)).read_text())
    assert second["status"] == "final" and second["train_count"] == 75 and second["holdout_count"] == 3
    assert (out / "accepted_20261202_180001.txt").is_file() and not (out / "accepted_20261202_180000.txt").exists()


def test_the_picking_reads_dice_episodes_only_with_the_board_gap_they_were_made_with(tmp_path):
    """The board gap's door (draw_gate, --board-gap-mm) holds on the picking's own way in too: no default, and the value must be the one every
    episode recorded. Nothing is written when it refuses."""
    run = _whole_pick(tmp_path, n=3)
    for given, words in ((None, "--board-gap-mm X (no default)"), (0.5, "dice_board_gap_mm is 1.0, not --board-gap-mm 0.5")):
        with pytest.raises(SystemExit, match="refused: .*" + __import__("re").escape(words)):
            DS.run(tmp_path / "out", [run], 0, board_gap=given, knife="v4_handmade")
        assert not (tmp_path / "out").exists()


# ------------------------------------------------------------ dice_select

def test_dice_select_picks_for_the_elrobot_with_the_index_and_refuses_it_without(tmp_path, monkeypatch, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("dice_select_demo", REPO / "scripts" / "cutting" / "policy" / "dice_select.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    run = _whole_pick(tmp_path, n=3)
    monkeypatch.setattr(sys, "argv", ["dice_select.py", "--board-gap-mm", "1.0", "--knife", "v4_handmade", str(tmp_path / "out"), str(run)])
    with pytest.raises(SystemExit, match="--background-index 0-3"):
        tool.main()
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(sys, "argv", ["dice_select.py", "--knife", "v4_handmade", "--background-index", "0", str(tmp_path / "out"), str(run)])
    with pytest.raises(SystemExit, match="--board-gap-mm X"):
        tool.main()  # the board gap is the second door's, also on the picking's way in: no default there either
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(sys, "argv", ["dice_select.py", "--board-gap-mm", "1.0", "--knife", "v4_handmade", "--background-index", "0", str(tmp_path / "out"), str(run)])
    tool.main()
    assert "background 0: provisional" in capsys.readouterr().out and list((tmp_path / "out").glob("selection_*.json"))


def test_the_index_is_the_elrobots_and_a_franka_run_is_read_as_before(tmp_path, monkeypatch, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("dice_select_demo2", REPO / "scripts" / "cutting" / "policy" / "dice_select.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    franka = tmp_path / "franka"
    franka.mkdir()
    info = {"seed": 0, "draw": {}, "order_in_process": 0, "outcome": {"dice_basic": True, "dice_strict": True, "wall_s": 10.0,
                                                                      "dice": {"pieces_over_tenth": 25}}}
    (franka / "ep_00000.json").write_text(json.dumps(info))
    np.savez(franka / "ep_00000.npz", t=np.arange(3))
    monkeypatch.setattr(sys, "argv", ["dice_select.py", "--background-index", "0", str(tmp_path / "o1"), str(franka)])
    with pytest.raises(SystemExit, match="--background-index is the ElRobot's"):
        tool.main()
    monkeypatch.setattr(sys, "argv", ["dice_select.py", str(tmp_path / "o2"), str(franka)])
    tool.main()
    assert (tmp_path / "o2" / "accepted.txt").read_text().split() == [str(franka / "ep_00000.npz")]
    assert "episodes 1, strict 1, basic 1" in capsys.readouterr().out


# ------------------------------------------------------------ the converter's door

def _pick(tmp_path, n=80):
    run = _whole_pick(tmp_path, n=n)
    path = DS.run(tmp_path / "out", [run], 0, board_gap=1.0, knife="v4_handmade")
    doc = json.loads(path.read_text())
    train = [r["npz"] for r in doc["rows"] if r["role"] == "train"]
    hold = [r["npz"] for r in doc["rows"] if r["role"] == "holdout"]
    return path, train, hold


def test_the_converters_list_must_be_the_selections_train_set(tmp_path):
    path, train, hold = _pick(tmp_path)
    assert DS.check_list_against_selection(path, train)["status"] == "final"
    with pytest.raises(SystemExit, match="holdout"):
        DS.check_list_against_selection(path, train + hold[:1])
    with pytest.raises(SystemExit, match="1 left out"):
        DS.check_list_against_selection(path, train[1:])
    with pytest.raises(SystemExit, match="1 not in it"):
        DS.check_list_against_selection(path, train + [str(tmp_path / "run" / "ep_00079.npz")])
    with pytest.raises(SystemExit, match="twice"):
        DS.check_list_against_selection(path, train + [train[0]])


def test_a_changed_episode_is_refused(tmp_path):
    path, train, _ = _pick(tmp_path)
    arrays = dict(np.load(train[3]))
    arrays["t"] = arrays["t"] * 2.0
    np.savez(train[3], **arrays)
    with pytest.raises(SystemExit, match="sha256 is not the one the selection recorded"):
        DS.check_list_against_selection(path, train)


def test_a_provisional_selection_feeds_no_dataset(tmp_path):
    run = _whole_pick(tmp_path, n=80, pending_seed=3)
    path = DS.run(tmp_path / "out", [run], 0, board_gap=1.0, knife="v4_handmade")
    doc = json.loads(path.read_text())
    assert doc["status"] == "provisional"
    train = [r["npz"] for r in doc["rows"] if r["role"] == "train"]
    with pytest.raises(SystemExit, match="'provisional'"):
        DS.check_list_against_selection(path, train)


def _convert(tmp_path, argv):
    import dice_to_lerobot as C

    return C.main(argv)


def test_dice_to_lerobot_needs_the_selection_for_elrobot_episodes_and_refuses_it_otherwise(tmp_path):
    path, train, hold = _pick(tmp_path)
    lst = tmp_path / "list.txt"
    lst.write_text("\n".join(train) + "\n")
    with pytest.raises(SystemExit, match="need --selection"):
        _convert(tmp_path, ["--list", str(lst), "--root", str(tmp_path / "ds")])
    lst.write_text("\n".join(train + hold[:1]) + "\n")
    with pytest.raises(SystemExit, match="holdout"):
        _convert(tmp_path, ["--list", str(lst), "--root", str(tmp_path / "ds"), "--selection", str(path)])
    franka = tmp_path / "franka"
    franka.mkdir()
    np.savez(franka / "ep_00000.npz", t=np.arange(3))
    lst.write_text(str(franka / "ep_00000.npz") + "\n")
    with pytest.raises(SystemExit, match="--selection is the ElRobot's"):
        _convert(tmp_path, ["--list", str(lst), "--root", str(tmp_path / "ds"), "--selection", str(path)])


# ------------------------------------------------------------ real records, and the runner's own refusals

REAL_RUNS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/runs'))


@pytest.mark.parametrize("name, recorded, recomputed", [("smoke3_0d7c84b_seed0", True, True), ("plumb_e2d7bf5_kitchen_mesh_seed0", False, True)])
def test_the_pickings_recomputed_basic_is_item_2_1s_value_on_two_real_runs(name, recorded, recomputed):
    """smoke3 (the record and the recomputed verdict agree) and the plumbing run on the kitchen mesh (the unit gate in record mode wrote
    dice_basic False for an episode whose dice block says basic): the shared function and the D3 judge's row give one value."""
    import d3_smoke_judge as J

    run = REAL_RUNS / name
    if not (run / "ep_00000.json").is_file():
        pytest.skip(f"{run} is not on this machine")
    setup, ep = json.loads((run / "setup.json").read_text()), json.loads((run / "ep_00000.json").read_text())
    basic, missing = J.recomputed_basic(setup, ep)
    (row,) = [r for r in J.item2(setup, ep) if r["code"] == "2.1"]
    assert missing is None and basic is recomputed and row["value"] == basic
    assert ep["outcome"]["dice_basic"] is recorded
    assert (row["state"] == J.PASS) == (recorded == recomputed and basic)


def test_the_plumbing_run_is_not_picked_from_and_its_episode_is_a_refusal_not_a_mismatch():
    """The plumbing run's episode: recorded False, recomputed True. Its run folder is refused as a whole (the gate was in record mode),
    and the episode judged alone is the gate's refusal by name, not a mismatch that would stop the tool."""
    run = REAL_RUNS / "plumb_e2d7bf5_kitchen_mesh_seed0"
    if not (run / "ep_00000.json").is_file():
        pytest.skip(f"{run} is not on this machine")
    with pytest.raises(SystemExit, match="'record', not 'stop'"):
        DS.collect([run], 0)
    rec = {"kind": "episode", "path": run / "ep_00000.json", "info": json.loads((run / "ep_00000.json").read_text()),
           "setup": json.loads((run / "setup.json").read_text())}
    row = DS.judge(rec)
    assert row["state"] == "rejected" and row["reason"] == "self_eye_refused"


def _runner_episode(tmp_path, *args, patches=None):
    pytest.importorskip("warp")
    import test_elrobot_plan_budget as PB

    cap = PB._stub(tmp_path, *args, seeds=(0, 1), patches=patches)
    (path,) = sorted(cap["out"].glob("ep_*.json"))
    return {"kind": "episode", "path": path, "info": json.loads(path.read_text()), "setup": json.loads((cap["out"] / "setup.json").read_text())}


def test_an_episode_the_runner_refused_for_its_plan_budget_is_rejected_by_name(tmp_path):
    """The two changes meet: the runner's own record of a refused episode (no npz, no dice block) is read by the picking."""
    rec = _runner_episode(tmp_path, "--plan-budget-s", "0.4")
    assert rec["info"]["outcome"]["refused"]["reason"] == "plan_budget" and not rec["path"].with_suffix(".npz").exists()
    row = DS.judge(rec)
    assert row["state"] == "rejected" and row["reason"] == "plan_budget" and row["npz"] is None


def test_an_episode_refused_part_way_for_its_plan_budget_is_rejected_whatever_its_readings_say(tmp_path):
    """Refused in the turn between the directions: the strokes before it ran and are recorded (npz and a dice block), and the record says
    dice_basic False from the refusal. The picking names the refusal and does not take the disagreement for a defect."""
    import elrobot_retime as R
    import elrobot_timing as TM

    def patches(mp):
        def turn(*a, **k):
            raise TM.PlanBudgetExceeded("retime_turn")

        mp.setattr(R, "retime_turn", turn)

    rec = _runner_episode(tmp_path, "--plan-budget-s", "250", patches=patches)
    assert rec["path"].with_suffix(".npz").is_file() and rec["info"]["outcome"]["dice"]
    row = DS.judge(rec)
    assert row["state"] == "rejected" and row["reason"] == "plan_budget" and len(row["npz_sha256"]) == 64


def test_a_search_for_the_episodes_never_takes_a_safety_record(tmp_path):
    """Their names do not start with ep_: in a folder with records, the picking finds the episodes alone."""
    run = make_run(tmp_path / "run")
    for seed in range(2):
        add_episode(run, seed)
    assert len(list(run.glob("safety_ep_*.json"))) == 2, "the premise: the records are there"
    assert sorted(DS.collect([run], 0)) == [0, 1]


def test_a_franka_runs_files_and_output_are_byte_for_byte_those_of_the_dice_select_before(tmp_path, monkeypatch, capsys):
    """The Franka's picking is unchanged: the same run through dice_select as the base commit has it and as it is now gives the same
    accepted.txt, summary.json and printout."""
    import subprocess

    base = subprocess.run(["git", "show", "1ca8655:scripts/cutting/policy/dice_select.py"], cwd=REPO, capture_output=True, text=True)
    if base.returncode:
        pytest.skip("commit 1ca8655 is not in this tree")
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "dice_select_before.py").write_text(base.stdout)
    import importlib.util

    def tool(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    now = tool(REPO / "scripts" / "cutting" / "policy" / "dice_select.py", "dice_select_now")
    before = tool(tmp_path / "base" / "dice_select_before.py", "dice_select_before")
    run = tmp_path / "franka"
    run.mkdir()
    for seed, (strict, basic) in enumerate(((True, True), (False, True), (True, True), (False, False))):
        info = {"seed": seed, "draw": {}, "order_in_process": seed,
                "outcome": {"dice_basic": basic, "dice_strict": strict, "wall_s": 10.0 + seed, "sim_time_s": 5.0, "max_force_n": 1.5,
                            "dice": {"pieces_over_tenth": 25, "mass_cv": 0.1}, "other_objects_moved_mm": {"a": 0.5}}}
        (run / f"ep_{seed:05d}.json").write_text(json.dumps(info))
        np.savez(run / f"ep_{seed:05d}.npz", t=np.arange(3))
    skipped(run, 9)
    outs = {}
    for label, mod in (("before", before), ("now", now)):
        monkeypatch.setattr(sys, "argv", ["dice_select.py", str(tmp_path / label), str(run)])
        mod.main()
        outs[label] = (capsys.readouterr().out, (tmp_path / label / "accepted.txt").read_bytes(), (tmp_path / label / "summary.json").read_bytes())
    assert outs["before"] == outs["now"]
    assert b"ep_00000.npz" in outs["now"][1] and b"ep_00002.npz" in outs["now"][1] and b"ep_00001" not in outs["now"][1]


def test_a_blown_episode_is_rejected_for_it_and_its_missing_verdict_is_not_a_defect(tmp_path):
    """The runner writes dice_basic None for a blown solver (tofu_policy_episodes.py); the particles may still recompute basic True. Research
    1's review of the evaluation summary, the same path here: rejected as sim_blown, never stopped as a code defect."""
    run = make_run(tmp_path / "run")
    j = add_episode(run, 0, sim_blown=True)
    info = json.loads(j.read_text())
    info["outcome"]["dice_basic"], info["outcome"]["dice_strict"] = None, None
    j.write_text(json.dumps(info))
    row = _judge(j)
    assert row["state"] == "rejected" and row["reason"] == "sim_blown"


# ------------------------------------------------------------ a smaller quota (all-vegetable demonstrations, 12-18)

import importlib.util  # noqa: E402

def test_no_quota_is_the_rule_75_and_3_and_the_same_document():
    states = _all(90)
    records, judge = _rows(states)
    assert DS.select(records, 0, judge_fn=judge, length_fn=lambda p: 1.0) == DS.select(records, 0, judge_fn=judge, length_fn=lambda p: 1.0, quota=None)
    assert _select(states)["quota"] == {"train": 75, "holdout": 3, "stop": 78}


def test_a_quota_of_23_and_2_is_final_at_the_25th_accepted_with_the_two_largest_seeds_held_out():
    states = _all(40)
    records, judge = _rows(states)
    doc = DS.select(records, 0, judge_fn=judge, length_fn=lambda p: float(p.split("/")[-1].split(".")[0]), quota=(23, 2))
    accepted = [s for s in sorted(states) if states[s][0] == "accepted"]
    train = [r["seed"] for r in doc["rows"] if r["role"] == "train"]
    hold = [r["seed"] for r in doc["rows"] if r["role"] == "holdout"]
    assert train == accepted[:23] and hold == accepted[23:25]
    assert doc["status"] == "final" and doc["train_count"] == 23 and doc["holdout_count"] == 2
    assert doc["quota"] == {"train": 23, "holdout": 2, "stop": 25}
    assert doc["max_episode_s"]["seed"] == accepted[22], "the longest of the train set only"
    assert [r["seed"] for r in doc["rows"] if r["state"] == "after_quota"] == [s for s in sorted(states) if s > accepted[24]]


def test_a_small_quota_with_a_pending_seed_before_its_cut_is_provisional_and_a_run_short_of_it_is_not_final():
    states = _all(40)
    accepted = [s for s in sorted(states) if states[s][0] == "accepted"]
    states[accepted[3]] = ("pending", None)
    assert _select_q(states, (23, 2))["status"] == "provisional"
    few = {s: v for s, v in _all(40).items() if s <= 20}  # stopped after seed 20: the rest of the range not run
    assert _select_q(few, (23, 2))["status"] == "provisional"


def _select_q(states, quota):
    records, judge = _rows(states)
    return DS.select(records, 0, judge_fn=judge, length_fn=lambda p: 1.0, quota=quota)


@pytest.mark.parametrize("quota", [(0, 2), (76, 3), (23, 4), (23, -1), ("a", 2), (23,)])
def test_a_quota_outside_the_rule_is_refused(quota):
    with pytest.raises(DS.SelectionError):
        _select_q(_all(40), quota)


def test_dice_select_takes_the_quota_pair_and_refuses_one_alone():
    spec = importlib.util.spec_from_file_location("dice_select_quota", REPO / "scripts" / "cutting" / "policy" / "dice_select.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.take_quota(["a", "--quota-train", "23", "--quota-holdout", "2", "b"]) == (["a", "b"], (23, 2))
    assert mod.take_quota(["a", "b"]) == (["a", "b"], None)
    with pytest.raises(SystemExit):
        mod.take_quota(["--quota-train", "23", "x"])
    with pytest.raises(SystemExit):
        mod.take_quota(["--quota-train", "x", "--quota-holdout", "2"])
