# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""elrobot_eval_summary.py (EVAL_READINESS spec 7). The episodes are made from copies of a real run's records (tests/data/elrobot_eval_summary:
the v5 knife's A-mesh dice episode, seed 952, its setup.json and safety record), changed to policy mode and to each case; the npz is small
and new, so the safety record's sha256 is rewritten for it."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting" / "policy"), str(REPO / "scripts" / "cutting")]
import elrobot_eval_summary as ES  # noqa: E402
import safety_verdict as SV  # noqa: E402

DATA = REPO / "tests" / "data" / "elrobot_eval_summary"
EP = json.loads((DATA / "ep_template_dice_v5_952.json").read_text())
SETUP = json.loads((DATA / "setup_template_dice_v5_952.json").read_text())
SAFETY = json.loads((DATA / "safety_template_dice_v5_952.json").read_text())
E_S = 30.0


def _e_file(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"schema": "eval_episode_s/v1", "E_s": E_S}))
    return p


def _set_basic(ep, setup):
    """The recorded dice_basic made what the recomputation says, as the runner writes it."""
    import d3_smoke_judge as J

    basic, missing = J.recomputed_basic(setup, ep)
    assert missing is None, missing
    ep["outcome"]["dice_basic"] = bool(basic)


def _run(tmp_path, b, label="r", seeds=None, change=None, ckpt_md5="c" * 32, e_sha=None, episode_s=E_S, safety=True):
    """A run folder of background b: eval_run.json, setup.json and one episode per seed, each changed by change(seed, ep, safety_doc)."""
    d = tmp_path / f"{label}_b{b}"
    d.mkdir(parents=True)
    setup = copy.deepcopy(SETUP)
    setup["args"].update(mode="policy", episode_s=episode_s, background=list(ES.DS.BACKGROUNDS)[b], dice_eval=True)
    (d / "setup.json").write_text(json.dumps(setup))
    e = _e_file(tmp_path)
    (d / "eval_run.json").write_text(json.dumps({"schema": ES.RUN_SCHEMA, "background_index": b, "checkpoint_md5": ckpt_md5,
                                                 "e_file": {"sha256": e_sha or hashlib.sha256(e.read_bytes()).hexdigest()}}))
    for seed in seeds if seeds is not None else range(1000 * b + 900, 1000 * b + 920):
        ep = copy.deepcopy(EP)
        ep.update(seed=seed, mode="policy")
        ep.pop("dice_board_gap_mm", None)
        o = ep["outcome"]
        o.update(joint_clipped_ticks=0, joint_target_change_max_rad=0.02, policy_ticks=300)
        o["zcap"] = {**o.get("zcap", {}), "steps_commanded_over": 0, "max_commanded_over_mm": 0.0, "judged": False}
        doc = copy.deepcopy(SAFETY)
        if change:
            change(seed, ep, doc)
        if ep["outcome"].get("sim_blown") is True:  # the runner's record of a blown solver: no dice verdict
            ep["outcome"]["dice_basic"], ep["outcome"]["dice_strict"] = None, None
        else:
            _set_basic(ep, setup)
        stem = d / f"ep_{seed:05d}"
        np.savez(f"{stem}.npz", block=np.array([0, 0, 0, 0, 0.0963, 0.0918, 0.023], np.float32))
        (d / f"ep_{seed:05d}.json").write_text(json.dumps(ep))
        if safety:
            doc.update(seed=seed, npz=f"ep_{seed:05d}.npz", npz_sha256=hashlib.sha256(Path(f"{stem}.npz").read_bytes()).hexdigest())
            (d / f"safety_ep_{seed:05d}.json").write_text(json.dumps(doc))
    return f"{label}{b}={d}"


@pytest.fixture(autouse=True)
def cameras(monkeypatch):
    """The camera item reads images; these npz hold none, so it is stood in for (PASS unless a test says otherwise)."""
    import d3_smoke_judge as J

    states = {}
    monkeypatch.setattr(ES.DS, "camera_states", lambda npz: states.get(Path(npz).stem, {"top": J.PASS, "wrist": J.PASS}))
    return states


def _summary(tmp_path, specs, **kw):
    out, head = ES.collect(specs, "v5_visual", _e_file(tmp_path))
    return ES.summarize(out, head, **kw)


def test_the_real_records_template_is_a_success_in_policy_mode(tmp_path):
    doc = _summary(tmp_path, [_run(tmp_path, 0)])
    t = doc["backgrounds"]["0"]
    assert t["n"] == 20 and t["success"] == 20 and t["safety_contact"] == 0 and t["safety_no_verdict"] == 0
    assert t["pieces"] == {16: 20} and t["n_cuts"] == {6: 20} and t["over_cut_episodes"] == 0
    assert doc["E_s"] == E_S and doc["knife"] == "v5_visual" and doc["checkpoint_md5"] == "c" * 32


def _fail(seed, ep, safety):
    o, k = ep["outcome"], seed % 10
    if k == 1:  # basic: the second cut not through
        o["dice"]["cut_complete"][1] = False
        o["dice"]["all_cuts_complete"] = False
    elif k == 2:
        o["held"] = False
    elif k == 3:
        o["sim_blown"] = True
    elif k == 4:
        safety["safety_contact"] = True
        safety["contact"]["eye"] = True
    elif k == 5:  # more cuts than planned, still a success; the two strokes past the plan, one of them shallow
        o["dice"]["n_cuts"] = 8
        o["dice"]["cut_complete"] = o["dice"]["cut_complete"] + [True, True]
        o["knife_strokes"] = o["knife_strokes"] + [dict(o["knife_strokes"][0], bottom_mm=6.0), dict(o["knife_strokes"][1])]
    elif k == 6:
        safety["knife_self"]["under_mm"]["10"] = [[100, 120]]
        o["joint_clipped_ticks"] = 3
        o["zcap"].update(steps_commanded_over=5, max_commanded_over_mm=2.5)
    elif k == 7:  # the first stroke shallow and at the edge
        o["knife_strokes"][0].update(bottom_mm=4.0, at_mm=3.0)


def test_each_failure_is_counted_by_its_first_reason_and_the_records_are_tallied(tmp_path, cameras):
    import d3_smoke_judge as J

    cameras["ep_00908"] = {"top": J.FAIL, "wrist": J.PASS}
    doc = _summary(tmp_path, [_run(tmp_path, 0, change=_fail)])
    t = doc["backgrounds"]["0"]
    assert t["reasons"] == {"basic": 2, "held": 2, "sim_blown": 2, "safety_contact": 2}
    assert t["success"] == 12 and t["first_open_cut"] == {1: 2} and t["safety_contact"] == 2
    assert t["over_cut_episodes"] == 2 and t["over_cuts"] == {2: 2} and t["n_cuts"] == {6: 18, 8: 2}
    assert t["under_10mm"] == {"knife_self": 2, "eye": 0, "h_ped": 0}
    assert t["joint_clipped_episodes"] == 2 and t["zcap_steps_over_episodes"] == 2 and t["zcap_max_over_mm"] == 2.5
    assert t["camera_bad"] == {"top": 1, "wrist": 0}, "the camera item apart from success"
    assert t["c5"]["shallow"] >= 2 and t["c5"]["edge"] >= 2
    assert t["c5"]["extra_strokes"] == 4 and t["c5"]["extra_shallow"] == 2, "the strokes past the plan, apart from C5's first six"
    lo, hi = t["wilson95"]
    assert 0.38 < lo < 0.4 and 0.78 < hi < 0.8  # Wilson 95 % of 12/20


def test_no_safety_record_is_in_the_denominator_and_never_a_success(tmp_path):
    doc = _summary(tmp_path, [_run(tmp_path, 1, safety=False)])
    t = doc["backgrounds"]["1"]
    assert t["n"] == 20 and t["success"] == 0 and t["safety_no_verdict"] == 20 and t["reasons"] == {"safety_no_verdict": 20}


def test_the_training_backgrounds_sum_and_c6_reads_c3_with_c5(tmp_path):
    def shallow(seed, ep, safety):
        ep["outcome"]["knife_strokes"][2]["bottom_mm"] = 5.0
    specs = [_run(tmp_path, b, change=shallow if b == 1 else None) for b in range(2)]
    report = tmp_path / "c3.json"
    report.write_text("{}")
    doc = _summary(tmp_path, specs, c3="pass", c3_report=str(report))
    assert doc["training_backgrounds"]["n"] == 40 and doc["training_backgrounds"]["success"] == 40 and doc["training_backgrounds"]["backgrounds"] == [0, 1]
    assert doc["c6"]["c3_passed"] and doc["c6"]["c5_shallow_strokes"] == 20 and doc["c6"]["closed_loop_depth_failure"] is True
    assert doc["c6"]["episodes_with_shallow"] == 20 and doc["c6"]["episodes"] == 40
    assert doc["c3"]["report_sha256"] == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"


@pytest.mark.parametrize("case, text", [
    ("seed_missing", "missing [919]"),
    ("seed_outside", "not of the range [999]"),
    ("e_other", "not --e-file's"),
    ("episode_s", "not the e.json's E_s"),
    ("two_checkpoints", "checkpoint md5 differ"),
    ("knife", "not --knife"),
    ("no_eval_run", "no eval_run.json"),
    ("skipped", "skipped record"),
    ("recorded_basic_wrong", "a defect in the"),
    ("background_name", "not background 0"),
])
def test_what_is_not_one_evaluation_is_refused(tmp_path, case, text):
    seeds = None
    if case == "seed_missing":
        seeds = range(900, 919)
    elif case == "seed_outside":
        seeds = list(range(900, 919)) + [999]
    specs = [_run(tmp_path, 0, seeds=seeds, e_sha="0" * 64 if case == "e_other" else None, episode_s=12.0 if case == "episode_s" else E_S)]
    d = Path(specs[0].split("=", 1)[1])
    if case == "two_checkpoints":
        specs.append(_run(tmp_path, 1, ckpt_md5="d" * 32))
    if case == "knife":
        ep = json.loads((d / "ep_00905.json").read_text())
        ep["knife"] = "v5b_visual"  # the episode json names its knife by key
        (d / "ep_00905.json").write_text(json.dumps(ep))
    if case == "no_eval_run":
        (d / "eval_run.json").unlink()
    if case == "skipped":
        (d / "skipped_00919.json").write_text("{}")
    if case == "background_name":
        setup = json.loads((d / "setup.json").read_text())
        setup["args"]["background"] = "mailbox"
        (d / "setup.json").write_text(json.dumps(setup))
    if case == "recorded_basic_wrong":
        ep = json.loads((d / "ep_00903.json").read_text())
        ep["outcome"]["dice_basic"] = not ep["outcome"]["dice_basic"]
        (d / "ep_00903.json").write_text(json.dumps(ep))
    with pytest.raises(SystemExit) as err:
        ES.collect(specs, "v5_visual", _e_file(tmp_path))
    assert text in str(err.value) or text in str(getattr(err.value, "code", "")), str(err.value)


def test_main_prints_and_writes_once(tmp_path, capsys):
    spec = _run(tmp_path, 0)
    out = tmp_path / "summary.json"
    assert ES.main(["--knife", "v5_visual", "--e-file", str(_e_file(tmp_path)), "--out", str(out), spec]) == 0
    assert "0 [train]: success 20/20" in capsys.readouterr().out and json.loads(out.read_text())["n_per_background"] == 20
    assert ES.main(["--knife", "v5_visual", "--e-file", str(_e_file(tmp_path)), "--out", str(out), spec]) == 2
    assert ES.main(["--knife", "v5_visual", "--e-file", str(_e_file(tmp_path)), "--c3", "pass", spec]) == 2, "--c3 needs its report"


def test_c6_is_not_a_depth_failure_without_shallow_strokes_or_without_c3(tmp_path):
    report = tmp_path / "c3.json"
    report.write_text("{}")
    specs = [_run(tmp_path, 0)]
    assert _summary(tmp_path, specs, c3="pass", c3_report=str(report))["c6"]["closed_loop_depth_failure"] is False
    assert _summary(tmp_path, specs, c3="fail", c3_report=str(report))["c6"]["closed_loop_depth_failure"] is False
    assert "c6" not in _summary(tmp_path, specs)


def test_a_blown_episode_is_a_sim_blown_failure_and_never_stops_the_summary(tmp_path):
    """Research 1's review: the runner writes dice_basic None for a blown solver; the template's particles would still recompute basic True."""
    def blow(seed, ep, safety):
        if seed in (903, 911):
            ep["outcome"]["sim_blown"] = True
    t = _summary(tmp_path, [_run(tmp_path, 0, change=blow)])["backgrounds"]["0"]
    assert t["success"] == 18 and t["reasons"] == {"sim_blown": 2}


def test_an_evaluation_only_background_is_counted_on_its_own_and_is_in_no_training_sum_and_no_c6(tmp_path, capsys):
    """B mailbox (2), C (3), and D' droid2_270 (4) are evaluated, not trained on: their 20 episodes (and shallow strokes) stay out of the sum and C6."""
    def shallow(seed, ep, safety):
        ep["outcome"]["knife_strokes"][2]["bottom_mm"] = 5.0
    specs = [_run(tmp_path, 0), _run(tmp_path, 1), _run(tmp_path, 2, change=shallow), _run(tmp_path, 3, change=shallow),
             _run(tmp_path, 4, change=shallow)]
    report = tmp_path / "c3.json"
    report.write_text("{}")
    doc = _summary(tmp_path, specs, c3="pass", c3_report=str(report))
    assert [doc["backgrounds"][str(b)]["role"] for b in range(5)] == ["train", "train", "eval_only", "eval_only", "eval_only"]
    assert doc["backgrounds"]["2"]["n"] == 20 and doc["backgrounds"]["2"]["c5"]["shallow"] == 20
    assert doc["backgrounds"]["4"]["n"] == 20 and doc["backgrounds"]["4"]["c5"]["shallow"] == 20
    assert [r["seed"] for r in doc["backgrounds"]["4"]["episodes"]] == list(range(4900, 4920))
    assert doc["training_backgrounds"]["n"] == 40 and doc["training_backgrounds"]["backgrounds"] == [0, 1]
    assert doc["c6"]["c5_shallow_strokes"] == 0 and doc["c6"]["episodes"] == 40 and doc["c6"]["closed_loop_depth_failure"] is False
    ES.print_doc(doc)
    out = capsys.readouterr().out
    assert "4 [eval_only]" in out and "sum of backgrounds [0, 1]" in out


def test_a_bundle_of_evaluation_only_backgrounds_alone_has_an_empty_training_sum_and_does_not_die(tmp_path, capsys):
    for b in (2, 4):
        doc = _summary(tmp_path / f"only_{b}", [_run(tmp_path / f"only_{b}", b)])
        assert doc["training_backgrounds"]["n"] == 0 and doc["training_backgrounds"]["backgrounds"] == []
        ES.print_doc(doc)
        assert f"{b} [eval_only]" in capsys.readouterr().out
