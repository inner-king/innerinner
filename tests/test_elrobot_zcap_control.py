# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dice with the placement rule v8a's base file, on the CPU: the runner against the rule's path check, and its refusals.

The positive control (elrobot_zcap_control.control): main() with the v8a base file, its rule file and the boardfit scene gives the
rule's frames, home0 and cap exactly; the dice's knife path of seeds 0-2 (dice_expert and ElRobotPlanner on a fake run and the tools'
particle extents) visits the rule's poses (as sets: within the approach's sampling) with the same turns, the same end lift, and never
above the cap. Step counts are not compared: the runner holds each cut's bottom on a tick, the tools pad before the cut (the rule's checks
on the runner's own path pass: placement/v8_work/runner_path_recheck_v8a.py). The limit of the fake particles is stated in the control.

The negative controls: the same base file without its cap (or with a rule file that is not the one it names, or without one, or in the
expert mode) is refused, and the scene's tofu spot is refused in another scene.
"""

import json
import shutil

import numpy as np
import pytest

import elrobot_zcap_control as Z

pytestmark = pytest.mark.skipif(not Z.available(), reason="the v8a base file, its rule, the reference or the boardfit scene is not here")

SET_TOL_M = 5e-4  # [hand] the approach's sampling (the runner's move plan takes one more step: 0.39 mm at most on seeds 0-2)


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    return Z.control(tmp_path_factory.mktemp("zcap_control"))


def test_the_reference_was_written_from_this_base_file(control):
    assert control["base_json_md5_in_reference"] == control["base_json_md5_now"]


def test_main_gives_the_rules_frames_home0_and_cap_exactly(control):
    m = control["main"]
    assert m["tofu_spot_d"] == [0.06, -0.02]
    assert m["W0_max_abs_diff"] == 0.0 and m["centre_w_max_abs_diff"] == 0.0, "the tofu spot's shift is the rule's"
    assert m["home0_pos_diff_m"] < 1e-12 and m["home0_ang_diff_deg"] < 1e-9, "check_home0 gets the rule's capped home0"
    assert abs(m["home0_z_above_board_m"] - 0.10) < 1e-12 and m["cap_diff_m"] < 1e-12


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_dice_path_visits_the_rules_poses_under_the_cap(control, seed):
    r = control[f"seed_{seed}"]
    assert r["draw_same"] and r["W_max_abs_diff"] < 1e-12, "the seed's draw and its solver frame are the rule's"
    assert r["path"]["same_until"] >= 360, "home, the rise and the first turn are step for step the rule's"
    sets = r["path"]["sets"]
    assert sets["runner_to_reference"]["pos_max_m"] < SET_TOL_M and sets["reference_to_runner"]["pos_max_m"] < SET_TOL_M
    assert r["end_lift"]["same_count"] and r["end_lift"]["pos_max_m"] < 1e-12, "the last lift is the base file's, capped"
    assert [t["candidate"] for t in r["turns_runner"]] == [t["candidate"] for t in r["turns_reference"]]
    for a, b in zip(r["turns_runner"], r["turns_reference"]):  # a candidate left out has no rise (the reference writes 0)
        assert (a["lift_turn_m"] or 0.0) == pytest.approx(b["lift_turn_m"], abs=1e-9)
    assert r["guard"]["ok"] and r["guard"]["z_max_above_board_m"] <= 0.10 + 1e-9
    assert r["strokes"] == 6


def _variant(tmp_path, **change):
    base = json.loads(Z.drawn_base_json().read_text())
    for k, v in change.items():
        if v is None:
            base.pop(k, None)
        else:
            base[k] = v
    p = tmp_path / "base.json"
    p.write_text(json.dumps(base))
    return p


def _refused(tmp_path, capsys, **kw):
    """The refusal's text: the parser's message (stderr) or the SystemExit's own (``raise SystemExit("refused: ...")``)."""
    with pytest.raises(SystemExit) as exc:
        Z.run_main(tmp_path, **kw)
    out = capsys.readouterr()
    return out.err + "\n" + str(exc.value.code)


def test_without_the_cap_the_rules_q_home0_misses_home0_and_is_refused(tmp_path, capsys):
    text = _refused(tmp_path, capsys, base_json=_variant(tmp_path, z_cap_m=None), rule=None)
    assert "refused" in text and "misses the nominal home0" in text


def test_a_cap_needs_the_rule_file_and_its_md5(tmp_path, capsys):
    assert "--robot-base-rule" in _refused(tmp_path, capsys, rule=None)
    other = tmp_path / "RULE_other.md"
    other.write_text("not the rule\n")
    assert "rule_md5" in _refused(tmp_path, capsys, rule=other)
    copy = tmp_path / "RULE_copy.md"
    shutil.copyfile(Z.RULE, copy)  # the same bytes under another name: accepted (the md5 is what is checked)
    cap = Z.run_main(tmp_path, rule=copy)
    assert np.isfinite(cap["seen"]["home0"]).all()


def test_the_cap_is_the_dices_and_the_expert_mode_is_refused(tmp_path, capsys):
    assert "--mode dice" in _refused(tmp_path, capsys, mode="expert")


def test_a_tofu_spot_of_another_scene_is_refused(tmp_path, capsys):
    spot = json.loads(Z.BASE_JSON.read_text())["tofu_spot"]
    spot = {**spot, "check_world": {**spot["check_world"], "scene_json_sha256": "0" * 64}}
    text = _refused(tmp_path, capsys, base_json=_variant(tmp_path, tofu_spot=spot))
    assert "refused" in text and "sha256" in text


# ---- the planner starts every unit from the last command: a lagging run's commands are an exact run's (D3 smoke df108ef, 11-30) ----

STEP_MM_MAX = 1.5  # [hand] the commanded hand's step; the planned lift's min-jerk peaks at 1.41 mm on seed 0, so 1.3 mm would fail it
SPEED_MAX = 0.85 * 4.71  # the retiming's own bound (elrobot_retime F_DEFAULT x JOINT_SPEED_LIMIT_RAD_S)


@pytest.fixture(scope="module")
def lag(tmp_path_factory):
    return Z.lag_control(tmp_path_factory.mktemp("lag"))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_with_the_drives_lagging_the_commands_are_the_exact_runs_and_stay_smooth(lag, seed):
    r = lag[f"seed_{seed}"]
    assert r["lag_mm_median"] > 5.0, "the premise: the knife lags its command by millimetres"
    assert r["same_commands_as_exact"], "a unit planned from the command does not depend on where the lagging knife is"
    assert r["cmd_step_mm_max"] <= STEP_MM_MAX and r["joint_speed_max_rad_s"] <= SPEED_MAX


def test_planning_from_the_measured_knife_jumps_and_is_caught(tmp_path):
    """df108ef's planner (every unit from run.knife_pose()), as the negative control."""
    r = Z.lag_control(tmp_path, seeds=(0,), measured_start=True)["seed_0"]
    assert not r["same_commands_as_exact"]
    assert r["cmd_step_mm_max"] > STEP_MM_MAX or r["joint_speed_max_rad_s"] > SPEED_MAX
