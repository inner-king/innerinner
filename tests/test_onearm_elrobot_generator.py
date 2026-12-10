# SPDX-License-Identifier: Apache-2.0
"""The one-arm generator's ElRobot path, up to the environment it builds (CPU, through the harness).

What is checked: the robot entry the environment is built with (the no-knife v3 USD, the proprioception only, no scene robot), the knife's USD
(the pinned v4 knife), the solver's knife (T2_KNIFE, never the chef knife), the base's placement from its file, the placement check (q_home0
is the rule's answer for the generator's own nominal home0), and the refusals that stop the run before the simulator starts. The rest of the
ElRobot episode (the attach, the knife's frames in the loop, the record) runs on the simulator and is checked by the pure tests and by the
record test.

The base placement used here is research 3's candidate for this scene (tools/path_check_v2 on the lidar_kitchen_full_lidar scene, phi 0,
d 0.20 m from the knife path's centre, h 0.15 m above the board top, base z 0.161 m; its joint margin is 0.358 rad). Its q_home0 is the inverse
kinematics answer for the generator's home0, computed here by plan_joints; the check then accepts it, which is the path under test.
"""

import json, os
import sys
from pathlib import Path

import numpy as np
import pytest

from onearm_generator_harness import BASE_DICE, run_to_environment

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
import elrobot_onearm as E  # noqa: E402
from t2_asset_guard import ROBOT_PINS  # noqa: E402

GEN = REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar'))
PHOTO = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/kitchen_full_f20293.png'))
# research 3's candidate (11-28, the lidar scene; phi 0, d 0.20, h 0.15): the placement rule's output, as given
CANDIDATE_POS = [-0.35007425677335935, 0.042647468103245656, 0.1610437211889468]
CANDIDATE_YAW = -1.887936690697693
LIFT = 0.05
ZEROS_POSTURE = [0.0] * 7


def _argv(out, *extra, knife="v4_handmade", floor=0, sky="og"):
    """The one-arm generator's arguments. An ElRobot run names its knife (the runner has no default): ``knife`` is that name, here by
    default the v4 knife the plain tests run; None leaves --knife out (the test of its refusal). ``floor``: --floor-plane-visible (0, the
    demonstrations' from 12-03; None leaves it out). ``sky``: --skybox (og, the unchanged sky; None leaves it out)."""
    extra = list(extra)
    if knife is not None and "--robot" in extra and extra[extra.index("--robot") + 1] == "elrobot" and "--knife" not in extra:
        extra += ["--knife", knife]
    if "--robot" in extra and extra[extra.index("--robot") + 1] == "elrobot" and "--floor-plane-visible" not in extra and floor is not None:
        extra += ["--floor-plane-visible", str(floor)]
    if "--robot" in extra and extra[extra.index("--robot") + 1] == "elrobot" and "--skybox" not in extra and sky is not None:
        extra += ["--skybox", sky]
    return ["--mode", "expert", "--seeds", "0", "2", "--dx", "4.0e-3", "--robot-standoff", "0.60", "--robot-side", "stage14",
            "--food-on-board", "--level-board", "--food-height", "0.03", "--fit-support", "tray", "--clear",
            "--scene", str(SCENE), "--photo", str(PHOTO), "--visual-background", "none", "--out", str(out), *extra]


def _home0_probe(tmp, mp):
    """The generator's nominal home0, recorded from its own check call (a base file that is refused records it)."""
    seen = {}
    real = E.check_home0

    def record(base, home0, **kw):
        seen["home0"] = np.array(home0, dtype=float)
        return real(base, home0, **kw)

    mp.setattr(E, "check_home0", record)
    dummy = tmp / "dummy.json"
    dummy.write_text(json.dumps({"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW, "q_home0": ZEROS_POSTURE, "lift_m": LIFT,
                                 "dice": dict(BASE_DICE)}),
                     encoding="utf-8")
    with pytest.raises(SystemExit):
        run_to_environment(GEN, _argv(tmp / "out", "--robot", "elrobot", "--robot-base-json", str(dummy)), name="gen_home0_probe")
    return seen["home0"]


@pytest.fixture(scope="module")
def needs_scene_module():
    if not SCENE.is_dir() or not PHOTO.is_file():
        pytest.skip("the scene and photo of the source run are not on this machine")


@pytest.fixture(scope="module")
def accepted_base(tmp_path_factory, needs_scene_module):
    """The base file of research 3's candidate, with q_home0 = the inverse kinematics answer for the generator's own home0."""
    tmp = tmp_path_factory.mktemp("accepted")
    with pytest.MonkeyPatch.context() as mp:
        home0 = _home0_probe(tmp, mp)
    out = E.plan_joints(home0[None], CANDIDATE_POS, CANDIDATE_YAW, np.zeros(7))
    assert out["residual_mm"][0] < 0.05, "the candidate's placement misses the generator's home0 by more than 0.05 mm (the test's premise)"
    path = tmp / "accepted_base.json"
    path.write_text(json.dumps({"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW, "q_home0": out["q"][0].tolist(), "lift_m": LIFT,
                                "note": "research 3's candidate (phi 0, d 0.20, h 0.15); q_home0 = IK of the generator's home0",
                                "dice": dict(BASE_DICE)}),
                    encoding="utf-8")
    return path


@pytest.fixture
def base_file(accepted_base):
    return accepted_base


@pytest.fixture
def run_el(tmp_path, base_file, needs_scene_module):
    return run_to_environment(GEN, _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)), name="gen_el_test")


def test_the_environment_gets_the_elrobot_entry_on_the_pinned_v3_usd_and_no_scene_robot(run_el):
    cfg = run_el["configs"]
    assert cfg["scene"]["include_robots"] is False
    (robot,) = cfg["robots"]
    assert robot["type"] == "ElRobot" and robot["usd_path"] == ROBOT_PINS["usd_no_knife"][0]
    assert robot["obs_modalities"] == ["proprio"] and robot["action_normalize"] is False and robot["self_collisions"] is True


def test_the_knife_is_the_pinned_v4_usd_and_the_solver_knife_is_t2(run_el):
    assert run_el["edit_calls"][0]["knife_usd"] == ROBOT_PINS["knife_usd"][0]
    assert run_el["solver_knives"][0] == E.T2_KNIFE
    assert run_el["solver_knives"][0].half_length == pytest.approx(0.08) and run_el["solver_knives"][0].belly_length == pytest.approx(0.064)


def test_the_robot_is_placed_where_its_file_says(run_el):
    call = run_el["edit_calls"][0]
    assert call["robot_pos"] == pytest.approx(CANDIDATE_POS) and call["robot_yaw"] == pytest.approx(CANDIDATE_YAW)


def test_the_scene_keeps_no_franka_and_the_elrobot_is_recorded_as_its_replacement(run_el):
    changes = run_el["edit_changes"]
    assert changes["robot"]["replaced_by"] == "elrobot"
    assert changes["robot"]["base_pos_m"] == pytest.approx(CANDIDATE_POS)


def test_the_elrobot_is_refused_without_its_base_file_before_the_simulator(tmp_path, needs_scene_module):
    with pytest.raises(SystemExit):
        run_to_environment(GEN, _argv(tmp_path / "out", "--robot", "elrobot"), name="gen_el_nobase")


def test_the_franka_is_refused_with_a_base_file(tmp_path, base_file, needs_scene_module):
    with pytest.raises(SystemExit):
        run_to_environment(GEN, _argv(tmp_path / "out", "--robot-base-json", str(base_file)), name="gen_fr_base")


def test_the_elrobot_runs_the_expert_stroke_or_the_dice_only(tmp_path, base_file, needs_scene_module, capsys):
    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file))
    argv[argv.index("expert")] = "policy"
    with pytest.raises(SystemExit):
        run_to_environment(GEN, argv, name="gen_el_policy")
    assert "runs the expert stroke or the dice: --mode expert or --mode dice" in capsys.readouterr().err  # the parser's refusal, not a later error


def test_a_base_file_without_its_turn_is_refused(tmp_path, needs_scene_module):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"pos_m": CANDIDATE_POS}), encoding="utf-8")
    with pytest.raises(SystemExit):  # the base file's error is the parser's: refused before the simulator
        run_to_environment(GEN, _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(bad)), name="gen_el_bad")


def test_a_posture_that_is_not_the_placement_answer_is_refused_before_the_simulator(tmp_path, needs_scene_module):
    not_the_answer = tmp_path / "zeros.json"
    not_the_answer.write_text(json.dumps({"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW, "q_home0": ZEROS_POSTURE, "lift_m": LIFT,
                                          "dice": dict(BASE_DICE)}),
                              encoding="utf-8")
    with pytest.raises(SystemExit, match="misses the nominal home0"):
        run_to_environment(GEN, _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(not_the_answer)),
                           name="gen_el_zeros")


def _chef_knife_mutant(tmp_path):
    src = GEN.read_text(encoding="utf-8")
    old = 'knife=(CHEF_KNIFE if EO is None else EK.get(args.knife)["mpm"]["geometry"])'
    assert src.count(old) == 1
    mutant_dir = tmp_path / "mutant"
    mutant_dir.mkdir()
    (mutant_dir / "tofu_policy_episodes.py").write_text(src.replace(old, "knife=CHEF_KNIFE"), encoding="utf-8")
    return mutant_dir / "tofu_policy_episodes.py"


def test_a_chef_knife_in_the_solver_of_the_elrobot_is_caught_by_the_placement_check(tmp_path, base_file, needs_scene_module):
    """The chef-knife mutant moves the nominal home0 (its knife geometry differs), so the accepted placement answer no longer reproduces it:
    the check refuses the run before the simulator."""
    with pytest.raises(SystemExit, match="misses the nominal home0"):
        run_to_environment(_chef_knife_mutant(tmp_path), _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)),
                           name="gen_el_mut")


def test_a_chef_knife_in_the_solver_of_the_elrobot_is_caught_by_the_solver_knife_check(tmp_path, base_file, needs_scene_module,
                                                                                    monkeypatch):
    """With the placement check set aside, the solver's knife is the one the test looks at: the mutant's chef knife is not T2_KNIFE."""
    monkeypatch.setattr(E, "check_home0", lambda *a, **k: {"passed_by_this_fixture": True})
    run = run_to_environment(_chef_knife_mutant(tmp_path), _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)),
                             name="gen_el_mut2")
    assert run["solver_knives"][0] != E.T2_KNIFE  # caught: the solver would cut with the wrong blade
