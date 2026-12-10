# SPDX-License-Identifier: Apache-2.0
"""The board against the scene after the robot's preparation: a board the environment's load moved is refused.

The check before the preparation compares the props with their poses after the load, so a board pushed while the environment loads is in
both sides of that comparison. The check here compares the board with its pose in the scene dict (the registry the generator writes), with
the two-arm runner's tolerances (1 mm, 0.1 deg). The other props are recorded against the scene, not refused (they may settle a little).

What is checked on the stub environment (tests/onearm_stub_env.py): the control's board is the scene's (setup.json, elrobot.board_vs_scene),
and the props are recorded (elrobot.props_vs_scene); a board the load moves 5 mm is refused before the episode; a board moved 0.5 mm passes;
and the mutant that removes the comparison lets the 5 mm board through, so the refusal is what the comparison does.
"""

import sys
from pathlib import Path

import pytest

from onearm_stub_env import GEN, run_to_episode
from test_onearm_elrobot_generator import _argv
from test_onearm_scene_drive import base_file  # noqa: F401 - the base file of the candidate

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
BOARD_MODEL = "ysnvwn"  # the scene's cutting board (iter_1): its model id in the scene dict


def _argv_one_episode(out, base):
    a = _argv(out, "--robot", "elrobot", "--robot-base-json", str(base))
    a[a.index("--seeds") + 2] = "1"
    return a


@pytest.fixture(scope="module")
def control(tmp_path_factory, base_file):
    return run_to_episode(_argv_one_episode(tmp_path_factory.mktemp("board_control"), base_file), name="gen_board_control")


def test_the_control_board_stands_where_the_scene_puts_it_and_the_props_are_recorded(control):
    el = control["setup"]["elrobot"]
    bvs = el["board_vs_scene"]
    assert bvs["ok"] and bvs["diff_mm"] < 1e-3 and bvs["diff_deg"] < 1e-3, bvs
    assert bvs["tolerance"] == {"pos_mm": 1.0, "angle_deg": 0.1}
    props = el["props_vs_scene"]
    assert props and all(v["diff_mm"] < 1.0 and v["diff_deg"] < 0.1 for v in props.values()), props
    assert "robot0" not in props and "knife" not in props  # the robot and the knife are not props here


def test_a_board_moved_five_millimetres_by_the_load_is_refused(tmp_path, base_file):
    with pytest.raises(SystemExit, match=r"the board is 5\.000 mm and 0\.000 deg from its pose in the scene"):
        run_to_episode(_argv_one_episode(tmp_path / "out", base_file), name="gen_board_5mm", load_shift=(BOARD_MODEL, [0.005, 0.0, 0.0]))


def test_a_board_moved_half_a_millimetre_by_the_load_passes_the_control(tmp_path, base_file):
    cap = run_to_episode(_argv_one_episode(tmp_path / "out", base_file), name="gen_board_half_mm",
                         load_shift=(BOARD_MODEL, [0.0005, 0.0, 0.0]))
    bvs = cap["setup"]["elrobot"]["board_vs_scene"]
    assert bvs["ok"] and abs(bvs["diff_mm"] - 0.5) < 1e-3, bvs
    assert cap["episode"] is not None  # the run goes on to the episode


def _generator_without_the_board_comparison(tmp_path):
    src = GEN.read_text(encoding="utf-8")
    old = 'prep["board_vs_scene"] = EO.check_board_on_scene(board, registry[fitted.board.name]["root_link"])'
    assert src.count(old) == 1, "the comparison's line is not unique in the generator"
    d = tmp_path / "mutant"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "tofu_policy_episodes.py"
    p.write_text(src.replace(old, 'prep["board_vs_scene"] = {"ok": True}'), encoding="utf-8")
    return p


def test_the_mutant_without_the_board_comparison_lets_five_millimetres_through(tmp_path, base_file):
    """The mutant removes the comparison: the refusal test above fails on it, so the comparison is what catches the moved board."""
    cap = run_to_episode(_argv_one_episode(tmp_path / "out", base_file), generator_path=_generator_without_the_board_comparison(tmp_path),
                         name="gen_board_mutant", load_shift=(BOARD_MODEL, [0.005, 0.0, 0.0]))
    assert cap["episode"] is not None  # the mutant runs on with the board 5 mm off its scene pose
