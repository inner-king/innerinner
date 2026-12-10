# SPDX-License-Identifier: Apache-2.0
"""The base file's support footprint against the box the one-arm runner builds under the base (elrobot_onearm.check_base_footprint).

A replaced background is placed under the base file's counter_support.footprint_xy_m, and the runner builds the pedestal from
t2_runtime's constants. The pure checks run in any environment with numpy and scipy; the checks through the generator's main() need
the simfoundry environment (torch).
"""

import copy, os
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from onearm_generator_harness import Stop, run_to_environment
from test_onearm_elrobot_generator import SCENE, _argv
from test_onearm_scene_drive import base_file  # noqa: F401 - the base file of the ElRobot's candidate

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
import elrobot_onearm as E  # noqa: E402

GEN = REPO / "scripts" / "cutting" / "tofu_policy_episodes.py"
V9B3 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/v9b3_robot_base_20261130_220854.json'))
V9B3_SHA256 = "a06ee70a66a8538535742471e716ceadb497fb5977982cb1f9400a96833fb14d"
# research 1's v9b3 footprint, copied so the checks run where the file is not
V9B3_FOOTPRINT = [[-0.05, -0.0107], [0.05, -0.0107], [0.05, 0.0566], [-0.05, 0.0566]]


def _content(footprint=V9B3_FOOTPRINT):
    return {"counter_support": {"frame": "robot_base", "footprint_xy_m": copy.deepcopy(footprint)}}


def _moved(corner, mm, angle_deg=0.0):
    """v9b3's footprint with one point moved by ``mm`` in the direction ``angle_deg``."""
    foot = copy.deepcopy(V9B3_FOOTPRINT)
    a = math.radians(angle_deg)
    foot[corner][0] += 1e-3 * mm * math.cos(a)
    foot[corner][1] += 1e-3 * mm * math.sin(a)
    return foot


# ---- the pure check ----

def test_research_1s_footprint_passes_with_no_difference():
    record = E.check_base_footprint(_content())
    assert record["checked"] is True and record["result"] == "pass"
    assert record["max_diff_mm"] == pytest.approx(0.0, abs=1e-9)
    assert record["tol_mm"] == pytest.approx(1.0)
    assert record["box_base_xy_m"] == V9B3_FOOTPRINT
    assert "t2_runtime" in record["box_source"]


def test_research_1s_own_file_passes():
    if not V9B3.is_file():
        pytest.skip("research 1's v9b3 base file is not on this machine")
    base = E.load_base(V9B3)
    assert base["sha256"] == V9B3_SHA256
    assert E.check_base_footprint(base["content"])["max_diff_mm"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("corner", range(4))
@pytest.mark.parametrize("angle", [0.0, 90.0, 225.0])
def test_a_corner_2_mm_off_is_refused_and_0_5_mm_off_passes(corner, angle):
    with pytest.raises(E.BaseError, match=r"footprint_xy_m is 2\.00 mm from the box"):
        E.check_base_footprint(_content(_moved(corner, 2.0, angle)))
    record = E.check_base_footprint(_content(_moved(corner, 0.5, angle)))
    assert record["result"] == "pass" and record["max_diff_mm"] == pytest.approx(0.5, abs=1e-6)


def test_the_limit_is_1_mm_of_distance():
    E.check_base_footprint(_content(_moved(2, 0.99, 45.0)))
    with pytest.raises(E.BaseError):  # 0.71 mm on each axis, 1.01 mm of distance: the limit is the distance, not each coordinate
        E.check_base_footprint(_content(_moved(2, 1.01, 45.0)))


@pytest.mark.parametrize("order", [(1, 2, 3, 0), (2, 3, 0, 1), (3, 2, 1, 0), (0, 2, 1, 3)])
def test_the_points_order_does_not_matter(order):
    foot = [V9B3_FOOTPRINT[k] for k in order]
    assert E.check_base_footprint(_content(foot))["max_diff_mm"] == pytest.approx(0.0, abs=1e-9)


def test_two_points_on_one_corner_are_refused():
    foot = [V9B3_FOOTPRINT[k] for k in (0, 0, 2, 3)]  # every point is on a corner, and one corner has none
    with pytest.raises(E.BaseError, match="from the box"):
        E.check_base_footprint(_content(foot))


def test_a_box_of_another_size_is_refused():
    wider = [[x * 1.2, y] for x, y in V9B3_FOOTPRINT]
    with pytest.raises(E.BaseError, match=r"10\.00 mm"):
        E.check_base_footprint(_content(wider))


@pytest.mark.parametrize("foot", [V9B3_FOOTPRINT[:3], V9B3_FOOTPRINT + V9B3_FOOTPRINT[:1], [], [p + [0.0] for p in V9B3_FOOTPRINT],
                                  V9B3_FOOTPRINT[:3] + [[0.05]], V9B3_FOOTPRINT[:3] + [["a", "b"]],
                                  V9B3_FOOTPRINT[:3] + [[float("nan"), 0.0566]], None])
def test_a_footprint_that_is_not_4_finite_points_is_refused(foot):
    with pytest.raises(E.BaseError, match="4 points"):
        E.check_base_footprint(_content(foot))


@pytest.mark.parametrize("support, names", [
    (None, "robot_base"), ([], "robot_base"), ({"footprint_xy_m": V9B3_FOOTPRINT}, "robot_base"),
    ({"frame": "world", "footprint_xy_m": V9B3_FOOTPRINT}, "robot_base"), ({"frame": "robot_base"}, "4 points"),
])
def test_a_counter_support_that_cannot_be_compared_is_refused(support, names):
    with pytest.raises(E.BaseError, match=names):
        E.check_base_footprint({"counter_support": support})


def test_a_base_file_without_counter_support_passes_and_says_it_was_not_checked():
    record = E.check_base_footprint({"pos_m": [0, 0, 0]})
    assert record["checked"] is False and record["max_diff_mm"] is None
    assert record["result"] == "검사 안 함: counter_support 없음"


def test_the_box_compared_is_the_pedestal_the_runner_builds():
    """The corners in the record are the pedestal's own footprint (pedestal_spec), not a second copy of the numbers."""
    spec = E.pedestal_spec([0.0, 0.0, 0.1], 0.0)
    (x0, x1), (y0, y1) = spec["footprint_base_m"]["x"], spec["footprint_base_m"]["y"]
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    assert np.array_equal(np.array(E.check_base_footprint({})["box_base_xy_m"]), corners)


# ---- through the generator's main() ----

def _base_with(tmp_path, base, footprint=None, name="base.json"):
    """The candidate's base file, with a counter_support of this footprint (none when footprint is None)."""
    doc = json.loads(Path(base).read_text())
    doc.pop("counter_support", None)
    if footprint is not None:
        doc.update(_content(footprint))
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _run(tmp_path, base, built):
    def environment(configs):
        built.append(configs)
        raise Stop()

    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base))
    return run_to_environment(GEN, argv, name="gen_footprint", environment=environment)


@pytest.fixture(scope="module")
def needs_the_generator():
    """Named before base_file in each test: that fixture runs the generator, so the skip must come first."""
    pytest.importorskip("torch")  # the generator's solver module: the simfoundry environment
    if not SCENE.is_dir():
        pytest.skip("the scene of the source run is not on this machine")


@pytest.mark.parametrize("footprint", [_moved(1, 2.0), V9B3_FOOTPRINT[:3]], ids=["2mm", "3points"])
def test_the_generator_refuses_the_footprint_before_the_environment(tmp_path, needs_the_generator, base_file, capsys, footprint):
    built = []
    with pytest.raises(SystemExit) as err:
        _run(tmp_path, _base_with(tmp_path, base_file, footprint), built)
    assert err.value.code == 2  # the parser's refusal
    assert built == []
    assert not (tmp_path / "out").exists()  # refused before the output folder, which main() makes ahead of the simulator's imports
    assert "counter_support.footprint_xy_m" in capsys.readouterr().err


@pytest.mark.parametrize("footprint", [V9B3_FOOTPRINT, _moved(1, 0.5), None], ids=["v9b3", "0.5mm", "none"])
def test_the_generator_goes_on_to_the_environment(tmp_path, needs_the_generator, base_file, footprint):
    built = []
    _run(tmp_path, _base_with(tmp_path, base_file, footprint), built)
    assert len(built) == 1


@pytest.mark.parametrize("footprint, checked, result, diff", [
    (_moved(3, 0.5), True, "pass", 0.5),
    (None, False, "검사 안 함: counter_support 없음", None),
], ids=["checked", "no-counter-support"])
def test_setup_json_keeps_the_result(tmp_path, needs_the_generator, base_file, footprint, checked, result, diff):
    import onearm_stub_env as OS

    base = _base_with(tmp_path, base_file, footprint)
    argv = _argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base), "--seeds", "0", "1")
    cap = OS.run_to_episode(argv, name="gen_footprint_episode")
    assert cap["episode"] is not None
    setup = json.loads((tmp_path / "out" / "setup.json").read_text(encoding="utf-8"))
    record = setup["robot_files"]["footprint_check"]
    assert record["checked"] is checked and record["result"] == result
    assert record["max_diff_mm"] == (None if diff is None else pytest.approx(diff, abs=1e-6))
    assert record["tol_mm"] == pytest.approx(1.0) and record["box_base_xy_m"] == V9B3_FOOTPRINT
    assert record["box_source"] == E.PEDESTAL_SOURCE
    assert cap["episode"]["robot_files"]["footprint_check"] == record
