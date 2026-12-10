# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The pedestal in the ElRobot dice's knife plan as its box (placement rule v9b 1), on the CPU.

elrobot_onearm.pedestal_box_entry is the pedestal_spec box as a dice_box_obstacle entry (its world AABB is larger than the box when the base
is yawed), and tofu_policy_episodes.dice_clearance measures an obstacle list holding a box entry with the rule's box-aware clearance
(dice_box_obstacle.make_dice_clearance with the hand points). Without that branch a box entry reaches elrobot_hand's AABB loop: the
mutant must fail.
"""

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting")]

import dice_box_obstacle as DB  # noqa: E402
import elrobot_hand as EH  # noqa: E402
import elrobot_onearm as EO  # noqa: E402
import tofu_policy_episodes as G  # noqa: E402
from simfoundry.cutting.knife import CHEF_KNIFE  # noqa: E402

POS = [-0.2759613481424469, -0.17957445768112706, 0.0853]  # the v9b3 base (v9b3_robot_base_20261130_220854.json)
YAW = -0.18364014726046474


def _sim():
    return types.SimpleNamespace(knife_geometry=CHEF_KNIFE, board_z=0.0105,
                                 block_min=np.array([-0.05, -0.05, 0.0105]), block_max=np.array([0.05, 0.05, 0.05]))


def test_the_box_entry_is_the_pedestal_spec_box():
    name, lo_w, hi_w, box = EO.pedestal_box_entry(POS, YAW)
    spec = EO.pedestal_spec(POS, YAW)
    assert name == EO.PEDESTAL_NAME
    centre_b = 0.5 * (box["lo"] + box["hi"])
    centre_w = box["T"][:3, :3] @ centre_b + box["T"][:3, 3]
    assert np.allclose(centre_w, spec["centre_m"], atol=1e-12)
    assert np.allclose(box["hi"] - box["lo"], spec["size_m"], atol=1e-12)
    assert math.atan2(box["T"][1, 0], box["T"][0, 0]) == pytest.approx(spec["yaw_rad"], abs=1e-12)
    # a yawed box: its world AABB is larger than its own extent in x and y
    assert (hi_w - lo_w)[0] > spec["size_m"][0] + 1e-3 and (hi_w - lo_w)[1] > spec["size_m"][1] + 1e-3


def test_no_box_when_the_base_sits_on_the_table():
    assert EO.pedestal_box_entry([0.0, 0.0, 0.0], YAW) is None


def test_a_box_entry_is_measured_by_the_rules_box_clearance(monkeypatch):
    points = EH.load_points()[0]
    monkeypatch.setitem(G.DICE_HAND, "points", points)
    monkeypatch.setitem(G.DICE_HAND, "box_clearance", DB.make_dice_clearance(points))
    sim = _sim()
    W = np.eye(4)
    W[:3, 3] = [-0.14, 0.01, 0.0]
    obstacles = [("prop", np.array([0.2, 0.2, 0.0]), np.array([0.3, 0.3, 0.1])), EO.pedestal_box_entry(POS, YAW)]
    got = G.dice_clearance(W, sim, (0.0, 0.0), 0.3, 0.0, obstacles)
    assert got == DB.make_dice_clearance(points)(W, sim, (0.0, 0.0), 0.3, 0.0, obstacles)
    # an AABB-only list stays elrobot_hand's clearance
    aabb = obstacles[:1]
    assert G.dice_clearance(W, sim, (0.0, 0.0), 0.3, 0.0, aabb) == EH.clearance_with_hand(W, CHEF_KNIFE, 0.0105, (0.0, 0.0), 0.3, 0.0, aabb,
                                                                                              points)


def test_the_mutant_without_the_box_branch_fails(tmp_path, monkeypatch):
    src = (ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
    old = '    if DICE_HAND["points"] is not None and any(len(ob) == 4 for ob in obstacles):'
    assert src.count(old) == 1
    path = tmp_path / "tofu_policy_episodes_nobox.py"
    path.write_text(src.replace(old, "    if False:"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("tofu_policy_episodes_nobox", path)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    points = EH.load_points()[0]
    monkeypatch.setitem(mut.DICE_HAND, "points", points)
    monkeypatch.setitem(mut.DICE_HAND, "box_clearance", DB.make_dice_clearance(points))
    with pytest.raises(ValueError):  # elrobot_hand unpacks (name, lo, hi): a box entry has four items
        mut.dice_clearance(np.eye(4), _sim(), (0.0, 0.0), 0.3, 0.0, [EO.pedestal_box_entry(POS, YAW)])
