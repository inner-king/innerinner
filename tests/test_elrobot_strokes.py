# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The knife strokes of an ElRobot episode (elrobot_strokes.py, the outcome's knife_strokes): the pure function on made-up steps, and the
stub dice episode's record against research 2's own strokes2.py on the same arrays (the oracle the formula comes from)."""

import importlib.util, os
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests"), str(REPO / "scripts" / "cutting")]

import elrobot_strokes as ES  # noqa: E402

STROKES2 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/train_prep_research2/franka_diag/strokes2.py'))
BLOCK = [0.0, 0.0, 0.02, 0.0, 0.10, 0.08, 0.04]  # centre z 0.02, 0.04 tall: bottom 0, top 0.04
TOP = 0.04


def _rows(edge, n_cuts=None, force=None):
    n = len(edge)
    return [{"t": 0.01 * k, "fx": 0.0, "fy": 0.0, "fz": 0.0 if force is None else force[k], "edge_z": e,
             "n_cuts": 0 if n_cuts is None else n_cuts[k]} for k, e in enumerate(edge)]


def _poses(n, origin=(0.0, 0.01, 0.1), normal_axis=1):
    """The command's pose at each step: a knife whose y axis (the blade-plane normal) is the world ``normal_axis`` direction and whose
    origin sits at ``origin``; the knife in the hand is the identity."""
    pose = np.eye(4)
    pose[:3, 3] = origin
    if normal_axis == 0:  # y axis -> world x
        pose[:3, :3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    return np.repeat(pose[None], n, axis=0)


def _strokes(edge, **kw):
    cut_complete = kw.pop("cut_complete", [])
    rows = _rows(edge, kw.pop("n_cuts", None), kw.pop("force", None))
    return ES.knife_strokes(rows, _poses(len(rows), **kw), np.eye(4), BLOCK, cut_complete)


UP, DOWN = TOP + 0.02, TOP - 0.015


def test_a_dip_below_the_top_after_being_8_mm_above_it_is_a_stroke_and_its_lowest_step_is_the_bottom():
    (s,) = _strokes([UP, UP, 0.03, DOWN, 0.02, 0.03, UP, UP])
    assert s["t"] == pytest.approx(0.04) and s["bottom_mm"] == pytest.approx(20.0)  # edge 0.02 above the block's bottom face
    assert set(s) == {"t", "bottom_mm", "at_mm", "axis", "max_force_n", "cut", "complete"}


def test_a_knife_that_never_rose_8_mm_above_the_top_makes_no_stroke_and_a_second_stroke_needs_a_new_rise():
    assert _strokes([TOP + 0.007, 0.03, 0.02, TOP + 0.007, 0.03]) == []
    assert _strokes([0.03, 0.02, 0.03]) == [], "never armed"
    two = _strokes([UP, 0.02, 0.03, TOP + 0.005, 0.01, UP, 0.0, UP])
    assert len(two) == 2 and [s["bottom_mm"] for s in two] == [pytest.approx(10.0), pytest.approx(0.0)]
    assert len(_strokes([UP, 0.02, 0.03, TOP + 0.005, 0.01, TOP + 0.005])) == 1, "the edge did not rise 8 mm between: one stretch"


def test_nan_edge_steps_are_skipped():
    (s,) = _strokes([UP, np.nan, 0.03, np.nan, 0.02, UP])
    assert s["bottom_mm"] == pytest.approx(20.0)


def test_the_force_is_the_largest_on_the_stretch_and_not_outside_it():
    edge = [UP, 0.03, 0.02, 0.03, UP, UP]
    (s,) = _strokes(edge, force=[9.0, 1.0, 3.5, 2.0, 7.0, 8.0])
    assert s["max_force_n"] == pytest.approx(3.5)


@pytest.mark.parametrize("axis, origin, want", [(1, (0.0, 0.01, 0.1), 0.01 + 0.04), (0, (0.02, 0.0, 0.1), 0.02 + 0.05)])
def test_the_place_is_along_the_axis_the_blade_cuts_across_from_the_blocks_min_edge(axis, origin, want):
    """The blade-plane normal is the knife's y axis: along y (axis 1, the block's 0.08 wide side) or x (axis 0, 0.10)."""
    (s,) = _strokes([UP, 0.02, UP], origin=origin, normal_axis=axis)
    assert s["axis"] == axis and s["at_mm"] == pytest.approx(1e3 * want, abs=0.01)


def test_the_block_axes_turn_with_its_yaw():
    block = list(BLOCK)
    block[3] = np.pi / 2  # the block's own x is world y
    rows = _rows([UP, 0.02, UP])
    (s,) = ES.knife_strokes(rows, _poses(3, origin=(0.0, 0.03, 0.1), normal_axis=1), np.eye(4), block, [])
    assert s["axis"] == 0 and s["at_mm"] == pytest.approx(1e3 * (0.03 + 0.05))


def test_the_cut_that_began_in_the_stretch_is_the_one_whose_completion_is_recorded():
    edge = [UP, 0.03, 0.02, UP, 0.03, 0.01, UP, 0.03, 0.02, UP]
    begun = [0, 0, 1, 1, 1, 2, 2, 2, 2, 2]  # cuts begin in the first stroke and in the second; the third has none
    first, second, third = _strokes(edge, n_cuts=begun, cut_complete=[True, False])
    assert (first["cut"], first["complete"]) == (0, True) and (second["cut"], second["complete"]) == (1, False)
    assert third["cut"] is None and third["complete"] is False, "a dip that began no cut"


def test_a_cut_begun_at_the_first_step_is_attributed_to_its_stroke():
    (s,) = _strokes([UP, 0.02, UP], n_cuts=[0, 1, 1], cut_complete=[True])
    assert s["cut"] == 0 and s["complete"] is True


def test_no_steps_no_strokes():
    assert ES.knife_strokes([], np.zeros((0, 4, 4)), np.eye(4), BLOCK, []) == []


# ---- the stub dice episode, against research 2's strokes2.py ----

@pytest.fixture(scope="module")
def stub_episode(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("warp")
    import elrobot_zcap_control as Z
    import onearm_stub_env as SE
    import test_elrobot_dice_stub_episode as STUB

    if not (Z.available() and STUB.CAM.is_file()):
        pytest.skip("the v8a files, the boardfit scene or the camera are not here")
    tmp = tmp_path_factory.mktemp("strokes")
    with pytest.MonkeyPatch.context() as mp:
        STUB.no_self_eye_bar.__wrapped__(mp)
        STUB.tracker_calls.__wrapped__(mp)
        argv = Z.argv(tmp / "out", seeds=(0, 1)) + ["--top-camera", str(STUB.CAM), "--cameras", "top,wrist"]
        SE.run_to_episode(argv, name="gen_strokes")
    return tmp / "out"


def test_the_dice_episode_records_its_strokes_and_they_are_strokes2s(stub_episode):
    if not STROKES2.is_file():
        pytest.skip("research 2's strokes2.py is not on this machine")
    info = json.loads((stub_episode / "ep_00000.json").read_text())
    got = info["outcome"]["knife_strokes"]
    spec = importlib.util.spec_from_file_location("strokes2", STROKES2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    want = mod.analyse(stub_episode / "ep_00000.npz", stub_episode / "ep_00000.json")["strokes"]
    assert len(got) >= 1, "the premise: the stub's knife makes strokes"
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g["axis"] == w["axis"] and g["t"] == pytest.approx(w["t"], abs=0.006)
        assert g["bottom_mm"] == pytest.approx(w["bottom_above_tofu_bottom_mm"], abs=0.06)
        assert g["at_mm"] == pytest.approx(w["at_mm"], abs=0.06) and g["max_force_n"] == pytest.approx(w["max_force_n"], abs=0.006)
        assert g["cut"] is None and g["complete"] is False, "the stub solver does not cut"
    report = info["outcome"]["dice"]["pieces_report"]
    assert report["pieces"] == 2 and report["complete_cuts"] == 1, "the stub: one complete cut across the block's middle, two pieces"
    assert report["method"].startswith("cells of the complete cuts' planes")
