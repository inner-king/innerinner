# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text and stub checks of the runner's visual penetration wiring (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code
lead's (b), design 5.24 and 5.25). No CPU test boots the runner, so the wiring is checked by its call sites and the order of its steps: the tofu
is read in the press's step function before the cut rule's step (so the cut step reads the box and the next step the pieces), the read happens
only in the episode's own steps, the record is over the P2b window with the STL shells and the top variant's planned steps, and the json and the
npz names are fixed. The transition itself is checked with a stub sequence of the runner's states through tofu_record.visual_bodies_by_step."""

import sys
from pathlib import Path

import numpy as np

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import tofu_bolster as tb  # noqa: E402
import tofu_record as tr  # noqa: E402

SIZE = (0.096315, 0.091836, 0.030)
# the cut of crash check 4, the fields the transition needs (tofu_crashchecks/_crashcheck_4/episode.json, cut_log[0])
CUT = {
    "plane_origin": [-0.03328492896542179, 0.1752207646001212, -0.009610442241287254],
    "plane_normal": [-0.008946586271686815, -0.9999505651589622, -0.004338874549364689],
    "half_gap_m": 0.0015999999940395355,
    "parent_pos": [0.018666435033082962, 0.15172581374645233, -0.04499940574169159],
    "parent_quat": [-3.801271304837428e-06, 6.706062549710623e-08, 0.7036780118942261, 0.7105190753936768],
    "parent_scale": [1.0, 1.0, 1.0],
    "pieces": ["half_tofu_box_0", "half_tofu_box_1"],
}


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def _physics_step_body(src):
    start = src.index("    def physics_step(tgt, sink=None):")
    end = src.index("\n    def ", start + 10)
    return src[start:end]


def test_the_tofu_is_read_in_the_press_step_before_the_cut_rule_steps_so_the_cut_step_reads_the_box():
    body = _physics_step_body(_src())
    step = body.index("og.sim.step_physics()")
    read = body.index("geom = press_step_geom()")
    rule_step = body.index("scene.transition_rule_api.step()")
    assert step < read < rule_step


def test_the_tofu_state_is_read_only_in_the_episodes_own_steps_and_named_when_it_fails():
    src = _src()
    assert "def tofu_state_now():" in src
    assert '"tofu_state_step"' in src
    assert 'if knife_log_state["recording"] else None' in src
    assert '"tofu": tofu_state' in src  # the step's record carries the tofu state into geom_steps


def test_the_visual_record_is_over_the_p2b_window_with_the_stl_shells_and_the_top_variant_plan():
    src = _src()
    begin = src.index("# --- 두부 전용 begin: visual penetration record ---")
    end = src.index("# --- 두부 전용 end: visual penetration record ---")
    block = src[begin:end]
    assert 'shape="stl"' in block and 'ExactClearance(' in block
    assert 'lab == "P2b"' in block  # the window starts at the press's first P2b tick
    assert 'press_plan["variants"]["top"]' in block
    assert "tofu_record.visual_gap_by_step(visual, gap_poses[\"left\"], gap_poses[\"right\"], bodies, window)" in block
    assert "tofu_record.visual_penetration_record(" in block
    assert '"visual_penetration", visual_block' in block  # the guard names the record's errors as visual_penetration
    assert 'rec["visual_gap_mm"]' in block and 'rec["visual_gap_link"]' in block  # the npz's per-tick arrays


def test_the_visual_block_sits_between_the_knife_records_and_the_episode_record():
    src = _src()
    knife_end = src.index("# --- 두부 전용 end: knife and board records ---")
    visual = src.index("# --- 두부 전용 begin: visual penetration record ---")
    episode = src.index("# --- 두부 전용 begin: episode record ---")
    assert knife_end < visual < episode  # the rec arrays it sets are taken by the episode record's arrays


def test_the_json_names_the_visual_record_and_its_basis():
    src = _src()
    assert 'meta["visual_penetration"] = (None if visual_out is None else' in src
    assert 'meta["visual_basis"] = {"shape": "stl", "knife": "left out"' in src
    assert '"hulls_sha256": None if visual_out is None else visual_out[3]' in src


def test_the_swap_step_of_each_cut_is_named_in_the_json_and_its_contacts_are_attributed_to_the_cut_step():
    src = _src()
    assert 'swap_steps_not_recorded = sum(1 for r in cut_rule.cut_log if "refused" not in r)' in src
    assert 'meta["swap_steps_not_recorded"] = swap_steps_not_recorded' in src
    assert '"swap_steps_not_recorded": swap_steps_not_recorded' in src  # also in visual_basis
    assert "attributed to the cut step's index" in src  # the knife contacts' note, beside meta["knife_contacts"]


def test_the_cut_step_reads_the_box_and_the_next_step_reads_the_pieces_with_no_gap():
    # the runner's states at a cut: the step of the cut is read before the rule's step, as the box; the next step, after the swap, as the two
    # pieces, created at the box's record pose, so their first measure is the cut's clip carried by the piece's own motion (here none yet)
    M_cut = tr.cut_pose_matrix(CUT)
    states = [{"box": M_cut}, {"pieces": CUT["pieces"], "mats": [M_cut, M_cut], "cut_count": 1}]
    bodies = tr.visual_bodies_by_step(states, CUT, SIZE)
    assert all(b is not None for b in bodies)  # no step of the transition is unmeasured
    assert bodies[0][0][0] == "tofu box"
    np.testing.assert_allclose(bodies[0][0][1], tb.tofu_vertices_world(CUT["parent_pos"], CUT["parent_quat"], SIZE), atol=1e-12)
    at_cut = tr.piece_points_at_cut(CUT, SIZE)
    assert [label for label, _ in bodies[1]] == CUT["pieces"]
    for (label, P), Q in zip(bodies[1], at_cut):
        np.testing.assert_allclose(P, Q, atol=1e-12)
