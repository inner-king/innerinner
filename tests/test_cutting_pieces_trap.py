# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The piece count after an unfinished cut. begin_cut bonds both halves of a later cut to the piece across an earlier, unfinished slit, and
piece_groups joins everything bonded across an unfinished cut: with parallel cuts the far pieces stay bonded to a slit they no longer touch
(research 2's replay, 12-02: 1 group for a strip that is physically 3). The real solver on the CPU, at coarse resolution, with the cuts begun
and no stepping (cut_complete is the test's, since completing a cut takes a physical stroke); and the reported count that does not follow
the pairs (scripts/cutting/dice_pieces_report.py). The solver itself is not changed."""

import sys
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))

import dice_pieces_report as DPR  # noqa: E402
from simfoundry.cutting.knife import KnifePose  # noqa: E402
from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402

DX = 4e-3
BLOCK = (0.064, 0.024, 0.016)  # long along x: parallel cuts across it
CONFIG = SimConfig(dx=DX, side_margin=0.012, top_margin=0.016)
ACROSS = -np.pi / 2.0  # the blade's plane is x = const
ALONG = 0.0  # the blade's plane is y = const


@pytest.fixture
def sim():
    return MPMCuttingSim(FIRM_TOFU, BLOCK, config=CONFIG, device="cpu")


class _Done:
    """Which cuts are through: the test's, in place of the stroke that would make them so."""

    def __init__(self, sim):
        self.cuts = set()
        sim.cut_complete = lambda c, x=None, piece=None: c in self.cuts


def _cut(sim, frac, yaw=ACROSS):
    """Begins a cut in the plane through the block at ``frac`` of its length (across) or width (along)."""
    c = 0.5 * (sim.block_min + sim.block_max)
    axis = 0 if yaw == ACROSS else 1
    origin = c.copy()
    origin[axis] = sim.block_min[axis] + frac * (sim.block_max[axis] - sim.block_min[axis])
    origin[2] = sim.block_max[2] + 0.004
    sim.set_knife(KnifePose(origin, yaw))
    return sim.begin_cut()


def _report(sim):
    done = [bool(sim.cut_complete(c)) for c in range(sim.n_cuts)]
    return DPR.pieces_report(sim.positions(), sim._cut_frames, done, expected_pieces=sim.n_cuts + 1)


def test_parallel_cuts_after_an_unfinished_one_are_one_group_in_the_solver_and_three_pieces_in_the_report(sim):
    """Cut 0 stays unfinished (A and the rest are bonded across its slit); cuts 1 and 2 are complete and parallel to it."""
    done = _Done(sim)
    _cut(sim, 0.25)
    _cut(sim, 0.5)
    done.cuts = {1}  # cut 1 is through before cut 2 begins
    _cut(sim, 0.75)
    done.cuts = {1, 2}
    assert sim.connected_pieces() == 1, "the trap: three physical pieces counted as one (cut 0's slit is bonded to pieces it does not touch)"
    report = _report(sim)
    assert report["pieces"] == 3 and report["pieces_over_tenth"] == 3 and report["complete_cuts"] == 2


def test_when_every_cut_is_through_the_solver_and_the_report_agree(sim):
    done = _Done(sim)
    _cut(sim, 0.25)
    done.cuts = {0}
    _cut(sim, 0.5)
    done.cuts = {0, 1}
    _cut(sim, 0.75)
    done.cuts = {0, 1, 2}
    assert sim.connected_pieces() == 4 and _report(sim)["pieces"] == 4


def test_a_crossing_cut_after_an_unfinished_one_is_over_bonded_too(sim):
    """Cut 0 (across) stays unfinished and cut 1 (along) is through. Physically the tofu is two halves, each held together by cut 0's slit.
    begin_cut's derived pairs also bond the half-pieces that only meet at a corner (the front-left to the back-right across the slit), so
    the solver's groups join the two halves: one. The crossing case is not the one the pairs are right for."""
    done = _Done(sim)
    _cut(sim, 0.5)
    _cut(sim, 0.5, yaw=ALONG)
    done.cuts = {1}
    assert sim.connected_pieces() == 1, "the trap"
    assert _report(sim)["pieces"] == 2


def test_with_no_cut_through_the_report_is_one_piece_and_with_none_begun_too(sim):
    done = _Done(sim)
    assert _report(sim)["pieces"] == 1
    _cut(sim, 0.5)
    assert done.cuts == set() and sim.connected_pieces() == 1 and _report(sim)["pieces"] == 1


# ---- the report on made-up particles ----

FRAME = (np.zeros(3), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))  # a plane x = 0


def _frame(x0):
    return (np.array([x0, 0.0, 0.0]),) + FRAME[1:]


def test_cells_are_the_sides_of_the_complete_planes_and_an_unfinished_plane_does_not_part_anything():
    x = np.array([[v, 0.0, 0.0] for v in (-3.0, -1.0, 1.0, 3.0)])
    frames = [_frame(-2.0), _frame(0.0), _frame(2.0)]
    assert list(DPR.piece_cells(x, frames, [True, True, True])) == [0, 1, 2, 3]
    assert list(DPR.piece_cells(x, frames, [False, True, False])) == [0, 0, 1, 1]
    assert list(DPR.piece_cells(x, frames, [False, False, False])) == [0, 0, 0, 0]


def test_a_crumb_under_a_tenth_of_an_ideal_piece_is_not_a_piece_in_the_over_tenth_count():
    x = np.array([[-1.0, 0.0, 0.0]] * 50 + [[1.0, 0.0, 0.0]] * 49 + [[3.0, 0.0, 0.0]])
    report = DPR.pieces_report(x, [_frame(0.0), _frame(2.0)], [True, True], expected_pieces=3)
    assert report["pieces"] == 3 and report["pieces_over_tenth"] == 2
    assert report["mass_ratio_to_ideal"] == [1.5, 1.47, 0.03]


def test_no_verdict_reads_the_reported_count():
    """dice_success is the runner's verdict. A pieces_report that disagrees with the dice block, either way, changes nothing in it."""
    from types import SimpleNamespace

    import elrobot_zcap_control as Z
    from onearm_generator_harness import load_generator

    gen = load_generator(Z.GEN, "gen_pieces_report")
    args = SimpleNamespace(max_hand_drift_deg=5.0, max_board_move_mm=2.0)
    o = {"held": True, "hand_drift_deg": 0.0, "board_moved_mm": 0.0}
    dz = {"all_cuts_complete": True, "pieces_over_tenth": 6, "expected_pieces": 6, "ratio_min": 0.8, "ratio_max": 1.2, "crumbs_mass_frac": 0.0,
          "escaped_frac": 0.0}
    for report in ({"pieces": 1, "pieces_over_tenth": 1}, {"pieces": 9, "pieces_over_tenth": 9}):
        assert gen.dice_success(o, {**dz, "pieces_report": report}, None, args) == gen.dice_success(o, dz, None, args) == (True, True)
    bad = {**dz, "pieces_over_tenth": 2}
    assert gen.dice_success(o, {**bad, "pieces_report": {"pieces_over_tenth": 6}}, None, args) == (False, False), "the dice block's count decides"
