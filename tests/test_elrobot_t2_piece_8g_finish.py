# SPDX-License-Identifier: Apache-2.0
"""Item 8g from the finish to the judge: the principal-axis thickness and the block height that the finish gives the record (11판 3h).

Why: the record's small-piece thickness and the block height come from the finish's readings (piece_facts and the solver block); the judge reads
them in item 8g. These checks run the finish on a fake solver that holds block particles (a box, the small piece, and a far piece), read the
record, and read item 8g from episode_verdict. Three cases:
* a block 50 mm high, a slice of 5 mm: the principal-axis thickness (5 mm) matches the slice, 8g PASS;
* a block 5 mm high, the slice 5 mm as thick as the block: the thinnest axis is the block's own height, 8g INCONCLUSIVE, thickness_axis_ambiguous;
* a block whose bounds cannot be read: no block height in the record, 8g INCONCLUSIVE, block_height_not_measured.
The mutants (the finish does not pass the principal-axis values; the block height is a constant; the finish does not pass the block) must each
fail the case that reads the value they change. The control is the unmutated finish in the same cases.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
TESTS = Path(__file__).resolve().parent
FINISH = TWOARM / "t2_finish.py"
sys.path[:0] = [str(TWOARM), str(TESTS)]

import t2_finish as FT  # noqa: E402
import t2_v1_judge as J  # noqa: E402
import test_elrobot_t2_finish as T  # noqa: E402
import test_elrobot_t2_run_assemble as RA  # noqa: E402


class BlockSolver(T.FakeSolver):
    """After one cut along y: the small piece is a 20 x 5 x 20 mm box (eight corners, 8 particles; its thinnest principal axis is y) and the other
    piece is twelve particles far off. The block's bounds are given by ``block_z_mm`` (z), or removed when ``bounds`` is False."""

    def __init__(self, block_z_mm=50.0, bounds=True):
        super().__init__()
        box = np.array([[x, y, z] for x in (0.0, 0.02) for y in (0.0, 0.005) for z in (0.0, 0.02)])
        far = np.array([[0.5 + 0.001 * i, 0.5, 0.5] for i in range(12)])
        self._x = np.vstack([far, box])
        self._groups = np.array([0] * 12 + [1] * 8)
        if bounds:
            self.block_min = np.zeros(3)
            self.block_max = np.array([0.1, 0.2, block_z_mm / 1e3])
        else:
            del self.block_min  # the finish's reading of the block fails; the record leaves the height out
            del self.block_max


def _finish_module_with(old, new):
    """t2_finish.py with one expression changed (a mutant), loaded as its own module with the same imports."""
    import types
    src = FINISH.read_text(encoding="utf-8")
    assert src.count(old) == 1, src.count(old)
    name = "t2_finish_8g_mutant"
    mod = types.ModuleType(name)
    mod.__file__ = str(FINISH)
    sys.modules[name] = mod
    exec(compile(src.replace(old, new), str(FINISH), "exec"), mod.__dict__)
    return mod


def _episode(solver, slice_mm, out_dir, finish=FT):
    inp = T.inputs(T.run_loop(), solver=solver, slice_thickness_mm=slice_mm)
    paths = finish.finish(inp, out_dir)
    ep = json.loads(Path(paths["episode_json"]).read_text(encoding="utf-8"))
    with np.load(paths["episode_npz"]) as z:
        arr = {name: z[name] for name in z.files}
    return ep, arr


def _item_8g(ep, arr):
    """The judge's item 8g row for the finish's episode (the other items are not the point here)."""
    refs = RA.references(arr, ep["v_cut_m_s"])
    if "cut_plane_solver_y_m" in ep:  # the reference is made on the episode's own cut plane (absent when the cut plane was not read)
        refs[J.speed_key(ep["v_cut_m_s"])]["plane_y_arg_m"] = ep["cut_plane_solver_y_m"]
    out = J.episode_verdict(ep, arr, refs, J.expected_constants(None), RA.EXPECTED_STEPS)
    return next(row for row in out["items"] if row["item"] == "8g")


# the mutants: each changes one expression in the finish
PCA_GIVEN = "cut[key] = None if pieces is None else pieces[key]"
BLOCK_HEIGHT = "1e3 * float(inp.solver.block_max[2] - inp.solver.block_min[2])"
BLOCK_PASSED = '"tick": tick, "record_errors": errors, "scene": scene, "block": block}'


def test_a_clean_block_gives_the_record_the_three_values_and_8g_passes(tmp_path):
    ep, arr = _episode(BlockSolver(block_z_mm=50.0), 5.0, tmp_path / "pass")
    assert ep["small_piece_pca_thickness_mm"] == pytest.approx(5.0, abs=1e-9)
    assert ep["small_piece_pca_axis_vs_ev_deg"] == pytest.approx(0.0, abs=1e-6)  # the box's thinnest axis is y, the blade normal
    assert ep["block_height_mm"] == pytest.approx(50.0, abs=1e-9)
    row = _item_8g(ep, arr)
    assert row["status"] == J.PASS, row


def test_a_block_no_thicker_than_the_slice_makes_8g_thickness_axis_ambiguous(tmp_path):
    ep, arr = _episode(BlockSolver(block_z_mm=5.0), 5.0, tmp_path / "ambiguous")
    assert ep["block_height_mm"] == pytest.approx(5.0, abs=1e-9)
    row = _item_8g(ep, arr)
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "thickness_axis_ambiguous", row


def test_a_block_whose_bounds_cannot_be_read_leaves_the_height_out_and_8g_says_so(tmp_path):
    ep, arr = _episode(BlockSolver(bounds=False), 5.0, tmp_path / "unread")
    assert "block_height_mm" not in ep
    assert ep["small_piece_pca_thickness_mm"] == pytest.approx(5.0, abs=1e-9)  # the principal-axis value does not need the block
    row = _item_8g(ep, arr)
    assert row["status"] == J.INCONCLUSIVE and row["reason"] == "block_height_not_measured", row


def test_a_finish_that_does_not_pass_the_principal_axis_values_is_caught(tmp_path):
    mutant = _finish_module_with(PCA_GIVEN, 'cut[key] = None if pieces is None or key.startswith("small_piece_pca") else pieces[key]')
    ep, arr = _episode(BlockSolver(block_z_mm=50.0), 5.0, tmp_path / "no_pca", finish=mutant)
    assert "small_piece_pca_thickness_mm" not in ep
    row = _item_8g(ep, arr)
    with pytest.raises(AssertionError):  # the PASS of the clean case, applied to the mutant, is red
        assert row["status"] == J.PASS, row
    assert row["reason"] == "pca_thickness_not_measured"


def test_a_block_height_that_is_a_constant_is_caught_by_the_ambiguous_case(tmp_path):
    mutant = _finish_module_with(BLOCK_HEIGHT, "30.0")
    ep, arr = _episode(BlockSolver(block_z_mm=5.0), 5.0, tmp_path / "const_amb", finish=mutant)
    assert ep["block_height_mm"] == pytest.approx(30.0, abs=1e-9)  # the constant, not the block's 5 mm
    row = _item_8g(ep, arr)
    with pytest.raises(AssertionError):  # the ambiguous case's reason, applied to the mutant, is red
        assert row["reason"] == "thickness_axis_ambiguous", row


def test_a_block_height_that_is_a_constant_is_caught_by_the_unread_case(tmp_path):
    mutant = _finish_module_with(BLOCK_HEIGHT, "30.0")
    ep, arr = _episode(BlockSolver(bounds=False), 5.0, tmp_path / "const_unread", finish=mutant)
    row = _item_8g(ep, arr)
    with pytest.raises(AssertionError):
        assert row["reason"] == "block_height_not_measured", row


def test_a_finish_that_does_not_pass_the_block_is_caught(tmp_path):
    mutant = _finish_module_with(BLOCK_PASSED, '"tick": tick, "record_errors": errors, "scene": scene}')
    ep, arr = _episode(BlockSolver(block_z_mm=50.0), 5.0, tmp_path / "no_block", finish=mutant)
    assert "block_height_mm" not in ep
    row = _item_8g(ep, arr)
    with pytest.raises(AssertionError):
        assert row["status"] == J.PASS, row
    assert row["reason"] == "block_height_not_measured"
