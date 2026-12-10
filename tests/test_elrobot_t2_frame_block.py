# SPDX-License-Identifier: Apache-2.0
"""The solver frame (t2_runtime.solver_frame) with the solver block (t2_mpm_tofu.TOFU_BLOCK_UVH_M) on the pinned kitchen layout.

The layout is in the rig's frame (z = 0 at the pedestals' top; the board's top at -0.06 m), so the frame is given the rig board top, not
the kitchen's P3 value (BOARD_TOP_P3_KITCHEN_M, which belongs to the kitchen frame). The checks: the tofu's four bottom corners map onto
the block's bottom corners; the press point lands where the layout puts it in the tofu's own frame, on the block's top face; the plate's
footprint lies on the top face; and the wrong board top (the P3 value in the rig frame) is a 71 mm error that this test shows.
"""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_knife_geometry as G  # noqa: E402
import t2_layout as L  # noqa: E402
import t2_mpm_tofu as M  # noqa: E402
import t2_runtime as R  # noqa: E402

TOL_M = 5e-5  # 0.05 mm: the layout's size is 0.036 mm (u) and 0.015 mm (v) off the block


def _layout():
    if not L.LAYOUT.exists():
        pytest.skip("the pinned kitchen layout is not on this machine")
    return json.loads(L.LAYOUT.read_text())


@pytest.fixture(scope="module")
def solver():
    return M.make_solver(G.T2_KNIFE, "cpu")


def _tofu_corners(t, z):
    """The tofu's four corners at height z, in the rig frame (u along the blade, v along the slices, turned by its yaw)."""
    c = np.asarray(t["centre_world_m"], dtype=float)
    yaw = math.radians(t["yaw_deg"])
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    half_u, half_v = t["size_m"]["u_along_blade"] / 2, t["size_m"]["v_along_slices"] / 2
    return np.array([[*(c[:2] + su * half_u * u[:2] + sv * half_v * v[:2]), z] for su in (-1.0, 1.0) for sv in (-1.0, 1.0)])


def _frame(layout, solver):
    t = layout["tofu"]
    board_top = layout["t2_candidate"]["board_top_z_rig_m"]
    return R.solver_frame(t["centre_world_m"], math.radians(t["yaw_deg"]), M.TOFU_BLOCK_UVH_M, solver.block_min, board_top_w=board_top), \
        board_top


def test_the_layout_tofu_stands_on_the_rig_board_top():
    layout = _layout()
    t = layout["tofu"]
    bottom = t["top_z_m"] - t["size_m"]["z"]
    assert bottom == pytest.approx(layout["t2_candidate"]["board_top_z_rig_m"], abs=1e-9)


def _posed(layout, yaw_deg):
    """The layout turned about its tofu's centre by yaw_deg: the tofu's yaw and the press point move together."""
    lay = copy.deepcopy(layout)
    t = lay["tofu"]
    c = np.asarray(t["centre_world_m"], dtype=float)
    th = math.radians(yaw_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    press = np.asarray(lay["left_press"]["press_point_world_m"], dtype=float)
    lay["left_press"]["press_point_world_m"] = [*(c[:2] + R @ (press[:2] - c[:2])), press[2]]
    t["yaw_deg"] = float(yaw_deg)
    return lay


@pytest.mark.parametrize("yaw_deg", [0.0, 10.0, -10.0])
def test_the_tofu_bottom_corners_map_onto_the_block_bottom_corners(solver, yaw_deg):
    layout = _posed(_layout(), yaw_deg)
    S, board_top = _frame(layout, solver)
    F = M.Frame(S)
    bottom = _tofu_corners(layout["tofu"], board_top)
    got = F.to_solver(bottom)
    lo, hi = np.asarray(solver.block_min), np.asarray(solver.block_max)
    want = np.array([[x, y, lo[2]] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    # each mapped corner is within the tolerance of some block corner, and every block corner is taken once
    dist = np.linalg.norm(got[:, None, :] - want[None, :, :], axis=2)
    assert float(np.max(dist.min(axis=1))) < TOL_M, dist.min(axis=1)
    assert sorted(dist.argmin(axis=1).tolist()) == [0, 1, 2, 3]


@pytest.mark.parametrize("yaw_deg", [0.0, 10.0, -10.0])
def test_the_tofu_top_corners_map_onto_the_block_top_face(solver, yaw_deg):
    layout = _posed(_layout(), yaw_deg)
    S, board_top = _frame(layout, solver)
    F = M.Frame(S)
    top = _tofu_corners(layout["tofu"], layout["tofu"]["top_z_m"])
    got = F.to_solver(top)
    assert np.allclose(got[:, 2], solver.block_max[2], atol=TOL_M)


@pytest.mark.parametrize("yaw_deg", [0.0, 10.0, -10.0])
def test_the_press_point_lands_where_the_layout_puts_it_in_the_tofu_frame(solver, yaw_deg):
    layout = _posed(_layout(), yaw_deg)
    S, _ = _frame(layout, solver)
    F = M.Frame(S)
    press_w = layout["left_press"]["press_point_world_m"]
    p = F.to_solver(np.array([press_w]))[0]
    centre = 0.5 * (np.asarray(solver.block_min) + np.asarray(solver.block_max))
    du_mm, dv_mm = layout["left_press"]["press_point_in_tofu_frame_mm"]["u"], layout["left_press"]["press_point_in_tofu_frame_mm"]["v"]
    assert abs((p[0] - centre[0]) * 1000 - du_mm) < 0.05  # u is the solver's x
    assert abs((p[1] - centre[1]) * 1000 - dv_mm) < 0.05  # v is the solver's y
    assert abs(p[2] - solver.block_max[2]) < TOL_M  # on the top face


def test_the_plate_footprint_lies_on_the_block_top_face(solver):
    layout = _layout()
    S, _ = _frame(layout, solver)
    F = M.Frame(S)
    press_w = np.asarray(layout["left_press"]["press_point_world_m"], dtype=float)
    foot = F.to_solver(R.plate_corners(press_w, 0.0))
    lo, hi = np.asarray(solver.block_min), np.asarray(solver.block_max)
    assert np.all((foot[:, 0] > lo[0]) & (foot[:, 0] < hi[0]))
    assert np.all((foot[:, 1] > lo[1]) & (foot[:, 1] < hi[1]))
    assert np.allclose(foot[:, 2], hi[2], atol=TOL_M)


def test_the_kitchen_board_top_in_the_rig_frame_would_put_the_tofu_71_mm_under_the_board(solver):
    layout = _layout()
    t = layout["tofu"]
    wrong = R.solver_frame(t["centre_world_m"], math.radians(t["yaw_deg"]), M.TOFU_BLOCK_UVH_M, solver.block_min)  # P3's default
    z = M.Frame(wrong).to_solver(_tofu_corners(t, t["top_z_m"] - t["size_m"]["z"]))[:, 2]
    # the kitchen's board top (0.011044) is 0.071044 m above the rig's (-0.06): the default puts the tofu that far below its board
    assert np.allclose(z, solver.block_min[2] - (R.BOARD_TOP_P3_KITCHEN_M + 0.06), atol=1e-9)
