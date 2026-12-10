# SPDX-License-Identifier: Apache-2.0
"""The T2 physics-step loop (scripts/elrobot/twoarm/t2_step_loop.py) with a fake coupling: one call per physics step, the begin_cut flag
never None and True once at the first R3b step on every corner of plan_both, the knife and the plate injected per step, and the
start-of-run board-plane check on the kitchen plan's board top.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_knife_geometry as G  # noqa: E402
import t2_knife_path as K  # noqa: E402
import t2_layout as L  # noqa: E402
import t2_step_loop as S  # noqa: E402


class FakeCoupling:
    """A coupling double: records every call's arguments, returns the call count."""

    def __init__(self):
        self.calls = []

    def step(self, dt, pos, quat, begin_cut=None, plate_pose=None):
        self.calls.append(dict(dt=dt, pos=pos, quat=quat, begin_cut=begin_cut, plate_pose=plate_pose))
        return len(self.calls)


def _knife(step):
    return np.array([0.1, 0.2, 0.3 + 1e-6 * step]), np.array([0.0, 0.0, 0.0, 1.0])


def test_the_loop_makes_one_call_per_physics_step():
    names = ["S0"] * 2 + ["R3b"] * 3
    fake = FakeCoupling()
    out = S.run_steps(fake, names, _knife)
    assert len(out) == len(fake.calls) == 5 * K.STEPS_PER_TICK


def test_the_physics_step_is_one_twelfth_of_a_tick():
    assert S.PHYSICS_DT_S == pytest.approx(0.1 / 12) and K.STEPS_PER_TICK == 12


def test_the_knife_and_the_plate_are_injected_per_step_in_order():
    names = ["S0"] * 1 + ["R3b"] * 1
    fake = FakeCoupling()
    S.run_steps(fake, names, _knife, plate_pose_fn=lambda s: ("plate", s))
    for i, call in enumerate(fake.calls):
        step = i + 1
        pos, quat = _knife(step)
        assert np.array_equal(call["pos"], pos) and np.array_equal(call["quat"], quat), step
        assert call["plate_pose"] == ("plate", step)


def test_without_a_plate_the_plate_pose_is_none():
    fake = FakeCoupling()
    S.run_steps(fake, ["S0", "R3b"], _knife)
    assert all(c["plate_pose"] is None for c in fake.calls)


def _plan_names():
    import json
    if not Path(L.PLAN_BOTH).exists():
        pytest.skip("plan_both is not here")
    return [c["variants"]["top"]["names"] for c in json.loads(Path(L.PLAN_BOTH).read_text())]


def test_begin_cut_is_never_none_and_true_once_at_the_first_r3b_step_on_every_corner_of_plan_both():
    for corner, names in enumerate(_plan_names()):
        fake = FakeCoupling()
        S.run_steps(fake, names, _knife)
        begins = [c["begin_cut"] for c in fake.calls]
        assert len(begins) == len(names) * K.STEPS_PER_TICK, corner
        assert all(type(b) is bool for b in begins), corner  # never None: None would leave the start to the auto rule
        starts = [i + 1 for i, b in enumerate(begins) if b]
        assert starts == [1105], (corner, starts)  # the first R3b step of the 97 corners


@pytest.fixture(scope="module")
def kitchen_plan_and_block():
    import t2_kitchen as KI
    import t2_mpm_tofu as M
    import t2_runtime as R
    if not KI.CART_FILE.exists() or not KI.SCENE_FILE.exists() or not KI.BOARD_RECORD.exists() or not L.LAYOUT.exists():
        pytest.skip("the kitchen files are not on this machine")
    layout, _ = L.load_pinned_layout()
    plan = KI.kitchen_plan(layout)
    solver = M.make_solver(G.T2_KNIFE, "cpu")
    frame = R.solver_frame(plan["tofu"]["centre_kitchen"], np.deg2rad(plan["tofu"]["yaw_deg"]), M.TOFU_BLOCK_UVH_M, solver.block_min)
    return plan, solver, frame


def test_the_live_board_top_maps_onto_the_solver_board_plane_at_the_start(kitchen_plan_and_block):
    plan, solver, frame = kitchen_plan_and_block
    err = S.assert_board_plane(frame, plan["board_top_kitchen_m"], solver.block_min[2])
    assert abs(err) < 1e-5  # the kitchen's P3 value and the rig-derived one differ by 4 micrometres


def test_a_live_board_top_half_a_millimetre_off_stops_the_run(kitchen_plan_and_block):
    plan, solver, frame = kitchen_plan_and_block
    with pytest.raises(S.LoopError):
        S.assert_board_plane(frame, plan["board_top_kitchen_m"] + 5e-4, solver.block_min[2])


def test_the_rig_board_top_given_to_the_kitchen_frame_is_refused(kitchen_plan_and_block):
    plan, solver, frame = kitchen_plan_and_block
    rig_top = -0.06  # the rig's board top, given to a frame that expects the kitchen's: 71 mm off, so the start stops
    with pytest.raises(S.LoopError):
        S.assert_board_plane(frame, rig_top, solver.block_min[2])


def test_the_observed_begin_is_the_step_whose_result_has_a_cut_index():
    class R:
        def __init__(self, cut):
            self.cut = cut
    results = [R(None), R(None), R(0), R(None), R(0)]
    assert S.observed_begin_steps(results) == [3, 5]  # 1-based steps: the cut began at step 3 (then 5 is a later stroke)
    assert S.observed_begin_steps([R(None)] * 4) == []


def test_the_dt_argument_is_the_dt_each_call_gets():
    fake = FakeCoupling()
    S.run_steps(fake, ["S0", "R3b"], _knife, dt=0.5)
    assert len(fake.calls) == 24 and all(c["dt"] == 0.5 for c in fake.calls)


def test_the_board_plane_error_is_positive_when_the_live_top_is_above_the_solver_plane():
    import t2_mpm_tofu as M
    import t2_runtime as R
    solver = M.make_solver(G.T2_KNIFE, "cpu")
    frame = R.solver_frame((0.0, 0.0, 0.0), 0.0, M.TOFU_BLOCK_UVH_M, solver.block_min)  # default kitchen board top
    board = R.BOARD_TOP_P3_KITCHEN_M
    up = S.board_plane_error_m(frame, board + 5e-4, solver.block_min[2])
    down = S.board_plane_error_m(frame, board - 5e-4, solver.block_min[2])
    assert up == pytest.approx(5e-4, abs=1e-9) and down == pytest.approx(-5e-4, abs=1e-9)
    assert S.board_plane_error_m(frame, board, solver.block_min[2]) == pytest.approx(0.0, abs=1e-9)


def test_the_runtime_tick_call_gives_the_plan_flags_tick_by_tick_on_every_corner():
    for corner, names in enumerate(_plan_names()):
        fake = FakeCoupling()
        history = []
        for name in names:
            S.run_tick(fake, history, name, _knife)
            history.append(name)
        begins = [c["begin_cut"] for c in fake.calls]
        assert begins == S.K.begin_cut_flags(names), corner
        assert [c["pos"] is not None for c in fake.calls][-1] is True


def test_the_runtime_tick_numbers_the_steps_from_the_episode_start():
    fake = FakeCoupling()
    seen = []
    history = []
    for name in ["S0", "R3b"]:
        S.run_tick(fake, history, name, lambda step: (seen.append(step) or (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))))
        history.append(name)
    assert seen == list(range(1, 25))
