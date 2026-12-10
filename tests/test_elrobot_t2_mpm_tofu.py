# SPDX-License-Identifier: Apache-2.0
"""The T2 MPM tofu module (scripts/elrobot/twoarm/t2_mpm_tofu.py) on CPU: the solver with the brief's discretisation and the T2 knife, the
frame's rigid map, the press plate with the frozen knobs, and the coupling built on the plate that the solver holds. Every setting is
stated in the module: the knife and the mount have no defaults, and SIM_CONFIG and COUPLING_PARAMS name each value.
"""

import ast
import dataclasses
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_knife_geometry as G  # noqa: E402
import t2_mpm_tofu as M  # noqa: E402

from simfoundry.cutting.knife import KnifeGeometry  # noqa: E402
from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.two_tool_cosim import TwoToolCoupling  # noqa: E402


def _layout_size():
    import t2_layout as L
    if not L.LAYOUT.exists():
        pytest.skip("the pinned kitchen layout is not on this machine")
    return json.loads(L.LAYOUT.read_text())["tofu"]["size_m"]


@pytest.fixture(scope="module")
def solver():
    return M.make_solver(G.T2_KNIFE, "cpu")


def _coupling(solver, plate=None):
    return M.build_coupling(solver, np.eye(4), G.KNIFE_IN_LINK, plate=plate)


def test_the_solver_has_the_brief_block_and_discretisation(solver):
    extent = np.asarray(solver.block_max) - np.asarray(solver.block_min)
    assert np.allclose(extent, M.TOFU_BLOCK_UVH_M, atol=1e-12)  # the block is (u, v, height), as given
    assert solver.n_particles > 0 and solver.dt > 0
    assert solver.config.dx == M.DX_M


def test_a_frame_is_a_rigid_map_and_round_trips_points():
    th = np.deg2rad(37.0)
    m = np.eye(4)
    m[:3, :3] = [[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = [0.2, -0.1, 0.011044]
    f = M.Frame(m)
    pts = np.array([[0.1, 0.2, 0.3], [-0.4, 0.0, 0.05]])
    assert np.allclose(f.to_world(f.to_solver(pts)), pts, atol=1e-12)


def test_a_frame_that_is_not_rigid_is_refused():
    bad = np.eye(4)
    bad[:3, :3] *= 1.1  # a scale: not a rigid map
    with pytest.raises(M.FrameError):
        M.Frame(bad)
    with pytest.raises(M.FrameError):
        M.Frame(np.eye(3))


def test_the_plate_has_the_brief_size_and_the_frozen_penalty_knobs(solver):
    plate = M.make_plate([0.0, 0.0, 0.05])
    assert plate.half_u == pytest.approx(M.PLATE_HALF_U_M) and plate.half_v == pytest.approx(M.PLATE_HALF_V_M)
    assert plate.penalty.kappa == 0.5 and plate.penalty.eta == 1.0 and plate.penalty.mu == 0.5


def test_the_coupling_is_built_on_the_plate_the_solver_holds(solver):
    plate = M.attach_plate(solver, M.make_plate([0.0, 0.0, 0.05]))
    coupling = _coupling(solver, plate)
    assert coupling.plate is plate and coupling.f_max == M.F_MAX_N and coupling.m_max == M.M_MAX_NM


def test_a_plate_that_is_not_on_the_solver_stops_the_coupling(solver):
    M.attach_plate(solver, M.make_plate([0.0, 0.0, 0.05]))
    other = M.make_plate([0.0, 0.0, 0.05])
    with pytest.raises(ValueError, match="not on the solver"):
        _coupling(solver, other)


def test_a_coupling_without_a_plate_is_the_knife_alone(solver):
    solver.set_press_plate(None)
    coupling = _coupling(solver, plate=None)
    assert coupling.plate is None


# ---- the knife, the mount and every setting are stated: no library default reaches a run

def test_the_knife_and_the_mount_have_no_default(solver):
    assert inspect.signature(M.make_solver).parameters["knife"].default is inspect.Parameter.empty
    assert inspect.signature(M.build_coupling).parameters["knife_in_link"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        M.make_solver(device="cpu")  # no knife given
    with pytest.raises(TypeError):
        M.make_solver("cpu")  # the device where the knife goes
    with pytest.raises(TypeError):
        M.build_coupling(None, np.eye(4))  # no knife_in_link given


def test_a_mount_that_is_not_4x4_is_refused():
    with pytest.raises(ValueError):
        M.build_coupling(None, np.eye(4), np.eye(3))


def test_the_record_knife_is_the_t2_knife_the_solver_was_built_on(solver):
    rec = M.solver_record(solver, _coupling(solver))
    as_rec = G.as_record()
    for key in set(as_rec) - {"knife_in_link", "usd_sha256"}:
        assert rec["knife"][key] == as_rec[key], key
    assert rec["knife_in_link"] == as_rec["knife_in_link"] == G.KNIFE_IN_LINK.tolist()
    assert rec["knife"]["half_length"] == 0.08 and rec["knife"]["belly_length"] == 0.064  # not KnifeGeometry()'s 0.10 m and no belly
    assert rec["knife"] != dataclasses.asdict(KnifeGeometry())
    assert rec["knife"]["spine_taper"] == pytest.approx(G.T2_KNIFE.taper)  # the length the solver cuts with, read from the knife itself


def test_the_record_is_plain_json_with_the_material_and_the_config(solver):
    rec = M.solver_record(solver, _coupling(solver))
    json.dumps(rec)  # plain values only
    assert rec["material"] == "firm_tofu"
    assert rec["config"] == dataclasses.asdict(M.SIM_CONFIG)


# The record must read what the run was built with, not the constants: each of these builds a solver or coupling with a setting that is
# not the T2 one, and the record has to show that setting. A record that copied SIM_CONFIG, COUPLING_PARAMS or T2_KNIFE would pass the
# tests above (they build with the constants) and fail these.

def test_the_record_reads_the_solver_config_it_was_built_with():
    other = dataclasses.replace(M.SIM_CONFIG, dx=0.005, top_margin=0.05)  # 7 dx of top margin, so the solver does not warn
    s = MPMCuttingSim(FIRM_TOFU, M.TOFU_BLOCK_UVH_M, knife=G.T2_KNIFE, config=other, device="cpu")
    rec = M.solver_record(s, _coupling(s))
    assert rec["config"]["dx"] == 0.005 != M.DX_M
    assert rec["config"] == dataclasses.asdict(other)


def test_the_record_reads_the_knife_the_solver_was_built_with():
    knife = dataclasses.replace(G.T2_KNIFE, half_length=0.09)
    s = M.make_solver(knife, "cpu")
    rec = M.solver_record(s, _coupling(s))
    assert rec["knife"]["half_length"] == 0.09 != G.T2_KNIFE.half_length
    assert rec["knife"]["spine_taper"] == pytest.approx(knife.taper)  # the knife's own length, not the constant's


def test_a_knife_with_the_derived_taper_records_the_length_the_rule_gives():
    knife = KnifeGeometry(half_length=0.09)  # spine_taper None: the rule 0.38 x 2 x half_length gives the length
    s = M.make_solver(knife, "cpu")
    rec = M.solver_record(s, _coupling(s))
    assert knife.spine_taper is None and rec["knife"]["spine_taper"] == pytest.approx(0.38 * 2.0 * 0.09) == pytest.approx(knife.taper)


def test_the_record_reads_the_coupling_it_was_given():
    s = M.make_solver(G.T2_KNIFE, "cpu")
    coupling = TwoToolCoupling(sim=s, sim_from_world=np.eye(4), knife_in_link=G.KNIFE_IN_LINK, auto_cut=True, settle=0.5)
    rec = M.solver_record(s, coupling)
    assert rec["coupling"]["auto_cut"] is True and rec["coupling"]["settle"] == 0.5  # not COUPLING_PARAMS' False and 0.3
    assert rec["coupling"]["cut_height"] == M.COUPLING_PARAMS["cut_height"]  # the settings not changed are as the object holds them


def test_the_record_reads_the_plate_on_the_solver_and_says_none_without_one():
    s = M.make_solver(G.T2_KNIFE, "cpu")
    assert M.solver_record(s, _coupling(s))["plate"] is None
    plate = M.attach_plate(s, M.make_plate([0.0, 0.0, 0.05]))
    rec = M.solver_record(s, _coupling(s, plate))
    assert rec["plate"] == {"half_u_m": M.PLATE_HALF_U_M, "half_v_m": M.PLATE_HALF_V_M, "footprint": "penalty",
                            "kappa": 0.5, "eta": 1.0, "mu": 0.5}


def test_the_plate_attribute_the_record_reads_exists_and_its_absence_fails_loudly():
    s = M.make_solver(G.T2_KNIFE, "cpu")
    assert s._press is None  # set in MPMCuttingSim.__init__: no plate is None, not a missing attribute
    assert M.solver_record(s, _coupling(s))["plate_source"] == M.PLATE_SOURCE == "private attribute sim._press"
    plate = M.attach_plate(s, M.make_plate([0.0, 0.0, 0.05]))
    assert s._press is plate
    coupling = _coupling(s)  # built first: the error must come from the record's read, not from building the coupling
    delattr(s, "_press")  # a library that renames the attribute must stop the record, not record "no plate"
    with pytest.raises(AttributeError, match="_press"):
        M.solver_record(s, coupling)


def test_sim_config_states_every_field_and_differs_from_the_library_only_in_dx_and_side_margin():
    lib = dataclasses.asdict(SimConfig())
    ours = dataclasses.asdict(M.SIM_CONFIG)
    assert set(ours) == set(lib) and len(ours) == 22
    brief = {"dx": M.DX_M, "side_margin": M.SIDE_MARGIN_M, "top_margin": M.TOP_MARGIN_M}
    for key in lib:
        if key in brief:
            assert ours[key] == brief[key], key
        else:
            assert ours[key] == lib[key], key  # each of these is a library default, stated in the T2 module
    assert brief["dx"] != lib["dx"] and brief["side_margin"] != lib["side_margin"]  # the exceptions are real, not vacuous


def test_the_solver_config_names_every_field_in_the_source():
    src = Path(M.__file__).read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "SimConfig"]
    assert len(calls) == 1
    assert {k.arg for k in calls[0].keywords} == {f.name for f in dataclasses.fields(SimConfig)}


def test_the_coupling_call_names_every_setting_it_has_in_the_source():
    from simfoundry.cutting.two_tool_cosim import TwoToolCoupling
    src = Path(M.__file__).read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "TwoToolCoupling"]
    assert len(calls) == 1
    named = {k.arg for k in calls[0].keywords}
    assert named == {f.name for f in dataclasses.fields(TwoToolCoupling)} - {"log", "records"}  # log and records are the coupling's own


def test_the_coupling_settings_the_record_reads_back_are_the_pinned_t2_values(solver):
    plate = M.attach_plate(solver, M.make_plate([0.0, 0.0, 0.05]))
    rec = M.solver_record(solver, _coupling(solver, plate))
    assert rec["coupling"] == dict(auto_cut=False, cut_height=0.003, rearm_height=0.01, wake_margin=0.01, settle=0.3, linger=1.0,
                                   plate_thickness=0.010, f_max=50.0, m_max=5.0)


def test_the_built_coupling_takes_its_cut_from_the_explicit_flag_not_the_automatic_rule(solver):
    assert _coupling(solver).auto_cut is False


# ---- the pinned values (each would be caught by a changed constant)

def test_the_block_is_u_v_height_and_matches_the_layout_size_to_half_a_hundredth_mm():
    assert M.TOFU_BLOCK_UVH_M == (0.0918, 0.0963, 0.030)  # the P3 rounding values, in the frame's order
    size = _layout_size()
    assert abs(M.TOFU_BLOCK_UVH_M[0] - size["u_along_blade"]) < 5e-5  # 0.036 mm
    assert abs(M.TOFU_BLOCK_UVH_M[1] - size["v_along_slices"]) < 5e-5  # 0.015 mm
    assert abs(M.TOFU_BLOCK_UVH_M[2] - size["z"]) < 5e-5


def test_the_solver_x_is_the_tofu_u_side(solver):
    extent = np.asarray(solver.block_max) - np.asarray(solver.block_min)
    assert extent[0] == pytest.approx(M.TOFU_BLOCK_UVH_M[0], abs=1e-12)  # block_size[0] is the solver's x (mpm.py)
    assert extent[1] == pytest.approx(M.TOFU_BLOCK_UVH_M[1], abs=1e-12)


def test_the_solver_discretisation_and_margins_are_pinned(solver):
    assert solver.config.dx == M.DX_M == 0.004
    assert solver.config.side_margin == M.SIDE_MARGIN_M == 0.05
    assert solver.config.top_margin == M.TOP_MARGIN_M == 0.03
    assert solver.n_particles == 33120


def test_the_plate_size_footprint_penalty_and_friction_are_pinned():
    plate = M.make_plate([0.0, 0.0, 0.05])
    assert plate.half_u == pytest.approx(3.0e-3, abs=1e-15) and plate.half_v == pytest.approx(9.4e-3, abs=1e-15)
    assert plate.footprint == "penalty"
    assert (plate.penalty.kappa, plate.penalty.eta, plate.penalty.mu) == (0.5, 1.0, 0.5)
    assert plate.friction == 0.0


def test_the_coupling_forces_and_plate_thickness_are_pinned(solver):
    plate = M.attach_plate(solver, M.make_plate([0.0, 0.0, 0.05]))
    coupling = _coupling(solver, plate)
    assert coupling.f_max == 50.0 and coupling.m_max == 5.0
    assert coupling.plate_thickness == pytest.approx(0.010, abs=1e-15)


def test_a_frame_whose_last_row_is_not_0001_is_refused():
    base = np.eye(4)
    bad_scale = base.copy()
    bad_scale[3, 3] = 2.0
    bad_shear = base.copy()
    bad_shear[3, 0] = 0.1
    for bad in (bad_scale, bad_shear):
        with pytest.raises(M.FrameError):
            M.Frame(bad)


# ---- the run's solver on the kitchen plan (build_run_solver); the step coupler is a fake, since it needs OmniGibson

def _kitchen_plan():
    import t2_kitchen as KI
    import t2_layout as L
    if not KI.CART_FILE.exists() or not KI.SCENE_FILE.exists() or not KI.BOARD_RECORD.exists() or not L.LAYOUT.exists():
        pytest.skip("the kitchen files are not on this machine")
    layout, _ = L.load_pinned_layout()
    return KI.kitchen_plan(layout)


class _FakeCoupler:
    def __init__(self, coupling, knife_body):
        self.coupling = coupling
        self.knife_body = knife_body


def test_the_run_solver_maps_the_tofu_to_the_block_centre_and_the_board_top_to_the_solver_s_plane():
    plan = _kitchen_plan()
    sim, coupling, coupler, S = M.build_run_solver(plan, "/World/knife", "cpu", plan["board_top_kitchen_m"], coupler_factory=_FakeCoupler)
    F = M.Frame(S)  # a rigid map, checked by the frame
    centre = F.to_solver(np.asarray(plan["tofu"]["centre_kitchen"], dtype=float))
    block_centre = np.asarray(sim.block_min, dtype=float) + np.asarray(M.TOFU_BLOCK_UVH_M, dtype=float) / 2
    assert np.allclose(centre[:2], block_centre[:2], atol=1e-9)  # the tofu's centre is the block's centre, in x and y
    board = F.to_solver(np.array([[plan["tofu"]["centre_kitchen"][0], plan["tofu"]["centre_kitchen"][1], plan["board_top_kitchen_m"]]]))
    assert board[0, 2] == pytest.approx(sim.block_min[2], abs=1e-4)  # on the solver's board plane within the start check's 0.1 mm


def test_the_coupling_has_no_plate_the_t2_mount_and_the_frame_as_its_map_and_the_coupler_has_the_knife_body():
    import t2_knife_geometry as G
    plan = _kitchen_plan()
    sim, coupling, coupler, S = M.build_run_solver(plan, "/World/knife", "cpu", plan["board_top_kitchen_m"], coupler_factory=_FakeCoupler)
    assert coupling.plate is None and coupling.auto_cut is False
    assert np.array_equal(np.asarray(coupling.sim_from_world), np.asarray(S))
    assert np.array_equal(np.asarray(coupling.knife_in_link), G.KNIFE_IN_LINK)
    assert coupler.coupling is coupling and coupler.knife_body == "/World/knife"
    assert M.solver_record(sim, coupling)["knife"]["half_length"] == 0.08  # the T2 knife, from the solver the run is built on


def test_a_live_board_top_half_a_millimetre_off_stops_the_run_before_the_coupling_is_built():
    import t2_step_loop as SL
    plan = _kitchen_plan()
    with pytest.raises(SL.LoopError):
        M.build_run_solver(plan, "/World/knife", "cpu", plan["board_top_kitchen_m"] + 5e-4, coupler_factory=_FakeCoupler)


def test_the_run_solver_is_built_on_the_t2_knife_and_its_record_is_as_record():
    """The run's solver record is the T2 knife's as_record() in full (with the mount and the USD hash), so a run on the request knife
    (T2_KNIFE_REQUEST: spine taper 0.0608, the default bevel) would be refused by the judge."""
    import t2_knife_geometry as G
    plan = _kitchen_plan()
    sim, coupling, _coupler, _S = M.build_run_solver(plan, "/World/knife", "cpu", plan["board_top_kitchen_m"], coupler_factory=_FakeCoupler)
    knife = dict(M.solver_record(sim, coupling)["knife"])
    knife["knife_in_link"] = np.asarray(coupling.knife_in_link, dtype=float).tolist()
    knife["usd_sha256"] = G.USD_SHA256
    assert knife == G.as_record()
    assert knife["spine_taper"] == pytest.approx(0.101807, abs=1e-9) and knife["bevel_height"] == pytest.approx(0.045, abs=1e-9)
    assert knife["edge_thickness"] == pytest.approx(0.40e-3, abs=1e-12) and knife["spine_thickness"] == pytest.approx(1.87e-3, abs=1e-12)
    assert knife["spine_taper"] != G.T2_KNIFE_REQUEST.taper  # the request knife's taper is not the run's
