# SPDX-License-Identifier: Apache-2.0
"""The T2 MPM tofu: the solver that the V1 runner cuts, its frame, the press plate and the two-tool coupling (W5-2, the
fourth module of the split). The tofu is MPM particles (design D6: no PhysX tofu in the T2 build).

What this module does not take from coder 1's t2_runtime (its solver_frame and plate_pose_from_tool are not merged yet):
the world -> solver transform is passed in as a 4x4 matrix, and the plate pose comes from a callable. The runner supplies
both when coder 1's module lands.

PhysX's step coupler (og_two_tool_cosim.TwoToolStepCoupler) is not built here: it needs the knife body from the scene and is
wired in the runner after coder 1's module is merged.
"""

import dataclasses

import numpy as np

from simfoundry.cutting.knife import KnifeGeometry
from simfoundry.cutting.materials import FIRM_TOFU
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig
from simfoundry.cutting.press_plate import PenaltyParams, PressPlateState

# The tofu block as (u, v, height): u = 91.8 mm, the side along the blade, which solver_frame maps onto the solver's x; v = 96.3 mm,
# along the slices, the solver's y. MPMCuttingSim reads block_size[0] as x, so the order is the frame's, not the box's name order.
TOFU_BLOCK_UVH_M = (0.0918, 0.0963, 0.030)
DX_M = 0.004
SIDE_MARGIN_M = 0.05
TOP_MARGIN_M = 0.03
PLATE_HALF_U_M, PLATE_HALF_V_M = 3.0e-3, 9.4e-3  # the press plate: 6.0 x 18.8 mm
PENALTY = dict(kappa=0.5, eta=1.0, mu=0.5)  # the frozen penalty knobs (the design's 0.3 section 4)
F_MAX_N, M_MAX_NM = 50.0, 5.0  # the knife's wrench caps (design 3 section 1)
PLATE_THICKNESS_M = 0.010  # the plate's height above its underside, for the rule's two outlines (the W1 value)

# Every setting the solver and the coupling receive is stated here, so that no library default reaches a T2 run unseen: a default that
# changes under the build would move the physics with no line of this file changing. The three margins and dx are the brief's; the rest
# equal SimConfig's own defaults (its dx and side_margin defaults are not the brief's, which is why those three are named here).
SIM_CONFIG = SimConfig(
    dx=DX_M, particles_per_axis=2, cfl=0.35, side_margin=SIDE_MARGIN_M, top_margin=TOP_MARGIN_M, board_cells=4, max_pieces=30,
    max_cuts=16, max_pairs=512, crack_lead=0.25, dilation=0.75, gravity=9.81, jitter=0.1, seed=0, slice_push=True,
    slice_averaging=0.25, slice_push_max=2.0, tearing=True, hold="none", hold_pressure=None, hold_band=0.0, face_contact="node",
)
# auto_cut is False: the cut begins at the explicit flag the runner sends on the first R3b step (t2_knife_path.begin_cut_flags). The
# library's automatic rule (True) would begin it at R2b, where the plan's corners are 21.8 to 25 mm off the R3b plane.
COUPLING_PARAMS = dict(auto_cut=False, cut_height=0.003, rearm_height=0.01, wake_margin=0.01, settle=0.3, linger=1.0,
                       plate_thickness=PLATE_THICKNESS_M, f_max=F_MAX_N, m_max=M_MAX_NM)
COUPLING_KEYS = tuple(COUPLING_PARAMS)  # the coupling's settings as solver_record reads them back from the object


class FrameError(ValueError):
    """The world -> solver transform is not a rigid 4x4 map."""


class Frame:
    """A rigid world -> solver map given as a 4x4 matrix (coder 1's solver_frame will supply it)."""

    def __init__(self, solver_from_world):
        m = np.asarray(solver_from_world, dtype=float)
        if m.shape != (4, 4):
            raise FrameError(f"the frame must be 4x4, not {m.shape}")
        rot = m[:3, :3]
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-9) or not np.isclose(np.linalg.det(rot), 1.0, atol=1e-9):
            raise FrameError("the frame's rotation is not a rotation matrix")
        if not np.allclose(m[3], [0.0, 0.0, 0.0, 1.0]):
            raise FrameError("the frame's last row is not (0 0 0 1)")
        self.solver_from_world = m
        self.world_from_solver = np.linalg.inv(m)

    def to_solver(self, points_world):
        p = np.asarray(points_world, dtype=float)
        return p @ self.solver_from_world[:3, :3].T + self.solver_from_world[:3, 3]

    def to_world(self, points_solver):
        p = np.asarray(points_solver, dtype=float)
        return p @ self.world_from_solver[:3, :3].T + self.world_from_solver[:3, 3]


def make_solver(knife, device="cuda:0"):
    """The tofu's MPM solver: the brief's block, SIM_CONFIG, and the knife given.

    The knife has no default. MPMCuttingSim's own default is a different knife (half_length 0.10 m, no belly), and a run built on it
    would cut with the wrong blade without any error. The device stays an argument so that the CPU tests can build the solver.

    Raises:
        TypeError: knife is not a KnifeGeometry.
    """
    if not isinstance(knife, KnifeGeometry):
        raise TypeError(f"the knife must be a KnifeGeometry, not {type(knife).__name__}")
    return MPMCuttingSim(FIRM_TOFU, TOFU_BLOCK_UVH_M, knife=knife, config=SIM_CONFIG, device=device)


def make_plate(centre_solver, yaw_rad=0.0):
    """The press plate on the solver, with the frozen penalty knobs (footprint 'penalty', the rule of the T2 build)."""
    return PressPlateState(np.asarray(centre_solver, dtype=float), float(yaw_rad), PLATE_HALF_U_M, PLATE_HALF_V_M,
                           friction=0.0, footprint="penalty", penalty=PenaltyParams(kappa=PENALTY["kappa"], eta=PENALTY["eta"],
                                                                                    mu=PENALTY["mu"]))


def attach_plate(sim, plate):
    """Puts the plate on the solver; the coupling needs it there before it is built."""
    sim.set_press_plate(plate)
    return plate


def build_coupling(sim, sim_from_world, knife_in_link, plate=None):
    """The solver's two-tool coupling: the knife, and the press plate when given. The plate must already be on the solver (the coupling
    raises ValueError otherwise, so it is not checked here). A plate of None builds the knife alone, which only the tests use: the T2 run
    always has its press.

    Every setting comes from COUPLING_PARAMS and is passed by name, so no library default reaches the run. knife_in_link has no default:
    the library's is the identity, which is not the T2 knife's mount.

    The import is here so that the module loads without PhysX's code.

    Raises:
        ValueError: knife_in_link is not 4x4.
    """
    from simfoundry.cutting.two_tool_cosim import TwoToolCoupling

    kin = np.asarray(knife_in_link, dtype=float)
    if kin.shape != (4, 4):
        raise ValueError(f"knife_in_link must be 4x4, not {kin.shape}")
    p = COUPLING_PARAMS
    return TwoToolCoupling(sim=sim, sim_from_world=np.asarray(sim_from_world, dtype=float), knife_in_link=kin, plate=plate,
                           auto_cut=p["auto_cut"], cut_height=p["cut_height"], rearm_height=p["rearm_height"],
                           wake_margin=p["wake_margin"], settle=p["settle"], linger=p["linger"],
                           plate_thickness=p["plate_thickness"], f_max=p["f_max"], m_max=p["m_max"])


PLATE_SOURCE = "private attribute sim._press"  # the record names where the plate was read from; the solver has no public accessor


def _plate_record(sim):
    """The press plate the solver presses with, as plain values; None when the solver has no plate.

    The solver keeps the plate as ``_press``: MPMCuttingSim sets it to None in __init__ and set_press_plate replaces it. It is read
    directly, not with getattr, so a renamed attribute raises AttributeError rather than recording "no plate". The coupling's copy is not
    used, because the record must say what the solver did, and the coupling may have been built without the plate.
    """
    plate = sim._press
    if plate is None:
        return None
    pen = plate.penalty
    return {"half_u_m": float(plate.half_u), "half_v_m": float(plate.half_v), "footprint": plate.footprint,
            "kappa": None if pen is None else float(pen.kappa), "eta": None if pen is None else float(pen.eta),
            "mu": None if pen is None else float(pen.mu)}


def solver_record(sim, coupling):
    """The solver's settings for a run's record (the schema's solver field), as plain Python values for JSON.

    Every value is read from the objects the run was built with, never from the constants: the config from ``sim.config``, the knife from
    ``sim.knife_geometry``, the coupling's settings from the coupling, and the plate from the solver. A run built with other settings
    therefore records those settings, and the record can disagree with SIM_CONFIG, COUPLING_PARAMS and T2_KNIFE (the judge compares them).
    The material is named by its preset.
    """
    knife = dataclasses.asdict(sim.knife_geometry)
    # spine_taper None means the rule 0.38 x 2 x half_length; the record states the length the solver cuts with, as the knife record does
    knife["spine_taper"] = sim.knife_geometry.taper
    return {
        "knife": knife,
        "knife_in_link": np.asarray(coupling.knife_in_link, dtype=float).tolist(),
        "config": dataclasses.asdict(sim.config),
        "coupling": {k: getattr(coupling, k) for k in COUPLING_KEYS},
        "plate": _plate_record(sim),
        "plate_source": PLATE_SOURCE,
        "material": sim.material.name,
    }


def run_knife_record(sim, coupling, usd_sha256):
    """The knife the solver holds, for the run's record (the schema's solver.knife): solver_record's knife block, with the coupling's
    knife_in_link and the sha256 of the knife file the scene read.

    The hash is passed in from the asset guard's check of that file (t2_asset_guard.check_robot_pins), not taken from the constant: the record
    states what this run read. A hash other than the pinned one is refused, so the record never names a different knife as the T2 knife.

    Args:
        sim: the MPM solver the run was built with.
        coupling: the coupling the run was built with (its knife_in_link).
        usd_sha256: the sha256 of the knife USD the scene loaded.

    Returns:
        dict: the knife's fields (solver_record's knife block), knife_in_link (4x4 list) and usd_sha256 (the file's hash).

    Raises:
        ValueError: usd_sha256 is not the pinned knife file's hash (t2_knife_geometry.USD_SHA256).
    """
    import t2_knife_geometry as G

    if usd_sha256 != G.USD_SHA256:
        raise ValueError(f"the knife file's sha256 {usd_sha256!r} is not the pinned {G.USD_SHA256!r}: the record would name another knife as the T2 knife")
    sr = solver_record(sim, coupling)
    knife = dict(sr["knife"])
    knife["knife_in_link"] = sr["knife_in_link"]
    knife["usd_sha256"] = str(usd_sha256)
    return knife


def require_knife_path(knife_body):
    """The knife body the step coupler subscribes by: its prim path, a str (returned as it is).

    The coupler stores str(knife_body) and builds its USD path from it (og_cosim.py 308-316). An object, such as the knife's root link, gives
    "<omnigibson... object at 0x...>", an ill-formed path, and the first post-step read finds no rigid body there. So a non-str is refused
    here, before the solver is built.

    Raises:
        TypeError: knife_body is not a str.
        ValueError: knife_body is a str but not an absolute prim path (it starts with \"/\").
    """
    if not isinstance(knife_body, str):
        raise TypeError(f"knife_body must be the knife's prim path (a str), not {type(knife_body).__name__}: pass knife.root_link.prim_path")
    if not knife_body.startswith("/"):
        raise ValueError(f"knife_body {knife_body!r} is not an absolute prim path")
    return knife_body


def build_run_solver(plan, knife_body, device, live_board_top_z, *, coupler_factory=None):
    """The run's solver, coupling and step coupler on the kitchen plan (the V1 run: no press, so no plate).

    The solver is the T2 knife's: make_solver(T2_KNIFE, device). Its frame is the kitchen's solver_frame of the plan's tofu (the kitchen's
    default board top, which the frame's tests pin). The live board top, read from the scene at the start, must map onto the solver's board
    plane within the start check's tolerance, or the run does not start (t2_step_loop.LoopError). The coupling has no plate; the coupler is
    coupler_factory(coupling, knife_body), and by default the OmniGibson step coupler (TwoToolStepCoupler), which needs OmniGibson to be
    built and so is not built on CPU.

    Args:
        plan: the kitchen plan (t2_kitchen.kitchen_plan): its "tofu" centre_kitchen and yaw_deg, and board_top_kitchen_m.
        knife_body: the knife's prim path (a str; require_knife_path): the coupler reads its pose by it.
        device: the solver's device. live_board_top_z: the scene's board top, in the kitchen frame [m].

    Returns:
        (sim, coupling, coupler, sim_from_world): sim_from_world is the 4x4 kitchen-to-solver map.

    Raises:
        t2_step_loop.LoopError: the live board top does not match the solver's board plane.
    """
    require_knife_path(knife_body)  # before anything is built: a root-link object would give a path the coupler cannot read
    import math

    import t2_knife_geometry as G
    import t2_runtime as R
    import t2_step_loop as SL

    sim = make_solver(G.T2_KNIFE, device)
    frame = R.solver_frame(plan["tofu"]["centre_kitchen"], math.radians(plan["tofu"]["yaw_deg"]), TOFU_BLOCK_UVH_M, sim.block_min)
    SL.assert_board_plane(frame, live_board_top_z, sim.block_min[2])
    coupling = build_coupling(sim, frame, G.KNIFE_IN_LINK, plate=None)
    if coupler_factory is None:
        from simfoundry.cutting.og_two_tool_cosim import TwoToolStepCoupler  # needs OmniGibson: not on CPU

        coupler = TwoToolStepCoupler(coupling, knife_body, plate_pose_fn=None)
    else:
        coupler = coupler_factory(coupling, knife_body)
    return sim, coupling, coupler, frame
