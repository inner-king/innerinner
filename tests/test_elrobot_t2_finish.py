# SPDX-License-Identifier: Apache-2.0
"""The end of a T2 run in one call (scripts/elrobot/twoarm/t2_finish.py), on CPU: the episode loop with fake ports, the fake coupler records and the
fake solver give the finish's inputs; the finish writes episode.json and episode.npz, and each reading that fails is absorbed and named in
record_errors, so that only its item is not measured. The post-run readings are optional in RunState (coder 1's 0b2b688): a failed read
leaves its key out of the record, the record is still written, and a run with no cut is judged from its known short count."""

import copy
import dataclasses
import functools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_episode_loop as EL  # noqa: E402
import t2_finish as FT  # noqa: E402
import t2_v1_judge as J  # noqa: E402  (the 4b item: n_cuts exactly one)
import t2_record as REC  # noqa: E402
import t2_run_facts as F  # noqa: E402
import elrobot_kin as EK  # noqa: E402
import tofu_thresholds as TT  # noqa: E402
from test_elrobot_t2_run_assemble import EXPECTED_STEPS, PHASES, LoopWorld, _rows, runner_facts, stand_in_probe  # noqa: E402

KIN = EK.Robot()  # the kinematic robot the finish takes for the gripper's forward kinematics (elrobot_kin.Robot)
import t2_runtime as RT  # noqa: E402
ZERO_RIG = RT.RigKitchen(np.zeros(3))  # the synthetic inputs are in one frame: the rig's shift is zero (the frame test is in test_elrobot_t2_frames.py)
LIMITS = {"black_mean": 10.0, "flat_std": 1.0, "occluded_channel_max": 20, "occluded_fraction": 0.5}
N_TICKS = EXPECTED_STEPS // 12


class ImageWorld(LoopWorld):
    """The loop's cameras return images (bright noise: neither black, flat nor occluded), so the camera statistics are read from frames."""

    def capture(self, with_convergence=False):
        rng = np.random.default_rng(3)
        cams = {cam: rng.integers(90, 200, size=(4, 4, 3), dtype=np.uint8) for cam in ("front", "wrist_left", "wrist_right")}
        return cams, dict(cams), {k: 0.0 for k in cams}


def clean_readings(step, result):
    return {"arm_collision": False, "arm_scene_contact": False, "knife_background_hits": 0, "blade_low_mm": 9.0}


def run_loop(step_readings=clean_readings, world=None):
    world = ImageWorld() if world is None else world
    ports = world.ports(probe_step=stand_in_probe)
    if step_readings is not None:
        ports = EL.Ports(**{**ports.__dict__, "step_readings": step_readings})
    return EL.run_episode_loop(PHASES, _rows(), ports, None, start_target=np.zeros(16))


class FakeSolver:
    """Two piece groups (6 and 4 particles) after one cut along the blade normal (e_v = y); the small piece is 1 mm thick along y."""

    def __init__(self, cut=True, broken=False, n_cuts=None):
        self.n_cuts = (1 if cut else 0) if n_cuts is None else n_cuts
        self._cut_frames = [(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))] if cut else []
        self._broken = broken
        self.warnings = []  # the solver's messages (MPMCuttingSim.warnings, mpm.py 1644)
        self._x = np.array([[0, 0, 0], [0.001, 0, 0], [0, 0.001, 0], [0.001, 0.001, 0], [0, 0, 0.005], [0, 0.002, 0.006],
                            [0.001, 0.002, 0.006], [0.002, 0.002, 0.006], [0.002, 0.002, 0.007], [0.003, 0.003, 0.007]], dtype=float)
        self._groups = np.array([0] * 6 + [1] * 4)
        self.block_min = np.zeros(3)  # the cut plane reads the block's centre and +v face: y = the knife origin's y, from_plus_v = (max - y)
        self.block_max = np.array([0.1, 0.2, 0.05])

    def positions(self):
        if self._broken:
            raise RuntimeError("the solver's particles are not readable")
        return self._x

    def pieces(self):
        return np.ones(len(self._x), dtype=bool)

    def piece_groups(self):
        return self._groups

    def connected_pieces(self):
        return 2

    def ligament_height(self, c, x):
        return 0.0042


class FakeCoupling:
    """The coupling's knife pose map: the origin is the recorded position, the blade axis is +x, so the cut plane's y is the knife's y."""

    blown_reasons = []
    blown_first = None  # the coupling's first blow (None: never blown)

    def knife_pose(self, pos, quat):
        origin = np.asarray(pos, dtype=float)
        return SimpleNamespace(origin=origin, axes=lambda: (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])))


PLAN = {"tofu": {"centre_kitchen": [0.0, 0.0, 0.0], "yaw_deg": 0.0}}
BLADE = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]])  # two blade samples, in the knife frame
SLAB = np.array([[sx * 0.5, sy * 0.5, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.011044 - 0.0003, 0.011044 - 0.0053)])  # covers the plan path
BRACKETS = {"bolster": (np.array([0.0, 0.0, 0.02]), np.array([0.01, 0.01, 0.03])),
            "handle": (np.array([0.0, 0.0, 0.02]), np.array([0.01, 0.01, 0.03]))}


def coupler_records():
    return [{"t": (i + 1) / 120.0, "physics_step": i + 1, "pos": [0.0, 0.0, 0.1], "quat": [0.0, 0.0, 0.0, 1.0]} for i in range(EXPECTED_STEPS)]


def setup_fields():
    return {k: v for k, v in runner_facts().items() if k in F.SETUP_FIELDS}


def inputs(loop, **changes):
    base = dict(loop=loop, setup=setup_fields(), coupler_records=coupler_records(), solver=FakeSolver(),
                coupling=FakeCoupling(), board_plane_mpm_mm=11.044, board_top_rig_m=0.011040, slice_thickness_mm=5.0,
                board_physx_top=lambda: 11.0, camera_limits=LIMITS,
                scene={"background_collider": {"visual_only": True, "collision_prims": 0}, "errors": {}},
                plan_kitchen=PLAN, blade_kframe=BLADE, board_shape={"collision_points": SLAB, "hull": SLAB}, bracket_boxes=BRACKETS,
                robot=KIN, rig_kitchen=ZERO_RIG)
    base.update(changes)
    return FT.FinishInputs(**base)


def _load_real_cut_plan():
    """The plan's knife-path inputs from the pinned files (the corner 64 top rows, the knife mount, the cart's rig); skipped when they are not here."""
    import elrobot_kin as ek
    import t2_kitchen as K
    import t2_knife_path as KP
    import t2_layout as L
    import t2_runtime as RT
    try:
        rows, names = L.load_plan_rows(64, "top")
        rig = RT.RigKitchen.from_cart(json.loads(K.CART_FILE.read_bytes()))
        return {"rig": rig, "robot": ek.Robot(), "T_knife": KP.load_t_knife(), "rows": rows, "names": names}
    except Exception as exc:  # the pinned plan files are the input; a machine without them skips the 6c tests
        pytest.skip(f"the pinned plan files are not on this machine: {type(exc).__name__}: {exc}")


@functools.lru_cache(maxsize=1)
def real_cut_plan():
    """The real plan's inputs, loaded once for the module (the robot and the pinned rows are the same for every test; nothing mutates them)."""
    return _load_real_cut_plan()


def boom():
    raise RuntimeError("the board has no PhysX link")


def test_a_clean_run_writes_episode_json_and_npz_and_returns_their_paths(tmp_path):
    paths = FT.finish(inputs(run_loop()), tmp_path / "ep")
    assert paths["episode_json"] == tmp_path / "ep" / "episode.json" and paths["episode_json"].exists()
    assert paths["episode_npz"] == tmp_path / "ep" / "episode.npz" and paths["episode_npz"].exists()
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    assert ep["schema"] == REC.SCHEMA_VERSION
    with np.load(paths["episode_npz"]) as z:
        assert z["knife_force_meas_N"].shape == (EXPECTED_STEPS, 3)
        assert z["arm_collision_flag_steps"].shape == (EXPECTED_STEPS,) and not np.isnan(z["arm_collision_flag_steps"]).any()


def test_the_readings_come_from_the_loop_the_coupler_the_solver_and_the_cameras():
    readings, errors = FT.compute_readings(inputs(run_loop(), cut_plan=real_cut_plan()))
    assert readings["n_steps"] == EXPECTED_STEPS
    # the fake loop has no q16 port, so the knife's drift is named too: the only errors are the two named items
    assert set(errors) == {"force_balance_residual_N", "knife_drift"}
    assert errors["force_balance_residual_N"] == {"first_error": FT.NOT_READ, "count": 0}
    step = readings["step"]
    assert np.allclose(step["blade_low_mm"], 9.0) and np.allclose(step["knife_pos_m"][:, 2], 0.1)
    assert step["step_t_s"][0] == pytest.approx(1 / 120.0) and not np.isnan(step["knife_quat_xyzw"]).any()
    assert readings["cut"]["n_cuts"] == 1 and readings["cut"]["connected_pieces"] == 2
    assert readings["cut"]["smallest_piece_frac"] == pytest.approx(0.4)
    assert readings["cut"]["small_piece_thickness_mm"] == pytest.approx(1.0)
    assert readings["camera_stats"]["front"]["frames"] == N_TICKS


def test_a_step_reading_that_raises_is_nan_for_that_step_and_the_run_goes_on(tmp_path):
    def raising(step, result):
        if step == 5:
            raise ValueError("no contact report at step 5")
        return clean_readings(step, result)

    loop = run_loop(step_readings=raising)
    assert loop.step_read_errors == 1 and loop.record_errors["step_readings"].startswith("physics step 5")
    paths = FT.finish(inputs(loop), tmp_path)
    with np.load(paths["episode_npz"]) as z:
        flags = z["arm_collision_flag_steps"]
        assert np.isnan(flags[4]) and flags[5] == 0.0


def test_no_readings_port_leaves_the_step_flags_unmeasured_and_names_it(tmp_path):
    loop = run_loop(step_readings=None)
    readings, errors = FT.compute_readings(inputs(loop))
    assert readings["step"]["arm_collision"] is None and "step_readings_port" in errors
    paths = FT.finish(inputs(loop), tmp_path)
    with np.load(paths["episode_npz"]) as z:
        assert np.isnan(z["arm_collision_flag_steps"]).all()


def test_a_camera_reading_that_fails_is_unmeasured_and_named_and_the_run_goes_on(tmp_path):
    readings, errors = FT.compute_readings(inputs(run_loop(), camera_limits=None))
    assert readings["camera_stats"] is None and "camera_stats" in errors
    paths = FT.finish(inputs(run_loop(), camera_limits=None), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    assert ep["schema"] == REC.SCHEMA_VERSION


def test_a_background_reading_that_fails_leaves_its_key_out_and_the_run_goes_on(tmp_path):
    scene = {"background_collider": None, "errors": {"background_collider": {"first_error": "RuntimeError: no visual", "count": 1}}}
    loop = run_loop()
    readings, errors = FT.compute_readings(inputs(loop, scene=scene))
    assert readings["scene"]["background_collider"] is None and errors["background_collider"]["count"] == 1
    FT.finish(inputs(loop, scene=scene), tmp_path)  # background_collider is optional: the run is not stopped


def test_no_scene_reading_gives_no_scene_key(tmp_path):
    readings, _errors = FT.compute_readings(inputs(run_loop(), scene=None))
    assert readings["scene"] is None
    FT.finish(inputs(run_loop(), scene=None), tmp_path)


def test_force_balance_is_named_as_not_read_and_its_array_is_nan(tmp_path):
    paths = FT.finish(inputs(run_loop()), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    assert ep["schema"] == REC.SCHEMA_VERSION
    with np.load(paths["episode_npz"]) as z:
        assert np.isnan(z["force_balance_residual_tick_N"]).all()


def test_knife_drift_without_per_step_joints_is_named_and_nan(tmp_path):
    readings, errors = FT.compute_readings(inputs(run_loop()))
    assert readings["tick"]["knife_drift_mm"] is None and "knife_drift" in errors
    assert "no per-step joints" in errors["knife_drift"]["first_error"]
    paths = FT.finish(inputs(run_loop()), tmp_path)
    with np.load(paths["episode_npz"]) as z:
        assert np.isnan(z["knife_drift_tick_mm"]).all()


def test_a_run_with_no_cut_writes_its_record(tmp_path):
    readings, errors = FT.compute_readings(inputs(run_loop(), solver=FakeSolver(cut=False)))
    assert readings["cut"]["n_cuts"] == 0 and readings["cut"]["ligament_mm"] is None


@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_n_cuts_is_the_solver_count_and_the_4b_item_reads_that_record(accepted):
    """The record's n_cuts is the solver's count of accepted cuts (mpm.py begin_cut): 0, 1 and 2 give 0, 1 and 2, and the V1 judge's 4b item on
    that record is FAIL (no cut), PASS (one cut) and FAIL (extra cut). An earlier version read the PhysX rule's log, which is empty in T2, so a
    real cut was recorded as zero; the two sources agreed on the fakes, which is why this test varies the solver alone."""
    readings, _errors = FT.compute_readings(inputs(run_loop(), solver=FakeSolver(n_cuts=accepted)))
    n = readings["cut"]["n_cuts"]
    assert n == accepted and type(n) is int
    item = J._cut_items({"n_cuts": n})[1]
    assert item["item"] == "4b"
    if accepted == 1:
        assert item["status"] == J.PASS and item["reason"] is None
    else:
        assert item["status"] == J.FAIL and item["reason"] == ("no_cut" if accepted == 0 else "extra_cut")


def test_the_finish_takes_no_rule_cut_log():
    """The PhysX rule's log is not a finish input: the notes keep it, the record never reads it."""
    assert "cut_log" not in {f.name for f in dataclasses.fields(FT.FinishInputs)}


def test_a_board_reading_that_fails_is_absorbed_and_the_run_goes_on(tmp_path):
    FT.finish(inputs(run_loop(), board_physx_top=boom), tmp_path)


def test_a_cut_reading_that_fails_is_absorbed_and_the_run_goes_on(tmp_path):
    FT.finish(inputs(run_loop(), solver=FakeSolver(broken=True)), tmp_path)


def test_knife_drift_is_the_knife_against_the_gripper_per_tick_the_largest_step(monkeypatch):
    """With joints on every step and an identity gripper, the knife (at z = 0.1 m) is 100 mm from the mount's origin (identity) at every step:
    each tick's drift is 100 mm and 0 degrees."""
    steps = [SimpleNamespace(q16=np.zeros(16)) for _ in range(EXPECTED_STEPS)]
    monkeypatch.setattr(FT.R, "gripper_mats_fk", lambda rows, robot: [np.eye(4)] * len(rows))
    inp = inputs(SimpleNamespace(steps=steps, records=[]), robot=KIN, mount=np.eye(4))
    mm, deg = FT._knife_drift(inp, EXPECTED_STEPS)
    assert mm.shape == (N_TICKS,) and np.allclose(mm, 100.0) and np.allclose(deg, 0.0, atol=1e-9)


def test_the_copy_level_record_errors_are_kept_in_the_record():
    """A block of the copy that is not in T2 yet names itself in its own record_errors: the finish keeps those entries (its readings add theirs)."""
    own = {"bolster_path": {"first_error": "not in T2 yet: the particle-based bolster path is not written", "count": 0}}
    readings, errors = FT.compute_readings(inputs(run_loop(), record_errors=own))
    assert errors["bolster_path"] == own["bolster_path"] and "knife_drift" in errors


def test_a_run_with_no_cut_is_finished_and_its_record_written(tmp_path):
    FT.finish(inputs(run_loop(), solver=FakeSolver(cut=False)), tmp_path)


@pytest.mark.parametrize("bad", [
    pytest.param(lambda row: {k: v for k, v in row.items() if k != "blade_low_mm"}, id="missing-key"),
    pytest.param(lambda row: {**row, "blade_low_mm": None}, id="none-value"),
    pytest.param(lambda row: {**row, "blade_low_mm": "low"}, id="string-value"),
])
def test_a_malformed_step_row_makes_only_its_own_key_and_step_nan_and_the_run_goes_on(bad, tmp_path):
    """A row with the wrong shape (KeyError, TypeError, ValueError) is a failed reading of that key at that step: NaN there, named in record_errors
    under step_reading_<key>, and the finish completes. The other steps of that key and the other keys keep their values."""
    def readings(step, result):
        row = clean_readings(step, result)
        return bad(row) if step == 5 else row

    loop = run_loop(step_readings=readings)
    out, errors = FT.compute_readings(inputs(loop))
    clean, _ = FT.compute_readings(inputs(run_loop()))
    blade = out["step"]["blade_low_mm"]
    assert np.isnan(blade[4]) and np.allclose(np.delete(blade, 4), 9.0)
    assert errors["step_reading_blade_low_mm"]["count"] == 1
    for key in ("arm_collision", "arm_scene_contact", "knife_background_hits", "step_t_s", "knife_pos_m", "knife_quat_xyzw"):
        np.testing.assert_array_equal(out["step"][key], clean["step"][key])
    paths = FT.finish(inputs(loop), tmp_path)
    assert paths["episode_json"].exists() and paths["episode_npz"].exists()


def _ones_gripper_monkeypatch(monkeypatch):
    monkeypatch.setattr(FT.R, "gripper_mats_fk", lambda rows, robot: [np.eye(4)] * len(rows))
    return [SimpleNamespace(q16=np.zeros(16)) for _ in range(EXPECTED_STEPS)]


def test_a_readings_port_one_row_short_makes_its_four_keys_nan_and_names_the_port(tmp_path):
    """The port gave one row fewer than the steps: the group is unmeasured, so the four per-step keys are NaN for every step, the run goes on,
    and record_errors names step_readings_port. The step's position and time are not touched."""
    loop = run_loop()
    short = dataclasses.replace(loop, step_readings=loop.step_readings[:-1])
    out, errors = FT.compute_readings(inputs(short))
    assert "step_readings_port" in errors
    for key in ("blade_low_mm", "arm_collision", "arm_scene_contact", "knife_background_hits"):
        assert out["step"][key] is None, key  # unmeasured as a group; the facts turn it into NaN arrays
    assert not np.isnan(out["step"]["step_t_s"]).any()
    paths = FT.finish(inputs(short), tmp_path)
    with np.load(paths["episode_npz"]) as z:
        for name in ("arm_collision_flag_steps", "arm_scene_contact_steps", "knife_background_hits_steps"):
            assert np.isnan(z[name]).all(), name


def test_the_knife_drift_is_large_only_in_the_tick_where_the_knife_is_off(monkeypatch):
    """Identity gripper and mount: the drift is the knife's height, 100 mm at every step; tick 3 (steps 37..48) has the knife 150 mm up. Only that
    tick reads 150 mm; a tick grouping off by one would spread it to its neighbours."""
    steps = _ones_gripper_monkeypatch(monkeypatch)
    records = coupler_records()
    for i in range(36, 48):
        records[i]["pos"] = [0.0, 0.0, 0.15]
    inp = inputs(SimpleNamespace(steps=steps, records=[]), robot=KIN, mount=np.eye(4), coupler_records=records)
    mm, _deg = FT._knife_drift(inp, EXPECTED_STEPS)
    assert mm[3] == pytest.approx(150.0) and np.allclose(np.delete(mm, 3), 100.0)


def test_the_callers_record_errors_dict_is_unchanged_by_the_finish(tmp_path):
    own = {"bolster_path": {"first_error": "not in T2 yet: the particle-based bolster path is not written", "count": 0}}
    before = copy.deepcopy(own)
    FT.finish(inputs(run_loop(), record_errors=own), tmp_path)
    assert own == before


def test_a_step_whose_quaternion_is_not_finite_is_nan_for_that_step_only():
    """The position is finite but the quaternion is not: the step's pose is measured-nothing (position and quaternion NaN), the other steps keep
    their values."""
    records = coupler_records()
    records[20]["quat"] = [float("nan"), 0.0, 0.0, 1.0]  # step 21
    out, _errors = FT.compute_readings(inputs(run_loop(), coupler_records=records))
    pos, quat = out["step"]["knife_pos_m"], out["step"]["knife_quat_xyzw"]
    assert np.isnan(pos[20]).all() and np.isnan(quat[20]).all()
    others = np.delete(np.arange(EXPECTED_STEPS), 20)
    assert np.allclose(pos[others], [0.0, 0.0, 0.1]) and np.allclose(quat[others], [0.0, 0.0, 0.0, 1.0])


def test_the_scene_background_collider_reaches_the_record_as_read(tmp_path):
    """A background that is not visual-only and has collision prims is what 5d needs; it must reach the record unchanged, not as None."""
    collider = {"visual_only": False, "collision_prims": 3}
    paths = FT.finish(inputs(run_loop(), scene={"background_collider": collider, "errors": {}}), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    assert ep["background_collider"] == collider


def test_board_plane_mpm_mm_is_in_millimetres_of_the_solver_plane():
    assert FT.board_plane_mpm_mm() == pytest.approx(11.044, abs=1e-9)


def test_camera_limits_are_the_thresholds_key_by_key():
    lim = FT.camera_limits()
    assert lim == {"black_mean": TT.THRESHOLDS["camera_black_mean"], "flat_std": TT.THRESHOLDS["camera_flat_std"],
                   "occluded_channel_max": TT.THRESHOLDS["camera_occluded_channel_max"],
                   "occluded_fraction": TT.THRESHOLDS["camera_occluded_fraction"]}


def test_a_scene_error_does_not_replace_a_copy_error_of_the_same_name():
    own = {"background_collider": {"first_error": "the copy's own", "count": 2}}
    scene = {"background_collider": {"visual_only": True, "collision_prims": 0},
             "errors": {"background_collider": {"first_error": "the scene's", "count": 1}}}
    _readings, errors = FT.compute_readings(inputs(run_loop(), record_errors=own, scene=scene))
    assert errors["background_collider"] == {"first_error": "the copy's own", "count": 2}


def test_the_cut_plane_fields_are_read_at_the_first_cut_step():
    """The blade's axis is +x in the fake, so the plane's y is the knife origin's y (0 here) and the distance from the +v face is 0.2 - 0 = 200 mm."""
    readings, errors = FT.compute_readings(inputs(run_loop()))
    setup = readings["setup"]
    assert setup["cut_plane_solver_y_m"] == pytest.approx(0.0, abs=1e-12)
    assert setup["cut_plane_from_plus_v_mm"] == pytest.approx(200.0)
    assert setup["cut_plane_angle_deg"] == pytest.approx(0.0, abs=1e-9)
    assert "cut_plane_plan_solver_y_m" not in setup  # no plan inputs given: the planned y is left out
    assert not {"cut_plane", "cut_plane_angle_deg"} & set(errors)


def test_a_run_with_no_cut_has_no_cut_plane_keys():
    loop = dataclasses.replace(run_loop(), begin_cut_observed_steps=[])
    readings, errors = FT.compute_readings(inputs(loop))
    assert not {"cut_plane_solver_y_m", "cut_plane_from_plus_v_mm", "cut_plane_angle_deg"} & set(readings["setup"])
    assert "cut_plane" not in errors


def test_the_planned_cut_y_is_read_when_the_plan_inputs_are_given(monkeypatch):
    monkeypatch.setattr(FT.R, "cut_plane_plan_at_start", lambda *args: 0.05)
    readings, _errors = FT.compute_readings(inputs(run_loop(), cut_plan={"rig": None, "robot": None, "T_knife": None, "rows": [], "names": []}))
    assert readings["setup"]["cut_plane_plan_solver_y_m"] == pytest.approx(0.05)


def test_a_failing_cut_plane_reading_leaves_its_keys_out_and_is_named(monkeypatch):
    def boom(*args):
        raise ValueError("the blade's axis does not cross the block's centre plane")
    monkeypatch.setattr(FT.R, "cut_plane_at_step", boom)
    readings, errors = FT.compute_readings(inputs(run_loop()))
    assert "cut_plane_solver_y_m" not in readings["setup"] and "cut_plane_from_plus_v_mm" not in readings["setup"]
    assert "does not cross" in errors["cut_plane"]["first_error"]
    assert readings["setup"]["cut_plane_angle_deg"] == pytest.approx(0.0, abs=1e-9)  # the other reading still goes on


def test_the_board_geometry_is_the_board_check_on_the_run_path():
    """A slab whose top is 0.3 mm under the MPM plane, under the path: the collider's value is -0.3 mm (a pass). The bracket box is 0.12 to 0.13 m
    up in the world (the knife at 0.1 m, the box 0.02 to 0.03 m above it), so its clearance to the slab top (0.010744 m) is 109.256 mm."""
    readings, errors = FT.compute_readings(inputs(run_loop(), cut_plan=real_cut_plan()))
    geo = readings["setup"]["board_geometry"]
    assert geo["collider_above_plane_under_path_max_mm"] == pytest.approx(-0.3, abs=1e-6)
    assert geo["bolster_handle_clearance_mm"] == pytest.approx(109.256, abs=1e-3)
    assert "bolster_handle_plan_mm" not in geo  # no plan value given: left out
    assert "board_geometry" not in errors


def test_missing_board_inputs_leave_the_board_geometry_out_and_are_named():
    readings, errors = FT.compute_readings(inputs(run_loop(), board_shape=None))
    assert "board_geometry" not in readings["setup"]
    assert "board_shape" in errors["board_geometry"]["first_error"]


def test_the_bracket_boxes_come_from_the_layout_knife_entries():
    layout = {"knife": {"bolster_box_knife_m": {"x": [-0.012, 0.0], "y": [-0.006, 0.006], "z": [0.012, 0.045]},
                        "handle_box_knife_m": {"x": [-0.122, -0.012], "y": [-0.008, 0.008], "z": [0.021, 0.045]}}}
    boxes = FT.bracket_boxes_of(layout)
    lo, hi = boxes["bolster"]
    assert np.allclose(lo, [-0.012, -0.006, 0.012]) and np.allclose(hi, [0.0, 0.006, 0.045])
    lo, hi = boxes["handle"]
    assert np.allclose(lo, [-0.122, -0.008, 0.021]) and np.allclose(hi, [-0.012, 0.008, 0.045])


def test_the_bracket_clearance_uses_only_the_r3b_and_r4_steps():
    """Steps outside the window (1..36 and 121..144) have the knife 50 mm up, which is closer to the slab than the window's 100 mm: a window that
    took them in would read less than 109.256 mm. The clearance is the window's own."""
    records = coupler_records()
    for i, rec in enumerate(records):
        if not 37 <= i + 1 <= 120:
            rec["pos"] = [0.0, 0.0, 0.05]
    readings, _errors = FT.compute_readings(inputs(run_loop(), coupler_records=records, cut_plan=real_cut_plan()))
    assert readings["setup"]["board_geometry"]["bolster_handle_clearance_mm"] == pytest.approx(109.256, abs=1e-3)


def test_the_finish_writes_its_own_clock_into_the_record(tmp_path):
    """The board geometry's seconds and the readings-and-record seconds are in episode.json beside the run (the finish's clock, not a RunState field);
    the first GPU run reads them. Both are measured, non-negative, and the record's own keys are unchanged."""
    paths = FT.finish(inputs(run_loop()), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    timing = ep["finish_timing_s"]
    assert set(timing) == {"board_geometry", "readings_and_record"}
    assert all(isinstance(v, float) and v >= 0.0 for v in timing.values())
    assert timing["readings_and_record"] >= timing["board_geometry"]


_ORIG_PATH_FOOTPRINT = FT._path_footprint
_FOOTPRINT_CACHE = {}


def _cached_path_footprint(cut_plan, blade, first, last):
    """The plan's path footprint, cached for the tests: a key of the plan's rows (their bytes, not an id: a freed plan's id can be reused), the
    window and the blade. The footprint is a pure function of these, so the cache changes no value."""
    key = (np.asarray(cut_plan["rows"], dtype=float).tobytes(), first, last, np.asarray(blade, dtype=float).tobytes(),
           np.asarray(cut_plan["T_knife"], dtype=float).tobytes(), np.asarray(cut_plan["rig"].t, dtype=float).tobytes())
    if key not in _FOOTPRINT_CACHE:
        _FOOTPRINT_CACHE[key] = _ORIG_PATH_FOOTPRINT(cut_plan, blade, first, last)
    return _FOOTPRINT_CACHE[key]


FT._path_footprint = _cached_path_footprint  # the tests' footprint is the module's; the finish itself is unchanged


def _six_c_values(geo):
    return {key: geo[key] for key in ("collider_above_plane_under_path_max_mm", "footprint_gap_mm", "path_gap_mm") if key in geo}


def test_the_6c_value_does_not_move_when_the_recorded_knife_poses_move_by_5_mm():
    """The footprint is the plan's path, not the record: the run's knife poses shifted 5 mm sideways leave the 6c keys as they are (the bracket,
    which uses the recorded poses, does move: that is a record-only value)."""
    plan = real_cut_plan()
    base, _ = FT.compute_readings(inputs(run_loop(), cut_plan=plan))
    records = coupler_records()
    for rec in records:
        rec["pos"] = [rec["pos"][0] + 0.005, rec["pos"][1], rec["pos"][2]]
    shaken, _ = FT.compute_readings(inputs(run_loop(), coupler_records=records, cut_plan=plan))
    assert _six_c_values(shaken["setup"]["board_geometry"]) == _six_c_values(base["setup"]["board_geometry"])


def test_the_6c_path_window_is_the_plan_path_from_r3b_to_r4_and_moves_with_the_plan():
    """The window is R3b's first step to R4's last (a window that stops at R3b fails the first assertion). The footprint is the plan's path through
    the window: turning the plan's R4 rows (the retreat's base joint, 0.2 rad) moves the knife's path in R4, and so the footprint."""
    import numpy as np
    import t2_knife_path as KP

    plan = real_cut_plan()
    first, last = FT._six_c_window(plan["names"])
    assert first == KP.phase_steps(plan["names"], "R3b")[0] and last == KP.phase_steps(plan["names"], "R4")[1]
    assert (last - first + 1) > (KP.phase_steps(plan["names"], "R3b")[1] - first + 1)  # R4 is in the window, not only R3b
    r4_ticks = [i for i, name in enumerate(plan["names"]) if name == "R4"]
    moved_rows = np.array(plan["rows"], dtype=float)
    moved_rows[r4_ticks, 8] += 0.2  # the right arm's base joint: the knife's xy moves in R4
    moved = dict(plan, rows=moved_rows)
    blade = np.asarray(BLADE, dtype=float)
    points_a = {tuple(q) for q in np.round(FT._path_footprint(plan, blade, first, last), 6)}
    points_b = {tuple(q) for q in np.round(FT._path_footprint(moved, blade, first, last), 6)}
    assert points_a != points_b


def test_the_6c_value_is_the_first_tick_board_not_the_last():
    """The board is one board for the run: its pose before the first physics step. A board that moves 5 mm by the last tick leaves the 6c value
    where the first tick put it."""
    plan = real_cut_plan()
    base, _ = FT.compute_readings(inputs(run_loop(), cut_plan=plan))
    loop = run_loop()
    moved = list(loop.records[-1]["board"])
    moved[2] = moved[2] + 0.005  # up 5 mm: the top moves, so the 6c value would move with a last-tick board
    loop.records[-1]["board"] = moved
    shifted, _ = FT.compute_readings(inputs(loop, cut_plan=plan))
    assert _six_c_values(shifted["setup"]["board_geometry"]) == _six_c_values(base["setup"]["board_geometry"])


def test_without_the_plan_path_there_is_no_board_geometry_and_the_error_names_it():
    """No cut_plan: no 6c value, so the board geometry key is absent, and the error names cut_plan (nothing stands in from the record)."""
    readings, errors = FT.compute_readings(inputs(run_loop(), cut_plan=None))
    assert "board_geometry" not in readings["setup"]
    assert "cut_plan" in errors["board_geometry"]["first_error"]


IDENTITY_RIG = SimpleNamespace(point=lambda p: np.asarray(p, dtype=float))  # the rig frame is the kitchen frame here


def test_a_rotated_knife_pose_turns_the_blade_samples():
    """A knife pose turned 90 degrees about z, origin (0.2, 0.3, 0.1): the blade sample (0.01, 0, 0) is at (0, 0.01, 0) from the origin, so its
    kitchen xy is (0.2, 0.31). A mutant that adds the origin without the rotation gives (0.21, 0.3)."""
    poses = np.tile(np.eye(4), (1, 12, 1, 1))
    turned = np.eye(4)
    turned[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    turned[:3, 3] = [0.2, 0.3, 0.1]
    poses[0, 0] = turned
    xy = FT._path_xy(poses, np.array([[0.01, 0.0, 0.0]]), IDENTITY_RIG, 1, 1)
    assert np.allclose(xy, [[0.2, 0.31]])


def test_the_step_to_tick_mapping_takes_the_window_from_the_first_step_to_the_last():
    """Two ticks of twelve steps, each pose's x = tick x 10 + step within the tick. Step 12 is tick 0's last step (x 11), step 13 is tick 1's first
    (x 10); the window 1..24 starts at x 0 and ends at x 21. An off-by-one mapping (divmod of the step itself) swaps them."""
    poses = np.tile(np.eye(4), (2, 12, 1, 1))
    for ti in range(2):
        for si in range(12):
            poses[ti, si, 0, 3] = ti * 10 + si
    blade = np.zeros((1, 3))
    assert FT._path_xy(poses, blade, IDENTITY_RIG, 12, 13)[:, 0].tolist() == [11.0, 10.0]
    everything = FT._path_xy(poses, blade, IDENTITY_RIG, 1, 24)[:, 0]
    assert len(everything) == 24 and everything[0] == 0.0 and everything[-1] == 21.0


def test_the_tofu_footprint_is_the_block_turned_by_its_yaw_in_degrees():
    """The tofu at (0.1, 0.2), yaw 90 degrees: the block's u side (0.0918 m) lies along y and its v side (0.0963 m) along x. Its footprint spans x
    from 0.1 - 0.0963/2 to 0.1 + 0.0963/2 and y from 0.2 - 0.0918/2 to 0.2 + 0.0918/2 (within a millimetre: the footprint is a grid)."""
    pts = FT._tofu_footprint_xy({"tofu": {"centre_kitchen": [0.1, 0.2, 0.0], "yaw_deg": 90.0}})
    assert abs(pts[:, 0].min() - (0.1 - 0.0963 / 2)) < 1e-3 and abs(pts[:, 0].max() - (0.1 + 0.0963 / 2)) < 1e-3
    assert abs(pts[:, 1].min() - (0.2 - 0.0918 / 2)) < 1e-3 and abs(pts[:, 1].max() - (0.2 + 0.0918 / 2)) < 1e-3


def test_the_cut_plane_is_read_at_the_first_observed_cut_step():
    """Two observed cut steps (37 and 60): the plane is the first one's (the knife at y 0 at step 37), not the last one's (y 0.05 at step 60)."""
    records = coupler_records()
    records[59]["pos"] = [0.0, 0.05, 0.1]
    loop = dataclasses.replace(run_loop(), begin_cut_observed_steps=[37, 60])
    readings, _errors = FT.compute_readings(inputs(loop, coupler_records=records))
    assert readings["setup"]["cut_plane_solver_y_m"] == pytest.approx(0.0, abs=1e-12)
    assert readings["setup"]["cut_plane_from_plus_v_mm"] == pytest.approx(200.0)


def test_an_early_stop_without_r3b_keeps_the_six_c_keys_and_names_the_bracket():
    """A run that stopped before R3b has no R3b or R4 tick names: the bracket clearance (the recorded poses over the run's window) is left out and
    named; the 6c keys (the plan's path and the first tick's board) stay."""
    loop = dataclasses.replace(run_loop(), tick_names=["P2b"] * 12)
    readings, errors = FT.compute_readings(inputs(loop, cut_plan=real_cut_plan()))
    geo = readings["setup"]["board_geometry"]
    assert geo["collider_above_plane_under_path_max_mm"] == pytest.approx(-0.3, abs=1e-6)
    assert "bolster_handle_clearance_mm" not in geo
    assert "R3b" in errors["bracket_clearance"]["first_error"]
    assert "board_geometry" not in errors


RIG_T = np.array([-0.2289, -0.2516, 0.07104])  # the cart's rig translation (RigKitchen.t): the kitchen = the rig + t
SHIFTED_RIG = SimpleNamespace(point=lambda p: np.asarray(p, dtype=float) + RIG_T)


def test_the_rig_translation_moves_the_blade_footprint_to_the_kitchen_by_the_rig_offset():
    """A pose at (0.3, 0.4) in the rig frame with the blade sample (0.01, 0, 0): with the rig's offset the sample is at the kitchen point
    (0.3 - 0.2289 + 0.01, 0.4 - 0.2516) and the footprint's corners move by exactly the offset (the rig frame is not the kitchen frame)."""
    import t2_board_check as BC

    poses = np.tile(np.eye(4), (1, 12, 1, 1))
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 0.4, 0.0]
    poses[0, 0] = pose
    blade = np.array([[0.01, 0.0, 0.0]])
    rig_frame = FT._path_xy(poses, blade, IDENTITY_RIG, 1, 1)
    kitchen = FT._path_xy(poses, blade, SHIFTED_RIG, 1, 1)
    assert np.allclose(rig_frame, [[0.31, 0.40]])
    assert np.allclose(kitchen, [[0.31 - 0.2289, 0.40 - 0.2516]])
    a, b = BC.footprint(rig_frame), BC.footprint(kitchen)
    assert np.allclose(b.min(axis=0) - a.min(axis=0), RIG_T[:2], atol=1e-3)
    assert np.allclose(b.max(axis=0) - a.max(axis=0), RIG_T[:2], atol=1e-3)


def test_a_clearance_with_no_finite_distance_is_none_and_its_key_is_left_out(monkeypatch):
    """No finite distance from the bracket boxes to the collider (the least stays at infinity): the clearance is None, the board geometry has no
    bolster key, and the 6c keys stay."""
    import t2_board_check as BC

    monkeypatch.setattr(BC, "least_bracket_distance_mm", lambda worlds, collider, best_so_far=np.inf: best_so_far)
    inp = inputs(run_loop(), cut_plan=real_cut_plan())
    assert FT._bracket_clearance(inp, np.zeros((3, 3))) is None
    readings, errors = FT.compute_readings(inp)
    geo = readings["setup"]["board_geometry"]
    assert "bolster_handle_clearance_mm" not in geo and "collider_above_plane_under_path_max_mm" in geo


TILT = np.array([[sx * 0.5, sy * 0.5, 0.011044 - 0.0003 + 0.05 * sx - d] for sx in (-1, 1) for sy in (-1, 1) for d in (0.0, 0.005)])
LIVE = "collider_above_plane_under_live_path_max_mm"
JUDGED = "collider_above_plane_under_path_max_mm"


_PLAN_RECORDS = {}  # id of the plan -> its records so far (built once, grown to the longest window asked for)


def plan_records(plan, last):
    """Coupler records whose poses are the plan's knife poses at steps 1..last, in the kitchen frame (the records are world poses): the recorded
    path of a run that did what the plan says. The plan's knife poses are computed once per plan (the three plan-record tests share them)."""
    import t2_knife_path as KP
    from scipy.spatial.transform import Rotation as Rot

    key = id(plan)
    done = _PLAN_RECORDS.get(key, [])
    if len(done) < last:
        poses = KP.knife_link_poses(plan["robot"], plan["T_knife"], np.asarray(plan["rows"], dtype=float)[:, 8:15])["step"]
        for step in range(len(done) + 1, last + 1):
            M = FT._plan_pose(poses, step)
            done.append({"t": step / 120.0, "physics_step": step, "pos": plan["rig"].point(M[:3, 3]).tolist(),
                         "quat": Rot.from_matrix(M[:3, :3]).as_quat().tolist()})
        _PLAN_RECORDS[key] = done
    return [dict(r) for r in done[:last]]


def test_the_live_6c_equals_the_judged_one_when_the_recorded_poses_are_the_plan():
    """The recorded knife poses are the plan's: the live footprint is the judged one, so the two 6c values agree (to a micrometre)."""
    import t2_knife_path as KP

    plan = real_cut_plan()
    names = list(plan["names"])
    loop = dataclasses.replace(run_loop(), tick_names=names)
    records = plan_records(plan, KP.phase_steps(names, "R4")[1])
    readings, errors = FT.compute_readings(inputs(loop, coupler_records=records, cut_plan=plan))
    geo = readings["setup"]["board_geometry"]
    assert geo[LIVE] == pytest.approx(geo[JUDGED], abs=1e-6)
    assert "live_path_6c" not in errors


def test_shaking_the_recorded_poses_moves_only_the_live_value():
    """The recorded knife poses 5 mm sideways: the live value moves (the board is tilted, so a shifted footprint reads another height); the judged
    value stays, since its footprint is the plan's path."""
    import t2_knife_path as KP

    plan = real_cut_plan()
    names = list(plan["names"])
    loop = dataclasses.replace(run_loop(), tick_names=names)
    last = KP.phase_steps(names, "R4")[1]
    records = plan_records(plan, last)
    far = {"bolster": (np.array([5.0, 5.0, 5.0]), np.array([5.01, 5.01, 5.01])), "handle": (np.array([5.0, 5.0, 5.0]), np.array([5.01, 5.01, 5.01]))}
    # the bracket is not under test here: far boxes let its distance pruning skip almost every step (the 6c values do not read it)
    base, _ = FT.compute_readings(inputs(loop, coupler_records=records, cut_plan=plan, board_shape={"collision_points": TILT, "hull": TILT}, bracket_boxes=far))
    shaken = [dict(r, pos=[r["pos"][0] + 0.005, r["pos"][1], r["pos"][2]]) for r in records]
    moved, _ = FT.compute_readings(inputs(loop, coupler_records=shaken, cut_plan=plan, board_shape={"collision_points": TILT, "hull": TILT}, bracket_boxes=far))
    base_geo, moved_geo = base["setup"]["board_geometry"], moved["setup"]["board_geometry"]
    assert moved_geo[JUDGED] == pytest.approx(base_geo[JUDGED], abs=1e-9)
    assert abs(moved_geo[LIVE] - base_geo[LIVE]) > 1e-3


def test_an_early_stop_without_the_window_records_drops_only_the_live_key_and_names_it():
    """A run stopped before R3b: no window for the recorded path. The live key is left out and named; the judged 6c keys (the plan's path) stay."""
    plan = real_cut_plan()
    loop = dataclasses.replace(run_loop(), tick_names=["P2b"] * 12)
    readings, errors = FT.compute_readings(inputs(loop, cut_plan=plan))
    geo = readings["setup"]["board_geometry"]
    assert LIVE not in geo
    assert geo[JUDGED] == pytest.approx(-0.3, abs=1e-6)
    assert "live_path_6c" in errors
