# SPDX-License-Identifier: Apache-2.0
"""The positive control: one good episode of the one-arm ElRobot generator, from its own judge to npz_to_lerobot's reading (CPU, stub).

The good values are the stub's (tests/onearm_stub_env.py): two pieces of 50/50, no ligament, one complete cut, small coupler forces, a board
collider flat in the world, a kinematic robot. Everything that decides the outcome is the generator's: the judge, success, the held judgement,
the IK and tracking records, the episode arrays and the episode's JSON. So this checks the wiring, not the physics.

The contract (assert_contract) is what the good episode must meet, checked on the run's own captures: the coupler's knife frame, the edge
log's knife, the knife read against its mount, the wrist camera on the sim mount with the T1 focal length, the jaw drive targets, the controllers
off, the teleport's write order, the knife back under gravity after its attach, the held judgement, the IK inside its limit, and each row's
joint command equal to the IK answer of its own solve (the solves are recorded by the stub harness). The eleven mutants and the joint-command
and IK-flag mutants each have to stop at one of those assertions, at the held case below, or at the policy-mode refusal here; the stop is
recorded in the test's id and its message.

STUB-ONLY VALUE: the lift. The research 3 candidate's lift is 0.05 m. From the stroke's end posture the lift does not reach at any height above
about 1 mm (the endpoint residual is 0.0006 mm at 1 mm, 0.57 mm at 2 mm, 22.8 mm at 20 mm, plan_joints from the saved warm start). So the good
episode uses STUB_LIFT_M, the largest lift that reaches, and the bad episode uses the research candidate's own 0.05 m to show the IK flag.
"""

import json, os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from onearm_generator_harness import BASE_DICE
from onearm_stub_env import GEN, run_to_episode
from test_onearm_elrobot_generator import CANDIDATE_POS, CANDIDATE_YAW, LIFT, _argv, _home0_probe
from test_onearm_motion_mutants import _variant

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting" / "policy"), str(REPO / "scripts" / "cutting"), str(REPO / "scripts" / "elrobot" / "twoarm")]
import elrobot_onearm as E  # noqa: E402
from t2_v1_judge import V1_THRESHOLDS  # noqa: E402

STUB_LIFT_M = 0.001  # STUB-ONLY: the largest lift the stub's stroke end reaches (see the module docstring)
SCENE_OK = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar')).is_dir()


def _argv_one_episode(out, base):
    a = _argv(out, "--robot", "elrobot", "--robot-base-json", str(base))
    a[a.index("--seeds") + 2] = "1"
    return a


def _base_file(tmp, lift):
    """A base file at the research candidate's pose, its q_home0 the placement answer for the generator's own home0 (the test's premise)."""
    tmp.mkdir(parents=True, exist_ok=True)
    with pytest.MonkeyPatch.context() as mp:
        home0 = _home0_probe(tmp, mp)
    out = E.plan_joints(home0[None], CANDIDATE_POS, CANDIDATE_YAW, np.zeros(7))
    path = tmp / f"base_lift_{lift:.3f}.json"
    path.write_text(json.dumps({"pos_m": CANDIDATE_POS, "yaw_rad": CANDIDATE_YAW, "q_home0": out["q"][0].tolist(), "lift_m": lift,
                                "note": "STUB-ONLY lift" if lift != LIFT else "research 3's candidate lift",
                                "dice": dict(BASE_DICE)}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def stub_base(tmp_path_factory):
    if not SCENE_OK:
        pytest.skip("the scene of the source run is not on this machine")
    return _base_file(tmp_path_factory.mktemp("stub_base"), STUB_LIFT_M)


@pytest.fixture(scope="module")
def good(tmp_path_factory, stub_base):
    cap = run_to_episode(_argv_one_episode(tmp_path_factory.mktemp("good"), stub_base), name="gen_positive_good")
    assert cap["episode"] is not None, "the good episode did not reach its JSON"
    return cap


@pytest.fixture(scope="module")
def bad(tmp_path_factory):
    if not SCENE_OK:
        pytest.skip("the scene of the source run is not on this machine")
    base = _base_file(tmp_path_factory.mktemp("research_base"), LIFT)
    return run_to_episode(_argv_one_episode(tmp_path_factory.mktemp("bad"), base), name="gen_positive_bad")


# ---- the contract: what the good episode must meet, on the run's own captures ----

def _teleport_in_order(calls, target):
    """A drive write of ``target`` (the nine arm and jaw values), then the same pose without a drive, then zero velocities."""
    for i in range(len(calls) - 2):
        a, b, c = calls[i], calls[i + 1], calls[i + 2]
        if (a[0] == "set_joint_positions" and a[1] is True and len(a[3]) == 9 and np.allclose(a[3], target, atol=1e-9)
                and b[0] == "set_joint_positions" and b[1] is False and np.allclose(b[3], target, atol=1e-9)
                and c[0] == "set_joint_velocities" and c[1] is False and np.allclose(c[2], 0.0)):
            return True
    return False


def assert_contract(cap, mod=E):
    """The contract of the one-arm ElRobot episode. Raises AssertionError with the item that fails (the text is the stop's name)."""
    run, env, coupling = cap["run"], cap["env"], cap["coupling"]
    kw = coupling["kwargs"]
    assert kw.get("knife_in_link") is not None and np.allclose(kw["knife_in_link"], mod.KNIFE_IN_LINK), \
        "the coupler's knife frame is not KNIFE_IN_LINK"
    assert run.edge_knife is mod.T2_KNIFE, "the edge log reads the chef knife's edge, not the ElRobot's"
    assert run.mount_check is not None, "the knife is not read against its mount each step"
    mm, deg = run.mount_check()
    assert mm < 0.5 and deg < 0.5, f"the knife is not at its mount at the coupling ({mm:.3f} mm, {deg:.3f} deg)"
    assert run.wrist_offset is not None and np.allclose(run.wrist_offset, mod.wrist_offset(mod.right_wrist_mount()[0])), \
        "the wrist camera is not on the sim mount (wrist_offset of the mount)"
    assert cap["cams"]["wrist"].focal_length == pytest.approx(mod.FRONT_FOCAL_MM), "the wrist camera has no T1 focal length"
    j = mod.GEAR_M_PER_RAD * mod.GEAR_CLOSED
    drives = [c for c in env.robot.calls if c[0] == "set_joint_positions" and c[1] is True and len(c[3]) == 9]
    assert drives and np.allclose(drives[-1][3][7:9], [-j, j]), "the finger drive targets are not (-j, +j) (JAW_1 closes toward negative)"
    assert env.robot.control_enabled is False, "the arm's controllers are on: the drives would fight the target route"
    q_home0 = cap["episode"]["elrobot_base"]["q_home0"]
    assert _teleport_in_order(env.robot.calls, mod.arm_teleport_targets(q_home0)), \
        "the teleport to q_home0 is not drive target, then pose without a drive, then zero velocity"
    knife = next(o for o in env.scene.objects if o.name == mod.KNIFE_NAME)
    assert knife.root_link.gravity is True, "the knife is gravity-free after its attach"
    o = cap["episode"]["outcome"]
    assert o["held"] is True, "the knife is not held by the episode's judgement"
    assert o["ik_over_limit"] is False and o["ik_over_limit_steps"] == 0 and o["ik_over_limit_ticks"] == 0, \
        "the IK is over the limit in this good episode"
    assert o["ik_max_residual_mm"] <= mod.IK_OVER_LIMIT_MM and o["ik_max_residual_deg"] <= mod.IK_OVER_LIMIT_DEG, \
        "the IK residual is over the hand limit"
    jc = np.load(cap["npz"])["joint_cmd_steps"]  # one row per physics row: the IK answer of that row's own solve, the last ones of the run
    solves = np.asarray(cap["solves"])
    assert len(jc) > 0 and len(solves) >= len(jc) and np.allclose(jc, solves[-len(jc):], atol=1e-6), \
        "the joint command of the rows is not the IK answer of their solves"
    for key in ("tracking_mm_max", "tracking_mm_median", "tracking_deg_max", "tracking_deg_median"):
        assert key in o, f"the tracking error {key} is not recorded"
    assert o["success"] is True, "the good episode does not succeed"


def test_the_good_episode_meets_the_contract_and_succeeds(good):
    assert_contract(good)
    o = good["episode"]["outcome"]
    assert o["edge_min_above_board_mm"] >= -1.0 and o["board_moved_mm"] <= 2.0 and o["hand_drift_deg"] <= 5.0
    assert o["cut_complete"] is True and o["connected_pieces"] >= 2 and o["second_piece_frac"] >= 0.2


def test_the_good_episode_has_its_ik_well_inside_the_limit_and_its_tracking_recorded(good):
    o = good["episode"]["outcome"]
    assert o["ik_max_residual_mm"] <= 0.1 and o["ik_max_residual_deg"] <= 0.1, o  # the coordinator's hand limit, mm and deg
    assert o["ik_max_residual_mm"] < 0.01, "a good episode's residual is far below the limit (the solve's own tolerance is 1e-6 m)"
    assert o["tracking_mm_max"] >= o["tracking_mm_median"] >= 0.0 and o["tracking_deg_max"] >= o["tracking_deg_median"] >= 0.0


def test_the_good_episode_records_its_joint_command_and_its_per_joint_tracking_maximum(good):
    z = np.load(good["npz"])
    assert z["joint_cmd_steps"].shape == (z["steps"].shape[0], 7), "one joint command per physics row, the same rows as steps"
    j = good["episode"]["outcome"]["joint_track_max_rad"]
    assert len(j) == 7 and all(np.isfinite(j)) and min(j) >= 0.0, j


def test_the_bad_episode_flags_its_ik_over_the_limit_with_its_steps_and_ticks(bad):
    """The research candidate's own lift, which the stub's stroke end does not reach: its IK is over the limit, and the outcome says so.

    The steps count is over every solve since the episode's reset (the recorded rows and the moves before the recording: the reset's ten
    steps and the home move), so it is checked against the arm's solve log. The recorded rows are the log's last solves (the joint command
    check in assert_contract ties them to it), so their over-limit count is at most the episode's. The ticks count the recorded ticks'
    own residuals, one solve per tick, so it is at most the steps count."""
    o = bad["episode"]["outcome"]
    log_mm, log_rad = bad["run"].arm.residuals_mm, bad["run"].arm.residuals_rad
    assert o["ik_over_limit"] is True and o["ik_over_limit_steps"] > 0 and o["ik_over_limit_ticks"] > 0, o
    assert o["ik_max_residual_mm"] > 0.1
    assert o["ik_over_limit_steps"] == int(E.over_limit_steps(log_mm, log_rad).sum()), "the steps count is not the solve log's count"
    n_rows = int(np.load(bad["npz"])["steps"].shape[0])
    assert len(log_mm) >= n_rows + 10, "the solve log lacks the moves before the recording (the reset's ten steps)"
    rows_over = int(E.over_limit_steps(log_mm[-n_rows:], log_rad[-n_rows:]).sum())
    assert rows_over <= o["ik_over_limit_steps"], "the recorded rows are over the limit more often than the episode's steps count"
    assert max(log_mm[-n_rows:]) <= o["ik_max_residual_mm"] + 1e-6, "a recorded row's residual is above the episode's maximum"
    assert o["ik_over_limit_ticks"] <= o["ik_over_limit_steps"], "the ticks count is above the steps count"


# ---- the held judgement on a deg-only input (the second case of the held survivor) ----

def held_deg_only(mod):
    """A single tick whose knife turned past the deg limit while its position stayed within the mm limit: not held."""
    lim_mm, lim_deg = V1_THRESHOLDS["knife_mount_drift_mm"], V1_THRESHOLDS["knife_mount_drift_deg"]
    return mod.episode_held([{"mount_drift_mm": 0.1 * lim_mm, "mount_drift_deg": 2.0 * lim_deg}])


def test_held_is_false_when_only_the_deg_is_over_and_the_good_episode_is_held(good):
    assert E.episode_held([{"mount_drift_mm": 0.0, "mount_drift_deg": 0.0}]) is True
    assert held_deg_only(E) is False
    assert good["episode"]["outcome"]["held"] is True


# ---- the policy-mode call: refused by the parser, before any setup ----

def test_a_policy_mode_call_is_refused_by_the_parser_before_any_setup(tmp_path, capsys, stub_base):
    argv = _argv_one_episode(tmp_path / "out", stub_base)
    argv[argv.index("expert")] = "policy"
    with pytest.raises(SystemExit):
        run_to_episode(argv, name="gen_positive_policy_call")
    assert "runs the expert stroke or the dice: --mode expert or --mode dice" in capsys.readouterr().err


# ---- the mutants: each must stop the control at one of the contract's assertions ----

def _generator_mutant(tmp_path, old, new):
    src = GEN.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the mutant's line is not unique in the generator: {old!r}"
    d = tmp_path / "mutant"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "tofu_policy_episodes.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    return p


def _generator_without_expert_refusal(tmp_path):
    return _generator_mutant(tmp_path, ('        if args.mode not in ("expert", "dice") and not (args.mode == "policy" and args.action_mode == "joint"):\n'
           '            ap.error("--robot elrobot runs the expert stroke or the dice: --mode expert or --mode dice, or the joint policy: "\n'
           '                     "--mode policy --action-mode joint")\n'), "")


GENERATOR_MUTANTS = {
    "knife_in_link_none": ('knife_in_link=EK.get(args.knife)["mpm"]["knife_in_link"], settle=0.15', "knife_in_link=None, settle=0.15",
                           "the coupler's knife frame"),
    "edge_knife_chef": ('run.edge_knife = EK.get(args.knife)["mpm"]["geometry"]', "run.edge_knife = CHEF_KNIFE", "the edge log reads the chef knife"),
    "mount_check_none": ("run.mount_check = EO.mount_check_fn(robot, knife, T_G_knife)", "run.mount_check = None", "KeyError"),
    "wrist_is_mount": ("wrist = EO.wrist_offset(mount_T)", "wrist = mount_T", "the wrist camera is not on the sim mount"),
    "wrist_focal_deleted": ('cams["wrist"].focal_length = wrist_focal_mm', "pass", "the wrist camera has no T1 focal length"),
    "ik_flag_always_false": ("ik_over_limit=over, ik_over_limit_steps=over_steps, ik_over_limit_ticks=over_ticks",
                             "ik_over_limit=False, ik_over_limit_steps=over_steps, ik_over_limit_ticks=over_ticks", "IK flag (bad episode)"),
    "joint_cmd_zero": ('self.rows[-1]["q_cmd"] = [float(v) for v in self.arm.q_last]', 'self.rows[-1]["q_cmd"] = [0.0] * 7',
                       "the joint command of the rows is not the IK answer"),
    "joint_cmd_one_step_late": ('self.rows[-1]["q_cmd"] = [float(v) for v in self.arm.q_last]',
                                'self.rows[-1]["q_cmd"] = self.rows[-2]["q_cmd"] if len(self.rows) > 1 else [float(v) for v in self.arm.q_last]',
                                "the joint command of the rows is not the IK answer"),
}


@pytest.mark.parametrize("name", list(GENERATOR_MUTANTS))
def test_a_generator_mutant_is_stopped_by_the_contract(name, tmp_path, stub_base):
    old, new, stop = GENERATOR_MUTANTS[name]
    path = _generator_mutant(tmp_path, old, new)
    if name == "ik_flag_always_false":  # the flag only shows on an episode over the limit: the bad one
        base = _base_file(tmp_path / "b", LIFT)
        cap = run_to_episode(_argv_one_episode(tmp_path / "out", base), generator_path=path, name=f"gen_mut_{name}")
        with pytest.raises(AssertionError):
            assert cap["episode"]["outcome"]["ik_over_limit"] is True, "the IK flag is not set on an episode over the limit"
        return
    if name == "mount_check_none":  # the episode itself stops: its judge reads the mount drift of every row
        with pytest.raises(KeyError, match="mount_drift_mm"):
            run_to_episode(_argv_one_episode(tmp_path / "out", stub_base), generator_path=path, name=f"gen_mut_{name}")
        return
    cap = run_to_episode(_argv_one_episode(tmp_path / "out", stub_base), generator_path=path, name=f"gen_mut_{name}")
    with pytest.raises(AssertionError, match=re.escape(stop)):
        assert_contract(cap)


MODULE_MUTANTS = {
    "jaws_sign": ("        self.jaws = (-j, j)", "        self.jaws = (j, -j)", "the finger drive targets are not (-j, +j)"),
    "controllers_on": ("    robot.control_enabled = False\n", "", "the arm's controllers are on"),
    "teleport_no_pose_write": ("    robot.set_joint_positions(t, indices=idx, drive=False)\n", "", "the teleport to q_home0 is not drive target"),
    "gravity_back_on_removed": ("    knife.root_link.enable_gravity()\n", "", "the knife is gravity-free after its attach"),
}


@pytest.mark.parametrize("name", list(MODULE_MUTANTS))
def test_a_module_mutant_is_stopped_by_the_contract(name, tmp_path, stub_base):
    old, new, stop = MODULE_MUTANTS[name]
    mod = _variant(old, new)
    real = sys.modules.get("elrobot_onearm")
    sys.modules["elrobot_onearm"] = mod  # the generator imports the module by its name: it gets the mutant
    try:
        cap = run_to_episode(_argv_one_episode(tmp_path / "out", stub_base), name=f"gen_mut_{name}")
    finally:
        sys.modules["elrobot_onearm"] = real
    with pytest.raises(AssertionError, match=re.escape(stop)):
        assert_contract(cap, mod=mod)


def test_the_held_mutant_is_stopped_by_the_deg_only_case():
    """The held survivor: the judge took each maximum in deg as mm. The deg-only input is not held on the real module, and is on the mutant."""
    mod = _variant('max((r["mount_drift_deg"] for r in rows), default=0.0))', 'max((r["mount_drift_mm"] for r in rows), default=0.0))')
    assert held_deg_only(E) is False
    with pytest.raises(AssertionError):
        assert held_deg_only(mod) is False, "the mutant judges the deg-only knife as held"


def test_the_expert_refusal_mutant_is_stopped_by_the_policy_call(tmp_path, capsys, stub_base):
    mutant = _generator_without_expert_refusal(tmp_path)
    argv = _argv_one_episode(tmp_path / "out", stub_base)
    argv[argv.index("expert")] = "policy"
    try:
        run_to_episode(argv, generator_path=mutant, name="gen_mut_expert")
    except BaseException:  # the mutant runs on to the policy server, which is not there: a different stop, or none
        pass
    with pytest.raises(AssertionError, match="refused by the parser"):
        assert "runs the expert stroke or the dice: --mode expert or --mode dice" in capsys.readouterr().err, "the policy-mode call was not refused by the parser"


# ---- the converter reads the good episode as it stands ----

def test_the_converters_reader_takes_the_good_episode_as_it_stands(good):
    """npz_to_lerobot's own reading: the episode's arrays have the widths its features declare, and its selection (the JSON's success)
    takes the episode. The write itself is the next test."""
    import npz_to_lerobot as NL

    z = np.load(good["npz"])
    img = int(z["images_front"].shape[1])
    feats = NL.features("state", img)
    assert img == 224 and z["images_front"].shape[1:] == (224, 224, 3) and z["images_wrist"].shape[1:] == (224, 224, 3)
    assert z["state"][:, NL.STATE_COLS].shape[1] == len(NL.STATE) == 9, "the hand columns the converter reads are not nine"
    assert z["cmd"].shape[1] == len(NL.ACTION) == 9
    assert feats["observation.environment_state"]["shape"] == (7,) and z["block"].shape == (7,)
    ticks = z["state"].shape[0]
    assert z["cmd"].shape[0] == ticks and z["images_front"].shape[0] == ticks
    info = json.loads(next(good["npz"].parent.glob("ep_*.json")).read_text(encoding="utf-8"))
    assert info["outcome"]["success"] is True, "the converter selects only episodes whose outcome says success"


def test_the_converter_writes_the_dataset_where_its_lerobot_is_pinned(good, tmp_path):
    """The write needs the LeRobot the converter is pinned to (policy/lerobot_env.sh: lerobot 0.6.1). Where the installed LeRobot is another
    version, the write is skipped with that reason, and the reading test above still runs."""
    import inspect

    import npz_to_lerobot as NL
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if "video_files_size_in_mb" not in inspect.signature(LeRobotDataset.create).parameters:
        pytest.skip("the installed lerobot does not take the converter's arguments: the converter is pinned to lerobot 0.6.1 (policy/lerobot_env.sh)")
    NL.main(["--src", str(good["npz"].parent), "--root", str(tmp_path / "ds"), "--kinds", "state"])
    info = json.loads((tmp_path / "ds" / "tofu_state" / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["total_episodes"] == 1
    assert info["total_frames"] == np.load(good["npz"])["state"].shape[0], "the converter writes one frame per policy tick"
