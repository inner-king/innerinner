# SPDX-License-Identifier: Apache-2.0
"""The one-arm generator's first episode, from the environment to the knife coupler, on the stub environment (CPU).

What the control checks (the coupler contract): the coupler's knife frame is KNIFE_IN_LINK; the edge log reads T2_KNIFE, not the chef knife;
the knife is read against its mount at each step and the reading is at the mount; the wrist camera is on the sim mount (wrist_offset of the
mount) with the T1 focal length. The setup record's own checks (drives, base pose, props unmoved, the home pose) pass. Each generator line the
contract depends on has a mutant that the contract must fail, and three end-to-end refusals (origin robot, stiffness 100, a prop moved during
the preparation) must stop the run with a SystemExit.

The stub is tests/onearm_stub_env.py: the generator's own code runs up to KnifeCoupling; the coupler, the solver and the physics do not run.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from onearm_stub_env import GEN, run_to_coupler
from test_onearm_elrobot_generator import _argv
from test_onearm_scene_drive import base_file  # noqa: F401 - the base file of the candidate, q_home0 = the placement's answer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "cutting"))
import elrobot_onearm as E  # noqa: E402
import onearm_stub_env as S  # noqa: E402


@pytest.fixture(scope="module")
def control(tmp_path_factory, base_file):
    return run_to_coupler(_argv(tmp_path_factory.mktemp("coupler_control"), "--robot", "elrobot", "--robot-base-json", str(base_file)),
                          name="gen_coupler_control")


def coupler_contract(cap):
    """The coupler's contract for the first episode. Raises AssertionError with the broken item's name."""
    assert cap["coupling"] is not None, "the run did not reach the first episode's coupler"
    kw = cap["coupling"]["kwargs"]
    assert kw.get("knife_in_link") is not None and np.allclose(kw["knife_in_link"], E.KNIFE_IN_LINK), "the coupler's knife frame is not KNIFE_IN_LINK"
    run = cap["run"]
    assert run.edge_knife is E.T2_KNIFE, "the edge log reads the chef knife's edge, not the ElRobot's"
    assert run.mount_check is not None, "the knife is not read against its mount each step"
    mm, deg = run.mount_check()
    assert mm < 0.5 and deg < 0.5, f"the knife is not at its mount at the coupling ({mm:.3f} mm, {deg:.3f} deg)"
    assert run.wrist_offset is not None and np.allclose(run.wrist_offset, E.wrist_offset(E.right_wrist_mount()[0])), \
        "the wrist camera is not on the sim mount (wrist_offset of the mount)"
    focal = cap["cams"]["wrist"].focal_length
    assert focal is not None and focal == pytest.approx(E.FRONT_FOCAL_MM), "the wrist camera has no T1 focal length"


def test_the_control_reaches_the_first_coupler_with_the_contract(control):
    coupler_contract(control)


def test_the_setup_record_passes_its_drive_base_prop_and_home_checks(control):
    el = control["setup"]["elrobot"]
    assert el["drives"]["drive_check"]["ok"] and el["robot_base"]["ok"] and el["scene_unmoved"]["ok"], el
    assert el["home0_check"]["diff_mm"] < 0.1 and el["home0_check"]["diff_deg"] < 0.1
    assert el["scene_unmoved"]["objects_checked"] >= 2  # the board and the food at least (the pedestal, too, when the base is above the table)


MUTANTS = {
    # knife-prep (bd61dad) made the knife a key: the runner reads the knife's offset and its solver knife from elrobot_knife.KNIFES
    "knife_in_link_none": ('knife_in_link=EK.get(args.knife)["mpm"]["knife_in_link"], settle=0.15', "knife_in_link=None, settle=0.15"),
    "edge_knife_chef": ('run.edge_knife = EK.get(args.knife)["mpm"]["geometry"]', "run.edge_knife = CHEF_KNIFE"),
    "mount_check_none": ("run.mount_check = EO.mount_check_fn(robot, knife, T_G_knife)", "run.mount_check = None"),
    "wrist_is_mount": ("wrist = EO.wrist_offset(mount_T)", "wrist = mount_T"),
    "wrist_focal_deleted": ('cams["wrist"].focal_length = wrist_focal_mm', "pass"),
}


def _mutant_generator(tmp_path, old, new):
    src = GEN.read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the mutant's line is not unique in the generator: {old!r}"
    d = tmp_path / "mutant"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "tofu_policy_episodes.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    return p


@pytest.mark.parametrize("name", list(MUTANTS))
def test_the_coupler_contract_catches_the_generator_mutant(name, tmp_path, base_file):
    old, new = MUTANTS[name]
    cap = run_to_coupler(_argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)),
                         generator_path=_mutant_generator(tmp_path, old, new), name=f"gen_mut_{name}")
    with pytest.raises(AssertionError):
        coupler_contract(cap)


def test_a_robot_without_its_config_pose_is_refused_at_the_base_check(tmp_path, base_file, monkeypatch):
    real = E.robot_entry
    monkeypatch.setattr(E, "robot_entry", lambda base: {k: v for k, v in real(base).items() if k not in ("position", "orientation")})
    with pytest.raises(SystemExit, match="config must place it"):
        run_to_coupler(_argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)), name="gen_origin_e2e")


def test_a_stiffness_of_100_on_the_arm_drives_is_refused_before_the_episode(tmp_path, base_file, monkeypatch):
    monkeypatch.setattr(S.FakeRobot, "STIFFNESS", 100.0)
    with pytest.raises(SystemExit, match="stiffness 100.0"):
        run_to_coupler(_argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)), name="gen_kp100_e2e")


def test_a_prop_moved_during_the_preparation_is_refused(tmp_path, base_file, monkeypatch):
    real_attach = E.attach_knife

    def attach_after_moving_a_prop(robot, knife, stage, step, joint_path, T_G_knife, th):
        prop = next(o for o in S._LAST_ENV["objects"].values() if o.name not in (E.KNIFE_NAME, "robot0", "pedestal_onearm"))
        p0, q0 = prop.get_position_orientation()
        prop.set_position_orientation(position=p0 + torch.tensor([0.005, 0.0, 0.0]), orientation=q0)  # 5 mm, inside the preparation
        return real_attach(robot, knife, stage, step, joint_path, T_G_knife, th)

    monkeypatch.setattr(E, "attach_knife", attach_after_moving_a_prop)
    with pytest.raises(SystemExit, match="moved 5.000 mm"):
        run_to_coupler(_argv(tmp_path / "out", "--robot", "elrobot", "--robot-base-json", str(base_file)), name="gen_prop_e2e")
