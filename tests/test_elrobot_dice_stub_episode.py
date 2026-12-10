# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dice run through the stub environment (onearm_stub_env.run_to_episode), on the CPU, with the D3 smoke's arguments.

What is checked: the episode runs to its record with the v8a base file, its rule and the top and wrist cameras; it makes six strokes;
the cap guard has no breach; and the robot's pedestal (an object the runner adds for the robot) is not among the dice's obstacles, also
when it is renamed (it is left out because the runner made it, not by its name).

The stub models what the ElRobot expert episode needs. The dice's object tracker reads seven more things, modelled here: the robot's and
the objects' prim paths, the links' collision boundary points, the props' contact lists, collision points and velocities. They are the
Kit calls the dice adds to the expert path (one_arm_elrobot/dice_runner/PRE_GPU_NOTES_ko.md). The stub solver does not cut, so the dice's
outcome is not judged here.
"""

import numpy as np
import pytest
import torch

import elrobot_zcap_control as Z
import onearm_stub_env as SE

CAM = Z.PLACEMENT / "topdown_camera_20261128_214129.json"
pytestmark = pytest.mark.skipif(not (Z.available() and CAM.is_file()), reason="the v8a files, the boardfit scene or the camera are not here")


@pytest.fixture(autouse=True)
def no_self_eye_bar(monkeypatch):
    """The v8a base's second direction turns the knife through base_link, so the dice's gate (elrobot_self_eye) would end these
    episodes after the first cut. The tests here are about the rest of the episode: the gate still measures every unit and refuses
    none. The gate in this run is tested in test_elrobot_self_eye_runner.py."""
    import elrobot_self_eye

    monkeypatch.setattr(elrobot_self_eye, "under_bar", lambda measured: None)


@pytest.fixture
def tracker_calls(monkeypatch):
    """The seven reads of the dice's object tracker that the expert stub does not model."""
    monkeypatch.setattr(SE.FakeRobot, "prim_path", "/World/robot0", raising=False)
    monkeypatch.setattr(SE.FakeObject, "prim_path", property(lambda self: f"/World/{self.name}"), raising=False)
    monkeypatch.setattr(SE.FakeLink, "collision_boundary_points_world", property(lambda self: torch.zeros(4, 3) + 5.0), raising=False)
    monkeypatch.setattr(SE.FakeBodyLink, "contact_list", lambda self: [], raising=False)
    monkeypatch.setattr(SE.FakeLink, "contact_list", lambda self: [], raising=False)
    monkeypatch.setattr(SE.FakeObject, "collision_points_world", property(lambda self: torch.zeros(4, 3)), raising=False)
    monkeypatch.setattr(SE.FakeObject, "get_linear_velocity", lambda self: torch.as_tensor(self.lin_vel), raising=False)
    monkeypatch.setattr(SE.FakeObject, "get_angular_velocity", lambda self: torch.as_tensor(self.ang_vel), raising=False)


def _episode(tmp_path):
    a = Z.argv(tmp_path / "out", seeds=(0, 1)) + ["--top-camera", str(CAM), "--cameras", "top,wrist"]
    cap = SE.run_to_episode(a, name="gen_dice_stub_episode")
    track = np.load(tmp_path / "out" / "ep_00000_track.npz")
    return cap, [str(n) for n in track["objects"]]


def test_the_dice_episode_runs_with_the_cap_and_leaves_the_pedestal_out(tmp_path, tracker_calls):
    cap, tracked = _episode(tmp_path)
    o = cap["episode"]["outcome"]
    assert len(o["dice_plan"]["strokes"]) == 6
    assert o["zcap"]["ok"] and o["zcap"]["breaches"] == 0 and o["zcap"]["cap_above_board_m"] == pytest.approx(0.10)
    assert cap["setup"]["elrobot_robot_side_objects"] == ["pedestal_onearm"]
    assert "pedestal_onearm" not in tracked and tracked, "the tracker follows the dice's obstacles: the props, not the pedestal"


def test_a_renamed_pedestal_is_still_left_out(tmp_path, tracker_calls, monkeypatch):
    import elrobot_onearm as EO

    real = EO.pedestal_object_config

    def renamed(spec):  # the config's object under another name, the module's constant unchanged (a filter by that name would miss it)
        return {**real(spec), "name": "box_under_the_robot"}

    monkeypatch.setattr(EO, "pedestal_object_config", renamed)
    cap, tracked = _episode(tmp_path)
    assert cap["setup"]["elrobot_robot_side_objects"] == ["box_under_the_robot"]
    assert "box_under_the_robot" not in tracked and "pedestal_onearm" not in tracked


def test_the_elrobot_episode_records_each_step_and_the_plan_clears_the_pedestal(tmp_path, tracker_calls, monkeypatch):
    """The per-step record (drift, joints, PD demand, contacts) has one entry per physics step, a contact of the knife with the pedestal is
    written with its body and force, and the knife plan's obstacles hold the pedestal while the tracked props do not."""
    import types

    def knife_contacts(self):  # the knife's root link touches the pedestal on every step; nothing else touches anything
        if self.prim_path == "/World/knife":  # the stub's knife object (elrobot_onearm.KNIFE_NAME)
            return [types.SimpleNamespace(body0=self.prim_path, body1="/World/pedestal_onearm/base_link", impulse=np.array([0.0, 0.0, 0.01]))]
        return []

    monkeypatch.setattr(SE.FakeBodyLink, "contact_list", knife_contacts, raising=False)
    cap, tracked = _episode(tmp_path)
    z = np.load(tmp_path / "out" / "ep_00000.npz")
    n = len(z["steps"])
    assert z["step_q"].shape == (n, 7) and z["step_mount_drift"].shape == (n, 2) and z["step_tau_pd_model_demand_nm"].shape == (n, 7)
    knife = z["contact_link"] == "knife"
    assert knife.sum() == n, "the knife's contact on every step"
    assert set(z["contact_other"][knife]) == {"/World/pedestal_onearm/base_link"}
    assert np.allclose(z["contact_force_n"][knife], 0.01 * 120.0)
    plan_obs = cap["episode"]["outcome"]["dice_plan"]["plan_obstacles"]
    assert "pedestal_onearm" in plan_obs and "pedestal_onearm" not in tracked


def test_a_blown_solver_writes_no_dice_verdict(tmp_path, tracker_calls, monkeypatch):
    real_init = SE.FakeBaseCoupler.__init__

    def blown_init(self, *a, **k):  # the solver blows up: the coupler says so (the episode runs on)
        real_init(self, *a, **k)
        self.blown = True

    monkeypatch.setattr(SE.FakeBaseCoupler, "__init__", blown_init)
    cap, _ = _episode(tmp_path)
    o = cap["episode"]["outcome"]
    assert o["sim_blown"] is True and o["dice_basic"] is None and o["dice_strict"] is None
