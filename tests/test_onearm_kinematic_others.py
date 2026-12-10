# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""A kinematic obstacle in the ElRobot's dice (the splat's counter_patch_* boxes): it has no velocity, and no method to set or read one.

The plumbing run of 12-02 (kitchen_p1) stopped on set_linear_velocity of a RigidKinematicPrim before its first episode; the dice's
object tracker reads the same objects' velocities at every physics step. Here the stub scene gets such an object, whose four velocity
methods raise as OmniGibson's would, and the runner's dice episode runs to its record (onearm_stub_env, CPU)."""

from types import SimpleNamespace

import numpy as np
import pytest

import elrobot_zcap_control as Z
import onearm_stub_env as SE
import test_elrobot_dice_stub_episode as STUB
from test_elrobot_dice_stub_episode import no_self_eye_bar, tracker_calls  # noqa: F401 - the stub dice's fixtures

pytestmark = pytest.mark.skipif(not (Z.available() and STUB.CAM.is_file()),
                                reason="the v8a files, the boardfit scene or the camera are not here")
NAME = "counter_patch_1"


def _no_method(method):
    def raise_(self, *a, **k):
        raise AttributeError(f"'RigidKinematicPrim' object has no attribute '{method}'")

    return raise_


class KinematicObject(SE.FakeObject):
    kinematic_only = True
    set_linear_velocity = _no_method("set_linear_velocity")
    set_angular_velocity = _no_method("set_angular_velocity")
    get_linear_velocity = _no_method("get_linear_velocity")
    get_angular_velocity = _no_method("get_angular_velocity")

    def set_position_orientation(self, position=None, orientation=None, frame=None):
        self.pose_sets = getattr(self, "pose_sets", []) + [(np.asarray(position, float), np.asarray(orientation, float))]
        super().set_position_orientation(position, orientation, frame)


@pytest.fixture
def velocity_calls(monkeypatch):
    """The names of the objects whose velocities the runner sets, by method."""
    calls = {"set_linear_velocity": [], "set_angular_velocity": []}
    for method, seen in calls.items():
        real = getattr(SE.FakeObject, method)

        def spy(self, v, real=real, seen=seen):
            seen.append(self.name)
            real(self, v)

        monkeypatch.setattr(SE.FakeObject, method, spy)
    return calls


@pytest.fixture
def patch_box(monkeypatch):
    """One kinematic box in the stub scene, small and off the food, as a counter patch is in the splat's scene."""
    made = []
    real = SE.FakeScene.__init__

    def init(scene, objects):
        box = KinematicObject(NAME, [-0.05, 0.25, 0.0], [0.0, 0.0, 0.0, 1.0],
                              aabb=(np.array([-0.02, -0.02, 0.0]), np.array([0.02, 0.02, 0.005])))
        objects.append(box)  # the environment's own list: its prim paths are taken from it too
        made.append(box)
        real(scene, objects)

    monkeypatch.setattr(SE.FakeScene, "__init__", init)
    return made


def _episode(tmp_path):
    cap, tracked = STUB._episode(tmp_path)
    return cap, tracked, np.load(tmp_path / "out" / "ep_00000_track.npz")


def test_the_dice_runs_with_a_kinematic_obstacle_and_records_it(tmp_path, tracker_calls, velocity_calls, patch_box):  # noqa: F811
    cap, tracked, track = _episode(tmp_path)
    assert NAME in tracked and len(tracked) > 1, "the premise: the box is one obstacle among others"
    others = sorted(set(tracked) - {NAME})
    for method, seen in velocity_calls.items():
        assert NAME not in seen and set(others) <= set(seen), method
    (box,) = patch_box
    start = np.array([-0.05, 0.25, 0.0])
    assert getattr(box, "pose_sets", []), "its pose is put back before the episode, as every obstacle's"
    assert all(np.allclose(p, start) and np.allclose(q, [0, 0, 0, 1]) for p, q in box.pose_sets)
    assert cap["episode"]["others_kinematic"] == [NAME]
    assert [str(n) for n in track["kinematic"]] == [NAME]
    k = tracked.index(NAME)
    for key in ("lin", "ang"):
        assert len(track[key]) > 100 and np.isnan(track[key][:, k]).all(), f"{key}: not measured"
        assert np.isfinite(np.delete(track[key], k, axis=1)).all(), f"{key}: the others are read"
    assert np.isfinite(track["pos"][:, k]).all() and cap["episode"]["outcome"]["other_objects_moved_mm"][NAME] == 0.0


def test_without_a_kinematic_obstacle_every_velocity_is_set_and_no_key_is_added(tmp_path, tracker_calls, velocity_calls):  # noqa: F811
    cap, tracked, track = _episode(tmp_path)
    assert tracked and NAME not in tracked
    for method, seen in velocity_calls.items():
        assert set(tracked) <= set(seen), method
    assert "others_kinematic" not in cap["episode"] and "others_kinematic" not in cap["setup"]
    assert "kinematic" not in track.files and np.isfinite(track["lin"]).all() and np.isfinite(track["ang"]).all()


@pytest.mark.parametrize("names", [[], [NAME]])
def test_a_refused_episodes_record_names_them_too(names):
    import sys

    cap_run = SimpleNamespace(others_kinematic=names, draw_range=None, planner=SimpleNamespace(take_records=lambda: []))  # draw_range: the draw-range branch's key
    gen = sys.modules.get("gen_refused_info")
    if gen is None:
        from onearm_generator_harness import load_generator

        gen = load_generator(Z.GEN, "gen_refused_info")
    info = gen.refused_episode_info(SimpleNamespace(mode="dice", robot="elrobot", knife="v4_handmade", floor_plane_visible=0, skybox="og"), 3, 0, {}, {}, {}, cap_run)
    assert info.get("others_kinematic") == (names or None)
