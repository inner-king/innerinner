# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""A dice episode in a scene with no prop to hit: the object tracker has no object, and the episode still writes its records.

The plumbing run r4b (2026-12-02, mailbox) died after a whole episode's physics: the replaced backgrounds take every kitchen prop away,
so the dice's obstacles are [], the tracker follows nothing, and its rows held empty lists. The episode's ``other_objects_moved_mm`` then
read the first row as shape (0,) against (n, 0) for the others and raised IndexError, and the process ended in Kit's exit segfault. Here the
stub scene's obstacles are taken away the same way (onearm_stub_env, CPU) and the episode runs to its json, its arrays and its track file."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import elrobot_zcap_control as Z
import onearm_generator_harness as H
import onearm_stub_env as SE
import test_elrobot_dice_stub_episode as STUB
from test_elrobot_dice_stub_episode import no_self_eye_bar, tracker_calls  # noqa: F401 - the stub dice's fixtures

pytestmark = pytest.mark.skipif(not (Z.available() and STUB.CAM.is_file()),
                                reason="the v8a files, the boardfit scene or the camera are not here")


@pytest.fixture
def no_props(monkeypatch):
    """The runner's own dice_obstacles finds nothing, as in the replaced backgrounds (the generator is a fresh module per load)."""
    real_load = H.load_generator

    def load(path, name):
        module = real_load(path, name)
        module.dice_obstacles = lambda env, skip: []
        return module

    monkeypatch.setattr(H, "load_generator", load)


def test_an_episode_without_props_runs_to_its_records(tmp_path, tracker_calls, no_props):  # noqa: F811
    cap, tracked = STUB._episode(tmp_path)
    out = tmp_path / "out"
    assert tracked == [], "the premise: the tracker follows nothing"
    o = cap["episode"]["outcome"]
    assert o["other_objects_moved_mm"] == {}, "said as empty, not left out of the record"
    assert o["dice_basic"] is not None and o["physics_steps"] > 100
    info = json.loads((out / "ep_00000.json").read_text())
    assert info["outcome"]["other_objects_moved_mm"] == {} and (out / "ep_00000.npz").is_file()
    track = np.load(out / "ep_00000_track.npz")
    n = len(track["t"])
    assert n > 100 and len(track["objects"]) == 0 and len(track["link_names"]) == 0
    assert track["t"][0] < track["t"][-1], "the clock of the steps is kept"
    for key in ("pos", "quat", "lin", "ang", "force", "near_dist", "near_link"):
        assert track[key].shape[:2] == (n, 0), key


def test_with_props_nothing_is_different(tmp_path, tracker_calls):  # noqa: F811
    cap, tracked = STUB._episode(tmp_path)
    o = cap["episode"]["outcome"]
    assert tracked and set(o["other_objects_moved_mm"]) == set(tracked)
    track = np.load(tmp_path / "out" / "ep_00000_track.npz")
    assert track["pos"].shape[1:] == (len(tracked), 3) and track["force"].shape[1:] == (len(tracked), 5)


def _bare_tracker():
    from onearm_generator_harness import load_generator

    gen = load_generator(Z.GEN, "gen_empty_tracker")
    robot = SimpleNamespace(prim_path="/World/robot0", links={})
    knife = SimpleNamespace(prim_path="/World/knife", root_link=object())
    board = SimpleNamespace(prim_path="/World/board")
    env = SimpleNamespace(scene=SimpleNamespace(object_registry=lambda *a: None, objects=[]))
    return gen.ObjectTracker(env, robot, knife, board, [])


def test_a_tracker_without_objects_steps_and_saves_by_itself(tmp_path):
    tracker = _bare_tracker()
    for k in range(5):
        tracker.step(0.01 * k, 0.01, k)
    assert tracker.objs == [] and tracker.rows == [], "no row of empty lists"
    path = tmp_path / "t.npz"
    tracker.save(path)
    z = np.load(path)
    assert z["t"].tolist() == pytest.approx([0.0, 0.01, 0.02, 0.03, 0.04]) and z["pos"].shape == (5, 0)
    assert tracker.idle_t == [], "saved once"
    tracker.save(tmp_path / "again.npz")
    assert not (tmp_path / "again.npz").exists(), "nothing left to save"


def test_a_tracker_that_never_stepped_writes_no_file(tmp_path):
    _bare_tracker().save(tmp_path / "t.npz")
    assert not (tmp_path / "t.npz").exists()
