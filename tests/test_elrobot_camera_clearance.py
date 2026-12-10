# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the wrist camera's guard (scripts/elrobot/twoarm/camera_clearance.py; coder 1, 2026-11-14): the camera's
ten points and their order, the unsigned distances to a box and to fake arms, a fixed camera beside a moving one, the
tick and step numbers, cropping that keeps the distances up to the pad, the step limit, the inputs it refuses, and the
old left mount on the real episodes (research 1's regression: the old pedestal fails at the values the review measured,
and the screen candidate passes). The real episodes are outside the repo and the tests skip where they are absent."""

import json, os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import camera_clearance as cc  # noqa: E402

EPISODES = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu_episodes'))
WRIST_MOUNTS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/superseded_wrist_mounts_b97c92cf7d68_20261114/wrist_mounts.json'))  # the superseded file: its left mount is the one these distances were reviewed with
SCREEN = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/review_codelead_1114/screen_left_mounts.json'))
FOCAL_PX, WIDTH, HEIGHT = 256.06095666135235, 224, 224  # the runner's camera (wrist_mounts.json's camera record)
HW = 0.01 * (WIDTH / 2) / FOCAL_PX  # the near plane's half width at the runner's clipping distance (m)


def _box(centre, half):
    """The 12 triangles of an axis-aligned box."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * np.asarray(half, float) \
        + np.asarray(centre, float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris += [[corners[a], corners[b], corners[c]], [corners[a], corners[c], corners[d]]]
    return np.array(tris)


def _points(eye=(0.0, 0.0, 0.0), R=None):
    return cc.camera_points(np.asarray(eye, float), np.eye(3) if R is None else R, FOCAL_PX, WIDTH, HEIGHT)


# --------------------------------------------------------------------------------------------------------- the camera's ten points
def test_the_near_plane_points_are_the_runner_size_and_the_farthest_is_11_759_mm_from_the_eye():
    p = _points()
    assert p.shape == (10, 3) and np.allclose(p[0], 0.0)  # row 0 is the eye
    assert abs(float(np.linalg.norm(p[1:] - p[0], axis=1).max()) * 1000.0 - 11.759) < 0.01
    assert np.allclose(p[5], [0.0, 0.0, -0.01])  # row 5 is the near plane's centre
    assert np.allclose(p[1], [-HW, -HW, -0.01])  # sx -1 (outer), sy -1 (inner): the first point
    assert np.allclose(p[3], [-HW, HW, -0.01])  # sx -1, sy +1
    assert np.allclose(p[9], [HW, HW, -0.01])  # sx +1, sy +1: the last point


def test_a_turned_camera_places_its_points_along_its_own_axes_in_the_patch_order():
    R = Rot.from_rotvec([0.3, -0.5, 0.2]).as_matrix()
    eye = np.array([0.1, 0.2, 0.3])
    p = _points(eye, R)
    centre = eye - 0.01 * R[:, 2]
    hh = HW  # the runner's sensor is square
    assert np.allclose(p[2], centre - HW * R[:, 0])  # sx -1, sy 0
    assert np.allclose(p[4], centre - hh * R[:, 1])  # sx 0, sy -1
    assert np.allclose(p[5], centre)  # sx 0, sy 0
    assert np.allclose(p[8], centre + HW * R[:, 0])  # sx +1, sy 0


# --------------------------------------------------------------------------------------------------------- a box and the camera's facing
def test_a_camera_facing_a_box_25_mm_away_fails_at_20_mm_on_a_near_plane_point_and_passes_at_14():
    box = cc.StaticSurfaces({"box": _box((0.0, 0.0, -0.075), (0.2, 0.2, 0.05))})  # its front face is at z = -0.025
    p = _points()  # facing -z, at the box
    out = cc.check_steps({"c": p[None]}, ["P"], static=box, required_mm=20.0)
    assert out["ok"] is False and out["reason"] == "clearance"
    assert out["min_clearance_mm"] == pytest.approx(15.0, abs=1e-6)  # the near plane is 15 mm from the face
    assert out["argmin"]["point"] in range(1, 10) and out["argmin"]["surface"] == "box"  # a near plane point, not the eye
    assert out["first_bad"]["tick"] == 0 and out["first_bad"]["step_in_tick"] == 1
    assert cc.check_steps({"c": p[None]}, ["P"], static=box, required_mm=14.0)["ok"] is True


def test_a_camera_turned_away_from_the_box_has_its_eye_as_the_nearest_point_at_25_mm():
    box = cc.StaticSurfaces({"box": _box((0.0, 0.0, -0.075), (0.2, 0.2, 0.05))})
    p = _points(R=np.diag([-1.0, 1.0, -1.0]))  # looks along +z, away from the box; the near plane is then 35 mm from the face
    out = cc.check_steps({"c": p[None]}, ["P"], static=box, required_mm=20.0)
    assert out["ok"] is True and out["min_clearance_mm"] == pytest.approx(25.0, abs=1e-6)
    assert out["argmin"]["point"] == 0  # the eye
    assert out["per_camera_min_mm"]["c"] == pytest.approx(25.0, abs=1e-6)


def test_a_surface_with_no_triangles_measures_nothing():
    empty = cc.StaticSurfaces({"none": np.zeros((0, 3, 3))})
    d, names = empty.clearance_m(np.zeros((2, 3)))
    assert np.all(np.isinf(d)) and all(n is None for n in names)


# ---------------------------------------------------------------------------------------- arms (a fake arm_distance), ticks and steps
def test_an_arm_distance_names_its_surface_and_its_step_as_a_tick_and_a_step_in_tick():
    p = _points()
    path = np.repeat(p[None], 36, axis=0)  # three ticks, the same points at every step

    def arm(step, camera, points):
        return (0.012, "left:Joint_04") if step == 13 else (0.5, "right:Joint_01")

    out = cc.check_steps({"wrist": path}, ["P1", "P2", "P3"], arm_distance=arm)
    fb = out["first_bad"]
    assert (fb["camera"], fb["phase"], fb["tick"], fb["step_in_tick"]) == ("wrist", "P2", 1, 2)
    assert fb["clearance_mm"] == pytest.approx(12.0) and fb["surface"] == "left:Joint_04" and fb["point"] is None


@pytest.mark.parametrize("step", [0, 11, 12, 13, 23, 35])
def test_the_step_number_is_its_tick_and_its_step_in_tick_for_a_moving_camera_beside_a_fixed_one(step):
    p = _points()
    moving, fixed = np.repeat(p[None], 36, axis=0), p[None]
    seen = []

    def arm(s, camera, points):
        seen.append((s, camera, points.shape))
        return (0.001, "knife") if (s == step and camera == "wrist") else None

    out = cc.check_steps({"front": fixed, "wrist": moving}, ["P1", "P2", "P3"], arm_distance=arm)
    fb = out["first_bad"]
    assert (fb["camera"], fb["tick"], fb["step_in_tick"]) == ("wrist", step // 12, step % 12 + 1)
    assert all(shape == (10, 3) for s, cam, shape in seen if cam == "front")  # the fixed camera's one set of points at every step


# ------------------------------------------------------------------------------------------------ cropping and the step limit
def test_cropping_to_the_path_keeps_every_distance_up_to_the_pad():
    rng = np.random.default_rng(3)
    static = cc.StaticSurfaces({"near": _box((0.0, 0.0, -0.1), (0.05, 0.05, 0.05)), "far": _box((1.0, 1.0, 1.0), (0.1, 0.1, 0.1))})
    points = np.vstack([rng.uniform(-0.12, 0.12, size=(200, 3)), [[0.0, 0.0, -0.12]]])  # the last: inside the near box, 30 mm above its
    # bottom face, which lies outside the points' box, so only the pad keeps it
    full_d, full_n = static.clearance_m(points)
    cropped = static.cropped_to(points)
    cut_d, cut_n = cropped.clearance_m(points)
    keep = full_d < cc.CAMERA_CLEARANCE_MM / 1000.0 + 0.05
    assert keep.any()
    assert np.allclose(cut_d[keep], full_d[keep], atol=1e-12) and (cut_n[keep] == full_n[keep]).all()
    assert len(cropped._tris) < len(static._tris)  # the far box is gone


@pytest.mark.parametrize("step_m, too_large", [(0.00499, False), (0.00501, True), (0.006, True)])
def test_an_eye_that_moves_more_than_5_mm_between_steps_fails_the_step_limit(step_m, too_large):
    far = cc.StaticSurfaces({"far": _box((1.0, 0.0, 0.0), (0.05, 0.05, 0.05))})
    p = _points()
    path = np.array([p + np.array([i * step_m, 0.0, 0.0]) for i in range(12)])  # the whole camera moves along x, step_m per step
    out = cc.check_steps({"wrist": path}, ["P"], static=far)
    assert (out["reason"] == "step_too_large") is too_large
    assert out["ok"] is (not too_large)
    assert out["max_eye_step_mm"] == pytest.approx(step_m * 1000.0)


# -------------------------------------------------------------------------------------------- refusals and the shape of the result
def test_the_check_refuses_what_it_cannot_measure():
    p = _points()
    box = cc.StaticSurfaces({"box": _box((0.0, 0.0, -0.075), (0.2, 0.2, 0.05))})
    with pytest.raises(ValueError, match="nothing to measure"):
        cc.check_steps({"c": p[None]}, ["P"])
    with pytest.raises(ValueError, match="shaped"):
        cc.check_steps({"c": p}, ["P"], static=box)  # (10, 3) is not (1 or S, k, 3)
    bad = p[None].copy()
    bad[0, 3, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        cc.check_steps({"c": bad}, ["P"], static=box)
    with pytest.raises(ValueError, match="no phases"):
        cc.check_steps({"c": p[None]}, [], static=box)


def test_the_result_is_plain_json_with_a_bool_ok_and_the_surface_names():
    box = cc.StaticSurfaces({"box": _box((0.0, 0.0, -0.075), (0.2, 0.2, 0.05))})
    out = cc.check_steps({"c": _points()[None]}, ["P"], static=box)
    json.dumps(out)
    assert isinstance(out["ok"], bool) and out["surfaces"] == ["box"] and out["steps"] == 12
    assert out["required_mm"] == 20.0 and cc.CAMERA_CLEARANCE_MM == 20.0 and cc.NEAR_CLIP_M == 0.01  # the coordinator's values


# ------------------------------------------------------- the real episodes: research 1's regression (skip where the files are absent)
@lru_cache(maxsize=None)
def _robot():
    import elrobot_kin as K
    return K.Robot()


def _tick_poses(folder):
    """The left Gripper_Base pose at each tick (the arm base is at world x = -0.10 m, as the runner places it)."""
    st = np.load(folder / "episode.npz")["state"].astype(float)
    G, Rg = [], []
    for t in range(len(st)):
        q = {f"rev_motor_0{i + 1}": float(st[t, i]) for i in range(7)}
        q["rev_motor_08"] = float(st[t, 7])
        TT, _ = _robot().fk(q)
        g = TT["Gripper_Base_v1_1"]
        G.append(g[:3, 3] + np.array([-0.10, 0.0, 0.0]))
        Rg.append(g[:3, :3])
    return np.array(G), np.array(Rg)


def _between_ticks(per_tick):
    """12 physics steps per tick by linear interpolation between the ticks' values (the review's convention, a = k / 12)."""
    steps = []
    for t in range(len(per_tick) - 1):
        for k in range(12):
            a = k / 12.0
            steps.append((1 - a) * per_tick[t] + a * per_tick[t + 1])
    return np.array(steps)


def _old_pedestal():
    return cc.StaticSurfaces({"pedestal_right": _box((0.10, 0.023, -0.04), (0.05, 0.034, 0.04))})


@pytest.mark.parametrize("name, episode, expected_mm", [
    ("s11", "T1_batch20/s11", 0.0365), ("s3", "T1_batch20/s3", 0.0376), ("diag s7", "T1_kp80_diag/s7", 0.0508)])
def test_the_old_left_mount_fails_the_pedestal_at_the_reviewed_distances(name, episode, expected_mm):
    folder = EPISODES / episode
    if not (folder / "episode.npz").exists():
        pytest.skip(f"{folder}/episode.npz is not on this machine")
    M = json.loads(WRIST_MOUNTS.read_text(encoding="utf-8"))
    t_G = np.asarray(M["left"]["T_G_cam"]["position_m"], float)
    R_G = np.asarray(M["left"]["T_G_cam"]["rotation_matrix"], float)
    cam = M["camera"]
    G, Rg = _tick_poses(folder)
    per_tick = np.array([cc.camera_points(G[t] + Rg[t] @ t_G, Rg[t] @ R_G, cam["focal_px"], cam["width"], cam["height"])
                         for t in range(len(G))])
    steps = _between_ticks(per_tick)
    out = cc.check_steps({"wrist_left": steps}, ["P"] * (len(steps) // 12), static=_old_pedestal(), arm_distance=None)
    assert out["ok"] is False and out["reason"] == "clearance"
    assert out["min_clearance_mm"] == pytest.approx(expected_mm, abs=0.0006)
    if episode == "T1_batch20/s3":
        assert out["argmin"]["tick"] == 18  # the closest approach is near tick 18


def test_the_screen_candidate_passes_the_pedestal_by_100_mm_with_its_eye_alone():
    if not SCREEN.exists():
        pytest.skip(f"{SCREEN} is not on this machine")
    shortlist = json.loads(SCREEN.read_text(encoding="utf-8"))["shortlist"]
    cand = [c for c in shortlist if c["r"] == 0.15 and c["el"] == 50 and c["az"] == 255]
    assert len(cand) == 1
    t_G = np.asarray(cand[0]["t_G"], float)
    for episode in ("T1_batch20/s11", "T1_batch20/s3", "T1_kp80_diag/s7"):
        folder = EPISODES / episode
        if not (folder / "episode.npz").exists():
            pytest.skip(f"{folder}/episode.npz is not on this machine")
        G, Rg = _tick_poses(folder)
        eyes = np.array([(G[t] + Rg[t] @ t_G)[None] for t in range(len(G))])  # one point per camera: the eye
        steps = _between_ticks(eyes)
        phases = ["P"] * (len(steps) // 12)
        out = cc.check_steps({"wrist_left": steps}, phases, static=_old_pedestal(), arm_distance=None)
        # the reference: the whole pedestal, uncropped, so the least distance is exact (a cropped one may be an upper bound beyond the pad)
        ref = cc.check_steps({"wrist_left": steps}, phases, static=_old_pedestal(), arm_distance=None, static_chunk_steps=10**9,
                             static_pad_m=float("inf"))
        assert out["ok"] is True and ref["min_exact"] is True and ref["min_clearance_mm"] >= 100.0, (episode, ref["min_clearance_mm"])


# -------------------------------------------- the boundaries the review asked to be exact: binary fractions, hit exactly
def test_an_eye_move_of_exactly_the_step_limit_passes_and_just_over_it_fails():
    far = cc.StaticSurfaces({"far": _box((1.0, 0.0, 0.0), (0.05, 0.05, 0.05))})
    p = _points()
    required = 15.625  # the step limit is a quarter of it: 3.90625 mm, a binary fraction
    limit_m = 2.0 ** -8  # 0.00390625 m is exactly 3.90625 mm
    for step_m, expect_ok in ((limit_m, True), (limit_m * (1 + 1e-9), False)):
        path = np.array([p + np.array([i * step_m, 0.0, 0.0]) for i in range(12)])
        out = cc.check_steps({"wrist": path}, ["P"], static=far, required_mm=required)
        assert out["ok"] is expect_ok, (step_m, out["max_eye_step_mm"])


def test_steps_below_counts_the_steps_at_which_some_camera_is_below_the_requirement():
    box = cc.StaticSurfaces({"box": _box((0.0, 0.0, -0.075), (0.2, 0.2, 0.05))})
    out = cc.check_steps({"c": _points()[None]}, ["P"], static=box, required_mm=20.0)
    assert out["steps"] == 12 and out["steps_below"] == 12  # every one of the tick's 12 steps is at 15 mm
    assert cc.check_steps({"c": _points()[None]}, ["P"], static=box, required_mm=14.0)["steps_below"] == 0


def test_the_first_bad_point_is_the_earliest_in_time_not_the_last():
    p = _points()
    path = np.repeat(p[None], 36, axis=0)

    def arm(step, camera, points):
        return {13: (0.012, "left:Joint_04"), 25: (0.005, "right:Joint_01")}.get(step)

    out = cc.check_steps({"wrist": path}, ["P1", "P2", "P3"], arm_distance=arm)
    assert out["first_bad"]["tick"] == 1 and out["first_bad"]["step_in_tick"] == 2  # step 13, not step 25
    assert out["min_clearance_mm"] == pytest.approx(5.0) and out["argmin"]["tick"] == 2  # the least is at step 25


def test_camera_points_take_the_half_widths_from_the_width_and_the_height_each():
    W, H = 200, 100  # a rectangular sensor: the x half width and the y half width differ
    p = cc.camera_points(np.zeros(3), np.eye(3), FOCAL_PX, W, H)
    hw, hh = 0.01 * (W / 2) / FOCAL_PX, 0.01 * (H / 2) / FOCAL_PX
    assert hw != pytest.approx(hh)
    assert np.allclose(p[1], [-hw, -hh, -0.01]) and np.allclose(p[9], [hw, hh, -0.01])
    assert np.allclose(p[3], [-hw, hh, -0.01])  # sx -1, sy +1


def test_the_step_limit_measures_the_whole_move_of_the_eye_not_one_axis():
    far = cc.StaticSurfaces({"far": _box((1.0, 0.0, 0.0), (0.05, 0.05, 0.05))})
    p = _points()
    path = np.array([p + np.array([0.0, i * 0.006, 0.0]) for i in range(12)])  # 6 mm a step along y only
    out = cc.check_steps({"wrist": path}, ["P"], static=far)
    assert out["reason"] == "step_too_large" and out["max_eye_step_mm"] == pytest.approx(6.0)


def test_steps_below_counts_a_step_once_however_many_cameras_are_below():
    box = cc.StaticSurfaces({"box": _box((0.0, 0.0, -0.075), (0.2, 0.2, 0.05))})
    p = _points()
    out = cc.check_steps({"left": p[None], "right": p[None]}, ["P"], static=box, required_mm=20.0)
    assert out["steps"] == 12 and out["steps_below"] == 12  # two cameras, the same 12 steps
    assert out["per_camera_min_mm"]["left"] == pytest.approx(15.0, abs=1e-6)


def test_a_point_exactly_at_the_requirement_is_not_below_it():
    class Exact:
        names = ["surface"]

        def clearance_m(self, points):  # exactly 15.625 mm: a binary fraction, so no rounding in the comparison
            P = np.asarray(points)
            return np.full(len(P), 0.015625), np.array(["surface"] * len(P), dtype=object)

    out = cc.check_steps({"c": _points()[None]}, ["P"], static=Exact(), required_mm=15.625)
    assert out["ok"] is True and out["first_bad"] is None and out["min_clearance_mm"] == 15.625
    assert cc.check_steps({"c": _points()[None]}, ["P"], static=Exact(), required_mm=15.6251)["ok"] is False


def test_an_arm_at_the_same_distance_as_a_static_surface_leaves_the_static_surface_named():
    class Exact:
        names = ["surface"]

        def clearance_m(self, points):
            n = len(np.asarray(points))
            return np.full(n, 0.015625), np.array(["surface"] * n, dtype=object)  # 15.625 mm, exactly

    out = cc.check_steps({"c": _points()[None]}, ["P"], static=Exact(), arm_distance=lambda s, c, pts: (0.015625, "arm"),
                         required_mm=20.0)
    assert out["argmin"]["surface"] == "surface" and out["argmin"]["point"] is not None  # a tie keeps the static surface


def test_the_surface_named_is_the_one_that_owns_the_nearest_triangle():
    far = _box((1.0, 0.0, 0.0), (0.05, 0.05, 0.05))  # its top face is at z = 0.05
    near = _box((0.0, 0.0, 0.1), (0.05, 0.05, 0.05))  # its top face is at z = 0.15
    static = cc.StaticSurfaces({"first": far, "second": near})
    d, names = static.clearance_m(np.array([[0.0, 0.0, 0.2], [1.0, 0.0, 0.2]]))
    assert list(names) == ["second", "first"]
    assert d[0] == pytest.approx(0.05) and d[1] == pytest.approx(0.15)


def test_one_fast_step_among_slow_ones_fails_the_step_limit():
    far = cc.StaticSurfaces({"far": _box((1.0, 0.0, 0.0), (0.05, 0.05, 0.05))})
    p = _points()
    moves = np.array([0.0001] * 5 + [0.006] + [0.0001] * 5)  # slow steps, and one 6 mm step among them
    positions = np.concatenate([[0.0], np.cumsum(moves)])
    path = np.array([p + np.array([x, 0.0, 0.0]) for x in positions])
    out = cc.check_steps({"wrist": path}, ["P"], static=far)
    assert out["reason"] == "step_too_large" and out["max_eye_step_mm"] == pytest.approx(6.0)


# ------------------------------------------------- blocks of steps and the crop: the same answers as one whole query (the 0663a3e fix)
def _small_scan(rng, n=900):
    """Random small triangles over a 0.5 m square, lying flat near z = 0 (the kitchen's surfaces are like this under the wrist cameras)."""
    centres = rng.uniform(-0.25, 0.25, size=(n, 3)) * np.array([1.0, 1.0, 0.04])
    return centres[:, None, :] + rng.uniform(-0.02, 0.02, size=(n, 3, 3))


def _moving_camera(steps=60, height=0.05):
    """A camera path over the scan, 10 points a step (camera_points, with an identity pose), S steps."""
    s = np.linspace(0.0, 1.0, steps)  # a 2 mm step at most: the step limit (5 mm) is not what these tests measure
    eyes = np.c_[0.02 * np.cos(6 * s), 0.02 * np.sin(4 * s), height + 0.005 * np.sin(9 * s)]
    return np.array([cc.camera_points(e, np.eye(3), FOCAL_PX, WIDTH, HEIGHT) for e in eyes])


def test_blocks_of_steps_read_the_whole_surface_query_up_to_the_pad_and_only_bound_it_beyond():
    rng = np.random.default_rng(11)
    tris = _small_scan(rng)
    static = cc.StaticSurfaces({"scan": tris})
    P = _moving_camera()
    full_d, full_n = static.clearance_m(P.reshape(-1, 3))
    blocked_mm, blocked_n = cc._static_distances(static, P, 7, cc.STATIC_PAD_M)
    full_mm = full_d * 1000.0
    keep = full_mm <= cc.STATIC_PAD_M * 1000.0
    assert keep.sum() > 0.5 * keep.size, "the path must sit near the scan for the check to mean anything"
    assert np.allclose(blocked_mm.reshape(-1)[keep.reshape(-1)], full_mm[keep], atol=1e-9)
    assert (blocked_n.reshape(-1)[keep.reshape(-1)] == full_n[keep]).all()
    beyond = ~keep.reshape(-1)
    assert np.all(blocked_mm.reshape(-1)[beyond] >= full_mm[beyond] - 1e-9)  # an upper bound, never below the true distance


def test_the_check_gives_the_same_verdict_and_least_distance_as_one_whole_query_when_the_least_is_within_the_pad():
    rng = np.random.default_rng(12)
    static = cc.StaticSurfaces({"scan": _small_scan(rng)})
    P = _moving_camera()
    whole =cc.check_steps({"wrist": P}, ["P2b"] * (len(P) // 12), static=static, static_chunk_steps=10**9, static_pad_m=float("inf"))
    blocked = cc.check_steps({"wrist": P}, ["P2b"] * (len(P) // 12), static=static, static_chunk_steps=7)
    assert whole["min_exact"] is True and whole["min_clearance_mm"] <= cc.STATIC_PAD_M * 1000.0, whole["min_clearance_mm"]
    assert blocked["ok"] == whole["ok"] and blocked["reason"] == whole["reason"]
    assert blocked["first_bad"] == whole["first_bad"] and blocked["steps_below"] == whole["steps_below"]
    assert blocked["min_exact"] is True
    assert blocked["min_clearance_mm"] == whole["min_clearance_mm"]
    assert blocked["argmin"] == whole["argmin"] and blocked["per_camera_min_mm"] == whole["per_camera_min_mm"]


def test_a_path_beyond_the_pad_everywhere_reads_no_least_distance_and_still_passes():
    far = cc.StaticSurfaces({"far": _box((1.0, 1.0, 1.0), (0.05, 0.05, 0.05))})  # no triangle within a block's box plus the pad
    P = _moving_camera()
    out = cc.check_steps({"wrist": P}, ["P2b"] * (len(P) // 12), static=far, static_chunk_steps=7)
    assert out["ok"] is True and out["first_bad"] is None
    assert out["min_clearance_mm"] is None and out["min_exact"] is False and out["min_status"] == cc.BEYOND
    assert out["argmin"]["status"] == cc.BEYOND and out["argmin"]["clearance_mm"] is None and out["argmin"]["surface"] is None
    assert out["per_camera_min_mm"] == {"wrist": None} and out["per_camera_status"] == {"wrist": cc.BEYOND}
    assert out["pad_mm"] == cc.STATIC_PAD_M * 1000.0 and out["static_chunk_steps"] == 7


def test_a_block_queries_only_its_steps_and_their_box_and_pad(monkeypatch):
    """Structure: a moving camera is queried in blocks of the chunk size, each block against a surface cropped to it (fewer triangles)."""
    rng = np.random.default_rng(13)
    tris = _small_scan(rng, n=3000)
    static = cc.StaticSurfaces({"scan": tris})
    sizes = []
    original = cc.StaticSurfaces.clearance_m

    def spy(self, points):
        sizes.append((len(points), len(self._tris)))
        return original(self, points)

    monkeypatch.setattr(cc.StaticSurfaces, "clearance_m", spy)
    P = _moving_camera(steps=120)
    cc.check_steps({"wrist": P}, ["P2b"] * 10, static=static, static_chunk_steps=50)
    assert [n for n, _ in sizes] == [500, 500, 200]  # 50 steps of 10 points, then 50, then 20
    assert max(t for _, t in sizes) < len(tris)  # every block sees fewer triangles than the whole surface


def _plane_at_zero():
    """A square of two triangles at z = 0, 1 m wide: every point above it reads its height."""
    return cc.StaticSurfaces({"plane": np.array([[[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
                                                 [[-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]])})


def _path_with_jump(steps, jump_before, jump_mm, height=0.1):
    """A camera path: 0.5 mm between steps, and one step of jump_mm into step jump_before (the step from jump_before - 1 to jump_before)."""
    x = np.arange(steps) * 0.0005
    x[jump_before:] += jump_mm / 1000.0 - 0.0005
    eyes = np.c_[x, np.zeros(steps), np.full(steps, height)]
    return np.array([cc.camera_points(e, np.eye(3), FOCAL_PX, WIDTH, HEIGHT) for e in eyes])


@pytest.mark.parametrize("chunk, boundary", [(50, 50), (7, 7), (50, 30)])
def test_a_step_jump_across_a_block_boundary_is_too_large_as_anywhere_else(chunk, boundary):
    """The eye's step is read over the whole path, so a jump on a block's edge (or inside a block) is the same step_too_large."""
    P = _path_with_jump(96, boundary, 6.0)
    far = cc.StaticSurfaces({"far": _box((1.0, 1.0, 1.0), (0.05, 0.05, 0.05))})
    out = cc.check_steps({"wrist": P}, ["P2b"] * 8, static=far, static_chunk_steps=chunk)
    ref = cc.check_steps({"wrist": P}, ["P2b"] * 8, static=far, static_chunk_steps=10**9)
    assert out["reason"] == "step_too_large" and out["max_eye_step_mm"] == pytest.approx(6.0, abs=1e-6)
    assert out["reason"] == ref["reason"] and out["max_eye_step_mm"] == ref["max_eye_step_mm"]


@pytest.mark.parametrize("chunk", [7, 50])
def test_a_violation_in_the_second_block_is_the_first_in_step_order_and_steps_below_counts_the_whole_path(chunk):
    """The eye sinks 4 mm a step from the step 51 on; the first point under 20 mm is step 56, in the second block of 50 (and a later block
    of 7). first_bad and steps_below come from the whole path, not from one block."""
    steps = 96
    z = np.full(steps, 0.05)
    for k in range(51, steps):
        z[k] = max(0.05 - 0.004 * (k - 51 + 1), 0.0)
    P = np.array([cc.camera_points(e, np.eye(3), FOCAL_PX, WIDTH, HEIGHT) for e in np.c_[np.zeros(steps), np.zeros(steps), z]])
    phases = ["P2b"] * 8
    out = cc.check_steps({"wrist": P}, phases, static=_plane_at_zero(), static_chunk_steps=chunk)
    ref = cc.check_steps({"wrist": P}, phases, static=_plane_at_zero(), static_chunk_steps=10**9, static_pad_m=float("inf"))
    assert out["reason"] == "clearance" and out["ok"] is False
    assert out["first_bad"]["tick"] == 4 and out["first_bad"]["step_in_tick"] == 9  # step 56: tick 4, step 9 of it
    assert out["first_bad"]["clearance_mm"] == pytest.approx(16.0, abs=1e-6) and out["first_bad"]["status"] == cc.WITHIN
    assert out["steps_below"] == 96 - 56 == ref["steps_below"]  # 40 steps, counted across the blocks
    assert out["first_bad"] == ref["first_bad"]


def test_a_distance_within_the_pad_is_within_and_one_beyond_is_beyond_and_nothing_to_measure_is_no_surface():
    """The three statuses of a camera's least distance, each stated, never a number that is not measured."""
    P = _moving_camera()
    phases = ["P2b"] * (len(P) // 12)
    near = cc.check_steps({"wrist": P}, phases, static=_plane_at_zero())
    assert near["per_camera_status"] == {"wrist": cc.WITHIN} and near["min_status"] == cc.WITHIN and near["min_exact"] is True
    assert near["per_camera_min_mm"]["wrist"] is not None and near["argmin"]["clearance_mm"] is not None
    far = cc.check_steps({"wrist": P}, phases, static=cc.StaticSurfaces({"far": _box((1.0, 1.0, 1.0), (0.05, 0.05, 0.05))}))
    assert far["per_camera_status"] == {"wrist": cc.BEYOND} and far["min_status"] == cc.BEYOND
    assert far["per_camera_min_mm"] == {"wrist": None} and far["min_clearance_mm"] is None
    none = cc.check_steps({"wrist": P}, phases, static=None, arm_distance=lambda s, c, pts: None)
    assert none["per_camera_status"] == {"wrist": cc.NO_SURFACE} and none["min_status"] == cc.NO_SURFACE
    assert none["argmin"]["status"] == cc.NO_SURFACE and none["pad_mm"] is None and none["static_chunk_steps"] is None
    empty = cc.check_steps({"wrist": P}, phases, static=cc.StaticSurfaces({"none": np.zeros((0, 3, 3))}))
    assert empty["per_camera_status"] == {"wrist": cc.NO_SURFACE} and empty["min_status"] == cc.NO_SURFACE
    for out in (near, far, none, empty):
        json.dumps(out)


def test_a_distance_exactly_at_the_pad_reads_within_the_pad():
    """The pad is inclusive: a point 0.0625 m above a plane, with the pad at 0.0625 m (binary fractions, so exact), is within_pad at 62.5 mm.

    Guards the comparison: a '<' in place of '<=' would make this beyond_pad (a mutant the pad test must catch)."""
    plane = cc.StaticSurfaces({"plane": np.array([[[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
                                                  [[-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]])})
    points = {"c": np.array([[[0.0, 0.0, 0.0625]]])}  # (1, 1, 3): one fixed point
    out = cc.check_steps(points, ["P"], static=plane, static_pad_m=0.0625)
    assert out["pad_mm"] == 62.5
    assert out["static_argmin"]["clearance_mm"] == 62.5 and out["static_argmin"]["status"] == cc.WITHIN
    assert out["per_camera_static_status"] == {"c": cc.WITHIN} and out["min_status"] == cc.WITHIN and out["min_exact"] is True
