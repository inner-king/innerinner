# SPDX-License-Identifier: Apache-2.0
"""The probe port built from the step's joints (scripts/elrobot/twoarm/t2_visual_probe.make_probe_step) on CPU: the parts are placed by the same
kinematics as the two-arm gap, the particles come from a read that this test supplies (the simulator's read is the only part that needs the GPU).

The checks: the least value and its part equal the reference (the planes probe, unpruned, on the same placed poses) element by element; a jaw
particle names the jaw part and a knife particle the knife part; a step without joints raises (the loop counts it); non-finite joints give an
unmeasured step; the read happens once per call; the rebuild count is the cache's; a mismatch of parts and names is refused.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_visual_probe as V  # noqa: E402

LINKS = ["Gripper_Jaw_02_v1_1", "Gripper_Base_v1_1"]  # link parts 0 and 1 (both arms use these names)
KNIFE = ["knife_blade"]  # the knife part follows the links: index 2
Q16 = np.array([0.1, -0.2, 0.3, 0.4, -0.1, 0.2, 0.05, 2.0, 0.1, 0.25, -0.15, 0.3, 0.2, -0.1, 0.4, 2.2])
HALF = 0.01
T_KNIFE = np.eye(4)  # the knife mount: 5 cm off the gripper base, so the knife and the base do not coincide
T_KNIFE[0, 3] = 0.05


@pytest.fixture(scope="module")
def robot():
    import elrobot_kin as ek
    return ek.Robot()


def _cube(half=HALF):
    return np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], dtype=float)


def _parts():
    return [V.PartPlanes(_cube()) for _ in range(len(LINKS) + len(KNIFE))]


def _frame():
    """A rig-to-solver map with a yaw and a shift, so the conversion is not the identity."""
    a = 0.4
    A = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    b = np.array([0.31, -0.12, -0.06])
    rig_from_solver = np.eye(4)
    rig_from_solver[:3, :3], rig_from_solver[:3, 3] = A, b
    return rig_from_solver


def _rig_placed(robot, q):
    """The parts' poses in the rig frame, in the probe's order: the left arm's links, the right arm's, the knife."""
    import arm_poses
    from arm_ik import BASE_WORLD_M
    from t2_knife_path import _knife_world
    left = arm_poses.arm_link_poses(robot, q[0:7], q[7], BASE_WORLD_M["left"])
    right = arm_poses.arm_link_poses(robot, q[8:15], q[15], BASE_WORLD_M["right"])
    placed = []
    for poses in (left, right):
        for k, name in enumerate(LINKS):
            if name in poses:
                placed.append((k, poses[name]))
    kw = _knife_world(robot, q[8:15], T_KNIFE)
    for j in range(len(KNIFE)):
        placed.append((len(LINKS) + j, kw))
    return placed


def _particles(robot, q, rng, n=600):
    """Rig-frame particles: a cloud around the left jaw's origin, plus far ones."""
    import arm_poses
    from arm_ik import BASE_WORLD_M
    left = arm_poses.arm_link_poses(robot, q[0:7], q[7], BASE_WORLD_M["left"])
    jaw = left[LINKS[0]][:3, 3]
    near = jaw + rng.uniform(-0.03, 0.03, size=(n, 3))
    far = rng.uniform(-0.5, 0.5, size=(40, 3))
    return np.vstack([near, far])


def test_the_closure_gives_the_reference_least_value_and_part_element_by_element(robot):
    parts = _parts()
    frame = _frame()
    rng = np.random.default_rng(0)
    P_rig = _particles(robot, Q16, rng)
    P_solver = (P_rig - frame[:3, 3]) @ frame[:3, :3]  # the simulator's read, in the solver's frame (the inverse of the rig map)
    cache = V.Cache()
    step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE, robot=robot, T_knife=T_KNIFE,
                             read_positions=lambda: P_solver, rig_from_solver=frame, cache=cache)
    min_m, part, rebuilds = step(1, SimpleResult(Q16))
    placed = _rig_placed(robot, Q16)
    best, placed_index = V.probe_step_unpruned_clamped(parts, placed, P_rig)
    i = int(np.nanargmin(best))
    assert min_m == pytest.approx(float(best[i]), abs=1e-12)
    assert part == placed[int(placed_index[i])][0]
    assert rebuilds == cache.rebuilds == 1


def test_a_particle_at_the_jaw_names_the_jaw_part_and_one_at_the_knife_names_the_knife(robot):
    parts = _parts()
    frame = _frame()
    import arm_poses
    from arm_ik import BASE_WORLD_M
    from t2_knife_path import _knife_world
    left = arm_poses.arm_link_poses(robot, Q16[0:7], Q16[7], BASE_WORLD_M["left"])
    knife_origin = _knife_world(robot, Q16[8:15], T_KNIFE)[:3, 3]
    for centre, want in ((left[LINKS[0]][:3, 3], 0), (knife_origin, len(LINKS))):
        P_rig = np.array([centre])
        P_solver = (P_rig - frame[:3, 3]) @ frame[:3, :3]
        step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE, robot=robot, T_knife=T_KNIFE,
                                 read_positions=lambda P=P_solver: P, rig_from_solver=frame, cache=V.Cache())
        min_m, part, _ = step(1, SimpleResult(Q16))
        assert part == want and min_m == pytest.approx(-HALF, abs=1e-9)  # the centre of a cube: minus its half side


def test_a_step_without_joints_raises_and_non_finite_joints_are_unmeasured(robot):
    parts = _parts()
    frame = _frame()
    P_solver = np.zeros((4, 3))
    step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE, robot=robot, T_knife=T_KNIFE,
                             read_positions=lambda: P_solver, rig_from_solver=frame, cache=V.Cache())
    with pytest.raises(ValueError, match="no joints"):
        step(4, SimpleResult(None))
    bad = Q16.copy()
    bad[3] = np.nan
    min_m, part, _ = step(5, SimpleResult(bad))
    assert np.isnan(min_m) and part == -1


def test_the_read_happens_once_per_call_and_the_rebuild_count_is_the_cache_s(robot):
    parts = _parts()
    frame = _frame()
    reads = []
    P_solver = np.zeros((3, 3))

    def read():
        reads.append(1)
        return P_solver

    cache = V.Cache()
    step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE, robot=robot, T_knife=T_KNIFE,
                             read_positions=read, rig_from_solver=frame, cache=cache)
    step(1, SimpleResult(Q16))
    step(2, SimpleResult(Q16))
    assert len(reads) == 2  # one read per call, no more
    assert cache.rebuilds == 1  # the second step reuses the list
    _min, _part, rebuilds = step(3, SimpleResult(Q16 + 1.0))  # the arms moved far: a new list
    assert rebuilds == cache.rebuilds


def test_parts_that_do_not_match_the_names_are_refused(robot):
    with pytest.raises(ValueError, match="parts"):
        V.make_probe_step(parts_planes=_parts()[:2], link_names=LINKS, knife_names=KNIFE, robot=robot, T_knife=T_KNIFE,
                          read_positions=lambda: np.zeros((1, 3)), rig_from_solver=_frame(), cache=V.Cache())


class SimpleResult:
    """A physics step's result with the joints the probe reads (q16)."""

    def __init__(self, q16):
        self.q16 = q16


def test_a_particle_at_the_right_jaw_is_found_through_the_right_arm(robot):
    """The right arm's links are placed from q[8:15] at the right base, so a particle at the right jaw is inside the jaw's part: the least value is
    the jaw's depth, while the left arm's jaw is far away. A closure that ignores the right arm (or reads its joints from the wrong slice) misses it."""
    import arm_poses
    from arm_ik import BASE_WORLD_M
    parts = _parts()
    frame = _frame()
    right = arm_poses.arm_link_poses(robot, Q16[8:15], Q16[15], BASE_WORLD_M["right"])
    centre = right[LINKS[0]][:3, 3]
    P_solver = (np.array([centre]) - frame[:3, 3]) @ frame[:3, :3]
    step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE, robot=robot, T_knife=T_KNIFE,
                             read_positions=lambda: P_solver, rig_from_solver=frame, cache=V.Cache())
    min_m, part, _ = step(1, SimpleResult(Q16))
    assert min_m == pytest.approx(-HALF, abs=1e-9) and part == 0


KNIFE3 = ["knife_blade", "knife_bolster", "knife_handle"]  # the knife's three parts (exact_clearance.KNIFE_PARTS), in the knife frame
OFFSET = {"knife_blade": -0.05, "knife_bolster": 0.0, "knife_handle": 0.05}  # along the knife's x: the three parts do not overlap


def _knife3_parts():
    links = [V.PartPlanes(_cube()) for _ in LINKS]
    knife = [V.PartPlanes(_cube() + np.array([OFFSET[n], 0.0, 0.0])) for n in KNIFE3]
    return links + knife


def _knife_point(robot, offset):
    from t2_knife_path import _knife_world
    kw = _knife_world(robot, Q16[8:15], T_KNIFE)
    return kw[:3, :3] @ np.array([offset, 0.0, 0.0]) + kw[:3, 3]


def test_the_bolster_minimum_is_over_the_bolster_and_handle_only_and_never_the_blade(robot):
    parts = _knife3_parts()
    frame = _frame()
    centre_of = {"bolster": _knife_point(robot, 0.0), "blade": _knife_point(robot, OFFSET["knife_blade"])}
    for which, want_bolster in (("bolster", -HALF), ("blade", None)):
        P_solver = (np.array([centre_of[which]]) - frame[:3, 3]) @ frame[:3, :3]
        step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE3, robot=robot, T_knife=T_KNIFE,
                                 read_positions=lambda P=P_solver: P, rig_from_solver=frame, cache=V.Cache(),
                                 bolster_names=["knife_bolster", "knife_handle"])
        min_m, part, _rebuilds, bolster_m = step(1, SimpleResult(Q16))
        if which == "bolster":
            assert bolster_m == pytest.approx(-HALF, abs=1e-9) and part == len(LINKS) + 1
        else:
            assert min_m == pytest.approx(-HALF, abs=1e-9) and part == len(LINKS)  # the blade gives the least value
            assert bolster_m > 0.0  # but the bolster clearance does not count the blade: it is the bolster's own distance, positive


def test_the_three_value_result_is_kept_without_bolster_names(robot):
    parts = _knife3_parts()
    frame = _frame()
    step = V.make_probe_step(parts_planes=parts, link_names=LINKS, knife_names=KNIFE3, robot=robot, T_knife=T_KNIFE,
                             read_positions=lambda: np.zeros((2, 3)), rig_from_solver=frame, cache=V.Cache())
    assert len(step(1, SimpleResult(Q16))) == 3


def test_the_blade_cannot_be_named_as_a_bolster_part(robot):
    with pytest.raises(ValueError, match="other than the blade"):
        V.make_probe_step(parts_planes=_knife3_parts(), link_names=LINKS, knife_names=KNIFE3, robot=robot, T_knife=T_KNIFE,
                          read_positions=lambda: np.zeros((1, 3)), rig_from_solver=_frame(), cache=V.Cache(),
                          bolster_names=["knife_blade"])
