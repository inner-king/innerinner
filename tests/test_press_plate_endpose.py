# SPDX-License-Identifier: Apache-2.0
"""The plate's velocity on every partial substep, from the solver's own ``advance`` (2026-11-15, coordinator's request).

``advance`` must ask a moving press plate for its pose at the END of each partial substep. Asking for the middle pose made the
last, shorter substep's velocity (1 + f) / (2 f) times too large (f = dt_last / dt). With the end pose, a straight-line
trajectory gives the same velocity on every partial substep, the last one included, and the displacements add up to the
commanded motion.
"""

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.press_plate import PenaltyParams, PressPlateState  # noqa: E402

DX = 4.0e-3
HU, HV = 3.0e-3, 9.4e-3
CFG = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03)
V_DOWN = 3.0e-3  # m/s, the plate's speed along -z
U_ALONG = 1.5e-3  # m/s, along +x at the same time
W_YAW = 0.4  # rad/s, the plate turns about z at the same time
C0 = np.array([0.0, 0.0, 0.0])  # the centre's start, set once the block is known
YAW0 = 0.2


class _Line:
    """A straight-line trajectory: the centre moves at constant velocity, the yaw turns at a constant rate."""

    def __init__(self, c0, yaw0):
        self.c0, self.yaw0 = np.asarray(c0, float), float(yaw0)

    def state(self, t):
        centre = self.c0 + np.array([U_ALONG * t, 0.0, -V_DOWN * t])
        return centre, self.yaw0 + W_YAW * t

    @property
    def velocity(self):
        return np.array([U_ALONG, 0.0, -V_DOWN])


def _sim_and_track():
    sim = MPMCuttingSim(FIRM_TOFU, (0.032, 0.024, 0.016), config=CFG, device="cpu")
    sim.advance(0.0)  # no motion, just the block built
    top = float(sim.positions()[:, 2].max()) + 0.5 * DX / CFG.particles_per_axis
    c = 0.5 * (sim.block_min + sim.block_max)
    track = _Line([c[0], c[1], top + 0.02], YAW0)
    centre0, yaw0 = track.state(sim.time)
    sim.set_press_plate(PressPlateState(centre0, yaw0, HU, HV, friction=0.0, footprint="penalty",
                                        penalty=PenaltyParams(kappa=0.5, eta=1.0)))
    return sim, track


@pytest.mark.parametrize("f", [0.3, 0.485, 0.7, 1.0])
def test_every_partial_substep_moves_the_plate_at_the_straight_line_velocity(f):
    sim, track = _sim_and_track()
    seen = []
    original = sim.substep

    def recording(dt):
        seen.append((float(dt), sim._press.velocity.copy()))
        original(dt)

    sim.substep = recording  # advance calls self.substep, so this records each partial substep's plate velocity
    t_start = sim.time
    t_end = t_start + (2 + f) * sim.dt  # two full substeps and a partial one of fraction f
    sim.advance(t_end, press_trajectory=track)

    assert len(seen) == 3
    assert seen[-1][0] == pytest.approx(f * sim.dt, rel=1e-9)  # the last substep is the short one
    for dt_k, v_k in seen:
        assert v_k == pytest.approx(track.velocity, rel=1e-9, abs=1e-15)  # the straight-line velocity on every substep


@pytest.mark.parametrize("f", [0.3, 0.485, 0.7, 1.0])
def test_the_substep_displacements_add_up_to_the_commanded_motion(f):
    sim, track = _sim_and_track()
    seen = []
    original = sim.substep

    def recording(dt):
        seen.append((float(dt), sim._press.velocity.copy()))
        original(dt)

    sim.substep = recording
    t_start = sim.time
    t_end = t_start + (2 + f) * sim.dt
    sim.advance(t_end, press_trajectory=track)
    moved = sum(v * dt for dt, v in seen)
    commanded = track.state(t_end)[0] - track.state(t_start)[0]
    assert moved == pytest.approx(commanded, abs=1e-12)


@pytest.mark.parametrize("f", [0.3, 0.485, 0.7, 1.0])
def test_the_plate_ends_at_the_end_pose_centre_and_yaw(f):
    sim, track = _sim_and_track()
    t_end = sim.time + (2 + f) * sim.dt
    sim.advance(t_end, press_trajectory=track)
    centre, yaw = track.state(t_end)
    assert sim._press.centre == pytest.approx(centre, abs=1e-12)
    assert sim._press.yaw == pytest.approx(yaw, abs=1e-12)
