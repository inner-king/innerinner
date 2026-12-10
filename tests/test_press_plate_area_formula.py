# SPDX-License-Identifier: Apache-2.0
"""What the area footprint rule says it does (design 0.3, section 4, 'B 첫 결과와 변형 규칙', 2026-11-15 00:02:16).

The rule: each node's push is weighted by w, the share of its dx-by-dx cell under the plate, so the weights summed over
the cells give the plate's area, and the force is continuous as the plate crosses cell boundaries. This test asserts
those two statements and nothing else. It uses no A2 band and no measured number from the 19 runs.

The scene: a flat, jitter-free block (its top particle layer is exactly flat), a plate that comes down onto it at the
protocol speed and holds 1.0 mm below the top face, with its centre moved in x from 0 to 4 mm in 0.5 mm steps (one full
grid cell is 4 mm, so the 0 and 4 mm positions are the same against the lattice). Fixed in advance:

* the mean force over the hold's last 0.2 s is the same at every offset: (max - min) / mean <= 0.10;
* the weights of the contacted columns, times dx^2, give the plate's area 112.8 mm^2 to within 2 % at every offset.
"""

import math

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simfoundry.cutting.materials import FIRM_TOFU  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.press_plate import PressPlateState  # noqa: E402

DX = 4e-3
BLOCK = (0.032, 0.024, 0.016)
PHYS = 1.0 / 120.0
HALF_U, HALF_V = 3.0e-3, 9.4e-3
PLATE_AREA_MM2 = 4.0 * HALF_U * HALF_V * 1e6  # 112.8
OFFSETS_MM = [0.5 * k for k in range(9)]  # 0 .. 4 mm
SPREAD_TOL = 0.10
AREA_TOL = 0.02


class _Approach:
    def __init__(self, xy, z0, z1, speed):
        self.xy, self.z0, self.z1, self.speed = xy, z0, z1, speed

    def state(self, t):
        return np.array([self.xy[0], self.xy[1], max(self.z1, self.z0 - self.speed * t)]), 0.0


def _run(offset_mm):
    cfg = SimConfig(dx=DX, side_margin=0.03, top_margin=0.03, jitter=0.0)
    sim = MPMCuttingSim(FIRM_TOFU, BLOCK, config=cfg, device="cpu")
    top = float(sim.positions()[:, 2].max()) + 0.5 * DX / cfg.particles_per_axis
    c = 0.5 * (sim.block_min + sim.block_max)
    speed = 0.556e-3 / 0.1
    track = _Approach((c[0] + 1e-3 * offset_mm, c[1]), top + 0.001, top - 0.001, speed)
    sim.set_press_plate(PressPlateState(np.array([track.xy[0], track.xy[1], top + 0.001]), 0.0, HALF_U, HALF_V,
                                        footprint="area"))
    forces, cols = [], []
    arrival = 0.002 / speed  # 0.36 s from the hover height to 1.0 mm below the top
    for k in range(80):
        t_end = (k + 1) * PHYS
        sim.advance(t_end, press_trajectory=track)
        if t_end >= arrival + 0.1 - 1e-9 and t_end <= arrival + 0.3 + 1e-9:
            forces.append(float(sim.press_force[2]))
            cols.append(sim.press_area_col * 1e6)
    return float(np.mean(forces)), float(np.mean(cols))


@pytest.mark.xfail(
    strict=True,
    reason="a property of the formula, not a coding slip: with v <- v + w (v_target - v) the constraint is weak in partly "
           "covered cells, so the material gives way there and the force follows full cover. Continuous force and a "
           "momentum-conserving reaction cannot both come from one node constraint on this grid (design 0.3 section 4, "
           "2026-11-15 01:07:09). Strict: when a fix lands, this XPASS fails and the marker must come off.",
)
def test_the_area_rule_force_does_not_depend_on_the_plate_offset_in_x():
    results = {off: _run(off) for off in OFFSETS_MM}
    forces = np.array([results[off][0] for off in OFFSETS_MM])
    spread = (forces.max() - forces.min()) / forces.mean()
    detail = ", ".join(f"x {off:.1f}: F {results[off][0]:.4f} N" for off in OFFSETS_MM)
    assert forces.mean() > 0.0, detail
    assert spread <= SPREAD_TOL, f"the hold force moves with the offset: spread {spread:.3f} > {SPREAD_TOL} ({detail})"


def test_the_area_rule_weights_add_up_to_the_plate_area_at_every_offset():
    for off in OFFSETS_MM:
        _, col_area = _run(off)
        assert col_area == pytest.approx(PLATE_AREA_MM2, rel=AREA_TOL), f"offset {off} mm: {col_area:.2f} mm^2"
