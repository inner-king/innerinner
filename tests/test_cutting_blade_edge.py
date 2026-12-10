# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the blade edge direction and the sustain length of the cut rule (cut_checks.py, coder 2, 2026-11-13)."""

import numpy as np
import pytest

from simfoundry.cutting import cut_checks


def _box_vertices(lengths):
    """Corners and edge midpoints of a box with the given full lengths along x, y, z."""
    h = np.asarray(lengths, np.float64) / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
    return corners * h


def test_edge_is_the_longest_axis_of_a_blade():
    # A 200 mm x 30 mm x 2 mm blade: the edge runs along its 200 mm length, the normal along the 2 mm thickness
    points = _box_vertices([0.2, 0.03, 0.002])
    edge = cut_checks.blade_edge_direction(points)
    assert abs(abs(edge @ np.array([1.0, 0.0, 0.0])) - 1.0) < 1e-9
    assert np.isclose(np.linalg.norm(edge), 1.0)


def test_edge_follows_a_rotated_blade():
    # The same blade turned so its length runs along world y: the edge follows the vertices, not the axes
    points = _box_vertices([0.2, 0.03, 0.002])[:, [1, 0, 2]]
    edge = cut_checks.blade_edge_direction(points)
    assert abs(abs(edge @ np.array([0.0, 1.0, 0.0])) - 1.0) < 1e-9


def test_edge_needs_four_vertices():
    with pytest.raises(ValueError):
        cut_checks.blade_edge_direction(np.zeros((3, 3)))


@pytest.mark.parametrize("sustain_s, dt, expected", [
    (0.02, 1.0 / 120.0, 3),  # 2.4 steps, rounded up
    (0.02, 1.0 / 60.0, 3),   # 1.2 steps, raised to the three-step minimum
    (0.05, 1.0 / 120.0, 6),  # exactly 6 steps, no rounding error upwards
    (0.0, 1.0 / 120.0, 3),   # no sustain at all still needs the minimum
])
def test_sustain_steps(sustain_s, dt, expected):
    assert cut_checks.sustain_steps(sustain_s, dt) == expected


def test_decision_uses_the_same_sustain_length():
    # Five steps above threshold cut at the third step of the three-step sustain, i.e. index 2 (the first full window)
    dt = 1.0 / 120.0
    steps = [(20.0, 0.0)] * 5
    decision = cut_checks.cut_decision(steps, threshold_n=10.0, dt=dt, sustain_s=0.02)
    assert decision["cut"] and decision["step"] == cut_checks.sustain_steps(0.02, dt) - 1
