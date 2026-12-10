# SPDX-License-Identifier: Apache-2.0
"""The declared blade edge of the knife and the solver's knife frame name the same direction (CPU, no simulator).

Why this test replaces the T1 blade-edge check (episode_tofu.py 796-805): that check reads the edge from the PhysX cut rule, which reads a blade
only for a cuttable candidate (OmniGibson transition_rules.py, refresh_rules). T2's food is MPM particles, so the rule never reads the blade and
the check refused every run. The knife's edge direction is declared in its cutting entry (knife_asset.CUTTING_SPEC, edge_axis, in the knife's link
frame), and the solver's knife frame is given as the link frame's transform (t2_knife_geometry.KNIFE_IN_LINK). Both are in the link frame, so the
comparison is direct: the solver's x axis (along the edge to the tip, t2_knife_geometry's module doc) must be the declared edge_axis.
The USD edge itself is checked against the solver's edge profile by test_elrobot_t2_knife_geometry.py.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TWOARM = ROOT / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(ROOT))
import t2_knife_geometry as KG  # noqa: E402
from simfoundry.cutting import knife_asset  # noqa: E402


def test_the_declared_edge_axis_is_the_solver_knife_x_axis_in_the_link_frame():
    declared = np.asarray(knife_asset.CUTTING_SPEC["edge_axis"], dtype=float)
    rotation = np.asarray(KG.KNIFE_IN_LINK, dtype=float)[:3, :3]
    assert np.allclose(rotation, np.eye(3)), "the knife frame is the link frame with no turn"
    assert np.allclose(rotation @ np.array([1.0, 0.0, 0.0]), declared), (
        f"the solver's x axis in the link frame is {rotation @ np.array([1.0, 0.0, 0.0])}, the declared edge_axis is {declared}")


def test_the_knife_frame_origin_sits_on_the_straight_edge_at_the_blade_midpoint():
    """The origin is the edge's midpoint: the blade runs x = 0 .. 0.16 m in the link frame, so the origin is at x = 0.08 (the module doc)."""
    origin = np.asarray(KG.KNIFE_IN_LINK, dtype=float)[:3, 3]
    assert np.allclose(origin, [0.08, 0.0, 0.0])
    assert np.isclose(origin[0], KG.T2_KNIFE.half_length)
