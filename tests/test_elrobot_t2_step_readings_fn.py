# SPDX-License-Identifier: Apache-2.0
"""The per-step readings factory (scripts/elrobot/twoarm/t2_run_readings.make_step_readings) on fake contact reports: the arm collision (T1's
rule), the arm-to-scene flag (5c), the knife's background hits (5d) and the blade's lowest point above the board (T1 1547–1550)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_run_readings as R  # noqa: E402


def _contact(body0, body1, impulse, dt=0.0):
    return SimpleNamespace(body0=body0, body1=body1, impulse=impulse, dt=dt)


def _link(*contacts):
    return SimpleNamespace(contact_list=lambda: list(contacts))


BLADE = np.array([[0.0, 0.0, 0.02], [0.05, 0.0, 0.05]])  # two blade samples in the knife frame: 20 mm and 50 mm high
IDENT = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))


def _readings(left=None, right=None, knife=None, board_top=0.011, background=("mesh_background_0",), pose=IDENT):
    fn = R.make_step_readings(left_links=left or {}, right_links=right or {}, knife_link=knife or _link(), knife_pose_fn=lambda: pose,
                              phys_dt_s=0.5, background_names=list(background), blade_kframe=BLADE, board_top_z=board_top)
    return fn(1, object())


def test_an_arm_contact_with_the_right_arm_or_the_knife_above_the_threshold_is_an_arm_collision():
    hit = {"l": _link(_contact("/World/left_arm/l", "/World/right_arm/r", [0.0, 0.0, 2.0]))}
    assert _readings(left=hit)["arm_collision"] is True
    soft = {"l": _link(_contact("/World/left_arm/l", "/World/right_arm/r", [0.0, 0.0, 0.1]))}
    assert _readings(left=soft)["arm_collision"] is False


def test_the_arm_scene_flag_is_either_arm_against_the_kitchen():
    counter = {"l": _link(_contact("/World/left_arm/l", "/World/kitchen/counter", [0.0, 0.0, 2.0]))}
    assert _readings(left=counter)["arm_scene_contact"] is True
    right_counter = {"r": _link(_contact("/World/right_arm/r", "/World/kitchen/counter", [0.0, 0.0, 2.0]))}
    assert _readings(right=right_counter)["arm_scene_contact"] is True
    none = {"l": _link(_contact("/World/left_arm/l", "/World/right_arm/r", [0.0, 0.0, 9.0]))}
    assert _readings(left=none)["arm_scene_contact"] is False


def test_the_knife_background_hits_count_the_named_background_contacts():
    knife = _link(_contact("/World/knife/blade", "/World/mesh_background_0/m", [0.0, 0.0, 2.0]),
                  _contact("/World/knife/blade", "/World/board", [0.0, 0.0, 9.0]))
    assert _readings(knife=knife)["knife_background_hits"] == 1
    assert _readings(knife=knife, background=("nothing_here",))["knife_background_hits"] == 0


def test_the_blade_low_is_the_lowest_sample_above_the_board_top_in_mm():
    """The lowest blade sample is at 20 mm; the board's top at 11 mm: 9 mm above it."""
    assert abs(_readings(board_top=0.011)["blade_low_mm"] - 9.0) < 1e-6


def test_a_readings_call_with_no_contacts_gives_no_hits_and_no_collision():
    out = _readings()
    assert out["arm_collision"] is False and out["arm_scene_contact"] is False and out["knife_background_hits"] == 0
    assert set(out) == {"arm_collision", "arm_scene_contact", "knife_background_hits", "blade_low_mm"}


def test_the_blade_low_follows_the_knife_pose_not_the_identity():
    """The knife raised 15 mm and turned 90 degrees about x (xyzw): both blade samples, (0, 0, 0.02) and (0.05, 0, 0.05), come to z = 0.015 (a turn
    about x maps z into -y), so the lowest sample above the board top 0.011 is 4 mm. The identity pose gives 9 mm: a reader that ignores the pose fails."""
    quarter_about_x = np.array([np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)])
    assert _readings(pose=(np.array([0.0, 0.0, 0.015]), quarter_about_x))["blade_low_mm"] == pytest.approx(4.0, abs=1e-6)
    assert _readings()["blade_low_mm"] == pytest.approx(9.0, abs=1e-6)


def test_the_knife_background_hits_are_a_count_of_contacts_not_a_flag():
    knife = _link(_contact("/World/knife/blade", "/World/mesh_background_0/a", [0.0, 0.0, 2.0]),
                  _contact("/World/knife/handle", "/World/mesh_background_0/b", [0.0, 0.0, 2.0]))
    assert _readings(knife=knife)["knife_background_hits"] == 2


def test_the_board_top_has_no_default_so_the_rig_value_cannot_be_taken_silently():
    """The factory's board top is in the kitchen's world frame, the frame of the knife pose it is compared with. A default (the rig value
    BOARD_TOP_Z, -0.06) would be taken silently by a caller that leaves it out, so the argument is required."""
    import inspect
    assert inspect.signature(R.make_step_readings).parameters["board_top_z"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        R.make_step_readings(left_links={}, right_links={}, knife_link=_link(), knife_pose_fn=lambda: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
                             phys_dt_s=0.5, background_names=[], blade_kframe=BLADE)
