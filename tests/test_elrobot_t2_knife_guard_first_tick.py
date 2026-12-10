# SPDX-License-Identifier: Apache-2.0
"""The knife body the solver build takes (t2_mpm_tofu.require_knife_path) and the first-tick note of the readings port (t2_run_readings).

Why: the step coupler stores str(knife_body) and subscribes by that path (og_cosim.py 308-328). An object (the knife's root link) gives
"<omnigibson... object at 0x...>", an ill-formed path, and the post-step read finds no body there (the slot 2 log, 638). The build refuses a
non-path before anything is built. The first-tick note prints the coupler's record count once, after the first tick's last physics step.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
import t2_mpm_tofu as MT  # noqa: E402
import t2_run_readings as RR  # noqa: E402


def test_a_prim_path_is_accepted_and_returned():
    assert MT.require_knife_path("/World/knife") == "/World/knife"


def test_a_root_link_object_is_refused_as_not_a_path():
    with pytest.raises(TypeError, match="prim path"):
        MT.require_knife_path(SimpleNamespace(prim_path="/World/knife"))


def test_a_relative_string_is_refused():
    with pytest.raises(ValueError, match="absolute prim path"):
        MT.require_knife_path("knife")


def test_the_build_refuses_an_object_before_anything_is_built():
    """build_run_solver checks the knife body first: with no plan, no device and no simulator, the object still stops it at the guard."""
    with pytest.raises(TypeError, match="prim path"):
        MT.build_run_solver(None, object(), "cuda:0", 0.0)


def test_the_first_tick_note_prints_once_at_the_first_ticks_last_step_and_returns_the_readings(capsys):
    calls = []
    port = RR.first_tick_note(lambda step, result: calls.append(step) or {"step": step}, SimpleNamespace(records=[1, 2, 3]), 3)
    assert port(1, None) == {"step": 1}
    assert capsys.readouterr().out == ""
    assert port(3, None) == {"step": 3}  # the first tick's last step (steps_per_tick)
    assert capsys.readouterr().out == "t2-notes: coupler records after first tick = 3\n"
    port(4, None)
    assert capsys.readouterr().out == ""  # not again after the first tick
    assert calls == [1, 3, 4]
