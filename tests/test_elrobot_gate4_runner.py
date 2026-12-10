# SPDX-License-Identifier: Apache-2.0
"""CPU check that the runner (scripts/elrobot/twoarm/episode_tofu.py) hands gate 4 its footprints and writes gate 4's records (2026-11-14). The runner
boots Isaac Sim, so no CPU test executes it; this checks the call sites and the json keys by their source text, and the old spot is not used any more.
The pure functions it calls are tested in test_elrobot_gate4_footprints.py and test_elrobot_press_orientation.py."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def test_the_runner_passes_the_footprints_to_gate_four_and_records_its_items():
    src = (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")
    assert "press_gates.load_footprints()" in src and "footprints=GATE4_FOOTPRINTS" in src
    assert "press_gates.contact_point_table(" in src and "press_gates.pressure_nominal_kpa(" in src
    assert "press_gates.orientation_error_deg(" in src and '"p4_orientation_error_deg"' in src
    assert "press_pressure_nominal_kpa" in src and "press_contact_points" in src
    assert "FACE_MM" not in src and "FACE_TOL_MM" not in src  # the old spot is not the gate's any more
