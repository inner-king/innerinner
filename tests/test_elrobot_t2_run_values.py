# SPDX-License-Identifier: Apache-2.0
"""The run's own RunState cells: the two-arm gap (V1 item 5a), the visual shell (5e) and the joint limit (8c), from the copy's computations into
the finish (scripts/elrobot/twoarm: t2_run_readings.run_setup_values, t2_finish.finish, episode_t2.py).

A computation that gives a value puts its cell in run_setup, and the finish writes it into the record, so the judge's item is measured. A
computation that raises leaves its cell out and is named in record_errors under its own name, so the item stays INCONCLUSIVE and the reason is
in the record. The copy is an OmniGibson script, so its wiring is read from its text: the gap rows at the run's own speed, and the three names.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import t2_finish as FT  # noqa: E402
import t2_run_readings as R  # noqa: E402
import t2_v1_judge as J  # noqa: E402
from test_elrobot_t2_finish import inputs, run_loop, setup_fields  # noqa: E402
from test_elrobot_t2_run_assemble import EXPECTED_STEPS  # noqa: E402

COPY = TWOARM / "episode_t2.py"


def _run_values(n=EXPECTED_STEPS):
    """The cells the copy's computations give for an n-step run: a 12 mm gap, a 3 mm shell over the whole window, the right arm at its limit."""
    return {"two_arm_gap_step_mm": np.full(n, 12.0), "two_arm_gap_planned_step_mm": np.full(n, 12.5),
            "vis_shell_min_step_mm": np.full(n, 3.0), "visual_window": (1, n), "vis_part_step": np.array(["shell_part"] * n),
            "joint_limit_failed": {"left": False, "right": True}}


def _gap_result(n=EXPECTED_STEPS):
    return {"measured_mm": np.full(n, 12.0), "planned_mm": np.full(n, 12.5)}


def _visual_result(n=EXPECTED_STEPS):
    return {"vis_shell_min_step_mm": np.full(n, 3.0), "visual_window": (1, n), "vis_part_step": ["shell_part"] * n}


# --- run_setup_values: the cells, and the omission rule ---

def test_the_run_computations_give_their_cells_under_the_renamed_run_state_keys():
    out = R.run_setup_values(_gap_result(), _visual_result(), {"left": False, "right": True})
    assert set(out) == {"two_arm_gap_step_mm", "two_arm_gap_planned_step_mm", "vis_shell_min_step_mm", "visual_window", "vis_part_step",
                        "joint_limit_failed"}
    assert out["visual_window"] == (1, EXPECTED_STEPS) and isinstance(out["visual_window"], tuple)
    assert out["vis_part_step"].dtype.kind == "U" and out["vis_part_step"][0] == "shell_part"
    assert out["joint_limit_failed"] == {"left": False, "right": True}


def test_a_computation_that_gave_nothing_leaves_its_cells_out():
    assert R.run_setup_values(None, None, None) == {}
    out = R.run_setup_values(_gap_result(), None, None)
    assert set(out) == {"two_arm_gap_step_mm", "two_arm_gap_planned_step_mm"}  # the gap alone, nothing from the shell or the joints


def test_a_shell_without_a_window_gives_its_shell_but_no_window_cell():
    vis = _visual_result()
    vis["visual_window"] = None
    out = R.run_setup_values(None, vis, None)
    assert "visual_window" not in out and "vis_shell_min_step_mm" in out


def test_a_raising_computation_is_named_under_its_own_name_and_its_cells_stay_out():
    errors = {}

    def boom():
        raise RuntimeError("the gap's steps are not 12 a tick")

    gap = R.read_guarded(errors, "two_arm_gap", boom)
    assert gap is None
    assert errors["two_arm_gap"] == {"first_error": "RuntimeError: the gap's steps are not 12 a tick", "count": 1}
    assert R.run_setup_values(gap, None, None) == {}


# --- the finish: the cells reach the record and the judge reads them ---

def test_the_finish_writes_the_two_arm_gap_the_visual_penetration_and_the_joint_limit_into_the_record(tmp_path):
    setup = {**setup_fields(), **_run_values()}
    paths = FT.finish(inputs(run_loop(), setup=setup), tmp_path)
    ep = json.loads(paths["episode_json"].read_text(encoding="utf-8"))
    assert ep["two_arm_gap"]["min_mm"] == pytest.approx(12.0)
    assert ep["two_arm_gap"]["steps_measured"] == EXPECTED_STEPS and ep["two_arm_gap"]["steps_failed"] == 0
    assert ep["visual_penetration"]["shell_min_mm"] == pytest.approx(3.0)
    assert ep["visual_penetration"]["shell_unmeasured_steps"] == 0
    assert ep["joint_limit"]["right"]["failed"] is True and ep["joint_limit"]["left"]["failed"] is False


def test_with_those_cells_the_gap_and_shell_items_are_not_inconclusive(tmp_path):
    setup = {**setup_fields(), **_run_values()}
    ep = json.loads(FT.finish(inputs(run_loop(), setup=setup), tmp_path)["episode_json"].read_text(encoding="utf-8"))
    assert J.v1_gap_verdict(ep["two_arm_gap"], EXPECTED_STEPS)["verdict"] == J.PASS
    assert J._shell_item(ep)["status"] == J.PASS


def test_without_the_cells_the_gap_and_shell_items_stay_inconclusive_and_the_error_is_in_the_record(tmp_path):
    own = {"two_arm_gap": {"first_error": "RuntimeError: the gap's steps are not 12 a tick", "count": 1},
           "visual_penetration": {"first_error": "ValueError: no window", "count": 1}}
    cells = set(_run_values())
    setup = {k: v for k, v in setup_fields().items() if k not in cells}  # the fixture's own setup carries these cells; this run has none
    ep = json.loads(FT.finish(inputs(run_loop(), setup=setup, record_errors=own), tmp_path)["episode_json"].read_text(encoding="utf-8"))
    assert "two_arm_gap" not in ep and "visual_penetration" not in ep
    assert J.v1_gap_verdict(ep.get("two_arm_gap"), EXPECTED_STEPS)["verdict"] == J.INCONCLUSIVE
    assert J._shell_item(ep)["status"] == J.INCONCLUSIVE
    assert ep["record_errors"]["two_arm_gap"]["first_error"].startswith("RuntimeError")


# --- the copy's wiring (its text) ---

def test_the_gap_rows_are_the_runs_own_speed_rows():
    text = COPY.read_text(encoding="utf-8")
    assert "gap_rows, gap_names = t2_episode_loop.v1_rows(kin_robot, T_G_KNIFE, v_cut_m_s=V_CUT_M_S)" in text
    assert "t2_episode_loop.v1_rows(kin_robot, T_G_KNIFE)\n" not in text  # the mutant: the default speed (0.030) rows


def test_the_three_computations_are_guarded_by_their_names_and_their_cells_go_to_run_setup():
    text = COPY.read_text(encoding="utf-8")
    for name in ("two_arm_gap", "visual_penetration", "joint_limit"):
        assert f'read_guarded(record_errors, "{name}"' in text
    assert "run_setup.update(t2_run_readings.run_setup_values(gap_run, visual_run, joint_limit_failed, torque_cells))" in text
    for stale in ("gap_error", "visual_error", "two_arm_gap_step_mm = None if"):
        assert stale not in text
