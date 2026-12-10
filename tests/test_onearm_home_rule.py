# SPDX-License-Identifier: Apache-2.0
"""The placement rule's output as the reference posture (3b of the one-arm brief), checked on the CPU before the simulator.

q_home0 must be the inverse-kinematics answer for the nominal home pose home0 (the knife's start on the solver's frame, z + 0.08): its knife
pose by the forward kinematics on the base is home0 within 0.1 mm and 0.1 deg. A posture that misses by 1 mm is refused, a posture outside the
joint limits is refused, the lift must be given in (0, 0.08] m, and the placement's own answer is accepted. Each check has a mutant that must
be caught; the home pose here comes from the forward kinematics of a known posture, so the checks need no simulator.
"""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting")]
import elrobot_onearm as E  # noqa: E402

GEN_SRC = (REPO / "scripts" / "cutting" / "tofu_policy_episodes.py").read_text(encoding="utf-8")
BASE_POS, BASE_YAW = [0.25, -0.05, 0.0], 0.4
Q_REF = np.array([0.3, -0.4, 0.2, 0.5, -0.2, 0.1, 0.0])


def _main_lifts(src):
    """The right-hand sides of the ``up[2, 3] +=`` statements inside main() (the expert's lift; dice_expert has its own)."""
    main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    return [ast.unparse(n.value) for n in ast.walk(main) if isinstance(n, ast.AugAssign) and ast.unparse(n.target) == "up[2, 3]"]


def _home0(q_ref=Q_REF, base_pos=BASE_POS, base_yaw=BASE_YAW, shift_m=(0.0, 0.0, 0.0)):
    """A nominal home pose: the solver's knife frame at posture q_ref, on the base (so it is reachable by construction)."""
    mount = E.load_knife_mount_pinned()["T"]
    H = E.solver_knife_world(q_ref, E.base_pose(base_pos, base_yaw), mount)
    H = H.copy()
    H[:3, 3] += np.asarray(shift_m, dtype=float)
    return H


def _ik_for(home0, q_start=None, base_pos=BASE_POS, base_yaw=BASE_YAW):
    out = E.plan_joints(home0[None], base_pos, base_yaw, np.zeros(7) if q_start is None else q_start)
    return out["q"][0], out["residual_mm"][0], out["limit_margin_rad"]


def _base(q, lift=0.05, base_pos=BASE_POS, base_yaw=BASE_YAW):
    return {"pos_m": np.asarray(base_pos, float), "yaw_rad": float(base_yaw), "q_home0": np.asarray(q, float), "lift_m": float(lift)}


def test_the_placement_answer_is_accepted_and_reproduces_home0_to_a_tenth_of_a_millimetre():
    home0 = _home0()
    q, res_mm, margin = _ik_for(home0)
    assert res_mm < 0.05 and margin >= 0.0
    rec = E.check_home0(_base(q), home0)
    assert rec["diff_mm"] < 0.1 and rec["diff_deg"] < 0.1
    assert rec["tolerance_source"].startswith("research 3's placement-rule IK residual limit")


def test_a_posture_that_misses_home0_by_one_millimetre_is_refused():
    home0 = _home0()
    q_off, _, _ = _ik_for(home0 + np.array([[0, 0, 0, 0.001], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))  # the IK of home0 + 1 mm in x
    assert np.linalg.norm(E.solver_knife_world(q_off, E.base_pose(BASE_POS, BASE_YAW), E.load_knife_mount_pinned()["T"])[:3, 3] - home0[:3, 3]) > 9e-4
    with pytest.raises(E.HomeError, match="misses the nominal home0"):
        E.check_home0(_base(q_off), home0)


def test_a_posture_outside_the_joint_limits_is_refused_before_anything_else(tmp_path):
    lim = E._kin().limits(E.ARM)
    q_out = np.array(Q_REF)
    q_out[2] = lim[2, 1] + 0.1  # one joint beyond its upper limit
    path = tmp_path / "out.json"
    path.write_text(json.dumps({"pos_m": BASE_POS, "yaw_rad": BASE_YAW, "q_home0": q_out.tolist(), "lift_m": 0.05}), encoding="utf-8")
    with pytest.raises(E.BaseError, match="outside the joint limits"):
        E.load_base(path)


@pytest.mark.parametrize("lift", [0.0, -0.01, 0.09, "0.05", True])
def test_the_lift_must_be_in_zero_to_point_zero_eight_metres(tmp_path, lift):
    path = tmp_path / "lift.json"
    path.write_text(json.dumps({"pos_m": BASE_POS, "yaw_rad": BASE_YAW, "q_home0": Q_REF.tolist(), "lift_m": lift}), encoding="utf-8")
    with pytest.raises(E.BaseError, match="lift_m"):
        E.load_base(path)


def test_a_base_file_without_a_lift_is_refused_with_no_silent_default(tmp_path):
    path = tmp_path / "nolift.json"
    path.write_text(json.dumps({"pos_m": BASE_POS, "yaw_rad": BASE_YAW, "q_home0": Q_REF.tolist()}), encoding="utf-8")
    with pytest.raises(E.BaseError, match="lift_m"):
        E.load_base(path)


def test_a_lift_of_eight_centimetres_is_the_longest_accepted(tmp_path):
    path = tmp_path / "lift8.json"
    path.write_text(json.dumps({"pos_m": BASE_POS, "yaw_rad": BASE_YAW, "q_home0": Q_REF.tolist(), "lift_m": 0.08}), encoding="utf-8")
    assert E.load_base(path)["lift_m"] == pytest.approx(0.08)


def test_the_tolerance_mutant_is_what_refuses_the_posture(monkeypatch):
    home0 = _home0()
    q_off, _, _ = _ik_for(home0 + np.array([[0, 0, 0, 0.0005], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))  # a 0.5 mm miss
    with pytest.raises(E.HomeError):
        E.check_home0(_base(q_off), home0)  # refused at the limit of 0.1 mm
    monkeypatch.setattr(E, "HOME_TOL_MM", 1.0)  # the mutant: a 1 mm limit accepts the 0.5 mm miss
    assert E.check_home0(_base(q_off), home0)["diff_mm"] > 0.3  # accepted: the limit is the refusal


def test_the_lift_in_the_expert_branch_is_the_base_files_for_the_elrobot_and_0_08_for_the_franka():
    rhs = _main_lifts(GEN_SRC)
    assert len(rhs) == 1, rhs  # the expert's lift, once, in main()
    assert "lift_m" in rhs[0] and "0.08" in rhs[0], rhs[0]  # the elrobot's lift from the file; the franka's 0.08 unchanged


def test_a_lift_fixed_at_zero_eight_for_the_elrobot_is_caught():
    mutant = GEN_SRC.replace('up[2, 3] += 0.08 if EO is None else robot_base["lift_m"]', "up[2, 3] += 0.08")
    assert mutant != GEN_SRC
    rhs = _main_lifts(mutant)
    assert not any("lift_m" in r for r in rhs)  # the check on the wiring fails for the mutant


def test_a_base_file_that_does_not_exist_is_a_base_error_not_a_traceback(tmp_path):
    with pytest.raises(E.BaseError, match="cannot be read"):
        E.load_base(tmp_path / "absent.json")
