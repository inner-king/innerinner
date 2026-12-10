# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks of the runner's kp 20 switch (scripts/elrobot/twoarm/episode_tofu.py, coder 2, 2026-11-14; the code lead's decision on kp 20,
design 1.4 and 5.9–5.10). The switch is TOFU_LEFT_KP: unset, nothing is set in the simulator and every feedforward split, torque model and settle
check uses the arms' own 80 and 5, which the arithmetic tests in tests/test_elrobot_arm_gains.py show to be the same numbers as before; set, the
left arm's joints get the stiffness and the damping before the start readback, the left arm's target and torque use the left kp, the right arm
keeps 80, and meta["arm_gains"] records both arms and the feedforward division. The runner names no kp of its own (no literal 20 in its code)."""

from pathlib import Path

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"


def _src():
    return (TWOARM / "episode_tofu.py").read_text(encoding="utf-8")


def test_the_switch_is_read_from_the_environment_and_a_bad_value_is_refused_before_the_simulator_boots():
    src = _src()
    assert 'ARM_GAINS = effort_model.arm_gains(os.environ.get("TOFU_LEFT_KP"))' in src
    assert "except ValueError as _gains_err:" in src
    assert 'raise SystemExit(f"refused: TOFU_LEFT_KP' in src
    # the module-level read sits outside the press phases block, not inside it (the copy table's rule)
    assert src.index("# --- 두부 전용 end: press phases ---") < src.index("ARM_GAINS = effort_model.arm_gains(")


def test_the_gains_are_set_only_when_the_left_kp_differs_from_the_default_and_before_the_start_readback():
    src = _src()
    begin = src.index("# --- 두부 전용 begin: left kp switch ---")
    block = src[begin:src.index("# --- 두부 전용 end: left kp switch ---")]
    assert "if LEFT_KP != effort_model.ARM_KP_NM_PER_RAD:" in block
    assert "left.joints[jn].stiffness = LEFT_KP" in block and "left.joints[jn].damping = LEFT_KD" in block
    assert "for jn in ARM:" in block  # the seven arm joints, not the jaws
    assert "KP_VECTOR = np.array([LEFT_KP] * 7 + [RIGHT_KP] * 7)" in block
    assert src.index("# --- 두부 전용 end: left kp switch ---") < src.index("    DRIVE_START = drive_readback()")


def test_the_feedforward_split_and_the_torque_model_take_each_arms_own_kp():
    src = _src()
    assert "effort_model.drive_target_with_ff(qRt, g_right, kp=RIGHT_KP)" in src
    assert "effort_model.drive_target_with_ff(qLt, g_left, kp=LEFT_KP)" in src
    assert "effort_model.modelled_torque(tgt[:7], qL, qdL, cur[\"grav_left\"], kp=LEFT_KP, kd=LEFT_KD," in src
    assert "effort_model.modelled_torque(tgt[8:15], qR, qdR, cur[\"grav_right\"], kp=RIGHT_KP, kd=RIGHT_KD," in src


def test_the_settle_check_takes_one_kp_per_joint():
    src = _src()
    assert "effort_model.settle_check(np.array(hist), settle_target_deg, phys_dt_settle, rec[-1][1], kp=KP_VECTOR," in src


def test_the_torque_record_names_the_gains_in_force_per_arm_not_the_defaults():
    src = _src()
    begin = src.index("# --- 두부 전용 begin: torque record gains ---")
    block = src[begin:src.index("# --- 두부 전용 end: torque record gains ---")]
    assert "**effort_model.gain_fields(ARM_GAINS)," in block  # {"left": LEFT_KP, "right": RIGHT_KP} and the kd pair, from the switch's values
    code = [line for line in src.splitlines() if not line.lstrip().startswith("#")]  # the copy table's header lists the removed base line as a comment
    assert not any('"kp_N_m_per_rad": effort_model.ARM_KP_NM_PER_RAD' in line for line in code)  # no code writes the default as the gain


def test_the_json_names_both_arms_and_the_feedforward_division_and_the_runner_names_no_kp_of_its_own():
    src = _src()
    assert 'meta["arm_gains"] = {"switch_env": os.environ.get("TOFU_LEFT_KP"), "switch_on": LEFT_KP != effort_model.ARM_KP_NM_PER_RAD,' in src
    assert '"left": {"kp_N_m_per_rad": LEFT_KP, "kd_N_m_s_per_rad": LEFT_KD},' in src
    assert '"right": {"kp_N_m_per_rad": RIGHT_KP, "kd_N_m_s_per_rad": RIGHT_KD},' in src
    assert '"ff_division": {"left": LEFT_KP, "right": RIGHT_KP' in src
    assert "kp=20" not in src and "kp = 20" not in src  # the value comes from the environment, never from this file
