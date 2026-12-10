# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NormaCore ElRobot: a 7-DOF arm with a two-finger parallel gripper, in OmniGibson (coder 2, 2026-11-12).

The asset is the converted USD of run 004 (scripts/elrobot): the URDF with the B' gripper (the two fingers are driven
directly, the gear is visual only) and the servo masses of 0.055 kg. The tool frame is a rigid link under Gripper_Base_v1_1
(added by scripts/elrobot/finish_asset.py), and it is the end-effector link.

The class registers itself with OmniGibson when this module is imported (Registerable.__init_subclass__), so importing
simfoundry.robots is enough to make type "ElRobot" available in an environment config.

Limits and gains (decisions of the user, 11-12 21:1x, and the values chosen here):
  - Arm joints: effort 2.94 N*m, the ST3215 stall torque in the URDF (kept as the user decided).
  - Finger joints: effort finger_effort_n, default 127.8 N per finger (2.94 N*m / (2 * 0.0115 m/rad); the user's default).
    Test 1 also runs 2.94 N and 42.6 N.
  - Finger speed: 0.054 m/s, set on the prismatic joints (4.71 rad/s * 0.0115 m/rad = 54 mm/s, no load).
  - Arm gains (arm_kp, arm_kv): 80 N*m/rad and 5 N*m*s/rad. Basis: the static sag at the largest no-knife holding torque
    (0.71 N*m, zero pose) is at most 0.5 deg (0.71 / 80 = 0.0089 rad = 0.5 deg). The damping is not checked.
  - Finger gains (finger_kp, finger_kv): 20000 N/m and 200 N*s/m. Basis: a 2.94 N cap is reached once the position error
    is 0.15 mm, and a 127.8 N cap once it is 6.4 mm, so the cap, not the gain, sets the grip force. Not checked on Kit yet.
"""

from functools import cached_property
import os

import torch as th

from omnigibson.robots.manipulation_robot import ManipulationRobot

ARM_JOINTS = [f"rev_motor_0{i}" for i in range(1, 8)]
FINGER_JOINTS = ["rev_motor_08_1", "rev_motor_08_2"]  # left (Gripper_Jaw_02, -X), right (Gripper_Jaw_01, +X)
ARM_LINKS = [
    "base_link",
    "ST3215_1_v1_1", "Joint_01_1",
    "ST3215_2_v1_1", "Joint_02_1",
    "ST3215_3_v1_1", "Joint_03_v1_1",
    "ST3215_4_v1_1", "Joint_04_v1_1",
    "ST3215_5_v1_1", "Joint_05_v1_1",
    "ST3215_6_v1_1", "Joint_06_v1_1",
    "ST3215_7_v1_1",
]
TOOL_FRAME = "tool_frame"
FINGER_LINKS = ["Gripper_Jaw_02_v1_1", "Gripper_Jaw_01_v1_1"]
ARM_EFFORT_NM = 2.94
FINGER_MAX_SPEED_M_S = 0.054


class ElRobot(ManipulationRobot):
    """NormaCore ElRobot arm (7 revolute joints) with a two-finger gripper driven directly."""

    def __init__(
        self,
        name,
        usd_path,
        relative_prim_path=None,
        scale=None,
        visible=True,
        visual_only=False,
        self_collisions=True,
        link_physics_materials=None,
        load_config=None,
        fixed_base=True,
        abilities=None,
        control_freq=None,
        controller_config=None,
        action_type="continuous",
        action_normalize=True,
        reset_joint_pos=None,
        obs_modalities=("rgb", "proprio"),
        include_sensor_names=None,
        exclude_sensor_names=None,
        proprio_obs="default",
        sensor_config=None,
        grasping_mode="physical",
        finger_static_friction=None,
        finger_dynamic_friction=None,
        finger_effort_n=127.8,
        finger_max_speed_m_s=FINGER_MAX_SPEED_M_S,
        arm_kp=80.0,
        arm_kv=5.0,
        finger_kp=20000.0,
        finger_kv=200.0,
        keep_gravity=True,
        runtime_gains=False,
        **kwargs,
    ):
        """
        Args:
            name (str): Name for the robot. Names need to be unique per scene.
            usd_path (str): Absolute path to the converted ElRobot USD (elrobot.usda). It is not part of the repository.
            finger_effort_n (float): Force cap of each finger in newtons (127.8 by default, see the module docstring).
            finger_max_speed_m_s (float): Speed cap of each finger in metres per second.
            arm_kp, arm_kv (float): Position gain (N*m/rad) and damping (N*m*s/rad) of the arm joints.
            finger_kp, finger_kv (float): Position gain (N/m) and damping (N*s/m) of the finger joints.
            Every other argument is the same as for Yam (omnigibson.robots.yam.Yam).
        """
        self._elrobot_usd_path = os.path.expanduser(usd_path)
        self._finger_effort_n = float(finger_effort_n)
        self._finger_max_speed_m_s = float(finger_max_speed_m_s)
        self._arm_kp, self._arm_kv = float(arm_kp), float(arm_kv)
        self._finger_kp, self._finger_kv = float(finger_kp), float(finger_kv)
        self._keep_gravity = bool(keep_gravity)
        # the drive gains, force caps and finger speed are written into the USD by the conversion (PhysX reads them at
        # load); the run-time writes below are off by default because they did not reach the drives (11-12 22:3x)
        self._runtime_gains = bool(runtime_gains)
        super().__init__(
            relative_prim_path=relative_prim_path,
            name=name,
            scale=scale,
            visible=visible,
            fixed_base=fixed_base,
            visual_only=visual_only,
            self_collisions=self_collisions,
            link_physics_materials=link_physics_materials,
            load_config=load_config,
            abilities=abilities,
            control_freq=control_freq,
            controller_config=controller_config,
            action_type=action_type,
            action_normalize=action_normalize,
            reset_joint_pos=reset_joint_pos,
            obs_modalities=obs_modalities,
            include_sensor_names=include_sensor_names,
            exclude_sensor_names=exclude_sensor_names,
            proprio_obs=proprio_obs,
            sensor_config=sensor_config,
            grasping_mode=grasping_mode,
            grasping_direction="lower",
            finger_static_friction=finger_static_friction,
            finger_dynamic_friction=finger_dynamic_friction,
            **kwargs,
        )

        import omnigibson as og

        og.sim.add_callback_on_play(name=f"{self.name}_set_limits_and_gains", callback=self._set_limits_and_gains)

    @property
    def usd_path(self):
        return self._elrobot_usd_path

    def _post_load(self):
        # OmniGibson's ControllableObject turns gravity off for every link that is not fixed to the base, on the grounds
        # that gravity compensation is not accurate (controllable_object.py, _post_load). For this arm that makes all seven
        # arm links and the fingers weightless: the joints then see no holding torque, and the arm does not fall (found 11-12
        # 22:2x). The ElRobot's links are real masses under gravity, and its holding torques are what the joints must
        # produce, so the links keep gravity unless keep_gravity is False.
        super()._post_load()
        if self._keep_gravity:
            for link in self.links.values():
                link.enable_gravity()

    def _set_limits_and_gains(self):
        if not self._runtime_gains:
            return
        for joint_name, joint in self.joints.items():
            if joint_name in FINGER_JOINTS:
                joint.max_effort = self._finger_effort_n
                joint.max_velocity = self._finger_max_speed_m_s
                joint.stiffness = self._finger_kp
                joint.damping = self._finger_kv
            elif joint_name in ARM_JOINTS:
                joint.max_effort = ARM_EFFORT_NM
                joint.stiffness = self._arm_kp
                joint.damping = self._arm_kv

    def _initialize(self):
        out = super()._initialize()
        self._set_limits_and_gains()
        return out

    @property
    def discrete_action_list(self):
        raise NotImplementedError()

    def _create_discrete_action_space(self):
        raise ValueError("ElRobot does not support discrete actions!")

    @property
    def _raw_controller_order(self):
        return [f"arm_{self.default_arm}", f"gripper_{self.default_arm}"]

    @property
    def _default_controllers(self):
        controllers = super()._default_controllers
        # the arm takes absolute joint targets (JointController, no delta): an IK controller with no command aims at the
        # current pose, so a sagging arm drags its own target down (ik_controller.py, compute_no_op_goal)
        controllers[f"arm_{self.default_arm}"] = "JointController"
        controllers[f"gripper_{self.default_arm}"] = "MultiFingerGripperController"
        return controllers

    @property
    def _default_arm_ik_controller_configs(self):
        # The controller writes these gains into the joint drives when it is created (controllable_object.py,
        # update_controller_mode). Without them OmniGibson writes its Isaac default, 1e7 / 1e5, over the USD values, so the
        # 80 N*m/rad in the USD never reaches PhysX (the view read 1e7 / 1e5 on all nine DOFs).
        dic = super()._default_arm_ik_controller_configs
        for arm in self.arm_names:
            dic[arm]["isaac_kp"] = self._arm_kp
            dic[arm]["isaac_kd"] = self._arm_kv
        return dic

    @property
    def _default_arm_joint_controller_configs(self):
        # OmniGibson's default arm JointController takes deltas; here the command is the joint target itself
        dic = super()._default_arm_joint_controller_configs
        for arm in self.arm_names:
            dic[arm]["use_delta_commands"] = False
            # the default command input limits are (-1, 1) rad (controller_base.py, _generate_default_command_input_limits):
            # every target beyond 57 deg was clipped there. PhysX enforces the joint limits itself.
            dic[arm]["command_input_limits"] = None
            dic[arm]["isaac_kp"] = self._arm_kp
            dic[arm]["isaac_kd"] = self._arm_kv
        return dic

    @property
    def _default_joint_pos(self):
        # 7 arm joints, then the 2 finger joints, all at the zero pose (fingers open)
        return th.zeros(len(ARM_JOINTS) + len(FINGER_JOINTS))

    @cached_property
    def arm_link_names(self):
        return {self.default_arm: list(ARM_LINKS)}

    @cached_property
    def arm_joint_names(self):
        return {self.default_arm: list(ARM_JOINTS)}

    @cached_property
    def eef_link_names(self):
        return {self.default_arm: TOOL_FRAME}

    @cached_property
    def finger_link_names(self):
        return {self.default_arm: list(FINGER_LINKS)}

    @cached_property
    def finger_joint_names(self):
        return {self.default_arm: list(FINGER_JOINTS)}

    @property
    def _default_gripper_multi_finger_controller_configs(self):
        # the two fingers move in opposite directions (their limits are [-0.0255, 0] and [0, 0.0255])
        # the finger gains go through the controller for the same reason as the arm's (see _default_arm_ik_controller_configs)
        dic = super()._default_gripper_multi_finger_controller_configs
        for arm in self.arm_names:
            dic[arm]["inverted"] = [False, True]
            dic[arm]["isaac_kp"] = self._finger_kp
            dic[arm]["isaac_kd"] = self._finger_kv
        return dic
