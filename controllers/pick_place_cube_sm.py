# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to run an environment with a pick and lift state machine.

The state machine is implemented in the kernel function `infer_state_machine`.
It uses the `warp` library to run the state machine in parallel on the GPU.

.. code-block:: bash

    ./isaaclab.sh -p scripts/environments/state_machine/lift_cube_sm.py --num_envs 32

"""

"""Rest everything else."""

from collections.abc import Sequence

import torch
import warp as wp


# initialize warp
wp.init()


class GripperState:
    """States for the gripper."""

    OPEN = wp.constant(1.0)
    CLOSE = wp.constant(-1.0)


class PickSmState:
    """States for the pick state machine."""
    REST                  = wp.constant(0)
    APPROACH_ABOVE_OBJECT = wp.constant(1)
    APPROACH_OBJECT       = wp.constant(2)
    GRASP_OBJECT          = wp.constant(3)
    LIFT_OBJECT           = wp.constant(4)
    MOVE_TO_PLACE         = wp.constant(5)
    PLACE                 = wp.constant(6)
    LIFT_AFTER_PLACE      = wp.constant(7)   # 放置後先垂直拉高，避免撞到方塊
    RETREAT               = wp.constant(8)
    DONE                  = wp.constant(9)


class PickSmWaitTime:
    """Additional wait times (in s) for states for before switching."""
    REST                  = wp.constant(0.2)
    APPROACH_ABOVE_OBJECT = wp.constant(0.5)
    APPROACH_OBJECT       = wp.constant(0.6)
    GRASP_OBJECT          = wp.constant(0.8)
    LIFT_OBJECT           = wp.constant(1.0)
    MOVE_TO_PLACE         = wp.constant(0.5)
    PLACE                 = wp.constant(0.3)   # 等物件落穩後再開夾爪
    LIFT_AFTER_PLACE      = wp.constant(0.3)
    RETREAT               = wp.constant(0.5)


@wp.func
def distance_below_threshold(current_pos: wp.vec3, desired_pos: wp.vec3, threshold: float) -> bool:
    return wp.length(current_pos - desired_pos) < threshold


@wp.kernel
def infer_state_machine(
    dt: wp.array(dtype=float),
    sm_state: wp.array(dtype=int),
    sm_wait_time: wp.array(dtype=float),
    # Input: warp (xyzw) quat
    ee_pose: wp.array(dtype=wp.transform),
    object_pose: wp.array(dtype=wp.transform),
    des_object_pose: wp.array(dtype=wp.transform),
    # Output
    des_ee_pose: wp.array(dtype=wp.transform),
    gripper_state: wp.array(dtype=float),
    # Params
    offset: wp.array(dtype=wp.transform),
    position_threshold: float,
    # (N,) 放置目標（env-local frame）
    place_pose:   wp.array(dtype=wp.transform),   
    # (N,) 退回目標
    retreat_pose: wp.array(dtype=wp.transform),   
):
    # retrieve thread id
    tid = wp.tid()
    # retrieve state machine state
    state = sm_state[tid]

    # decide next state
    if state == PickSmState.REST:
        des_ee_pose[tid] = ee_pose[tid]
        gripper_state[tid] = GripperState.OPEN
        # wait for a while
        if sm_wait_time[tid] >= PickSmWaitTime.REST:
            # move to next state and reset wait time
            sm_state[tid] = PickSmState.APPROACH_ABOVE_OBJECT
            sm_wait_time[tid] = 0.0

    elif state == PickSmState.APPROACH_ABOVE_OBJECT:
        des_ee_pose[tid] = wp.transform_multiply(offset[tid], object_pose[tid])
        gripper_state[tid] = GripperState.OPEN
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            # wait for a while
            if sm_wait_time[tid] >= PickSmWaitTime.APPROACH_ABOVE_OBJECT:
                # move to next state and reset wait time
                sm_state[tid] = PickSmState.APPROACH_OBJECT
                sm_wait_time[tid] = 0.0

    elif state == PickSmState.APPROACH_OBJECT:
        des_ee_pose[tid] = object_pose[tid]
        gripper_state[tid] = GripperState.OPEN
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PickSmWaitTime.APPROACH_OBJECT:
                # move to next state and reset wait time
                sm_state[tid] = PickSmState.GRASP_OBJECT
                sm_wait_time[tid] = 0.0

    elif state == PickSmState.GRASP_OBJECT:
        des_ee_pose[tid] = object_pose[tid]
        gripper_state[tid] = GripperState.CLOSE
        # wait for a while
        if sm_wait_time[tid] >= PickSmWaitTime.GRASP_OBJECT:
            # move to next state and reset wait time
            sm_state[tid] = PickSmState.LIFT_OBJECT
            sm_wait_time[tid] = 0.0

    elif state == PickSmState.LIFT_OBJECT:
        des_ee_pose[tid] = des_object_pose[tid]
        gripper_state[tid] = GripperState.CLOSE
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            # wait for a while
            if sm_wait_time[tid] >= PickSmWaitTime.LIFT_OBJECT:
                # move to next state and reset wait time
                sm_state[tid] = PickSmState.MOVE_TO_PLACE
                sm_wait_time[tid] = 0.0

    elif state == PickSmState.MOVE_TO_PLACE:
        des_ee_pose[tid]   = wp.transform_multiply(offset[tid], place_pose[tid])
        gripper_state[tid] = GripperState.CLOSE
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PickSmWaitTime.MOVE_TO_PLACE:
                sm_state[tid]     = PickSmState.PLACE
                sm_wait_time[tid] = 0.0

    elif state == PickSmState.PLACE:
        des_ee_pose[tid]   = place_pose[tid]
        gripper_state[tid] = GripperState.CLOSE
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PickSmWaitTime.PLACE:
                gripper_state[tid] = GripperState.OPEN          # 計時到才開
                sm_state[tid]      = PickSmState.LIFT_AFTER_PLACE
                sm_wait_time[tid]  = 0.0

    elif state == PickSmState.LIFT_AFTER_PLACE:
        # 放置點正上方（複用 offset），垂直拉高後再水平退回，避免撞到方塊
        des_ee_pose[tid]   = wp.transform_multiply(offset[tid], place_pose[tid])
        gripper_state[tid] = GripperState.OPEN
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PickSmWaitTime.LIFT_AFTER_PLACE:
                sm_state[tid]     = PickSmState.RETREAT
                sm_wait_time[tid] = 0.0

    elif state == PickSmState.RETREAT:
        des_ee_pose[tid]   = retreat_pose[tid]
        gripper_state[tid] = GripperState.OPEN
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):  
            if sm_wait_time[tid] >= PickSmWaitTime.RETREAT:
                sm_state[tid] = PickSmState.DONE

    elif state == PickSmState.DONE:
        des_ee_pose[tid]   = retreat_pose[tid]   # 保持位置不動
        gripper_state[tid] = GripperState.OPEN
        # 不再轉換——由外部 is_done() 觸發 env reset

    # increment wait time
    sm_wait_time[tid] = sm_wait_time[tid] + dt[tid]


class PickAndPlaceSm:
    """A simple state machine in a robot's task space to pick and lift an object.

    The state machine is implemented as a warp kernel. It takes in the current state of
    the robot's end-effector and the object, and outputs the desired state of the robot's
    end-effector and the gripper. The state machine is implemented as a finite state
    machine with the following states:

    1. REST: The robot is at rest.
    2. APPROACH_ABOVE_OBJECT: The robot moves above the object.
    3. APPROACH_OBJECT: The robot moves to the object.
    4. GRASP_OBJECT: The robot grasps the object.
    5. LIFT_OBJECT: The robot lifts the object to the desired pose. This is the final state.
    """

    def __init__(
        self,
        dt: float,
        num_envs: int,
        device: torch.device | str = "cpu",
        position_threshold=0.01,
        lift_height=0.3,
        # ── robot-specific 常數（Franka panda_hand）─────────────────────────────
        # EE「朝下」四元數（wxyz），讓夾爪垂直朝向桌面。
        #   Franka panda_hand: [0,1,0,0]（繞 X 軸 180°）
        desired_orientation=(0.0, 1.0, 0.0, 0.0),
        # 退回點位置（env-local）＋朝向（wxyz）
        retreat_pos=(0.5, 0.0, 0.4),
        retreat_orientation=(0.0, 1.0, 0.0, 0.0),
        approach_height=0.1,
    ):
        """Initialize the state machine.

        Args:
            dt: The environment time step.
            num_envs: The number of environments to simulate.
            device: The device to run the state machine on.
            desired_orientation: EE 朝下四元數 (wxyz)，robot-specific。
            retreat_pos / retreat_orientation: 退回點位姿。
            approach_height: 接近物件時的正上方高度 offset (m)。
        """
        # save parameters
        self.dt = float(dt)
        self.num_envs = num_envs
        self.device = device
        self.position_threshold = position_threshold
        self.lift_height = lift_height

        # initialize state machine
        self.sm_dt = torch.full((self.num_envs,), self.dt, device=self.device)
        self.sm_state = torch.full((self.num_envs,), 0, dtype=torch.int32, device=self.device)
        self.sm_wait_time = torch.zeros((self.num_envs,), device=self.device)

        # desired state
        self.des_ee_pose = torch.zeros((self.num_envs, 7), device=self.device)
        self.des_gripper_state = torch.full((self.num_envs,), 0.0, device=self.device)

        # approach above object offset（warp xyzw，identity quat）
        self.offset = torch.zeros((self.num_envs, 7), device=self.device)
        self.offset[:, 2] = approach_height
        self.offset[:, -1] = 1.0  # warp expects quaternion as (x, y, z, w)

        # EE 固定朝向（wxyz），整個 task 不變，呼叫方只需傳位置
        do = torch.tensor(desired_orientation, device=device, dtype=torch.float32)
        self.desired_orientation = do.unsqueeze(0).repeat(num_envs, 1)

        self.place_pose = torch.zeros((num_envs, 7), device=device)

        # retreat_pose：內部存 Warp xyzw 格式
        self.retreat_pose = torch.zeros((num_envs, 7), device=device)
        rp = torch.tensor(retreat_pos, device=device, dtype=torch.float32)
        ro_wxyz = torch.tensor(retreat_orientation, device=device, dtype=torch.float32)
        ro_xyzw = ro_wxyz[[1, 2, 3, 0]]   # wxyz → xyzw
        self.retreat_pose[:, 0:3] = rp
        self.retreat_pose[:, 3:7] = ro_xyzw

        # convert to warp
        self.sm_dt_wp = wp.from_torch(self.sm_dt, wp.float32)
        self.sm_state_wp = wp.from_torch(self.sm_state, wp.int32)
        self.sm_wait_time_wp = wp.from_torch(self.sm_wait_time, wp.float32)
        self.des_ee_pose_wp = wp.from_torch(self.des_ee_pose, wp.transform)
        self.des_gripper_state_wp = wp.from_torch(self.des_gripper_state, wp.float32)
        self.offset_wp = wp.from_torch(self.offset, wp.transform)
        self.place_pose_wp   = wp.from_torch(self.place_pose,   wp.transform)
        self.retreat_pose_wp = wp.from_torch(self.retreat_pose, wp.transform)

    def reset_idx(self, env_ids: Sequence[int] = None):
        """Reset the state machine."""
        if env_ids is None:
            env_ids = slice(None)
        self.sm_state[env_ids] = 0
        self.sm_wait_time[env_ids] = 0.0
    
    def is_done(self) -> torch.Tensor:
        """(N,) bool，True = 該 env 的 episode 完成"""
        return self.sm_state == 9   # PickSmState.DONE

    def compute(self, ee_pose: torch.Tensor, object_pos: torch.Tensor, place_pos: torch.Tensor) -> torch.Tensor:
        """Compute the desired state of the robot's end-effector and the gripper.

        Args:
            ee_pose:    (N, 7) end-effector pose，pos + wxyz（真實 sensor 讀值）
            object_pos: (N, 3) 物件當前位置，env-local frame
            place_pos:  (N, 3) 放置目標位置，env-local frame（由呼叫方決定，可靜態或動態）
        """
        # 補上 EE 固定朝向，組成完整 7D pose
        object_pose     = torch.cat([object_pos, self.desired_orientation], dim=-1)
        place_pose_full = torch.cat([place_pos,  self.desired_orientation], dim=-1)

        # 更新 SM 內部的 place_pose（wxyz → xyzw 轉換後寫入，warp view 自動同步）
        self.place_pose[:] = place_pose_full[:, [0, 1, 2, 4, 5, 6, 3]]

        # 抬起目標：物件 x/y 保持不變，z 拉高到安全高度（SM 內部決定，不由外部傳入）
        lift_pose = object_pose.clone()
        lift_pose[:, 2] = self.lift_height

        # convert all transformations from (w, x, y, z) to (x, y, z, w)
        ee_pose         = ee_pose[:, [0, 1, 2, 4, 5, 6, 3]]
        object_pose     = object_pose[:, [0, 1, 2, 4, 5, 6, 3]]
        des_object_pose = lift_pose[:, [0, 1, 2, 4, 5, 6, 3]]

        # convert to warp
        ee_pose_wp = wp.from_torch(ee_pose.contiguous(), wp.transform)
        object_pose_wp = wp.from_torch(object_pose.contiguous(), wp.transform)
        des_object_pose_wp = wp.from_torch(des_object_pose.contiguous(), wp.transform)

        # run state machine
        wp.launch(
            kernel=infer_state_machine,
            dim=self.num_envs,
            inputs=[
                self.sm_dt_wp,
                self.sm_state_wp,
                self.sm_wait_time_wp,
                # input
                ee_pose_wp,
                object_pose_wp,
                des_object_pose_wp,
                # output
                self.des_ee_pose_wp,
                self.des_gripper_state_wp,
                # params
                self.offset_wp,
                self.position_threshold,
                # place / retreat targets
                self.place_pose_wp,
                self.retreat_pose_wp,
            ],
            device=self.device,
        )

        # convert transformations back to (w, x, y, z)
        des_ee_pose = self.des_ee_pose[:, [0, 1, 2, 6, 3, 4, 5]]
        # convert to torch
        return torch.cat([des_ee_pose, self.des_gripper_state.unsqueeze(-1)], dim=-1)
