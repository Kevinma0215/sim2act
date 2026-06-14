# envs/custom_recorders.py
#
# 自訂 RecorderTerm：取代 PreStepFlatPolicyObservationsRecorder
# 把 low-dim obs + 相機影像一起錄成結構化 obs/
#
# HDF5 輸出結構：
#   obs/
#     joint_pos      (T, 9)   絕對關節角度
#     joint_vel      (T, 9)   絕對關節速度
#     joint_torque   (T, 9)   施加扭矩 / effort（Goal 5）
#     object_pos     (T, 3)   物件位置（env-local frame）
#     object_quat    (T, 4)   物件朝向（wxyz）
#     rgb_overhead   (T, 224, 224, 3)  uint8
#     rgb_wrist      (T, 224, 224, 3)  uint8
#     depth_overhead (T, 224, 224, 1)  float32 公尺（Goal 5）
#     contact_lfinger (T, 3)  左指尖淨接觸力（世界座標, N）（Goal 5）
#     contact_rfinger (T, 3)  右指尖淨接觸力（世界座標, N）（Goal 5）
#   （push 任務額外含 object2_pos / object2_quat）
#
# 註：IMU 已依設計決策 D4 移除（固定基座下，hand 的線加速度/角速度可由
#     joint-state + FK 完全推得，屬冗餘感測）。

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass


class PreStepStructuredObsRecorder(RecorderTerm):
    """
    record_pre_step() 回傳結構化 dict，RecorderManager 會展開成：
      obs/joint_pos, obs/joint_vel, obs/object_pos, obs/object_quat,
      obs/rgb_overhead, obs/rgb_wrist
    """

    def record_pre_step(self):
        env = self._env
        scene = env.scene
        origins = scene.env_origins  # (N, 3)
        N = origins.shape[0]
        robot = scene["robot"]

        obs = {
            # ── Low-dim proprioception ─────────────────────────────────────
            "joint_pos":   robot.data.joint_pos,          # (N, 9)
            "joint_vel":   robot.data.joint_vel,          # (N, 9)
            "joint_torque": robot.data.applied_torque,    # (N, 9) effort（Goal 5）
            # ── Object state（env-local frame）────────────────────────────
            "object_pos":  scene["object"].data.root_pos_w - origins,  # (N, 3)
            "object_quat": scene["object"].data.root_quat_w,           # (N, 4) wxyz
            # ── EE（TCP）位置（env-local）：QC「手臂是否碰 box2」用真實 EE，與收集閘門一致 ──
            "ee_pos": scene["ee_frame"].data.target_pos_w[:, 0, :] - origins,  # (N, 3)
            # ── Camera images（uint8, 0-255）──────────────────────────────
            "rgb_overhead": scene["overhead_camera"].data.output["rgb"],  # (N, 224, 224, 3)
            "rgb_wrist":    scene["wrist_camera"].data.output["rgb"],     # (N, 224, 224, 3)
            # ── Depth（公尺, float32）（Goal 5）────────────────────────────
            "depth_overhead": scene["overhead_camera"].data.output["distance_to_image_plane"],  # (N,224,224,1)
        }

        # ── Tactile / 接觸力（Goal 5）──────────────────────────────────────
        # net_forces_w: (N, num_bodies, 3) → 單一指尖 prim → 攤平成 (N, 3)
        if "contact_lfinger" in scene.sensors:
            obs["contact_lfinger"] = scene["contact_lfinger"].data.net_forces_w.reshape(N, -1)
        if "contact_rfinger" in scene.sensors:
            obs["contact_rfinger"] = scene["contact_rfinger"].data.net_forces_w.reshape(N, -1)

        # ── push 任務的第二顆方塊（若存在）─────────────────────────────────
        if "object2" in scene.rigid_objects:
            obs["object2_pos"]  = scene["object2"].data.root_pos_w - origins  # (N, 3)
            obs["object2_quat"] = scene["object2"].data.root_quat_w           # (N, 4)

        return "obs", obs


@configclass
class PreStepStructuredObsRecorderCfg(RecorderTermCfg):
    """Config for PreStepStructuredObsRecorder."""
    class_type: type = PreStepStructuredObsRecorder


class PreStepPlanarPushActionRecorder(RecorderTerm):
    """錄「8 維 IK-Abs pose」當 actions，與 pick/barrier（IK-Abs）同格式。

    RL push 的 env action 是 PlanarPushAction 的 3 維 (x,y,yaw)，但其內部已把它展開成
    7 維 IK-Abs pose（root frame pos+quat）存在 _pose_command。本 recorder 取該 7 維 +
    補 gripper(固定閉合) = 8 維，取代預設的 PreStepActionsRecorder（後者只會錄 3 維 raw）。
    → 下游 LeRobot/ACT/eval 看到的 push action 與 pick/barrier 完全同格式（8 維 IK-Abs）。
    """

    def record_pre_step(self):
        # process_action 先於 record_pre_step → 此時 _pose_command 已是本步命令
        term = self._env.action_manager.get_term("arm_action")
        pose = term._pose_command  # (N, 7) root frame: pos(3)+quat(4)
        gripper = torch.full((pose.shape[0], 1), self.cfg.gripper_value, device=pose.device)
        return "actions", torch.cat([pose, gripper], dim=-1)  # (N, 8)


@configclass
class PreStepPlanarPushActionRecorderCfg(RecorderTermCfg):
    """Config for PreStepPlanarPushActionRecorder。

    gripper_value：固定閉合時 gripper 維度要錄的常數值。push 推桿全程閉合 → 常數。
    （若要與 pick/barrier 的「閉合」數值嚴格一致，依其 binary gripper action 慣例調整。）
    """
    class_type: type = PreStepPlanarPushActionRecorder
    gripper_value: float = 0.0
