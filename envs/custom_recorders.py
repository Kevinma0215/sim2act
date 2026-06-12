# envs/custom_recorders.py
#
# 自訂 RecorderTerm：取代 PreStepFlatPolicyObservationsRecorder
# 把 low-dim obs + 相機影像一起錄成結構化 obs/
#
# HDF5 輸出結構：
#   obs/
#     joint_pos      (T, 9)   絕對關節角度
#     joint_vel      (T, 9)   絕對關節速度
#     object_pos     (T, 3)   物件位置（env-local frame）
#     object_quat    (T, 4)   物件朝向（wxyz）
#     rgb_overhead   (T, 224, 224, 3)  uint8
#     rgb_wrist      (T, 224, 224, 3)  uint8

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
        origins = env.scene.env_origins  # (N, 3)

        obs = {
            # ── Low-dim proprioception ─────────────────────────────────────
            "joint_pos":   env.scene["robot"].data.joint_pos,          # (N, 9)
            "joint_vel":   env.scene["robot"].data.joint_vel,          # (N, 9)
            # ── Object state（env-local frame）────────────────────────────
            "object_pos":  env.scene["object"].data.root_pos_w - origins,  # (N, 3)
            "object_quat": env.scene["object"].data.root_quat_w,           # (N, 4) wxyz
            # ── Camera images（uint8, 0-255）──────────────────────────────
            "rgb_overhead": env.scene["overhead_camera"].data.output["rgb"],  # (N, 224, 224, 3)
            "rgb_wrist":    env.scene["wrist_camera"].data.output["rgb"],     # (N, 224, 224, 3)
        }
        return "obs", obs


@configclass
class PreStepStructuredObsRecorderCfg(RecorderTermCfg):
    """Config for PreStepStructuredObsRecorder."""
    class_type: type = PreStepStructuredObsRecorder
