# envs/push_rl_action.py
#
# 自訂 action term：PlanarPushAction
# ─────────────────────────────────────────────────────────────────────────────
# 目的：把 RL policy 的「精簡推桿動作」(x, y, yaw) 3 維，展開成 Isaac Lab IK-Abs
#       所需的完整 7 維 EE pose [pos(3), quat(4)]，再交給已驗證過的 Differential IK
#       機制求 joint target。夾爪不在此 term 控制（env 層固定閉合）。
#
# 為什麼這樣設計（呼應 04-push-task-analysis）：
#   - 只控 (x, y, yaw) → 動作空間最小、PPO 收斂快。
#   - yaw 可學 → 直接修 §4-B「推桿 yaw 未對齊推進方向」。
#   - 每步用「當下 EE pose」做相對位移 → 天生 closed-loop，修 §4-A「開環失聯」。
#   - z 鎖在 push_height、姿態固定朝下繞 z 轉 → 維持貼桌推進，不浮起。
#
# 介面相容性：訓練與收集（collect_demos）共用同一個 action term，所以 policy 在
#   兩邊吃同樣 obs、吐同樣 3 維動作；收集時 recorder 仍錄到底層 IK 算出的 8 維
#   IK-Abs，可直接餵 ACT（pipeline 一行不改）。
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING

import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction


class PlanarPushAction(DifferentialInverseKinematicsAction):
    """3 維 (x, y, yaw) 平面推桿動作，內部展開為 IK-Abs 7 維 pose。

    繼承 DifferentialInverseKinematicsAction，重用其 IK controller / jacobian /
    apply_actions（不碰那段已驗證的數學）。只覆寫：
      - action_dim：3（policy 輸出維度）
      - process_actions：把 3 維展開成 7 維 pose 命令交給 IK controller
      - reset
    """

    cfg: "PlanarPushActionCfg"

    def __init__(self, cfg: "PlanarPushActionCfg", env):
        # 父類 __init__ 會用 self.action_dim（=3，下面有覆寫）建立 _raw_actions / _scale，
        # 並建立 self._ik_controller（其 action_dim=7，command_type="pose"）。
        super().__init__(cfg, env)

        # 朝下的基準姿態（wxyz）= 繞 x 轉 180°（夾爪垂直朝下）
        self._down_quat = torch.tensor(
            [0.0, 1.0, 0.0, 0.0], device=self.device
        ).repeat(self.num_envs, 1)
        # 世界 z 軸（繞它轉 yaw）
        self._z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1)
        # 7 維 pose 命令緩衝（debug 可印）
        self._pose_command = torch.zeros(self.num_envs, 7, device=self.device)

    # ── policy 看到的動作維度 = 3 ────────────────────────────────────────────────
    @property
    def action_dim(self) -> int:
        return 3

    # ── 把 (x, y, yaw) 展開成 7 維 pose 命令 ────────────────────────────────────────
    def process_actions(self, actions: torch.Tensor):
        # actions: (N, 3) 原始 policy 輸出（未縮放）
        self._raw_actions[:] = actions
        scaled = self._raw_actions * self._scale  # (N,3): dx, dy, dyaw

        # 當下 EE pose（root frame），closed-loop 的基準點
        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()

        # 位置：相對位移（x,y），z 鎖在 push_height
        target_x = ee_pos_curr[:, 0] + scaled[:, 0]
        target_y = ee_pos_curr[:, 1] + scaled[:, 1]
        target_z = torch.full_like(target_x, self.cfg.push_height)
        target_pos = torch.stack([target_x, target_y, target_z], dim=-1)

        # 姿態：固定朝下，繞世界 z 轉一個絕對 yaw（dyaw 即縮放後的絕對角，已被 scale 限幅）
        yaw = scaled[:, 2]
        q_yaw = math_utils.quat_from_angle_axis(yaw, self._z_axis)        # (N,4) wxyz
        target_quat = math_utils.quat_mul(q_yaw, self._down_quat)         # 先朝下再繞 z

        # 組成 7 維 pose 命令並交給 IK controller（沿用父類的 set_command 介面）
        self._pose_command[:, 0:3] = target_pos
        self._pose_command[:, 3:7] = target_quat
        self._processed_actions[:] = self._raw_actions  # 保留語意（debug 用）
        self._ik_controller.set_command(self._pose_command, ee_pos_curr, ee_quat_curr)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0


@configclass
class PlanarPushActionCfg(DifferentialInverseKinematicsActionCfg):
    """PlanarPushAction 的設定。

    沿用 DifferentialInverseKinematicsActionCfg 的欄位（asset_name / joint_names /
    body_name / controller / body_offset），額外加 push_height。
    注意：scale 要給「長度 3」的 tuple，分別縮放 (dx, dy, dyaw)。
    """

    class_type: type = PlanarPushAction

    # 推進高度（root frame，公尺）：box 質心約 0.055，推在略低處抑制前傾（見 §4-G）
    push_height: float = 0.04

    # scale：dx, dy 每步最大位移(m)；dyaw 絕對 yaw 幅度(rad)。預設 5cm / 5cm / 90°
    scale: tuple = (0.05, 0.05, 1.5708)
