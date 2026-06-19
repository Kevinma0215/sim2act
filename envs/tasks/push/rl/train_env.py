# envs/franka_push_rl_env.py
#
# Phase 1.2：Push RL 訓練環境（PPO 用）。
#
# 與「收集用」的 FrankaPushRLCollectEnvCfg（rl/collect_env.py）刻意分開：
#   - 訓練版（本檔）：state obs、**無相機/recorder**、4096 env → 跑得快。
#   - 收集版：帶相機 + recorder，跑同一個訓好的 policy 錄 demo（Phase 3）。
# 兩者共用同一個 PlanarPushAction → policy 可直接搬。
#
# 繼承官方 IK-Abs FrankaCubeLiftEnvCfg（HIGH_PD robot），在其上：
#   1. arm action 換成 PlanarPushAction（x,y,yaw）
#   2. gripper 移除 action 並固定閉合（純推桿）
#   3. 加第二顆 box（object2）
#   4. 換上 push 專用 obs / reward / termination / event
#
# reward 設計見 push_rl_mdp.py 與 05-rl-push-oracle §6。權重為 v0，Phase 2 再調。

import os

from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.envs.mdp as mdp

from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_abs_env_cfg import (
    FrankaCubeLiftEnvCfg,
)

from envs.tasks.push.rl.action import PlanarPushActionCfg
from envs.tasks.push import PUSH_CORNER
import envs.tasks.push.rl.mdp as pmdp


# ─────────────────────────────────────────────────────────────────────────────
# MDP managers（push 專用，取代官方 lift 的對應 manager）
# ─────────────────────────────────────────────────────────────────────────────
@configclass
class PushObsCfg:
    """state-based observation（無相機，訓練快）。"""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        box1 = ObsTerm(func=pmdp.box1_position)       # privileged: box1 真值
        box2 = ObsTerm(func=pmdp.box2_position)       # privileged: box2 真值
        ee = ObsTerm(func=pmdp.ee_position)
        corner = ObsTerm(func=pmdp.corner_position)   # 固定桌角目標（常數）
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class PushRewardsCfg:
    """v3：在 v2.1（98% 但有捷徑）上強制「鏈式推」結構。

    v2.1 問題：success 只看 box2 到角 → policy 走捷徑（夾爪直推 box2 / 頂飛 box1 不修正）。
    v3：success 改為「box2 到角 **且** box1 貼著 box2」+ 懲罰 EE 靠近 box2（禁繞過 box1）
    + 加強 box1_near_box2（黏住）。皆為**結構/空間**約束，不用運動懲罰（記取 v2 教訓）。
    """

    # ── 引導（reach_behind 退回 0.5：它是「跟隨」型，只留小權重幫初期找接觸，不主導）──
    reach_behind = RewTerm(func=pmdp.reach_behind_box1, params={"std": 0.1}, weight=0.5)
    # ── 校正型：box1 應在「box2 正後方、box2→corner 線上」→ 偏離就被推回線（非跟隨）──
    box1_behind_box2 = RewTerm(
        func=pmdp.box1_behind_box2, params={"gap": 0.07, "std": 0.06}, weight=3.0
    )
    # ── 主 dense：朝桌角的推進「速度」（站著=0，無底分可養）────────────────────
    box1_progress = RewTerm(func=pmdp.box1_progress, weight=5.0)
    box2_progress = RewTerm(func=pmdp.box2_progress, weight=20.0)
    # ── 終點細修（std 0.05→0.03 + 門檻 0.03：逼 box2 推進角落更深）+ 大 success bonus ──
    box2_fine = RewTerm(func=pmdp.box2_to_corner_fine, params={"std": 0.02}, weight=6.0)
    box2_success = RewTerm(
        func=pmdp.box2_success_bonus, params={"threshold": 0.03, "box1_gap": 0.12}, weight=200.0
    )
    # ── 結構約束：禁止夾爪繞過 box1 直推 box2（空間懲罰，不傷推動）+ 鏈式對齊 ──────
    ee_away_from_box2 = RewTerm(func=pmdp.ee_near_box2, params={"std": 0.03}, weight=-2.0)
    box1_off_axis = RewTerm(func=pmdp.box1_off_axis_penalty, weight=-1.0)
    # ── 正則 ───────────────────────────────────────────────────────────────────
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)


@configclass
class PushTermCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=pmdp.box2_reached_corner, params={"threshold": 0.03, "box1_gap": 0.12})
    box1_drop = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")},
    )
    box2_drop = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object2")},
    )


# box init DR 半徑（公尺）。可用環境變數 PUSH_BOX_DR 覆寫（預設 ±3cm）。
# train_env / collect_env / eval_env 皆引用同一 PushEventCfg → 一處設定、三處一致。
# 失效分析結論：±3cm 過窄使 ACT 依賴脆弱的 wrist 相機；建議重收時拉到 ~0.12。
PUSH_BOX_DR = float(os.environ.get("PUSH_BOX_DR", "0.03"))


@configclass
class PushEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # 收斂 DR：維持 box1/box2 大致共線（呼應 01-strategy §3「收集收斂 DR」）
    # 半徑由 PUSH_BOX_DR 控制（預設 ±0.03；fix pipeline 用 0.12）
    reset_box1 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-PUSH_BOX_DR, PUSH_BOX_DR), "y": (-PUSH_BOX_DR, PUSH_BOX_DR), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
        },
    )
    reset_box2 = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-PUSH_BOX_DR, PUSH_BOX_DR), "y": (-PUSH_BOX_DR, PUSH_BOX_DR), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object2", body_names="Object2"),
        },
    )


@configclass
class EmptyCommandsCfg:
    """push 用固定桌角目標（在 reward/obs 內處理），不需 command manager。"""
    pass


@configclass
class EmptyCurriculumCfg:
    """清掉官方 lift 的 curriculum（它引用了已被換掉的 reward 項 joint_vel/action_rate）。"""
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Env configuration
# ─────────────────────────────────────────────────────────────────────────────
@configclass
class FrankaPushRLEnvCfg(FrankaCubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ── 1) arm action → 平面推桿 (x, y, yaw) ─────────────────────────────────
        self.actions.arm_action = PlanarPushActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls"
            ),
            body_offset=PlanarPushActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
            push_height=0.04,
            scale=(0.035, 0.035, 1.5708),  # v4：xy 0.05→0.035，推桿更溫和，box1 不易被頂飛打滑
        )
        # ── 2) gripper 固定閉合：移除 action + 預設關節閉合 ──────────────────────
        self.actions.gripper_action = None
        self.scene.robot.init_state.joint_pos["panda_finger_joint.*"] = 0.0

        # ── 3) 場景：box1 起點 + 第二顆 box（與 franka_push_env 一致）──────────────
        self.scene.object.init_state.pos = (0.45, 0.0, 0.055)
        self.scene.object2 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object2",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.15, 0.055), rot=(1, 0, 0, 0)),
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(0.8, 0.8, 0.8),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
            ),
        )

        # ── 4) 換上 push 專用 MDP managers ──────────────────────────────────────
        self.observations = PushObsCfg()
        self.rewards = PushRewardsCfg()
        self.terminations = PushTermCfg()
        self.events = PushEventCfg()
        self.commands = EmptyCommandsCfg()
        self.curriculum = EmptyCurriculumCfg()

        # ── 5) 一般設定 ─────────────────────────────────────────────────────────
        self.episode_length_s = 8.0     # push 比 lift 需要更多時間
        self.scene.num_envs = 4096


@configclass
class FrankaPushRLEnvCfg_PLAY(FrankaPushRLEnvCfg):
    """小場景 / 看畫面用。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
