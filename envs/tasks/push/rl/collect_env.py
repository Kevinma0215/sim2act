# envs/franka_push_rl_collect_env.py
#
# Phase 3.2：用「訓好的 RL push policy」收 demo 的環境。
#
# 設計：以 FrankaBaseEnvCfg（相機 + recorder + contact 感測，與 SM 收集共用）為底，
#       套上與「訓練版 FrankaPushRLEnvCfg」**完全相同**的 action（PlanarPushAction）與
#       observation（PushObsCfg）→ 匯出的 policy 可原生跑，零 obs 重建 / action 重算。
#       再把 action recorder 換成 8 維 IK-Abs（PreStepPlanarPushActionRecorderCfg），
#       讓錄到的 push demo 與 pick/barrier 同格式。
#
# 影像/proprio/contact 沿用 PreStepStructuredObsRecorder（直接讀 scene）。

from isaaclab.assets import RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from envs.base.franka_base_env import FrankaBaseEnvCfg
from envs.tasks.push.rl.action import PlanarPushActionCfg
from envs.base.recorders import PreStepPlanarPushActionRecorderCfg
from envs.tasks.push.rl.train_env import (
    PushObsCfg,
    PushRewardsCfg,
    PushEventCfg,
    EmptyCommandsCfg,
    EmptyCurriculumCfg,
)


@configclass
class FrankaPushRLCollectEnvCfg(FrankaBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()  # 相機 + recorder + contact + IK-Abs robot

        # ── 與訓練版相同的 action（PlanarPushAction）+ 固定閉合夾爪 ────────────────
        self.actions.arm_action = PlanarPushActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(
                command_type="pose", use_relative_mode=False, ik_method="dls"
            ),
            body_offset=PlanarPushActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
            push_height=0.04,
            scale=(0.035, 0.035, 1.5708),  # 必須與訓練一致
        )
        self.actions.gripper_action = None
        self.scene.robot.init_state.joint_pos["panda_finger_joint.*"] = 0.0

        # ── 場景：box1 起點 + box2（與訓練一致）─────────────────────────────────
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

        # ── 與訓練相同的 obs（policy 才跑得對）+ push MDP managers ─────────────────
        self.observations = PushObsCfg()
        self.rewards = PushRewardsCfg()       # 收集不用，但避免 lift rewards 引用已移除的 command
        self.events = PushEventCfg()           # 收斂 DR（box1/box2 ±3cm）
        self.commands = EmptyCommandsCfg()
        self.curriculum = EmptyCurriculumCfg()
        # ⚠️ 不覆寫 terminations：沿用 lift 預設（time_out + object_dropping）。
        #    刻意「不」讓 env 在 success 時自動結束 → 由 collect 腳本手動偵測成功 + reset/export
        #    （與 collect_demos.py 相同流程；避免 box2 在讀取成功前被 auto-reset）。
        #    episode_length_s=20s（FrankaBaseEnvCfg）≫ 收集 max_steps → time_out 不會提前觸發。

        # ── 關鍵：action recorder 換成 8 維 IK-Abs（與 pick/barrier 同格式）─────────
        self.recorders.record_pre_step_actions = PreStepPlanarPushActionRecorderCfg()
