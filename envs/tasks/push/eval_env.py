# envs/franka_push_eval_env.py
#
# Phase 4：push 任務的 ACT eval 環境。
#
# 與 FrankaPickVLAEvalEnvCfg 一樣是「感知層 + 無 recorder + 短 episode」，
# 但加上第二顆 box（object2）與 push 的收斂 DR，讓訓好的 ACT 在 push 場景被評估。
#
# 注意：eval 用 **IK-Abs 8 維 action**（ACT 輸出的格式，與 demo 一致），
# 不是訓練 RL 用的 PlanarPushAction —— ACT 直接吐完整 EE pose。
#
# 成功判定（box2 到角 ∧ box1 貼 box2、不要求夾爪張開）在 eval_runner / eval_policy 處理。

from isaaclab.assets import RigidObjectCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from envs.base.franka_base_env import FrankaPickVLAEvalEnvCfg
from envs.tasks.push.rl.train_env import PushEventCfg
from envs.tasks.push import PUSH_CORNER  # noqa: F401  (供 eval_policy 匯入桌角)


@configclass
class FrankaPushVLAEvalEnvCfg(FrankaPickVLAEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # box1 起點 + 固定閉合的夾爪預設（與收集/訓練分布一致）
        self.scene.object.init_state.pos = (0.45, 0.0, 0.055)
        self.scene.robot.init_state.joint_pos["panda_finger_joint.*"] = 0.0

        # 第二顆 box（與 collect / 訓練一致）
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

        # 收斂 DR（box1/box2 ±3cm）：與收集分布一致（要測更寬空間泛化再調寬，見 05 §2.5）
        self.events = PushEventCfg()
