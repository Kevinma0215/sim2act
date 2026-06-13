# envs/franka_push_env.py
#
# Goal 2 + Goal 3：在 pick-place 場景上加入「第二顆方塊」，並設定推擠任務。
#
# 任務：用方塊1（object）把方塊2（object2）推向桌面的右前方角落。
#   - 兩顆方塊初始大致與「角落方向」共線（box1 在後、box2 在前），
#     讓 box1 被推時正面撞上 box2，把 box2 推到角落。
#   - 隨機化刻意收斂（±3cm），維持正面接觸的可重現性（見 plan 風險緩解）。
#
# 繼承 FrankaPickVLAEnvCfg → 自動帶 overhead/wrist 相機、Goal 5 多模態感測、recorder。
# object2 的位姿由 custom_recorders 自動偵測並錄入（obs/object2_pos, object2_quat）。

from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.envs.mdp as mdp

from envs.franka_pick_vla_env import FrankaBaseEnvCfg

# 推擠目標角落（env-local frame，桌面右前方），collect 腳本會用到同一座標
PUSH_CORNER = (0.65, 0.30, 0.02)


@configclass
class FrankaPushEnvCfg(FrankaBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ── box1（object）起點：機械臂前方、角落方向的「後側」 ──────────────
        self.scene.object.init_state.pos = (0.45, 0.0, 0.055)

        # ── box2（object2）：box1 與角落之間，與兩者大致共線 ─────────────────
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

        # ── 收斂 box1 隨機化（覆蓋父類別的大範圍），維持正面接觸 ────────────
        self.events.reset_object_position.params["pose_range"] = {
            "x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0),
        }
        # ── 新增 box2 的 reset 隨機化 ─────────────────────────────────────────
        self.events.reset_object2_position = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("object2", body_names="Object2"),
            },
        )
