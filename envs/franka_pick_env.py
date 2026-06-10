# envs/franka_pick_env.py

from dataclasses import MISSING
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # 從 Isaac Lab 取正確的雲端路徑
from isaaclab_assets import FRANKA_PANDA_CFG


@configclass
class FrankaPickSceneCfg(InteractiveSceneCfg):
    """場景設定：桌面 pick-and-place 任務"""

    # 地面（放在 z=-1.05，讓桌面高度對齊 robot 底座）
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    # 燈光（Dome light 給全局均勻光）
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 1.0)),
    )

    # Franka Panda 機器人
    # prim_path 中 {ENV_REGEX_NS} 是 Isaac Lab 的環境命名空間
    # 並行 64 個環境時，每個環境的 robot 路徑為 /World/envs/env_0/Robot、env_1/Robot...
    robot: ArticulationCfg = FRANKA_PANDA_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    # 桌子（靜態道具，用 AssetBaseCfg）
    # rot=(0.707, 0, 0, 0.707) = Z 軸旋轉 90°（SeattleLabTable USD 預設朝向需要此修正）
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.0),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    # 目標方塊（可被抓取的物件）
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),  # 100g
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.055),   # 桌面高度 + 方塊半徑
            rot=(1.0, 0.0, 0.0, 0.0),  # 無旋轉（w, x, y, z）
        ),
    )

    # 俯視相機（固定在場景上方）
    overhead_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        update_period=0,    # 每個 physics step 都更新
        height=224, width=224,
        data_types=["rgb", "distance_to_image_plane"],  # depth
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1e5),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.5, 0.0, 1.0),    # robot 前方 0.5m、高 1.0m
            rot=(0.707, -0.707, 0.0, 0.0),  # 朝下看（Quaternion: 繞 X 轉 90°）
            convention="ros",   # 使用 ROS 相機座標 (Z forward)
        ),
    )

    # 腕部相機（掛在 panda_hand 上，跟著手臂動）
    wrist_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/WristCamera",
        update_period=0,
        height=224, width=224,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=21.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 1e5), # 近截面要小，因為手很近
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.08),   # panda_hand +Z 方向 8cm（朝夾爪側，出 mesh 外）
            rot=(1.0, 0.0, 0.0, 0.0),   # identity → 相機朝 panda_hand 的 +Z（向下）
            convention="ros",
        ),
    )

from isaaclab.sim import SimulationCfg

# 物理仿真設定
sim_cfg = SimulationCfg(
    dt=1/60,                    # 物理步長 60Hz（16.7ms）
    render_interval=2,          # 每 2 個物理步渲染一次（等效 30Hz 渲染）
    # disable_contact_processing 已移除：新版預設 contact 處理開啟
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.0,
        dynamic_friction=1.0,
    ),
)