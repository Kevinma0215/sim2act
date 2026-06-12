# envs/franka_pick_vla_env.py
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_abs_env_cfg import FrankaCubeLiftEnvCfg
from isaaclab.utils import configclass
from isaaclab.sensors import TiledCameraCfg
import isaaclab.sim as sim_utils


@configclass
class FrankaPickVLAEnvCfg(FrankaCubeLiftEnvCfg):
    def __post_init__(self):
        # 先執行官方的初始化（設定 robot、action、commands、rewards 等）
        super().__post_init__()

        # Overhead camera（桌面俯視）
        self.scene.overhead_camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/overhead_cam",
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.5, 0.0, 1.5),
                rot=(0.0, 0.707, 0.707, 0.0),  # 俯視向下
            ),
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, 
                clipping_range=(0.1, 1.0e5),
            ),
            width=224, height=224,
        )

        # Wrist camera（手腕視角，掛載在 panda_hand）
        self.scene.wrist_camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.05),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=12.0, focus_distance=400.0,
                horizontal_aperture=20.955, 
                clipping_range=(0.01, 5.0),
            ),
            width=224, height=224,
        )
