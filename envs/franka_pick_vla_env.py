# envs/franka_pick_vla_env.py
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_abs_env_cfg import FrankaCubeLiftEnvCfg
from isaaclab.utils import configclass
from isaaclab.sensors import TiledCameraCfg, ContactSensorCfg, ImuCfg
import isaaclab.sim as sim_utils

from isaaclab.envs.mdp.recorders import ActionStateRecorderManagerCfg
from isaaclab.managers.recorder_manager import DatasetExportMode
from envs.custom_recorders import PreStepStructuredObsRecorderCfg


@configclass
class FrankaBaseEnvCfg(FrankaCubeLiftEnvCfg):
    """Task-agnostic 機械臂 base：robot（IK-Abs）+ overhead/wrist 相機
    + Goal 5 多模態感測（contact/IMU）+ RecorderManager。

    所有 task scene（pick-place / push / barrier）都繼承此類別，
    共用同一套機械臂與感測設定，只各自加上自己的場景物件與事件。
    """

    def __post_init__(self):
        # 先執行官方的初始化（設定 robot、action、commands、rewards 等）
        super().__post_init__()

        # Goal 5：啟用機械臂的接觸回報，否則 ContactSensor 永遠讀到 0
        # FRANKA_PANDA_CFG 預設 activate_contact_sensors=False
        self.scene.robot.spawn.activate_contact_sensors = True

        self.recorders = ActionStateRecorderManagerCfg(
            dataset_export_dir_path="datasets/franka_pick_demos",
            dataset_export_mode=DatasetExportMode.EXPORT_SUCCEEDED_ONLY,
            export_in_record_pre_reset=False,   # 必須設為 False，見下方 Pitfall
        )
        # 取代 flat obs recorder → 結構化 obs（joint + object + camera）
        self.recorders.record_pre_step_flat_policy_observations = PreStepStructuredObsRecorderCfg()

        # 必須大於 collect_demos.py 的 max_steps * control_dt
        # 預設 5.0s (250 steps) 會在我們的 episode 中途 timeout → dones=True → SM reset
        # 20.0s = 1000 steps，足夠完成 pick-place (通常 < 600 steps)
        self.episode_length_s = 20.0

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

        # ── Goal 5：多模態感測 ─────────────────────────────────────────
        # Tactile / 接觸力：兩根指尖各掛一個 ContactSensor
        # net_forces_w → (N, 1, 3) 世界座標淨接觸力，抓取/推擠時會出現尖峰
        self.scene.contact_lfinger = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
            update_period=0.0,          # 每個 sim step 更新
            history_length=0,
            debug_vis=False,
        )
        self.scene.contact_rfinger = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
            update_period=0.0,
            history_length=0,
            debug_vis=False,
        )

        # IMU：掛在 panda_hand，輸出線加速度 / 角速度（撞擊、震動可偵測）
        self.scene.imu_hand = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
            update_period=0.0,
            gravity_bias=(0.0, 0.0, 9.81),
            debug_vis=False,
        )


@configclass
class FrankaPickVLAEnvCfg(FrankaBaseEnvCfg):
    """Goal 1：pick-and-place task。

    場景沿用 base 的單一 cube（scene.object）；固定放置目標由 collect/scripted
    腳本傳入狀態機（非 env 層）。除 base 的機械臂 + 感測外不需額外場景物件。
    """
    pass


@configclass
class FrankaPickVLAEvalEnvCfg(FrankaCubeLiftEnvCfg):
    """
    Eval environment: same cameras as FrankaPickVLAEnvCfg, but NO recorder.

    episode_length_s is set to accommodate max_steps=300 with control_dt=0.02s:
      300 steps × 0.02s = 6.0s → use 10.0s for safety margin.
    The EvalRunner controls episode end via its own max_steps counter.
    """

    def __post_init__(self):
        super().__post_init__()

        # Safety margin: env's own timeout should not fire before EvalRunner's max_steps
        # control_dt = sim.dt * decimation = 0.01 * 2 = 0.02s
        # 10.0s / 0.02s = 500 steps >> max_steps=300
        self.episode_length_s = 10.0

        # Overhead camera（桌面俯視）— identical to FrankaPickVLAEnvCfg
        self.scene.overhead_camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/overhead_cam",
            offset=TiledCameraCfg.OffsetCfg(
                pos=(0.5, 0.0, 1.5),
                rot=(0.0, 0.707, 0.707, 0.0),
            ),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 1.0e5),
            ),
            width=224, height=224,
        )

        # Wrist camera（手腕視角）— identical to FrankaPickVLAEnvCfg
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
        # No self.recorders — eval does not write HDF5
