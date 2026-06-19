# envs/franka_base_env.py
#
# Franka env config 繼承鏈（由淺到深，每層只負責一件事）：
#
#   FrankaCubeLiftEnvCfg            （官方：robot + IK-Abs action + lift task）
#        │
#   FrankaSensorEnvCfg             （+ overhead RGB-D / wrist RGB 相機）← 感知層
#        ├── FrankaPickVLAEvalEnvCfg（+ 較短 episode；無 recorder）      ← 評估分支
#        │
#   FrankaBaseEnvCfg               （+ contact 感測 + RecorderManager）  ← 資料收集層
#        ├── FrankaPickVLAEnvCfg    （pick-and-place，沿用單一 cube）
#        └── FrankaBarrierEnvCfg    （+ 屏障牆，見 tasks/barrier/collect_env.py）
#        （push 走 RL：FrankaPushRLCollectEnvCfg 亦繼承本層，見 tasks/push/rl/collect_env.py）
#
# 設計原則：相機是「收集」與「評估」共用的感知，故抽到 FrankaSensorEnvCfg 當單一事實來源；
# 只有收集才需要的 recorder / contact 放在 FrankaBaseEnvCfg。評估分支從感知層分岔，
# 天生不帶 recorder，無需「先繼承再關掉」。
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_abs_env_cfg import FrankaCubeLiftEnvCfg
from isaaclab.utils import configclass
from isaaclab.sensors import TiledCameraCfg, ContactSensorCfg
import isaaclab.sim as sim_utils

from isaaclab.envs.mdp.recorders import ActionStateRecorderManagerCfg
from isaaclab.managers.recorder_manager import DatasetExportMode
from envs.base.recorders import PreStepStructuredObsRecorderCfg


def _overhead_camera_cfg(with_depth: bool) -> TiledCameraCfg:
    """桌面俯視相機（單一事實來源）。with_depth=True 時加 distance_to_image_plane。"""
    data_types = ["rgb", "distance_to_image_plane"] if with_depth else ["rgb"]
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/overhead_cam",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.5, 0.0, 1.5),
            rot=(0.0, 0.707, 0.707, 0.0),  # 俯視向下
        ),
        data_types=data_types,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        width=224, height=224,
    )


def _wrist_camera_cfg() -> TiledCameraCfg:
    """手腕相機（掛載在 panda_hand，單一事實來源）。"""
    return TiledCameraCfg(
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


def _side_camera_cfg(width: int = 640, height: int = 360) -> TiledCameraCfg:
    """側錄 / 電影視角相機（**僅 eval 錄影用**）。

    - 不進 policy obs、不掛在收集/訓練 env → 對資料與訓練零影響（由 attach_side_camera 在 eval 端 opt-in）。
    - cfg 的 offset 只是占位；實際朝向在執行期由 VideoRecorder.set_world_poses_from_view 對準場景。
    """
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/side_cam",
        offset=TiledCameraCfg.OffsetCfg(pos=(1.5, 1.2, 0.9), rot=(1.0, 0.0, 0.0, 0.0)),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5),
        ),
        width=width, height=height,
    )


def attach_side_camera(env_cfg, width: int = 640, height: int = 360) -> None:
    """把側錄相機掛到 eval env 的 scene（**僅錄影時呼叫**）。

    只動傳入的 eval env_cfg 實例 → 收集 / 訓練 / 一般 eval 完全不受影響。
    """
    env_cfg.scene.side_camera = _side_camera_cfg(width, height)


@configclass
class FrankaSensorEnvCfg(FrankaCubeLiftEnvCfg):
    """感知層：在官方 lift env 上加 overhead RGB-D + wrist RGB 相機。

    收集（FrankaBaseEnvCfg）與評估（FrankaPickVLAEvalEnvCfg）都繼承此層，
    確保兩邊的相機設定永遠一致（單一事實來源）。
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.overhead_camera = _overhead_camera_cfg(with_depth=True)
        self.scene.wrist_camera = _wrist_camera_cfg()

        # ── 關掉 stock LiftEnvCfg 的 object_pose command debug marker（紅綠藍 frame 軸）─────
        # 它會在 goal pose + current body(panda_hand=夾爪) 各畫一組座標軸，且因為是場景真 prim
        # → 被 overhead/wrist 相機一起拍進去，污染「收集資料」與「eval」兩邊的影像。
        # 只關 debug_vis（保留 command 本身，obs/reward term 仍可引用 object_pose）。
        cmd = getattr(self.commands, "object_pose", None)
        if cmd is not None:
            cmd.debug_vis = False


@configclass
class FrankaBaseEnvCfg(FrankaSensorEnvCfg):
    """資料收集層：在感知層上加 Goal 5 接觸感測 + RecorderManager。

    所有 task scene（pick-place / push / barrier）都繼承此類別，
    共用同一套機械臂、相機、接觸感測與 recorder，只各自加上自己的場景物件與事件。
    """

    def __post_init__(self):
        super().__post_init__()

        # 必須大於 collect_demos.py 的 max_steps * control_dt
        # 預設 5.0s (250 steps) 會在 episode 中途 timeout → dones=True → SM reset
        # 20.0s = 1000 steps，足夠完成 pick-place (通常 < 600 steps)
        self.episode_length_s = 20.0

        # Goal 5：啟用機械臂的接觸回報，否則 ContactSensor 永遠讀到 0
        # FRANKA_PANDA_CFG 預設 activate_contact_sensors=False
        self.scene.robot.spawn.activate_contact_sensors = True

        # ── Goal 5：Tactile / 接觸力（兩根指尖各掛一個 ContactSensor）─────────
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

        # ── RecorderManager：成功 episode 才匯出 HDF5 ────────────────────────
        self.recorders = ActionStateRecorderManagerCfg(
            dataset_export_dir_path="_out/datasets/franka_pick_demos",
            dataset_export_mode=DatasetExportMode.EXPORT_SUCCEEDED_ONLY,
            export_in_record_pre_reset=False,   # 必須設為 False，見 03-demo-pipeline.md
        )
        # 取代 flat obs recorder → 結構化 obs（joint + object + camera + contact）
        self.recorders.record_pre_step_flat_policy_observations = PreStepStructuredObsRecorderCfg()


@configclass
class FrankaPickVLAEnvCfg(FrankaBaseEnvCfg):
    """Goal 1：pick-and-place task。

    場景沿用 base 的單一 cube（scene.object）；固定放置目標由 collect/scripted
    腳本傳入狀態機（非 env 層）。除 base 的機械臂 + 感測外不需額外場景物件。
    """
    pass


@configclass
class FrankaPickVLAEvalEnvCfg(FrankaSensorEnvCfg):
    """評估環境：與收集共用相機（繼承感知層），但**不帶 recorder / 接觸感測**。

    episode_length_s 配合 EvalRunner 的 max_steps=300、control_dt=0.02s：
      300 steps × 0.02s = 6.0s → 設 10.0s 留安全餘裕。
    episode 結束由 EvalRunner 的 max_steps 計數器控制。
    """

    def __post_init__(self):
        super().__post_init__()
        # 安全餘裕：env 自身 timeout 不應早於 EvalRunner 的 max_steps
        # control_dt = sim.dt * decimation = 0.01 * 2 = 0.02s；10.0s / 0.02s = 500 steps >> 300
        self.episode_length_s = 10.0
