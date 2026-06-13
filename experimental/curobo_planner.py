# experimental/curobo_planner.py
#
# cuRobo（NVIDIA GPU motion planner）整合接點 — collision-aware 路徑規劃。
#
# 用途：在 barrier 任務中「用規劃出的無碰撞軌跡取代 FSM 的 move 階段」。
#   FSM（pick_place_cube_sm.py）負責 pick / grasp / place 的細部垂直動作；
#   本模組把屏障（與桌面）註冊成 collision world，規劃「抓起後 → 放置點上方」
#   這段越障 transfer 的無碰撞軌跡。
#
# 設計原則：
#   - 障礙物幾何的單一事實來源在 envs/franka_barrier_env.py:barrier_collision_cuboids()，
#     本模組只吃「與 planner 無關」的通用 cuboid 規格（不反向依賴 env）。
#   - cuRobo 在關節空間規劃；本模組同時提供：
#       (a) joint trajectory（最嚴謹：餵給 joint-position action 的 env 直接執行）
#       (b) 每個 waypoint 的 EE pose（用 FK 換算，可直接驅動現有 IK-Abs env）
#
# ─────────────────────────────────────────────────────────────────────────────
# ⚠ 本檔為 scaffold：以下標 [VERIFY] 之處依 cuRobo / IsaacLab 版本而異，
#   請在裝有 cuRobo 的機器上對照實際 API 收尾後再正式使用。
# 安裝：見 https://curobo.org/get_started/1_install_instructions.html
#   （Isaac 環境內通常：./isaaclab.sh -p -m pip install <curobo wheel 或 source>）
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

from dataclasses import dataclass, field

# ── 受保護的 cuRobo import：未安裝時給明確指引，而非在 import 時直接炸掉 ──────────
try:
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    from curobo.types.state import JointState
    from curobo.geom.types import WorldConfig, Cuboid
    from curobo.wrap.reacher.motion_gen import (
        MotionGen,
        MotionGenConfig,
        MotionGenPlanConfig,
    )
    from curobo.util_file import get_robot_configs_path, join_path, load_yaml

    CUROBO_AVAILABLE = True
    _CUROBO_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - 取決於執行環境
    CUROBO_AVAILABLE = False
    _CUROBO_IMPORT_ERROR = exc


@dataclass
class PlanResult:
    """規劃結果。frame：機械臂 base frame（見 BarrierMotionPlanner 的 frame 說明）。"""

    success: bool
    joint_names: list[str] = field(default_factory=list)
    # (T, dof) 規劃出的關節軌跡（已插值）。dof = 機械臂關節數（Franka = 7）。
    joint_trajectory = None  # torch.Tensor | None
    # 每個 waypoint 的 EE pose：(T, 3) 位置 + (T, 4) wxyz 朝向（FK 換算）。
    ee_positions = None      # torch.Tensor | None
    ee_quaternions = None    # torch.Tensor | None
    message: str = ""


class BarrierMotionPlanner:
    """cuRobo MotionGen 的薄包裝，把 barrier 場景的障礙物餵進 collision world。

    典型用法（hybrid，見 scripts/run_barrier_curobo.py）：
        planner = BarrierMotionPlanner(
            obstacles=barrier_collision_cuboids(),
            device=env.unwrapped.device,
        )
        res = planner.plan(
            isaac_joint_pos=robot.data.joint_pos[0],     # (9,) IsaacLab 順序
            isaac_joint_names=robot.data.joint_names,    # 9 個名稱
            goal_ee_pos=(0.5, 0.18, 0.40),               # 放置點上方
            goal_ee_quat_wxyz=(0.0, 1.0, 0.0, 0.0),      # 朝下
        )
        if res.success:
            for pos, quat in zip(res.ee_positions, res.ee_quaternions):
                ... # 餵給 IK-Abs action 逐點追蹤
    """

    def __init__(
        self,
        obstacles: list[dict],
        device: str = "cuda:0",
        robot_config_file: str = "franka.yml",
        interpolation_dt: float = 0.02,
        collision_activation_distance: float = 0.02,
        # env-local → base frame 的偏移；機械臂 root 不在 env 原點時才需要。
        # base_frame_offset = robot_base_pos（env-local）。預設假設兩者重合。
        base_frame_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        warmup: bool = True,
    ):
        if not CUROBO_AVAILABLE:
            raise RuntimeError(
                "cuRobo 未安裝或無法 import，無法使用 collision-aware 規劃。\n"
                f"原始錯誤：{_CUROBO_IMPORT_ERROR}\n"
                "安裝指引：https://curobo.org/get_started/1_install_instructions.html"
            )

        self.device = device
        self.base_frame_offset = base_frame_offset
        self._tensor_args = TensorDeviceType(device=device)

        # ── 1) 建立 collision world（把通用 cuboid 規格轉成 cuRobo Cuboid）─────────
        #     [VERIFY] Cuboid(pose=[x,y,z,qw,qx,qy,qz], dims=[lx,ly,lz])，pose 為「base frame」。
        cuboids = []
        ox, oy, oz = base_frame_offset
        for o in obstacles:
            x, y, z, qw, qx, qy, qz = o["pose"]
            cuboids.append(
                Cuboid(
                    name=o["name"],
                    pose=[x - ox, y - oy, z - oz, qw, qx, qy, qz],
                    dims=list(o["dims"]),
                )
            )
        world_cfg = WorldConfig(cuboid=cuboids)

        # ── 2) 載入 Franka robot config（cuRobo 內建 franka.yml）──────────────────
        #     [VERIFY] franka.yml 內含 EE link（多為 panda_hand）與關節順序；
        #     若你的 IK-Abs action 控制的是別的 EE body，請在此覆寫 ee_link。
        robot_cfg = load_yaml(join_path(get_robot_configs_path(), robot_config_file))["robot_cfg"]

        # ── 3) 建立 MotionGen ─────────────────────────────────────────────────────
        motion_gen_cfg = MotionGenConfig.load_from_robot_config(
            robot_cfg,
            world_cfg,
            self._tensor_args,
            interpolation_dt=interpolation_dt,
            collision_activation_distance=collision_activation_distance,
        )
        self.motion_gen = MotionGen(motion_gen_cfg)
        if warmup:
            # 第一次規劃會編譯 kernel，warmup 先吃掉這段延遲。
            self.motion_gen.warmup()

        # cuRobo 規劃所用的關節順序（機械臂 7 軸，不含夾爪）。
        # [VERIFY] 屬性名稱依版本可能是 kinematics.joint_names。
        self.planner_joint_names: list[str] = list(self.motion_gen.kinematics.joint_names)

    # ──────────────────────────────────────────────────────────────────────────
    def _reorder_to_planner(self, isaac_joint_pos, isaac_joint_names):
        """把 IsaacLab 的關節向量(9) 重排成 cuRobo 規劃用的關節順序(7)。

        IsaacLab 與 cuRobo 的關節排序不保證相同，且 IsaacLab 多含 2 個夾爪關節，
        必須用「名稱」對應，不能假設 index 一致。
        """
        name_to_idx = {n: i for i, n in enumerate(isaac_joint_names)}
        missing = [n for n in self.planner_joint_names if n not in name_to_idx]
        if missing:
            raise KeyError(
                f"IsaacLab 關節中找不到 planner 需要的關節 {missing}；"
                f"IsaacLab joint_names={list(isaac_joint_names)}"
            )
        idx = [name_to_idx[n] for n in self.planner_joint_names]
        return isaac_joint_pos[idx]

    def plan(
        self,
        isaac_joint_pos,
        isaac_joint_names,
        goal_ee_pos,
        goal_ee_quat_wxyz,
        max_attempts: int = 5,
    ) -> PlanResult:
        """規劃從目前關節狀態到目標 EE pose 的無碰撞軌跡。

        Args:
            isaac_joint_pos:  (num_dof,) 目前關節角度，IsaacLab 順序（含夾爪）。
            isaac_joint_names: 對應的關節名稱（與 isaac_joint_pos 等長）。
            goal_ee_pos:       (3,) 目標 EE 位置，**機械臂 base frame**（=env-local 扣掉 base_frame_offset）。
            goal_ee_quat_wxyz: (4,) 目標 EE 朝向 wxyz。
        """
        import torch

        start_q = self._reorder_to_planner(isaac_joint_pos, isaac_joint_names)
        start_state = JointState.from_position(
            start_q.view(1, -1).to(self.device),
            joint_names=self.planner_joint_names,
        )

        ox, oy, oz = self.base_frame_offset
        gp = torch.tensor(
            [goal_ee_pos[0] - ox, goal_ee_pos[1] - oy, goal_ee_pos[2] - oz],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3)
        gq = torch.tensor(list(goal_ee_quat_wxyz), device=self.device, dtype=torch.float32).view(1, 4)
        goal_pose = Pose(position=gp, quaternion=gq)

        # [VERIFY] plan_single 簽名 / 回傳依版本：result.success, get_interpolated_plan()。
        result = self.motion_gen.plan_single(
            start_state, goal_pose, MotionGenPlanConfig(max_attempts=max_attempts)
        )

        success = bool(result.success.item()) if result.success is not None else False
        if not success:
            return PlanResult(
                success=False,
                joint_names=self.planner_joint_names,
                message=f"cuRobo 規劃失敗（status={getattr(result, 'status', None)}）",
            )

        traj = result.get_interpolated_plan()           # JointState
        q = traj.position                                # (T, 7)

        # FK：把每個關節 waypoint 換算成 EE pose，方便驅動 IK-Abs env。
        # [VERIFY] kinematics.get_state(q) → ee_position (T,3) / ee_quaternion (T,4) wxyz。
        ee_state = self.motion_gen.kinematics.get_state(q)
        ee_pos = ee_state.ee_position
        ee_quat = ee_state.ee_quaternion

        # EE pose 回到 env-local frame（補回 base 偏移），讓 IK-Abs action 直接使用。
        ee_pos = ee_pos + torch.tensor([ox, oy, oz], device=ee_pos.device)

        return PlanResult(
            success=True,
            joint_names=self.planner_joint_names,
            joint_trajectory=q,
            ee_positions=ee_pos,
            ee_quaternions=ee_quat,
            message=f"規劃成功，{q.shape[0]} 個 waypoint",
        )
