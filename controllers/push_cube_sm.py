# controllers/push_cube_sm.py
#
# Goal 3：用「方塊1」把「方塊2」推到桌角。
#
# 與 pick_place_cube_sm.py 相同的 Warp GPU 有限狀態機架構，但：
#   - 不抓取：夾爪全程 CLOSE，閉合的指尖當作剛性推桿
#   - 不抬起方塊1：EE 沿「方塊1 → 桌角」方向在桌面高度水平推進
#
# 狀態流程：
#   REST → APPROACH_ABOVE_BEHIND → DESCEND_BEHIND → PUSH → LIFT → RETREAT → DONE
#
# compute() 只需要：EE pose、方塊1 位置、推進終點（靠近桌角）。
# 方塊2 由方塊1 撞擊推動，成功與否由外部（collect 腳本）判定。

from collections.abc import Sequence

import torch
import warp as wp

wp.init()


class GripperState:
    OPEN = wp.constant(1.0)
    CLOSE = wp.constant(-1.0)


class PushSmState:
    REST                  = wp.constant(0)
    APPROACH_ABOVE_BEHIND = wp.constant(1)   # 方塊1 後方、正上方
    DESCEND_BEHIND        = wp.constant(2)   # 下降到推進高度
    PUSH                  = wp.constant(3)    # 水平推進到桌角方向終點
    LIFT                  = wp.constant(4)    # 推完抬起
    RETREAT               = wp.constant(5)
    DONE                  = wp.constant(6)


class PushSmWaitTime:
    REST                  = wp.constant(0.2)
    APPROACH_ABOVE_BEHIND = wp.constant(0.4)
    DESCEND_BEHIND        = wp.constant(0.4)
    PUSH                  = wp.constant(0.8)   # 推進需慢且穩
    LIFT                  = wp.constant(0.3)
    RETREAT               = wp.constant(0.4)


@wp.func
def distance_below_threshold(current_pos: wp.vec3, desired_pos: wp.vec3, threshold: float) -> bool:
    return wp.length(current_pos - desired_pos) < threshold


@wp.kernel
def infer_push_state_machine(
    dt: wp.array(dtype=float),
    sm_state: wp.array(dtype=int),
    sm_wait_time: wp.array(dtype=float),
    # input (xyzw)
    ee_pose: wp.array(dtype=wp.transform),
    above_behind_pose: wp.array(dtype=wp.transform),   # 方塊1 後方正上方
    behind_pose: wp.array(dtype=wp.transform),          # 方塊1 後方、推進高度
    push_end_pose: wp.array(dtype=wp.transform),        # 推進終點（靠近桌角）
    retreat_pose: wp.array(dtype=wp.transform),
    push_ref: wp.array(dtype=wp.vec3),                  # 持續推進的參考點（state, in/out）
    # output
    des_ee_pose: wp.array(dtype=wp.transform),
    gripper_state: wp.array(dtype=float),
    # params
    position_threshold: float,
    max_push_step: float,   # 參考點每步前進上限（= push_speed * dt）→ 限速
    max_lead: float,        # 參考點可超前實際 EE 的最大距離 → 限力（避免暴衝）
):
    tid = wp.tid()
    state = sm_state[tid]

    # 夾爪全程閉合 → 剛性推桿
    gripper_state[tid] = GripperState.CLOSE

    if state == PushSmState.REST:
        des_ee_pose[tid] = ee_pose[tid]
        if sm_wait_time[tid] >= PushSmWaitTime.REST:
            sm_state[tid] = PushSmState.APPROACH_ABOVE_BEHIND
            sm_wait_time[tid] = 0.0

    elif state == PushSmState.APPROACH_ABOVE_BEHIND:
        des_ee_pose[tid] = above_behind_pose[tid]
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PushSmWaitTime.APPROACH_ABOVE_BEHIND:
                sm_state[tid] = PushSmState.DESCEND_BEHIND
                sm_wait_time[tid] = 0.0

    elif state == PushSmState.DESCEND_BEHIND:
        des_ee_pose[tid] = behind_pose[tid]
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PushSmWaitTime.DESCEND_BEHIND:
                sm_state[tid] = PushSmState.PUSH
                sm_wait_time[tid] = 0.0
                # 進入 PUSH：把參考點初始化在起推點（方塊1 後方、推進高度）
                push_ref[tid] = wp.transform_get_translation(behind_pose[tid])

    elif state == PushSmState.PUSH:
        # 「lead-limited reference governor」：
        #   1) 參考點 ref 以自己的時鐘往桌角前進（每步 ≤ max_push_step）→ 限速。
        #   2) ref 可以超前實際 EE，但超前量夾在 max_lead 內 → 持續且有界的推力，
        #      被方塊擋住時 ref 會領先 EE，產生穩定 position error 把方塊推走。
        #   z 由 ref 維持在推進高度（不跟著實際 EE 漂移）→ 不會浮起來。
        ee_t = wp.transform_get_translation(ee_pose[tid])
        goal = wp.transform_get_translation(push_end_pose[tid])
        ref  = push_ref[tid]

        # (1) ref 往桌角前進，限速
        to_goal = goal - ref
        dg = wp.length(to_goal)
        if dg > max_push_step:
            ref = ref + to_goal * (max_push_step / dg)
        else:
            ref = goal

        # (2) 限制 ref 超前實際 EE 的距離（限力）
        lead = ref - ee_t
        ll = wp.length(lead)
        if ll > max_lead:
            ref = ee_t + lead * (max_lead / ll)

        push_ref[tid] = ref
        des_ee_pose[tid] = wp.transform(ref, wp.transform_get_rotation(push_end_pose[tid]))

        # 轉換條件：實際 EE 抵達桌角
        if distance_below_threshold(ee_t, goal, position_threshold):
            if sm_wait_time[tid] >= PushSmWaitTime.PUSH:
                sm_state[tid] = PushSmState.LIFT
                sm_wait_time[tid] = 0.0

    elif state == PushSmState.LIFT:
        # 在推進終點正上方抬起，避免拖回方塊
        des_ee_pose[tid] = wp.transform(
            wp.transform_get_translation(push_end_pose[tid]) + wp.vec3(0.0, 0.0, 0.15),
            wp.transform_get_rotation(push_end_pose[tid]),
        )
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PushSmWaitTime.LIFT:
                sm_state[tid] = PushSmState.RETREAT
                sm_wait_time[tid] = 0.0

    elif state == PushSmState.RETREAT:
        des_ee_pose[tid] = retreat_pose[tid]
        if distance_below_threshold(
            wp.transform_get_translation(ee_pose[tid]),
            wp.transform_get_translation(des_ee_pose[tid]),
            position_threshold,
        ):
            if sm_wait_time[tid] >= PushSmWaitTime.RETREAT:
                sm_state[tid] = PushSmState.DONE

    elif state == PushSmState.DONE:
        des_ee_pose[tid] = retreat_pose[tid]

    sm_wait_time[tid] = sm_wait_time[tid] + dt[tid]


class PushSm:
    """把方塊1 推向桌角（撞擊方塊2）的狀態機。

    用法與 PickAndPlaceSm 對齊：每步呼叫 compute()，回傳 (N, 8) 動作。
    """

    def __init__(
        self,
        dt: float,
        num_envs: int,
        device: torch.device | str = "cpu",
        position_threshold: float = 0.015,
        back_dist: float = 0.07,        # EE 起點在方塊1 後方多遠（沿推進反向）
        approach_height: float = 0.15,  # 後方點正上方高度（env-local）
        push_height: float = 0.04,      # 推進時 TCP 高度（讓閉合指尖貼桌面推方塊側面）
        push_speed: float = 0.06,       # 推進線速度上限 (m/s)；限速
        max_lead: float = 0.02,         # 參考點超前 EE 的最大距離 (m)；限力（越大推力越強）
    ):
        self.dt = float(dt)
        self.num_envs = num_envs
        self.device = device
        self.position_threshold = position_threshold
        self.back_dist = back_dist
        self.approach_height = approach_height
        self.push_height = push_height
        # 速度限制：每控制步最多前進 push_speed * dt（reference governor）
        self.max_push_step = float(push_speed) * self.dt
        self.max_lead = float(max_lead)

        self.sm_dt = torch.full((num_envs,), self.dt, device=device)
        self.sm_state = torch.full((num_envs,), 0, dtype=torch.int32, device=device)
        self.sm_wait_time = torch.zeros((num_envs,), device=device)

        self.des_ee_pose = torch.zeros((num_envs, 7), device=device)
        self.des_gripper_state = torch.full((num_envs,), -1.0, device=device)

        # EE 固定朝向：垂直向下（wxyz: [0,1,0,0]）
        self.desired_orientation = torch.zeros((num_envs, 4), device=device)
        self.desired_orientation[:, 1] = 1.0

        # 各狀態目標（wxyz, 內部轉 xyzw）
        self.above_behind = torch.zeros((num_envs, 7), device=device)
        self.behind       = torch.zeros((num_envs, 7), device=device)
        self.push_end     = torch.zeros((num_envs, 7), device=device)
        self.push_ref     = torch.zeros((num_envs, 3), device=device)   # 推進參考點 state
        self.retreat_pose = torch.zeros((num_envs, 7), device=device)
        self.retreat_pose[:, 0] = 0.5   # tx
        self.retreat_pose[:, 2] = 0.4   # tz
        self.retreat_pose[:, 3] = 1.0   # qx（xyzw 向下）

        # warp views
        self.sm_dt_wp = wp.from_torch(self.sm_dt, wp.float32)
        self.sm_state_wp = wp.from_torch(self.sm_state, wp.int32)
        self.sm_wait_time_wp = wp.from_torch(self.sm_wait_time, wp.float32)
        self.des_ee_pose_wp = wp.from_torch(self.des_ee_pose, wp.transform)
        self.des_gripper_state_wp = wp.from_torch(self.des_gripper_state, wp.float32)
        self.above_behind_wp = wp.from_torch(self.above_behind, wp.transform)
        self.behind_wp       = wp.from_torch(self.behind, wp.transform)
        self.push_end_wp     = wp.from_torch(self.push_end, wp.transform)
        self.push_ref_wp     = wp.from_torch(self.push_ref, wp.vec3)
        self.retreat_pose_wp = wp.from_torch(self.retreat_pose, wp.transform)

    def reset_idx(self, env_ids: Sequence[int] = None):
        if env_ids is None:
            env_ids = slice(None)
        self.sm_state[env_ids] = 0
        self.sm_wait_time[env_ids] = 0.0

    def is_done(self) -> torch.Tensor:
        return self.sm_state == 6   # PushSmState.DONE

    def compute(self, ee_pose: torch.Tensor, box1_pos: torch.Tensor, push_target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ee_pose:     (N, 7) EE pose（pos + wxyz）
            box1_pos:    (N, 3) 方塊1 位置（env-local）
            push_target: (N, 3) 推進終點（靠近桌角；env-local）
        """
        # 推進方向（僅 xy 平面，z 設 0）
        d = push_target - box1_pos
        d[:, 2] = 0.0
        d = d / (torch.norm(d, dim=-1, keepdim=True) + 1e-6)

        # 後方點：方塊1 沿 -d 退 back_dist，TCP 高度 push_height
        behind_xyz = box1_pos.clone()
        behind_xyz[:, :2] = box1_pos[:, :2] - self.back_dist * d[:, :2]
        behind_xyz[:, 2] = self.push_height

        above_xyz = behind_xyz.clone()
        above_xyz[:, 2] = self.approach_height

        push_xyz = push_target.clone()
        push_xyz[:, 2] = self.push_height

        # 組成 7D（wxyz）後轉 xyzw 寫入 warp view
        def _to_xyzw(pos):
            full = torch.cat([pos, self.desired_orientation], dim=-1)  # wxyz
            return full[:, [0, 1, 2, 4, 5, 6, 3]]

        self.above_behind[:] = _to_xyzw(above_xyz)
        self.behind[:]       = _to_xyzw(behind_xyz)
        self.push_end[:]     = _to_xyzw(push_xyz)

        ee_xyzw = ee_pose[:, [0, 1, 2, 4, 5, 6, 3]]
        ee_pose_wp = wp.from_torch(ee_xyzw.contiguous(), wp.transform)

        wp.launch(
            kernel=infer_push_state_machine,
            dim=self.num_envs,
            inputs=[
                self.sm_dt_wp,
                self.sm_state_wp,
                self.sm_wait_time_wp,
                ee_pose_wp,
                self.above_behind_wp,
                self.behind_wp,
                self.push_end_wp,
                self.retreat_pose_wp,
                self.push_ref_wp,
                self.des_ee_pose_wp,
                self.des_gripper_state_wp,
                self.position_threshold,
                self.max_push_step,
                self.max_lead,
            ],
            device=self.device,
        )

        # xyzw → wxyz
        des_ee_pose = self.des_ee_pose[:, [0, 1, 2, 6, 3, 4, 5]]
        return torch.cat([des_ee_pose, self.des_gripper_state.unsqueeze(-1)], dim=-1)
