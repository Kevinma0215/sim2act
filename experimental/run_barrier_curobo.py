# experimental/run_barrier_curobo.py
#
# Goal 4 + collision-aware 路徑規劃：hybrid「FSM + cuRobo」越障 rollout（單環境 demo）。
#
# 設計（把 FSM 的 move 階段換成規劃出的無碰撞軌跡）：
#   PHASE 1  FSM_PICK    : 用 PickAndPlaceSm 做 pick→grasp→lift（垂直動作，遠離牆，安全）
#   PHASE 2  PLAN        : 把 barrier/桌面註冊成 collision world，規劃「目前姿態 → 放置點上方」
#                          的無碰撞 transfer 軌跡（cuRobo 決定越牆高度）
#   PHASE 3  TRANSFER    : 逐點把規劃出的 EE pose 餵給 IK-Abs action 執行（夾爪保持閉合）
#   PHASE 4  FSM_PLACE   : 把 FSM 接回 PLACE 狀態，做 place→lift→retreat（垂直動作，安全）
#
# ⚠ scaffold：需在裝有 cuRobo 的機器上驗證（座標框架、關節順序、API 版本，見 [VERIFY]）。
#
# 用法（建議先開窗觀察）：
#   ./isaaclab.sh -p experimental/run_barrier_curobo.py
#   ./isaaclab.sh -p experimental/run_barrier_curobo.py --headless --enable_cameras

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hybrid FSM + cuRobo barrier crossing (single env)")
parser.add_argument("--max_steps", type=int, default=1200, help="安全上限步數")
parser.add_argument("--transfer_height", type=float, default=0.40,
                    help="transfer 目標：放置點上方高度 (m, env-local)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ───────────────────────────────────────────────
import torch
import gymnasium as gym

from envs.tasks.barrier.collect_env import (
    FrankaBarrierEnvCfg,
    BARRIER_PLACE_TARGET,
    barrier_collision_cuboids,
)
from controllers.pick_place_cube_sm import PickAndPlaceSm

# PickSmState 對照：LIFT_OBJECT=4, MOVE_TO_PLACE=5, PLACE=6, DONE=9
ST_MOVE_TO_PLACE = 5
ST_PLACE = 6
GRIPPER_CLOSE = -1.0
DOWN_QUAT_WXYZ = (0.0, 1.0, 0.0, 0.0)   # EE 朝下


def main():
    num_envs = 1
    env_cfg = FrankaBarrierEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = args_cli.device

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)
    env.reset()
    device = env.unwrapped.device

    actions = torch.zeros(env.unwrapped.action_space.shape, device=device)
    actions[:, 3] = 1.0   # quaternion w
    ee_frame = env.unwrapped.scene["ee_frame"]
    robot = env.unwrapped.scene["robot"]

    dt = env_cfg.sim.dt * env_cfg.decimation
    # FSM 只負責把方塊垂直抓起一點點（遠離牆，安全）；越牆交給 planner。
    sm = PickAndPlaceSm(dt, num_envs, device, position_threshold=0.01, lift_height=0.28)
    place_target = torch.tensor(BARRIER_PLACE_TARGET, device=device).repeat(num_envs, 1)

    # ── 建立 cuRobo planner（barrier + 桌面為 collision world）──────────────────
    # [VERIFY] base_frame_offset：本場景機械臂 root 生成在 env 原點，預設 (0,0,0)。
    #          若 base 有掛載高度，量出 robot.data.root_pos_w - env_origins 後填入。
    try:
        from experimental.curobo_planner import BarrierMotionPlanner
        planner = BarrierMotionPlanner(
            obstacles=barrier_collision_cuboids(include_table=True),
            device=str(device),
            interpolation_dt=dt,
        )
    except RuntimeError as exc:
        print(f"[run_barrier_curobo] 無法建立 cuRobo planner：\n{exc}")
        env.close()
        return

    phase = "FSM_PICK"
    transfer_waypoints = None   # (T, 7): pos(3)+quat_wxyz(4)
    transfer_idx = 0

    print("[run_barrier_curobo] 開始 hybrid 越障 rollout")

    step = 0
    while sim_app.is_running() and step < args_cli.max_steps:
        with torch.inference_mode():
            obs, reward, terminated, truncated, info = env.step(actions)
            step += 1

            tcp_pos = ee_frame.data.target_pos_w[..., 0, :] - env.unwrapped.scene.env_origins
            tcp_quat = ee_frame.data.target_quat_w[..., 0, :]
            object_pos = env.unwrapped.scene["object"].data.root_pos_w - env.unwrapped.scene.env_origins

            # ── PHASE 1：FSM 做 pick + lift，直到準備橫越（進入 MOVE_TO_PLACE）─────
            if phase == "FSM_PICK":
                actions = sm.compute(
                    torch.cat([tcp_pos, tcp_quat], dim=-1), object_pos, place_target
                )
                if sm.sm_state[0].item() >= ST_MOVE_TO_PLACE:
                    phase = "PLAN"

            # ── PHASE 2：規劃無碰撞 transfer（目前姿態 → 放置點上方）──────────────
            if phase == "PLAN":
                goal_pos = (
                    float(place_target[0, 0]),
                    float(place_target[0, 1]),
                    args_cli.transfer_height,
                )
                res = planner.plan(
                    isaac_joint_pos=robot.data.joint_pos[0],
                    isaac_joint_names=robot.data.joint_names,
                    goal_ee_pos=goal_pos,
                    goal_ee_quat_wxyz=DOWN_QUAT_WXYZ,
                )
                if not res.success:
                    print(f"[run_barrier_curobo] {res.message} → 中止")
                    break
                # 組成 (T,7) waypoint：cuRobo FK 換算出的 EE pose（env-local）。
                transfer_waypoints = torch.cat([res.ee_positions, res.ee_quaternions], dim=-1)
                transfer_idx = 0
                phase = "TRANSFER"
                print(f"[run_barrier_curobo] 規劃成功，{transfer_waypoints.shape[0]} 個 waypoint，開始執行")

            # ── PHASE 3：逐點追蹤規劃軌跡（夾爪閉合，維持抓取）────────────────────
            if phase == "TRANSFER":
                wp = transfer_waypoints[min(transfer_idx, transfer_waypoints.shape[0] - 1)]
                actions[0, 0:7] = wp
                actions[0, 7] = GRIPPER_CLOSE
                transfer_idx += 1
                if transfer_idx >= transfer_waypoints.shape[0]:
                    # 交回 FSM：直接跳到 PLACE 狀態，做垂直下放 + 開夾爪 + 退回。
                    sm.sm_state[:] = ST_PLACE
                    sm.sm_wait_time[:] = 0.0
                    phase = "FSM_PLACE"
                    print("[run_barrier_curobo] transfer 完成，交回 FSM 做 place")

            # ── PHASE 4：FSM 完成 place → lift → retreat ─────────────────────────
            if phase == "FSM_PLACE":
                actions = sm.compute(
                    torch.cat([tcp_pos, tcp_quat], dim=-1), object_pos, place_target
                )
                if sm.is_done()[0].item():
                    dist = torch.norm(object_pos[0] - place_target[0]).item()
                    ok = dist < 0.12
                    print(f"[run_barrier_curobo] 完成！方塊距目標 {dist:.3f} m → "
                          f"{'✅ 成功越障' if ok else '❌ 未到位'}")
                    break

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
