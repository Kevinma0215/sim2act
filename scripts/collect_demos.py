# scripts/collect_demos.py
# Part 2: Demo Pipeline（2026-06-10）
#
# 用 Warp State Machine 自動收集示範資料，使用官方 RecorderManager 存成 HDF5。
#
# 使用方式：
#   # 收集 50 個成功 demo（headless + 開相機）
#   ./isaaclab.sh -p scripts/collect_demos.py \
#       --num_demos 50 --headless --enable_cameras \
#       --output_dir ./datasets
#
#   # 測試：只收 3 個
#   ./isaaclab.sh -p scripts/collect_demos.py --num_demos 3 --headless --enable_cameras
#
# 輸出：
#   datasets/franka_pick_demos.hdf5
#   ├── data/
#   │   ├── attrs: {total, env_args}
#   │   ├── demo_0/
#   │   │   ├── attrs: {num_samples, success=True}
#   │   │   ├── initial_state/  (scene state after reset)
#   │   │   ├── states/         (T, ...) scene states per step
#   │   │   ├── actions         (T, 8)   arm(7) + gripper(1)
#   │   │   ├── obs/
#   │   │   │   ├── joint_pos   (T, 9)
#   │   │   │   ├── joint_vel   (T, 9)
#   │   │   │   ├── object_pos  (T, 3)
#   │   │   │   ├── object_quat (T, 4)
#   │   │   │   ├── rgb_overhead (T, 224, 224, 3)
#   │   │   │   └── rgb_wrist   (T, 224, 224, 3)
#   │   │   └── processed_actions (T, 8)
#   │   └── demo_1/ ...

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted demo collection for Franka pick-and-place")
parser.add_argument("--num_demos",  type=int, default=50,            help="Target number of successful demos")
parser.add_argument("--output_dir", type=str, default="../datasets",  help="HDF5 output directory")
parser.add_argument("--max_steps",  type=int, default=600,           help="Max steps per episode before timeout")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ───────────────────────────────────────────────
import torch
import gymnasium as gym
from controllers.pick_place_cube_sm import PickAndPlaceSm
from envs.franka_pick_vla_env import FrankaPickVLAEnvCfg


def main():
    # ── 建立環境 ──────────────────────────────────────────────────────────────
    env_cfg = FrankaPickVLAEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    env = gym.make(
        "Isaac-Lift-Cube-Franka-IK-Abs-v0",
        cfg=env_cfg
    )

    # ── 初始化 ─────────────────────────────────────────────────────────────────
    env.reset()

    # action buffer（position + quaternion，與 run_scripted_pick_place.py 相同）
    actions = torch.zeros(env.unwrapped.action_space.shape, device=env.unwrapped.device)
    actions[:, 3] = 1.0

    ee_frame = env.unwrapped.scene["ee_frame"]

    place_pos = torch.zeros((env.unwrapped.num_envs, 3), device=env.unwrapped.device)
    place_pos[:, 0] = 0.5    # 桌前方 0.5 m
    place_pos[:, 1] = 0.2    # 右側 0.2 m
    place_pos[:, 2] = 0.02   # 桌面高度

    pick_sm = PickAndPlaceSm(
        env_cfg.sim.dt * env_cfg.decimation,
        env.unwrapped.num_envs,
        env.unwrapped.device,
        position_threshold=0.01,
    )

    print(f"[collect_demos] 目標: {args_cli.num_demos} 個成功 demo")
    print(f"[collect_demos] 輸出: {args_cli.output_dir}")

    # ── 收集迴圈（結構對齊 run_scripted_pick_place.py）────────────────────────
    n_success  = 0    # 成功 demo 計數
    n_episodes = 0    # 總 episode 計數
    # 每個 env 獨立計步（多 env 各自在不同時間點結束 episode）
    step_per_env = torch.zeros(env.unwrapped.num_envs, dtype=torch.int32, device=env.unwrapped.device)

    while n_success < args_cli.num_demos and sim_app.is_running():
        with torch.inference_mode():
            # ① step env
            obs, reward, terminated, truncated, info = env.step(actions)
            dones = terminated | truncated
            step_per_env += 1

            # ② 讀 sensor（step 後，env-local frame）——與 run_scripted_pick_place.py 相同
            tcp_pos    = ee_frame.data.target_pos_w[..., 0, :] - env.unwrapped.scene.env_origins
            tcp_quat   = ee_frame.data.target_quat_w[..., 0, :]
            object_pos = env.unwrapped.scene["object"].data.root_pos_w - env.unwrapped.scene.env_origins

            # ③ SM 計算下一步 actions
            actions = pick_sm.compute(
                torch.cat([tcp_pos, tcp_quat], dim=-1),
                object_pos,
                place_pos,
            )

            # ④ env 觸發的 done（termination/truncation）→ 重置對應 env 的 SM
            if dones.any():
                pick_sm.reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))

            # ⑤ episode 結束：SM 完成 或 超時（per-env 獨立判斷）
            done_mask = pick_sm.is_done() | (step_per_env >= args_cli.max_steps)
            if done_mask.any():
                done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)

                for env_id in done_ids:
                    env_id = env_id.item()
                    success_val = pick_sm.is_done()[env_id]

                    # set → export → reset（順序不能錯，見 03-demo-pipeline.md）
                    env.unwrapped.recorder_manager.set_success_to_episodes(
                        env_ids=[env_id],
                        success_values=success_val.float().view(1, 1),
                    )
                    env.unwrapped.recorder_manager.export_episodes(env_ids=[env_id])

                    n_episodes += 1
                    if success_val:
                        n_success += 1

                    status = "✅" if success_val else "❌"
                    print(f"  Episode {n_episodes:4d}: {status}  "
                          f"env={env_id}  "
                          f"steps={step_per_env[env_id].item():3d}  "
                          f"success={n_success}/{args_cli.num_demos}  "
                          f"state=S{pick_sm.sm_state[env_id].item()}")

                # reset 完成的 env
                # _reset_idx：重置場景（cube 隨機化）
                # record_post_reset：補錄 initial_state（_reset_idx 不含 recorder hooks，需手動補）
                env.unwrapped._reset_idx(done_ids)
                env.unwrapped.recorder_manager.record_post_reset(done_ids)
                pick_sm.reset_idx(done_ids)
                step_per_env[done_ids] = 0
                actions[done_ids, :] = 0.0
                actions[done_ids, 3] = 1.0   # quaternion w=1

    # ── 完成 ──────────────────────────────────────────────────────────────────
    total_recorded = env.unwrapped.recorder_manager.exported_successful_episode_count
    print(f"\n{'='*55}")
    print(f"[collect_demos] 完成！")
    print(f"  成功 demo: {total_recorded}")
    print(f"  總 episodes: {n_episodes}")
    print(f"  成功率: {total_recorded / max(n_episodes, 1):.1%}")
    print(f"  輸出: {args_cli.output_dir}")
    print(f"{'='*55}")

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
