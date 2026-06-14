# scripts/collect_demos.py
# Part 2: Demo Pipeline
#
# 用 Warp State Machine 自動收集示範資料，使用官方 RecorderManager 存成 HDF5。
#
# 使用方式：
#   # 收集 50 個成功 demo（headless + 開相機）
#   ./isaaclab.sh -p scripts/collect_demos.py \
#       --task pick_place --num_demos 50 --headless --enable_cameras
#
#   # 測試：只收 3 個
#   ./isaaclab.sh -p scripts/collect_demos.py --num_demos 3 --headless --enable_cameras
#
# 輸出（依任務）：_out/datasets/franka_<task>_demos/dataset.hdf5
#   data/
#   ├── attrs: {total, env_args}
#   ├── demo_0/
#   │   ├── attrs: {num_samples, success=True}
#   │   ├── initial_state/  (scene state after reset)
#   │   ├── states/         (T, ...) scene states per step
#   │   ├── actions         (T, 8)   arm(7) + gripper(1)
#   │   ├── obs/
#   │   │   ├── joint_pos / joint_vel / joint_torque  (T, 9)
#   │   │   ├── object_pos (T, 3) / object_quat (T, 4)
#   │   │   ├── contact_lfinger / contact_rfinger     (T, 3)
#   │   │   ├── rgb_overhead / rgb_wrist  (T, 224, 224, 3)
#   │   │   └── depth_overhead            (T, 224, 224, 1)
#   │   └── processed_actions (T, 8)
#   └── demo_1/ ...

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted demo collection for Franka pick-and-place")
parser.add_argument("--task",       type=str, default="pick_place", choices=["pick_place", "barrier"],   # push 走 RL oracle → scripts/collect_push_rl_demos.py
                    help="Which task to collect")
parser.add_argument("--num_demos",  type=int, default=50,            help="Target number of successful demos")
parser.add_argument("--output_dir", type=str, default=None,          help="HDF5 export directory (default: _out/datasets/franka_<task>_demos)")
parser.add_argument("--max_steps",  type=int, default=600,           help="Max steps per episode before timeout")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None,
                    help="隨機種子（cube init DR 可重現；不設則每次不同）")
parser.add_argument("--force", action="store_true",
                    help="輸出 dir 已有 dataset.hdf5 時仍繼續（預設：警告並中止，避免靜默混入不同設定的 demo）")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ───────────────────────────────────────────────
import torch
import gymnasium as gym


def main():
    import os
    task = args_cli.task
    num_envs = args_cli.num_envs
    output_dir = args_cli.output_dir or f"_out/datasets/franka_{task}_demos"

    # ── 17-C：輸出覆寫護欄（避免把不同 seed/DR 設定的 demo 靜默混進同一集）──
    hdf5_path = os.path.join(output_dir, "dataset.hdf5")
    if os.path.exists(hdf5_path) and not args_cli.force:
        print(f"[collect_demos] ⚠️  {hdf5_path} 已存在。"
              f"加 --force 覆寫，或換 --output_dir 寫新集。中止以免混資料。")
        return

    # ── 依任務取 preset（env+SM+target+success 單一事實來源）；env cfg 此時才 import（AppLauncher 後）──
    from envs.tasks.task_presets import get_preset, compute_success
    preset = get_preset(task)
    env_cfg = preset.make_env_cfg()

    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = args_cli.device
    # ── 17-B：可重現性（cube init DR）。不設則沿用 env 預設（每次不同）──
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        torch.manual_seed(args_cli.seed)
    # 讓 CLI 決定匯出路徑（避免覆蓋既有資料；不同任務各自輸出）
    env_cfg.recorders.dataset_export_dir_path = output_dir

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)

    # ── 初始化 ─────────────────────────────────────────────────────────────────
    env.reset()
    device = env.unwrapped.device

    # action buffer（position + quaternion，與 run_scripted_pick_place.py 相同）
    actions = torch.zeros(env.unwrapped.action_space.shape, device=device)
    actions[:, 3] = 1.0

    ee_frame = env.unwrapped.scene["ee_frame"]

    dt = env_cfg.sim.dt * env_cfg.decimation
    # SM 需真實 device（gym.make 後）+ dt；target/success 由 preset 提供（單一事實來源）
    sm     = preset.make_sm(dt, num_envs, device)
    target = preset.collect_target(num_envs, device)

    print(f"[collect_demos] 任務: {task}")
    print(f"[collect_demos] 目標: {args_cli.num_demos} 個成功 demo")
    print(f"[collect_demos] 輸出: {output_dir}")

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

            # ③ SM 計算下一步 actions（pick/push 共用 (ee, obj_pos, target) 介面）
            actions = sm.compute(
                torch.cat([tcp_pos, tcp_quat], dim=-1),
                object_pos,
                target,
            )

            # ④ env 觸發的 done（termination/truncation）→ 重置對應 env 的 SM
            if dones.any():
                sm.reset_idx(dones.nonzero(as_tuple=False).squeeze(-1))

            # ⑤ episode 結束：SM 完成 或 超時（per-env 獨立判斷）
            done_mask = sm.is_done() | (step_per_env >= args_cli.max_steps)
            if done_mask.any():
                done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)

                # ⑤a 計算每個 env 的成功旗標（依 preset 的 success_metric/threshold）
                success_all = compute_success(preset, env, sm, target)

                for env_id in done_ids:
                    env_id = env_id.item()
                    success_val = success_all[env_id]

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
                          f"state=S{sm.sm_state[env_id].item()}")

                # reset 完成的 env
                # _reset_idx：重置場景（cube 隨機化）
                # record_post_reset：補錄 initial_state（_reset_idx 不含 recorder hooks，需手動補）
                env.unwrapped._reset_idx(done_ids)
                env.unwrapped.recorder_manager.record_post_reset(done_ids)
                sm.reset_idx(done_ids)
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
    print(f"  輸出: {output_dir}")
    print(f"{'='*55}")

    env.close()

    # ── 17-A：把實際控制頻率寫進 HDF5（convert 讀它，避免 fps 寫死 30）──
    #   dt = sim.dt * decimation = 0.01 * 2 = 0.02s → fps = 50（env 改 decimation 自動跟著對）
    fps = round(1.0 / dt)
    try:
        import h5py
        with h5py.File(hdf5_path, "a") as f:
            f["data"].attrs["fps"] = int(fps)
            f["data"].attrs["control_dt"] = float(dt)
        print(f"[collect_demos] control_dt={dt:.4f}s → fps={fps}（已寫入 HDF5 data attrs）")
    except Exception as e:
        print(f"[collect_demos] ⚠️ 寫入 fps attr 失敗：{e}（convert 端會 fallback）")


if __name__ == "__main__":
    main()
    sim_app.close()
