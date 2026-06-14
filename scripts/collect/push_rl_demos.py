# scripts/collect_push_rl_demos.py
# Phase 3.3：用訓好的 RL push policy 當 oracle 收集 demo（HDF5）。
#
# 與 scripts/collect_demos.py 相同的 record/export 流程，差別只在：
#   - 用 FrankaPushRLCollectEnvCfg（相機+recorder + PlanarPushAction + PushObs）
#   - oracle 不是 SM，而是匯出的 jit policy（obs33 → action3）
#   - action recorder 已換成 8 維 IK-Abs（與 pick/barrier 同格式）
#
# 用法（repo root）：
#   # 先確認已 export（scripts/export_push_policy.py 產生 policy.pt）
#   ./isaaclab.sh -p scripts/collect_push_rl_demos.py --num_demos 50 --num_envs 4 --headless --enable_cameras
#   # smoke：只收 3 個
#   ./isaaclab.sh -p scripts/collect_push_rl_demos.py --num_demos 3 --num_envs 4 --headless --enable_cameras
#
# 輸出：_out/datasets/franka_push_rl_demos/dataset.hdf5（格式與 pick/barrier 一致）

import argparse
import glob
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect push demos with trained RL oracle")
parser.add_argument("--num_demos", type=int, default=50)
parser.add_argument("--policy", type=str, default=None, help="policy.pt 路徑；未指定抓最新")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--max_steps", type=int, default=300)
parser.add_argument("--output_dir", type=str, default="_out/datasets/franka_push_rl_demos")
parser.add_argument("--success_threshold", type=float, default=0.02)
parser.add_argument("--min_ee_box2", type=float, default=0.05,
                    help="整段 episode 中 EE 與 box2 的最小距離須 > 此值才算成功"
                         "（防『手臂直接碰 box2』的污染 demo）")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import torch
import gymnasium as gym

from envs.tasks.push.rl.collect_env import FrankaPushRLCollectEnvCfg
import envs.tasks.push.rl.mdp as pmdp


def _latest_policy() -> str:
    pts = glob.glob("_out/rl/franka_push/*/policy.pt")
    if not pts:
        raise FileNotFoundError("找不到 policy.pt，先跑 scripts/export_push_policy.py。")
    return max(pts, key=os.path.getmtime)


def main():
    num_envs = args_cli.num_envs

    env_cfg = FrankaPushRLCollectEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.recorders.dataset_export_dir_path = args_cli.output_dir

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)
    env.reset()
    device = env.unwrapped.device
    obs_manager = env.unwrapped.observation_manager

    policy_path = args_cli.policy or _latest_policy()
    print(f"[collect-rl] policy: {policy_path}")
    policy = torch.jit.load(policy_path, map_location=device).eval()

    print(f"[collect-rl] 目標 {args_cli.num_demos} 個成功 demo → {args_cli.output_dir}")

    n_success, n_episodes, n_arm_hit = 0, 0, 0
    step_per_env = torch.zeros(num_envs, dtype=torch.int32, device=device)
    # 整段 episode 中 EE 與 box2 的最小距離（防『手臂直接碰 box2』污染）
    ee_box2_min = torch.full((num_envs,), float("inf"), device=device)

    while n_success < args_cli.num_demos and sim_app.is_running():
        with torch.inference_mode():
            # ① 取當前 obs（fresh，含上一步手動 reset 後的新狀態）→ policy → 3 維動作
            obs = obs_manager.compute_group("policy")
            actions = policy(obs)

            # ② step（env 不會在 success 時 auto-reset：無 success termination、time_out 遠未到）
            env.step(actions)
            step_per_env += 1

            # ③ 追蹤 EE↔box2 全程最小距離
            d_ee_box2 = torch.norm(
                pmdp.ee_position(env.unwrapped)[:, :2] - pmdp.box2_position(env.unwrapped)[:, :2],
                dim=-1,
            )
            ee_box2_min = torch.minimum(ee_box2_min, d_ee_box2)

            # ④ 成功判定 = 鏈式到角(box2 到角 ∧ box1 貼 box2) **且** 手臂全程沒碰 box2
            reached = pmdp.box2_reached_corner(
                env.unwrapped, threshold=args_cli.success_threshold, box1_gap=0.12
            )
            clean = ee_box2_min > args_cli.min_ee_box2
            success_all = reached & clean
            # episode 結束 = 到角（不管乾不乾淨，提早結束省步）或超時
            done_mask = reached | (step_per_env >= args_cli.max_steps)

            if done_mask.any():
                done_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
                for env_id in done_ids:
                    env_id = env_id.item()
                    succ = success_all[env_id]
                    contaminated = bool(reached[env_id] and not clean[env_id])
                    # set → export → reset（順序同 collect_demos.py；非成功者 EXPORT_SUCCEEDED_ONLY 不會存）
                    env.unwrapped.recorder_manager.set_success_to_episodes(
                        env_ids=[env_id], success_values=succ.float().view(1, 1)
                    )
                    env.unwrapped.recorder_manager.export_episodes(env_ids=[env_id])
                    n_episodes += 1
                    if succ:
                        n_success += 1
                    if contaminated:
                        n_arm_hit += 1
                    tag = "✅" if succ else ("🚫arm-hit-box2" if contaminated else "❌")
                    print(f"  Episode {n_episodes:4d}: {tag}  env={env_id} "
                          f"steps={step_per_env[env_id].item():3d} "
                          f"EE→box2_min={ee_box2_min[env_id].item():.3f} "
                          f"success={n_success}/{args_cli.num_demos}")

                env.unwrapped._reset_idx(done_ids)
                env.unwrapped.recorder_manager.record_post_reset(done_ids)
                step_per_env[done_ids] = 0
                ee_box2_min[done_ids] = float("inf")

    total = env.unwrapped.recorder_manager.exported_successful_episode_count
    print(f"\n{'='*55}\n[collect-rl] 完成！成功 demo={total}  總 episodes={n_episodes}  "
          f"成功率={total / max(n_episodes,1):.1%}\n"
          f"被『手臂碰 box2』閘門擋掉={n_arm_hit}（門檻 EE→box2 > {args_cli.min_ee_box2}m）\n"
          f"輸出={args_cli.output_dir}\n{'='*55}")
    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
