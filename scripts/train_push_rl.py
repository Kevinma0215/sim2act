# scripts/train_push_rl.py
#
# Phase 1.3 / 2：用 rsl_rl PPO 訓練 push RL oracle（FrankaPushRLEnvCfg）。
# 自包含：自己註冊 gym id + 跑 OnPolicyRunner，不依賴 Library 內的 train.py。
#
# 用法（repo root）：
#   # 正式訓練（headless，多 env）
#   ./isaaclab.sh -p scripts/train_push_rl.py --headless --num_envs 4096
#   # 快速 sanity（少 env、少 iter，看 reward 有沒有往上）
#   ./isaaclab.sh -p scripts/train_push_rl.py --headless --num_envs 256 --max_iterations 50
#   # 看畫面（少 env）
#   ./isaaclab.sh -p scripts/train_push_rl.py --num_envs 16 --max_iterations 100
#
# tensorboard：  tensorboard --logdir logs/rsl_rl/franka_push
# 產出 checkpoint：logs/rsl_rl/franka_push/<timestamp>/model_*.pt

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train push RL oracle (PPO)")
parser.add_argument("--task", type=str, default="Isaac-Push-Franka-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=None, help="覆蓋 PPO cfg 的 max_iterations")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ───────────────────────────────────────────────
import os
import importlib.metadata as metadata
from datetime import datetime

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

from envs.tasks.push.rl.ppo_cfg import PushPPORunnerCfg


def main():
    # ── 註冊自訂 gym env（指向我們的 env cfg）────────────────────────────────────
    gym.register(
        id=args_cli.task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": "envs.tasks.push.rl.train_env:FrankaPushRLEnvCfg"},
        disable_env_checker=True,
    )

    # ── 建 env cfg + agent cfg ──────────────────────────────────────────────────
    from envs.tasks.push.rl.train_env import FrankaPushRLEnvCfg

    env_cfg = FrankaPushRLEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    agent_cfg = PushPPORunnerCfg()
    agent_cfg.device = args_cli.device
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    # 將舊扁平 policy cfg 轉成新版 rsl_rl 需要的 nested actor/critic 格式
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    # ── log dir ─────────────────────────────────────────────────────────────────
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, stamp)
    os.makedirs(log_dir, exist_ok=True)
    print(f"[train] log_dir = {log_dir}")
    print(f"[train] num_envs = {args_cli.num_envs}  max_iterations = {agent_cfg.max_iterations}")

    # ── 建 env + wrap + runner ──────────────────────────────────────────────────
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
