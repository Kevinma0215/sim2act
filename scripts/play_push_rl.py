# scripts/play_push_rl.py
#
# Phase 3 前置：載入訓好的 push RL policy，開畫面跑，肉眼確認推動作是否乾淨
# （99.5% success 也可能藏物理 exploit / 抖動 → 蒸餾成 demo 前先驗）。
#
# 用法（repo root）：
#   # 看畫面（預設抓最新 checkpoint）
#   ./isaaclab.sh -p scripts/play_push_rl.py --num_envs 16
#   # 指定 checkpoint
#   ./isaaclab.sh -p scripts/play_push_rl.py --num_envs 16 --checkpoint logs/rsl_rl/franka_push/XXX/model_400.pt
#   # 量成功率（headless 多 env）
#   ./isaaclab.sh -p scripts/play_push_rl.py --headless --num_envs 256

import argparse
import glob
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play / eval trained push RL policy")
parser.add_argument("--task", type=str, default="Isaac-Push-Franka-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--checkpoint", type=str, default=None, help="未指定則抓 logs/rsl_rl/franka_push 最新")
parser.add_argument("--steps", type=int, default=1000)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import importlib.metadata as metadata
import torch
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

from envs.tasks.push.rl.ppo_cfg import PushPPORunnerCfg
import envs.tasks.push.rl.mdp as pmdp


def _latest_checkpoint() -> str:
    cks = glob.glob("logs/rsl_rl/franka_push/*/model_*.pt")
    if not cks:
        raise FileNotFoundError("找不到 checkpoint，先訓練。")
    return max(cks, key=os.path.getmtime)


def main():
    gym.register(
        id=args_cli.task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": "envs.tasks.push.rl.train_env:FrankaPushRLEnvCfg_PLAY"},
        disable_env_checker=True,
    )

    from envs.tasks.push.rl.train_env import FrankaPushRLEnvCfg_PLAY

    env_cfg = FrankaPushRLEnvCfg_PLAY()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    agent_cfg = PushPPORunnerCfg()
    agent_cfg.device = args_cli.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    ckpt = args_cli.checkpoint or _latest_checkpoint()
    print(f"[play] 載入 checkpoint: {ckpt}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs, _ = env.reset()
    n_success, n_done = 0, 0
    for _ in range(args_cli.steps):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, extras = env.step(actions)
        # 統計成功：讀 termination_manager 的 success 旗標（step 內 compute 當下記錄，
        # 不受 auto-reset 影響）。避免在 reset 後讀 box2 位置而誤判為 0。
        if dones.any():
            succ = env.unwrapped.termination_manager.get_term("success")
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            n_done += len(done_ids)
            n_success += int(succ[done_ids].sum().item())

    if n_done > 0:
        print(f"[play] 完成 episodes={n_done}  成功={n_success}  成功率={n_success / n_done:.1%}")
    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
