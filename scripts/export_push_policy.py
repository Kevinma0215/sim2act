# scripts/export_push_policy.py
#
# Phase 3.1：把訓好的 push RL policy 匯出成獨立 TorchScript（policy.pt），
# 讓收集端（collect_push_rl_demos.py）用 torch.jit.load 乾淨載入，不依賴 rsl_rl runner、
# 也不受「收集 env 帶相機」影響。policy: obs(33) → action(3)=(x,y,yaw)。
#
# 用法（repo root）：
#   # 匯出最新 checkpoint（policy.pt 會存到該 checkpoint 同資料夾）
#   ./isaaclab.sh -p scripts/export_push_policy.py --headless
#   # 指定 checkpoint
#   ./isaaclab.sh -p scripts/export_push_policy.py --headless --checkpoint logs/rsl_rl/franka_push/XXX/model_700.pt

import argparse
import glob
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Export push RL policy to TorchScript")
parser.add_argument("--task", type=str, default="Isaac-Push-Franka-v0")
parser.add_argument("--checkpoint", type=str, default=None, help="未指定則抓最新")
parser.add_argument("--num_envs", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

import importlib.metadata as metadata
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

from envs.tasks.push.rl.ppo_cfg import PushPPORunnerCfg


def _latest_checkpoint() -> str:
    cks = glob.glob("logs/rsl_rl/franka_push/*/model_*.pt")
    if not cks:
        raise FileNotFoundError("找不到 checkpoint，先訓練。")
    return max(cks, key=os.path.getmtime)


def main():
    gym.register(
        id=args_cli.task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": "envs.tasks.push.rl.train_env:FrankaPushRLEnvCfg"},
        disable_env_checker=True,
    )

    from envs.tasks.push.rl.train_env import FrankaPushRLEnvCfg

    env_cfg = FrankaPushRLEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device

    agent_cfg = PushPPORunnerCfg()
    agent_cfg.device = args_cli.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    ckpt = args_cli.checkpoint or _latest_checkpoint()
    out_dir = os.path.dirname(ckpt)
    print(f"[export] checkpoint: {ckpt}")

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt)

    runner.export_policy_to_jit(path=out_dir, filename="policy.pt")
    print(f"[export] 已匯出 TorchScript → {os.path.join(out_dir, 'policy.pt')}")

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
