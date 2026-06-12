# scripts/eval_policy.py
# VLA Policy Evaluation Entry Point for IsaacLab Franka Pick-and-Place
#
# Usage:
#   # Phase 1: Verify pipeline with dummy random policy
#   ./isaaclab.sh -p scripts/eval_policy.py \
#       --policy dummy \
#       --num_rollouts 20 \
#       --headless --enable_cameras
#
#   # Phase 2: Evaluate fine-tuned OpenVLA
#   ./isaaclab.sh -p scripts/eval_policy.py \
#       --policy openvla \
#       --model_path /path/to/finetuned-openvla \
#       --unnorm_key franka_pick \
#       --num_rollouts 50 --num_envs 4 \
#       --headless --enable_cameras
#
# Expected output (results/eval_YYYY-MM-DD_HH-MM-SS.json):
#   { "policy": "OpenVLAWrapper", "success_rate": 0.xx, "avg_steps": ... }

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="VLA Policy Evaluation — FrankaPickVLA")

# ── Policy selection ────────────────────────────────────────────────────────────
parser.add_argument(
    "--policy",
    type=str,
    default="dummy",
    choices=["dummy", "openvla"],
    help="Policy to evaluate.",
)

# OpenVLA-specific args (ignored when --policy dummy)
parser.add_argument(
    "--model_path",
    type=str,
    default=None,
    help="[openvla] HuggingFace repo ID or local path to fine-tuned checkpoint.",
)
parser.add_argument(
    "--unnorm_key",
    type=str,
    default="franka_pick",
    help="[openvla] Dataset key for action un-normalization (must match "
         "dataset_statistics.json in the checkpoint).",
)
parser.add_argument(
    "--camera",
    type=str,
    default="rgb_overhead",
    choices=["rgb_overhead", "rgb_wrist"],
    help="[openvla] Which camera to pass as VLA image input.",
)

# ── Rollout config ──────────────────────────────────────────────────────────────
parser.add_argument("--num_rollouts",      type=int,   default=20,
                    help="Total number of evaluation episodes")
parser.add_argument("--max_steps",         type=int,   default=300,
                    help="Max steps per episode before forced timeout")
parser.add_argument("--num_envs",          type=int,   default=1,
                    help="Number of parallel environments (more = faster)")
parser.add_argument("--success_threshold", type=float, default=0.05,
                    help="Object-to-target L2 distance threshold for success (m)")
parser.add_argument(
    "--task_lang",
    type=str,
    default="pick up the cube and place it on the target",
    help="Natural language task instruction passed to the VLA model.",
)

# ── Output ──────────────────────────────────────────────────────────────────────
parser.add_argument("--output_dir", type=str, default="results",
                    help="Directory for eval result JSON file")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ─────────────────────────────────────────────────
import gymnasium as gym

from envs.franka_pick_vla_env import FrankaPickVLAEvalEnvCfg
from eval.vla_wrapper import DummyVLAWrapper, OpenVLAWrapper
from eval.eval_runner import EvalRunner


def _make_policy(args) -> "VLAWrapper":
    if args.policy == "dummy":
        return DummyVLAWrapper(device=args.device)

    if args.policy == "openvla":
        if args.model_path is None:
            raise ValueError("--model_path is required when --policy openvla")
        return OpenVLAWrapper(
            model_path=args.model_path,
            unnorm_key=args.unnorm_key,
            device=args.device,
            camera=args.camera,
        )

    raise ValueError(f"Unknown policy: {args.policy!r}")


def main():
    # ── Environment ─────────────────────────────────────────────────────────────
    env_cfg = FrankaPickVLAEvalEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device     = args_cli.device

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)

    # ── Policy ──────────────────────────────────────────────────────────────────
    policy = _make_policy(args_cli)

    print(f"[eval] Policy      : {type(policy).__name__}")
    print(f"[eval] Environments: {args_cli.num_envs}")
    print(f"[eval] Rollouts    : {args_cli.num_rollouts}  (max {args_cli.max_steps} steps each)")
    print(f"[eval] Device      : {args_cli.device}")

    # ── Run ─────────────────────────────────────────────────────────────────────
    runner = EvalRunner(
        env=env,
        policy=policy,
        num_rollouts=args_cli.num_rollouts,
        max_steps=args_cli.max_steps,
        success_threshold=args_cli.success_threshold,
        task_lang=args_cli.task_lang,
        output_dir=args_cli.output_dir,
        device=args_cli.device,
    )
    runner.run()

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
