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
# Expected output (_out/eval/eval_YYYY-MM-DD_HH-MM-SS.json):
#   { "policy": "OpenVLAWrapper", "success_rate": 0.xx, "avg_steps": ... }

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="VLA Policy Evaluation — FrankaPickVLA")

# ── Policy selection ────────────────────────────────────────────────────────────
parser.add_argument(
    "--policy",
    type=str,
    default="dummy",
    choices=["dummy", "openvla", "act", "act_server"],
    help="Policy to evaluate. act=in-process（需 eval env 裝 lerobot v0.4.x）；"
         "act_server=socket 橋接（後備，需另起 act_server.py）",
)

# ACT in-process（--policy act）：用 --model_path 指 checkpoint 的 pretrained_model 目錄
# ACT server（--policy act_server）：用下面 host/port 連 act_server.py
parser.add_argument("--act_host", type=str, default="127.0.0.1",
                    help="[act_server] act_server.py host")
parser.add_argument("--act_port", type=int, default=5556,
                    help="[act_server] act_server.py port")
parser.add_argument("--act_state_keys", type=str, default="joint_pos,joint_vel",
                    help="[act/act_server] obs state 串接順序（須與訓練資料一致）")
parser.add_argument("--n_action_steps", type=int, default=None,
                    help="[act] ACT 每次推論執行幾步才 replan（≤chunk_size=100）；"
                         "不給=沿用 checkpoint(100,≈open-loop)。降到 25/10 提高 replan 頻率拉 SR（免重訓，見 note 12 §B）")
parser.add_argument("--task", type=str, default="pick_place",
                    choices=["pick_place", "barrier", "push"],
                    help="評估任務；push 會自動換 push 場景(含 box2)+桌角目標+鏈式成功判定")
parser.add_argument("--place_pos", type=str, default=None,
                    help="放置目標 env-local 'x,y,z'（barrier 用 0.5,-0.25,0.055）；"
                         "預設沿用 pick-place 目標")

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
parser.add_argument("--max_steps",         type=int,   default=None,
                    help="每 episode 步數上限；不給則用 registry 的 per-task 預設（barrier=500，其餘 300）")
parser.add_argument("--num_envs",          type=int,   default=1,
                    help="Number of parallel environments (more = faster)")
parser.add_argument("--success_threshold", type=float, default=None,
                    help="成功距離門檻 (m)；不給則用 registry 的 per-task 預設（pick 0.05 / barrier 0.08 / push 0.05）")
parser.add_argument(
    "--task_lang",
    type=str,
    default=None,
    help="VLA 語言指令；不給則用 registry 的 per-task 預設 task_lang。",
)

# ── Output ──────────────────────────────────────────────────────────────────────
parser.add_argument("--output_dir", type=str, default="_out/eval",
                    help="Directory for eval result JSON file")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ─────────────────────────────────────────────────
import gymnasium as gym

from eval.vla_wrapper import ACTLocalWrapper, ACTServerWrapper, DummyVLAWrapper, OpenVLAWrapper
from eval.eval_runner import EvalRunner
from envs.tasks.task_presets import get_preset   # per-task eval 場景 + 成功規格（單一事實來源）


def _make_policy(args) -> "VLAWrapper":
    if args.policy == "dummy":
        return DummyVLAWrapper(device=args.device)

    if args.policy == "act":
        # in-process（需 eval env 裝 lerobot v0.4.x）
        return ACTLocalWrapper(
            model_path=args.model_path,
            device=args.device,
            state_keys=tuple(k.strip() for k in args.act_state_keys.split(",")),
            n_action_steps=args.n_action_steps,
        )

    if args.policy == "act_server":
        # socket 橋接（後備：當 eval env 無法 import lerobot 時）
        return ACTServerWrapper(
            host=args.act_host,
            port=args.act_port,
            device=args.device,
            state_keys=tuple(k.strip() for k in args.act_state_keys.split(",")),
        )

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
    # ── Environment（依 task 從 registry 取 eval env + 成功規格，單一事實來源）──
    preset  = get_preset(args_cli.task)
    env_cfg = preset.eval.make_env_cfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device     = args_cli.device
    # n_action_steps：CLI 沒給就用 preset 的 per-task 預設（barrier=25 實測甜蜜點；其餘 None=checkpoint 100）
    if args_cli.n_action_steps is None:
        args_cli.n_action_steps = preset.eval.n_action_steps

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)

    # ── Policy ──────────────────────────────────────────────────────────────────
    policy = _make_policy(args_cli)

    print(f"[eval] Policy      : {type(policy).__name__}")
    print(f"[eval] Environments: {args_cli.num_envs}")
    _ms = args_cli.max_steps if args_cli.max_steps is not None else preset.eval.max_steps
    print(f"[eval] Rollouts    : {args_cli.num_rollouts}  (max {_ms} steps each)")
    print(f"[eval] Device      : {args_cli.device}")

    # ── Run（place target / threshold / task_lang / 成功規格 全由 registry 提供；CLI 可覆寫）──
    es = preset.eval
    place_pos = (
        tuple(float(v) for v in args_cli.place_pos.split(","))
        if args_cli.place_pos else preset.place_target()   # 未給 → registry 自動帶入正確目標
    )
    threshold = (args_cli.success_threshold
                 if args_cli.success_threshold is not None else es.success_threshold)
    task_lang = args_cli.task_lang if args_cli.task_lang is not None else preset.task_lang
    max_steps = args_cli.max_steps if args_cli.max_steps is not None else es.max_steps
    runner = EvalRunner(
        env=env,
        policy=policy,
        num_rollouts=args_cli.num_rollouts,
        max_steps=max_steps,
        success_threshold=threshold,
        task_lang=task_lang,
        output_dir=args_cli.output_dir,
        device=args_cli.device,
        place_pos=place_pos,
        target_object=es.target_object,
        require_gripper_open=es.require_gripper_open,
        chained_object=es.chained_object,
        chained_gap=es.chained_gap,
    )
    runner.run()

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
