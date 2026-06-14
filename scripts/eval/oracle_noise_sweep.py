# scripts/eval/oracle_noise_sweep.py
# 去 privilege oracle baseline — 噪聲掃描（S5 / G2）
#
# 對同一個 eval env 掃一條 pose-noise σ grid，每格跑 N rollouts，
# 輸出「成功率 vs 物件位姿誤差」曲線 → 知識庫 note 18 §5/§6 的核心交付物。
#
# 設計：**只啟動 Isaac 一次、重用同一 env**（每個 σ 重啟 Isaac 要數分鐘，不可行）。
#       每個 σ 重建一個 SMOracleWrapper（新 SM + 新 per-episode 偏移），跑 EvalRunner。
#
# 用法：
#   conda activate isaaclab && cd /home/kevin786/Workspace/Project/Isaac_sim
#   python scripts/eval/oracle_noise_sweep.py --task barrier \
#       --sweep_axis xy --num_rollouts 40 --num_envs 4 --headless --enable_cameras
#
#   # σ 預設 grid（m）：0, .0025, .005, .0075, .01, .015, .02, .03；可用 --sigmas 覆寫
#   # 掃深度誤差：--sweep_axis z
#
# 輸出：_out/eval/oracle_sweep_<axis>_<ts>.{csv,json}

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Oracle pose-noise sweep (de-privileged baseline)")
parser.add_argument("--task", type=str, default="barrier",
                    choices=["pick_place", "barrier"],
                    help="只支援有 SM oracle 的任務（push 走 RL，無 SM）")
parser.add_argument("--sweep_axis", type=str, default="xy", choices=["xy", "z"],
                    help="掃哪條：xy=橫向(偵測+標定)；z=深度(RealSense 級)")
parser.add_argument("--sigmas", type=str, default=None,
                    help="逗號分隔的 σ 值（m）；不給用預設 grid")
parser.add_argument("--num_rollouts", type=int, default=40,
                    help="每個 σ 的 episode 數（建議 ≥30 讓成功率穩定）")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0,
                    help="固定整體 run 可重現（env cube-init 與噪聲 generator 同 seed）。"
                         "注意：σ 間 cube-init 序列會推進而不完全相同 → 靠 num_rollouts≥30 讓成功率統計可比")
# 固定的其他噪聲成分（掃 σ 時這些保持常數；想看長尾另跑）
parser.add_argument("--bias_xy", type=float, default=0.0)
parser.add_argument("--jitter_xy", type=float, default=0.0)
parser.add_argument("--p_outlier", type=float, default=0.0)
parser.add_argument("--outlier_xy", type=float, default=0.10)
parser.add_argument("--output_dir", type=str, default="_out/eval")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ─────────────────────────────────────────────────
import csv
import json
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch

from eval.vla_wrapper import SMOracleWrapper
from eval.eval_runner import EvalRunner
from eval.perception.pose_noise import PoseNoiseCfg
from envs.tasks.task_presets import get_preset

_DEFAULT_GRID = [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]


def main():
    sigmas = (
        [float(s) for s in args_cli.sigmas.split(",")]
        if args_cli.sigmas else _DEFAULT_GRID
    )

    preset  = get_preset(args_cli.task)
    if preset.make_sm is None:
        raise ValueError(f"task {args_cli.task!r} 無 SM oracle（push 走 RL）")

    env_cfg = preset.eval.make_env_cfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device     = args_cli.device
    env_cfg.seed           = args_cli.seed

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)

    place_pos = preset.place_target()
    sm_dt     = env_cfg.sim.dt * env_cfg.decimation
    es        = preset.eval

    rows = []
    print(f"\n{'='*60}\n  Oracle noise sweep — task={args_cli.task} axis={args_cli.sweep_axis}\n{'='*60}")
    print(f"  σ grid (m): {sigmas}\n")

    for sigma in sigmas:
        # σ=0 → privileged（enabled=False）；>0 → 對應軸注入噪聲
        noise_cfg = PoseNoiseCfg(
            enabled    = sigma > 0.0,
            sigma_xy   = sigma if args_cli.sweep_axis == "xy" else 0.0,
            sigma_z    = sigma if args_cli.sweep_axis == "z"  else 0.0,
            bias_xy    = args_cli.bias_xy,
            jitter_xy  = args_cli.jitter_xy,
            p_outlier  = args_cli.p_outlier,
            outlier_xy = args_cli.outlier_xy,
        )
        policy = SMOracleWrapper(
            preset=preset, dt=sm_dt, num_envs=args_cli.num_envs, place_pos=place_pos,
            device=args_cli.device, oracle_pose=("noisy" if sigma > 0 else "gt"),
            noise_cfg=noise_cfg, seed=args_cli.seed,
        )
        runner = EvalRunner(
            env=env, policy=policy,
            num_rollouts=args_cli.num_rollouts,
            max_steps=es.max_steps,
            success_threshold=es.success_threshold,
            task_lang=preset.task_lang,
            output_dir=args_cli.output_dir,
            device=args_cli.device,
            place_pos=place_pos,
            target_object=es.target_object,
            require_gripper_open=es.require_gripper_open,
            chained_object=es.chained_object,
            chained_gap=es.chained_gap,
        )
        # 重用同一 env 跨多次 run：env 內部 buffer 在前一輪 inference_mode 內已成 inference tensor，
        # reset() 的 inplace 寫入須同樣在 inference_mode 內進行（run() 開頭的 env.reset() 因此被涵蓋）。
        with torch.inference_mode():
            summary = runner.run()
        rows.append({
            "sigma_m":      sigma,
            "sweep_axis":   args_cli.sweep_axis,
            "success_rate": summary["success_rate"],
            "avg_steps":    summary["avg_steps"],
            "num_rollouts": summary["num_rollouts"],
        })
        print(f"  → σ={sigma*1000:5.1f}mm  success={summary['success_rate']:.1%}")

    # ── 輸出 CSV + JSON ───────────────────────────────────────────────────────
    out_dir = Path(args_cli.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    stem = out_dir / f"oracle_sweep_{args_cli.sweep_axis}_{ts}"
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (Path(f"{stem}.json")).write_text(json.dumps({
        "task": args_cli.task, "sweep_axis": args_cli.sweep_axis,
        "seed": args_cli.seed, "num_rollouts": args_cli.num_rollouts,
        "rows": rows,
    }, indent=2))

    print(f"\n{'='*60}")
    print(f"  Sweep done → {stem}.csv / .json")
    print(f"  σ(mm) → success:")
    for r in rows:
        print(f"    {r['sigma_m']*1000:5.1f}  {r['success_rate']:.1%}")
    print(f"{'='*60}\n")

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
