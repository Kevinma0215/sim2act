#!/usr/bin/env python3
# scripts/train_act.py
#
# 薄 wrapper：用正確旗標呼叫 LeRobot 0.5.x 的新版 `lerobot-train`（draccus config），
# 訓練 ACT policy。封裝資料集路徑解析、ACT 預設、wandb 與 --smoke 小量驗證模式。
#
# ⚠️ 必須在 lerobot conda env 執行（lerobot-train 在該 env）：
#     conda activate lerobot
#     python scripts/train_act.py --dataset _out/datasets/lerobot/franka_barrier_v0 --smoke
#
# 對應筆記：09-pipeline-verification.md 步驟③（--smoke）、03-franka-mvp-mapping.md。
#
# 範例：
#   # ① 小量驗證 pipeline（200 steps、不開 wandb、快速存檔）
#   python scripts/train_act.py --dataset _out/datasets/lerobot/franka_barrier_v0 --smoke
#
#   # ② 正式訓練 + wandb
#   python scripts/train_act.py \
#       --dataset _out/datasets/lerobot/franka_barrier_v0 \
#       --steps 100000 --batch-size 16 --wandb --wandb-project franka-vla
#
#   # 額外旗標可直接透傳給 lerobot-train（-- 之後）：
#   python scripts/train_act.py --dataset ... -- --policy.dim_model=256

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train ACT via LeRobot 0.5.x lerobot-train (wrapper).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ── 資料集 ──────────────────────────────────────────────────────────────
    p.add_argument("--dataset", type=str, required=True,
                   help="LeRobot 資料集目錄（convert_to_lerobot.py 的輸出），"
                        "例：_out/datasets/lerobot/franka_barrier_v0")
    p.add_argument("--repo-id", type=str, default=None,
                   help="dataset.repo_id（純識別字串）；預設取 --dataset 的資料夾名")

    # ── 訓練超參 ────────────────────────────────────────────────────────────
    p.add_argument("--steps", type=int, default=100_000, help="訓練步數")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=100, help="ACT action chunk 長度")
    p.add_argument("--n-action-steps", type=int, default=None,
                   help="每次執行的 action 數（預設 = chunk-size；須 ≤ chunk-size）")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--video-backend", type=str, default="pyav",
                   choices=["pyav", "torchcodec"],
                   help="影片解碼後端。預設 pyav（自帶 ffmpeg）；torchcodec 需 env 裝 FFmpeg")
    p.add_argument("--save-freq", type=int, default=20_000)
    p.add_argument("--log-freq", type=int, default=200)

    # ── 輸出 ────────────────────────────────────────────────────────────────
    p.add_argument("--output-dir", type=str, default=None,
                   help="輸出目錄；預設 _out/act/act_<dataset>_<timestamp>")
    p.add_argument("--job-name", type=str, default=None)

    # ── 小量驗證模式（覆寫上面數個超參）──────────────────────────────────────
    p.add_argument("--smoke", action="store_true",
                   help="pipeline 驗證模式：steps=200, save_freq=200, log_freq=20, "
                        "關閉 wandb、關閉 hub push。只驗格式/維度/能否存檔。")

    # ── wandb ───────────────────────────────────────────────────────────────
    p.add_argument("--wandb", dest="wandb", action="store_true", help="啟用 wandb")
    p.add_argument("--no-wandb", dest="wandb", action="store_false")
    p.set_defaults(wandb=False)
    p.add_argument("--wandb-project", type=str, default="franka-vla")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-mode", type=str, default="online",
                   choices=["online", "offline", "disabled"])

    p.add_argument("--dry-run", action="store_true", help="只印出指令、不執行")
    p.add_argument("passthrough", nargs=argparse.REMAINDER,
                   help="-- 之後的參數原樣透傳給 lerobot-train")
    return p


def main() -> int:
    args = build_parser().parse_args()

    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.exists():
        sys.exit(f"[train_act] 找不到資料集目錄：{dataset_path}")
    if not (dataset_path / "meta" / "info.json").exists():
        print(f"[train_act][warn] {dataset_path} 內找不到 meta/info.json，"
              f"確認這是 convert_to_lerobot.py 的輸出目錄。", file=sys.stderr)

    repo_id = args.repo_id or dataset_path.name

    # ── smoke 覆寫 ──────────────────────────────────────────────────────────
    steps      = 200 if args.smoke else args.steps
    save_freq  = 200 if args.smoke else args.save_freq
    log_freq   = 20  if args.smoke else args.log_freq
    use_wandb  = False if args.smoke else args.wandb
    n_action   = args.n_action_steps or args.chunk_size
    if n_action > args.chunk_size:
        sys.exit(f"[train_act] n_action_steps({n_action}) 不可大於 chunk_size({args.chunk_size})")

    # ── 輸出目錄 / job 名 ───────────────────────────────────────────────────
    tag = "smoke" if args.smoke else "run"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or f"_out/act/act_{repo_id}_{tag}_{ts}"
    job_name = args.job_name or f"act_{repo_id}_{tag}"

    # ── 找 lerobot-train ────────────────────────────────────────────────────
    train_bin = shutil.which("lerobot-train")
    if train_bin is None:
        sys.exit("[train_act] PATH 上找不到 lerobot-train。請先 `conda activate lerobot`。")

    # ── 組指令 ──────────────────────────────────────────────────────────────
    cmd = [
        train_bin,
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={dataset_path}",
        f"--dataset.video_backend={args.video_backend}",
        "--policy.type=act",
        f"--policy.device={args.device}",
        "--policy.push_to_hub=false",            # 避免訓練結束嘗試推 HF Hub
        f"--policy.chunk_size={args.chunk_size}",
        f"--policy.n_action_steps={n_action}",
        f"--output_dir={output_dir}",
        f"--job_name={job_name}",
        f"--batch_size={args.batch_size}",
        f"--steps={steps}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--num_workers={args.num_workers}",
    ]
    if use_wandb:
        cmd += [
            "--wandb.enable=true",
            f"--wandb.project={args.wandb_project}",
            f"--wandb.mode={args.wandb_mode}",
        ]
        if args.wandb_entity:
            cmd.append(f"--wandb.entity={args.wandb_entity}")
    else:
        cmd.append("--wandb.enable=false")

    # 透傳 `--` 之後的額外旗標（argparse.REMAINDER 會含開頭的 '--'，去掉它）
    extra = [a for a in args.passthrough if a != "--"]
    cmd += extra

    print("[train_act] 執行：\n  " + " \\\n  ".join(cmd) + "\n")
    if args.dry_run:
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
