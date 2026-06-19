#!/usr/bin/env python3
# experiments/act_push_failure/dump_obs_images.py
#
# 把資料集某 episode 的 overhead / wrist 影像 dump 成 PNG（證據用）。
# 證明：(a) 訓練影像非黑、內容正常；(b) wrist 是第一人稱、隨 EE 移動的視角。
#
# 用法：
#   conda activate lerobot
#   python dump_obs_images.py --dataset-root <PROJ>/_out/datasets/lerobot/franka_push_rl_v1 \
#       --frames 0,20,39 --tag push --out-dir results/images

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--repo-id", default=None)
    p.add_argument("--frames", default="0,20,39", help="逗號分隔的 frame index")
    p.add_argument("--tag", default="push")
    p.add_argument("--out-dir", default="results/images")
    args = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(args.dataset_root).resolve()
    repo_id = args.repo_id or root.name
    ds = LeRobotDataset(repo_id, root=root, video_backend="pyav")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    def save(t, name):
        a = t.detach().cpu().float().numpy()
        if a.shape[0] == 3:
            a = a.transpose(1, 2, 0)
        a = (np.clip(a, 0, 1) * 255).astype("uint8")
        Image.fromarray(a).save(out / name)
        return round(float(a.mean()), 1), round(float(a.std()), 1)

    for f in [int(x) for x in args.frames.split(",")]:
        it = ds[f]
        w = save(it["observation.images.wrist"], f"{args.tag}_wrist_{f:02d}.png")
        o = save(it["observation.images.overhead"], f"{args.tag}_overhead_{f:02d}.png")
        print(f"[{args.tag}] frame {f}: wrist mean/std={w}  overhead mean/std={o}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
