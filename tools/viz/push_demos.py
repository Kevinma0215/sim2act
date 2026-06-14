# tools/viz_push_demos.py
#
# 視覺化收集到的 push demo（純讀 HDF5，不需開 Isaac Sim）。
# 每個 demo 產生：
#   <demo>_overhead.png  俯視 RGB 關鍵影格 montage
#   <demo>_wrist.png     手腕 RGB montage
#   <demo>_traj.png      box1/box2 俯視軌跡（+ 桌角、起點）
#   <demo>.gif           俯視 RGB 動畫（--gif 時）
# 並印出摘要（success、步數、action 範圍、box2 最終距角）。
#
# 用法：
#   python tools/viz_push_demos.py --dataset _out/datasets/franka_push_rl_demos/dataset.hdf5 \
#       --demos 0,1,2 --out_dir _out/viz --gif
#   （用 conda isaaclab 的 python 即可，不必 ./isaaclab.sh）

import argparse
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import imageio.v2 as imageio

parser = argparse.ArgumentParser(description="Visualize collected push demos from HDF5")
parser.add_argument("--dataset", type=str, default="_out/datasets/franka_push_rl_demos/dataset.hdf5")
parser.add_argument("--demos", type=str, default="0,1,2", help="逗號分隔 index，或 'all'")
parser.add_argument("--out_dir", type=str, default="_out/viz")
parser.add_argument("--n_frames", type=int, default=8, help="montage 取幾張關鍵影格")
parser.add_argument("--cols", type=int, default=8)
parser.add_argument("--corner", type=str, default="0.65,0.30", help="桌角 xy（env-local）")
parser.add_argument("--gif", action="store_true")
args = parser.parse_args()


def state_filmstrip(box1, box2, corner, n_panels, out_path, success, T):
    """從 ground-truth state 畫『俯視示意 filmstrip』——永遠不被手臂遮擋。
    每格顯示某時刻 box1/box2 位置（含到該時刻的軌跡尾），+ 桌角。"""
    idx = np.linspace(0, T - 1, min(n_panels, T)).astype(int)
    fig, axes = plt.subplots(1, len(idx), figsize=(2.1 * len(idx), 2.3))
    if len(idx) == 1:
        axes = [axes]
    xlim = (min(box1[:, 0].min(), box2[:, 0].min(), corner[0]) - 0.05,
            max(box1[:, 0].max(), box2[:, 0].max(), corner[0]) + 0.05)
    ylim = (min(box1[:, 1].min(), box2[:, 1].min(), corner[1]) - 0.05,
            max(box1[:, 1].max(), box2[:, 1].max(), corner[1]) + 0.05)
    for ax, t in zip(axes, idx):
        ax.plot(box1[:t + 1, 0], box1[:t + 1, 1], "-", color="tab:blue", alpha=0.4, lw=1)
        ax.plot(box2[:t + 1, 0], box2[:t + 1, 1], "-", color="tab:orange", alpha=0.4, lw=1)
        ax.scatter(*corner, c="green", s=120, marker="*")
        ax.add_patch(plt.Circle(corner, 0.05, color="green", alpha=0.12))
        ax.scatter(box1[t, 0], box1[t, 1], c="tab:blue", s=90, marker="s")    # box1 (pusher)
        ax.scatter(box2[t, 0], box2[t, 1], c="tab:orange", s=90, marker="s")  # box2 (goal)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
        ax.set_title(f"t={t}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"top-down state (blue=box1 pusher / orange=box2 goal)  success={success}  T={T}", fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)


def montage(frames: np.ndarray, cols: int) -> np.ndarray:
    """frames: (K,H,W,3) uint8 → 拼成 (rows*H, cols*W, 3)。"""
    K, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
    rows = int(np.ceil(K / cols))
    grid = np.zeros((rows * H, cols * W, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        grid[r * H:(r + 1) * H, c * W:(c + 1) * W] = f
    return grid


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    corner = np.array([float(x) for x in args.corner.split(",")])

    f = h5py.File(args.dataset, "r")
    data = f["data"]
    all_demos = list(data.keys())
    if args.demos == "all":
        demos = all_demos
    else:
        demos = [f"demo_{i.strip()}" for i in args.demos.split(",")]

    print(f"[viz] dataset 共 {len(all_demos)} 個 demo；視覺化 {demos}")
    print("-" * 70)

    for name in demos:
        if name not in data:
            print(f"  ⚠️ {name} 不存在，跳過")
            continue
        g = data[name]
        actions = g["actions"][:]                     # (T, 8)
        rgb_o = g["obs"]["rgb_overhead"][:]           # (T,224,224,3)
        rgb_w = g["obs"]["rgb_wrist"][:]
        box1 = g["obs"]["object_pos"][:]              # (T,3) env-local
        box2 = g["obs"]["object2_pos"][:]
        T = actions.shape[0]
        success = bool(g.attrs.get("success", False))

        # 取樣關鍵影格
        idx = np.linspace(0, T - 1, min(args.n_frames, T)).astype(int)

        Image.fromarray(montage(rgb_o[idx], args.cols)).save(os.path.join(args.out_dir, f"{name}_overhead.png"))
        Image.fromarray(montage(rgb_w[idx], args.cols)).save(os.path.join(args.out_dir, f"{name}_wrist.png"))

        # 軌跡圖（俯視 xy）
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(box1[:, 0], box1[:, 1], "-o", ms=2, label="box1 (pusher target)", color="tab:blue")
        ax.plot(box2[:, 0], box2[:, 1], "-o", ms=2, label="box2 (goal object)", color="tab:orange")
        ax.scatter(*box1[0, :2], c="blue", s=80, marker="s", label="box1 start")
        ax.scatter(*box2[0, :2], c="orange", s=80, marker="s", label="box2 start")
        ax.scatter(*corner, c="green", s=200, marker="*", label="corner")
        ax.add_patch(plt.Circle(corner, 0.05, color="green", alpha=0.15))
        ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title(f"{name}  success={success}  T={T}")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, f"{name}_traj.png"), dpi=110)
        plt.close(fig)

        # 俯視 state filmstrip（不被手臂遮擋；解決 overhead RGB 被臂擋的問題）
        state_filmstrip(box1, box2, corner, args.n_frames,
                        os.path.join(args.out_dir, f"{name}_stateview.png"), success, T)

        if args.gif:
            stride = max(1, T // 60)
            imageio.mimsave(os.path.join(args.out_dir, f"{name}.gif"), rgb_o[::stride], fps=15)

        # 摘要
        box2_final_dist = float(np.linalg.norm(box2[-1, :2] - corner))
        print(f"  {name}: success={success}  T={T}  "
              f"box2 最終距角={box2_final_dist:.3f}m  "
              f"action xy範圍=[{actions[:,0].min():.2f},{actions[:,0].max():.2f}]")

    f.close()
    print("-" * 70)
    print(f"[viz] 圖檔輸出 → {args.out_dir}/")


if __name__ == "__main__":
    main()
