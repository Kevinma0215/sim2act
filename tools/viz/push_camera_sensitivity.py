#!/usr/bin/env python3
# tools/viz/push_camera_sensitivity.py
# Quantify each camera's influence on the ACT policy WITHOUT running Isaac Sim:
# for real demo frames, compare the policy's action with full obs vs one camera blanked.
#   sensitivity(cam) = mean_t || a_full(t) - a_blank-cam(t) ||  (also as % of action variation)
# Usage:
#   python tools/viz/push_camera_sensitivity.py --model_path <ckpt>/pretrained_model \
#       --hdf5 _out/datasets/franka_push_rl_demos_clean/dataset.hdf5 --out <png>
import argparse, glob
import numpy as np
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--hdf5", default="_out/datasets/franka_push_rl_demos_clean/dataset.hdf5")
    ap.add_argument("--num_demos", type=int, default=10)
    ap.add_argument("--frames_per_demo", type=int, default=12)
    ap.add_argument("--out", default="_out/viz/push/push_camera_sensitivity.png")
    a = ap.parse_args()

    import h5py
    from eval.vla_wrapper import ACTLocalWrapper
    w = ACTLocalWrapper(model_path=a.model_path, n_action_steps=1)  # n=1 → fresh inference each reset

    def act(obs):
        w.reset()
        with torch.inference_mode():
            return w.predict_action(obs).squeeze(0).float().cpu().numpy()

    h = h5py.File(a.hdf5, "r")
    demos = list(h["data"].keys())[: a.num_demos]
    d_oh, d_wr, a_all = [], [], []
    for dm in demos:
        g = h["data"][dm]["obs"]
        T = g["joint_pos"].shape[0]
        idx = np.linspace(0, T - 1, min(a.frames_per_demo, T)).astype(int)
        for t in idx:
            jp = torch.tensor(g["joint_pos"][t]); jv = torch.tensor(g["joint_vel"][t])
            oh = torch.tensor(np.asarray(g["rgb_overhead"][t]))   # (224,224,3) uint8
            wr = torch.tensor(np.asarray(g["rgb_wrist"][t]))
            z = torch.zeros_like(oh)
            base = {"joint_pos": jp, "joint_vel": jv}
            a_full = act({**base, "rgb_overhead": oh,   "rgb_wrist": wr})
            a_noOH = act({**base, "rgb_overhead": z,    "rgb_wrist": wr})
            a_noWR = act({**base, "rgb_overhead": oh,   "rgb_wrist": z})
            d_oh.append(np.linalg.norm(a_full - a_noOH))
            d_wr.append(np.linalg.norm(a_full - a_noWR))
            a_all.append(a_full)
    d_oh, d_wr, a_all = map(np.array, (d_oh, d_wr, a_all))
    scale = np.linalg.norm(a_all.std(0)) + 1e-9   # natural action variation across frames
    print(f"frames={len(d_oh)}  action-var-scale={scale:.4f}")
    print(f"remove OVERHEAD : mean |Δa| = {d_oh.mean():.4f}  ({100*d_oh.mean()/scale:.0f}% of action variation)")
    print(f"remove WRIST    : mean |Δa| = {d_wr.mean():.4f}  ({100*d_wr.mean()/scale:.0f}% of action variation)")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    vals = [100*d_oh.mean()/scale, 100*d_wr.mean()/scale]
    bars = ax.bar(["remove\noverhead", "remove\nwrist"], vals,
                  color=["#9aa7b3", "#c0392b"], edgecolor="black", linewidth=0.6, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.0f}%", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("action change when camera blanked\n(% of natural action variation)")
    ax.set_title("Push ACT — camera sensitivity")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight"); print(f"[saved] {a.out}")

if __name__ == "__main__":
    main()
