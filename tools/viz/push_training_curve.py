#!/usr/bin/env python3
# tools/viz/push_training_curve.py
# Plot PPO push-teacher training: success rate + mean_reward vs iteration.
# Auto-picks the run with the highest peak success among runs with >=10 checkpoints.
# Usage: python tools/viz/push_training_curve.py [--run <dir>] [--out <png>]
import argparse, glob, os
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

def scalars(ea, tag):
    s = ea.Scalars(tag)
    return np.array([x.step for x in s], float), np.array([x.value for x in s], float)

def load_run(run):
    ev = sorted(glob.glob(run + "/events.out.tfevents.*"), key=os.path.getmtime)[-1]
    ea = event_accumulator.EventAccumulator(ev, size_guidance={'scalars': 0}); ea.Reload()
    return ea

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default="_out/viz/push/push_training_curve.png")
    a = ap.parse_args()

    if a.run:
        run = a.run.rstrip("/")
    else:  # auto-pick best run
        best, best_succ = None, -1
        for r in glob.glob("_out/rl/franka_push/*/"):
            if len(glob.glob(r + "model_*.pt")) < 10:
                continue
            try:
                ea = load_run(r); _, sv = scalars(ea, "Episode_Termination/success")
                if sv.max() > best_succ:
                    best, best_succ = r.rstrip("/"), sv.max()
            except Exception:
                continue
        run = best
        print(f"[auto] picked run={os.path.basename(run)}  peak success={best_succ:.3f}")

    ea = load_run(run)
    xs, succ = scalars(ea, "Episode_Termination/success")
    xr, rew = scalars(ea, "Train/mean_reward")
    # smooth success (EMA)
    def ema(v, b=0.85):
        o = np.empty_like(v); m = v[0]
        for i, x in enumerate(v):
            m = b * m + (1 - b) * x; o[i] = m
        return o
    print(f"final success={succ[-1]:.3f}  peak={succ.max():.3f}  iters={int(xs[-1])}")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(7.2, 4.3))
    ax1.plot(xs, succ * 100, color="#c9d6e5", lw=1, alpha=0.6)
    ax1.plot(xs, ema(succ) * 100, color="#1f4e8c", lw=2.4, label="success rate (EMA)")
    ax1.axhline(98.5, ls=":", color="#2e7d32", lw=1.2)
    ax1.text(xs[-1], 99, "98.5%", color="#2e7d32", ha="right", va="bottom", fontsize=9)
    ax1.set_xlabel("PPO iteration"); ax1.set_ylabel("success rate (%)", color="#1f4e8c")
    ax1.set_ylim(0, 105); ax1.tick_params(axis="y", labelcolor="#1f4e8c"); ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(xr, rew, color="#e08e0b", lw=1.6, alpha=0.85, label="mean reward")
    ax2.set_ylabel("mean reward", color="#e08e0b"); ax2.tick_params(axis="y", labelcolor="#e08e0b")
    ax1.set_title("PPO push teacher — training")
    l1, lab1 = ax1.get_legend_handles_labels(); l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="lower right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"[saved] {a.out}")

if __name__ == "__main__":
    main()
