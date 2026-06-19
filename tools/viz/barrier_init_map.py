#!/usr/bin/env python3
# Standalone top-down init map (eval_ood panel 3 only): ACT success(o)/fail(x) over cube-init plane.
# Usage: python tools/viz/barrier_init_map.py <act_eval.json> --out <png>
import argparse, json
from pathlib import Path
import numpy as np

TRAIN_X=(0.37,0.63); TRAIN_Y=(0.18,0.32); WALL_X=(0.30,0.70)
BASE=(0.0,0.0); PLACE_TARGET=(0.50,-0.25)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("act_json")
    ap.add_argument("--out", default="_out/eval/barrier_init_map.png")
    a=ap.parse_args()
    eps=json.loads(Path(a.act_json).read_text())["episodes"]
    x=np.array([e["init_pos"][0] for e in eps]); y=np.array([e["init_pos"][1] for e in eps])
    ok=np.array([bool(e["success"]) for e in eps])

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax=plt.subplots(figsize=(6.0,5.4))
    ax.scatter(x[ok],  y[ok],  marker="o", facecolors="none", edgecolors="#2e7d32",
               s=70, linewidths=1.6, label="success")
    ax.scatter(x[~ok], y[~ok], marker="x", color="#c0392b", s=72, linewidths=2.0, label="fail")
    ax.plot(WALL_X,[0,0], color="black", lw=6, solid_capstyle="butt", label="barrier wall (y=0)")
    ax.scatter(*BASE, marker="s", color="navy", s=90, zorder=5)
    ax.annotate("base", BASE, textcoords="offset points", xytext=(8,4), fontsize=9, color="navy")
    ax.scatter(*PLACE_TARGET, marker="*", color="goldenrod", s=240, zorder=5,
               edgecolors="black", linewidths=0.6, label="place target")
    ax.add_patch(Rectangle((TRAIN_X[0],TRAIN_Y[0]), TRAIN_X[1]-TRAIN_X[0], TRAIN_Y[1]-TRAIN_Y[0],
                 fill=False, ls="--", ec="#3a7d44", lw=1.8, label="training range"))
    ax.set_xlabel("init x  (depth, m)"); ax.set_ylabel("init y  (lateral, m)")
    ax.set_title("Barrier ACT — top-down init map  (×1.5)\nsuccess fills training box · fail in unseen outer ring")
    ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("[saved]", a.out)

if __name__=="__main__":
    main()
