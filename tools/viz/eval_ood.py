#!/usr/bin/env python3
# tools/viz/eval_ood.py
#
# 分區 OOD 泛化分析 + plot（barrier）。吃 eval JSON（ACT，可選 oracle baseline），
# 依每集 cube init_pos 分到 A/B/C 三區，印 SR/n/avg-steps，並輸出一張報告用的圖（3 panel）：
#   ① 分區成功率 bar（ACT vs oracle）
#   ② SR vs cube init-y（離牆距離）曲線 + 訓練範圍標示
#   ③ top-down 俯視圖：每個起始位置 o=成功 / x=失敗，並標牆壁(y=0)、base、放置目標、訓練範圍框
#
# 純 numpy + matplotlib，不需 isaaclab → 可在 lerobot env 或本機跑。
#
# 用法：
#   # 跑兩次 eval 產出 JSON（同 seed + 同 init_scale，apples-to-apples）：
#   #   ...eval/policy.py --policy act    --task barrier --init_scale 2.0 --num_rollouts 100 --seed 0 ...
#   #   ...eval/policy.py --policy oracle --task barrier --init_scale 2.0 --num_rollouts 100 --seed 0 ...
#   python tools/viz/eval_ood.py _out/eval/<act>.json --oracle _out/eval/<oracle>.json --out _out/eval/ood_report.png
#
# 區域定義（barrier，env-local；y=離牆方向，牆在 y=0、+y 抓取側）：
#   A 訓練分布內    : x∈[0.37,0.63] 且 y∈[0.18,0.32]   ← 見過的分布
#   C 靠牆區        : y < 0.18（往牆；OOD ＋ 物理更難）
#   B 分布外·非靠牆 : 其餘（x 出界或 y>0.32；OOD 但物理難度≈訓練）
# 邊界對應 envs 的 BARRIER 訓練範圍 + init_safe（分析免依賴 isaaclab，故在此複述）。

import argparse
import json
from pathlib import Path

import numpy as np

# ── barrier 區域邊界（對應 registry；換 task 時調整）────────────────────────────
TRAIN_X = (0.37, 0.63)   # 訓練 x：0.50 ± 0.13
TRAIN_Y = (0.18, 0.32)   # 訓練 y：0.25 ± 0.07
SAFE_Y  = (0.10, 0.33)   # 物理安全窗 y（init_safe）
WALL_X  = (0.30, 0.70)   # barrier 牆沿 x 的跨度（BARRIER_POS.x 0.50 ± SIZE.x/2 0.20），牆在 y=0
BASE    = (0.0, 0.0)     # 機械臂 base（env-local 原點）
PLACE_TARGET = (0.50, -0.25)  # barrier 放置目標（-y 側，越過牆）

REGIONS = ["A 訓練分布內", "B 分布外·非靠牆", "C 靠牆區"]
REGION_EN = {"A 訓練分布內": "A: in-dist", "B 分布外·非靠牆": "B: OOD-lateral", "C 靠牆區": "C: near-wall"}
REGION_DESC = {
    "A 訓練分布內":    "見過的分布內基準能力",
    "B 分布外·非靠牆": "純空間泛化（物理難度 ≈ 訓練）",
    "C 靠牆區":        "泛化 ＋ 靠牆物理，雙重變難",
}
REGION_COLOR = {"A 訓練分布內": "#3a7d44", "B 分布外·非靠牆": "#e08e0b", "C 靠牆區": "#c0392b"}


def assign_region(x: float, y: float) -> str:
    if y < TRAIN_Y[0]:
        return "C 靠牆區"
    if TRAIN_X[0] <= x <= TRAIN_X[1] and TRAIN_Y[0] <= y <= TRAIN_Y[1]:
        return "A 訓練分布內"
    return "B 分布外·非靠牆"


def load(path: str) -> dict:
    eps = json.loads(Path(path).read_text()).get("episodes", [])
    if not eps or "init_pos" not in eps[0]:
        raise SystemExit(f"[error] {path} 無 init_pos 欄位（請用新版 eval_runner 重跑 eval）")
    x = np.array([e["init_pos"][0] for e in eps], dtype=float)
    y = np.array([e["init_pos"][1] for e in eps], dtype=float)
    ok = np.array([bool(e["success"]) for e in eps])
    steps = np.array([e["steps"] for e in eps], dtype=float)
    reg = np.array([assign_region(xi, yi) for xi, yi in zip(x, y)])
    return dict(x=x, y=y, ok=ok, steps=steps, reg=reg, name=Path(path).stem)


def per_region(d: dict) -> dict:
    out = {}
    for r in REGIONS:
        m = d["reg"] == r
        n = int(m.sum())
        sr = float(d["ok"][m].mean()) if n else float("nan")
        succ = m & d["ok"]
        avg = float(d["steps"][succ].mean()) if succ.any() else float("nan")
        out[r] = dict(sr=sr, n=n, avg=avg)
    return out


def print_report(act: dict, orc: dict | None) -> None:
    a = per_region(act)
    o = per_region(orc) if orc else None
    print(f"\n{'='*72}\n分區 OOD 泛化報告  ACT={act['name']}" + (f"  vs oracle={orc['name']}" if orc else ""))
    print(f"{'='*72}")
    hdr = f"{'區域':<15}{'SR(ACT)':>9}{'n':>5}{'avg步':>7}"
    if o:
        hdr += f"{'SR(oracle)':>12}{'gap':>8}"
    print(hdr + "   解讀")
    for r in REGIONS:
        s = a[r]
        line = f"{r:<15}{s['sr']*100:>7.0f}%{s['n']:>5}{s['avg']:>7.0f}"
        if o:
            gap = (o[r]['sr'] - s['sr']) * 100
            line += f"{o[r]['sr']*100:>10.0f}%{gap:>6.0f}pp"
        print(line + f"   {REGION_DESC[r]}")
    print(f"{'-'*72}")
    print(f"整體 SR(ACT) = {act['ok'].mean()*100:.0f}%  (n={len(act['ok'])})")
    # 一句話結論
    if o:
        print("\n解讀指引：")
        print("  • A→B 的 SR 落差 ＝ 純空間泛化代價（物理難度沒變）。")
        print("  • C 區若 oracle 也低 → 該區物理極限，ACT 失敗非泛化問題；")
        print("    oracle 高、ACT 低 → 真正的泛化 gap（policy 沒學到靠牆的精確操作）。")
    print(f"{'='*72}\n")


def _binned_sr(y, ok, edges):
    cx, sr, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y >= lo) & (y < hi)
        if m.sum() >= 3:                     # 至少 3 集才畫，避免單點雜訊
            cx.append((lo + hi) / 2); sr.append(ok[m].mean()); ns.append(int(m.sum()))
    return np.array(cx), np.array(sr), ns


def plot(act: dict, orc: dict | None, out: str, oracle_label: str = "SM oracle") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError:
        print("[eval_ood] ⚠️ 無 matplotlib → 跳過繪圖（文字報告已輸出）。"
              "請在有 matplotlib 的 env 跑（如 isaaclab），或 pip install matplotlib。")
        return

    a = per_region(act)
    o = per_region(orc) if orc else None
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.2))

    # ── 左：分區 SR bar ───────────────────────────────────────────────────────
    xs = np.arange(len(REGIONS))
    w = 0.38 if o else 0.6
    bars_a = ax1.bar(xs - (w/2 if o else 0), [a[r]['sr']*100 for r in REGIONS], w,
                     color=[REGION_COLOR[r] for r in REGIONS], label="ACT", edgecolor="black", linewidth=0.6)
    for r, b in zip(REGIONS, bars_a):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1.5, f"{a[r]['sr']*100:.0f}%\nn={a[r]['n']}",
                 ha="center", va="bottom", fontsize=8)
    if o:
        bars_o = ax1.bar(xs + w/2, [o[r]['sr']*100 for r in REGIONS], w,
                         color="lightgray", label=oracle_label, edgecolor="black", linewidth=0.6)
        for r, b in zip(REGIONS, bars_o):
            ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1.5, f"{o[r]['sr']*100:.0f}%",
                     ha="center", va="bottom", fontsize=8, color="dimgray")
    ax1.set_xticks(xs); ax1.set_xticklabels([REGION_EN[r] for r in REGIONS])
    ax1.set_ylabel("success rate (%)"); ax1.set_ylim(0, 109)
    ax1.set_title("Success rate by region")
    ax1.legend(loc="upper right", fontsize=8); ax1.grid(axis="y", alpha=0.3)

    # ── 右：SR vs cube init-y（離牆距離）曲線 ──────────────────────────────────
    edges = np.arange(SAFE_Y[0], SAFE_Y[1] + 0.001, 0.025)
    cx, sr, ns = _binned_sr(act["y"], act["ok"], edges)
    ax2.plot(cx, sr*100, "-o", color="#1f4e8c", label="ACT", markersize=5)
    if orc:
        ocx, osr, _ = _binned_sr(orc["y"], orc["ok"], edges)
        ax2.plot(ocx, osr*100, "--s", color="gray", label=oracle_label, markersize=4)
    ax2.axvspan(TRAIN_Y[0], TRAIN_Y[1], color="#3a7d44", alpha=0.12, label="training range")
    ax2.axvline(TRAIN_Y[0], color="#3a7d44", ls=":", lw=1)
    ax2.annotate("← toward wall (y=0)", xy=(SAFE_Y[0], 5), fontsize=8, color="#c0392b")
    ax2.set_xlabel("cube init y  (smaller = closer to wall)")
    ax2.set_ylabel("success rate (%)"); ax2.set_ylim(0, 109)
    ax2.set_title("Success rate vs init position (distance to wall)")
    ax2.legend(loc="lower right", fontsize=8); ax2.grid(alpha=0.3)

    # ── 第三：top-down 起始位置圖（o=成功, x=失敗）+ 牆 / base / 目標 / 訓練範圍框 ──
    ok = act["ok"]
    ax3.scatter(act["x"][ok],  act["y"][ok],  marker="o", facecolors="none",
                edgecolors="#2e7d32", s=42, linewidths=1.3, label="success (o)")
    ax3.scatter(act["x"][~ok], act["y"][~ok], marker="x", color="#c0392b",
                s=44, linewidths=1.6, label="fail (x)")
    ax3.plot(WALL_X, [0.0, 0.0], color="black", lw=5, solid_capstyle="butt", label="barrier wall (y=0)")
    ax3.scatter(*BASE, marker="s", color="navy", s=85, zorder=5)
    ax3.annotate("base", BASE, textcoords="offset points", xytext=(7, 4), fontsize=8, color="navy")
    ax3.scatter(*PLACE_TARGET, marker="*", color="goldenrod", s=190, zorder=5,
                edgecolors="black", linewidths=0.5, label="place target")
    ax3.add_patch(Rectangle((TRAIN_X[0], TRAIN_Y[0]), TRAIN_X[1]-TRAIN_X[0], TRAIN_Y[1]-TRAIN_Y[0],
                            fill=False, ls="--", ec="#3a7d44", lw=1.3, label="training range"))
    ax3.set_xlabel("init x  (depth, m)"); ax3.set_ylabel("init y  (lateral, m)")
    ax3.set_title("Top-down init map — ACT  (o=success, x=fail)")
    ax3.set_aspect("equal", adjustable="box"); ax3.grid(alpha=0.3)
    ax3.legend(loc="upper left", fontsize=7, framealpha=0.9)

    fig.suptitle("Barrier ACT — OOD spatial generalization", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[eval_ood] 圖已存：{out}")


def main():
    p = argparse.ArgumentParser(description="分區 OOD 泛化分析 + plot（barrier）")
    p.add_argument("act_json", help="ACT 的 eval JSON（含 init_pos）")
    p.add_argument("--oracle", default=None, help="（選用）oracle baseline 的 eval JSON → 算泛化 gap、疊圖")
    p.add_argument("--out", default="_out/eval/img/ood_report_v1.png", help="輸出圖檔路徑")
    p.add_argument("--oracle_label", default="SM oracle", help="oracle 圖例標籤（如 'SM oracle (noisy pose)' / '(GT pose)'）")
    args = p.parse_args()

    act = load(args.act_json)
    orc = load(args.oracle) if args.oracle else None
    print_report(act, orc)
    plot(act, orc, args.out, oracle_label=args.oracle_label)


if __name__ == "__main__":
    main()
