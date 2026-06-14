# tools/check_push_demos.py
#
# 批次掃描 push demo（純讀 HDF5，免開 sim），自動標記「疑似壞掉」的 demo，
# 方便在訓 ACT 前篩掉低品質示範。檢查項：
#   - NOT_SUCCESS   success 旗標為 False
#   - TOO_LONG      步數過長（絕對門檻 或 > 中位數×倍率）
#   - BOX2_FAR      box2 最終離桌角太遠
#   - NOT_CHAINED   結尾 box1 沒貼著 box2（非鏈式推 / box1 中途丟失）
#   - CURVED        box2 推進路徑偏離「起點→桌角」直線太多（推得歪）
#
# 用法：
#   python tools/check_push_demos.py --dataset _out/datasets/franka_push_rl_demos/dataset.hdf5
#   python tools/check_push_demos.py --bad_only        # 只列出被標記的
#   python tools/check_push_demos.py --list_bad        # 印出壞 demo 的 index 清單（方便後續排除）

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser(description="Batch quality scan of push demos")
parser.add_argument("--dataset", type=str, default="_out/datasets/franka_push_rl_demos/dataset.hdf5")
parser.add_argument("--corner", type=str, default="0.65,0.30")
# 門檻（可調）
parser.add_argument("--far_thresh", type=float, default=0.08, help="box2 最終距角上限 (m)")
parser.add_argument("--gap_thresh", type=float, default=0.15, help="結尾 box1-box2 間距上限 (m)")
parser.add_argument("--curved_thresh", type=float, default=0.06, help="box2 路徑偏離直線上限 (m)")
parser.add_argument("--arm_box2_thresh", type=float, default=0.04,
                    help="EE 最接近 box2 的距離下限 (m)；更近視為『手臂直推 box2』壞 demo")
parser.add_argument("--long_abs", type=int, default=150, help="步數絕對上限")
parser.add_argument("--long_factor", type=float, default=1.8, help="步數 > 中位數×此倍率 也算過長")
parser.add_argument("--bad_only", action="store_true", help="只印被標記的 demo")
parser.add_argument("--list_bad", action="store_true", help="最後印出壞 demo index 清單")
args = parser.parse_args()


def box2_path_deviation(box2_xy: np.ndarray, corner: np.ndarray) -> float:
    """box2 路徑對『起點→桌角』直線的最大垂直偏離。"""
    p0 = box2_xy[0]
    d = corner - p0
    n = np.linalg.norm(d)
    if n < 1e-6:
        return 0.0
    d = d / n
    rel = box2_xy - p0
    along = rel @ d
    proj = p0 + np.outer(along, d)
    return float(np.linalg.norm(box2_xy - proj, axis=1).max())


def main():
    corner = np.array([float(x) for x in args.corner.split(",")])
    f = h5py.File(args.dataset, "r")
    data = f["data"]
    names = sorted(data.keys(), key=lambda s: int(s.split("_")[1]))

    # 先收集步數以算中位數
    lengths = np.array([data[n]["actions"].shape[0] for n in names])
    med_len = float(np.median(lengths))
    long_thresh = max(args.long_abs, args.long_factor * med_len)

    rows, bad_idx = [], []
    for n in names:
        g = data[n]
        act = g["actions"][:]              # (T,8) IK-Abs；前 2 維 = EE 目標 xy（root≈env-local）
        T = act.shape[0]
        success = bool(g.attrs.get("success", False))
        box1 = g["obs"]["object_pos"][:, :2]
        box2 = g["obs"]["object2_pos"][:, :2]
        # EE 位置：優先用真實 ee_pos（與收集閘門同訊號）；舊資料無此欄則退回 action 目標代理
        if "ee_pos" in g["obs"]:
            ee = g["obs"]["ee_pos"][:, :2]
        else:
            ee = act[:, :2]                # 命令代理（較激進，可能誤報）
        box2_far = float(np.linalg.norm(box2[-1] - corner))
        gap = float(np.linalg.norm(box1[-1] - box2[-1]))
        dev = box2_path_deviation(box2, corner)
        # 全程 EE 最接近 box2 的距離：太近代表手臂可能直接戳到 box2（非鏈式 → 壞 demo）
        min_ee_box2 = float(np.linalg.norm(ee - box2, axis=1).min())

        flags = []
        if not success:           flags.append("NOT_SUCCESS")
        if T > long_thresh:       flags.append("TOO_LONG")
        if box2_far > args.far_thresh:    flags.append("BOX2_FAR")
        if gap > args.gap_thresh:         flags.append("NOT_CHAINED")
        if dev > args.curved_thresh:      flags.append("CURVED")
        if min_ee_box2 < args.arm_box2_thresh:  flags.append("ARM_HIT_BOX2")

        idx = int(n.split("_")[1])
        if flags:
            bad_idx.append(idx)
        rows.append((idx, T, box2_far, gap, dev, min_ee_box2, success, flags))

    # 輸出
    print(f"[check] dataset: {args.dataset}")
    print(f"[check] {len(names)} demos | 步數 中位數={med_len:.0f} 範圍=[{lengths.min()},{lengths.max()}] "
          f"| TOO_LONG 門檻={long_thresh:.0f}")
    print(f"{'demo':>5} {'T':>4} {'box2→角':>8} {'b1-b2':>7} {'偏離':>6} {'EE→b2':>7}  flags")
    print("-" * 78)
    for idx, T, far, gap, dev, min_ee_box2, succ, flags in rows:
        if args.bad_only and not flags:
            continue
        mark = "  ".join(flags) if flags else "✅ ok"
        print(f"{idx:>5} {T:>4} {far:>8.3f} {gap:>7.3f} {dev:>6.3f} {min_ee_box2:>7.3f}  {mark}")

    print("-" * 70)
    n_bad = len(bad_idx)
    print(f"[check] 乾淨 {len(names)-n_bad} / 標記 {n_bad}")
    if n_bad:
        from collections import Counter
        c = Counter(fl for *_, fls in rows for fl in fls)
        print(f"[check] 各旗標計數: {dict(c)}")
    if args.list_bad and bad_idx:
        print(f"[check] 壞 demo index: {bad_idx}")
    f.close()


if __name__ == "__main__":
    main()
