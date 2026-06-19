#!/usr/bin/env python3
# experiments/act_push_failure/act_camera_ablation.py
#
# ACT push 失效分析 —— 主診斷腳本（純資料集，不需 Isaac Sim）
# ============================================================================
# 一支腳本同時做兩個實驗，產出三段可寫進報告的證據：
#
#   (E1) Teacher-forcing replay：
#        取一條訓練 demo，逐幀把「recorded observation」餵進**和 eval 完全相同**的
#        ACTLocalWrapper（同一 ACTPolicy + pre/post processors），比較
#        模型預測 action vs demo 記錄 action 的 L1。
#          - 小  → 推論 pipeline 正確、模型有學會（排除版本/normalizer/欠訓/mean-collapse）
#          - 大  → 推論 pipeline 與訓練不一致
#
#   (E2) 逐相機影像 ablation：
#        對同一幀，分別把 overhead / wrist / 兩台 影像塗黑，量測預測位移。
#        → 看 policy 實際依賴哪一台相機。
#
# 用法（在 eval 用的 lerobot env，0.5.2）：
#   conda activate lerobot
#   python act_camera_ablation.py \
#       --dataset-root <PROJ>/_out/datasets/lerobot/franka_push_rl_v1 \
#       --model-path  <PROJ>/_out/act/act_franka_push_rl_v1_run_.../checkpoints/last/pretrained_model \
#       --episode 0 --tag push --out-dir results
#
# 會印出報告，並把彙總指標寫成 results/<tag>_summary.json（證據留檔）。

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def find_project_root(start: Path) -> Path:
    """向上找含 eval/vla_wrapper.py 的專案根（讓腳本可放在任意深度）。"""
    for p in [start, *start.parents]:
        if (p / "eval" / "vla_wrapper.py").exists():
            return p
    raise RuntimeError("找不到專案根（內含 eval/vla_wrapper.py）。請用 --proj-root 指定。")


def parse_args():
    p = argparse.ArgumentParser(description="ACT push 失效分析：teacher-forcing + 逐相機 ablation")
    p.add_argument("--dataset-root", required=True, help="LeRobot 資料集根目錄")
    p.add_argument("--model-path", required=True, help="ACT checkpoint 的 pretrained_model 目錄")
    p.add_argument("--repo-id", default=None, help="dataset.repo_id（預設取資料夾名）")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--state-keys", default="joint_pos,joint_vel")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--tag", default="run", help="輸出檔名前綴（如 push / barrier）")
    p.add_argument("--out-dir", default=None, help="彙總 JSON 輸出目錄（不給則不存）")
    p.add_argument("--proj-root", default=None, help="專案根（含 eval/）；不給則自動往上找")
    return p.parse_args()


def to_uint8_hwc(img: torch.Tensor) -> torch.Tensor:
    """LeRobot 影像 item (CHW float[0,1]) → (H,W,3) uint8，
    還原成 obs_adapter 在 eval 餵給 ACTLocalWrapper 的格式（wrapper 內會再 /255）。"""
    if img.dtype != torch.uint8:
        img = (img.clamp(0, 1) * 255.0).round().to(torch.uint8)
    if img.dim() == 3 and img.shape[0] == 3:
        img = img.permute(1, 2, 0).contiguous()
    return img


def episode_range(ds, episode: int):
    try:
        return (int(ds.episode_data_index["from"][episode]),
                int(ds.episode_data_index["to"][episode]))
    except Exception:
        ef = et = None
        for i in range(len(ds)):
            e = int(ds[i]["episode_index"])
            if e == episode and ef is None:
                ef = i
            elif ef is not None and e != episode:
                et = i
                break
        return ef, (et if et is not None else len(ds))


def main():
    args = parse_args()
    import sys
    proj = Path(args.proj_root).resolve() if args.proj_root else find_project_root(Path(__file__).resolve())
    sys.path.insert(0, str(proj))

    root = Path(args.dataset_root).resolve()
    repo_id = args.repo_id or root.name
    device = args.device if torch.cuda.is_available() else "cpu"

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    print(f"[{args.tag}] 載入資料集 {repo_id} @ {root}（video_backend=pyav）")
    try:
        ds = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    except TypeError:
        ds = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")

    ef, et = episode_range(ds, args.episode)
    idxs = list(range(ef, et))
    if args.max_frames:
        idxs = idxs[: args.max_frames]
    print(f"[{args.tag}] episode {args.episode}: frames [{ef}, {et}) 共 {len(idxs)} 幀")

    from eval.vla_wrapper import ACTLocalWrapper
    wrapper = ACTLocalWrapper(
        model_path=args.model_path, device=device,
        state_keys=tuple(k.strip() for k in args.state_keys.split(",")),
        n_action_steps=1,   # 逐幀 fresh 預測 → 純 teacher forcing
    )
    state_keys = [k.strip() for k in args.state_keys.split(",")]
    seg = {"joint_pos": 9, "joint_vel": 9}

    def predict(o):
        wrapper.reset()
        with torch.no_grad():
            return wrapper.predict_action(o).view(-1).float().cpu().numpy()

    rows = []
    for i in idxs:
        item = ds[i]
        state = item["observation.state"].float().view(-1)
        obs, off = {}, 0
        for k in state_keys:
            L = seg.get(k, 9)
            obs[k] = state[off:off + L].unsqueeze(0).to(device); off += L
        obs["rgb_overhead"] = to_uint8_hwc(item["observation.images.overhead"]).unsqueeze(0).to(device)
        obs["rgb_wrist"] = to_uint8_hwc(item["observation.images.wrist"]).unsqueeze(0).to(device)

        o_blk = dict(obs); o_blk["rgb_overhead"] = torch.zeros_like(obs["rgb_overhead"]); o_blk["rgb_wrist"] = torch.zeros_like(obs["rgb_wrist"])
        o_oh = dict(obs); o_oh["rgb_overhead"] = torch.zeros_like(obs["rgb_overhead"])
        o_wr = dict(obs); o_wr["rgb_wrist"] = torch.zeros_like(obs["rgb_wrist"])

        rows.append((
            int(item["frame_index"]),
            item["action"].view(-1).float().cpu().numpy(),
            predict(obs), predict(o_blk), predict(o_oh), predict(o_wr),
        ))

    recs = np.stack([r[1] for r in rows]); preds = np.stack([r[2] for r in rows])
    preds_blk = np.stack([r[3] for r in rows]); preds_oh = np.stack([r[4] for r in rows]); preds_wr = np.stack([r[5] for r in rows])
    l1 = np.abs(preds - recs)
    dim_names = ["x", "y", "z", "qw", "qx", "qy", "qz", "grip"]

    def dxy(a):
        return float(np.abs(a - preds)[:, :2].mean())

    summary = {
        "tag": args.tag, "repo_id": repo_id, "episode": args.episode,
        "n_frames": len(rows), "model_path": args.model_path,
        "E1_teacher_forcing": {
            "mean_l1_all": float(l1.mean()),
            "mean_l1_ee_xy": float(l1[:, :2].mean()),
            "per_dim_l1": {n: float(l1[:, d].mean()) for d, n in enumerate(dim_names)},
        },
        "E2_camera_ablation": {
            "normal_mean_xy": preds[:, :2].mean(axis=0).round(4).tolist(),
            "delta_black_both": dxy(preds_blk),
            "delta_black_overhead_only": dxy(preds_oh),
            "delta_black_wrist_only": dxy(preds_wr),
            "black_both_mean_xy": preds_blk[:, :2].mean(axis=0).round(4).tolist(),
            "black_wrist_mean_xy": preds_wr[:, :2].mean(axis=0).round(4).tolist(),
        },
    }

    # ── 報告輸出 ────────────────────────────────────────────────────────────────
    print("\n================ (E1) Teacher-Forcing ================")
    print(f"幀數={len(rows)}  整體 mean|pred-rec|={l1.mean():.4f}  EE xy={l1[:,:2].mean():.4f}")
    for d, name in enumerate(dim_names):
        print(f"  [{d}] {name:>4}: {l1[:,d].mean():.4f}  (rec {recs[:,d].min():.3f}~{recs[:,d].max():.3f})")
    print("\n================ (E2) 逐相機 ablation ================")
    print(f"  正常        : mean_xy={preds[:,:2].mean(axis=0).round(3).tolist()}")
    print(f"  只黑 overhead: |Δ|={dxy(preds_oh):.4f}   mean_xy={preds_oh[:,:2].mean(axis=0).round(3).tolist()}")
    print(f"  只黑 wrist   : |Δ|={dxy(preds_wr):.4f}   mean_xy={preds_wr[:,:2].mean(axis=0).round(3).tolist()}")
    print(f"  兩台全黑     : |Δ|={dxy(preds_blk):.4f}   mean_xy={preds_blk[:,:2].mean(axis=0).round(3).tolist()}")
    dep = "wrist" if dxy(preds_wr) > dxy(preds_oh) else "overhead"
    print(f"\n  → policy 主要依賴：【{dep}】相機")

    if args.out_dir:
        out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
        fp = out / f"{args.tag}_summary.json"
        fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"\n[{args.tag}] 彙總已寫入 {fp}")


if __name__ == "__main__":
    main()
