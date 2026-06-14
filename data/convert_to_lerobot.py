#!/usr/bin/env python3
# data/convert_to_lerobot.py
# Part 2: Demo Pipeline
#
# 將 RecorderManager 輸出的 HDF5 轉換為 LeRobot v3.0 格式。
# (Updated for LeRobot 0.5.x / codebase v3.0)
#
# LeRobot v3.0 目錄結構（由 API 自動生成）：
#   output_dir/
#   ├── meta/
#   │   ├── info.json
#   │   ├── tasks.parquet
#   │   ├── episodes/chunk-000/file_000000.parquet
#   │   └── (episodes_stats 由 finalize 寫入)
#   ├── data/
#   │   └── chunk-000/file_000000.parquet
#   └── videos/
#       └── chunk-000/
#           ├── observation.images.overhead/
#           └── observation.images.wrist/
#
# 使用方式：
#   python data/convert_to_lerobot.py \
#       --input  _out/datasets/franka_pick_demos/dataset.hdf5 \
#       --output _out/datasets/lerobot/franka_pick_place
#   # fps 預設讀 HDF5 的 fps attr（collect 寫入＝實際控制頻率 50）；舊集無此 attr 會 fallback 30 並警告
#
# 相依套件（在 lerobot conda env 中執行）：
#   pip install h5py

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset


# ── 常數 ──────────────────────────────────────────────────────────────────────
# Isaac Lab HDF5 的 obs key → LeRobot observation.state（依此順序串接，存在才納入）
# 低維 proprioception + object state + Goal 5 多模態（torque / 接觸力）
OBS_STATE_KEYS = [
    "joint_pos", "joint_vel", "joint_torque",
    "object_pos", "object_quat",
    "object2_pos", "object2_quat",          # push 任務的第二顆方塊（若存在）
    "contact_lfinger", "contact_rfinger",   # Goal 5：tactile
    # 註：IMU 已依設計決策 D4 移除（固定基座下屬冗餘感測）
]
OBS_IMAGE_KEYS = {
    "rgb_overhead": "observation.images.overhead",
    "rgb_wrist":    "observation.images.wrist",
}
# Goal 5：深度（float32 公尺）→ 正規化成 uint8 三通道存成 video（HDF5 內仍保留無損原始值）
DEPTH_KEY        = "depth_overhead"
DEPTH_LEROBOT    = "observation.images.depth"
DEPTH_MAX_RANGE  = 2.0   # 公尺，clamp 上限（桌面俯視深度約 1.0–1.5m）

DEFAULT_TASK_NAME = "pick_and_place"


def _present_state_keys(obs: dict) -> list[str]:
    """回傳 obs 中實際存在、且屬於 state 的 key（維持 OBS_STATE_KEYS 的順序）。"""
    return [k for k in OBS_STATE_KEYS if k in obs]


def _depth_to_uint8(depth: np.ndarray) -> np.ndarray:
    """(H,W,1 或 H,W) float32 公尺 → (H,W,3) uint8 可視化深度。"""
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    d = np.nan_to_num(d, nan=DEPTH_MAX_RANGE, posinf=DEPTH_MAX_RANGE, neginf=0.0)
    d = np.clip(d, 0.0, DEPTH_MAX_RANGE) / DEPTH_MAX_RANGE      # → [0,1]
    u8 = (d * 255.0).astype(np.uint8)
    return np.repeat(u8[..., None], 3, axis=-1)                  # (H,W,3)


# ── 工具函數 ──────────────────────────────────────────────────────────────────
def read_hdf5_demo(h5_data_group, demo_name: str) -> dict:
    """讀取單個 demo 的所有資料，回傳 numpy dict。"""
    demo_grp = h5_data_group[demo_name]

    result = {
        "num_samples": demo_grp.attrs.get("num_samples", 0),
        "success":     demo_grp.attrs.get("success", False),
    }

    # 讀取 actions
    if "actions" in demo_grp:
        result["actions"] = np.array(demo_grp["actions"])  # (T, 8)

    # 讀取 obs（nested group → flat dict）
    if "obs" in demo_grp:
        result["obs"] = {}
        def _read_group(grp, prefix=""):
            for key in grp:
                full_key = f"{prefix}/{key}" if prefix else key
                if isinstance(grp[key], h5py.Group):
                    _read_group(grp[key], full_key)
                else:
                    result["obs"][full_key] = np.array(grp[key])
        _read_group(demo_grp["obs"])

    return result


# ── 主函數 ────────────────────────────────────────────────────────────────────
def convert(
    input_hdf5: str,
    output_dir: str,
    fps: int | None = None,
    use_videos: bool = True,
    task_name: str = DEFAULT_TASK_NAME,
    robot_type: str = "franka",
    state_keys: list[str] | None = None,
    use_depth: bool = True,
    success_only: bool = True,
):
    """轉換 Isaac Lab HDF5 → LeRobot v3.0 格式（使用 LeRobot API）。

    Args:
        input_hdf5:  輸入 HDF5 路徑（RecorderManager 輸出）
        output_dir:  輸出目錄（不可已存在）
        fps:         video/parquet 幀率；None=讀 HDF5 的 fps attr（collect 寫入＝1/control_dt=50），讀不到 fallback 30
        use_videos:  True = 編碼 MP4；False = 跳過影像（快速測試用）
        task_name:   每個 frame 的語言任務字串（pick_place / push / barrier...）
        robot_type:  LeRobot metadata 的 robot_type 標籤
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        print(f"[warn] 輸出目錄已存在，刪除並重建：{output_dir}")
        shutil.rmtree(output_dir)

    with h5py.File(input_hdf5, "r") as f:
        data_grp   = f["data"]
        demo_names = sorted(data_grp.keys())  # ["demo_0", "demo_1", ...]
        n_episodes = len(demo_names)
        print(f"[convert] 讀取 {n_episodes} 個 episodes from {input_hdf5}")

        # ── 17-A：fps 預設讀 HDF5 attr（collect 寫入的實際控制頻率），讀不到才 fallback ──
        if fps is None:
            fps = int(data_grp.attrs.get("fps", 0)) or 0
            if fps:
                print(f"[convert] fps 讀自 HDF5 attrs = {fps}")
            else:
                fps = 30
                print("[convert] ⚠️ HDF5 無 fps attr（舊版 collect 收的）→ fallback fps=30；"
                      "建議用新版 collect 重收，或手動 --fps 指定實際控制頻率（本專案=50）。")

        # ── 讀第一個 episode 推斷維度 ─────────────────────────────────────────
        first_demo = read_hdf5_demo(data_grp, demo_names[0])
        first_obs  = first_demo.get("obs", {})
        # state 由實際存在的 key 依指定順序串接；預設用全集 OBS_STATE_KEYS，
        # 可用 --state-keys 收斂（例：lean = joint_pos,joint_vel，對齊 eval obs_adapter）。
        active_state_keys = state_keys or OBS_STATE_KEYS
        state_keys  = [k for k in active_state_keys if k in first_obs]
        state_names = [
            f"{k}_{i}" for k in state_keys for i in range(first_obs[k].shape[1])
        ]
        obs_state_dim = len(state_names) if state_names else 1
        action_dim    = first_demo["actions"].shape[1] if "actions" in first_demo else 8
        has_depth     = (DEPTH_KEY in first_obs) and use_depth
        print(f"[convert] state keys = {state_keys}  (dim={obs_state_dim})  depth={'on' if has_depth else 'off'}")

        # ── Features spec（不含 DEFAULT_FEATURES，API 自動加入）──────────────
        # DEFAULT_FEATURES = timestamp, frame_index, episode_index, index, task_index
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (obs_state_dim,),
                "names": state_names if state_names else ["state_0"],
            },
            "action": {
                "dtype": "float32",
                "shape": (action_dim,),
                "names": [f"panda_joint_{i}" for i in range(7)] + ["gripper"],
            },
        }
        if use_videos:
            for lerobot_key in OBS_IMAGE_KEYS.values():
                features[lerobot_key] = {
                    "dtype": "video",
                    "shape": (224, 224, 3),
                    "names": ["height", "width", "channel"],
                }
            if has_depth:
                features[DEPTH_LEROBOT] = {
                    "dtype": "video",
                    "shape": (224, 224, 3),
                    "names": ["height", "width", "channel"],
                }

        # ── 建立 LeRobot v3.0 dataset ─────────────────────────────────────────
        dataset = LeRobotDataset.create(
            repo_id=output_dir.name,   # 用資料夾名稱作為 repo_id（僅 metadata 用）
            fps=fps,
            robot_type=robot_type,
            features=features,
            root=output_dir,           # root = 資料集本身的路徑（v3.0 語意）
            use_videos=use_videos,
        )

        # ── 逐 episode 轉換 ───────────────────────────────────────────────────
        for ep_idx, demo_name in enumerate(demo_names):
            demo = read_hdf5_demo(data_grp, demo_name)
            T    = demo["num_samples"]

            # 17-D：預設只轉成功 demo（collect 為 EXPORT_SUCCEEDED_ONLY，現況全 True；防呆混合集）
            if success_only and not demo.get("success", False):
                print(f"  [skip] {demo_name}: success=False")
                continue

            if T == 0:
                print(f"  [skip] {demo_name}: empty episode")
                continue

            demo_obs = demo.get("obs", {})
            obs_state_parts = [demo_obs[key] for key in state_keys if key in demo_obs]
            obs_state = (
                np.concatenate(obs_state_parts, axis=1)
                if obs_state_parts
                else np.zeros((T, 1), dtype=np.float32)
            )
            actions = demo.get("actions", np.zeros((T, action_dim), dtype=np.float32))

            for t in range(T):
                frame: dict = {
                    "observation.state": obs_state[t].astype(np.float32),
                    "action":            actions[t].astype(np.float32),
                    "task":              task_name,   # v3.0 必須：每 frame 附帶 task
                }
                if use_videos:
                    for obs_key, lerobot_key in OBS_IMAGE_KEYS.items():
                        if obs_key in demo_obs:
                            frame[lerobot_key] = demo_obs[obs_key][t]  # (H, W, C) uint8
                    if has_depth and DEPTH_KEY in demo_obs:
                        frame[DEPTH_LEROBOT] = _depth_to_uint8(demo_obs[DEPTH_KEY][t])

                dataset.add_frame(frame)

            dataset.save_episode()   # v3.0：task 已在 add_frame 裡，不再傳參數
            print(f"  [ep {ep_idx:4d}] {demo_name}: T={T}, success={demo['success']}")

    # ── 結束：寫入 per-episode stats，關閉 writer ────────────────────────────
    dataset.finalize()   # v3.0：取代舊的 consolidate(run_compute_stats=True)

    print(f"\n[convert] 完成！")
    print(f"  Episodes : {n_episodes}")
    print(f"  Output   : {output_dir}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Isaac Lab HDF5 → LeRobot v3.0 format")
    parser.add_argument("--input",     type=str, required=True, help="Input HDF5 path")
    parser.add_argument("--output",    type=str, required=True, help="Output LeRobot directory")
    parser.add_argument("--fps",       type=int, default=None,
                        help="Dataset FPS；預設讀 HDF5 的 fps attr（collect 寫入的實際控制頻率，本專案=50），讀不到 fallback 30")
    parser.add_argument("--no_video",  action="store_true",     help="Skip video encoding (faster debug)")
    parser.add_argument("--task_name", type=str, default=DEFAULT_TASK_NAME, help="Per-frame language task string")
    parser.add_argument("--robot_type", type=str, default="franka", help="LeRobot robot_type metadata tag")
    parser.add_argument("--state_keys", type=str, default=None,
                        help="逗號分隔的 obs state key（依此順序串接）；預設全集。"
                             "lean 對齊 eval：--state_keys joint_pos,joint_vel")
    parser.add_argument("--no_depth", action="store_true",
                        help="不輸出 depth 影像（lean / 對齊 eval obs_adapter 時用）")
    parser.add_argument("--keep_failed", action="store_true",
                        help="保留非成功 demo（預設只轉 success=True；防呆混合集）")
    args = parser.parse_args()

    convert(
        input_hdf5 = args.input,
        output_dir = args.output,
        fps        = args.fps,
        use_videos = not args.no_video,
        task_name  = args.task_name,
        robot_type = args.robot_type,
        state_keys = [k.strip() for k in args.state_keys.split(",")] if args.state_keys else None,
        use_depth  = not args.no_depth,
        success_only = not args.keep_failed,
    )
