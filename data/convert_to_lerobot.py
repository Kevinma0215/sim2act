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
#       --input  datasets/franka_pick_demos.hdf5 \
#       --output datasets/lerobot/frank_pick_place \
#       --fps    30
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
# Isaac Lab HDF5 的 obs key → LeRobot obs feature name
OBS_STATE_KEYS = ["joint_pos", "joint_vel", "object_pos", "object_quat"]
OBS_IMAGE_KEYS = {
    "rgb_overhead": "observation.images.overhead",
    "rgb_wrist":    "observation.images.wrist",
}

TASK_NAME = "pick_and_place"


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
def convert(input_hdf5: str, output_dir: str, fps: int = 30, use_videos: bool = True):
    """轉換 Isaac Lab HDF5 → LeRobot v3.0 格式（使用 LeRobot API）。

    Args:
        input_hdf5:  輸入 HDF5 路徑（RecorderManager 輸出）
        output_dir:  輸出目錄（不可已存在）
        fps:         video/parquet 幀率（應與 env decimation 一致）
        use_videos:  True = 編碼 MP4；False = 跳過影像（快速測試用）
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

        # ── 讀第一個 episode 推斷維度 ─────────────────────────────────────────
        first_demo = read_hdf5_demo(data_grp, demo_names[0])
        obs_state_parts = [
            first_demo["obs"][key]
            for key in OBS_STATE_KEYS
            if key in first_demo.get("obs", {})
        ]
        obs_state_dim = sum(p.shape[1] for p in obs_state_parts) if obs_state_parts else 1
        action_dim    = first_demo["actions"].shape[1] if "actions" in first_demo else 8

        # ── Features spec（不含 DEFAULT_FEATURES，API 自動加入）──────────────
        # DEFAULT_FEATURES = timestamp, frame_index, episode_index, index, task_index
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (obs_state_dim,),
                "names": (
                    [f"joint_pos_{i}"   for i in range(9)] +
                    [f"joint_vel_{i}"   for i in range(9)] +
                    [f"object_pos_{i}"  for i in range(3)] +
                    [f"object_quat_{i}" for i in range(4)]
                )[:obs_state_dim],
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

        # ── 建立 LeRobot v3.0 dataset ─────────────────────────────────────────
        dataset = LeRobotDataset.create(
            repo_id=output_dir.name,   # 用資料夾名稱作為 repo_id（僅 metadata 用）
            fps=fps,
            robot_type="franka",
            features=features,
            root=output_dir,           # root = 資料集本身的路徑（v3.0 語意）
            use_videos=use_videos,
        )

        # ── 逐 episode 轉換 ───────────────────────────────────────────────────
        for ep_idx, demo_name in enumerate(demo_names):
            demo = read_hdf5_demo(data_grp, demo_name)
            T    = demo["num_samples"]

            if T == 0:
                print(f"  [skip] {demo_name}: empty episode")
                continue

            obs_state_parts = [
                demo["obs"][key]
                for key in OBS_STATE_KEYS
                if key in demo.get("obs", {})
            ]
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
                    "task":              TASK_NAME,   # v3.0 必須：每 frame 附帶 task
                }
                if use_videos:
                    for obs_key, lerobot_key in OBS_IMAGE_KEYS.items():
                        if obs_key in demo.get("obs", {}):
                            frame[lerobot_key] = demo["obs"][obs_key][t]  # (H, W, C) uint8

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
    parser.add_argument("--input",    type=str, required=True, help="Input HDF5 path")
    parser.add_argument("--output",   type=str, required=True, help="Output LeRobot directory")
    parser.add_argument("--fps",      type=int, default=30,    help="Dataset FPS")
    parser.add_argument("--no_video", action="store_true",     help="Skip video encoding (faster debug)")
    args = parser.parse_args()

    convert(
        input_hdf5 = args.input,
        output_dir = args.output,
        fps        = args.fps,
        use_videos = not args.no_video,
    )
