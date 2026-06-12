#!/usr/bin/env python3
# data/convert_to_lerobot.py
# Part 2: Demo Pipeline（2026-06-10）
#
# 將 RecorderManager 輸出的 HDF5 轉換為 LeRobot v2.0 格式。
#
# LeRobot v2.0 目錄結構：
#   output_dir/
#   ├── meta/
#   │   ├── info.json       # 資料集描述（fps, features, splits...）
#   │   ├── episodes.jsonl  # 每個 episode 的 metadata（長度、index...）
#   │   └── stats.json      # action/state 的 min/max/mean/std
#   ├── data/
#   │   └── chunk-000/
#   │       ├── episode_000000.parquet  # 每個 episode 的 state/action 資料
#   │       └── ...
#   └── videos/
#       └── chunk-000/
#           ├── observation.images.overhead/
#           │   ├── episode_000000.mp4
#           │   └── ...
#           └── observation.images.wrist/
#               ├── episode_000000.mp4
#               └── ...
#
# 使用方式：
#   python data/convert_to_lerobot.py \
#       --input  datasets/franka_pick_demos.hdf5 \
#       --output datasets/lerobot/franka_pick \
#       --fps    30
#
# 相依套件：
#   pip install h5py numpy pandas pyarrow imageio[ffmpeg]

import argparse
import json
import os
import shutil
from pathlib import Path


class _NumpyEncoder(json.JSONEncoder):
    """讓 json.dumps / json.dump 能處理 numpy scalar 與 ndarray。"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

import h5py
import numpy as np
import pandas as pd


# ── 常數 ──────────────────────────────────────────────────────────────────────
# Isaac Lab HDF5 的 obs key → LeRobot obs feature name
OBS_STATE_KEYS = ["joint_pos", "joint_vel", "object_pos", "object_quat"]
OBS_IMAGE_KEYS = {
    "rgb_overhead": "observation.images.overhead",
    "rgb_wrist":    "observation.images.wrist",
}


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

    # 讀取 obs（nested group → flat dict with "/" keys）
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


def encode_video(frames: np.ndarray, output_path: str, fps: int = 30):
    """將 (T, H, W, C) uint8 numpy array 編碼為 MP4。

    依賴：imageio[ffmpeg]
    安裝：pip install imageio[ffmpeg]
    """
    try:
        import imageio
    except ImportError:
        raise ImportError(
            "imageio is required for video encoding. "
            "Install with: pip install imageio[ffmpeg]"
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 確保 RGB（strip alpha if 4-channel）
    if frames.ndim == 4 and frames.shape[-1] == 4:
        frames = frames[..., :3]

    writer = imageio.get_writer(
        output_path, fps=fps, codec="libx264",
        quality=8, pixelformat="yuv420p",
        output_params=["-crf", "18"]
    )
    for frame in frames:
        writer.append_data(frame.astype(np.uint8))
    writer.close()


def compute_stats(values: list[np.ndarray]) -> dict:
    """計算 min/max/mean/std，LeRobot stats.json 格式。"""
    all_data = np.concatenate(values, axis=0)  # (N_total, dim)
    return {
        "min":  all_data.min(axis=0).tolist(),
        "max":  all_data.max(axis=0).tolist(),
        "mean": all_data.mean(axis=0).tolist(),
        "std":  all_data.std(axis=0).tolist(),
    }


# ── 主函數 ────────────────────────────────────────────────────────────────────
def convert(input_hdf5: str, output_dir: str, fps: int = 30, encode_videos: bool = True):
    """轉換 Isaac Lab HDF5 → LeRobot v2.0 格式。

    Args:
        input_hdf5:    輸入 HDF5 路徑（RecorderManager 輸出）
        output_dir:    輸出目錄（LeRobot 格式）
        fps:           video/parquet 幀率（應與 env decimation 一致）
        encode_videos: 是否編碼 MP4（需要 imageio[ffmpeg]）
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        print(f"[warn] 輸出目錄已存在，將覆蓋：{output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    # 建立子目錄
    meta_dir  = output_dir / "meta"
    data_dir  = output_dir / "data" / "chunk-000"
    video_dir = output_dir / "videos" / "chunk-000"
    meta_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    if encode_videos:
        for lerobot_key in OBS_IMAGE_KEYS.values():
            (video_dir / lerobot_key).mkdir(parents=True)

    # ── 讀取 HDF5 ─────────────────────────────────────────────────────────────
    with h5py.File(input_hdf5, "r") as f:
        data_grp = f["data"]
        demo_names = sorted(data_grp.keys())  # ["demo_0", "demo_1", ...]
        n_episodes = len(demo_names)
        print(f"[convert] 讀取 {n_episodes} 個 episodes from {input_hdf5}")

        # 收集統計用資料
        all_actions    = []
        all_obs_states = []

        # ── 逐 episode 轉換 ───────────────────────────────────────────────────
        episodes_meta = []
        global_frame_index = 0

        for ep_idx, demo_name in enumerate(demo_names):
            demo = read_hdf5_demo(data_grp, demo_name)
            T    = demo["num_samples"]

            if T == 0:
                print(f"  [skip] {demo_name}: empty episode")
                continue

            # ── 組合 observation.state（flat concatenation）────────────────
            obs_state_parts = []
            for key in OBS_STATE_KEYS:
                if key in demo.get("obs", {}):
                    obs_state_parts.append(demo["obs"][key])  # (T, dim_k)
            obs_state = np.concatenate(obs_state_parts, axis=1) if obs_state_parts else \
                        np.zeros((T, 1), dtype=np.float32)      # fallback

            # ── 組合 action ───────────────────────────────────────────────────
            actions = demo.get("actions", np.zeros((T, 8), dtype=np.float32))  # (T, 8)

            # ── 寫入 Parquet ──────────────────────────────────────────────────
            timestamps  = np.arange(T, dtype=np.float32) / fps
            frame_idxs  = np.arange(T, dtype=np.int64)
            global_idxs = np.arange(global_frame_index, global_frame_index + T, dtype=np.int64)

            parquet_data = {
                "observation.state": [obs_state[t].tolist() for t in range(T)],
                "action":            [actions[t].tolist() for t in range(T)],
                "timestamp":         timestamps.tolist(),
                "frame_index":       frame_idxs.tolist(),
                "episode_index":     [ep_idx] * T,
                "index":             global_idxs.tolist(),
                "next.done":         [False] * (T - 1) + [True],
                "next.reward":       [0.0] * (T - 1) + [1.0 if demo["success"] else 0.0],
            }

            # 加入 video 欄位（只存相對路徑，實際影像在 videos/ 目錄）
            if encode_videos:
                for obs_key, lerobot_key in OBS_IMAGE_KEYS.items():
                    video_fname = f"episode_{ep_idx:06d}.mp4"
                    parquet_data[lerobot_key] = [
                        {"path": f"videos/chunk-000/{lerobot_key}/{video_fname}",
                         "timestamp": timestamps[t]}
                        for t in range(T)
                    ]

            df = pd.DataFrame(parquet_data)
            df.to_parquet(data_dir / f"episode_{ep_idx:06d}.parquet", index=False)

            # ── 編碼 MP4 ──────────────────────────────────────────────────────
            if encode_videos:
                for obs_key, lerobot_key in OBS_IMAGE_KEYS.items():
                    if obs_key in demo.get("obs", {}):
                        frames = demo["obs"][obs_key]  # (T, H, W, C)
                        video_path = str(video_dir / lerobot_key / f"episode_{ep_idx:06d}.mp4")
                        encode_video(frames, video_path, fps=fps)

            # ── 統計資料 ──────────────────────────────────────────────────────
            all_actions.append(actions)
            all_obs_states.append(obs_state)

            global_frame_index += T
            episodes_meta.append({
                "episode_index": ep_idx,
                "tasks":         ["pick_and_place"],
                "length":        T,
            })

            print(f"  [ep {ep_idx:4d}] {demo_name}: T={T}, success={demo['success']}")

    # ── 寫入 meta/episodes.jsonl ──────────────────────────────────────────────
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep_meta in episodes_meta:
            f.write(json.dumps(ep_meta, cls=_NumpyEncoder) + "\n")

    # ── 計算並寫入 meta/stats.json ────────────────────────────────────────────
    stats = {}
    if all_actions:
        stats["action"]            = compute_stats(all_actions)
        stats["observation.state"] = compute_stats(all_obs_states)
    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, cls=_NumpyEncoder)

    # ── 寫入 meta/info.json ───────────────────────────────────────────────────
    # 計算 obs_state_dim（從第一個 episode 推斷）
    obs_state_dim = all_obs_states[0].shape[1] if all_obs_states else 0
    action_dim    = all_actions[0].shape[1]    if all_actions else 8

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": [obs_state_dim],
            "names": (
                [f"joint_pos_{i}"  for i in range(9)] +
                [f"joint_vel_{i}"  for i in range(9)] +
                [f"object_pos_{i}" for i in range(3)] +
                [f"object_quat_{i}"for i in range(4)]
            )[:obs_state_dim],
        },
        "action": {
            "dtype": "float32",
            "shape": [action_dim],
            "names": [f"panda_joint_{i}" for i in range(7)] + ["gripper"],
        },
        "timestamp":     {"dtype": "float32", "shape": [1]},
        "frame_index":   {"dtype": "int64",   "shape": [1]},
        "episode_index": {"dtype": "int64",   "shape": [1]},
        "index":         {"dtype": "int64",   "shape": [1]},
        "next.done":     {"dtype": "bool",    "shape": [1]},
        "next.reward":   {"dtype": "float32", "shape": [1]},
    }
    if encode_videos:
        for lerobot_key in OBS_IMAGE_KEYS.values():
            features[lerobot_key] = {
                "dtype":   "video",
                "shape":   [224, 224, 3],
                "names":   ["height", "width", "channel"],
                "info": {
                    "video.fps":          fps,
                    "video.codec":        "av1",
                    "video.pix_fmt":      "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio":          False,
                },
            }

    n_ep = len(episodes_meta)
    info = {
        "codebase_version": "v2.0",
        "robot_type":       "franka",
        "total_episodes":   n_ep,
        "total_frames":     global_frame_index,
        "total_tasks":      1,
        "total_videos":     n_ep * len(OBS_IMAGE_KEYS) if encode_videos else 0,
        "total_chunks":     1,
        "chunks_size":      n_ep,
        "fps":              fps,
        "splits":           {"train": f"0:{n_ep}"},
        "data_path":        "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
        "video_path":       "videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features":         features,
    }
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2, cls=_NumpyEncoder)

    print(f"\n[convert] 完成！")
    print(f"  Episodes: {n_ep}")
    print(f"  Total frames: {global_frame_index}")
    print(f"  Output: {output_dir}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Isaac Lab HDF5 → LeRobot v2.0 format")
    parser.add_argument("--input",         type=str, required=True, help="Input HDF5 path")
    parser.add_argument("--output",        type=str, required=True, help="Output LeRobot directory")
    parser.add_argument("--fps",           type=int, default=30,    help="Dataset FPS")
    parser.add_argument("--no_video",      action="store_true",     help="Skip MP4 encoding (faster, no imageio needed)")
    args = parser.parse_args()

    convert(
        input_hdf5    = args.input,
        output_dir    = args.output,
        fps           = args.fps,
        encode_videos = not args.no_video,
    )
