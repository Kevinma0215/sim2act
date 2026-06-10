# scripts/run_env.py
"""最小可執行場景測試"""

import argparse
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from isaaclab.app import AppLauncher

# AppLauncher 必須在所有 isaac import 之前初始化
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--save_images", action="store_true", help="每 60 步存一次相機影像與點雲")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

# 以下 import 在 AppLauncher 初始化後才能執行
import cv2
import numpy as np
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.sensors.camera.utils import create_pointcloud_from_depth
from envs.franka_pick_env import FrankaPickSceneCfg, sim_cfg


def save_debug_images(scene, step: int, out_dir: str = "debug_images"):
    """存 overhead 和 wrist 的 RGB + depth 圖"""
    os.makedirs(out_dir, exist_ok=True)

    overhead_cam = scene["overhead_camera"]
    wrist_cam    = scene["wrist_camera"]

    for cam_name, cam in [("overhead", overhead_cam), ("wrist", wrist_cam)]:
        # RGB：(num_envs, H, W, 3) → 取第 0 env
        rgb = cam.data.output["rgb"][0].cpu().numpy()  # (H, W, 3) RGB
        cv2.imwrite(f"{out_dir}/{cam_name}_rgb_{step:04d}.png",
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        # Depth：彩色 colormap
        depth = cam.data.output["distance_to_image_plane"][0, :, :, 0].cpu().numpy()
        depth_valid = depth[np.isfinite(depth)]
        if depth_valid.size > 0:
            d_min, d_max = depth_valid.min(), depth_valid.max()
            depth_norm = np.clip((depth - d_min) / (d_max - d_min + 1e-6), 0, 1)
        else:
            depth_norm = np.zeros_like(depth)
        depth_colored = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cv2.imwrite(f"{out_dir}/{cam_name}_depth_{step:04d}.png", depth_colored)

    print(f"[step {step}] 已存圖到 {out_dir}/")


def compute_pointcloud(scene, cam_name: str = "overhead_camera") -> torch.Tensor:
    """
    將 depth image 轉成相機座標系點雲。
    Note: pos_w / quat_w_ros 在此版本 Isaac Lab 有 NaN 問題，
          暫時使用相機座標系（不做世界座標轉換），視覺化仍有效。
    Returns:
        points: (N, 3) torch.Tensor，相機座標系，已去除無效點
    """
    cam = scene[cam_name]
    K     = cam.data.intrinsic_matrices[0]                              # (3, 3)
    depth = cam.data.output["distance_to_image_plane"][0, :, :, 0]     # (H, W)

    points = create_pointcloud_from_depth(
        intrinsic_matrix=K,
        depth=depth,
        # position / orientation 省略 → 輸出相機座標系點雲
        device=depth.device,
    )  # (N, 3)
    return points


def main():
    sim = SimulationContext(sim_cfg)
    scene_cfg = FrankaPickSceneCfg(num_envs=args.num_envs, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    print("[INFO] Scene setup complete!")
    print(f"  Robot joints: {scene['robot'].num_joints}")
    print(f"  Object pos:   {scene['object'].data.root_pos_w}")

    step = 0
    while sim_app.is_running():
        scene["robot"].set_joint_position_target(
            scene["robot"].data.default_joint_pos.clone()
        )
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

        if step == 0:
            rgb = scene["overhead_camera"].data.output["rgb"]
            dep = scene["overhead_camera"].data.output["distance_to_image_plane"]
            print(f"[INFO] overhead rgb: {rgb.shape}, depth: {dep.shape}")
            print(f"[INFO] wrist    rgb: {scene['wrist_camera'].data.output['rgb'].shape}")


        if args.save_images and step % 60 == 0:
            save_debug_images(scene, step)

            # 點雲（step 0 可能是空的，RTX 暖機需要幾步）
            pts = compute_pointcloud(scene, "overhead_camera")
            if pts.numel() == 0:
                print(f"[step {step}] 點雲為空（RTX 暖機中，請稍候）")
            else:
                print(f"[step {step}] overhead 點雲: {pts.shape}, "
                      f"Z range: [{pts[:, 2].min():.3f}, {pts[:, 2].max():.3f}] m")
                np.save(f"debug_images/overhead_pcd_{step:04d}.npy", pts.cpu().numpy())

        step += 1


if __name__ == "__main__":
    main()
    sim_app.close()
