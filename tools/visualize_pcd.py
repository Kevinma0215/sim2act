# scripts/visualize_pcd.py
"""
Open3D 點雲視覺化工具
用法：
    python scripts/visualize_pcd.py                          # 看最新一筆
    python scripts/visualize_pcd.py --file debug_images/overhead_pcd_0000.npy
    python scripts/visualize_pcd.py --watch                  # 持續監看，存新檔自動更新
"""

import argparse
import glob
import os
import time

import numpy as np
import open3d as o3d


def load_pcd(path: str) -> o3d.geometry.PointCloud:
    pts = np.load(path)                          # (N, 3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def colorize_by_height(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """用 Z 高度著色：越高越紅，越低越藍"""
    pts = np.asarray(pcd.points)
    z = pts[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)  # [0, 1]
    # Turbo colormap 近似：低=藍, 中=綠, 高=紅
    colors = np.zeros((len(z_norm), 3))
    colors[:, 0] = np.clip(1.5 - abs(z_norm - 1.0) * 3, 0, 1)   # R
    colors[:, 1] = np.clip(1.5 - abs(z_norm - 0.5) * 3, 0, 1)   # G
    colors[:, 2] = np.clip(1.5 - abs(z_norm - 0.0) * 3, 0, 1)   # B
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def add_world_frame(size: float = 0.1) -> o3d.geometry.TriangleMesh:
    """加入世界座標軸（紅=X, 綠=Y, 藍=Z）"""
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)


def show_static(path: str):
    """一次性顯示單個點雲"""
    print(f"[INFO] 載入：{path}")
    pcd = load_pcd(path)
    print(f"[INFO] 點數：{len(pcd.points)}")

    pcd = colorize_by_height(pcd)
    frame = add_world_frame(size=0.1)

    o3d.visualization.draw_geometries(
        [pcd, frame],
        window_name=f"Point Cloud — {os.path.basename(path)}",
        width=1024, height=768,
        point_show_normal=False,
    )


def watch_mode(pattern: str = "debug_images/overhead_pcd_*.npy", interval: float = 1.0):
    """持續監看資料夾，有新檔自動更新視窗"""
    print(f"[INFO] 監看中：{pattern}（每 {interval}s 檢查一次，Ctrl+C 結束）")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Point Cloud — Watch Mode", width=1024, height=768)
    vis.add_geometry(add_world_frame(size=0.1))

    pcd = o3d.geometry.PointCloud()
    vis.add_geometry(pcd)

    last_file = None

    try:
        while True:
            files = sorted(glob.glob(pattern))
            if files:
                latest = files[-1]
                if latest != last_file:
                    pts = np.load(latest)
                    pcd.points = o3d.utility.Vector3dVector(pts)
                    colorize_by_height(pcd)
                    vis.update_geometry(pcd)
                    vis.reset_view_point(True)
                    last_file = latest
                    print(f"[UPDATE] {latest} — {len(pts)} 點")

            vis.poll_events()
            vis.update_renderer()
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        vis.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None,
                        help="指定 .npy 檔案路徑（預設：自動找最新）")
    parser.add_argument("--watch", action="store_true",
                        help="持續監看 debug_images/ 資料夾，有新檔自動更新")
    parser.add_argument("--pattern", type=str,
                        default="debug_images/overhead_pcd_*.npy",
                        help="watch 模式的搜尋 pattern")
    args = parser.parse_args()

    if args.watch:
        watch_mode(pattern=args.pattern)
    else:
        if args.file:
            path = args.file
        else:
            # 自動找最新的 .npy
            files = sorted(glob.glob("debug_images/overhead_pcd_*.npy"))
            if not files:
                print("[ERROR] 找不到 debug_images/overhead_pcd_*.npy")
                print("        請先跑：python scripts/run_env.py --enable_cameras --save_images")
                exit(1)
            path = files[-1]
        show_static(path)
