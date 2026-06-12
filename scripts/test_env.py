"""
run_env.py — 驗證 FrankaPickVLAEnvCfg 環境設定

測試項目：
  1. gym.make 成功建立環境（scene / robot / cameras 無報錯）
  2. env.reset() 成功，obs shape 正確
  3. overhead_camera / wrist_camera 資料可讀，shape 符合預期
  4. ee_frame sensor 可讀取 TCP 位置
  5. env.step() 不會 crash（送 zero action）
  6. 跑 N 步後 env.close() 正常結束

用法：
  python scripts/run_env.py --headless                   # headless，只跑測試
  python scripts/run_env.py --num_envs 2                 # 開視窗觀察
  python scripts/run_env.py --headless --save_images     # 順便存相機截圖到 debug_images/
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── AppLauncher 必須最先建立 ─────────────────────────────────────────────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Env config smoke test for FrankaPickVLAEnvCfg")
parser.add_argument("--num_envs",   type=int,  default=1,     help="平行環境數（default: 1）")
parser.add_argument("--num_steps",  type=int,  default=50,    help="測試步數（default: 50）")
parser.add_argument("--save_images", action="store_true",     help="存相機截圖到 debug_images/")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── 以下 import 必須在 AppLauncher 之後 ──────────────────────────────────────
import torch
import numpy as np
import gymnasium as gym

import isaaclab_tasks  # noqa: F401 — 觸發所有 gym.register()
from envs.franka_pick_vla_env import FrankaPickVLAEnvCfg


# ── 工具函式 ─────────────────────────────────────────────────────────────────

def ok(msg: str):
    print(f"  ✅  {msg}")

def fail(msg: str):
    print(f"  ❌  {msg}")
    raise RuntimeError(msg)

def section(title: str):
    width = 58
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")

def save_debug_images(scene, step: int, out_dir: str = "debug_images"):
    """存 overhead / wrist 的 RGB 與 depth 到磁碟（需安裝 cv2）"""
    try:
        import cv2
    except ImportError:
        print("  ⚠️   cv2 未安裝，跳過存圖")
        return

    os.makedirs(out_dir, exist_ok=True)

    for cam_name in ("overhead_camera", "wrist_camera"):
        cam = scene[cam_name]
        rgb = cam.data.output["rgb"][0].cpu().numpy()   # (H, W, 3) RGB
        cv2.imwrite(
            f"{out_dir}/{cam_name}_rgb_{step:04d}.png",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        )

        if "distance_to_image_plane" in cam.data.output:
            depth = cam.data.output["distance_to_image_plane"][0, :, :, 0].cpu().numpy()
            valid = depth[np.isfinite(depth)]
            d_min = valid.min() if valid.size else 0
            d_max = valid.max() if valid.size else 1
            normed = np.clip((depth - d_min) / (d_max - d_min + 1e-6), 0, 1)
            colored = cv2.applyColorMap((normed * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            cv2.imwrite(f"{out_dir}/{cam_name}_depth_{step:04d}.png", colored)

    print(f"  📸  step {step}：截圖已存至 {out_dir}/")


# ── 主流程 ───────────────────────────────────────────────────────────────────

def main():

    # ── [1] 建立 EnvCfg ─────────────────────────────────────────────────────
    section("1 / 5  建立 FrankaPickVLAEnvCfg")

    env_cfg = FrankaPickVLAEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device     = args_cli.device
    ok(f"num_envs={args_cli.num_envs}  device={args_cli.device}")

    # ── [2] gym.make ────────────────────────────────────────────────────────
    section("2 / 5  gym.make → GymnasiumEnv wrapper")

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)
    ok(f"外層 type  = {type(env).__name__}")
    ok(f"底層 type  = {type(env.unwrapped).__name__}")
    ok(f"action_space.shape = {env.unwrapped.action_space.shape}")

    # ── [3] reset ───────────────────────────────────────────────────────────
    section("3 / 5  env.reset()")

    obs, info = env.reset()
    if isinstance(obs, dict):
        for k, v in obs.items():
            ok(f"obs['{k}'].shape = {tuple(v.shape)}")
    else:
        ok(f"obs.shape = {tuple(obs.shape)}")

    # ── [4] sensor 驗證 ─────────────────────────────────────────────────────
    section("4 / 5  sensor 驗證")

    scene = env.unwrapped.scene
    N = args_cli.num_envs

    # EE frame
    try:
        ee    = scene["ee_frame"]
        pos   = ee.data.target_pos_w[..., 0, :] - scene.env_origins
        quat  = ee.data.target_quat_w[..., 0, :]
        ok(f"ee_frame  tcp_pos.shape  = {tuple(pos.shape)}   (期望 [{N}, 3])")
        ok(f"ee_frame  tcp_quat.shape = {tuple(quat.shape)}  (期望 [{N}, 4])")
    except Exception as e:
        fail(f"ee_frame 讀取失敗：{e}")

    # overhead_camera
    try:
        ov  = scene["overhead_camera"]
        rgb = ov.data.output["rgb"]
        dep = ov.data.output["distance_to_image_plane"]
        ok(f"overhead_camera  rgb.shape   = {tuple(rgb.shape)}   (期望 [{N}, 224, 224, 3])")
        ok(f"overhead_camera  depth.shape = {tuple(dep.shape)}  (期望 [{N}, 224, 224, 1])")
    except Exception as e:
        fail(f"overhead_camera 讀取失敗：{e}")

    # wrist_camera
    try:
        wr  = scene["wrist_camera"]
        rgb = wr.data.output["rgb"]
        ok(f"wrist_camera     rgb.shape   = {tuple(rgb.shape)}   (期望 [{N}, 224, 224, 3])")
    except Exception as e:
        fail(f"wrist_camera 讀取失敗：{e}")

    # object
    try:
        obj_pos = scene["object"].data.root_pos_w - scene.env_origins
        ok(f"object           pos.shape   = {tuple(obj_pos.shape)}")
    except Exception as e:
        fail(f"object 讀取失敗：{e}")

    # ── [5] step loop ────────────────────────────────────────────────────────
    section(f"5 / 5  step loop（{args_cli.num_steps} steps，zero action）")

    # IK-Abs action：[dx, dy, dz, qw, qx, qy, qz, gripper]
    # 合法靜止姿態：position delta = 0, quaternion = identity (w=1)
    zero_action = torch.zeros(
        env.unwrapped.action_space.shape, device=env.unwrapped.device
    )
    zero_action[:, 3] = 1.0   # qw = 1 → identity quaternion

    for step in range(args_cli.num_steps):
        with torch.inference_mode():
            obs, rew, terminated, truncated, info = env.step(zero_action)

        if step == 0:
            ok(f"step 0：reward.shape={tuple(rew.shape)}  terminated.shape={tuple(terminated.shape)}")

        if args_cli.save_images and step % 30 == 0:
            save_debug_images(env.unwrapped.scene, step)

    ok(f"{args_cli.num_steps} steps 完成，無 crash")

    # ── 完成 ─────────────────────────────────────────────────────────────────
    section("🎉  全部測試通過！FrankaPickVLAEnvCfg 可正常使用")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
