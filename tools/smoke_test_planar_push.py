# tools/smoke_test_planar_push.py
#
# Step 1.1 smoke test：單獨驗證自訂 action term PlanarPushAction (envs/push_rl_action.py)
#
# 做法：拿官方已註冊的 Isaac-Lift-Cube-Franka-IK-Abs-v0，只把 arm_action 換成
#       PlanarPushActionCfg，跑隨機 (x,y,yaw) 動作，檢查 05 筆記 §5 列的三個假設：
#   [A] quat_from_angle_axis(angle:(N,), axis:(N,3)) 形狀正確、quat 正規化
#   [B] action_dim=3（term）與 _ik_controller.action_dim=7 並存無衝突
#   [C] z 鎖在 push_height（EE 高度大致不變、貼桌）
#   + IK 真的有動（EE 的 x,y 隨動作改變）、obs 無 NaN、能連續 step 不爆。
#
# 執行（在 repo root）：
#   ./isaaclab.sh -p tools/smoke_test_planar_push.py --headless
#   # 想看畫面就拿掉 --headless（會開 GUI）
#
# 註：此測試刻意「保留」官方的 binary gripper action，所以總 action 維度 = 3(arm)+1(gripper)=4。
#     gripper 固定閉合是 Phase 1.2 的 env 層設定，與本 term 無關。

import argparse
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Smoke test for PlanarPushAction term")
parser.add_argument("--num_envs", type=int, default=16, help="Number of envs")
parser.add_argument("--steps", type=int, default=80, help="Number of control steps to run")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

# ── AppLauncher 之後才能 import ───────────────────────────────────────────────
import gymnasium as gym
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_abs_env_cfg import (
    FrankaCubeLiftEnvCfg,
)

from envs.tasks.push.rl.action import PlanarPushActionCfg


def _ok(cond: bool) -> str:
    return "✅ PASS" if cond else "❌ FAIL"


def main():
    n = args_cli.num_envs

    # ── 1) 用官方 IK-Abs lift env，只換 arm_action 為 PlanarPushActionCfg ──────────
    env_cfg = FrankaCubeLiftEnvCfg()
    env_cfg.scene.num_envs = n
    env_cfg.sim.device = args_cli.device

    env_cfg.actions.arm_action = PlanarPushActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=False, ik_method="dls"
        ),
        body_offset=PlanarPushActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
        push_height=0.04,
        scale=(0.05, 0.05, 1.5708),  # dx, dy(m), dyaw(rad)
    )

    env = gym.make("Isaac-Lift-Cube-Franka-IK-Abs-v0", cfg=env_cfg)
    device = env.unwrapped.device
    print("\n" + "=" * 60)
    print("[smoke] env 建立成功")

    # ── 2) [B] 檢查 action_dim ───────────────────────────────────────────────────
    term = env.unwrapped.action_manager.get_term("arm_action")
    term_dim = term.action_dim
    ik_dim = term._ik_controller.action_dim
    total_dim = env.action_space.shape[-1]
    print(f"[B] arm term.action_dim = {term_dim} (期望 3)   {_ok(term_dim == 3)}")
    print(f"[B] _ik_controller.action_dim = {ik_dim} (期望 7)   {_ok(ik_dim == 7)}")
    print(f"[B] 總 action 維度 = {total_dim} (期望 4 = 3 arm + 1 gripper)   {_ok(total_dim == 4)}")

    # ── 3) reset ────────────────────────────────────────────────────────────────
    env.reset()
    ee_frame = env.unwrapped.scene["ee_frame"]
    push_height = env_cfg.actions.arm_action.push_height

    def ee_local():
        return ee_frame.data.target_pos_w[:, 0, :] - env.unwrapped.scene.env_origins

    nan_seen = False
    quat_norm_err = 0.0

    def step(arm_xyyaw):
        nonlocal nan_seen, quat_norm_err
        actions = torch.zeros((n, total_dim), device=device)
        actions[:, :3] = arm_xyyaw
        with torch.inference_mode():
            env.step(actions)
        q = term._pose_command[:, 3:7]
        quat_norm_err = max(quat_norm_err, (q.norm(dim=-1) - 1.0).abs().max().item())
        if torch.isnan(ee_local()).any():
            nan_seen = True

    z_start = ee_local()[:, 2].mean().item()

    # ── Phase 1：零動作沉降，讓 IK 把 EE 收到 push_height（隔離啟動 transient）──────
    for _ in range(60):
        step(torch.zeros((n, 3), device=device))
    z_settled = ee_local()[:, 2].mean().item()

    # ── Phase 2：定向推進（持續 +x）+ 緩慢 yaw，量「邊推邊轉 yaw 仍貼桌」與淨位移 ──
    import math
    ee_z_hist = []
    ee_xy0 = ee_local()[:, :2].clone()
    for i in range(args_cli.steps):
        dx = torch.full((n, 1), 0.5, device=device)                      # 持續命令 +x 推進
        dy = torch.zeros((n, 1), device=device)
        yaw = torch.full((n, 1), 0.5 * math.sin(i * 0.1), device=device)  # 緩慢 yaw
        step(torch.cat([dx, dy, yaw], dim=-1))
        ee_z_hist.append(ee_local()[:, 2].mean().item())
    ee_xy_last = ee_local()[:, :2].clone()

    z_arr = torch.tensor(ee_z_hist)
    z_range = (z_arr.max() - z_arr.min()).item()
    z_err = abs(z_settled - push_height)
    xy_moved = (ee_xy_last - ee_xy0).norm(dim=-1).mean().item()

    # ── 4) 彙整結果 ──────────────────────────────────────────────────────────────
    print("-" * 60)
    print(f"[A] pose 命令 quat 正規化誤差 max = {quat_norm_err:.2e} (期望 <1e-4)   {_ok(quat_norm_err < 1e-4)}")
    print(f"[C] EE z: 起始={z_start:.3f}m → 沉降後={z_settled:.3f}m (目標 push_height={push_height:.3f})")
    print(f"[C] 穩態 z 誤差={z_err:.3f}m (期望 <0.03)   {_ok(z_err < 0.03)}")
    print(f"[C] 運動中 z 抖動範圍={z_range:.3f}m (期望 <0.03, 平滑動作下貼桌)   {_ok(z_range < 0.03)}")
    print(f"[IK] EE xy 平均位移={xy_moved:.3f}m (期望 >0, 證明 IK 有動)   {_ok(xy_moved > 0.01)}")
    print(f"[NaN] EE 位置出現 NaN = {nan_seen}   {_ok(not nan_seen)}")
    print("=" * 60)
    print("[smoke] 完成。若上面全 PASS，1.1 的 action term 邏輯 OK，可進 1.2。")
    print("=" * 60 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
