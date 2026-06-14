# tools/smoke_test_push_rl_env.py
#
# Step 1.2 smoke test：驗證 FrankaPushRLEnvCfg 能建、能跑、設定正確。
# 不需 gym 註冊（直接用 ManagerBasedRLEnv 建）。
#
# 檢查：
#   [1] action 維度 = 3（gripper 已移除）
#   [2] 夾爪固定閉合（finger joint pos ≈ 0，全程不開）
#   [3] obs / reward 有限、無 NaN，reward 有變化（有梯度訊號）
#   [4] 連續 step 不爆；box1/box2 在推動下會移動（場景物理正常）
#
# 執行（repo root）：
#   ./isaaclab.sh -p tools/smoke_test_push_rl_env.py --headless

import argparse
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Smoke test for FrankaPushRLEnvCfg")
parser.add_argument("--steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
sim_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv
from envs.tasks.push.rl.train_env import FrankaPushRLEnvCfg_PLAY


def _ok(c):
    return "✅ PASS" if c else "❌ FAIL"


def main():
    cfg = FrankaPushRLEnvCfg_PLAY()
    cfg.sim.device = args_cli.device
    env = ManagerBasedRLEnv(cfg)
    n = env.num_envs
    device = env.device
    print("\n" + "=" * 60)
    print("[smoke] env 建立成功")

    # [1] action 維度
    act_dim = env.action_manager.total_action_dim
    print(f"[1] action 維度 = {act_dim} (期望 3 = x,y,yaw, 無 gripper)   {_ok(act_dim == 3)}")

    # reward 項名稱
    print(f"    reward terms: {env.reward_manager.active_terms}")

    # finger joint 索引
    finger_ids, finger_names = env.scene["robot"].find_joints("panda_finger_joint.*")

    obs, _ = env.reset()
    nan_seen = False
    finger_max = 0.0
    rewards = []
    box1_0 = (env.scene["object"].data.root_pos_w - env.scene.env_origins)[:, :2].clone()
    box2_0 = (env.scene["object2"].data.root_pos_w - env.scene.env_origins)[:, :2].clone()

    for _ in range(args_cli.steps):
        # 偏向 +x 的隨機動作，鼓勵往桌角方向推（順便讓 box 動起來）
        a = torch.zeros((n, act_dim), device=device)
        a[:, 0] = 0.5 + 0.3 * (torch.rand(n, device=device) * 2 - 1)   # x 偏正
        a[:, 1] = 0.3 * (torch.rand(n, device=device) * 2 - 1)         # y 小幅
        a[:, 2] = 0.3 * (torch.rand(n, device=device) * 2 - 1)         # yaw 小幅
        with torch.inference_mode():
            obs, rew, term, trunc, info = env.step(a)
        rewards.append(rew.mean().item())

        # [2] 夾爪閉合
        fpos = env.scene["robot"].data.joint_pos[:, finger_ids]
        finger_max = max(finger_max, fpos.abs().max().item())
        # [3] NaN
        if torch.isnan(obs["policy"]).any() or torch.isnan(rew).any():
            nan_seen = True

    box1_moved = ((env.scene["object"].data.root_pos_w - env.scene.env_origins)[:, :2] - box1_0).norm(dim=-1).mean().item()
    box2_moved = ((env.scene["object2"].data.root_pos_w - env.scene.env_origins)[:, :2] - box2_0).norm(dim=-1).mean().item()
    rew_t = torch.tensor(rewards)

    print("-" * 60)
    print(f"[2] finger pos 全程 max = {finger_max:.4f} (期望 <0.01, 固定閉合)   {_ok(finger_max < 0.01)}")
    print(f"[3] reward 範圍 [{rew_t.min():.3f}, {rew_t.max():.3f}] 有限={torch.isfinite(rew_t).all().item()} 有變化={ (rew_t.max()-rew_t.min())>1e-4 }   {_ok(torch.isfinite(rew_t).all() and (rew_t.max()-rew_t.min())>1e-4)}")
    print(f"[3] obs/reward 出現 NaN = {nan_seen}   {_ok(not nan_seen)}")
    print(f"[4] box1 平均位移 = {box1_moved:.3f}m (推桿↔box1 接觸物理)   {_ok(box1_moved > 0.005)}")
    print(f"[i] box2 平均位移 = {box2_moved:.3f}m （資訊：隨機動作多半推不到 box2，這正是 RL 要學的；0 屬正常）")
    print("=" * 60)
    print("[smoke] 完成。全 PASS → 1.2 env OK，可進 1.3（PPO cfg + gym 註冊 + 訓練）。")
    print("=" * 60 + "\n")

    env.close()


if __name__ == "__main__":
    main()
    sim_app.close()
