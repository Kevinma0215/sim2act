# envs/push_rl_mdp.py
#
# Push RL 任務專用的 MDP 函式：observation / reward / termination。
# 設計對應 04-push-task-analysis §6 的階段拆解 + 05-rl-push-oracle §6 reward 草案。
#
# 座標慣例：全部用 env-local frame（root_pos_w − env_origins），與 PUSH_CORNER 一致。
# 函式簽名遵循 Isaac Lab manager-based：func(env, ...) -> Tensor[shape=(num_envs,) 或 (num_envs, D)]
#
# ⚠️ reward 權重/std 是 v0 起點，Phase 2 用 tensorboard 曲線調。

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv

from envs.tasks.push import PUSH_CORNER

# 推桿起推「後方」距離（box1 後方 back_dist 處，沿 box1→corner 反向）
_BACK_DIST = 0.07


# ─────────────────────────────────────────────────────────────────────────────
# 內部 helper（env-local frame 的 xy 位置）
# ─────────────────────────────────────────────────────────────────────────────
def _box1_xy(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.scene["object"].data.root_pos_w - env.scene.env_origins)[:, :2]


def _box2_xy(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.scene["object2"].data.root_pos_w - env.scene.env_origins)[:, :2]


def _ee_xy(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.scene["ee_frame"].data.target_pos_w[:, 0, :] - env.scene.env_origins)[:, :2]


def _corner_xy(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.tensor(PUSH_CORNER[:2], device=env.device).repeat(env.num_envs, 1)


def _push_dir(env: ManagerBasedRLEnv) -> torch.Tensor:
    """box1 → corner 的單位向量（xy）。"""
    d = _corner_xy(env) - _box1_xy(env)
    return d / (d.norm(dim=-1, keepdim=True) + 1e-6)


def _kernel(dist: torch.Tensor, std: float) -> torch.Tensor:
    """距離 → [0,1] 的 reward kernel（與官方 lift 一致）。dist=0 → 1。"""
    return 1.0 - torch.tanh(dist / std)


# ─────────────────────────────────────────────────────────────────────────────
# Observations（env-local frame）
# ─────────────────────────────────────────────────────────────────────────────
def box1_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["object"].data.root_pos_w - env.scene.env_origins


def box2_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["object2"].data.root_pos_w - env.scene.env_origins


def ee_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["ee_frame"].data.target_pos_w[:, 0, :] - env.scene.env_origins


def corner_position(env: ManagerBasedRLEnv) -> torch.Tensor:
    """固定桌角目標（常數，讓 policy 不必硬背）。"""
    return torch.tensor(PUSH_CORNER, device=env.device).repeat(env.num_envs, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Rewards（階段拆解；每個回傳 (num_envs,)，權重在 env cfg 給）
# ─────────────────────────────────────────────────────────────────────────────
def reach_behind_box1(env: ManagerBasedRLEnv, std: float = 0.1) -> torch.Tensor:
    """階段 1：EE 貼到 box1 的「後方起推點」(box1 − back_dist·d)。修 §4-A/§4-B 的前置。"""
    target = _box1_xy(env) - _BACK_DIST * _push_dir(env)
    return _kernel((_ee_xy(env) - target).norm(dim=-1), std)


def box1_to_corner(env: ManagerBasedRLEnv, std: float = 0.3) -> torch.Tensor:
    """階段 2：box1 朝桌角推進（鼓勵 box1 前進、間接逼近 box2）。"""
    return _kernel((_box1_xy(env) - _corner_xy(env)).norm(dim=-1), std)


def box1_off_axis_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """懲罰 box1 偏離 box1→corner 推進線的垂直距離（修 §4-A 開環偏移）。回傳正值，權重給負。"""
    d = _push_dir(env)
    rel = _box2_xy(env) - _box1_xy(env)  # 用 box1→box2 連線估接觸法線偏移
    perp = rel - (rel * d).sum(-1, keepdim=True) * d
    return perp.norm(dim=-1)


def box2_to_corner(env: ManagerBasedRLEnv, std: float = 0.3) -> torch.Tensor:
    """階段 3（主目標）：box2 進桌角。粗 std 給方向梯度。"""
    return _kernel((_box2_xy(env) - _corner_xy(env)).norm(dim=-1), std)


def box2_to_corner_fine(env: ManagerBasedRLEnv, std: float = 0.05) -> torch.Tensor:
    """階段 3 細粒度：box2 接近桌角時的精修梯度（對應 lift 的 fine_grained）。"""
    return _kernel((_box2_xy(env) - _corner_xy(env)).norm(dim=-1), std)


def _success_mask(env: ManagerBasedRLEnv, threshold: float, box1_gap: float) -> torch.Tensor:
    """真·成功條件：box2 進桌角 **且** box1 仍貼著 box2（證明是鏈式推、非夾爪直推）。"""
    box2_ok = (_box2_xy(env) - _corner_xy(env)).norm(dim=-1) < threshold
    box1_adjacent = (_box1_xy(env) - _box2_xy(env)).norm(dim=-1) < box1_gap
    return box2_ok & box1_adjacent


def box2_success_bonus(
    env: ManagerBasedRLEnv, threshold: float = 0.02, box1_gap: float = 0.12
) -> torch.Tensor:
    """成功 bonus：需 box2 進角 **且** box1 貼著 box2（禁止夾爪直推 box2 的捷徑）。"""
    return _success_mask(env, threshold, box1_gap).float()


def ee_near_box2(env: ManagerBasedRLEnv, std: float = 0.03) -> torch.Tensor:
    """EE（推桿）靠近 box2 的程度（kernel，越近越大）。回傳正值，權重給負。
    禁止 policy 繞過 box1、用夾爪直接推 box2 的捷徑。合法鏈式推時 EE 在 box1 後方、
    離 box2 遠（>box1 直徑），此項≈0；只有真的把 EE 戳到 box2 才重罰。空間懲罰、不傷推動。"""
    return _kernel((_ee_xy(env) - _box2_xy(env)).norm(dim=-1), std)


# ── velocity-based progress（potential-based shaping，無底分）─────────────────────
def _vel_toward_corner(env: ManagerBasedRLEnv, asset: str) -> torch.Tensor:
    """物體朝桌角方向的速度分量（m/s，signed）。站著=0、推近=正、推遠=負。
    與 RewardManager 的 dt 相乘後，整段 episode 累積 ≈ weight × 朝角淨位移（telescoping）。
    """
    pos = (env.scene[asset].data.root_pos_w - env.scene.env_origins)[:, :2]
    vel = env.scene[asset].data.root_lin_vel_w[:, :2]
    direction = _corner_xy(env) - pos
    direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-6)
    return (vel * direction).sum(dim=-1)


def box1_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """box1 朝桌角推進速度（鼓勵 box1 前進、間接帶動 box2）。"""
    return _vel_toward_corner(env, "object")


def box2_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """box2 朝桌角推進速度（主目標 dense，無底分）。"""
    return _vel_toward_corner(env, "object2")


def box1_near_box2(env: ManagerBasedRLEnv, std: float = 0.1) -> torch.Tensor:
    """鼓勵 box1 貼近 box2（促成接觸/鏈式推進）。"""
    return _kernel((_box1_xy(env) - _box2_xy(env)).norm(dim=-1), std)


def box1_behind_box2(
    env: ManagerBasedRLEnv, gap: float = 0.07, std: float = 0.06
) -> torch.Tensor:
    """v5「校正型」獎勵：box1 應待在「box2 正後方、且在 box2→corner 線上」的點。

    target = box2 − gap·unit(corner − box2)，**錨在 box2 與 corner（任務錨點），與 box1 當前位置無關**。
    → box1 一側滑偏離此點，reward 就掉，policy 被逼把 box1「推回線上」而非跟著漂（校正，非跟隨）。
    取代模糊的 box1_near_box2（後者 box1 在 box2 任意方向都給分，無法校正方向）。
    """
    box2 = _box2_xy(env)
    to_corner = _corner_xy(env) - box2
    u = to_corner / (to_corner.norm(dim=-1, keepdim=True) + 1e-6)
    box1_desired = box2 - gap * u
    return _kernel((_box1_xy(env) - box1_desired).norm(dim=-1), std)


# ── 防 box1 打滑（v2，對應肉眼觀察「cube1 滑開」+ note 04 §4-A/C）──────────────────
def box1_lateral_slip(env: ManagerBasedRLEnv) -> torch.Tensor:
    """box1 速度中「垂直於 box1→corner 推進線」的分量大小（m/s）。回傳正值，權重給負。
    直接懲罰 box1 往側邊滑離推桿，逼 policy 沿推進線正面推。"""
    pos = _box1_xy(env)
    vel = env.scene["object"].data.root_lin_vel_w[:, :2]
    direction = _corner_xy(env) - pos
    direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-6)
    v_perp = vel - (vel * direction).sum(dim=-1, keepdim=True) * direction
    return v_perp.norm(dim=-1)


def box1_spin(env: ManagerBasedRLEnv) -> torch.Tensor:
    """box1 繞垂直軸的自轉角速度大小（rad/s）。回傳正值，權重給負。
    懲罰 box1 自轉（自轉是打滑/接觸偏離質心的徵兆，見 note 04 §2）。"""
    return env.scene["object"].data.root_ang_vel_w[:, 2].abs()


# ─────────────────────────────────────────────────────────────────────────────
# Terminations
# ─────────────────────────────────────────────────────────────────────────────
def box2_reached_corner(
    env: ManagerBasedRLEnv, threshold: float = 0.05, box1_gap: float = 0.12
) -> torch.Tensor:
    """成功 termination：box2 進桌角 **且** box1 貼著 box2（鏈式推才算數）。"""
    return _success_mask(env, threshold, box1_gap)
