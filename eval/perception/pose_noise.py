"""
eval/perception/pose_noise.py

去 privilege oracle baseline 的「感知代理」：在 GT 物件位置上注入模擬相機噪聲，
取代造一個真正的 pose estimator（時間取捨，見知識庫 note 18）。

設計重點
--------
1. **只動位置**：pick/barrier 的 SM（controllers/pick_place_cube_sm.py）用固定朝下四元數、
   完全不讀物件 orientation → yaw 噪聲對它無效，這裡只擾動 (x, y, z)。
2. **per-episode 持久偏移為主**：靜態物件（抓取前不動）對應的真實感知誤差，是「這個 scene 估歪了一個固定量」，
   不是每步亂跳 → 主旋鈕是 episode 開始時抽一次的偏移；per-step jitter 為次要。
3. **三種失敗型態**（比純 Gaussian 誠實）：
   - Gaussian（sigma_xy / sigma_z）＝偵測抖動
   - bias_xy（固定量、隨機方向）＝標定 / 外參系統偏移
   - outlier（低機率大偏移）＝抓錯 blob / 漏偵測的長尾
4. **可重現**：所有抽樣吃外部傳入的 torch.Generator（由 --seed 驅動）→ 掃描曲線可重跑、apples-to-apples。

狀態歸屬：本檔只提供「採樣 / 套用」純函式；per-episode 偏移的持有與 reset 由
SMOracleWrapper（eval/vla_wrapper.py）負責。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PoseNoiseCfg:
    """oracle 位姿噪聲設定。enabled=False 時 sample/perturb 皆回傳零偏移（≡ privileged GT）。"""
    enabled:     bool  = False
    # ── per-episode（抽一次，整個 episode 持久）──
    sigma_xy:    float = 0.0    # x,y 各自 Gaussian std (m)，主掃描旋鈕
    sigma_z:     float = 0.0    # z Gaussian std (m)，通常很小（桌面高度已知）
    bias_xy:     float = 0.0    # 固定量系統偏移 (m)，方向每 episode 隨機（標定誤差）
    # ── outlier（per-episode 低機率大偏移：抓錯物 / 漏偵測）──
    p_outlier:   float = 0.0    # 觸發機率 ∈ [0,1]
    outlier_xy:  float = 0.10   # 觸發時的 xy 偏移量 (m)
    # ── per-step（每步 i.i.d. 抖動，次要）──
    jitter_xy:   float = 0.0    # x,y 每步 Gaussian std (m)


def sample_episode_offset(
    cfg: PoseNoiseCfg,
    num_envs: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """episode 開始時抽一次的持久偏移。Returns (N, 3) env-local，單位 m。

    組成：Gaussian(sigma_xy, sigma_z) + 固定量 bias（隨機方向）+ 機率性 outlier。
    cfg.enabled=False → 回傳全零（de-priv oracle 退化為 privileged oracle）。
    """
    offset = torch.zeros(num_envs, 3, device=device)
    if not cfg.enabled:
        return offset

    g = generator

    # Gaussian 抖動
    if cfg.sigma_xy > 0.0:
        offset[:, 0].normal_(0.0, cfg.sigma_xy, generator=g)
        offset[:, 1].normal_(0.0, cfg.sigma_xy, generator=g)
    if cfg.sigma_z > 0.0:
        offset[:, 2].normal_(0.0, cfg.sigma_z, generator=g)

    # 固定量系統偏移（隨機方向、固定大小）
    if cfg.bias_xy > 0.0:
        theta = torch.rand(num_envs, device=device, generator=g) * (2.0 * torch.pi)
        offset[:, 0] += cfg.bias_xy * torch.cos(theta)
        offset[:, 1] += cfg.bias_xy * torch.sin(theta)

    # outlier：以機率 p 整顆換成大偏移（模擬抓錯 blob）
    if cfg.p_outlier > 0.0:
        hit = torch.rand(num_envs, device=device, generator=g) < cfg.p_outlier
        if hit.any():
            theta = torch.rand(num_envs, device=device, generator=g) * (2.0 * torch.pi)
            out = torch.zeros_like(offset)
            out[:, 0] = cfg.outlier_xy * torch.cos(theta)
            out[:, 1] = cfg.outlier_xy * torch.sin(theta)
            offset = torch.where(hit.unsqueeze(-1), out, offset)

    return offset


def perturb_object_pos(
    object_pos: torch.Tensor,
    episode_offset: torch.Tensor,
    cfg: PoseNoiseCfg,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """把 per-episode 偏移 + per-step jitter 套到 GT 物件位置上。

    Args:
        object_pos:     (N, 3) GT 物件位置（env-local, m）
        episode_offset: (N, 3) 由 sample_episode_offset 抽得、整段持久
        cfg:            噪聲設定
    Returns:
        (N, 3) 擾動後的「估計」位置。cfg.enabled=False → 原樣回傳。
    """
    if not cfg.enabled:
        return object_pos

    est = object_pos + episode_offset
    if cfg.jitter_xy > 0.0:
        jitter = torch.zeros_like(object_pos)
        jitter[:, 0].normal_(0.0, cfg.jitter_xy, generator=generator)
        jitter[:, 1].normal_(0.0, cfg.jitter_xy, generator=generator)
        est = est + jitter
    return est
