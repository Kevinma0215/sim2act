"""
eval/obs_adapter.py
Converts Isaac Lab scene state → VLA model input dict.

Must be called AFTER env.step(): sensor buffers (cameras, ee_frame, rigid objects)
are updated by PhysX at the end of each simulation step.

All positions are returned in env-local frame: world_pos - env_origins.
This ensures positions are comparable across parallel environments
regardless of their world-space offset.

Quaternion convention: Isaac Lab wxyz = [w, x, y, z] throughout.
"""
from __future__ import annotations

import torch


def build_obs_dict(
    env,
    task_lang: str = "pick up the cube and place it on the target",
) -> dict:
    """
    Build a standardized observation dict for a VLA model from the current scene state.

    Args:
        env:       GymnasiumEnv wrapper returned by gym.make().
                   Use env.unwrapped internally to access scene sensors.
        task_lang: Natural language task instruction passed to the VLA.

    Returns:
        obs dict matching VLAWrapper.predict_action() specification:
          "joint_pos":    (N, 9)            float32  rad
          "joint_vel":    (N, 9)            float32  rad/s
          "ee_pos":       (N, 3)            float32  env-local, m
          "ee_quat":      (N, 4)            float32  wxyz
          "object_pos":   (N, 3)            float32  env-local, m
          "object_quat":  (N, 4)            float32  wxyz
          "rgb_overhead": (N, 224, 224, 3)  uint8
          "rgb_wrist":    (N, 224, 224, 3)  uint8
          "task_lang":    str
    """
    uw      = env.unwrapped
    origins = uw.scene.env_origins  # (N, 3)  world-space offset per env

    # ── Proprioception ──────────────────────────────────────────────────────────
    robot     = uw.scene["robot"]
    joint_pos = robot.data.joint_pos   # (N, 9)  absolute joint angles, rad
    joint_vel = robot.data.joint_vel   # (N, 9)  joint velocities, rad/s

    # End-effector pose (env-local frame)
    # ee_frame is a FrameTransformer defined in FrankaCubeLiftEnvCfg.
    # target_pos_w[..., 0, :] selects the first (and only) tracked frame.
    ee_frame = uw.scene["ee_frame"]
    ee_pos   = ee_frame.data.target_pos_w[..., 0, :] - origins  # (N, 3)
    ee_quat  = ee_frame.data.target_quat_w[..., 0, :]            # (N, 4)  wxyz

    # Object pose (env-local frame)
    obj_data    = uw.scene["object"].data
    object_pos  = obj_data.root_pos_w - origins   # (N, 3)
    object_quat = obj_data.root_quat_w             # (N, 4)  wxyz

    # ── Camera images ────────────────────────────────────────────────────────────
    rgb_overhead = _get_rgb(uw.scene["overhead_camera"])  # (N, 224, 224, 3)
    rgb_wrist    = _get_rgb(uw.scene["wrist_camera"])     # (N, 224, 224, 3)

    return {
        "joint_pos":    joint_pos,
        "joint_vel":    joint_vel,
        "ee_pos":       ee_pos,
        "ee_quat":      ee_quat,
        "object_pos":   object_pos,
        "object_quat":  object_quat,
        "rgb_overhead": rgb_overhead,
        "rgb_wrist":    rgb_wrist,
        "task_lang":    task_lang,
    }


def _get_rgb(camera) -> torch.Tensor:
    """
    Extract RGB tensor from a TiledCamera sensor.

    TiledCamera may output RGBA (4-channel) or RGB (3-channel) depending on the
    Isaac Lab version and data_types configuration. This function normalizes to
    3-channel RGB by dropping the alpha channel when present.

    Args:
        camera: Isaac Lab TiledCamera scene asset.

    Returns:
        (N, H, W, 3) uint8 RGB tensor.
    """
    rgb = camera.data.output["rgb"]   # (N, H, W, 3 or 4)
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]            # drop alpha channel
    return rgb
