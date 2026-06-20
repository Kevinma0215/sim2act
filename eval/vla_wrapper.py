"""
eval/vla_wrapper.py
VLA model abstraction for Isaac Lab evaluation.

Architecture:
  VLAWrapper (ABC)
    ├── DummyVLAWrapper   ← random actions (pipeline verification, ~0% success)
    ├── OpenVLAWrapper    ← TODO: OpenVLA / Octo / π₀
    └── ...

Action space convention (Isaac Lab IK-Abs):
  actions: (N, 8) float32
    [:, 0:3]  EE target position  [x, y, z]  env-local frame, metres
    [:, 3]    quaternion qw        (identity = 1.0)
    [:, 4:7]  quaternion [qx, qy, qz]
    [:, 7]    gripper command      +1.0 = open, -1.0 = close

  Downward EE orientation (wxyz):  [qw=0, qx=1, qy=0, qz=0]
  → actions[:, 3] = 0.0, actions[:, 4] = 1.0

Observation convention (from obs_adapter.build_obs_dict):
  obs: dict
    "joint_pos":    (N, 9)            float32  absolute joint angles, rad
    "joint_vel":    (N, 9)            float32  joint velocities, rad/s
    "ee_pos":       (N, 3)            float32  EE position, env-local, metres
    "ee_quat":      (N, 4)            float32  EE quaternion, wxyz
    "object_pos":   (N, 3)            float32  object position, env-local, metres
    "object_quat":  (N, 4)            float32  object quaternion, wxyz
    "rgb_overhead": (N, 224, 224, 3)  uint8    overhead camera
    "rgb_wrist":    (N, 224, 224, 3)  uint8    wrist camera
    "task_lang":    str               language instruction
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch


def _normalize_act(act: torch.Tensor) -> torch.Tensor:
    """(.,8) IK-Abs 後處理：補 batch 維 + 正規化四元數 [qw,qx,qy,qz]
    （避免模型輸出非單位四元數導致 IK 異常）。ACTLocal / ACTServer 共用。"""
    if act.dim() == 1:
        act = act.unsqueeze(0)
    q = act[:, 3:7]
    act[:, 3:7] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return act


class VLAWrapper(ABC):
    """Abstract VLA policy interface. Subclass to wrap a real model."""

    @abstractmethod
    def predict_action(self, obs: dict) -> torch.Tensor:
        """
        Predict next action(s) given current observation.

        Args:
            obs: observation dict (see module docstring for full spec)

        Returns:
            actions: (N, 8) float32 in IK-Abs format
        """
        ...

    def reset(self, env_ids: list[int] | None = None) -> None:
        """
        Called on episode reset. Override if your model has recurrent state
        (e.g., history buffer, LSTM hidden state, chunk action queue).

        Args:
            env_ids: indices of environments being reset.
                     None = reset all envs (called at harness startup).
        """
        pass


class DummyVLAWrapper(VLAWrapper):
    """
    Random action policy.

    Purpose: verify the eval pipeline end-to-end before plugging a real model.
    Expected success rate: ~0%.

    Action strategy:
    - Random EE position, biased toward the robot's reachable workspace
    - Fixed downward orientation (identical to scripted SM, avoids wrist collisions)
    - Random gripper state each step
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = device

        # Pre-compute fixed downward quaternion in action space (Isaac Lab wxyz)
        # [qw=0, qx=1, qy=0, qz=0]  = 180° around X axis = EE pointing down
        self._down_quat = torch.zeros(4, device=device)
        self._down_quat[1] = 1.0   # qx=1

    def predict_action(self, obs: dict) -> torch.Tensor:
        N = obs["joint_pos"].shape[0]
        actions = torch.zeros(N, 8, device=self.device)

        # Random EE position within approximate Franka reachable workspace
        # x: 0.3 – 0.7 m (table depth)
        # y: -0.3 – 0.3 m (table width)
        # z: 0.0 – 0.5 m (above table)
        actions[:, 0] = torch.rand(N, device=self.device) * 0.4 + 0.3
        actions[:, 1] = torch.rand(N, device=self.device) * 0.6 - 0.3
        actions[:, 2] = torch.rand(N, device=self.device) * 0.5

        # Fixed downward orientation (wxyz in actions: [qw, qx, qy, qz])
        # actions[:, 3] = qw = 0  (already zero from zeros)
        actions[:, 4] = 1.0   # qx = 1

        # Random gripper: +1.0 (open) or -1.0 (close)
        actions[:, 7] = torch.randint(0, 2, (N,), device=self.device).float() * 2.0 - 1.0

        return actions


class ACTLocalWrapper(VLAWrapper):
    """
    LeRobot ACT policy loaded **in-process** (no server).

    可行前提：eval 環境已裝 lerobot **v0.4.x**（py3.11 相容、且用與 checkpoint 相同的
    processor pipeline 格式）。0.5.2 訓出的 checkpoint 經實測可由 0.4.4 loader 載入。
    → 直接在 eval 進程內載 ACT，無跨進程 / socket 開銷（已移除 server 後備）。

    輸入/輸出：
        送 state(joint_pos,joint_vel) + overhead/wrist RGB → 回 (N,8) IK-Abs action。
    一樣建議 --num_envs 1（ACT chunk queue reset 是整批、無 per-env）。
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        state_keys: tuple[str, ...] = ("joint_pos", "joint_vel"),
        n_action_steps: int | None = None,
        ablate_camera: str | None = None,
    ):
        from pathlib import Path

        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        if model_path is None:
            raise ValueError("--model_path is required when --policy act")
        mp = str(Path(model_path).resolve()) if Path(model_path).exists() else model_path

        self.device = device
        self.state_keys = list(state_keys)
        # 相容修補：某些 lerobot 版本（如 isaaclab 內的 0.4.4）的 lerobot-train 寫出的 config.json
        # 缺 top-level "type" → draccus 載入時報 "Expected a dict with a 'type' key"。
        # 載入前補上（冪等，只動本地 checkpoint；mp 為 HF repo id 時跳過）。
        _cfg = Path(mp) / "config.json"
        if _cfg.exists():
            import json
            _d = json.loads(_cfg.read_text())
            if "type" not in _d:
                _cfg.write_text(json.dumps({"type": "act", **_d}, indent=4))
                print(f"[ACTLocalWrapper] 修補 config.json 缺的 top-level 'type':'act' → {_cfg}")
        self.policy = ACTPolicy.from_pretrained(mp).to(device).eval()
        # ── B（[[12]] §B）：高頻 replan override（純推論參數，不影響權重）──
        # 預設 n_action_steps=chunk_size=100 ≈ open-loop；降低 → 提高 replan 頻率、更快修正 covariate shift。
        # 事後改 config 後須 reset() 清空 action queue，新值才即時生效。
        if n_action_steps is not None:
            self.policy.config.n_action_steps = int(n_action_steps)
            self.policy.reset()
        self._n_action_steps = self.policy.config.n_action_steps
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=mp,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.image_keys = list(self.policy.config.image_features)
        self.exp_state_dim = self.policy.config.input_features["observation.state"].shape[0]
        self._name2obs = {"overhead": "rgb_overhead", "wrist": "rgb_wrist"}
        if ablate_camera not in (None, "overhead", "wrist"):
            raise ValueError(f"ablate_camera must be None/'overhead'/'wrist', got {ablate_camera!r}")
        self.ablate_camera = ablate_camera
        print(f"[ACTLocalWrapper] loaded {mp}")
        print(f"[ACTLocalWrapper] state_keys={self.state_keys} expect_dim={self.exp_state_dim} "
              f"images={self.image_keys} n_action_steps={self._n_action_steps} "
              f"ablate_camera={self.ablate_camera}")

    def predict_action(self, obs: dict) -> torch.Tensor:
        parts = []
        for k in self.state_keys:
            t = obs[k].to(self.device).float()
            parts.append(t if t.dim() == 2 else t.unsqueeze(0))
        state = torch.cat(parts, dim=-1)
        if state.shape[-1] != self.exp_state_dim:
            raise ValueError(f"state dim {state.shape[-1]} != model expects {self.exp_state_dim} "
                             f"(state_keys={self.state_keys})")
        batch = {"observation.state": state}
        for key in self.image_keys:
            name = key.split(".")[-1]
            img = obs[self._name2obs[name]].to(self.device)
            if img.dim() == 3:
                img = img.unsqueeze(0)
            if self.ablate_camera is not None and name == self.ablate_camera:
                img = torch.zeros_like(img)          # input ablation: blind this camera
            batch[key] = img.float().permute(0, 3, 1, 2) / 255.0

        act = self.post(self.policy.select_action(self.pre(batch))).to(self.device).float()
        return _normalize_act(act)

    def reset(self, env_ids: list[int] | None = None) -> None:
        self.policy.reset()


class OpenVLAWrapper(VLAWrapper):
    """
    Fine-tuned OpenVLA policy (HuggingFace AutoModelForVision2Seq).

    Expected model output: 7-dim action
      [x, y, z, qx, qy, qz, gripper]
      - x, y, z    : absolute EE position, env-local frame, metres
      - qx, qy, qz : quaternion xyz components (qw derived via unit constraint)
      - gripper     : continuous ∈ [-1, 1]; > 0 → open, ≤ 0 → close

    Converted to Isaac Lab IK-Abs 8-dim: [x, y, z, qw, qx, qy, qz, gripper]

    Args:
        model_path: HuggingFace repo ID or local directory of the fine-tuned checkpoint
        unnorm_key:  Dataset key used for action un-normalization (must match
                     the key registered in the model's dataset_statistics.json,
                     e.g. "franka_pick")
        device:      Torch device string
        camera:      Which obs key to use as VLA image input.
                     "rgb_overhead" (default) or "rgb_wrist"
    """

    _PROMPT_TMPL = "In: What action should the robot take to {task}?\nOut:"

    def __init__(
        self,
        model_path: str,
        unnorm_key: str,
        device: str = "cuda:0",
        camera: str = "rgb_overhead",
    ):
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.device     = device
        self.camera     = camera
        self.unnorm_key = unnorm_key

        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = (
            AutoModelForVision2Seq.from_pretrained(
                model_path,
                dtype=torch.bfloat16,          # torch_dtype 已於新版 transformers 改名為 dtype
                trust_remote_code=True,
                attn_implementation="eager",   # OpenVLA 的 modeling_prismatic.py 不支援 SDPA 檢查
            )
            .to(device)
            .eval()
        )

    def predict_action(self, obs: dict) -> torch.Tensor:
        import PIL.Image

        N      = obs["joint_pos"].shape[0]
        actions = torch.zeros(N, 8, dtype=torch.float32, device=self.device)
        prompt  = self._PROMPT_TMPL.format(task=obs["task_lang"])

        # OpenVLA processes one image at a time → loop over parallel envs
        for i in range(N):
            img = PIL.Image.fromarray(
                obs[self.camera][i].cpu().numpy()   # (H, W, 3) uint8 → PIL
            )
            inputs = self.processor(prompt, img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.inference_mode():
                raw = self.model.predict_action(
                    **inputs, unnorm_key=self.unnorm_key
                )   # np.ndarray (7,): [x, y, z, qx, qy, qz, gripper]

            actions[i] = self._to_isaac_action(raw)

        return actions   # (N, 8)

    @staticmethod
    def _to_isaac_action(raw: "np.ndarray") -> torch.Tensor:  # noqa: F821  (quoted forward-ref)
        """
        7-dim VLA output → 8-dim Isaac Lab IK-Abs.

        raw : [x,  y,  z,  qx, qy, qz, gripper]
        out : [x,  y,  z,  qw, qx, qy, qz, gripper]
        """
        import numpy as np

        x, y, z, qx, qy, qz, g = raw.tolist()

        # Recover qw from unit quaternion: qw² + qx² + qy² + qz² = 1
        # clamp to 0 to avoid numerical sqrt of negative
        qw = float(np.sqrt(max(0.0, 1.0 - qx**2 - qy**2 - qz**2)))

        # Binarize gripper: > 0 → open (+1.0), ≤ 0 → close (-1.0)
        gripper = 1.0 if g > 0.0 else -1.0

        return torch.tensor(
            [x, y, z, qw, qx, qy, qz, gripper], dtype=torch.float32
        )


class SMOracleWrapper(VLAWrapper):
    """
    把 State Machine oracle 包成 eval policy，做「去 privilege oracle baseline」。

    設計（見知識庫 note 18）：
      - **controller 與收集時完全相同**：用 `preset.make_sm(dt, num_envs, device)` 建 SM，
        privilege 是唯一被操弄的變數。
      - **位姿來源切換**：`predict_action` 從 obs 讀 `object_pos`；
          oracle_pose="gt"    → 直接用 GT（privileged oracle，§4.1 情況 A）
          oracle_pose="noisy" → 套 PoseNoiseCfg 模擬相機誤差（de-priv oracle，情況 B）
      - **per-episode 偏移持久**：靜態物件對應「這個 scene 估歪固定量」→ 偏移在 reset 時重抽。

    輸出：SM.compute 直接回 (N,8) IK-Abs，與其他 wrapper 同格式 → eval_runner 零改動。
    """

    def __init__(
        self,
        preset,                                   # TaskPreset（提供 make_sm，單一事實來源）
        dt: float,
        num_envs: int,
        place_pos: tuple[float, float, float],
        device: str = "cuda:0",
        oracle_pose: str = "gt",                  # "gt" | "noisy"
        noise_cfg: "PoseNoiseCfg | None" = None,  # noqa: F821  (quoted forward-ref)
        seed: int | None = 0,
    ):
        if preset.make_sm is None:
            raise ValueError(
                "task preset 無 make_sm（push 走 RL 收集，無 SM oracle）→ "
                "SMOracleWrapper 目前僅支援 pick_place / barrier"
            )
        from eval.perception.pose_noise import PoseNoiseCfg, sample_episode_offset

        self.device      = device
        self.num_envs    = num_envs
        self.oracle_pose = oracle_pose
        self.sm          = preset.make_sm(dt, num_envs, device)
        self._place_pos  = (
            torch.tensor(place_pos, dtype=torch.float32, device=device)
            .unsqueeze(0).expand(num_envs, -1)
        )

        # 噪聲設定 + 可重現 generator（seed 驅動）
        self.noise_cfg = noise_cfg if noise_cfg is not None else PoseNoiseCfg()
        if oracle_pose == "noisy":
            self.noise_cfg.enabled = True
        self._gen = torch.Generator(device=device)
        if seed is not None:
            self._gen.manual_seed(int(seed))
        self._sample_offset = sample_episode_offset

        # per-episode 持久偏移（reset 時重抽）
        self._offset = self._sample_offset(self.noise_cfg, num_envs, device, self._gen)

        print(f"[SMOracleWrapper] sm={type(self.sm).__name__} oracle_pose={oracle_pose}")
        if self.noise_cfg.enabled:
            c = self.noise_cfg
            print(f"[SMOracleWrapper] noise sigma_xy={c.sigma_xy} bias_xy={c.bias_xy} "
                  f"p_outlier={c.p_outlier} jitter_xy={c.jitter_xy}")

    def predict_action(self, obs: dict) -> torch.Tensor:
        from eval.perception.pose_noise import perturb_object_pos

        ee_pose = torch.cat(
            [obs["ee_pos"].to(self.device), obs["ee_quat"].to(self.device)], dim=-1
        )                                                      # (N,7) wxyz
        object_pos = obs["object_pos"].to(self.device)         # (N,3) GT

        if self.oracle_pose == "noisy":
            object_pos = perturb_object_pos(
                object_pos, self._offset, self.noise_cfg, self._gen
            )

        return self.sm.compute(ee_pose, object_pos, self._place_pos)   # (N,8)

    def reset(self, env_ids: list[int] | None = None) -> None:
        # SM 狀態機重置
        self.sm.reset_idx(env_ids)
        # per-episode 偏移重抽（只重抽被 reset 的 env；None=全部）
        if self.noise_cfg.enabled:
            new = self._sample_offset(self.noise_cfg, self.num_envs, self.device, self._gen)
            if env_ids is None:
                self._offset = new
            else:
                idx = torch.tensor(env_ids, dtype=torch.long, device=self.device)
                self._offset[idx] = new[idx]
