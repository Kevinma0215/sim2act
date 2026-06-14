"""
eval/eval_runner.py
Multi-environment VLA policy rollout loop with success tracking.

Design decisions
----------------

1. Latch success (not terminal check)
   The GymnasiumEnv auto-resets an env the moment it terminates,
   so checking object position AFTER step() when terminated=True would
   read the already-reset state. Instead, a per-env boolean latch is set
   to True whenever the object is within `success_threshold` of the target
   at any step during the episode. At episode end, the latch value is used.

2. Three episode-end triggers
   a) env-terminated / truncated (dones=True)
      The RL environment detected a terminal event (e.g. object fell off table
      or env episode_length_s exceeded). The env auto-reset is already done.
      We record the result and reset only our bookkeeping.
   b) max_steps timeout (our controlled end)
      We count steps per env and cut the episode when step_per_env >= max_steps.
      This gives a consistent comparison budget. We manually call _reset_idx().
   c) success early-stop (success_hold_steps)
      End the episode as soon as the success condition holds for success_hold_steps
      consecutive steps → `steps` becomes meaningful (steps-to-success) and eval is
      much faster (no idle run to max_steps after the task is achieved). dones=False
      here, so we manually _reset_idx() like (b).

3. Success criterion: geometric latch
   success_latch[i] = True  iff  ‖object_pos[i] - place_pos‖ < success_threshold
   at any step in the episode.
   Default threshold: 5 cm (0.05 m), same scale as State Machine position_threshold.

4. Place target: must match collect_demos.py / run_scripted_pick_place.py
   place_pos = [0.5, 0.2, 0.02]  (env-local, metres)
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import torch

from eval.vla_wrapper import VLAWrapper
from eval.obs_adapter import build_obs_dict
from envs.tasks.task_presets import PICK_PLACE_TARGET

# ── Place target fallback（pick 預設）：與 task_presets 單一來源 ───────────────────
# 一般情形 eval_policy 已從 registry 把正確 place_pos 傳入；此處僅作 place_pos=None 的後備。
_PLACE_POS_LOCAL = torch.tensor(PICK_PLACE_TARGET)


class EvalRunner:
    """
    Run VLA policy evaluation episodes in Isaac Lab (multi-env parallel).

    Args:
        env:               GymnasiumEnv from gym.make()
        policy:            VLAWrapper instance (DummyVLAWrapper or real model)
        num_rollouts:      total number of episodes to evaluate
        max_steps:         per-episode step budget before forced timeout
        success_threshold: L2 distance (metres) for object-to-target success latch
        task_lang:         language instruction string passed to VLA model
        output_dir:        directory to write eval_TIMESTAMP.json
        device:            torch device string
    """

    def __init__(
        self,
        env,
        policy:            VLAWrapper,
        num_rollouts:      int   = 20,
        max_steps:         int   = 300,
        success_threshold: float = 0.05,
        task_lang:         str   = "pick up the cube and place it on the target",
        output_dir:        str   = "_out/eval",
        device:            str   = "cuda:0",
        place_pos:         tuple[float, float, float] | None = None,
        target_object:     str   = "object",
        require_gripper_open: bool = True,
        chained_object:    str | None = None,
        chained_gap:       float = 0.12,
        success_hold_steps: int = 1,
        video_recorder=None,
    ):
        self.env               = env
        self.policy            = policy
        # demo 影片錄製（只錄 video_recorder.env_id 那個 env；None = 不錄）
        self.video_recorder    = video_recorder
        self.num_rollouts      = num_rollouts
        self.max_steps         = max_steps
        self.success_threshold = success_threshold
        self.task_lang         = task_lang
        self.output_dir        = Path(output_dir)
        self.device            = device
        # 成功判定設定（pick/barrier 用預設；push: target=object2、不要求夾爪張開、需 box1 貼 box2）
        self.target_object        = target_object
        self.require_gripper_open = require_gripper_open
        self.chained_object       = chained_object
        self.chained_gap          = chained_gap
        # success-based 提早終止：連續達標 success_hold_steps 步即結束該 episode
        # （1 = 一達標就停；調高 → 要求「停穩在目標」更嚴格，可能略降 success rate）
        self.success_hold_steps   = max(1, int(success_hold_steps))

        self.num_envs = env.unwrapped.num_envs

        # Place target (env-local). Default = pick-place target; override per task
        # (e.g. barrier target = (0.5, -0.25, 0.055)) so success is measured correctly.
        place_t = (
            torch.tensor(place_pos, dtype=torch.float32)
            if place_pos is not None else _PLACE_POS_LOCAL
        )
        self._place_pos = place_t.to(device).unsqueeze(0).expand(self.num_envs, -1)

    # ── Public API ──────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Execute evaluation rollouts and return a summary dict.

        Returns:
            summary: {
                "policy":       str,
                "task":         str,
                "num_rollouts": int,
                "success_rate": float,
                "avg_steps":    float,
                "total_time_s": float,
                "episodes":     List[{episode, env_id, success, steps, end_reason, init_pos}]
            }
        Also writes _out/eval/eval_YYYY-MM-DD_HH-MM-SS.json.
        """
        results:       list[dict]  = []
        completed                  = 0
        step_per_env  = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Latch: True if object was within threshold of target at any point this episode
        success_latch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 連續達標步數（≥ success_hold_steps → 提早結束該 episode）
        success_streak = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Initial reset
        self.env.reset()
        self.policy.reset()
        actions = self._blank_actions()
        # 每集起始的 cube init pos（寫進 eval JSON → 之後可依 init 位置分箱分析 OOD：SR vs 離牆距離）
        episode_init_pos = self._read_obj_init_pos()

        self._print_header()
        t0 = time.time()

        while completed < self.num_rollouts:
            with torch.inference_mode():
                # ① Step environment
                _, _, terminated, truncated, _ = self.env.step(actions)
                step_per_env  += 1
                episode_steps += 1
                dones = terminated | truncated

                # ② Build obs dict and query VLA for next actions
                obs_dict = build_obs_dict(self.env, self.task_lang)
                actions  = self.policy.predict_action(obs_dict)

                # ②′ demo 影片：擷取本步三視角 frame（相機 buffer 此時已更新）
                if self.video_recorder is not None:
                    self.video_recorder.capture()

                # ③ Update per-env success latch
                # pick/barrier: object 到 target 且夾爪張開（放下）。
                # push: object2 到桌角 且 box1 貼著 box2（鏈式）、不要求夾爪張開（推桿恆閉合）。
                dist    = self._dist_to_target()
                placed  = dist < self.success_threshold
                if self.require_gripper_open:
                    placed = placed & (actions[:, 7] > 0.0)     # +1=open, -1=close
                if self.chained_object is not None:
                    placed = placed & (self._chained_gap() < self.chained_gap)
                success_latch |= placed
                # 連續達標 streak（達標 +1，否則歸零）→ 達 success_hold_steps 即提早結束
                success_streak = torch.where(
                    placed, success_streak + 1, torch.zeros_like(success_streak)
                )
                success_mask = success_streak >= self.success_hold_steps

                # ④ Determine which envs just ended this step（success / env_done / timeout）
                timeout_mask = step_per_env >= self.max_steps
                episode_end  = dones | timeout_mask | success_mask

                if episode_end.any() and completed < self.num_rollouts:
                    end_ids          = episode_end.nonzero(as_tuple=False).squeeze(-1)
                    manual_reset_ids = []

                    for env_id_t in end_ids:
                        if completed >= self.num_rollouts:
                            break
                        env_id = env_id_t.item()

                        ep_success    = success_latch[env_id].item()
                        ep_steps      = episode_steps[env_id].item()
                        if success_mask[env_id].item():
                            ep_end_reason = "success"      # 達標提早結束（steps = 達成步數）
                        elif dones[env_id].item():
                            ep_end_reason = "env_done"
                        else:
                            ep_end_reason = "timeout"

                        results.append({
                            "episode":    completed + 1,
                            "env_id":     env_id,
                            "success":    bool(ep_success),
                            "steps":      ep_steps,
                            "end_reason": ep_end_reason,
                            "init_pos":   [round(v, 4) for v in episode_init_pos[env_id].tolist()],
                        })
                        completed += 1

                        n_success = sum(r["success"] for r in results)
                        self._log_episode(completed, env_id, ep_success,
                                          ep_steps, n_success, ep_end_reason)

                        # demo 影片：被錄的那個 env 一集結束 → 寫出 mp4 並清 buffer
                        if (self.video_recorder is not None
                                and env_id == self.video_recorder.env_id):
                            self.video_recorder.flush(bool(ep_success), int(ep_steps))

                        # Env-terminated: GymnasiumEnv already auto-reset.
                        # Timeout: we must manually reset.
                        if not dones[env_id].item():
                            manual_reset_ids.append(env_id)

                        # Reset per-env bookkeeping
                        success_latch[env_id]  = False
                        success_streak[env_id] = 0
                        step_per_env[env_id]   = 0
                        episode_steps[env_id]  = 0
                        actions[env_id]        = self._blank_actions()[0]

                    # Manual resets for timeout episodes
                    if manual_reset_ids:
                        reset_t = torch.tensor(manual_reset_ids,
                                               dtype=torch.long, device=self.device)
                        self.env.unwrapped._reset_idx(reset_t)
                        self.policy.reset(manual_reset_ids)

                    # Policy reset for env-terminated episodes
                    env_done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
                    if env_done_ids.numel() > 0:
                        self.policy.reset(env_done_ids.tolist())

                    # 剛 reset 的 env 已是新 episode 起始 → 重新擷取其 cube init pos
                    new_init = self._read_obj_init_pos()
                    episode_init_pos[end_ids] = new_init[end_ids]

        elapsed = time.time() - t0
        return self._finalize(results, elapsed)

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _read_obj_init_pos(self) -> torch.Tensor:
        """primary cube（scene['object']，所有 task 皆有）的 env-local 位置 (N,3)。
        在 reset 後呼叫 → 即該 episode 的 cube init pos，寫進 eval JSON 供 OOD 分箱分析。"""
        scene = self.env.unwrapped.scene
        return (scene["object"].data.root_pos_w - scene.env_origins).detach().clone()

    def _dist_to_target(self) -> torch.Tensor:
        """目標物（pick/barrier=object；push=object2）到 place 目標的 L2 距離。Returns (N,)。"""
        origins    = self.env.unwrapped.scene.env_origins
        object_pos = self.env.unwrapped.scene[self.target_object].data.root_pos_w - origins
        return (object_pos - self._place_pos).norm(dim=-1)

    def _chained_gap(self) -> torch.Tensor:
        """push 用：box1(chained_object) 與 box2(target_object) 的 xy 間距。Returns (N,)。"""
        origins = self.env.unwrapped.scene.env_origins
        o1 = self.env.unwrapped.scene[self.chained_object].data.root_pos_w - origins
        o2 = self.env.unwrapped.scene[self.target_object].data.root_pos_w - origins
        return (o1[:, :2] - o2[:, :2]).norm(dim=-1)

    def _blank_actions(self) -> torch.Tensor:
        """
        Return zero actions with identity quaternion (qw=1) and gripper open (+1).

        Format: [x=0, y=0, z=0, qw=1, qx=0, qy=0, qz=0, gripper=+1]
        """
        a = torch.zeros(self.num_envs, 8, device=self.device)
        a[:, 3] = 1.0   # qw = 1 (identity quaternion)
        a[:, 7] = 1.0   # gripper open
        return a

    @staticmethod
    def _print_header():
        print(f"\n{'='*60}")
        print(f"  VLA Eval Harness — FrankaPickVLA")
        print(f"{'='*60}\n")
        print(f"  {'Ep':>4}  {'env':>3}  {'result':>6}  "
              f"{'steps':>6}  {'success':>10}  {'reason'}")
        print(f"  {'-'*55}")

    @staticmethod
    def _log_episode(ep, env_id, success, steps, n_success, reason):
        icon = "✅" if success else "❌"
        print(f"  {ep:4d}  {env_id:3d}  {icon}  "
              f"{steps:6d}  {n_success:>4d}/{ep:<5d}  {reason}")

    def _finalize(self, results: list[dict], elapsed: float) -> dict:
        n            = len(results)
        n_success    = sum(r["success"] for r in results)
        success_rate = n_success / n if n > 0 else 0.0

        # avg_steps: only count successful episodes.
        # Including failed episodes (which exhaust max_steps) inflates the average
        # and makes it meaningless as an efficiency metric.
        success_steps = [r["steps"] for r in results if r["success"]]
        avg_steps     = (sum(success_steps) / len(success_steps)
                         if success_steps else float(self.max_steps))

        summary = {
            "policy":       type(self.policy).__name__,
            "task":         self.task_lang,
            "num_rollouts": self.num_rollouts,
            "success_rate": round(success_rate, 4),
            "avg_steps":    round(avg_steps, 1),
            "total_time_s": round(elapsed, 1),
            "episodes":     results,
        }

        # Write JSON
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ts       = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_path = self.output_dir / f"eval_{ts}.json"
        out_path.write_text(json.dumps(summary, indent=2))

        print(f"\n{'='*60}")
        print(f"  Policy       : {summary['policy']}")
        print(f"  Success Rate : {success_rate:.1%}  ({n_success}/{n})")
        print(f"  Avg Steps    : {avg_steps:.1f}")
        print(f"  Total Time   : {elapsed:.1f}s")
        print(f"  Results →    : {out_path}")
        print(f"{'='*60}\n")

        return summary
