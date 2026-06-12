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

2. Two episode-end triggers
   a) env-terminated / truncated (dones=True)
      The RL environment detected a terminal event (e.g. object fell off table
      or env episode_length_s exceeded). The env auto-reset is already done.
      We record the result and reset only our bookkeeping.
   b) max_steps timeout (our controlled end)
      We count steps per env and cut the episode when step_per_env >= max_steps.
      This gives a consistent comparison budget. We manually call _reset_idx().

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

# ── Place target: must match scripted SM ────────────────────────────────────────
# x=0.5 (forward), y=0.2 (rightward), z=0.02 (table surface)
_PLACE_POS_LOCAL = torch.tensor([0.5, 0.2, 0.02])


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
        output_dir:        str   = "results",
        device:            str   = "cuda:0",
    ):
        self.env               = env
        self.policy            = policy
        self.num_rollouts      = num_rollouts
        self.max_steps         = max_steps
        self.success_threshold = success_threshold
        self.task_lang         = task_lang
        self.output_dir        = Path(output_dir)
        self.device            = device

        self.num_envs = env.unwrapped.num_envs

        # Place target tensor broadcast to (N, 3)
        self._place_pos = (
            _PLACE_POS_LOCAL.to(device)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )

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
                "episodes":     List[{episode, env_id, success, steps, end_reason}]
            }
        Also writes results/eval_YYYY-MM-DD_HH-MM-SS.json.
        """
        results:       list[dict]  = []
        completed                  = 0
        step_per_env  = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # Latch: True if object was within threshold of target at any point this episode
        success_latch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Initial reset
        self.env.reset()
        self.policy.reset()
        actions = self._blank_actions()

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

                # ③ Update per-env success latch
                # Success = object near target AND gripper is open (object released).
                # Using actions[:, 7] (last sent gripper command) as proxy for gripper
                # state — avoids multi-step mechanical delay of reading joint angles.
                dist    = self._dist_to_target()
                gripper = actions[:, 7]                          # +1=open, -1=close
                placed  = (dist < self.success_threshold) & (gripper > 0.0)
                success_latch |= placed

                # ④ Determine which envs just ended this step
                timeout_mask = step_per_env >= self.max_steps
                episode_end  = dones | timeout_mask

                if episode_end.any() and completed < self.num_rollouts:
                    end_ids          = episode_end.nonzero(as_tuple=False).squeeze(-1)
                    manual_reset_ids = []

                    for env_id_t in end_ids:
                        if completed >= self.num_rollouts:
                            break
                        env_id = env_id_t.item()

                        ep_success    = success_latch[env_id].item()
                        ep_steps      = episode_steps[env_id].item()
                        ep_end_reason = "env_done" if dones[env_id].item() else "timeout"

                        results.append({
                            "episode":    completed + 1,
                            "env_id":     env_id,
                            "success":    bool(ep_success),
                            "steps":      ep_steps,
                            "end_reason": ep_end_reason,
                        })
                        completed += 1

                        n_success = sum(r["success"] for r in results)
                        self._log_episode(completed, env_id, ep_success,
                                          ep_steps, n_success, ep_end_reason)

                        # Env-terminated: GymnasiumEnv already auto-reset.
                        # Timeout: we must manually reset.
                        if not dones[env_id].item():
                            manual_reset_ids.append(env_id)

                        # Reset per-env bookkeeping
                        success_latch[env_id] = False
                        step_per_env[env_id]  = 0
                        episode_steps[env_id] = 0
                        actions[env_id]       = self._blank_actions()[0]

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

        elapsed = time.time() - t0
        return self._finalize(results, elapsed)

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _dist_to_target(self) -> torch.Tensor:
        """Compute L2 distance from each object to the place target. Returns (N,)."""
        origins    = self.env.unwrapped.scene.env_origins
        object_pos = self.env.unwrapped.scene["object"].data.root_pos_w - origins
        return (object_pos - self._place_pos).norm(dim=-1)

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
