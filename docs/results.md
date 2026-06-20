# Results

Consolidated evaluation results for the **sim2act** simulation data engine on NVIDIA Isaac Lab. Three Franka manipulation tasks — `pick`, `barrier` (pick-over-barrier, prehensile), and `push` (box-into-box-to-corner, non-prehensile) — built on a single pipeline: a **privileged oracle** collects high-quality demonstrations, which an **ACT** (Action Chunking Transformer) policy distils into a camera-only closed-loop controller. The oracle may read ground-truth object pose; the distilled policy sees only the two camera images plus proprioception. That asymmetry is deliberate: the quantity being measured is visual and spatial robustness the policy must learn that the oracle never needed.

> **Headline:** On `barrier`, the distilled student **beats its privileged teacher** — ACT reaches **90%** in-distribution success vs. the state-machine oracle's **75%**. The policy is not merely copying the demonstrations; inside the trained regime it is *more* robust than the controller that generated them. The same pipeline applied to `push` currently scores **0%** (pre-fix). That contrast is what makes this useful as a diagnostic: holding the pipeline fixed and varying only the task isolates *why* distillation succeeds or fails (see [Camera ablation](#3-camera-ablation--what-the-policy-relies-on) and [Root cause](#root-cause-of-the-push-failure)).

All numbers below are measured. The `push` after-fix retrain is held and **not yet run**; rows that would contain after-fix numbers are marked `_(pending fix run)_` and contain no fabricated values.

---

## Setup (common to all tasks)

| Component | Value |
|---|---|
| Simulator | NVIDIA Isaac Lab, Franka Panda arm |
| Sensors | overhead RGB-D (224×224) + wrist RGB (224×224) + joint pos/vel/torque + dual fingertip contact forces |
| Action space | 8-D: 7-D IK-absolute end-effector pose (`x, y, z, qw, qx, qy, qz`) + 1 gripper |
| Control rate | ~50 Hz |
| Distilled policy | ACT (Action Chunking Transformer); inputs = overhead + wrist RGB + proprioception only (no privileged pose) |
| `barrier` teacher | hand-written Warp state machine (sufficient where physics is stable) |
| `push` teacher | PPO RL policy (`rsl_rl`), 4096 parallel envs; the push is too physically unstable for an open-loop state machine |

Two conda environments are used: **`isaaclab`** (sim: demo collection, PPO RL, LeRobot conversion, in-sim eval, and ACT training in the fix pipeline) and **`lerobot`** (lerobot 0.5.2; runs the no-simulator failure analysis — teacher-forcing replay and camera ablation, which need only the dataset + checkpoint, no Isaac Sim).

> **Extension point — large VLA backbones (UNVALIDATED).** `OpenVLAWrapper` is wired into the eval harness (`eval/vla_wrapper.py`, selectable via `scripts/eval/policy.py --policy openvla`) as the integration seam for OpenVLA / Octo / π₀-class models. It has **not** been validated end-to-end on these tasks — no success numbers exist for it and none are claimed here. It is a forward hook, not a result.

---

## 1. Per-task success

Success rate of the distilled ACT policy vs. its privileged oracle, in-distribution (training initialization range), unless noted.

| Task | Distilled ACT | Privileged oracle | Notes |
|---|:---:|:---:|---|
| **barrier** (pick-over-barrier) | **90%** | 75% (SM oracle) | **Student beats teacher** in-distribution. Replan = 50 actions/chunk (tuned; see below). |
| **push** (box→box→corner), pre-fix | **0%** | ~98.5% PPO teacher (training success) | Policy skips box-1 and drives straight at box-2 — diagnosed covariate-shift failure (see root cause). |
| **push**, after fix | `_(pending fix run)_` | ~98.5% PPO teacher | Fix = widen `push` init DR; retrain held. No after-fix number is available. |
| **pick** | demonstrations collected | shared pick-and-place SM | Demonstration set collected; full ACT success eval not reported here. |

Notes:
- **barrier 90% > 75% is the central finding.** The 75% oracle is a geometric state machine reading ground-truth pose; the 90% ACT sees only cameras. Inside the demonstrated range the end-to-end policy is more robust than the modular pose+planner controller it distilled from.
- The **push 0%** is *not* a missing experiment — it is a reproduced, diagnosed failure (the model demonstrably learned the demos; see [§4](#4-teacher-forcing--the-model-learned-the-demos)). The PPO teacher itself solves the task (~98.5% training success across 4096 parallel envs, per the original report), so the data and the oracle are sound; the failure is in what the *vision* policy latched onto.
- **barrier replan frequency** is an inference-only lever (no retraining): executing 50 actions per replan (vs. the 100-step default chunk, effectively open-loop over a ~287-step episode) is what raises in-distribution success to the 90% operating point.

---

## 2. Barrier — OOD spatial generalization

Because the policy learns the task from images, it should **interpolate** inside the demonstrated initialization range but is not expected to **extrapolate** beyond it. Tested at two initialization scales — the training range (`×1.0`) and that range expanded by 50% to add an unseen outer ring (`×1.5`) — 20 rollouts each, cube-at-rest-within-8 cm success criterion.

| Initialization scale | Coverage | Policy (ACT) | SM oracle (GT pose) |
|---|---|:---:|:---:|
| **×1.0** | inside training range | **90%** | 75% |
| **×1.5** | training range + unseen outer ring | **55%** | 75% |

Interpretation:
- **The ranking inverts out of distribution.** The ACT policy drops from 90% → 55% while the oracle, a geometric controller reading ground-truth pose, holds a flat 75% because it extrapolates by construction.
- The drop is a **generalization gap, not an impossible task**: the oracle solves those same outer-ring starts (stable 75% across both scales), so the failures are spatially localized to the unseen ring, and the success/failure boundary tracks the *training box* rather than task difficulty. This is exactly what image-based interpolation predicts.
- **Fairness caveat.** The 75% baseline here reads *ground-truth* pose, which is immune to the lighting/clutter/pose error a camera-only policy faces. The intended apples-to-apples baseline is a noisy-pose oracle (the same state machine fed an *estimated* pose), so both pipelines see realistic perception; per the original report that comparison is still pending and is not the source of these numbers.
- Region/initialization analysis and the top-down success/failure map are produced by `tools/viz/eval_ood.py` (training range encoded as `x ∈ [0.37, 0.63]`, `y ∈ [0.18, 0.32]`; pure numpy + matplotlib, runnable without Isaac Lab). The next lever this points to is **wider, uniformly covered data and a pretrained spatial prior**, not more training steps.

---

## 3. Camera ablation — what the policy relies on

Per-camera input ablation run **without** the simulator: for real demonstration frames, blank one camera and measure how much the policy's predicted action changes vs. full observation, `Δ = mean_t ‖a_full(t) − a_blank-cam(t)‖`. A large Δ means the policy depends heavily on that camera. Source: `tools/viz/push_camera_sensitivity.py` (and `experiments/act_push_failure/act_camera_ablation.py`); numbers from `experiments/act_push_failure/results/{push,barrier}_summary.json`.

| Task | Δ blank overhead | Δ blank wrist | Primary reliance | Eval outcome |
|---|:---:|:---:|---|:---:|
| **push** | 0.038 | **0.197** | wrist (moving / fragile) | fail (0%) |
| **barrier** | **0.089** | 0.027 | overhead (static / robust) | success (90%) |

One-line interpretation: **the successful policy leans on the static overhead camera; the failing one leans on the moving wrist camera.** The `push` policy's heavy wrist reliance (Δ 0.197 vs. 0.038) is a *shortcut* — the wrist view is tightly coupled to the action, so it fits easily in-distribution but goes out-of-distribution the instant the closed-loop trajectory drifts. Direct corroboration: when the wrist image is blanked, the push policy's predicted EE target collapses to `[0.64, 0.25]` (past box-2, toward the corner) — i.e. blanking the wrist reproduces the exact observed failure behavior. `barrier`, by contrast, relies on the viewpoint-stable overhead camera (Δ 0.089 vs. 0.027), which is why the same pipeline generalizes there.

---

## 4. Teacher-forcing — the model learned the demos

To rule out a broken inference path, under-training, or mean-collapse, the model is fed the demonstration's ground-truth observations frame-by-frame and its predicted action is compared to the recorded action.

| Task | Teacher-forcing EE-xy L1 |
|---|:---:|
| **push** | **0.011 m** |
| barrier | 0.006 m |

The push EE-xy L1 of **0.011 m** proves the ACT model *did* learn the demonstrations and the inference pipeline is correct. Combined with §3, this is decisive: the push failure is **not** model capacity, data quality, normalization mismatch, under-training, or mean-collapse — it is a closed-loop covariate-shift failure driven by reliance on the fragile egocentric (wrist) camera.

---

## Root cause of the push failure

The diagnosis (`experiments/act_push_failure/`) chains the evidence above into a single mechanism:

1. **Init DR is too narrow.** The `push` box initialization is randomized by only **±3 cm**, vs. **±13 / ±7 cm** for `barrier`.
2. **The static overhead camera becomes uninformative.** With ±3 cm of variation, the overhead view is nearly identical across every demo, so it carries little signal about *where to push*.
3. **The policy takes the wrist-camera shortcut.** Lacking a discriminative overhead signal, the policy latches onto the moving wrist camera (which *does* vary with the action) — confirmed by the ablation (Δ 0.197 wrist vs. 0.038 overhead).
4. **Closed-loop covariate-shift spiral.** At inference the wrist view goes out-of-distribution as soon as the trajectory drifts; errors amplify and the policy regresses to a vision-free prior — skipping box-1 and driving straight at box-2.

This is the *same* covariate-shift mechanism quantified by the barrier replan-frequency study, but the contact-rich push has no recovery margin, so it surfaces as total failure rather than a degraded success rate.

### The fix (held, not yet run)

Widen the push init DR to **±10–13 cm** (matching barrier's magnitude) so the static overhead camera regains discriminative power and the wrist-view coverage broadens. DR is plumbed through the `PUSH_BOX_DR` environment variable so collection, training, and eval stay consistent (`envs/tasks/push/rl/train_env.py`). The end-to-end pipeline (re-train PPO → re-collect demos → re-convert to LeRobot → re-train ACT) is packaged as a one-shot script:

```bash
conda activate isaaclab
./scripts/fix_push_widen_dr.sh      # widen DR, retrain teacher, recollect, retrain ACT
```

Because demonstrations are generated automatically by the RL teacher, re-collection is cheap. **The after-fix success number is `_(pending fix run)_`.** The expected verification (per `experiments/act_push_failure/`) is that the camera ablation *inverts* — blank-overhead Δ grows and blank-wrist Δ shrinks — indicating the policy has switched to the robust overhead camera. No after-fix numbers are reported until that run completes.

---

## Reproducing the analysis

The failure analysis is dataset-only (no simulator) and runs in the `lerobot` env in minutes:

```bash
conda activate lerobot
bash experiments/act_push_failure/run_all.sh
```

Outputs land in `experiments/act_push_failure/results/`:
- `push_summary.json` / `barrier_summary.json` — teacher-forcing L1 + per-camera ablation Δ (the numbers in §3 and §4).
- `push_replay.log` / `barrier_replay.log` — replay logs.
- `images/` — dumped training frames (overhead + wrist).

OOD spatial analysis (§2) and the camera-sensitivity plot (§3) are regenerated by `tools/viz/eval_ood.py` and `tools/viz/push_camera_sensitivity.py` respectively.
