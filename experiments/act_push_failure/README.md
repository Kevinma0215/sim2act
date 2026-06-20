# ACT push failure — a reproducible root-cause analysis

> Why the push ACT policy **never touches box-1 and drives diagonally toward box-2 / the table corner**.
> Every claim below maps to a piece of reproducible evidence. Control group: the *same* pipeline on the
> barrier task, which succeeds.

## TL;DR — root cause

The push policy learns to rely **almost entirely on the moving, first-person wrist camera and barely uses
the static overhead camera**. The upstream cause is **box-1 initial randomization of only ±3 cm (too narrow)
plus short demos**. In closed loop, the moment the wrist view drifts from the demos it is out-of-distribution
→ a covariate-shift spiral → the policy falls back to a vision-independent "run for the corner" prior.
Barrier, with wide randomization (±13/±7 cm) and reliance on the robust overhead camera, succeeds under the
identical pipeline.

## How to reproduce

```bash
conda activate lerobot                          # needs lerobot 0.5.2 (same env as eval)
bash scripts/bootstrap_assets.sh --minimal      # fetch dataset + checkpoint if not already local
bash experiments/act_push_failure/run_all.sh
```

Outputs land in `results/`:
- `push_replay.log` / `push_summary.json`
- `barrier_replay.log` / `barrier_summary.json` (control group)
- `images/push_{wrist,overhead}_*.png` (training images)

> Pure dataset + checkpoint — **no simulator required**; finishes in a few minutes.

## Experiment ↔ inference ↔ evidence

| Experiment | What it does | Evidence (push) | Conclusion |
|---|---|---|---|
| **E1 Teacher-forcing** | feed ground-truth demo obs frame-by-frame; compare predicted vs recorded action | EE-xy L1 = **0.011 m**; overall 0.0087 | ✅ pipeline correct, the model *did* learn → rules out version/normalizer mismatch, under-training, mean-collapse |
| **E2 Per-camera ablation** | black out overhead / wrist separately | black-wrist Δ = **0.197**; black-overhead Δ = **0.038** | push relies **heavily on wrist**; rules out causal confusion (it over-uses vision, not ignores it) |
| **E2 where it goes** | where the policy drives when a camera fails | black-wrist → EE stalls at **[0.64, 0.25]** (past box-2, toward the corner) | exactly reproduces the failure symptom → "wrist failure ⇒ observed behavior" |
| **Control: barrier** | same script on the successful barrier task | black-overhead Δ = **0.089**; black-wrist Δ = **0.027** | barrier relies on the **robust overhead** → explains why barrier succeeds and push fails |
| **E3 dump images** | dump training wrist/overhead frames | wrist frames are non-black, genuine first-person view | training images are fine; the wrist view moves with the EE → fragile viewpoint |

### Key numbers side by side (push vs barrier)

| | black-overhead Δ | black-wrist Δ | primary reliance | eval result |
|---|:---:|:---:|---|:---:|
| **push** | 0.038 | **0.197** | wrist (fragile) | ❌ |
| **barrier** | **0.089** | 0.027 | overhead (robust) | ✅ |

## Why push leans on wrist while barrier leans on overhead (identical camera config)

| Factor | push | barrier |
|---|---|---|
| box init DR | **±3 cm** (`envs/tasks/push/rl/train_env.py`) | **±13/±7 cm** (`envs/tasks/barrier/collect_env.py`) |
| demo length × count | ~40 frames × 50 | ~287 frames |
| task nature | low-contact push (wrist near the object, strongly action-correlated) | pick-place (overhead sees the whole workspace) |

Too-narrow DR → the static overhead view barely changes across demos → no discriminative signal → the policy
latches onto the wrist camera (which *does* change with the action) as a shortcut.

## Potential fixes (by ROI)

1. **Widen push-collection DR**: raise the box init `pose_range` from ±3 cm to **±10–13 cm** (aligning with
   barrier), re-collect demos with the RL expert (cheap), and retrain. Packaged as one command —
   **[`scripts/fix_push_widen_dr.sh`](../../scripts/fix_push_widen_dr.sh)** (DR via the `PUSH_BOX_DR` env var;
   train / collect / eval stay consistent). Validate by re-running `act_camera_ablation.py` and checking that
   the camera reliance flips.
2. **Force the robust view**: retrain overhead-only (drop wrist) as a fast confirmation of the diagnosis.
3. Collect more / longer demos; augment the wrist image (crop / color jitter).
4. **DAgger / action-noise during collection** → cover off-trajectory wrist views, directly attacking the
   covariate shift.

## Files

- `act_camera_ablation.py` — the main diagnostic (E1 teacher-forcing + E2 per-camera ablation); writes JSON.
- `dump_obs_images.py` — dump training images (E3).
- `run_all.sh` — one-command reproduction (push + barrier control + images).
- `results/` — the evidence (logs / JSON / PNGs).

> A narrative write-up of this analysis (with the before→after fix) lives in
> [`docs/case-study-push.md`](../../docs/case-study-push.md).
