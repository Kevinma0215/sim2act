# Case Study: Why the ACT Push Policy Scored 0% — A Camera-Reliance Shortcut

A post-mortem of a hard, total failure in the sim2act data engine: an ACT (Action Chunking Transformer) policy trained on RL-expert demonstrations that **never touches the box it is supposed to push**, and drives straight for the corner instead. The same perception stack and training pipeline succeed on the `barrier` task, which gives us a clean control group and turns "the model is bad" into a specific, falsifiable root cause.

Every number below is reproducible from `experiments/act_push_failure/` (no simulator required). Sources:

- `experiments/act_push_failure/act_camera_ablation.py` — the diagnostic (E1 teacher-forcing + E2 per-camera ablation).
- `experiments/act_push_failure/results/push_summary.json`, `experiments/act_push_failure/results/barrier_summary.json` — the evidence.
- `experiments/act_push_failure/README.md`, `experiments/act_push_failure/REPORT_SECTION.md` — the original (Chinese) analysis this English case study is promoted from.

---

## 1. Problem

**Task.** Push `box1` into `box2`, then push `box2` into the table corner. The teacher is a PPO policy (privileged state observations, 4096 parallel envs, ~98.5% training success per the original report); we collect successful rollouts as demonstrations and train ACT on the RGB + proprioception observation that a real robot would have.

**Symptom.** The trained ACT push policy has **0% closed-loop success (pre-fix)**. It does not approach `box1` at all. From the very first step the end-effector drives diagonally forward — past `box2` — toward the corner of the table, as if the boxes were not there.

**Why this is alarming.** The exact same sensor suite (overhead RGB-D 224×224 + wrist RGB 224×224 + joint pos/vel/torque + dual fingertip contact forces; 8D action = 7D IK-absolute EE pose + 1 gripper; ~50 Hz control) and the same `collect → LeRobot convert → ACT train → eval` pipeline produce a **working** `barrier` policy that reaches **90% in-distribution success and actually beats its 75% SM oracle teacher** (OOD at `init_scale` 1.5 drops to 55%). So the failure is not in ACT, the wrapper, or the data plumbing in general — it is specific to the push setup. The job of this case study is to localize it.

---

## 2. Root Cause (one paragraph)

The push policy **learned to rely almost entirely on the moving, egocentric wrist camera, and to essentially ignore the static overhead camera.** The wrist view is tightly correlated with the action (the camera rides the end-effector), so it is trivially easy to fit in-distribution and yields a low training loss — but it is fragile. In closed loop, the moment the executed trajectory deviates slightly from the demonstrations, the wrist camera sees a viewpoint that never appeared in training (out-of-distribution); the action error grows, which moves the wrist view further off-distribution, which grows the error again — a textbook **covariate-shift spiral**. The policy collapses back to a vision-independent prior: "drive to the corner."

The upstream cause is the **data distribution, not the model.** Push initialized the boxes with only **±3 cm** of domain randomization (`PUSH_BOX_DR`, default `0.03`, in `envs/tasks/push/rl/train_env.py`). Across every demo the static overhead camera therefore sees almost the same picture, so it carries no discriminative signal about *where* to push. The policy takes the path of least resistance and latches onto the one input that *does* vary with the action — the wrist camera — as a shortcut. Barrier, by contrast, randomizes by **±13 / ±7 cm**, which forces the policy onto the viewpoint-robust overhead camera, and so it generalizes.

---

## 3. Evidence

The analysis runs as two dataset-only experiments (no Isaac Sim), with `barrier` as the control group. Both are produced by a single script, `act_camera_ablation.py`, which loads one demo episode and feeds each recorded frame through **the exact same `ACTLocalWrapper`** used at eval time (same `ACTPolicy`, same pre/post-processors).

### E1 — Teacher-forcing replay (rules out under-training / normalizer / mean-collapse)

Feed the model the recorded ground-truth observation frame by frame and compare its predicted action against the recorded action. If this L1 is small, the inference path is correct and **the model genuinely learned the demonstrations**.

| Metric (push, episode 0, 40 frames) | Value |
|---|---|
| Mean L1, all 8 action dims | 0.0087 |
| **Mean L1, EE-xy** | **0.011 m** |

An end-effector-xy reproduction error of **0.011 m** on teacher-forced demo frames is tight. This eliminates the cheap explanations: it is **not** a LeRobot/normalizer version mismatch, **not** under-training, and **not** mean-collapse (the model is not emitting a constant). The model learned the mapping; the failure must be about *which input it learned to trust* and what happens when that input goes off-distribution in closed loop.

### E2 — Per-camera ablation (locates the shortcut)

For the same frames, black out one camera at a time and measure how far the predicted EE-xy target moves (`|Δ|`, meters). A large shift = the policy depends heavily on that camera.

| Task | Black overhead Δ | Black wrist Δ | Primary reliance | Closed-loop eval |
|---|:---:|:---:|---|:---:|
| **push** | 0.038 | **0.197** | **wrist (fragile)** | Fail (0%) |
| **barrier** | **0.089** | 0.027 | **overhead (robust)** | Success (90%) |

The push numbers are decisive: blacking the **wrist** moves the target by **0.197 m** while blacking the **overhead** barely moves it (**0.038 m**) — a ~5× asymmetry. The push policy is heavily wrist-dependent. (Note this is the *opposite* of causal confusion / ignoring the cameras — the policy over-relies on vision, just on the *wrong* camera.)

**The blacked-wrist target reproduces the failure symptom exactly.** With the wrist camera removed, the push policy's mean EE-xy target collapses to **[0.64, 0.25]** — past `box2`, out toward the corner — the very behavior observed in closed-loop rollouts (`black_wrist_mean_xy` in `push_summary.json`). This closes the causal loop: *wrist view fails ⇒ the exact behavior we see*. In closed loop the wrist view does not need to be blacked out; covariate shift degrades it continuously, with the same effect.

### The barrier control group (why barrier succeeds and push fails)

Barrier is the same code path with a working outcome, and its ablation is **mirror-imaged**: it depends on the **overhead** camera (Δ = 0.089) and is nearly indifferent to the wrist (Δ = 0.027). The overhead camera is static and sees the whole scene, so its view is stable under trajectory deviations — there is no covariate-shift spiral to fall into. This is exactly why barrier generalizes and push does not, and it confirms the difference is the *learned camera reliance*, not anything else in the stack.

### Why the same camera config yields opposite reliance

The two tasks share an identical camera rig; only the data distribution and task geometry differ:

| Factor | push | barrier |
|---|---|---|
| Box init DR | **±3 cm** (`PUSH_BOX_DR`, `envs/tasks/push/rl/train_env.py`) | **±13 / ±7 cm** (`envs/tasks/barrier/collect_env.py`) |
| Demo length × count | ~40 frames × 50 | ~287 frames |
| Task nature | low, in-contact pushing (wrist sits near the object, highly action-correlated) | pick-and-place (overhead sees the global layout) |

Narrow DR ⇒ the static overhead view is nearly constant across all demos ⇒ no discriminative signal ⇒ the policy grabs the action-correlated wrist camera as a shortcut. (A supporting E3 check dumps the training images and confirms they are not blank — push wrist frames have mean intensity ≈115 — so this is a learned-reliance problem, not corrupt data.)

**Conclusion.** The failure is not model capacity, data quality, or the inference implementation. It is a **learned dependence on a fragile egocentric camera, caused upstream by too-narrow initial-state randomization.**

---

## 4. The Fix

Widen push initial-state randomization to match the barrier scale, regenerate demos with the RL expert (cheap, fully automatic), and retrain ACT. DR is controlled by the `PUSH_BOX_DR` environment variable, which is read by a single `PushEventCfg` shared across train / collect / eval, so one setting stays consistent end-to-end.

```bash
conda activate isaaclab
SPEEDRUN=1 ./scripts/fix_push_widen_dr.sh   # verify the whole pipeline first (small run)
./scripts/fix_push_widen_dr.sh              # full: PUSH_BOX_DR ±10–13 cm, PPO → 50 demos → ACT
```

The script (`scripts/fix_push_widen_dr.sh`) runs the full pipeline with the box init DR widened to the barrier scale (**±10–13 cm**, vs barrier's ±13/±7 cm). It exports the radius through `PUSH_BOX_DR`; the script's `BOX_DR` default is `0.10` (±10 cm) and is overridable (e.g. `BOX_DR=0.12`). The steps: retrain PPO (4096 envs) → export TorchScript policy → re-collect demos with cameras on → convert to LeRobot → retrain ACT.

**Mechanism.** Wider DR makes the overhead camera vary meaningfully across demos, restoring its discriminative signal, while also broadening wrist-view coverage so off-trajectory viewpoints are less out-of-distribution. Both pressures push the policy off the wrist shortcut.

**Expected primary signal (the falsifiable prediction).** Re-run the *same* `act_camera_ablation.py` on the retrained checkpoint. We expect the reliance to **flip toward overhead** — i.e. the **black-overhead Δ rises** and the **black-wrist Δ falls** — converging toward the barrier-like profile (overhead Δ > wrist Δ). Honest read-out criteria, defined in advance:

- **Success:** black-overhead Δ becomes clearly larger than black-wrist Δ **and** closed-loop push success rises well above 0%.
- **Partial:** the camera-reliance asymmetry shrinks or flips, but closed-loop success is still low → DR helped but is not sufficient on its own; escalate to the secondary mitigations below.
- **No change:** ablation profile and 0% success persist → the wrist shortcut is not driven by DR alone; revisit the hypothesis rather than tuning blindly.

**Secondary mitigations, by ROI** (if the DR fix is only partial):

1. Retrain an **overhead-only** variant (drop the wrist camera). If that alone works, it 100% confirms the wrist-dependence diagnosis.
2. Collect more and longer demos; add wrist-image augmentation (crop / color jitter).
3. **DAgger** or inject action noise during collection to cover off-trajectory wrist viewpoints — directly attacking the covariate shift.

---

## 5. Before → After

The retrain is intentionally held, so the after-fix column is a placeholder. **No after-fix numbers are fabricated.**

| Signal | Before (±3 cm DR) | After (±10–13 cm DR) |
|---|:---:|:---:|
| Black-overhead Δ (m) | 0.038 | _(pending fix run)_ |
| Black-wrist Δ (m) | 0.197 | _(pending fix run)_ |
| Primary camera reliance | wrist (fragile) | _(pending fix run)_ |
| Teacher-forcing EE-xy L1 (m) | 0.011 | _(pending fix run)_ |
| Closed-loop push success | 0% | _(pending fix run)_ |

Target shape of the "after" column: overhead Δ > wrist Δ (barrier-like), with closed-loop success well above 0%.

---

## 6. Reproduce (~5 min, no simulator)

The entire diagnostic runs off the saved dataset + checkpoint — no Isaac Sim needed. It uses the `lerobot` conda environment (lerobot 0.5.2), the same one used for the no-simulator failure analysis.

```bash
conda activate lerobot
bash experiments/act_push_failure/run_all.sh
```

Outputs land in `experiments/act_push_failure/results/`:

- `push_summary.json` / `push_replay.log` — E1 + E2 for push.
- `barrier_summary.json` / `barrier_replay.log` — the control group.
- `images/push_{wrist,overhead}_*.png` — dumped training frames (E3).

To validate a retrained checkpoint, point the same script at the new dataset/model (see the eval and ablation commands printed at the end of `scripts/fix_push_widen_dr.sh`) and check whether the camera-reliance asymmetry has flipped.

---

## Appendix — Notes and caveats

- **Numbers** are quoted verbatim from `push_summary.json` / `barrier_summary.json`. The barrier black-overhead Δ is `0.089` (the raw JSON stores `0.08947…`; the original Chinese README/REPORT_SECTION round it to `0.090`).
- **OpenVLA / Octo / π0** are an extension point in this repo: `OpenVLAWrapper` is wired but **unvalidated** — this case study concerns ACT only and makes no claim about those backbones.
- **The "after" column is unverified.** Treat the fix as a hypothesis with a pre-registered, falsifiable success criterion, not a settled result.
