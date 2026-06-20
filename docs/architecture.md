# sim2act — System Architecture

A deep-dive into the `sim2act` simulation data engine for VLA (vision-language-action) imitation learning on NVIDIA Isaac Lab. The engine drives a Franka Panda arm through three manipulation tasks — **pick**, **barrier** (pick over a wall), and **push** (chained two-cube push to a corner) — and turns simulated rollouts into a trained, closed-loop-evaluable ACT policy.

This document is for foundation-model robotics engineers. It is grounded line-by-line in the source; every claim below points to a concrete class and file. It is intentionally honest about what works and what does not (notably: the push task currently fails closed-loop, and the OpenVLA path is wired but unvalidated).

---

## 1. The data engine, end to end

The pipeline is a linear sequence of stages, each owning one transformation. Two of the stages run a *privileged oracle* whose only job is to produce expert trajectories; everything downstream is sensor-only and oracle-agnostic.

```
                        sim2act DATA ENGINE
 ┌───────────────────────────────────────────────────────────────────────────┐
 │                                                                             │
 │  (1) SCENE / ENV CONFIG                                                     │
 │      envs/base/franka_base_env.py                                           │
 │        FrankaCubeLiftEnvCfg → FrankaSensorEnvCfg → FrankaBaseEnvCfg         │
 │        + per-task scene (barrier wall / 2nd cube) via task modules          │
 │            │  Franka + IK-Abs action + overhead RGB-D + wrist RGB           │
 │            │  + dual fingertip contact + RecorderManager                    │
 │            ▼                                                                │
 │  (2) PRIVILEGED ORACLE  ── DUAL DESIGN (§4) ──────────────────────────      │
 │      ┌─────────────────────────────┐   ┌──────────────────────────────┐    │
 │      │ pick / barrier:             │   │ push:                        │    │
 │      │ Warp GPU state machine      │   │ PPO RL teacher (rsl_rl)       │    │
 │      │ controllers/                │   │ envs/tasks/push/rl/           │    │
 │      │   pick_place_cube_sm.py     │   │   train_env.py + ppo_cfg.py   │    │
 │      │   PickAndPlaceSm (10 states)│   │   4096 parallel envs          │    │
 │      └─────────────┬───────────────┘   └───────────────┬──────────────┘    │
 │                    │ desired EE pose + gripper (8D)     │ (x,y,yaw)→IK-Abs  │
 │                    ▼                                    ▼                   │
 │  (3) DEMO COLLECTION (success-only; cameras ON)                            │
 │      scripts/collect/demos.py        (SM: pick / barrier)                   │
 │      scripts/collect/push_rl_demos.py(RL policy replayed w/ sensors)        │
 │            │  RecorderManager exports EXPORT_SUCCEEDED_ONLY                 │
 │            ▼                                                                │
 │  (4) RAW HDF5   _out/datasets/<task>_demos/dataset.hdf5                     │
 │      obs/ {joint_pos,vel,torque, object_pos/quat, object2_*,               │
 │            rgb_overhead, rgb_wrist, depth_overhead,                        │
 │            contact_lfinger/rfinger, ee_pos}   +   actions (T,8 IK-Abs)      │
 │            │                                                                │
 │            ▼                                                                │
 │  (5) LeRobot v3.0 CONVERSION                                               │
 │      data/convert_to_lerobot.py  (LeRobotDataset.create / add_frame /      │
 │            save_episode / finalize)                                         │
 │            │  observation.state (concat), observation.images.{overhead,    │
 │            │  wrist, depth} (MP4), action (8D), per-frame task string       │
 │            ▼                                                                │
 │  (6) ACT IMITATION LEARNING                                               │
 │      LeRobot ACT, trained via `lerobot-train` (scripts/train/act.py wraps  │
 │      it); checkpoint dir = pretrained_model                                │
 │            │  chunked action prediction                                     │
 │            ▼                                                                │
 │  (7) CLOSED-LOOP EVAL                                                      │
 │      scripts/eval/policy.py → eval/eval_runner.py (EvalRunner)             │
 │            VLAWrapper (eval/vla_wrapper.py): ACTLocal / SMOracle /         │
 │            Dummy / OpenVLA   ◄── eval/obs_adapter.py builds the obs dict    │
 │            success-latch → _out/eval/eval_<ts>.json                        │
 └───────────────────────────────────────────────────────────────────────────┘
```

Two design invariants hold across the whole pipeline:

- **One action format everywhere.** The recorded action is always an 8D IK-absolute end-effector pose + gripper (`[x,y,z, qw,qx,qy,qz, gripper]`). The push RL teacher internally outputs only `(x, y, yaw)`, but a dedicated recorder re-expands it to the same 8D before it ever touches HDF5 (§4.2). Downstream (LeRobot, ACT, eval) therefore never knows which oracle produced a demo.
- **One source of truth for sensors.** The camera/contact specs live in exactly one place (`envs/base/franka_base_env.py`) and are inherited by both the collect env and the eval env, so the training and evaluation distributions cannot silently drift (§2).

Two conda environments split the work:

- **`isaaclab`** runs everything that needs the simulator: SM/RL collection, PPO training (`scripts/train/push_rl.py`), LeRobot conversion, ACT training (in the fix pipeline), and closed-loop eval.
- **`lerobot`** (LeRobot 0.5.2) runs the no-simulator failure analysis (teacher-forcing L1 and camera ablation on the dataset alone — see `experiments/act_push_failure/`).

---

## 2. Env-config inheritance (`envs/base/`)

The config chain is deliberately shallow and each layer adds exactly one concern. From `envs/base/franka_base_env.py`:

```
FrankaCubeLiftEnvCfg            (Isaac Lab stock: robot + IK-Abs action + lift task)
   │
FrankaSensorEnvCfg             + overhead RGB-D + wrist RGB cameras       ← perception layer
   ├── FrankaPickVLAEvalEnvCfg + shorter episode; NO recorder            ← eval branch
   │
FrankaBaseEnvCfg               + dual fingertip contact + RecorderManager ← collection layer
   ├── FrankaPickVLAEnvCfg     pick-and-place (single cube)
   └── FrankaBarrierEnvCfg     + barrier wall (envs/tasks/barrier/collect_env.py)
       (push collect: FrankaPushRLCollectEnvCfg also extends FrankaBaseEnvCfg)
```

**`FrankaSensorEnvCfg`** is the single source of truth for perception. In `__post_init__` it attaches `overhead_camera` (224×224, RGB + `distance_to_image_plane`, mounted at `pos=(0.5, 0.0, 1.5)` looking straight down) and `wrist_camera` (224×224 RGB, mounted on `panda_hand`). It also disables the stock LiftEnv `object_pose` command debug marker — that marker is a real scene prim and would otherwise be photographed by both cameras, contaminating both collected data and eval imagery. Disabling only `debug_vis` keeps the command itself available for obs/reward terms.

**`FrankaBaseEnvCfg`** is the collection layer. On top of perception it:
- sets `episode_length_s = 20.0` (≈1000 steps, long enough that the SM finishes before any env timeout/reset),
- flips `robot.spawn.activate_contact_sensors = True` (the stock Franka cfg defaults this off, which would make every contact reading zero),
- adds two `ContactSensorCfg` on `panda_leftfinger` / `panda_rightfinger` (net contact force per fingertip),
- installs an `ActionStateRecorderManagerCfg` with `dataset_export_mode = EXPORT_SUCCEEDED_ONLY` (only successful episodes are written),
- and replaces the stock flat-obs recorder with `PreStepStructuredObsRecorderCfg` (the structured multimodal recorder, §3).

**`FrankaPickVLAEvalEnvCfg`** is the key asymmetry. Rather than inherit from `FrankaBaseEnvCfg` and *turn off* the recorder, the eval branch forks directly off `FrankaSensorEnvCfg`. It is therefore born without a recorder or contact sensors — there is nothing to disable — while still sharing the exact camera config used during collection. It sets `episode_length_s = 10.0`, chosen as a safety margin over the harness budget (`max_steps=300 × control_dt=0.02s = 6.0s`); the actual episode end is owned by `EvalRunner`, not by the env timeout.

### 2.1 How tasks extend the base, and the eval/collect split

Per-task scene deltas are applied in each task's own module and surfaced through a registry, `envs/tasks/task_presets.py`, which is the single source of truth for *both* collect and eval specs.

- **pick** (`FrankaPickVLAEnvCfg`) is a no-op extension of the base — it reuses the single `scene.object` cube; the fixed place target is passed to the state machine by the collect script, not baked into the env.
- **barrier** (`envs/tasks/barrier/collect_env.py`) adds a static collision wall and a `+y` cube spawn via `apply_barrier_scene(cfg)`. Crucially, that same function is called by the barrier *eval* env (`FrankaBarrierVLAEvalEnvCfg`, in `envs/tasks/barrier/eval_env.py`), so the wall geometry, spawn point, and init randomization are guaranteed identical between collection and eval. (A prior bug evaluated barrier against the *pick* env — no wall — guaranteeing 0%; the shared-function design exists specifically to prevent that class of drift.)
- **push** (`envs/tasks/push/eval_env.py`, `FrankaPushVLAEvalEnvCfg`) adds the second cube (`object2`) and pins the closed gripper. Its eval env imports `PushEventCfg` directly from the RL training env so the init-randomization radius (`PUSH_BOX_DR`) is shared by train, collect, and eval from one place.

The registry encodes each task as a `TaskPreset` (collect side) holding an `EvalSpec` (eval side). The lazy `make_env_cfg` / `make_eval_env_cfg` factories defer all env imports until after `AppLauncher` has started Omniverse — a hard ordering constraint noted at the top of the file (env cfg modules must not be imported at module load). `place_target` is defined once per task and shared by collect and eval, eliminating the "place target written in two places" footgun. `compute_success(...)` centralizes the per-task collection success test (`sm_done` for pick, geometric `object_to_target` for barrier).

---

## 3. Observation and action spec

### 3.1 What gets recorded (HDF5 `obs/`)

`PreStepStructuredObsRecorder` (`envs/base/recorders.py`) returns a structured dict each pre-step, which the RecorderManager expands into `obs/<key>`:

| Key | Shape | Meaning |
|---|---|---|
| `joint_pos` | (T, 9) | absolute joint angles |
| `joint_vel` | (T, 9) | joint velocities |
| `joint_torque` | (T, 9) | applied torque / effort |
| `object_pos` / `object_quat` | (T, 3) / (T, 4) | primary cube pose, env-local frame, quat wxyz |
| `ee_pos` | (T, 3) | TCP position (env-local), via `ee_frame` |
| `rgb_overhead` | (T, 224, 224, 3) | uint8 |
| `rgb_wrist` | (T, 224, 224, 3) | uint8 |
| `depth_overhead` | (T, 224, 224, 1) | float32 metres |
| `contact_lfinger` / `contact_rfinger` | (T, 3) | net fingertip contact force (world frame, N) |
| `object2_pos` / `object2_quat` | (T, 3) / (T, 4) | second cube — push only, emitted when `object2` exists in the scene |

Sensor summary: **overhead RGB-D (224×224) + wrist RGB (224×224) + joint pos/vel/torque + dual fingertip contact forces.** IMU was deliberately dropped (design note D4): under a fixed base, hand linear/angular acceleration is recoverable from joint state + FK, so it is redundant.

### 3.2 The 8D action

The action is **8-dimensional**: a 7D IK-absolute end-effector pose `[x, y, z, qw, qx, qy, qz]` (env-local) plus 1 gripper command. The downward EE orientation is `wxyz = [0, 1, 0, 0]` (180° about X). Gripper convention: `+1.0 = open`, `-1.0 = close`. Control runs at ~50 Hz (`control_dt = sim.dt × decimation = 0.01 × 2 = 0.02 s`).

For the SM tasks the recorder uses Isaac Lab's stock `PreStepActionsRecorder` (the SM already emits an 8D IK-Abs pose). For push, the RL action is only 3D, so a custom `PreStepPlanarPushActionRecorder` reads the internally-expanded 7D pose (`_pose_command`) from the action term and appends a constant gripper value (`gripper_value`, default `0.0`) to write 8D — keeping the on-disk format identical (§4.2).

### 3.3 The eval-time observation (`eval/obs_adapter.py`)

At eval time, `build_obs_dict(env, task_lang)` reconstructs a live obs dict from the scene *after* `env.step()` (PhysX updates sensor buffers at step end). It returns `joint_pos`, `joint_vel`, `ee_pos`, `ee_quat` (from the `ee_frame` FrameTransformer), `object_pos`, `object_quat`, `rgb_overhead`, `rgb_wrist`, and `task_lang`. `_get_rgb` normalizes TiledCamera output to 3-channel (dropping alpha if the camera yields RGBA). Note that ACT in practice consumes only a lean state slice (`joint_pos`, `joint_vel`) plus the two RGB images — see §6.

---

## 4. The dual-oracle design

The single most important architectural decision is that **the two task families use two different privileged teachers**, chosen by the geometry of the task, not by convenience.

### 4.1 Pick / barrier → Warp GPU state machine

`controllers/pick_place_cube_sm.py` implements `PickAndPlaceSm`, a finite state machine compiled as a **Warp GPU kernel** (`infer_state_machine`) that runs across all parallel envs in lockstep. It has **10 states** (`PickSmState`):

```
0 REST → 1 APPROACH_ABOVE_OBJECT → 2 APPROACH_OBJECT → 3 GRASP_OBJECT
→ 4 LIFT_OBJECT → 5 MOVE_TO_PLACE → 6 PLACE → 7 LIFT_AFTER_PLACE
→ 8 RETREAT → 9 DONE
```

Each state emits a desired EE transform + a gripper command (`GripperState.OPEN/CLOSE`) and advances when the EE is within `position_threshold` of its target *and* a per-state dwell time (`PickSmWaitTime`) has elapsed. `compute(ee_pose, object_pos, place_pos)` does the wxyz↔xyzw conversions Warp's `wp.transform` expects, launches the kernel, and returns an 8D action (`des_ee_pose` + gripper). `is_done()` reports `sm_state == 9`, which the collect loop uses to latch success.

The state machine is parameterized, not forked: **barrier reuses the very same `PickAndPlaceSm`**, only with raised waypoints. `envs/tasks/barrier/collect_env.py` passes `lift_height=0.50`, `approach_height=0.32`, and `retreat_pos=(0.50, -0.22, 0.45)` so the cube is carried *high over* the wall (wall height `BARRIER_HEIGHT = 0.30 m`, with its top at `z ≈ 0.33` env-local) and only descends vertically on the far side; the retreat point sits high on the placing side to avoid re-crossing the wall.

**Why a scripted oracle here:** pick and barrier are *kinematic* tasks — grasp a rigid body, move it along a collision-free arc, release. The solution is a small fixed sequence of EE waypoints with known geometry. A state machine expresses that exactly, runs at GPU scale with zero training, and is perfectly reproducible. The barrier results bear this out: the resulting ACT student reaches **90% in-distribution success vs the SM oracle's 75%** — i.e. the imitation student *beats its own privileged teacher* (the SM occasionally clips the wall; ACT learned a smoother, more reliable cross). OOD at `init_scale 1.5` drops to **55%**, which is the honest generalization ceiling of the in-distribution demo set.

### 4.2 Push → PPO RL teacher

Push is handled by an RL teacher under `envs/tasks/push/rl/`, trained with **rsl_rl PPO across 4096 parallel envs**.

- **Env** (`train_env.py`, `FrankaPushRLEnvCfg`): swaps the arm action to `PlanarPushAction`, removes the gripper action and pins fingers closed (pure pusher), adds the second cube `object2`, and installs push-specific obs/reward/termination/event managers. Observations are *state-based and camera-free* (`PushObsCfg`: joint pos/vel, privileged box1/box2/EE positions, the constant corner target, last action) so 4096 envs run fast. `num_envs = 4096`, `episode_length_s = 8.0`.
- **Action** (`action.py`, `PlanarPushAction`): the policy outputs only **3D `(x, y, yaw)`**. The term subclasses Isaac Lab's `DifferentialInverseKinematicsAction` and, in `process_actions`, expands those 3 numbers into a full 7D pose — relative `dx, dy` from the *current* EE pose, `z` locked at `push_height`, orientation fixed downward and rotated by an absolute `yaw` about world-Z — then hands it to the proven differential-IK controller. The minimal action space speeds PPO convergence; computing from the live EE pose every step makes it closed-loop by construction.
- **Reward** (`mdp.py` + `PushRewardsCfg`): a chained-push shaping stack. Success is *not* "box2 reached the corner" alone — that admits a shortcut (gripper directly shoving box2). It is "box2 in corner **and** box1 still adjacent to box2" (`_success_mask`), plus a penalty on the EE approaching box2 (term `ee_away_from_box2`, which wraps `ee_near_box2` with a negative weight) to forbid bypassing box1. Progress terms are potential-based (velocity toward the corner, no idle baseline).
- **PPO** (`ppo_cfg.py`, `PushPPORunnerCfg`): actor/critic `[256,128,64]` ELU, `entropy_coef=0.006`, `gamma=0.98`, adaptive-KL LR schedule, `max_iterations=3000`. The original report records **~98.5% training success** for this teacher.

**Why RL here:** push is *contact-rich and non-prehensile*. There is no grasp; the cube is moved by frictional contact, the contact point drifts, box1 must stay aligned on the box1→corner line while transmitting force to box2. There is no simple closed-form waypoint sequence — the policy must learn a feedback controller over contact dynamics. PPO with dense shaping is the right tool; a scripted SM is not.

**The bridge that keeps the pipeline uniform** (`envs/tasks/push/rl/collect_env.py`, `FrankaPushRLCollectEnvCfg`): collection re-hosts the trained policy on top of `FrankaBaseEnvCfg` (cameras + recorder + contact), reusing the *identical* `PlanarPushAction` and `PushObsCfg` so the exported policy runs natively — zero obs rebuild, zero action recompute. It then swaps in `PreStepPlanarPushActionRecorderCfg` (assigned to `recorders.record_pre_step_actions`), which records the 8D IK-Abs pose the IK layer actually commanded. Result: push demos land on disk in the same 8D format as pick/barrier, and ACT training needs no push-specific code.

### 4.3 Why push currently fails (and the held fix)

Despite the ~98.5% RL teacher and a clean dataset, the **push ACT student scores 0% closed-loop (pre-fix)**. This is a genuine, diagnosed failure, not a bug:

- The model *did* learn the demos: **teacher-forcing EE-xy L1 = 0.011 m**.
- But it learned a *shortcut*. Camera ablation on the dataset shows the push policy is far more sensitive to the wrist camera than the overhead: **black-wrist Δ = 0.197 vs black-overhead Δ = 0.038**. (Contrast barrier, which relies robustly on the overhead: **black-overhead Δ = 0.089 vs black-wrist Δ = 0.027**.)
- **Root cause:** the push init randomization is only **±3 cm** (`PUSH_BOX_DR = 0.03`), versus barrier's ±13/±7 cm. With cubes nearly fixed, the static overhead camera is uninformative, so the policy leans on the *moving* wrist camera — a feature that is reliable under teacher forcing but spirals under closed-loop covariate shift.
- **Fix:** widen the push init DR to ±10–13 cm via the `PUSH_BOX_DR` env var, which `train_env.py` threads through one shared `PushEventCfg` to train/collect/eval, then re-train end to end (`scripts/fix_push_widen_dr.sh`: PPO → export → recollect → convert → ACT).

The after-fix closed-loop number is **_(pending fix run)_** — the retrain is held and no validated post-fix result exists yet.

> **Extension point — OpenVLA / Octo / π0:** `OpenVLAWrapper` (§6) is wired into the eval harness and converts a 7D VLA output to the 8D IK-Abs format, but it is **unvalidated** — no run has confirmed it produces useful actions. Treat it as scaffolding, not a working baseline.

---

## 5. LeRobot v3.0 conversion (`data/convert_to_lerobot.py`)

`convert(...)` turns the RecorderManager HDF5 into a LeRobot v3.0 dataset using the LeRobot API directly (`LeRobotDataset.create` → `add_frame` → `save_episode` → `finalize`).

- **State assembly.** `observation.state` is the concatenation, in fixed order, of whatever `OBS_STATE_KEYS` are present: `joint_pos, joint_vel, joint_torque, object_pos, object_quat, object2_pos, object2_quat, contact_lfinger, contact_rfinger`. `--state_keys` can narrow this (e.g. `joint_pos,joint_vel`) to match the lean eval obs; the per-dimension `names` are generated automatically.
- **Images → video.** `rgb_overhead` → `observation.images.overhead`, `rgb_wrist` → `observation.images.wrist`, each declared as `dtype="video"` (224×224×3) and encoded to MP4.
- **Depth.** `depth_overhead` (float32 m) is clamped to `DEPTH_MAX_RANGE=2.0 m`, normalized to a 3-channel uint8, and stored as `observation.images.depth` video. The lossless float remains in the HDF5; `--no_depth` skips it (used in the push lean config).
- **Action.** Written verbatim as the 8D `action` feature, with `names = panda_joint_0..6 + gripper`.
- **Task string.** v3.0 requires a per-frame `task`; it is attached on every `add_frame` and `save_episode` carries it.
- **fps.** Defaults to the HDF5 `fps` attr (collect writes the true control rate = 50); legacy datasets without the attr fall back to 30 with a warning.
- **Safety.** `success_only=True` by default skips any non-success demo (defense against mixed sets, even though collection is already `EXPORT_SUCCEEDED_ONLY`); an existing output dir is removed and rebuilt.

Output layout (`meta/`, `data/chunk-000/`, `videos/chunk-000/observation.images.*`) is generated by the API.

---

## 6. The eval harness

Closed-loop evaluation is a clean separation between *what policy is driving* and *how an episode is scored*.

### 6.1 `VLAWrapper` abstraction (`eval/vla_wrapper.py`)

An abstract base with one required method, `predict_action(obs) -> (N, 8)` IK-Abs, and an optional `reset(env_ids)` for recurrent/queued state. Four implementations:

- **`DummyVLAWrapper`** — random EE pose biased into the reachable workspace, fixed downward orientation, random gripper. Purpose: verify the harness end-to-end; expected ~0% success.
- **`ACTLocalWrapper`** — loads a LeRobot `ACTPolicy` **in-process** (no socket server; the server fallback was removed). It feeds the lean state (`joint_pos`, `joint_vel`) plus overhead+wrist RGB (permuted to NCHW, `/255`) and returns the post-processed 8D action with the quaternion re-normalized. It supports two operationally important knobs:
  - `n_action_steps` — an inference-time replan-frequency override. The default equals `chunk_size=100` (≈open-loop); lowering it re-plans more often to fight covariate shift. (Presets set this: barrier `50`, push `50`.)
  - `ablate_camera` — zero out the overhead or wrist input at inference, the closed-loop counterpart of the dataset ablation that exposed the push shortcut.
  It also patches a missing top-level `"type":"act"` in some checkpoints' `config.json` (a known cross-version LeRobot loader quirk).
- **`SMOracleWrapper`** — wraps the *same* `PickAndPlaceSm` (via `preset.make_sm`) as a de-privileged-oracle baseline. `oracle_pose="gt"` feeds ground-truth object pose; `oracle_pose="noisy"` injects a persistent per-episode pose offset (`PoseNoiseCfg`) to emulate perception error. Output is the SM's native 8D, so the runner needs zero changes. (Not available for push — push has no SM.)
- **`OpenVLAWrapper`** — fine-tuned OpenVLA via HF `AutoModelForVision2Seq`; converts its 7D output `[x,y,z,qx,qy,qz,gripper]` to 8D by recovering `qw` from the unit-quaternion constraint and binarizing the gripper. **Wired but unvalidated** — the documented extension point for OpenVLA / Octo / π0.

### 6.2 `EvalRunner` success-latch (`eval/eval_runner.py`)

The runner steps a (possibly multi-env) Isaac Lab env, queries the policy, and scores with a **geometric success latch** rather than a terminal check — because `GymnasiumEnv` auto-resets the instant an env terminates, so reading object position *after* a terminal step would read the already-reset state. Instead `success_latch[i]` is set true if the target ever comes within `success_threshold` of the place target during the episode.

The success predicate is per-task, driven by the `EvalSpec`:
- pick/barrier: target = `object`, within threshold **and** gripper open (released).
- push: target = `object2`, within threshold, **and** box1 (`chained_object`) is within `chained_gap` (default 0.12 m) of box2 — computed by `_chained_gap()` on the xy positions — with `require_gripper_open=False` (pusher stays closed).

An episode ends on any of three triggers: env-terminated/truncated (`dones`), our `max_steps` timeout (manual `_reset_idx`), or a success early-stop after `success_hold_steps` consecutive in-target steps (makes `steps` meaningful as steps-to-success). Each episode's cube init position is logged so OOD success can be binned by init geometry. `_finalize` averages steps over *successful* episodes only and writes `_out/eval/eval_<ts>.json`.

Note the deliberate asymmetry in episode budgets: `EvalSpec.max_steps` defaults to 300 but barrier overrides to 400 (its demos run ~290 steps, so 300 would risk a spurious timeout/0%). This is the same source-of-truth registry (`envs/tasks/task_presets.py`) that defines the collection specs — collect and eval read their per-task knobs from one place.
