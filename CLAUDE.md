# CLAUDE.md — sim2act

> Working notes for AI agents on this repo. Read before editing or running anything.
> This file is the single source of truth for commands, conventions, and verified numbers —
> prefer it over re-deriving facts from the code.

## What this is

**sim2act** — a VLA (vision-language-action) **simulation data engine** on NVIDIA Isaac Lab. A Franka
arm performs pick / barrier / push; the repo takes each task from privileged oracle → multimodal demo
collection → LeRobot v3.0 → ACT imitation learning → a closed-loop eval harness. Positioning is
three-in-one: **data engine** (umbrella) + **rigorous failure diagnosis** + **end-to-end closed loop**.
Audience: foundation-model robotics engineers.

Origin: built as an **R&S (Robotics & Simulation) take-home challenge**, now generalized into a public
project. **R&S = Robotics & Simulation — NOT "Rohde & Schwarz".** The old submission codename was
"Corvinus" and is being retired (only `docs/archive/` may still mention it).

## Conda environments (CRITICAL — there are two; do not mix them)

Isaac Lab is pip-installed into the `isaaclab` conda env, so run stages with **plain `python`**
(NOT `./isaaclab.sh -p`, despite older README text). Prefer `conda run -n <env> python ...`.

| env | key versions | use for |
|---|---|---|
| **isaaclab** (py3.11) | isaacsim 5.1.0, isaaclab 0.54.4, lerobot **0.4.4**, torch 2.7, warp 1.14 | everything touching the simulator: collect, PPO RL train, LeRobot convert, eval — and the push-fix pipeline's ACT training (`fix_push_widen_dr.sh` runs end-to-end in this env) |
| **lerobot** (py3.12) | lerobot **0.5.2**, torch 2.11, no Isaac Sim | the **no-sim** failure analysis `experiments/act_push_failure/run_all.sh` (requires 0.5.2) |

Gotcha: the two envs ship different lerobot versions (0.4.4 vs 0.5.2); existing ACT checkpoints load
under both. Keep each pipeline inside ONE env: run the whole `fix_push_widen_dr.sh` in `isaaclab`;
run the no-sim ablation in `lerobot`.

Hardware here: 1× RTX 5060 Ti (16 GB). PPO default is 4096 envs — may need fewer on 16 GB; SPEEDRUN uses 256.

## Canonical commands (run from repo root)

- Editable install: `conda run -n isaaclab python -m pip install -e .`
- Collect (SM oracle): `python scripts/collect/demos.py --task pick_place|barrier --num_demos 50 --headless --enable_cameras`
- Push RL chain: `python scripts/train/push_rl.py --headless --num_envs 4096` → `python scripts/rl/export_push.py --headless` → `python scripts/collect/push_rl_demos.py --num_demos 50 --num_envs 4 --headless --enable_cameras`
- Convert → LeRobot: `python data/convert_to_lerobot.py --input _out/datasets/<tag>_official_demos/dataset.hdf5 --output _out/datasets/lerobot/<tag> --state_keys joint_pos,joint_vel --no_depth`
- Train ACT: `python scripts/train/act.py --dataset _out/datasets/lerobot/<tag> --steps 40000 --batch-size 8 [--wandb]`
- Eval: `python scripts/eval/policy.py --policy act|oracle|dummy --task <t> --model_path <ckpt>/pretrained_model --num_rollouts 20 --headless --enable_cameras` (extras: `--ablate_camera overhead|wrist`, `--n_action_steps`, `--init_scale`, `--oracle-pose gt|noisy`)
- No-sim push failure analysis: `conda run -n lerobot bash experiments/act_push_failure/run_all.sh`
- Push fix (whole chain): `conda run -n isaaclab bash scripts/fix_push_widen_dr.sh` (run `SPEEDRUN=1` first). DR is set via `PUSH_BOX_DR` and shared by train/collect/eval.

## Outputs: everything generated lives under `_out/` (gitignored)

`_out/datasets/{<tag>_official_demos/dataset.hdf5 (raw HDF5), lerobot/<tag> (LeRobot v3.0)}`,
`_out/rl/franka_push/<ts>/`, `_out/act/act_<tag>_run_<ts>/checkpoints/{<step>,last}/pretrained_model`,
`_out/eval/*.json`, `_out/viz/`.
The one generated thing that IS committed: `experiments/act_push_failure/results/` (analysis evidence —
deliberately gitignore-excepted).

## Verified numbers (cite verbatim; do not re-derive)

From `experiments/act_push_failure/results/*_summary.json`:
- push teacher-forcing EE-xy L1 = **0.011 m** (proves the model learned the demos).
- push camera ablation: black-**wrist** Δ = **0.197** vs black-**overhead** Δ = **0.038** → wrist shortcut.
- barrier ablation: black-overhead Δ = **0.089** vs black-wrist Δ = **0.027** → robust overhead.
- barrier ACT **90%** in-dist vs SM oracle **75%**; OOD at init_scale 1.5 → **55%**. push ACT **0%** (pre-fix).
- Root cause: push init DR ±3 cm (vs barrier ±13/±7 cm) → static overhead uninformative → policy takes the
  wrist shortcut → closed-loop covariate-shift spiral.

## Don't

- Don't commit `_out/` or large media (`.gif/.webm/.mp4`) into git history (host on HF Hub / GitHub releases).
- Don't rename the Python modules (`envs`/`eval`/`data`/`controllers`) — only the distribution name is `sim2act`.
- Don't call it "Rohde & Schwarz". R&S = Robotics & Simulation.
- Don't advertise OpenVLA / Octo / π0 as done — `OpenVLAWrapper` is wired but unvalidated (an extension point).
- Don't hardcode `/home/kevin786/...` — use the `BASH_SOURCE` repo-root pattern (see `scripts/*.sh`).
- Don't launch the heavy push fix without a `SPEEDRUN=1` smoke first.

## Layout

`envs/` (base/tasks/scenes cfg) · `controllers/` (Warp GPU state machine) · `scripts/{collect,train,eval,rl,viz}`
· `eval/` (VLA eval harness) · `data/convert_to_lerobot.py` · `tools/{checks,smoke,viz}` ·
`experiments/act_push_failure/` (flagship failure analysis, no-sim) · `docs/` · `_out/` (generated, gitignored).
