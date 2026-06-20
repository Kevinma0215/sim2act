# Archive — original challenge brief & submission

This project began as a take-home challenge for a **Robotics & Sim (R&S)** team building
**simulation-to-real pipelines for VLA models** in laboratory robotics. The brief's thesis —
> *"the challenge is not the quantity of the data, but the quality"* —
in notoriously messy lab environments is exactly the motivation behind the public **sim2act**
data engine.

These files are kept here for **provenance only**. The main project (repo-root
[`README.md`](../../README.md)) is the generalized, public version and does not depend on anything
in this folder.

- [`R&S Challenge.md`](R&S%20Challenge.md) — the original challenge brief (Goals 1–5).
- [`Project-Corvinus-Report.pdf`](Project-Corvinus-Report.pdf) — the original written submission.
  ("Corvinus" was the submission codename, now retired in favor of **sim2act**.)

## How the original goals map to the repo

| Goal | Brief | Where in sim2act |
|---|---|---|
| 1 | A box on a table | `envs/scenes/two_box_table_env.py` |
| 2 | A second box | same scene (two boxes) |
| 3 | Push box-1 into box-2 to move it to a table corner | `envs/tasks/push/` — PPO RL oracle |
| 4 | Pick a block over a ⅓-arm-height barrier to the other side | `envs/tasks/barrier/` — Warp state machine |
| 5 | Collect realistically usable sensor data (RGB, tactile, joint-state, …) | `envs/base/` — overhead RGB-D + wrist RGB + joint pos/vel/torque + fingertip contact forces |

> Per the brief, generative-AI use was permitted provided the prompts were disclosed; that
> disclosure accompanied the original submission.
