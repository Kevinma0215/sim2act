# Contributing to sim2act

Thanks for your interest. sim2act is a research codebase; contributions that improve
reproducibility, add tasks/policies, or sharpen the analysis are very welcome.

## Environments

Two conda envs are used (full matrix in [CLAUDE.md](CLAUDE.md)):

- **`isaaclab`** — anything that touches the simulator: demo collection, PPO RL training, LeRobot
  conversion, and closed-loop eval. Isaac Lab is pip-installed into this env, so run scripts with
  plain `python` (not `./isaaclab.sh -p`).
- **`lerobot`** — the simulator-free failure analysis (`lerobot==0.5.2`).

Install the package editable:

```bash
conda run -n isaaclab python -m pip install -e ".[hub]"
```

## Sanity check without a GPU or simulator

The flagship failure analysis reproduces in ~5 minutes from a published dataset + checkpoint, no
Isaac Sim required:

```bash
conda activate lerobot
bash scripts/bootstrap_assets.sh --minimal   # pulls the dataset + checkpoint from the HF Hub
bash experiments/act_push_failure/run_all.sh
```

## Style

- Python is linted with [ruff](https://docs.astral.sh/ruff/): `ruff check . && ruff format --check .`
- Keep generated artifacts out of git — everything lands under `_out/` (gitignored).
- Don't hardcode absolute paths; shell scripts resolve the repo root via `BASH_SOURCE`.

## Pull requests

Keep PRs focused and clearly described. If a change affects the pipeline, say which stage(s) and
which conda env you validated it in. CI runs ruff plus the no-simulator reproducibility smoke.
