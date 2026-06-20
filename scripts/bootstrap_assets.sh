#!/usr/bin/env bash
# scripts/bootstrap_assets.sh
# ──────────────────────────────────────────────────────────────────────────────
# Download the datasets + checkpoints needed to run sim2act without regenerating
# them in-sim. Everything lands under _out/ (gitignored).
#
# Requires the `hub` extra (provides the `hf` CLI / huggingface_hub):
#   pip install -e ".[hub]"
#
# Usage:
#   bash scripts/bootstrap_assets.sh --minimal   # just enough for the no-sim failure analysis
#   bash scripts/bootstrap_assets.sh --all        # all published datasets + checkpoints
#
# Env:
#   HF_NAMESPACE   Hugging Face user/org hosting the assets (default: CLM0215)
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

HF_NAMESPACE="${HF_NAMESPACE:-CLM0215}"
MODE="${1:---minimal}"

command -v hf >/dev/null 2>&1 || { echo "❌ 'hf' not found. Install: pip install -e \".[hub]\""; exit 1; }

dl() {  # $1 = repo name   $2 = dataset|model   $3 = local dest dir
  echo "↓ $2  ${HF_NAMESPACE}/$1  →  $3"
  hf download "${HF_NAMESPACE}/$1" --repo-type "$2" --local-dir "$3" >/dev/null
}

echo "Bootstrapping assets (namespace: ${HF_NAMESPACE}, mode: ${MODE})"

# ── minimal: the simulator-free failure analysis (experiments/act_push_failure/run_all.sh) ──
dl franka-push-rl-v1 dataset _out/datasets/lerobot/franka_push_rl_v1
dl act-push-rl-v1    model   _out/act/act_franka_push_rl_v1/checkpoints/last/pretrained_model
dl franka-barrier-v1 dataset _out/datasets/lerobot/franka_barrier_v1
dl act-barrier-v1    model   _out/act/act_franka_barrier_v1/checkpoints/last/pretrained_model

if [ "$MODE" = "--all" ]; then
  dl franka-pick-place dataset _out/datasets/lerobot/frank_pick_place
  dl ppo-push-teacher  model   _out/rl/franka_push/exported
  # (push v2 / after-fix assets are added here once the fix run is published.)
fi

echo "✅ Bootstrap complete."
echo "   Next: conda activate lerobot && bash experiments/act_push_failure/run_all.sh"
