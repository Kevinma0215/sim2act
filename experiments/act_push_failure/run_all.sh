#!/usr/bin/env bash
# experiments/act_push_failure/run_all.sh
# 一鍵復現全部證據 → results/。需在 lerobot env（0.5.2）執行。
#
#   conda activate lerobot
#   bash experiments/act_push_failure/run_all.sh
#
# 產出：
#   results/push_replay.log      results/push_summary.json
#   results/barrier_replay.log   results/barrier_summary.json
#   results/images/*.png
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$HERE/../.." && pwd)"          # Isaac_sim 專案根
RES="$HERE/results"
mkdir -p "$RES/images"

# Resolve an ACT checkpoint by tag: prefer the canonical bootstrap path
# (_out/act/act_<tag>/...), else the newest timestamped training run.
resolve_ck() {  # $1 = tag
  local canon="$PROJ/_out/act/act_$1/checkpoints/last/pretrained_model"
  if [ -d "$canon" ]; then echo "$canon"; return; fi
  ls -d "$PROJ"/_out/act/act_"$1"_run_*/checkpoints/last/pretrained_model 2>/dev/null | sort | tail -1
}
PUSH_DS="$PROJ/_out/datasets/lerobot/franka_push_rl_v1"
PUSH_CK="$(resolve_ck franka_push_rl_v1)"
BAR_DS="$PROJ/_out/datasets/lerobot/franka_barrier_v1"
BAR_CK="$(resolve_ck franka_barrier_v1)"

echo "######## (E1+E2) PUSH ########"
python "$HERE/act_camera_ablation.py" --tag push \
    --dataset-root "$PUSH_DS" --model-path "$PUSH_CK" \
    --episode 0 --out-dir "$RES" 2>&1 | tee "$RES/push_replay.log"

echo "######## (E1+E2) BARRIER（對照組）########"
python "$HERE/act_camera_ablation.py" --tag barrier \
    --dataset-root "$BAR_DS" --model-path "$BAR_CK" \
    --episode 0 --out-dir "$RES" 2>&1 | tee "$RES/barrier_replay.log"

echo "######## (E3) dump 訓練影像（證明非黑、wrist 為第一人稱）########"
python "$HERE/dump_obs_images.py" --tag push \
    --dataset-root "$PUSH_DS" --frames 0,20,39 --out-dir "$RES/images" 2>&1 | tee -a "$RES/push_replay.log"

echo "✅ 全部完成 → $RES"
