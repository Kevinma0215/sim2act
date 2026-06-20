#!/usr/bin/env bash
# scripts/recollect_retrain_barrier.sh
# ──────────────────────────────────────────────────────────────────────────────
# barrier「乾淨」重收 + 重訓：collect → convert → train。
# 前提：已關掉 object_pose command debug marker（FrankaSensorEnvCfg）→ 收集/eval 相機都不再有座標箭頭。
# 因為影像分布變了（無 marker），必須重收新資料 + 重訓 ACT，舊 v1（帶 marker）不可混用。
#
# 前置：先 `conda activate isaaclab`（collect/convert/train 都在這個 env）。
#
# 用法：
#   ./scripts/recollect_retrain_barrier.sh                # 完整：100 demo + 60k steps
#   SPEEDRUN=1 ./scripts/recollect_retrain_barrier.sh     # 速通驗證：5 demo + 2k steps（先確認整條通再放大）
#   NUM_DEMOS=100 STEPS=60000 NUM_ENVS=8 ./scripts/recollect_retrain_barrier.sh
#
# 變數（皆有預設）：
#   TAG        資料集/輸出版本名（預設 franka_barrier_v2；v1=帶 marker 舊資料，勿覆寫）
#   NUM_DEMOS  收集成功 demo 數（預設 100）
#   NUM_ENVS   收集並行環境數（預設 4；沒 OOM 可加到 8/16）
#   STEPS      ACT 訓練步數上限（預設 40000；可中途 Ctrl-C，靠 SR 早停）
#   SAVE_FREQ  每幾步存一個 checkpoint（預設 5000；調小→更多可 eval 的快照，方便看情況停）
#   BATCH      batch size（預設 32）
#   WANDB      1=開 wandb（預設 1）；0=關
#   SPEEDRUN   1=速通（5 demo + 2k steps + 每 500 存）
#   SKIP_COLLECT / SKIP_CONVERT  =1 時跳過該步（重跑某段用）
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this script lives in scripts/)
cd "$REPO"

TAG="${TAG:-franka_barrier_v2}"
NUM_DEMOS="${NUM_DEMOS:-100}"
NUM_ENVS="${NUM_ENVS:-4}"
STEPS="${STEPS:-40000}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
BATCH="${BATCH:-32}"
WANDB="${WANDB:-1}"

if [ "${SPEEDRUN:-0}" = "1" ]; then
  NUM_DEMOS=5; STEPS=2000; SAVE_FREQ="${SAVE_FREQ:-500}"
  [ "${SAVE_FREQ}" -gt 500 ] && SAVE_FREQ=500
  echo "⚡ SPEEDRUN：${NUM_DEMOS} demo + ${STEPS} steps（每 ${SAVE_FREQ} 存，只驗整條通）"
fi

HDF5_DIR="_out/datasets/${TAG}_official_demos"
LEROBOT_DIR="_out/datasets/lerobot/${TAG}"
TASK_NAME="pick the cube over the barrier and place it on the target"

WANDB_FLAGS=""
[ "$WANDB" = "1" ] && WANDB_FLAGS="--wandb --wandb-project franka-vla"

# ── Step 1 · 收集（乾淨，無 marker）──────────────────────────────────────────────
if [ "${SKIP_COLLECT:-0}" != "1" ]; then
  echo "═══ Step 1 · 收集 → ${HDF5_DIR}（${NUM_DEMOS} 成功 demo, num_envs=${NUM_ENVS}）═══"
  python scripts/collect/demos.py --task barrier \
      --num_demos "$NUM_DEMOS" --num_envs "$NUM_ENVS" \
      --output_dir "$HDF5_DIR" \
      --headless --enable_cameras
  echo "   檢查：python tools/checks/hdf5_data.py ${HDF5_DIR}/dataset.hdf5"
else
  echo "⏭️  跳過 Step 1（SKIP_COLLECT=1）"
fi

# ── Step 2 · 轉 lean LeRobot v3.0（state18, no-depth, fps 由 HDF5 自動讀=50）──────────
if [ "${SKIP_CONVERT:-0}" != "1" ]; then
  echo "═══ Step 2 · 轉檔 → ${LEROBOT_DIR} ═══"
  python data/convert_to_lerobot.py \
      --input  "${HDF5_DIR}/dataset.hdf5" \
      --output "$LEROBOT_DIR" \
      --task_name "$TASK_NAME" \
      --state_keys joint_pos,joint_vel --no_depth
else
  echo "⏭️  跳過 Step 2（SKIP_CONVERT=1）"
fi

# ── Step 3 · 訓練 ACT（每 SAVE_FREQ 存一個 checkpoint → 可中途 Ctrl-C 早停）─────────────
echo "═══ Step 3 · 訓練 ACT（上限 ${STEPS} steps, 每 ${SAVE_FREQ} 存, batch ${BATCH}）═══"
echo "   💡 想看情況停：另開終端對 checkpoints/<step>/pretrained_model 跑 eval，SR 夠了就回來 Ctrl-C"
python scripts/train/act.py \
    --dataset "$LEROBOT_DIR" \
    --steps "$STEPS" --save-freq "$SAVE_FREQ" --batch-size "$BATCH" \
    $WANDB_FLAGS

echo ""
echo "✅ 完成。checkpoint → _out/act/act_${TAG}_run_<ts>/checkpoints/  （每 ${SAVE_FREQ} steps 一個 + last/）"
echo "   eval 某個中間 checkpoint（乾淨、無 marker）："
echo "   python scripts/eval/policy.py --policy act --task barrier --num_envs 1 \\"
echo "       --model_path _out/act/act_${TAG}_run_<ts>/checkpoints/<step>/pretrained_model \\"
echo "       --num_rollouts 20 --headless --enable_cameras"
echo "   錄乾淨 demo：./scripts/eval/record_demos.sh _out/act/act_${TAG}_run_<ts>/checkpoints/<step>/pretrained_model"
