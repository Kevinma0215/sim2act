#!/usr/bin/env bash
# scripts/fix_push_widen_dr.sh
# ──────────────────────────────────────────────────────────────────────────────
# Push 失效修復 pipeline：加大 box init DR → 重訓 PPO → 重收 demo → 重訓 ACT。
#
# 失效分析結論（experiments/act_push_failure/）：
#   push ACT 學成「重度依賴脆弱的 wrist 相機」，肇因是 box init DR 僅 ±3cm（過窄），
#   使靜態 overhead 相機無區辨力。把 DR 拉寬 → 逼 policy 用穩健的 overhead + 擴大視角覆蓋。
#
# DR 由環境變數 PUSH_BOX_DR 控制（envs/tasks/push/rl/train_env.py），
# train / collect / eval 三處共用同一 PushEventCfg → 一處設定、全程一致。
#
# 前置：conda activate isaaclab（train/collect/convert/train-ACT 都在這個 env）
#
# 用法：
#   conda activate isaaclab
#   ./scripts/fix_push_widen_dr.sh                       # 完整：DR0.12 + PPO + 50 demo + 40k steps
#   SPEEDRUN=1 ./scripts/fix_push_widen_dr.sh            # 速通驗證（小量，先確認整條通）
#   BOX_DR=0.10 NUM_DEMOS=80 STEPS=60000 ./scripts/fix_push_widen_dr.sh
#   SKIP_TRAIN_RL=1 ./scripts/fix_push_widen_dr.sh       # 已有 RL policy，只重收+重訓
#
# 變數（皆有預設）：
#   TAG          版本名（預設 franka_push_v2_dr12；勿覆寫 v1 舊資料）
#   BOX_DR       box init 隨機化半徑(m)（預設 0.12 = ±12cm；對齊 barrier 量級）
#   MAX_ITER     PPO 訓練 iteration（預設 1500；不夠就加）
#   NUM_DEMOS    收集成功 demo 數（預設 50）
#   NUM_ENVS_RL  PPO 並行環境（預設 4096）
#   NUM_ENVS_COL 收集並行環境（預設 4）
#   STEPS        ACT 訓練步數（預設 40000）
#   BATCH        ACT batch size（預設 8）
#   WANDB        1=開 wandb（預設 1）
#   SPEEDRUN     1=速通（少量 iter/demo/steps，只驗整條通）
#   SKIP_TRAIN_RL / SKIP_EXPORT / SKIP_COLLECT / SKIP_CONVERT / SKIP_TRAIN_ACT  =1 跳過該步
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root (this script lives in scripts/)
cd "$REPO"

TAG="${TAG:-franka_push_v2_dr12}"
BOX_DR="${BOX_DR:-0.10}"
MAX_ITER="${MAX_ITER:-1500}"
NUM_DEMOS="${NUM_DEMOS:-50}"
NUM_ENVS_RL="${NUM_ENVS_RL:-4096}"
NUM_ENVS_COL="${NUM_ENVS_COL:-4}"
STEPS="${STEPS:-40000}"
BATCH="${BATCH:-8}"
WANDB="${WANDB:-1}"

if [ "${SPEEDRUN:-0}" = "1" ]; then
  MAX_ITER=100; NUM_DEMOS=5; STEPS=2000; NUM_ENVS_RL=256
  echo "⚡ SPEEDRUN：PPO ${MAX_ITER} iter + ${NUM_DEMOS} demo + ACT ${STEPS} steps（只驗整條通）"
fi

# ── 關鍵：把 DR 設成環境變數 → train/collect/eval 的 PushEventCfg 全程一致 ──────────
export PUSH_BOX_DR="$BOX_DR"

HDF5_DIR="_out/datasets/${TAG}_official_demos"
LEROBOT_DIR="_out/datasets/lerobot/${TAG}"
TASK_LANG="push the cube so the second cube reaches the corner"

WANDB_FLAGS=""
[ "$WANDB" = "1" ] && WANDB_FLAGS="--wandb --wandb-project franka-vla"

# ── 防覆蓋預檢：將寫入的目錄若已存在則中止（除非 FORCE=1）──────────────────────────
#   convert(Step4) 會對 LEROBOT_DIR 做 rmtree 重建；collect(Step3) 對已存在 HDF5 無保護會混入舊 demo。
#   → 預設換新 TAG 即全新路徑；要覆蓋請明確 FORCE=1。
if [ "${SKIP_COLLECT:-0}" != "1" ] && [ -e "$HDF5_DIR" ]; then
  echo "❌ HDF5 目錄已存在：$HDF5_DIR"
  echo "   重收會混入舊 demo。請換 TAG / 刪除該目錄 / 設 FORCE=1。"
  [ "${FORCE:-0}" = "1" ] || exit 1
fi
if [ "${SKIP_CONVERT:-0}" != "1" ] && [ -e "$LEROBOT_DIR" ]; then
  echo "❌ LeRobot 目錄已存在：$LEROBOT_DIR"
  echo "   convert 會 rmtree 重建此目錄！請換 TAG / 刪除該目錄 / 設 FORCE=1。"
  [ "${FORCE:-0}" = "1" ] || exit 1
fi

echo "═══════════════════════════════════════════════════════════════"
echo " Push 修復 pipeline   TAG=${TAG}   PUSH_BOX_DR=±${BOX_DR} m"
echo "═══════════════════════════════════════════════════════════════"

# ── Step 1 · 重訓 PPO（privileged state obs，看得到 box 真值 → 寬 DR 可學）──────────
if [ "${SKIP_TRAIN_RL:-0}" != "1" ]; then
  echo "═══ Step 1 · 訓練 PPO push policy（DR ±${BOX_DR}, ${MAX_ITER} iter, ${NUM_ENVS_RL} envs）═══"
  python scripts/train/push_rl.py \
      --num_envs "$NUM_ENVS_RL" --max_iterations "$MAX_ITER" \
      --headless
  echo "   checkpoint → _out/rl/franka_push/<ts>/model_*.pt"
else
  echo "⏭️  跳過 Step 1（SKIP_TRAIN_RL=1，沿用最新 RL checkpoint）"
fi

# ── Step 2 · 匯出 TorchScript policy.pt（收集端用）──────────────────────────────
if [ "${SKIP_EXPORT:-0}" != "1" ]; then
  echo "═══ Step 2 · 匯出 policy.pt（最新 checkpoint）═══"
  python scripts/rl/export_push.py --headless
else
  echo "⏭️  跳過 Step 2（SKIP_EXPORT=1）"
fi

# ── Step 3 · 用 RL policy 收 demo（寬 DR；相機開啟）─────────────────────────────
if [ "${SKIP_COLLECT:-0}" != "1" ]; then
  echo "═══ Step 3 · 收集 → ${HDF5_DIR}（${NUM_DEMOS} 成功 demo, DR ±${BOX_DR}）═══"
  python scripts/collect/push_rl_demos.py \
      --num_demos "$NUM_DEMOS" --num_envs "$NUM_ENVS_COL" \
      --output_dir "$HDF5_DIR" \
      --headless --enable_cameras
else
  echo "⏭️  跳過 Step 3（SKIP_COLLECT=1）"
fi

# ── Step 4 · 轉 LeRobot v3.0（state18, no-depth；與舊版一致）────────────────────
if [ "${SKIP_CONVERT:-0}" != "1" ]; then
  echo "═══ Step 4 · 轉檔 → ${LEROBOT_DIR} ═══"
  python data/convert_to_lerobot.py \
      --input  "${HDF5_DIR}/dataset.hdf5" \
      --output "$LEROBOT_DIR" \
      --task_name "$TASK_LANG" \
      --state_keys joint_pos,joint_vel --no_depth
else
  echo "⏭️  跳過 Step 4（SKIP_CONVERT=1）"
fi

# ── Step 5 · 重訓 ACT ───────────────────────────────────────────────────────────
if [ "${SKIP_TRAIN_ACT:-0}" != "1" ]; then
  echo "═══ Step 5 · 訓練 ACT（${STEPS} steps, batch ${BATCH}）═══"
  python scripts/train/act.py \
      --dataset "$LEROBOT_DIR" \
      --steps "$STEPS" --batch-size "$BATCH" \
      $WANDB_FLAGS
else
  echo "⏭️  跳過 Step 5（SKIP_TRAIN_ACT=1）"
fi

echo ""
echo "✅ 完成。checkpoint → _out/act/act_${TAG}_run_<ts>/checkpoints/last/pretrained_model"
echo ""
echo "▶ Eval（注意：eval 也讀 PUSH_BOX_DR；設相同或更小做 in/out-of-dist 測試）："
echo "    PUSH_BOX_DR=${BOX_DR} python scripts/eval/policy.py --policy act --task push --num_envs 1 \\"
echo "        --model_path _out/act/act_${TAG}_run_<ts>/checkpoints/last/pretrained_model \\"
echo "        --num_rollouts 20 --headless --enable_cameras"
echo ""
echo "▶ 驗證相機依賴是否改善（純資料集，不需 sim）："
echo "    conda activate lerobot"
echo "    python experiments/act_push_failure/act_camera_ablation.py --tag ${TAG} \\"
echo "        --dataset-root ${LEROBOT_DIR} \\"
echo "        --model-path _out/act/act_${TAG}_run_<ts>/checkpoints/last/pretrained_model \\"
echo "        --episode 0 --out-dir experiments/act_push_failure/results"
echo "    → 期待：只黑 overhead 的 Δ 變大、只黑 wrist 的 Δ 變小（policy 改用穩健 overhead）"
