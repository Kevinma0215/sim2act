#!/usr/bin/env bash
# scripts/eval/record_demos.sh
# ──────────────────────────────────────────────────────────────────────────────
# 一鍵錄製 barrier demo 三視角影片（overhead + wrist + side）。
# 預設錄三個「對照」場景（報告需要的，不只 ACT success）：
#   ① ACT in-dist 成功 (init_scale=1.0)
#   ② ACT OOD 失敗     (init_scale=1.5)        ← 最有說服力
#   ③ SM oracle OOD    (init_scale=1.5, 同 seed) ← privilege 對照，可與 ② 並排
# ②③ 用相同 --seed/--init_scale → cube init 完全相同 → 可剪成左右並排 hero 片段。
#
# 用法：
#   ./scripts/eval/record_demos.sh <ckpt>/last/pretrained_model
#   CKPT=<...> SEED=0 ./scripts/eval/record_demos.sh
#
# 環境變數（皆有預設）：
#   CKPT       ACT checkpoint 的 pretrained_model 目錄（也可當第一個位置參數）
#   SEED       隨機種子（決定 cube init；預設 0）
#   ROLLOUTS   每次跑幾集（預設 5）
#   MAX_EP     最多錄前幾集（預設 3）
#   SCENES     要錄哪些場景（預設 "act_indist act_ood oracle_ood"）
#   HEADLESS   1=headless 出 mp4（approach A，預設）；0=開 GUI 走 live viewport（approach B）
#   EXTRA      附加旗標（fps 預設自動=50=real-time；EXTRA="--video_fps 25" 才會變 0.5× 慢動作）
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # repo root (this script lives in scripts/eval/)
cd "$REPO"

CKPT="${1:-${CKPT:-}}"
SEED="${SEED:-0}"
ROLLOUTS="${ROLLOUTS:-5}"
MAX_EP="${MAX_EP:-3}"
SCENES="${SCENES:-act_indist act_ood oracle_ood}"
EXTRA="${EXTRA:-}"

HEADLESS_FLAG="--headless"
[ "${HEADLESS:-1}" = "0" ] && HEADLESS_FLAG=""   # approach B：開 GUI 螢幕錄

run_act() {     # $1 = init_scale
  if [ -z "$CKPT" ]; then
    echo "❌ 需要 checkpoint：./scripts/eval/record_demos.sh <ckpt>/last/pretrained_model" >&2
    exit 1
  fi
  python scripts/eval/policy.py --policy act --task barrier --model_path "$CKPT" \
    --num_envs 1 --num_rollouts "$ROLLOUTS" --init_scale "$1" --seed "$SEED" \
    --record_video --video_max_episodes "$MAX_EP" --enable_cameras $HEADLESS_FLAG $EXTRA
}

run_oracle() {  # $1 = init_scale
  python scripts/eval/policy.py --policy oracle --oracle-pose gt --task barrier \
    --num_envs 1 --num_rollouts "$ROLLOUTS" --init_scale "$1" --seed "$SEED" \
    --record_video --video_max_episodes "$MAX_EP" --enable_cameras $HEADLESS_FLAG $EXTRA
}

for s in $SCENES; do
  case "$s" in
    act_indist) echo "🎥 ① ACT in-dist  (init_scale=1.0)"; run_act 1.0 ;;
    act_ood)    echo "🎥 ② ACT OOD       (init_scale=1.5)"; run_act 1.5 ;;
    oracle_ood) echo "🎥 ③ SM oracle OOD (init_scale=1.5)"; run_oracle 1.5 ;;
    *) echo "⚠️ 未知場景：$s（可用：act_indist act_ood oracle_ood）" >&2 ;;
  esac
done

echo "✅ 完成 → _out/eval/videos/  （檔名含 success/fail + 步數，挑片用）"
