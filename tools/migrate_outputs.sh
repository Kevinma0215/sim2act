#!/usr/bin/env bash
# tools/migrate_outputs.sh
#
# 一次性：把散落各處的舊輸出搬進統一根 _out/（mv，不複製）。
# 預設 dry-run（只印不動）；確認無誤後加 --run 真的搬。
#
#   bash tools/migrate_outputs.sh          # 預覽
#   bash tools/migrate_outputs.sh --run    # 實際搬移
#
# 對應關係（與 code 內新預設一致）：
#   datasets/      → _out/datasets/   （含 lerobot 子夾）
#   results/       → _out/eval/
#   logs/rsl_rl/   → _out/rl/         （RL log + policy.pt/model_*.pt）
#   outputs/train/ → _out/act/        （ACT checkpoints）
#   viz_demos/     → _out/viz/
#   debug_images/  → _out/debug/

set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

DRY=1
[[ "${1:-}" == "--run" ]] && DRY=0

move() {  # $1=src  $2=dst
    if [[ ! -e "$1" ]]; then echo "  skip（不存在）: $1"; return; fi
    if [[ -e "$2" ]]; then echo "  ⚠️ 目標已存在，跳過（請手動合併）: $2"; return; fi
    mkdir -p "$(dirname "$2")"
    if [[ $DRY -eq 1 ]]; then
        echo "  DRY: mv $1  →  $2"
    else
        mv "$1" "$2" && echo "  moved: $1  →  $2"
    fi
}

echo "=== migrate outputs → _out/  ($([[ $DRY -eq 1 ]] && echo DRY-RUN || echo RUN)) ==="
mkdir -p _out
move datasets       _out/datasets
move results        _out/eval
move logs/rsl_rl    _out/rl
move outputs/train  _out/act
move viz_demos      _out/viz
move debug_images   _out/debug
echo "=== 完成。$([[ $DRY -eq 1 ]] && echo '這是預覽；加 --run 真的搬。' || echo '已搬移。') ==="
