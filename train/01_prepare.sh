#!/usr/bin/env bash
# 步骤 1：把参考动作过一遍底层控制器，生成 1097 维观测训练数据（需要 GPU）
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"

echo "==> [1/2] 预处理动作数据"
"$PY" -m holoboxing.data prepare \
  --source holoboxing/data/raw/RoboStriker \
  --output holoboxing/data/processed/combined \
  --assets "$HOLOBOXING_ASSETS" \
  --test-fraction 0.1 --workers 2

echo "==> [2/2] 校验生成结果"
"$PY" -m holoboxing.data verify \
  --output holoboxing/data/processed/combined \
  --assets "$HOLOBOXING_ASSETS"

echo "完成。数据在: holoboxing/data/processed/combined"
