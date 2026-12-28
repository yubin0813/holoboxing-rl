#!/usr/bin/env bash
# 步骤 2：训练动作表示（225 维位姿 <-> 32 维潜向量），需要 GPU
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$REPO"

echo "==> [1/2] 生成参考位姿窗口"
"$PY" -m holoboxing.training.prepare_prior \
  --source holoboxing/data/raw/RoboStriker \
  --assets "$HOLOBOXING_ASSETS" \
  --output results/boxing-reference

echo "==> [2/2] 训练 prior"
"$PY" -m holoboxing.training.train_prior \
  --data results/boxing-reference --output results/boxing-prior \
  --hidden-dims 512 256 --batch-size 1024 --epochs 1000 \
  --seed 43 --device cuda:0

echo "完成。检查点: results/boxing-prior/best.pt"
