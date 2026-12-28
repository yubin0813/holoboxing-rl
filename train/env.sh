#!/usr/bin/env bash
# HoloBoxing 训练环境变量。用法：source train/env.sh
# 每开一个新终端都要 source 一次（或者把它加到 ~/.bashrc）

export ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export REPO=$ROOT/HoloMotion
export PY=$ROOT/.venv-holoboxing/bin/python

# 让 `python -m holoboxing...` 能找到包
export PYTHONPATH=$REPO
export PATH=$ROOT/.venv-holoboxing/bin:$PATH

# 三份关键路径
export HOLOBOXING_ASSETS=$ROOT/HoloMotion_assets/holoboxing
export HOLOBOXING_LOWER=$ROOT/models/holomotion-v2
export HOLOBOXING_DATA=$REPO/holoboxing/data/processed/combined/prepared

# 单卡
export CUDA_VISIBLE_DEVICES=0

# 编译缓存放工作区，重启不丢、也省 home 空间
export WARP_CACHE_PATH=$ROOT/.cache/warp
export TORCH_HOME=$ROOT/.cache/torch
mkdir -p "$WARP_CACHE_PATH" "$TORCH_HOME"

echo "环境就绪:"
echo "  python : $($PY -V 2>&1)"
echo "  assets : $HOLOBOXING_ASSETS"
echo "  lower  : $HOLOBOXING_LOWER"
echo "  data   : $HOLOBOXING_DATA"