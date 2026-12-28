#!/usr/bin/env bash
# 监督预训练（模仿人类示范）：用 8 万条「观测 → 目标姿态」样本先学人怎么打拳，
# 再拿这个结果当 RL 的起点。
#
#   EPOCHS=8 OUT=results/ice-1 bash train/02_sl.sh   （ice = 监督学习血统）
#
# 官方流水线中间这一步，我们之前一直跳过（直接 prior → RL）。
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
CALLER_PWD=${CALLER_PWD:-$PWD}
source ./paths.sh
cd "$REPO"        # 和 03_rl.sh 一致：所有 results/ 路径都在 HoloMotion 下

EPOCHS=${EPOCHS:-8}
OUT=${OUT:-results/ice-1}
BATCH=${BATCH:-256}
LR=${LR:-0.0003}
SEED=${SEED:-42}
CONFIG=${CONFIG:-holoboxing/training/configs/explore2.json}
PRIOR=${PRIOR:-results/boxing-prior/best.pt}

OUT=$(resolve_path "$OUT")
CONFIG=$(resolve_path "$CONFIG")
PRIOR=$(resolve_path "$PRIOR")

[ -d "$HOLOBOXING_DATA" ] || { echo "找不到数据目录: $HOLOBOXING_DATA（先跑 boxing train prepare）" >&2; exit 1; }
[ -f "$PRIOR" ] || { echo "找不到 prior: $PRIOR（先跑 boxing train prior）" >&2; exit 1; }
[ -e "$OUT" ] && { echo "输出目录已存在: $OUT" >&2; echo "换一个新的，例如: OUT=${OUT}-$(date +%m%d%H%M)" >&2; exit 2; }
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "==> DRY_RUN（不启动训练）"; echo "    OUT=$OUT"; echo "    CONFIG=$CONFIG"; echo "    PRIOR=$PRIOR"; exit 0
fi

echo "==> 监督预训练: epochs=$EPOCHS batch=$BATCH lr=$LR out=$OUT"
echo "    数据: $HOLOBOXING_DATA"
echo "    配置: $CONFIG"

mkdir -p "$(dirname "$OUT")"
LOG_TMP="${OUT%/}.sl.log"

"$PY" -m holoboxing.training.train_sl \
  --assets "$HOLOBOXING_ASSETS" --lower "$HOLOBOXING_LOWER" \
  --data "$HOLOBOXING_DATA" \
  --output "$OUT" \
  --config "$CONFIG" \
  --prior-checkpoint "$PRIOR" \
  --epochs "$EPOCHS" --batch-size "$BATCH" --learning-rate "$LR" \
  --seed "$SEED" --device cuda:0 2>&1 | tee "$LOG_TMP"
RC=${PIPESTATUS[0]}
set -e
if [ -d "$OUT" ]; then mv -f "$LOG_TMP" "$OUT/train.log"; LOG="$OUT/train.log"; else LOG="$LOG_TMP"; fi

echo
echo "日志: $LOG"
if [ "$RC" -ne 0 ]; then
  echo "监督预训练失败 (退出码 $RC)" >&2
  exit "$RC"
fi

echo "==> 产物："
ls -1 "$OUT" | head -10
echo
echo "下一步（拿它当 RL 起点）："
LAST=$(ls -1 "$OUT"/epoch_*.pt 2>/dev/null | sort | tail -1)
echo "  INIT=sl CKPT=$LAST OUT=results/rl-from-sl \\"
echo "  OPPONENT_MIX=results/atk4/model_96.pt,results/atk6/model_239.pt \\"
echo "  boxing train rl"