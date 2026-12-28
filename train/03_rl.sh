#!/usr/bin/env bash
# 步骤 3：强化学习
#
# 站立预热（第一阶段）：
#   NUM_ENVS=32 UPDATES=32 MODE=standing OUT=results/boxing-warmup bash train/03_rl.sh
#
# 自博弈（第二阶段，接着上一轮权重）：
#   NUM_ENVS=32 UPDATES=128 MODE=selfplay INIT=policy \
#   CKPT=results/boxing-warmup/model_32.pt OUT=results/boxing-rl bash train/03_rl.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
CALLER_PWD=${CALLER_PWD:-$PWD}
source "$(dirname "$0")/paths.sh"
cd "$REPO"

NUM_ENVS=${NUM_ENVS:-32}
UPDATES=${UPDATES:-32}
MODE=${MODE:-standing}
OUT=${OUT:-results/boxing-warmup}
SEED=${SEED:-43}
INIT=${INIT:-prior}                      # prior | sl | policy | resume
CKPT=${CKPT:-results/boxing-warmup/model_$UPDATES.pt}
CONFIG=${CONFIG:-holoboxing/training/configs/sample.json}   # 自定义超参用这个

# 路径统一解析（results/xxx、HoloMotion/results/xxx、绝对路径都认；重复 HoloMotion 自动折叠）
OUT=$(resolve_path "$OUT")
CKPT=$(resolve_path "$CKPT")
CONFIG=$(resolve_path "$CONFIG")
if [ -n "${HOLOBOXING_REWARD_SET:-}" ]; then
  HOLOBOXING_REWARD_SET=$(resolve_path "$HOLOBOXING_REWARD_SET")
  export HOLOBOXING_REWARD_SET
fi

case "$INIT" in
  policy)
    [ -f "$CKPT" ] || { echo "找不到检查点: $CKPT" >&2; exit 1; }
    INIT_ARG=(--policy-checkpoint "$CKPT") ;;
  sl)
    # 监督预训练产物（train/02_sl.sh 的 last.pt）
    [ -f "$CKPT" ] || { echo "找不到监督检查点: $CKPT" >&2; exit 1; }
    INIT_ARG=(--supervised-checkpoint "$CKPT") ;;
  resume)
    # 完全接续：保留优化器状态 / 对手池，--updates 表示"再跑多少轮"
    [ -f "$CKPT" ] || { echo "找不到检查点: $CKPT" >&2; exit 1; }
    INIT_ARG=(--resume "$CKPT")
    # 改了奖励/网络代码后续跑：代码指纹对不上会被 check_identity 拦住，
    # 确认改动无害时设 ALLOW_RESUME_CODE_CHANGE=1 显式放行。
    [ "${ALLOW_RESUME_CODE_CHANGE:-0}" = "1" ] && INIT_ARG+=(--allow-resume-code-change) ;;
  prior|*)
    INIT_ARG=(--prior-checkpoint results/boxing-prior/best.pt) ;;
esac

# 自博弈的对手池参数（只在 MODE=selfplay 时生效）
OPPONENT_POOL=${OPPONENT_POOL:-8}          # 池容量
OPPONENT_REFRESH=${OPPONENT_REFRESH:-128}  # 每多少轮换一次对手；设 >= UPDATES 就全程不换
# 课程学习：指定 0 号对手（不给就用当前策略自己，即"同级对手"）
OPPONENT_SEED=${OPPONENT_SEED:-}
CHECKPOINT_SECONDS=${CHECKPOINT_SECONDS:-300}   # 多久存一次 checkpoint
# 站桩模式：木桩到 ego 的距离（m）。场景默认 2.05 m，超出出拳射程（约 0.78 m 才能命中），
# 打靶训练要挪近，例如 STANDING_GAP=0.9
STANDING_GAP=${STANDING_GAP:-}
EXTRA=()
if [ "$MODE" = "standing" ] && [ -n "$STANDING_GAP" ]; then
  EXTRA+=(--standing-gap "$STANDING_GAP")
fi
if [ "$MODE" = "selfplay" ]; then
  EXTRA=(--opponent-pool-capacity "$OPPONENT_POOL" --opponent-refresh-updates "$OPPONENT_REFRESH")
  if [ -n "${OPPONENT_MIX:-}" ]; then
    MIX_ARGS=()
    IFS=',' read -ra _MIX <<< "$OPPONENT_MIX"
    for _p in "${_MIX[@]}"; do
      [ -z "$_p" ] && continue
      _q=$(resolve_path "$_p")
      [ -f "$_q" ] || { echo "找不到混合对手: $_p" >&2; exit 1; }
      MIX_ARGS+=("$_q")
    done
    EXTRA+=(--opponent-mix "$(IFS=,; echo "${MIX_ARGS[*]}")")
  elif [ -n "$OPPONENT_SEED" ]; then
    SEED_PATH=$(resolve_path "$OPPONENT_SEED")
    [ -f "$SEED_PATH" ] || { echo "找不到对手种子: $OPPONENT_SEED" >&2; exit 1; }
    EXTRA+=(--opponent-seed "$SEED_PATH")
  fi
fi

if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "输出目录已存在且非空: $OUT" >&2
  echo "换一个新的，例如: OUT=${OUT}-$(date +%m%d%H%M)" >&2
  exit 2
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "==> DRY_RUN（不启动训练）"
  echo "    mode=$MODE init=$INIT envs=$NUM_ENVS updates=$UPDATES"
  echo "    CKPT=$CKPT"
  echo "    CONFIG=$CONFIG"
  echo "    OUT=$OUT"
  echo "    REWARD_SET=${HOLOBOXING_REWARD_SET:-<默认 .py>}"
  [ -n "${OPPONENT_MIX:-}" ] && echo "    OPPONENT_MIX=$OPPONENT_MIX"
  [ -n "${OPPONENT_SEED:-}" ] && echo "    OPPONENT_SEED=$OPPONENT_SEED"
  exit 0
fi
echo "==> RL: envs=$NUM_ENVS updates=$UPDATES mode=$MODE init=$INIT out=$OUT"
if [ "$MODE" = "selfplay" ]; then
  echo "    对手池: 容量 $OPPONENT_POOL, 每 $OPPONENT_REFRESH 轮刷新"
  [ -n "$OPPONENT_SEED" ] && [ -z "${OPPONENT_MIX:-}" ] && echo "    0 号对手: $OPPONENT_SEED"
  [ -n "${OPPONENT_MIX:-}" ] && echo "    多对手混合: $OPPONENT_MIX"
fi
echo "    checkpoint 每 ${CHECKPOINT_SECONDS} 秒存一次"
mkdir -p "$(dirname "$OUT")"
# 训练前把奖励定义和权重存一份快照，方便复现
REWARD_SNAP="${OUT%/}.rewards"
mkdir -p "$REWARD_SNAP"
cp "$REPO/holoboxing/training/envs/mujoco_rewards.py" "$REWARD_SNAP/" 2>/dev/null || true
cp "$REPO/holoboxing/training/tasks/combat/mdp/rewards.py" "$REWARD_SNAP/" 2>/dev/null || true
# JSON 覆盖文件也要存（以前只存 .py，实际跑的权重却是 JSON，复现时会漂移）
if [ -n "${HOLOBOXING_REWARD_SET:-}" ] && [ -f "${HOLOBOXING_REWARD_SET}" ]; then
  cp "${HOLOBOXING_REWARD_SET}" "$REWARD_SNAP/rewards.json"
  echo "    奖励权重快照: ${REWARD_SNAP}/rewards.json"
fi

LOG_TMP="${OUT%/}.train.log"     # 先写同级，训练后再挪进 OUT（OUT 必须先保持空）
set +e
"$PY" -m holoboxing.training.train_rl \
  --assets "$HOLOBOXING_ASSETS" --lower "$HOLOBOXING_LOWER" \
  --amp-motions "$HOLOBOXING_DATA" \
  "${INIT_ARG[@]}" \
  --config "$CONFIG" \
  --training-mode "$MODE" --output "$OUT" \
  --num-envs "$NUM_ENVS" --updates "$UPDATES" \
  --seed "$SEED" --device cuda:0 --checkpoint-interval-seconds "$CHECKPOINT_SECONDS" "${EXTRA[@]}" 2>&1 | tee "$LOG_TMP"
RC=${PIPESTATUS[0]}
set -e
if [ -d "$OUT" ]; then mv -f "$LOG_TMP" "$OUT/train.log"; LOG="$OUT/train.log"
  [ -d "$REWARD_SNAP" ] && mv -f "$REWARD_SNAP" "$OUT/reward-config" || true
else LOG="$LOG_TMP"; fi
echo "日志: ${LOG}（$(wc -l < "$LOG") 行）"

# 清理 1.6 GB 的 lower_batch_*.onnx 中间副本（下次训练会自动重建）
# 想保留设 KEEP_RUNTIME=1
if [ "${KEEP_RUNTIME:-0}" != "1" ] && [ -d "$OUT/.runtime" ]; then
  SZ=$(du -sh "$OUT/.runtime" 2>/dev/null | cut -f1)
  rm -rf "$OUT/.runtime"
  echo "已清理 $OUT/.runtime（释放 ${SZ:-?}）"
fi

if [ $RC -eq 0 ]; then
  echo "完成: $OUT"
  ls -lh "$OUT"/model_*.pt 2>/dev/null | tail -3
else
  echo "训练失败 (退出码 $RC)，失败现场在 $OUT" >&2
fi
exit $RC
