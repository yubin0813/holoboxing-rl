#!/usr/bin/env bash
# 步骤 4：导出 ONNX（默认同时产出端侧剪枝版）
#
# 用法:
#   bash train/04_export.sh <checkpoint.pt> [输出路径] [--no-bpu] [--mode N] [--dry-run]
#
# 路径兼容：从仓库根或 HoloMotion/ 下调用均可；results/xxx 自动落到 HoloMotion/results/xxx，
# HoloMotion/results/xxx 也认（会自动折叠重复的 HoloMotion/HoloMotion）。
#
# 默认行为:
#   1. 导出原始 ONNX（含 OneHot 等算子）
#   2. 生成 <名字>-bpu.onnx（固化 argmin 分支 + 常量折叠，节点数约减半）
#   3. 用真实观测逐帧验证两者输出是否一致，不为 0 就报警
#
#   省略输出路径时写到 results/boxing.onnx；若已存在则自动加时间戳。
set -euo pipefail
source "$(dirname "$0")/env.sh"
CALLER_PWD=${CALLER_PWD:-$PWD}
source "$(dirname "$0")/paths.sh"

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 1 ] || usage

CKPT_IN=$1; shift
OUT_ARG=""; BPU=1; MODE=2; DRY_RUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-bpu) BPU=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --mode)   MODE=${2:?--mode 需要数字}; shift 2 ;;
    -h|--help) usage ;;
    *)        OUT_ARG=$1; shift ;;
  esac
done

# 路径统一解析：results/xxx、HoloMotion/results/xxx、绝对路径、相对 cwd 都认
CKPT_IN=$(resolve_path "$CKPT_IN")
[ -f "$CKPT_IN" ] || { echo "找不到检查点: $CKPT_IN" >&2
  [ -d "$(dirname "$CKPT_IN")" ] && echo "  该目录下现有: $(ls "$(dirname "$CKPT_IN")" | head -5 | tr '\n' ' ')" >&2
  exit 1; }
CKPT=$(realpath -e -- "$CKPT_IN")
cd "$REPO"

if [ -n "$OUT_ARG" ]; then
  OUT=$(resolve_path "$OUT_ARG")
else
  OUT=$(resolve_path "results/boxing.onnx")
fi
# 防呆：文件名不要再带 -bpu，脚本会自己加
case "$OUT" in *-bpu.onnx) OUT="${OUT%-bpu.onnx}.onnx" ;; esac
if [ -e "$OUT" ]; then
  OUT="${OUT%.onnx}-$(date +%m%d-%H%M).onnx"
  echo "目标已存在，改写到: ${OUT#$REPO/}"
fi
if [ "$DRY_RUN" = "1" ]; then
  echo "==> DRY_RUN：只解析路径，不导出"
  echo "    CKPT: $CKPT"
  echo "    OUT : $OUT"
  exit 0
fi
mkdir -p "$(dirname "$OUT")"

# ---------- 1) 原始导出 ----------
echo "==> [1/3] 导出原始 ONNX"
"$PY" -m holoboxing.training.export --checkpoint "$CKPT" --output "$OUT"
ORIG_SIZE=$(stat -c %s "$OUT")
echo "    ${OUT#$REPO/}  ${ORIG_SIZE} 字节"

if [ "$BPU" = "0" ]; then
  echo "==> 已跳过端侧剪枝（--no-bpu）"
  exit 0
fi

# ---------- 2) 端侧剪枝 ----------
BPU_OUT="${OUT%.onnx}-bpu.onnx"
echo
echo "==> [2/3] 生成端侧剪枝版"
"$PY" "$ROOT/tools/sanitize_onnx.py" "$OUT" "$BPU_OUT" --mode "$MODE" \
  --verify "$HOLOBOXING_DATA" 2>&1 | tee "${BPU_OUT%.onnx}.log" \
  | grep -E "替换 OneHot|节点数|剩余算子|精度对比|文件" || true

# ---------- 3) 判定 ----------
echo
echo "==> [3/3] 结论"
VERIFY_LINE=$(grep "精度对比" "${BPU_OUT%.onnx}.log" 2>/dev/null | tail -1 || true)
if [ -z "$VERIFY_LINE" ]; then
  echo "⚠️  没有拿到验证结果（onnxsim 可能失败），请手动检查 ${BPU_OUT#$REPO/}" >&2
  exit 1
fi
echo "    $VERIFY_LINE"
ERR=$(echo "$VERIFY_LINE" | sed -n 's/.*最大绝对误差 \([0-9.eE+-]*\).*/\1/p')
DIFF=$(echo "$VERIFY_LINE" | sed -n 's/.*差异样本 \([0-9]*\).*/\1/p')
if [ "${ERR:-1}" = "0.00e+00" ] && [ "${DIFF:-1}" = "0" ]; then
  echo "    ✅ 剪枝版与原版逐帧一致，可直接用于评测和端侧"
else
  echo "    ⚠️  剪枝版与原始版有差异（误差 ${ERR:-?}，差异样本 ${DIFF:-?}）" >&2
  echo "       argmin 分布可能变了，考虑改用不固化的方案或换 --mode" >&2
  exit 3
fi

echo
echo "产物:"
printf "  %-42s %s\n" "${OUT#$REPO/}" "$(numfmt --to=iec "$ORIG_SIZE")  原始（对照用）"
printf "  %-42s %s\n" "${BPU_OUT#$REPO/}" "$(numfmt --to=iec "$(stat -c %s "$BPU_OUT")")  端侧（对外交付）"