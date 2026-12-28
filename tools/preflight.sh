#!/usr/bin/env bash
# 交付前快检：两道门禁，全 PASS 才算候选
#
# 用法:
#   bash tools/preflight.sh 模型.onnx
#   bash tools/preflight.sh 模型.onnx --match           # 顺便跑一局并校验哈希
#
# 门禁 1  官方接口验收（合约 / 格式 / 体积）
# 门禁 2  端侧算子（无 OneHot/ArgMin/ScatterND 等）
#
# 退出码 0 = 两条都 PASS；非 0 = 有 FAIL，别交付
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${1:?用法: bash tools/preflight.sh <模型.onnx> [--match]}
RUN_MATCH=0; OPS_ONLY=0
for a in "${@:2}"; do
  [ "$a" = "--match" ] && RUN_MATCH=1
  [ "$a" = "--ops-only" ] && OPS_ONLY=1
done

[ -f "$MODEL" ] || { echo "找不到模型: $MODEL" >&2; exit 1; }
MODEL=$(realpath -e -- "$MODEL")
PY=$ROOT/.venv-holoboxing/bin/python
BASE=$(basename "${MODEL%.onnx}")
STAMP=$(date +%m%d-%H%M)
FAIL=0
LOG_DIR="$ROOT/.cache/preflight"
mkdir -p "$LOG_DIR"

echo "════════════════════════════════════════"
echo " 交付前快检: $BASE"
echo " sha256: $(sha256sum "$MODEL" | cut -d' ' -f1)"
echo "════════════════════════════════════════"
echo

if [ "$OPS_ONLY" = "1" ]; then
  echo "── 门禁 1/2  官方接口验收 ── ⏭️ 已跳过（--ops-only，训练中不占显存）"
  RUN_MATCH=0
else
echo "── 门禁 1/2  官方接口验收 ──"
VAL_OUT="$ROOT/HoloMotion/results/preflight-$BASE-$STAMP.json"
if ( cd "$ROOT" && ./boxing validate "$MODEL" --output "results/preflight-$BASE-$STAMP.json" ) >$LOG_DIR/pf_val.log 2>&1; then
  STATUS=$($PY -c "import json;print(json.load(open('$VAL_OUT'))['status'])" 2>/dev/null || echo "?")
  if [ "$STATUS" = "PASS" ]; then
    echo "   ✅ PASS  ($(python3 -c "import json;print(json.load(open('$VAL_OUT')).get('size_check',{}).get('total_bytes','?'))" 2>/dev/null) 字节)"
  else
    echo "   ❌ FAIL  status=$STATUS"; FAIL=1
    grep -E '"error_reason"|"error_code"' "$VAL_OUT" 2>/dev/null | head -3
  fi
else
  echo "   ❌ FAIL  验收命令执行失败"; FAIL=1
  tail -5 $LOG_DIR/pf_val.log 2>/dev/null
fi
fi
echo

echo "── 门禁 2/2  端侧算子 ──"
if "$PY" "$ROOT/tools/check_bpu_ops.py" "$MODEL" --json "$ROOT/HoloMotion/results/preflight-ops-$BASE.json" >$LOG_DIR/pf_ops.log 2>&1; then
  echo "   ✅ PASS  $(grep -c . $LOG_DIR/pf_ops.log >/dev/null; grep '节点数' $LOG_DIR/pf_ops.log | sed 's/^ *//')"
else
  echo "   ❌ FAIL"; FAIL=1
  grep -E "禁用算子|❌|   -" $LOG_DIR/pf_ops.log | head -5
fi
echo

if [ "$RUN_MATCH" = "1" ]; then
  echo "── 附带：跑一局并校验哈希 ──"
  if ( cd "$ROOT" && ./boxing match "$MODEL" ) >$LOG_DIR/pf_match.log 2>&1; then
    MD=$(ls -dt "$ROOT"/HoloMotion/results/match-* | head -1)
    OK=$($PY - "$MODEL" "$MD/match.json" <<'EOF'
import hashlib, json, sys
h = hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()
mid = json.load(open(sys.argv[2]))['summary']['model_id'][0]
print("OK" if h == mid else "MISMATCH")
EOF
)
    if [ "$OK" = "OK" ]; then
      echo "   ✅ model_id 与模型 sha256 一致"
      $PY "$ROOT/tools/match_stats.py" "$MD/match.json" | grep -E "比分|右/左|平均" | sed 's/^/   /'
    else
      echo "   ❌ match.json 的 model_id 与模型不一致"; FAIL=1
    fi
  else
    echo "   ❌ 对局执行失败"; FAIL=1
  fi
  echo
fi

echo "════════════════════════════════════════"
if [ "$FAIL" = "0" ]; then
  echo " ✅ 全部 PASS —— 可以交付"
else
  echo " ❌ 有门禁未通过 —— 不要交付，也不要继续练新版本"
fi
echo "════════════════════════════════════════"
exit $FAIL