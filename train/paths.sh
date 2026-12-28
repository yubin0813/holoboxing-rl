#!/usr/bin/env bash
# 路径解析助手：把用户给的「输出/检查点/配置/对手」路径统一解析成绝对路径。
#
# 用法：在 train/*.sh 里先捕获调用者目录、再 source 本文件：
#   CALLER_PWD=${CALLER_PWD:-$PWD}
#   source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
#   P=$(resolve_path "results/xxx")     # 绝对路径
#
# 支持的写法（从仓库根 ~/robot_boxing 或 HoloMotion/ 下调用都行）：
#   results/xxx                  → HoloMotion/results/xxx
#   holoboxing/xxx               → HoloMotion/holoboxing/xxx
#   thirdparties/xxx, assets/xxx → HoloMotion/...
#   HoloMotion/results/xxx       → HoloMotion/results/xxx
#   HoloMotion/HoloMotion/xxx    → 自动折叠成一个 HoloMotion
#   /abs/path                    → 原样
#   其它相对路径                  → 相对调用者当前目录
normalize_path() {
  python3 - "$1" <<'PY'
import os, sys
p = os.path.normpath(sys.argv[1])
sep = os.sep
dup = f"{sep}HoloMotion{sep}HoloMotion{sep}"
while dup in p:
    p = p.replace(dup, f"{sep}HoloMotion{sep}")
print(p)
PY
}

resolve_path() {
  local p="$1"
  case "$p" in
    /*) : ;;
    HoloMotion/*) p="$REPO/${p#HoloMotion/}" ;;
    results/*|holoboxing/*|thirdparties/*|assets/*) p="$REPO/$p" ;;
    *) p="${CALLER_PWD:-$PWD}/$p" ;;
  esac
  normalize_path "$p"
}
