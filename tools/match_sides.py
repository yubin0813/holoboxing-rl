#!/usr/bin/env python3
"""核对一场对局里，红蓝双方各是哪个模型。

用法:
  python tools/match_sides.py <match.json> <模型1.onnx> [模型2.onnx ...]

原理: match.json 的 summary.model_id 是 [红方sha256, 蓝方sha256]，
      与 ONNX 文件 sha256 对比即可确定谁是谁。
"""
import hashlib
import json
import os
import sys

if len(sys.argv) < 3:
    sys.exit("用法: python tools/match_sides.py <match.json> <模型1.onnx> [模型2.onnx ...]")

mj = sys.argv[1]
models = sys.argv[2:]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

ids = json.load(open(mj))["summary"]["model_id"]
table = {sha(m): os.path.basename(m) for m in models}

print(f"对局: {mj}")
for i, label in ((0, "红方 (先手, actor 0)"), (1, "蓝方 (后手, actor 1)")):
    got = ids[i] if i < len(ids) else "?"
    name = table.get(got, "❓ 不在给定文件里")
    print(f"  {label}: {name}")
    print(f"      sha256 = {got[:32]}…")
