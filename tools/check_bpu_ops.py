#!/usr/bin/env python3
"""RDK S600 端侧算子门禁（依据地瓜官方 OE v3.10.0 支持表）。

用法:
  python3 tools/check_bpu_ops.py 模型.onnx [--json 报告.json] [--rule 文件名规则.json] [--strict]

判定（来源 tools/s600_op_support.py，官方文档 2026-12-10）:
  FAIL  - 出现 BPU/CPU 都不支持的算子（如 OneHot、Loop、Scan、Range、Einsum…）
          —— 这类算子既不能落 BPU 也不能落 CPU，HBM 转换必然失败
  WARN  - 只能落 CPU 的算子（Pow、NonZero、ReduceProd、ReduceLogSum、NonMaxSuppression…）
          —— 能出 HBM，但会拖慢推理链；--strict 时也判失败
  NOTE  - BPU 可执行但带约束的算子（如 Sqrt/Elu 仅 qint8/qint16/float16、Slice 要求常量参数）
          —— 只提示，量化时需要关注
  INFO  - 编译期会被折叠的算子（Constant/Shape/ConstantOfShape…）

接口/大小检查默认按初赛拳击接口 obs[1,1097] -> target_pose[1,225]；
决赛若接口有变，用 --rule 传 JSON 覆盖：
  {"inputs": {"obs": [1, 1097]}, "outputs": {"target_pose": [1, 225]}, "max_bytes": 50000000}

退出码:
  0 PASS  1 FAIL  2 用法/文件错误
"""
import argparse
import collections
import json
import os
import sys

import onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s600_op_support import (  # noqa: E402
    BPU_CONSTRAINTS,
    FOLDED_BY_COMPILER,
    lookup,
)

DEFAULT_RULE = {
    "inputs": {"obs": [1, 1097]},
    "outputs": {"target_pose": [1, 225]},
    "max_bytes": 50_000_000,
}


def _shape(t):
    return [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
            for d in t.type.tensor_type.shape.dim]


def check_model(path, rule):
    m = onnx.load(path)
    g = m.graph
    ops = collections.Counter(n.op_type for n in g.node)

    fail, warn, note, info = [], [], [], []

    for op in sorted(ops):
        sup = lookup(op)
        n = ops[op]
        if sup is None:
            if op in ("DequantizeLinear", "QuantizeLinear"):
                # 官方标为 BPU=N / CPU=Y，仅会影响 IO 精度，不单独报错
                warn.append(f"{op}×{n}（仅 CPU：量化适配层）")
            elif "Sequence" in op or "String" in op or "Optional" in op or "Regex" in op:
                fail.append(f"{op}×{n}（Sequence/String/Optional 类算子，S600 均不支持）")
            else:
                warn.append(f"{op}×{n}（不在官方 S600 ONNX 表内，需向地瓜确认）")
            continue
        bpu, cpu = sup
        if bpu == "N" and cpu == "N":
            fail.append(f"{op}×{n}（BPU=N, CPU=N）")
        elif bpu == "N":
            warn.append(f"{op}×{n}（BPU=N, CPU=Y，会落到 CPU 拖慢推理）")
        else:
            if op in BPU_CONSTRAINTS and op not in FOLDED_BY_COMPILER:
                note.append(f"{op}×{n}：{BPU_CONSTRAINTS[op]}")
            if op in FOLDED_BY_COMPILER:
                info.append(f"{op}×{n}（编译期折叠）")

    problems = []

    # ---- 接口检查
    ins = {i.name: _shape(i) for i in g.input if i.name not in {x.name for x in g.initializer}}
    outs = {o.name: _shape(o) for o in g.output}
    for name, shape in rule["inputs"].items():
        if name not in ins:
            problems.append(f"缺少输入 {name}，实际输入 {list(ins)}")
        elif ins[name] != shape:
            problems.append(f"输入 {name} 形状 {ins[name]} != 期望 {shape}")
    for name, shape in rule["outputs"].items():
        if name not in outs:
            problems.append(f"缺少输出 {name}，实际输出 {list(outs)}")
        elif outs[name] != shape:
            problems.append(f"输出 {name} 形状 {outs[name]} != 期望 {shape}")

    # 动态维 / 非 float 输入
    for name, shape in ins.items():
        if any(isinstance(d, str) for d in shape) or 0 in shape:
            problems.append(f"输入 {name} 含动态维 {shape}（HBM 需要静态 shape）")

    size = os.path.getsize(path)
    if size >= rule["max_bytes"]:
        problems.append(f"体积超限: {size} ≥ {rule['max_bytes']}")

    # 全图算子（含子图）
    def walk(gs):
        c = collections.Counter()
        for n in gs.node:
            c[n.op_type] += 1
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    c.update(walk(a.g))
                elif a.type == onnx.AttributeProto.GRAPHS:
                    for sub in a.graphs:
                        c.update(walk(sub))
        return c

    all_ops = walk(g)
    return {
        "model": path,
        "bytes": size,
        "nodes": len(g.node),
        "ops": dict(sorted(ops.items(), key=lambda x: (-x[1], x[0]))),
        "inputs": ins,
        "outputs": outs,
        "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in m.opset_import],
        "fail": fail,
        "warn": warn,
        "note": note,
        "info": info,
        "problems": problems,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--json", default=None)
    ap.add_argument("--rule", default=None, help="接口/大小规则 JSON，缺省为初赛拳击接口")
    ap.add_argument("--strict", action="store_true", help="只能落 CPU 的算子也判 FAIL")
    ap.add_argument("--quiet", action="store_true", help="只输出结论行")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        print(f"找不到文件: {args.model}", file=sys.stderr)
        return 2

    rule = json.loads(json.dumps(DEFAULT_RULE))
    if args.rule:
        rule.update(json.load(open(args.rule)))

    r = check_model(args.model, rule)
    status = 1 if (r["fail"] or r["problems"] or (args.strict and r["warn"])) else 0
    r["status"] = "PASS" if status == 0 else "FAIL"

    if not args.quiet:
        print(f"文件      : {r['model']}")
        print(f"大小      : {r['bytes'] / 1e6:.2f} MB（限 {rule['max_bytes'] / 1e6:.1f} MB）")
        print(f"节点/opset: {r['nodes']} / {', '.join(r['opset'])}")
        print(f"输入/输出 : {r['inputs']} -> {r['outputs']}")
        print(f"算子(s): {dict(list(r['ops'].items())[:12])}{' …' if len(r['ops']) > 12 else ''}")
        print()
        for label, items in (("❌ 不支持", r["fail"]), ("⚠️ 仅CPU", r["warn"]),
                             ("🔎 约束", r["note"]), ("ℹ️ 折叠", r["info"])):
            if items:
                print(f"{label}:")
                for it in items:
                    print("   -", it)
        if r["problems"]:
            print("❌ 接口/体积问题:")
            for p in r["problems"]:
                print("   -", p)

            for p in r["problems"]:
                print("   -", p)
        print()

    print(("✅ PASS" if status == 0 else "❌ FAIL") + f"  {r['model']}")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2, ensure_ascii=False)
        if not args.quiet:
            print(f"报告: {args.json}")
    return status


if __name__ == "__main__":
    sys.exit(main())