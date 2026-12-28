#!/usr/bin/env python3
"""把解码器里的 OneHot/ArgMin 离散分支剪掉，输出端侧友好的 ONNX。

用法:
  python tools/sanitize_onnx.py 输入.onnx 输出.onnx [--mode 2] [--no-sim] [--verify 数据目录]

原理:
  模型里有两处 OneHot(argmin(...), depth=3)，是解码器的"三选一"离散选择。
  实测在真实观测上 98.9% 的帧取 2、0.9% 取 1。端侧 BPU 不支持 OneHot，
  所以把它固化成常量，再让 onnxsim 把整条常量分支折叠掉。
"""
import argparse
import glob
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def find_onehot(model):
    return [n for n in model.graph.node if n.op_type == "OneHot"]


def pin_onehot(model, mode=2):
    """把 OneHot 节点替换成常量 [0,..,1,..,0]。"""
    replaced = []
    for node in find_onehot(model):
        depth = None
        for n in model.graph.node:
            if n.op_type == "Constant" and n.output[0] == node.input[1]:
                for a in n.attribute:
                    if a.name == "value":
                        depth = int(numpy_helper.to_array(a.t).ravel()[0])
        if depth is None:
            depth = 3
        if not 0 <= mode < depth:
            raise ValueError(f"mode {mode} 超出深度 {depth}")
        vals = np.zeros((depth,), dtype=np.float32)
        vals[mode] = 1.0
        out_name = node.output[0]
        # 用 Constant 顶替
        node.op_type = "Constant"
        node.input.clear()
        node.input.extend([])
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute(
            "value", numpy_helper.from_array(vals, name=out_name + "_const"))])
        replaced.append((out_name, depth))
    return replaced


def op_hist(model):
    import collections
    return collections.Counter(n.op_type for n in model.graph.node)


def verify(orig, new, data_dir, limit=400):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.log_severity_level = 3
    a = ort.InferenceSession(orig, so, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(new, so, providers=["CPUExecutionProvider"])
    files = sorted(glob.glob(os.path.join(data_dir, "clip-*.npz")))[:12]
    worst = 0.0
    n = differ = 0
    for p in files:
        obs = np.load(p)["obs"]
        for i in range(0, len(obs), max(1, len(obs) // (limit // max(1, len(files))))):
            o = obs[i:i + 1].astype(np.float32)
            if o.shape[1] != 1097:
                continue
            ya = a.run(None, {"obs": o})[0]
            yb = b.run(None, {"obs": o})[0]
            d = float(np.abs(ya - yb).max())
            worst = max(worst, d)
            if d > 1e-4:
                differ += 1
            n += 1
    return n, differ, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--mode", type=int, default=2)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--verify", default=None, help="prepared 数据目录，跑精度对比")
    args = ap.parse_args()

    m = onnx.load(args.src)
    before = op_hist(m)
    rep = pin_onehot(m, args.mode)
    print(f"替换 OneHot: {len(rep)} 处 -> 固定 mode={args.mode}")
    onnx.save(m, args.dst)

    if not args.no_sim:
        import onnxsim
        print("运行 onnxsim 常量折叠 ...")
        sm, ok = onnxsim.simplify(args.dst)
        if not ok:
            print("⚠️ onnxsim 自检未通过，保留未简化版本")
        else:
            onnx.save(sm, args.dst)
            m = sm

    after = op_hist(m)
    print("\n算子变化:")
    for k in sorted(set(before) | set(after)):
        b, a = before.get(k, 0), after.get(k, 0)
        if a != b:
            print(f"  {k:18s} {b:3d} -> {a:3d}")
    print(f"\n节点数: {sum(before.values())} -> {sum(after.values())}")
    print("剩余算子:", dict(sorted(after.items(), key=lambda x: -x[1])))
    print(f"文件: {os.path.getsize(args.dst)/1e6:.2f} MB")

    if args.verify:
        n, differ, worst = verify(args.src, args.dst, args.verify)
        print(f"\n精度对比: {n} 个样本, 差异样本 {differ}, 最大绝对误差 {worst:.2e}")


if __name__ == "__main__":
    main()