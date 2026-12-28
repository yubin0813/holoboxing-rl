#!/usr/bin/env python3
"""把 ONNX 里的 OneHot 改写成 S600 可执行的等价形式（不需要重训）。

为什么改：
  S600 官方算子支持表（OE v3.10.0）里 OneHot 是 BPU=N / CPU=N，整条链路都不支持。
  拳击模型里有两处 `Abs -> ArgMin -> OneHot -> Cast -> Where`（多选一 + one-hot 加权），
  不改就过不了 hb_compile。

改写的形式（只用 S600 支持的算子）：
  1) Cast(index -> int64)                       [.., k]
  2) Reshape 到一维 [n]，n = prod(.., k)
  3) Gather(EYE[k,k], idx_flat, axis=0)          -> [n, k]  命中位为 1，其余 0
  4) Mul/Add 还原 on/off 取值，Reshape 回 [.., k, k]
    EYE 是常量表，越界索引在整条链上同样是运行期报错，与原 OneHot 行为一致。

限制：
  - 只支持 axis=-1、depth/values 为常量的 OneHot（本赛题模型就是这种形态）。
  - 索引张量的外层形状来自 onnx shape_inference；batch 维未知时按 1 处理
    （torch 导出的 [unk, 5, 5] 在运行期就是 1）。改写后若不放心，用 --verify 逐帧比对。

等价性：
  OneHot = 单位矩阵按索引取行 -> 第 kk 位为 1，再乘 (on-off) 加 off；
  Gather(EYE, idx) 就是「按索引取行」，所以结果逐位一致（浮点除外，本模型 values 是 int64）。

用法:
  python3 tools/rewrite_onehot.py in.onnx out.onnx                 # 改写 + onnxsim 常量折叠
  python3 tools/rewrite_onehot.py in.onnx out.onnx --no-sim        # 只改写
  python3 tools/rewrite_onehot.py in.onnx out.onnx --verify 500    # 改写 + 逐帧一致性对比
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _const_value(graph, name):
    for n in graph.node:
        if n.op_type == "Constant" and n.output[0] == name:
            for a in n.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
    for init in graph.initializer:
        if init.name == name:
            return numpy_helper.to_array(init)
    return None


def tensor_dtype(np_arr):
    """numpy dtype -> ONNX TensorProto 数据类型枚举。"""
    return helper.np_dtype_to_tensor_dtype(np.asarray(np_arr).dtype)


def _tensor(name, arr, dtype):
    a = np.asarray(arr, dtype=np.dtype(dtype)).ravel()
    return helper.make_tensor(name, helper.np_dtype_to_tensor_dtype(a.dtype),
                              [int(d) for d in np.asarray(arr).shape], a.tolist())


def _collect_shapes(model):
    """在整模型上跑一次 shape_inference，返回 {张量名: [定值维度...]}（未知维记为 None）。"""
    from onnx import shape_inference

    out = {}
    try:
        mi = shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001
        return out
    for v in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
        tt = v.type.tensor_type
        out[v.name] = [d.dim_value if d.HasField("dim_value") and d.dim_value else None
                       for d in list(tt.shape.dim)]
    return out


def _shape(graph, name):
    """取张量形状（逐维定值）；任一一维未知则返回 None。"""
    candidates = list(graph.value_info) + list(graph.input) + list(graph.output)
    for v in candidates:
        if v.name == name and v.type.HasField("tensor_type"):
            dims = [d.dim_value if d.HasField("dim_value") and d.dim_value else None
                    for d in list(v.type.tensor_type.shape.dim)]
            return dims if dims and all(d is not None for d in dims) else None
    return None


def _split_axis(node):
    """返回 OneHot 输出的 [外层形状, k]：shape 来自原 tensor 的 shape 属性。"""
    for a in node.attribute:
        if a.name == "value" and a.type == onnx.AttributeProto.TENSOR:
            return numpy_helper.to_array(a.t)
    return None


def rewrite(g, uniq=None, model=None):
    """把 graph 里所有可改写的 OneHot 替换掉，返回 (替换数, 跳过信息)。"""
    uniq = uniq or (lambda s: s)
    graph = g
    by_out = {}
    for n in graph.node:
        for o in n.output:
            by_out[o] = n
    new_nodes, extra_inits, skipped = [], [], []
    replaced = 0

    k_holder = [None]

    def dims_of(name):
        if name in known:
            return known[name]
        return _shape(graph, name)

    known = _collect_shapes(model) if model is not None else {}
    if os.environ.get("REWRITE_DEBUG"):
        print("[debug] known:", known.get("/actor/decoder/ArgMin_output_0"))

    for node in graph.node:
        if node.op_type != "OneHot":
            new_nodes.append(node)
            continue

        axis = next((a.i for a in node.attribute if a.name == "axis"), -1)
        depth = _const_value(graph, node.input[1])
        values = _const_value(graph, node.input[2])
        prod = by_out.get(node.input[0])
        if axis != -1 or depth is None or values is None:
            skipped.append((node.name, "axis!= -1 或 depth/values 非常量"))
            new_nodes.append(node)
            continue

        k = int(np.ravel(depth)[0])
        k_holder[0] = k
        off, on = float(np.ravel(values)[0]), float(np.ravel(values)[-1])
        src = node.input[0]          # 索引张量，形状 [.., k]
        out = node.output[0]         # [.., k]

        try:
            prefix = node.name or "OneHot"
            dims = None
            try:
                dd = dims_of(src)
                if not (dd and len(dd) >= 2 and dd[-1] == k):
                    od = dims_of(out)
                    dd = od[:-1] if (od and od[-1] == k) else None
                if dd and len(dd) >= 2 and len(dd) <= 3 and dd[1:]:
                    # batch 维（程序层）未知时按 1 处理：torch 导出常见 unk，运行期恒为 1
                    dims = [1 if d is None else int(d) for d in dd]
            except Exception:  # noqa: BLE001
                dims = None
            if dims is None:
                raise RuntimeError(f"{prefix}: 无法确定 OneHot 输入形状，跳过改写")

            units_t = _tensor(uniq(f"{prefix}__units"), np.eye(k, dtype=np.float32), np.float32)
            extra_inits.append(units_t)
            idx64 = uniq(f"{prefix}__idx64")
            new_nodes.append(helper.make_node("Cast", [src], [idx64], name=uniq(f"{prefix}__CastIdx"),
                                              to=TensorProto.INT64))

            flat_n = int(np.prod(dims))
            flat_shape = _tensor(uniq(f"{prefix}__flat_shape"), [flat_n], np.int64)
            extra_inits.append(flat_shape)
            idx_flat = uniq(f"{prefix}__idx_flat")
            new_nodes.append(helper.make_node("Reshape", [idx64, flat_shape.name], [idx_flat],
                                              name=uniq(f"{prefix}__Flat")))
            oh_flat = uniq(f"{prefix}__onehot")
            new_nodes.append(helper.make_node("Gather", [units_t.name, idx_flat], [oh_flat],
                                              name=uniq(f"{prefix}__Gather"), axis=0))

            dv_ = _tensor(uniq(f"{prefix}__delta"), [on - off], np.float32)
            ov_ = _tensor(uniq(f"{prefix}__off"), [off], np.float32)
            extra_inits.extend([dv_, ov_])
            sc_ = uniq(f"{prefix}__scaled")
            new_nodes.append(helper.make_node("Mul", [oh_flat, dv_.name], [sc_],
                                              name=uniq(f"{prefix}__Scale")))
            ad_ = uniq(f"{prefix}__addoff")
            new_nodes.append(helper.make_node("Add", [sc_, ov_.name], [ad_],
                                              name=uniq(f"{prefix}__OffAdd")))

            back = _tensor(uniq(f"{prefix}__back_shape"), list(dims) + [k], np.int64)
            extra_inits.append(back)
            new_nodes.append(helper.make_node("Reshape", [ad_, back.name], [out + "__out"],
                                              name=uniq(f"{prefix}__BackShape")))
            new_nodes.append(helper.make_node("Cast", [out + "__out"], [out], name=uniq(f"{prefix}__Out"),
                                              to=tensor_dtype(values)))
            replaced += 1
            continue
        except RuntimeError as exc:
            skipped.append(str(exc))
            new_nodes.append(node)

    if not replaced:
        return 0, skipped
    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(extra_inits)
    return replaced, skipped


def op_hist(graph):
    return collections.Counter(n.op_type for n in graph.node)


def verify(src, dst, n_samples=500, real_obs=None, seed=0, tol=1e-5):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    a = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(dst, so, providers=["CPUExecutionProvider"])
    name = a.get_inputs()[0].name

    if real_obs is not None and len(real_obs):
        pool = np.asarray(real_obs, dtype=np.float32)[:, :1097][:n_samples]
    else:
        pool = np.random.default_rng(seed).standard_normal((n_samples, 1097)).astype(np.float32)

    worst, differ, n = 0.0, 0, 0
    for o in pool:
        ya = a.run(None, {name: o[None]})[0]
        yb = b.run(None, {name: o[None]})[0]
        dd = float(np.abs(ya - yb).max())
        worst = max(worst, dd)
        differ += int(dd > tol)
        n += 1
    return {"frames": n, "differ": differ, "max_abs": worst, "tol": tol}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--no-sim", action="store_true", help="不做 onnxsim 常量折叠")
    ap.add_argument("--verify", type=int, default=0, help="对比帧数（0 = 不验）")
    ap.add_argument("--real-obs", default=None, help="真实 obs .npy/.npz，形状 [N,1097]")
    args = ap.parse_args()

    m = onnx.load(args.src)
    before = op_hist(m.graph)
    n, skipped = rewrite(m.graph, model=m)
    print(f"OneHot 改写: {n} 处" + (f"（跳过 {skipped}）" if skipped else ""))
    if n == 0:
        print("没有可改写的 OneHot，直接复制原模型")
        onnx.save(onnx.load(args.src), args.dst)
        return 0

    onnx.checker.check_model(m)
    onnx.save(m, args.dst)

    if not args.no_sim:
        try:
            import onnxsim
            sm, ok = onnxsim.simplify(m)
            if ok and sm is not None:
                onnx.checker.check_model(sm)
                onnx.save(sm, args.dst)
                print("onnxsim 常量折叠: 成功")
            else:
                print("onnxsim 自检未通过，保留未折叠版本")
        except Exception as e:  # noqa: BLE001
            print(f"onnxsim 跳过（{e}），保留未折叠版本")

    after = op_hist(onnx.load(args.dst).graph)
    print("\n算子变化:")
    for k in sorted(set(before) | set(after)):
        b_, a_ = before.get(k, 0), after.get(k, 0)
        if a_ != b_:
            print(f"  {k:20s} {b_:4d} -> {a_:4d}")
    print(f"节点数: {sum(before.values())} -> {sum(after.values())}")
    print(f"文件: {os.path.getsize(args.src) / 1e6:.2f} MB -> {os.path.getsize(args.dst) / 1e6:.2f} MB")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from s600_op_support import lookup

    bad = {k: v for k, v in after.items() if lookup(k) == ("N", "N")}
    print(f"改写后 S600 仍不支持的算子: {bad or '无'}")

    rc = 0
    if args.verify:
        obs = None
        if args.real_obs:
            z = np.load(args.real_obs)
            obs = z[list(z.keys())[0]] if isinstance(z, np.lib.npyio.NpzFile) else z
        st = verify(args.src, args.dst, args.verify, real_obs=obs)
        print(f"\n一致性: {st['frames']} 帧, 超差 {st['differ']} 帧, 最大绝对误差 {st['max_abs']:.3e}")
        print(json.dumps(st, ensure_ascii=False))
        rc = 0 if st["max_abs"] <= st["tol"] else 1

    return rc if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
