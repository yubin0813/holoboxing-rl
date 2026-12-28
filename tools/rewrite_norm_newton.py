#!/usr/bin/env python3
"""Replace the final top-level L2-normalization Div nodes with a Newton-refined
reciprocal so int16 quantization cannot saturate the inverse norm at 1.0.

The rewrite is semantically equivalent in float32 (up to ~1e-6) and leaves the
rest of the graph unchanged. Usage:
  rewrite_norm_newton.py INPUT.onnx OUTPUT.onnx [--steps 3]
"""
import argparse
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference

TARGETS = ("/Div_2", "/Div_4", "/Div_5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--rewrite-l2", action="store_true", help="replace top-level ReduceL2 with Mul+ReduceSum+Sqrt")
    ap.add_argument("--l2-prefix", default="/actor/", help="skip ReduceL2 names starting with this prefix")
    args = ap.parse_args()
    targets = {t for t in args.targets.split(",") if t}

    model = onnx.load(args.input)
    graph = model.graph
    names = {o for n in graph.node for o in n.output} | {i.name for i in graph.initializer}
    two = "newton_two_f32"
    if two not in names:
        graph.initializer.append(numpy_helper.from_array(np.asarray(2.0, np.float32), two))
    axes_name = "newton_axes_int64"
    if axes_name not in names:
        graph.initializer.append(numpy_helper.from_array(np.asarray([-1], np.int64), axes_name))
    new_nodes = []
    replaced = []
    replaced_l2 = []
    for node in graph.node:
        if args.rewrite_l2 and node.op_type == "ReduceL2" and not node.name.startswith(args.l2_prefix):
            x = node.input[0]
            out = node.output[0]
            base = "newton_l2_" + node.name.strip("/").replace("/", "_")
            sq, ss = base + "_sq", base + "_sum"
            attrs = {a.name: a for a in node.attribute}
            keepdims = attrs["keepdims"].i if "keepdims" in attrs else 1
            # Use the node's reduction axes when present; all top-level L2 are over -1.
            if "axes" in attrs:
                axes = list(attrs["axes"].ints)
                if axes != [-1]:
                    graph.initializer.append(numpy_helper.from_array(np.asarray(axes, np.int64), base + "_axes"))
                    ax = base + "_axes"
                else:
                    ax = axes_name
            else:
                ax = axes_name
            new_nodes.append(helper.make_node("Mul", [x, x], [sq], name=base + "_mul"))
            new_nodes.append(helper.make_node("ReduceSum", [sq, ax], [ss], name=base + "_reduce", keepdims=keepdims))
            new_nodes.append(helper.make_node("Sqrt", [ss], [out], name=base + "_sqrt"))
            replaced_l2.append(node.name)
            continue
        if node.name not in targets or node.op_type != "Div":
            new_nodes.append(node)
            continue
        assert len(node.input) == 2, node.name
        num, den = node.input
        out = node.output[0]
        base = "newton_" + node.name.strip("/").replace("/", "_")
        r = base + "_r0"
        made = [helper.make_node("Reciprocal", [den], [r], name=base + "_reciprocal")]
        for k in range(1, args.steps + 1):
            # r_k = r_{k-1} * (2 - d * r_{k-1})
            prod = f"{base}_prod{k}"
            corr = f"{base}_corr{k}"
            rk = f"{base}_r{k}"
            made.append(helper.make_node("Mul", [den, r], [prod], name=f"{base}_mul_d{k}"))
            made.append(helper.make_node("Sub", [two, prod], [corr], name=f"{base}_sub{k}"))
            made.append(helper.make_node("Mul", [r, corr], [rk], name=f"{base}_mul_r{k}"))
            r = rk
        made.append(helper.make_node("Mul", [num, r], [out], name=f"{base}_apply"))
        new_nodes.extend(made)
        replaced.append(node.name)
    graph.node.clear()
    graph.node.extend(new_nodes)
    graph = shape_inference.infer_shapes(model).graph
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, args.output)
    print("replaced", replaced, "with", args.steps, "Newton steps; L2", replaced_l2, "; nodes", len(graph.node))


if __name__ == "__main__":
    main()
