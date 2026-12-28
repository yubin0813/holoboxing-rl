#!/usr/bin/env python3
"""Generate a minimal *contract-compliant* dummy policy ONNX for smoke tests.

Interface (from holoboxing/README.zh-CN.md):
    input  obs          float32 [1, 1097]
    output target_pose  float32 [1, 225]   -> reshape [1,5,5,9]

Output is a constant pose: zero position + identity orientation (X=(1,0,0),
Z=(0,0,1)) for all 5 future steps x 5 bodies.  The graph still consumes `obs`
so it is not a pure constant graph.

Run inside the eval image (it ships onnx==1.18.0):
    docker run --rm --entrypoint python \
      -v ~/robot_boxing/tools:/scripts:ro -v ~/robot_boxing/models:/out \
      horizonrobotics/holomotion:holoboxing-eval-v12-amd64 \
      /scripts/make_dummy_policy.py --out /out/dummy_policy.onnx
"""
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CONTRACT = "holomotion_v2_boxing_obs1097_target_pose225_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out/dummy_policy.onnx")
    args = ap.parse_args()

    # [1, 5 future steps, 5 bodies, 9] -> flatten
    pose = np.zeros((1, 5, 5, 9), dtype=np.float32)
    pose[:, :, :, 0:3] = 0.0                 # px,py,pz
    pose[:, :, :, 3:6] = (1.0, 0.0, 0.0)     # X axis
    pose[:, :, :, 6:9] = (0.0, 0.0, 1.0)     # Z axis
    flat = pose.reshape(1, 225)

    obs = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 1097])
    outp = helper.make_tensor_value_info("target_pose", TensorProto.FLOAT, [1, 225])

    nodes = [
        # obs[:, 0:225] -> [1,225]
        helper.make_node("Slice", ["obs", "starts", "ends", "axes"], ["slice"]),
        # * 0.0 -> keeps the graph dependent on obs
        helper.make_node("Mul", ["slice", "zero"], ["zeros"]),
        # + constant pose -> target_pose
        helper.make_node("Add", ["zeros", "pose"], ["target_pose"]),
    ]
    inits = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "starts"),
        numpy_helper.from_array(np.array([225], dtype=np.int64), "ends"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero"),
        numpy_helper.from_array(flat, "pose"),
    ]

    graph = helper.make_graph(nodes, "holoboxing_dummy_policy", [obs], [outp], inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="holoboxing-dummy",
    )
    model.ir_version = 8
    model.doc_string = "Smoke-test policy: constant identity pose, no dynamics."
    model.metadata_props.add(key="policy_contract", value=CONTRACT)

    onnx.checker.check_model(model)
    onnx.save(model, args.out)

    import os
    print("wrote %s (%d bytes)" % (args.out, os.path.getsize(args.out)))
    print("input : obs          float32 [1,1097]")
    print("output: target_pose  float32 [1,225]")
    print("contract:", CONTRACT)


if __name__ == "__main__":
    main()