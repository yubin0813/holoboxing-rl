#!/usr/bin/env python3
"""RDK S600 ONNX 算子支持表（官方，d-robotics OE 工具链 v3.10.0）。

来源（2026-12-10 抓取）：
  https://developer.d-robotics.cc/oe_s_doc/guide/supported_op_list/operator_support/onnx_operator_support_s600
  https://developer.d-robotics.cc/oe_s_doc/guide/supported_op_list/operator_constraints_bpu/onnx_operator_constraints_list_s600

表格含义：BPU = 能否在地瓜 BPU 上执行；CPU = 能否在板端 CPU 上执行（N/N 即整条链路都不支持）。
"""

# 官方表格逐行录入：(算子, BPU, CPU)。带 (deprecated) 的以 ONNX 代次命名。
OFFICIAL_S600_ONNX: dict[str, tuple[str, str]] = {
    "Abs": ("Y", "Y"), "Acos": ("Y", "Y"), "Acosh": ("Y", "Y"), "Add": ("Y", "Y"),
    "AffineGrid": ("N", "N"), "And": ("Y", "Y"), "ArgMax": ("Y", "Y"), "ArgMin": ("Y", "Y"),
    "Asin": ("Y", "Y"), "Asinh": ("Y", "Y"), "Atan": ("Y", "Y"), "Atanh": ("Y", "Y"),
    "AveragePool": ("Y", "Y"), "BatchNormalization": ("Y", "Y"), "Bernoulli": ("N", "N"),
    "BitShift": ("N", "Y"), "BitwiseAnd": ("Y", "Y"), "BitwiseNot": ("Y", "Y"),
    "BitwiseOr": ("Y", "Y"), "BitwiseXor": ("Y", "Y"), "BlackmanWindow": ("N", "N"),
    "Cast": ("Y", "Y"), "CastLike": ("N", "N"), "Ceil": ("Y", "Y"), "Celu": ("Y", "Y"),
    "CenterCropPad": ("N", "N"), "Clip": ("Y", "Y"), "Col2Im": ("N", "N"),
    "Compress": ("N", "N"), "Concat": ("Y", "Y"), "ConcatFromSequence": ("N", "N"),
    "Constant": ("Y", "Y"), "ConstantOfShape": ("Y", "Y"), "Conv": ("Y", "Y"),
    "ConvInteger": ("N", "N"), "ConvTranspose": ("Y", "Y"), "Cos": ("Y", "Y"),
    "Cosh": ("Y", "Y"), "CumSum": ("Y", "Y"), "DeformConv": ("Y", "Y"), "DFT": ("N", "N"),
    "DepthToSpace": ("Y", "Y"), "DequantizeLinear": ("N", "Y"), "Det": ("N", "N"),
    "Div": ("Y", "Y"), "Dropout": ("Y", "Y"), "DynamicQuantizeLinear": ("N", "N"),
    "Einsum": ("N", "N"), "Elu": ("Y", "Y"), "Equal": ("Y", "Y"), "Erf": ("Y", "Y"),
    "Exp": ("Y", "Y"), "Expand": ("Y", "Y"), "EyeLike": ("Y", "Y"), "Flatten": ("Y", "Y"),
    "Floor": ("Y", "Y"), "GRU": ("Y", "Y"), "Gather": ("Y", "Y"), "GatherElements": ("Y", "Y"),
    "GatherND": ("Y", "Y"), "Gelu": ("Y", "Y"), "Gemm": ("Y", "Y"),
    "GlobalAveragePool": ("Y", "Y"), "GlobalLpPool": ("N", "N"), "GlobalMaxPool": ("Y", "Y"),
    "Greater": ("Y", "Y"), "GreaterOrEqual": ("Y", "Y"), "GridSample": ("Y", "Y"),
    "GroupNormalization": ("Y", "Y"), "HammingWindow": ("N", "N"), "HannWindow": ("N", "N"),
    "HardSigmoid": ("Y", "Y"), "HardSwish": ("Y", "Y"), "Hardmax": ("N", "N"),
    "Identity": ("Y", "Y"), "If": ("Y", "Y"), "ImageDecoder": ("N", "N"),
    "InstanceNormalization": ("Y", "Y"), "IsInf": ("N", "N"), "IsNaN": ("N", "N"),
    "LRN": ("N", "N"), "LSTM": ("Y", "Y"), "LayerNormalization": ("Y", "Y"),
    "LeakyRelu": ("Y", "Y"), "Less": ("Y", "Y"), "LessOrEqual": ("Y", "Y"), "Log": ("Y", "Y"),
    "LogSoftmax": ("Y", "Y"), "Loop": ("N", "N"), "LpNormalization": ("N", "N"),
    "LpPool": ("N", "N"), "MatMul": ("Y", "Y"), "MatMulInteger": ("N", "N"),
    "Max": ("Y", "Y"), "MaxPool": ("Y", "Y"), "MaxRoiPool": ("N", "N"),
    "MaxUnpool": ("N", "N"), "Mean": ("N", "N"), "MeanVarianceNormalization": ("N", "N"),
    "MelWeightMatrix": ("N", "N"), "Min": ("Y", "Y"), "Mish": ("Y", "Y"), "Mod": ("Y", "Y"),
    "Mul": ("Y", "Y"), "Multinomial": ("N", "N"), "Neg": ("Y", "Y"),
    "NegativeLogLikelihoodLoss": ("N", "N"), "NonMaxSuppression": ("N", "Y"),
    "NonZero": ("N", "Y"), "Not": ("Y", "Y"), "OneHot": ("N", "N"), "Optional": ("N", "N"), "OptionalGetElement": ("N", "N"), "OptionalHasElement": ("N", "N"),
    "Or": ("Y", "Y"), "PRelu": ("Y", "Y"), "Pad": ("Y", "Y"), "Pow": ("N", "Y"),
    "QLinearConv": ("N", "N"), "QLinearMatMul": ("N", "N"), "QuantizeLinear": ("N", "Y"),
    "RNN": ("N", "N"), "RandomNormal": ("N", "N"), "RandomNormalLike": ("N", "N"),
    "RandomUniform": ("N", "N"), "RandomUniformLike": ("N", "N"), "Range": ("N", "N"),
    "Reciprocal": ("Y", "Y"), "RegexFullMatch": ("N", "N"), "ReduceL1": ("N", "N"), "ReduceL2": ("Y", "Y"),
    "ReduceLogSum": ("N", "Y"), "ReduceLogSumExp": ("N", "N"), "ReduceMax": ("Y", "Y"),
    "ReduceMean": ("Y", "Y"), "ReduceMin": ("Y", "Y"), "ReduceProd": ("N", "Y"),
    "ReduceSum": ("Y", "Y"), "ReduceSumSquare": ("N", "N"), "Relu": ("Y", "Y"),
    "Reshape": ("Y", "Y"), "Resize": ("Y", "Y"), "ReverseSequence": ("N", "N"),
    "RoiAlign": ("N", "N"), "Round": ("Y", "Y"), "STFT": ("N", "N"), "Scan": ("N", "N"),
    "Scatter": ("N", "N"), "ScatterElements": ("Y", "Y"), "ScatterND": ("Y", "Y"),
    "Selu": ("Y", "Y"), "SequenceAt": ("N", "N"), "SequenceConstruct": ("N", "N"), "SequenceEmpty": ("N", "N"),
    "SequenceErase": ("N", "N"), "SequenceInsert": ("N", "N"), "SequenceLength": ("N", "N"),
    "SequenceMap": ("N", "N"), "Shape": ("Y", "Y"),
    "Shrink": ("N", "N"), "Sigmoid": ("Y", "Y"), "Sign": ("Y", "Y"), "Sin": ("Y", "Y"),
    "Sinh": ("Y", "Y"), "Size": ("Y", "Y"), "Slice": ("Y", "Y"), "Softmax": ("Y", "Y"),
    "SoftmaxCrossEntropyLoss": ("N", "N"), "Softplus": ("Y", "Y"), "Softsign": ("Y", "Y"),
    "SpaceToDepth": ("Y", "Y"), "Split": ("Y", "Y"), "SplitToSequence": ("N", "N"),
    "Sqrt": ("Y", "Y"), "Squeeze": ("Y", "Y"), "StringNormalizer": ("N", "N"), "StringConcat": ("N", "N"), "StringSplit": ("N", "N"), "Sub": ("Y", "Y"),
    "Sum": ("Y", "Y"), "Tan": ("Y", "Y"), "Tanh": ("Y", "Y"),
    "TfIdfVectorizer": ("N", "N"), "ThresholdedRelu": ("Y", "Y"), "Tile": ("Y", "Y"),
    "TopK": ("Y", "Y"), "Transpose": ("Y", "Y"), "Trilu": ("Y", "Y"), "Unique": ("N", "N"),
    "Unsqueeze": ("Y", "Y"), "Upsample": ("N", "N"), "Where": ("Y", "Y"), "Xor": ("Y", "Y"),
}

# BPU 可执行但必须满足数据类型/属性约束的算子（摘自官方「ONNX 算子 BPU 约束列表」）。
# 值只保留与拳击模型相关的要点，完整约束见官方文档。
BPU_CONSTRAINTS: dict[str, str] = {
    "Abs": "仅 qint8/qint16/float16",
    "Acos": "仅 qint8/qint16/float16",
    "Acosh": "仅 qint8/qint16/float16",
    "Asin": "仅 qint8/qint16/float16",
    "Asinh": "仅 qint8/qint16/float16",
    "Atan": "仅 qint8/qint16/float16",
    "Atanh": "仅 qint8/qint16/float16",
    "Cast": "saturate 必须为 1；不支持 float16/float32 -> bool",
    "Ceil": "仅 qint8/qint16/float16",
    "Clip": "min/max 必须是常量或与输入同 dtype",
    "Conv": "conv 1d 仅 qint8/qint16",
    "ConvTranspose": "convtranspose 1d/2d 仅 qint8/qint16",
    "Cos": "支持 qint8/qint16/float16/float32",
    "Cosh": "仅 qint8/qint16/float16",
    "Div": "输入输出 dtype 必须一致",
    "Elu": "仅 qint8/qint16/float16",
    "Erf": "仅 qint8/qint16/float16",
    "Exp": "仅 qint8/qint16/float16",
    "Gemm": "A/B 仅 qint8/qint16",
    "Gelu": "仅 qint8/qint16/float16",
    "GRU": "仅 qint8/qint16，且所有维度有上限",
    "Log": "仅 qint8/qint16/float16",
    "LogSoftmax": "受限",
    "MaxPool": "受限",
    "Not": "bool",
    "Reciprocal": "仅 qint8/qint16/float16",
    "Relu": "qint32/float32 时必须能与 Conv 融合",
    "Resize": "按 case 区分，多数仅 qint8",
    "Round": "支持 qint8/qint16/float16/float32",
    "ScatterND": "仅 float16/float32",
    "Selu": "仅 qint8/qint16/float16",
    "Sigmoid": "仅 qint8/qint16/float16",
    "Sign": "仅 qint8/qint16/float16",
    "Sin": "仅 qint8/qint16/float16",
    "Sinh": "仅 qint8/qint16/float16",
    "Slice": "starts/ends/axes/steps 必须为常量且 steps > 0；各维 < 2097152",
    "Softmax": "受限",
    "Softplus": "仅 qint8/qint16/float16",
    "Sqrt": "仅 qint8/qint16/float16",
    "Tanh": "仅 qint8/qint16/float16",
    "Where": "condition 必须是 bool",
}

# 编译期会被常量折叠/图优化消掉的算子（不必担心落位，但若折叠失败仍需可按上表执行）
FOLDED_BY_COMPILER = {"Constant", "Shape", "ConstantOfShape", "BatchNormalization", "Dropout", "Identity"}


def lookup(op: str) -> tuple[str, str] | None:
    """返回 (BPU, CPU)，未知算子返回 None。"""
    return OFFICIAL_S600_ONNX.get(op)


def is_bpu_ok(op: str) -> bool:
    r = lookup(op)
    return bool(r) and r[0] == "Y"


def is_supported_anywhere(op: str) -> bool:
    r = lookup(op)
    return bool(r) and (r[0] == "Y" or r[1] == "Y")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(f"表中共 {len(OFFICIAL_S600_ONNX)} 个算子")
        print("不支持的:", sorted(k for k, v in OFFICIAL_S600_ONNX.items() if v == ("N", "N")))
        print("仅 CPU 支持的:", sorted(k for k, v in OFFICIAL_S600_ONNX.items() if v == ("N", "Y")))
    else:
        for op in sys.argv[1:]:
            print(f"{op:20s} {lookup(op)}  {BPU_CONSTRAINTS.get(op, '')}")