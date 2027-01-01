#!/usr/bin/env python3
"""Build the deterministic toy ONNX graphs used by Phase 55.

The models are tiny single-purpose graphs (no weights) that isolate the CUDA
attention-chain numerical mechanism:

  softmax_toy.onnx       Softmax over a capacity-padded last axis
  attn_toy3.onnx         QK^T -> scale -> mask -> Cast(fp32) -> Softmax ->
                         Cast(fp16) -> PV MatMul
  mm_toy.onnx            batched PV MatMul [1,8,2,260,C] x [1,8,1,C,128]
  gemm_fixed_lda.onnx    2D Gemm (transA=1) [C,260] x [C,128] -> [260,128]
                         with constant leading dimensions 260/128 and only the
                         contraction length K=C varying (zero-padded tail).

The builder is intentionally deterministic: fixed opset 13, IR version 9, no
metadata, no external data. The Go runner embeds the resulting SHA-256 values
and refuses to run if the generated files differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def save(model: onnx.ModelProto, out_dir: Path, name: str) -> dict:
    onnx.checker.check_model(model)
    path = out_dir / name
    onnx.save(model, str(path))
    raw = path.read_bytes()
    return {"file": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def build_softmax(out_dir: Path) -> dict:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 2, 260, "C"])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 2, 260, "C"])
    node = helper.make_node("Softmax", ["x"], ["y"], axis=4)
    graph = helper.make_graph([node], "toy_softmax", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    return save(model, out_dir, "softmax_toy.onnx")


def build_attention(out_dir: Path) -> dict:
    q = helper.make_tensor_value_info("q", TensorProto.FLOAT16, [1, 8, 2, 260, 128])
    k = helper.make_tensor_value_info("k", TensorProto.FLOAT16, [1, 8, 1, "C", 128])
    v = helper.make_tensor_value_info("v", TensorProto.FLOAT16, [1, 8, 1, "C", 128])
    mask = helper.make_tensor_value_info("mask", TensorProto.FLOAT16, [1, 1, 1, 1, "C"])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 8, 2, 260, 128])
    logits_o = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 8, 2, 260, "C"])
    probs_o = helper.make_tensor_value_info("probs16", TensorProto.FLOAT16, [1, 8, 2, 260, "C"])
    scale = helper.make_tensor("scale", TensorProto.FLOAT16, [], [0.08838834764831845])
    nodes = [
        helper.make_node("Transpose", ["k"], ["kT"], perm=[0, 1, 2, 4, 3]),
        helper.make_node("MatMul", ["q", "kT"], ["qk"]),
        helper.make_node("Mul", ["qk", "scale"], ["scaled"]),
        helper.make_node("Add", ["scaled", "mask"], ["logits16"]),
        helper.make_node("Cast", ["logits16"], ["logits"], to=TensorProto.FLOAT),
        helper.make_node("Softmax", ["logits"], ["probs"], axis=-1),
        helper.make_node("Cast", ["probs"], ["probs16"], to=TensorProto.FLOAT16),
        helper.make_node("MatMul", ["probs16", "v"], ["out"]),
    ]
    graph = helper.make_graph(nodes, "toy_attn", [q, k, v, mask], [out, logits_o, probs_o], [scale])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    return save(model, out_dir, "attn_toy3.onnx")


def build_matmul(out_dir: Path) -> dict:
    p = helper.make_tensor_value_info("p", TensorProto.FLOAT16, [1, 8, 2, 260, "C"])
    v = helper.make_tensor_value_info("v", TensorProto.FLOAT16, [1, 8, 1, "C", 128])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [1, 8, 2, 260, 128])
    node = helper.make_node("MatMul", ["p", "v"], ["out"])
    graph = helper.make_graph([node], "toy_mm", [p, v], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    return save(model, out_dir, "mm_toy.onnx")


def build_gemm_fixed_lda(out_dir: Path) -> dict:
    # Input shapes [K=C, M=260] and [K=C, N=128] with Gemm(transA=1):
    # leading dimensions stay 260 and 128 for every C; only K=C (with a zero
    # padded tail beyond 260) varies.
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT16, ["C", 260])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT16, ["C", 128])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT16, [260, 128])
    node = helper.make_node("Gemm", ["a", "b"], ["out"], transA=1, transB=0, alpha=1.0, beta=0.0)
    graph = helper.make_graph([node], "toy_gemm_fixed_lda", [a, b], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    return save(model, out_dir, "gemm_fixed_lda.onnx")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="output directory (outside the repo)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = [
        build_softmax(args.out),
        build_attention(args.out),
        build_matmul(args.out),
        build_gemm_fixed_lda(args.out),
    ]
    print(json.dumps({"onnx_version": onnx.__version__, "models": models}, indent=2))


if __name__ == "__main__":
    main()
