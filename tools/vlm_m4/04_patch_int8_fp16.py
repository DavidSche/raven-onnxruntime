#!/usr/bin/env python3
"""Repair ORT quantize_dynamic output generated from an FP16 decoder graph.

ORT's dynamic quantizer emits DynamicQuantizeLinear(FP16 input) and
MatMulInteger -> Cast(FP16) -> Mul(FP32 scales), both of which are invalid
ONNX type combinations. This tool inserts the missing FP16<->FP32 casts while
keeping the graph IO types FP16:

  FP16 --Cast(float)--> DynamicQuantizeLinear -> MatMulInteger(int32)
       --Cast(float)--> Mul(float scales) --Cast(fp16)--> original output

It rewrites the model in place (external data kept in decoder.onnx.data).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def patch(model_path: Path) -> dict:
    m = onnx.load(model_path, load_external_data=True)
    if any("vlm_m4_int8_fp16_patch" in p.key for p in m.metadata_props):
        raise RuntimeError(f"{model_path} is already cast-patched")
    g = m.graph
    nodes = list(g.node)
    # Build producer / type maps from original value_info (before adding casts).
    vi = {v.name: v for v in g.value_info}
    vi.update({v.name: v for v in g.output})
    vi.update({v.name: v for v in g.input})
    elem = {}
    for name, v in vi.items():
        tt = v.type.tensor_type
        if tt.elem_type:
            elem[name] = tt.elem_type
    for t in g.initializer:
        elem[t.name] = t.data_type
    added = []
    # 1. Cast each DynamicQuantizeLinear input to FLOAT (1).
    cast_cache = {}
    for n in nodes:
        if n.op_type != "DynamicQuantizeLinear":
            continue
        old_in = n.input[0]
        t = elem.get(old_in)
        # Only FP16 inputs need a cast; if type unknown, ORT will reject it and
        # this tool is only called on FP16 source graphs.
        if t != TensorProto.FLOAT16:
            continue
        if old_in not in cast_cache:
            new_name = old_in + "_to_fp32_for_dql"
            added.append(
                helper.make_node(
                    "Cast",
                    [old_in],
                    [new_name],
                    name=new_name + "_cast",
                    to=TensorProto.FLOAT,
                )
            )
            cast_cache[old_in] = new_name
        n.input[0] = cast_cache[old_in]
    # 1b. Weight scales in the quantized graph stay FP16, while activation
    # scales from DynamicQuantizeLinear are FP32; cast FP16 scale inputs of
    # the scales-multiply Mul to FLOAT.
    scale_cast_cache = {}
    for n in nodes:
        if n.op_type != "Mul" or "scales_mul" not in n.name:
            continue
        for idx, inp in enumerate(n.input):
            if elem.get(inp) != TensorProto.FLOAT16:
                continue
            if inp not in scale_cast_cache:
                new_name = inp + "_fp16_scale_to_fp32"
                added.append(
                    helper.make_node(
                        "Cast",
                        [inp],
                        [new_name],
                        name=new_name + "_cast",
                        to=TensorProto.FLOAT,
                    )
                )
                scale_cast_cache[inp] = new_name
            n.input[idx] = scale_cast_cache[inp]
    # 2. MatMulInteger -> Cast nodes: cast int32 to FLOAT, not FP16.
    mi_outputs = {o for n in nodes if n.op_type == "MatMulInteger" for o in n.output}
    mi_cast_nodes = []
    for n in nodes:
        if n.op_type != "Cast" or n.input[0] not in mi_outputs:
            continue
        for a in n.attribute:
            if a.name == "to" and a.i != TensorProto.FLOAT:
                a.i = TensorProto.FLOAT
        mi_cast_nodes.append(n)
    # 3. The scale Mul after each MatMulInteger cast now outputs FLOAT; restore
    #    the original output name via a trailing Cast(FLOAT16). Keep the Mul
    #    result under a fresh intermediate name so all consumers stay valid.
    mul_by_output = {}
    for n in nodes:
        if n.op_type == "Mul":
            mul_by_output[n.output[0]] = n
    restored = 0
    for cn in mi_cast_nodes:
        cast_out = cn.output[0]
        for n in nodes:
            if n.op_type != "Mul" or cast_out not in n.input:
                continue
            old_out = n.output[0]
            inner = old_out + "_fp32_scale_mul"
            n.output[0] = inner
            added.append(
                helper.make_node(
                    "Cast",
                    [inner],
                    [old_out],
                    name=old_out + "_to_fp16_cast",
                    to=TensorProto.FLOAT16,
                )
            )
            restored += 1
    all_nodes = nodes + added
    # Topological sort (stable) so inserted casts precede consumers.
    depth = {}
    available = set(v.name for v in g.input) | set(v.name for v in g.initializer)
    remaining = {n.name: n for n in all_nodes}
    ordered = []
    while remaining:
        progressed = False
        for name in list(remaining):
            n = remaining[name]
            if all((i == "" or i in available) for i in n.input):
                ordered.append(n)
                available.update(o for o in n.output if o)
                del remaining[name]
                progressed = True
        if not progressed:
            raise RuntimeError("cycle or unresolved input in patched graph")
    del g.node[:]
    g.node.extend(ordered)
    # onnx.save_model appends into an existing external-data file instead of
    # truncating, so remove the stale blob first (all tensors are in memory).
    data_path = Path(model_path.as_posix() + ".data")
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        m,
        model_path.as_posix(),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="decoder.onnx.data",
        size_threshold=1024,
    )
    return {
        "dynamic_quantize_linear_nodes": sum(1 for n in nodes if n.op_type == "DynamicQuantizeLinear"),
        "dql_input_casts_added": len(cast_cache),
        "scale_mul_input_casts_added": len(scale_cast_cache),
        "matmul_integer_nodes": len(mi_outputs),
        "matmul_integer_casts_fixed": len(mi_cast_nodes),
        "fp16_output_casts_added": restored,
        "total_nodes_added": len(added),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", required=True)
    args = ap.parse_args()
    qd = Path(args.quant_dir)
    model_path = qd / "decoder.onnx"
    info = patch(model_path)
    rec_path = qd / "quantization_record.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["fp16_dynamic_quant_cast_patch"] = info
    rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
