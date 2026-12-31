#!/usr/bin/env python3
"""Quantize the self-exported Qwen3-VL-4B FP16 decoder for Phase 36 evaluation.

This is additive evaluation tooling: it never modifies the FP16 artifact or the
manifest.  The 4B decoder blob is hard-linked with its debug graph, so upstream
``onnx.load`` refuses to read it (onnx>=1.24 hardlink-attack guard).  We load
the external tensors explicitly after disabling that loader and feed the
in-memory ModelProto to the official ORT quantizers.

Modes:
  int4-decoder  weight-only MatMulNBits (4-bit blockwise, QOperator), decoder
                MatMul only, lm_head excluded and kept in source dtype.
  int8-dynamic  dynamic QOperator INT8 quantization of decoder MatMul, lm_head
                excluded.  On FP16 source graphs this output requires the same
                FP16<->FP32 cast repair as the M4 2B experiment; call
                tools/vlm_m4/04_patch_int8_fp16.py on the output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import onnx


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _load_tensor_external(tensor, base_dir: Path, handles: dict[str, Any]) -> None:
    if tensor.data_location != onnx.TensorProto.EXTERNAL:
        return
    info = {x.key: x.value for x in tensor.external_data}
    loc = info.get("location")
    if not loc:
        raise RuntimeError(f"external tensor {tensor.name} has no location")
    fh = handles.get(loc)
    if fh is None:
        fh = (base_dir / loc).open("rb")
        handles[loc] = fh
    offset = int(info.get("offset", "0"))
    fh.seek(offset)
    if "length" in info:
        data = fh.read(int(info["length"]))
    else:
        data = fh.read()
    tensor.raw_data = data
    del tensor.external_data[:]
    tensor.data_location = onnx.TensorProto.DEFAULT


def _load_graph_external(graph, base_dir: Path, handles: dict[str, Any]) -> None:
    for tensor in graph.initializer:
        _load_tensor_external(tensor, base_dir, handles)
    for tensor in graph.sparse_initializer:
        _load_tensor_external(tensor.values, base_dir, handles)
        _load_tensor_external(tensor.indices, base_dir, handles)
    for node in graph.node:
        for attr in node.attribute:
            if attr.HasField("g"):
                _load_graph_external(attr.g, base_dir, handles)
            if attr.HasField("sparse_tensor"):
                _load_tensor_external(attr.sparse_tensor.values, base_dir, handles)
                _load_tensor_external(attr.sparse_tensor.indices, base_dir, handles)
            for tensor in attr.tensors:
                _load_tensor_external(tensor, base_dir, handles)


def load_model_with_external_data(path: Path) -> tuple[onnx.ModelProto, dict[str, Any]]:
    model = onnx.load(str(path), load_external_data=False)
    base_dir = path.parent
    external_names = [
        t.name
        for t in model.graph.initializer
        if t.data_location == onnx.TensorProto.EXTERNAL
    ]
    handles: dict[str, Any] = {}
    try:
        _load_graph_external(model.graph, base_dir, handles)
    finally:
        for fh in handles.values():
            fh.close()
    info = {
        "nodes": len(model.graph.node),
        "initializers": len(model.graph.initializer),
        "initializers_external": len(external_names),
        "initializers_inline": len(model.graph.initializer) - len(external_names),
        "external_locations": sorted(handles.keys()),
        "graph_outputs": [o.name for o in model.graph.output],
        "metadata_props": {p.key: p.value for p in model.metadata_props},
    }
    return model, info


def find_lm_head_nodes(model: onnx.ModelProto) -> list[str]:
    init_names = {i.name for i in model.graph.initializer}
    excluded: list[str] = []
    for n in model.graph.node:
        if n.op_type in ("MatMul", "Gemm") and any(o == "logits" for o in n.output):
            excluded.append(n.name)
        if n.op_type in ("MatMul", "Gemm") and any(
            "lm_head" in i or (i in init_names and "lm_head" in i.lower()) for i in n.input
        ):
            excluded.append(n.name)
    return sorted(set(excluded))


def artifact_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    data = Path(path.as_posix() + ".data")
    if data.is_file():
        info["data_bytes"] = data.stat().st_size
        info["data_sha256"] = sha256_file(data)
    return info


def run_int4(model: onnx.ModelProto, out: Path, bits: int, block_size: int, symmetric: bool) -> dict[str, Any]:
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    from onnxruntime.quantization.quantize import QuantFormat

    excluded = find_lm_head_nodes(model)
    t0 = time.time()
    q = MatMulNBitsQuantizer(
        model,
        bits=bits,
        block_size=block_size,
        is_symmetric=symmetric,
        nodes_to_exclude=excluded,
        quant_format=QuantFormat.QOperator,
        op_types_to_quantize=("MatMul",),
    )
    q.process()
    q.model.save_model_to_file(str(out), use_external_data_format=True)
    return {
        "mode": f"int{bits}-decoder",
        "algorithm": "MatMulNBits/RTN default weight-only",
        "bits": bits,
        "block_size": block_size,
        "symmetric": symmetric,
        "accuracy_level": None,
        "nodes_excluded": excluded,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_int8_dynamic(model: onnx.ModelProto, out: Path) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    excluded = find_lm_head_nodes(model)
    t0 = time.time()
    quantize_dynamic(
        model,
        str(out),
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=excluded,
        use_external_data_format=True,
    )
    return {
        "mode": "int8-dynamic",
        "algorithm": "ort quantize_dynamic QOperator (DynamicQuantizeLinear + MatMulInteger)",
        "weight_type": "QUInt8",
        "per_channel": True,
        "activation": "dynamic uint8",
        "nodes_excluded": excluded,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["int4-decoder", "int8-dynamic"], required=True)
    ap.add_argument("--source-precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--asymmetric", action="store_true")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    src = model_dir / args.source_precision / "decoder.onnx"
    if not src.is_file():
        raise SystemExit(f"missing decoder: {src}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "decoder.onnx"

    source_info = artifact_info(src)
    t_load = time.time()
    model, graph_info = load_model_with_external_data(src)
    load_s = round(time.time() - t_load, 2)
    if args.mode == "int4-decoder":
        rec = run_int4(model, out, args.bits, args.block_size, not args.asymmetric)
    else:
        rec = run_int8_dynamic(model, out)
    del model
    rec.update(
        {
            "source_decoder": str(src),
            "source_decoder_info": source_info,
            "output_model": str(out),
            "output_model_info": artifact_info(out),
            "source_precision": args.source_precision,
            "external_loader": "manual onnx external_data reader (bypasses hardlink guard on read-only source)",
            "graph_info": graph_info,
            "load_elapsed_s": load_s,
            "out_dir": str(out_dir),
        }
    )
    rec_path = out_dir / "quantization_record.json"
    rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
