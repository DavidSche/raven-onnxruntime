#!/usr/bin/env python3
"""M4 quantization evaluation helper for WeVisOne-VL-2B ONNX variants.

This script is for M4 *evaluation* of INT8/INT4 candidates. It does not
modify the FP32/FP16 primary artifacts. Quantized variants are written under
a caller-selected directory; the manifest is only updated if a candidate is
adopted (current M4 decision: see doc/vlm_m4_report.md).

Modes:
  int4-decoder  weight-only MatMulNBits (4-bit, blockwise) for decoder only;
                lm_head is excluded and kept in source dtype; vision/embed are
                reused from the FP16 artifact.
  int8-dynamic  dynamic QOperator INT8 quantization of MatMul for decoder;
                lm_head is excluded; vision/embed are reused from FP16.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import onnx


def _find_lm_head_node(model_path: Path) -> list[str]:
    m = onnx.load(str(model_path), load_external_data=False)
    init_names = {i.name for i in m.graph.initializer}
    excluded = []
    for n in m.graph.node:
        if n.op_type in ("MatMul", "Gemm") and any(o == "logits" for o in n.output):
            excluded.append(n.name)
        # Also exclude the projection whose initializer/name mentions lm_head.
        if n.op_type in ("MatMul", "Gemm") and any(
            "lm_head" in i or i in init_names and "lm_head" in i.lower() for i in n.input
        ):
            excluded.append(n.name)
    return sorted(set(excluded))


def run_int4(model_dir: Path, out_dir: Path, bits: int, block_size: int, symmetric: bool) -> dict:
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    from onnxruntime.quantization.quantize import QuantFormat

    src = model_dir / "fp16" / "decoder.onnx"
    if not src.exists():
        src = model_dir / "fp32" / "decoder.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "decoder.onnx"
    excluded = _find_lm_head_node(src)
    t0 = time.time()
    q = MatMulNBitsQuantizer(
        str(src),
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
        "source_decoder": str(src),
        "output_model": str(out),
        "algorithm": "MatMulNBits/RTN default weight-only",
        "bits": bits,
        "block_size": block_size,
        "symmetric": symmetric,
        "accuracy_level": None,
        "nodes_excluded": excluded,
        "elapsed_s": round(time.time() - t0, 2),
    }


def run_int8_dynamic(model_dir: Path, out_dir: Path, source_precision: str) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = model_dir / source_precision / "decoder.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "decoder.onnx"
    excluded = _find_lm_head_node(src)
    t0 = time.time()
    quantize_dynamic(
        str(src),
        str(out),
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=excluded,
        use_external_data_format=True,
    )
    return {
        "mode": "int8-dynamic",
        "source_decoder": str(src),
        "output_model": str(out),
        "algorithm": "ort quantize_dynamic QOperator (DynamicQuantizeLinear + MatMulInteger)",
        "weight_type": "QUInt8",
        "per_channel": True,
        "activation": "dynamic uint8",
        "nodes_excluded": excluded,
        "elapsed_s": round(time.time() - t0, 2),
    }


def copy_support_files(model_dir: Path, out_dir: Path, precision: str) -> None:
    for name in ("embed_tokens.onnx", f"embed_tokens.onnx.data", "vision.onnx", "vision.onnx.data"):
        src = model_dir / precision / name
        if src.exists():
            dst = out_dir / name
            if not dst.exists():
                # Prefer hard links; if unsupported (e.g. cross-volume), copy.
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)


import os


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["int4-decoder", "int8-dynamic"], required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--asymmetric", action="store_true")
    ap.add_argument("--source-precision", choices=["fp16", "fp32"], default="fp16")
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    if args.mode == "int4-decoder":
        rec = run_int4(model_dir, out_dir, args.bits, args.block_size, not args.asymmetric)
    else:
        rec = run_int8_dynamic(model_dir, out_dir, args.source_precision)
    copy_support_files(model_dir, out_dir, args.source_precision)
    rec["model_dir"] = str(model_dir)
    rec["out_dir"] = str(out_dir)
    rec["support_reused_from"] = args.source_precision
    (out_dir / "quantization_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
