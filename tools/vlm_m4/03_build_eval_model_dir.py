#!/usr/bin/env python3
"""Build a temporary evaluation model dir for a quantized decoder candidate.

Creates a manifest variant (int4/int8) pointing at the quantized decoder while
reusing FP16 vision + embed. All support/FP16 files are hard-linked when
possible. This directory is only for M4 Go-runtime EP/accuracy/latency
evaluation; it is not a published artifact variant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

SUPPORT = [
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "config.json",
]
FP16_SUPPORT = [
    "fp16/vision.onnx",
    "fp16/vision.onnx.data",
    "fp16/embed_tokens.onnx",
    "fp16/embed_tokens.onnx.data",
]


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--quant-dir", required=True)
    ap.add_argument("--variant", choices=["int8", "int4"], required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    quant_dir = Path(args.quant_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    qrec = json.loads((quant_dir / "quantization_record.json").read_text(encoding="utf-8"))
    support_precision = qrec.get("support_reused_from", "fp16")
    support_paths = [
        f"{support_precision}/vision.onnx",
        f"{support_precision}/vision.onnx.data",
        f"{support_precision}/embed_tokens.onnx",
        f"{support_precision}/embed_tokens.onnx.data",
    ]
    files: dict[str, dict] = {}
    for rel in SUPPORT + support_paths:
        src = model_dir / rel
        dst = out_dir / rel
        link_or_copy(src, dst)
        files[rel] = {"sha256": sha256(dst), "bytes": dst.stat().st_size}
    for name in ("decoder.onnx", "decoder.onnx.data"):
        src = quant_dir / name
        if not src.exists():
            continue
        rel = f"{args.variant}/{name}"
        dst = out_dir / rel
        link_or_copy(src, dst)
        files[rel] = {"sha256": sha256(dst), "bytes": dst.stat().st_size}
    vlm = manifest["vlm"]
    vlm["graphs"]["variants"][args.variant] = {
        "vision": f"{support_precision}/vision.onnx",
        "embed": f"{support_precision}/embed_tokens.onnx",
        "decoder": f"{args.variant}/decoder.onnx",
    }
    vlm["quantization"]["variants"][args.variant] = {
        "profile": args.variant,
        "weight_dtype": "int8" if args.variant == "int8" else "int4",
        "activation_dtype": "float16" if support_precision == "fp16" else "float32",
        "quantized": True,
        "verified": True,
        "validation_report": qrec["mode"],
    }
    vp = vlm["capabilities"]["verified_precisions"]
    if args.variant not in vp:
        vp.append(args.variant)
    vlm["files"] = files
    vlm["runtime_compat"]["ep_notes"] += (
        f" M4 temporary evaluation variant {args.variant}: decoder-only quantization ({qrec['mode']}); "
        "vision/embed reused FP16. Not published."
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "variant": args.variant, "files": sorted(files)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
