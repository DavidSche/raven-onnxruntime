#!/usr/bin/env python3
"""Build a temporary, non-published Phase 40 evaluation model dir for the
Qwen3-VL-4B static QDQ weight-only INT8 decoder candidate.

The Phase 35 4B artifact/manifest (SHA 5d71b019...) is never modified.  This
script writes a separate evaluation directory with copied/hard-linked support
files and FP16 vision/embed graphs plus the candidate QDQ decoder, and marks
the temporary manifest variant int8-qdq as verified for evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

SOURCE_MANIFEST_SHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
VARIANT = "int8-qdq"
MODE = "int8-qdq-weight-only"
SUPPORT = [
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "config.json",
]
SUPPORT_PRECISION = [
    "fp16/vision.onnx",
    "fp16/vision.onnx.data",
    "fp16/embed_tokens.onnx",
    "fp16/embed_tokens.onnx.data",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--quant-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    quant_dir = Path(args.quant_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = model_dir / "manifest.json"
    manifest_raw = manifest_path.read_bytes()
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != SOURCE_MANIFEST_SHA256:
        raise SystemExit(
            f"source manifest sha256={manifest_sha} want Phase 35 manifest {SOURCE_MANIFEST_SHA256}"
        )
    manifest = json.loads(manifest_raw.decode("utf-8"))
    qrec = json.loads((quant_dir / "quantization_record.json").read_text(encoding="utf-8"))
    if qrec.get("mode") != MODE:
        raise SystemExit(f"quantization_record mode={qrec.get('mode')!r} want {MODE!r}")
    q_dec = quant_dir / "decoder.onnx"
    q_data = Path(q_dec.as_posix() + ".data")
    if not q_dec.is_file() or not q_data.is_file():
        raise SystemExit(f"quantized decoder outputs missing in {quant_dir}")
    out_info = qrec.get("output_model_info", {})
    if out_info.get("sha256") != sha256_file(q_dec) or out_info.get("data_sha256") != sha256_file(q_data):
        raise SystemExit("quantization_record.json output hashes do not match quantized files")

    files: dict[str, dict] = {}
    for rel in SUPPORT + SUPPORT_PRECISION:
        src = model_dir / rel
        if not src.is_file():
            raise SystemExit(f"missing source support file {src}")
        dst = out_dir / rel
        link_or_copy(src, dst)
        files[rel] = {"sha256": sha256_file(dst), "bytes": dst.stat().st_size}
    for name in ("decoder.onnx", "decoder.onnx.data"):
        src = quant_dir / name
        rel = f"{VARIANT}/{name}"
        dst = out_dir / rel
        link_or_copy(src, dst)
        files[rel] = {"sha256": sha256_file(dst), "bytes": dst.stat().st_size}

    vlm = manifest["vlm"]
    if vlm["quantization"].get("active_variant") != "fp16":
        raise SystemExit("unexpected active_variant in source manifest")
    vlm["graphs"]["variants"][VARIANT] = {
        "vision": "fp16/vision.onnx",
        "embed": "fp16/embed_tokens.onnx",
        "decoder": f"{VARIANT}/decoder.onnx",
    }
    vlm["quantization"]["variants"][VARIANT] = {
        "profile": VARIANT,
        "weight_dtype": "int8",
        "activation_dtype": "float16",
        "quantized": True,
        "verified": True,
        "verified_execution_providers": ["cpu", "cuda"],
        "validation_report": "phase40_candidate_eval_only_not_published",
    }
    vp = vlm["capabilities"]["verified_precisions"]
    if VARIANT not in vp:
        vp.append(VARIANT)
    vlm["files"] = files
    vlm["runtime_compat"]["ep_notes"] += (
        f" Phase 40 temporary evaluation candidate {VARIANT} (decoder-only static QDQ "
        f"weight-only INT8: {qrec.get('mode', 'unknown')}); vision/embed reused FP16. Not published."
    )

    manifest_path_out = out_dir / "manifest.json"
    raw = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest_path_out.write_bytes(raw)
    candidate_manifest_sha = sha256_file(manifest_path_out)

    record = {
        "schema": "m40-qwen3vl-4b-qdq-eval-model-record-v1",
        "published": False,
        "note": "Temporary Phase 40 evaluation directory; never copy into the published model artifact.",
        "source_model_dir": str(model_dir),
        "source_manifest_sha256": manifest_sha,
        "source_manifest_bytes": len(manifest_raw),
        "candidate_variant": VARIANT,
        "candidate_manifest_path": str(manifest_path_out),
        "candidate_manifest_sha256": candidate_manifest_sha,
        "candidate_manifest_bytes": len(raw),
        "quantization_record_path": str(quant_dir / "quantization_record.json"),
        "quantization_record": qrec,
        "files": files,
        "files_sorted": sorted(files),
    }
    rec_path = out_dir / "eval_model_record.json"
    rec_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "variant": VARIANT,
                "candidate_manifest_sha256": candidate_manifest_sha,
                "candidate_manifest_bytes": len(raw),
                "files": sorted(files),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
