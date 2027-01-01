#!/usr/bin/env python3
"""Build a temporary, non-published Phase 46 evaluation model dir for the
WeVisOne-VL-2B static QDQ weight-only INT8 decoder candidate.

The frozen 2B artifact/manifest (SHA 671924b9...) is never modified.  This
script writes a separate evaluation directory outside the repository with
copied small support files, Windows directory junctions (or symlinks elsewhere)
to the published FP16/FP32 directories, hard-linked/copied candidate decoder
files, and a manifest variant int8-qdq marked verified for evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

SOURCE_MANIFEST_SHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
SOURCE_MANIFEST_BYTES = 19618
VARIANT = "int8-qdq"
MODE = "int8-qdq-weight-only"
SUPPORT_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "config.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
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


def make_dir_link(src: Path, dst: Path) -> None:
    if os.name == "nt":
        r = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(dst), str(src.resolve())],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise SystemExit(f"mklink /J failed for {dst}: {r.stdout} {r.stderr}")
    else:
        os.symlink(src.resolve(), dst, target_is_directory=True)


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
    if manifest_sha != SOURCE_MANIFEST_SHA256 or len(manifest_raw) != SOURCE_MANIFEST_BYTES:
        raise SystemExit(
            f"source manifest sha256={manifest_sha} bytes={len(manifest_raw)} "
            f"want frozen 2B manifest {SOURCE_MANIFEST_SHA256} / {SOURCE_MANIFEST_BYTES}"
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
    src_info = qrec.get("source_decoder_info", {})
    src_manifest_files = manifest["vlm"]["files"]
    src_dec = src_manifest_files.get("fp16/decoder.onnx")
    src_dec_data = src_manifest_files.get("fp16/decoder.onnx.data")
    if not src_dec or not src_dec_data:
        raise SystemExit("source manifest missing fp16 decoder entries")
    if (
        src_info.get("sha256") != src_dec["sha256"]
        or src_info.get("bytes") != src_dec["bytes"]
        or src_info.get("data_sha256") != src_dec_data["sha256"]
        or src_info.get("data_bytes") != src_dec_data["bytes"]
    ):
        raise SystemExit("quantization_record source decoder identity disagrees with manifest")

    files: dict[str, dict] = {}
    for rel in SUPPORT_FILES:
        src = model_dir / rel
        if not src.is_file():
            raise SystemExit(f"missing source support file {src}")
        dst = out_dir / rel
        link_or_copy(src, dst)
        files[rel] = {"sha256": sha256_file(dst), "bytes": dst.stat().st_size}

    for name, target in (("fp16", model_dir / "fp16"), ("fp32", model_dir / "fp32")):
        if not target.is_dir():
            raise SystemExit(f"missing source directory {target}")
        dst = out_dir / name
        if dst.exists() or dst.is_symlink():
            raise SystemExit(f"evaluation link target already exists: {dst}")
        make_dir_link(target, dst)

    for name in ("decoder.onnx", "decoder.onnx.data"):
        src = quant_dir / name
        rel = f"{VARIANT}/{name}"
        dst = out_dir / rel
        link_or_copy(src, dst)
        files[rel] = {"sha256": sha256_file(dst), "bytes": dst.stat().st_size}

    for rel in (
        "fp16/vision.onnx",
        "fp16/vision.onnx.data",
        "fp16/embed_tokens.onnx",
        "fp16/embed_tokens.onnx.data",
        "fp32/mask_decoder.onnx",
        "fp32/mask_decoder.onnx.data",
    ):
        src_rel = rel
        src = model_dir / src_rel
        if not src.is_file():
            raise SystemExit(f"missing source support file {src}")
        got = {"sha256": sha256_file(out_dir / rel), "bytes": (out_dir / rel).stat().st_size}
        want = src_manifest_files.get(src_rel)
        if not want or got["sha256"] != want["sha256"] or got["bytes"] != want["bytes"]:
            raise SystemExit(f"source support identity mismatch for {src_rel}")
        files[rel] = got

    vlm = manifest["vlm"]
    if vlm["quantization"].get("active_variant") != "fp32":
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
        "validation_report": "phase45_candidate_eval_only_not_published",
    }
    vp = vlm["capabilities"]["verified_precisions"]
    if VARIANT not in vp:
        vp.append(VARIANT)
    vlm["files"] = files
    vlm["runtime_compat"]["ep_notes"] += (
        f" Phase 45 temporary evaluation candidate {VARIANT} (2B decoder-only static QDQ "
        f"weight-only INT8: {qrec.get('mode', 'unknown')}); vision/embed reused FP16. Not published."
    )

    manifest_path_out = out_dir / "manifest.json"
    raw = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest_path_out.write_bytes(raw)
    candidate_manifest_sha = sha256_file(manifest_path_out)

    record = {
        "schema": "m45-wevisone-2b-qdq-eval-model-record-v1",
        "published": False,
        "note": "Temporary Phase 46 evaluation directory; never copy into the published model artifact.",
        "source_model_dir": str(model_dir),
        "source_manifest_sha256": manifest_sha,
        "source_manifest_bytes": len(manifest_raw),
        "candidate_variant": VARIANT,
        "support_precision": "fp16",
        "candidate_manifest_path": str(manifest_path_out),
        "candidate_manifest_sha256": candidate_manifest_sha,
        "candidate_manifest_bytes": len(raw),
        "quantization_record_path": str(quant_dir / "quantization_record.json"),
        "quantization_record": qrec,
        "source_decoder_info": src_info,
        "candidate_decoder_info": out_info,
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
