#!/usr/bin/env python3
"""Run the shared M4 FP16 dynamic-quant cast patch and refresh provenance.

The existing tools/vlm_m4/04_patch_int8_fp16.py rewrites decoder.onnx(.data)
in place but historically leaves quantization_record.json's output_model_info
pointing at the pre-patch hashes. This wrapper runs that unmodified tool and
then records both pre-patch and final post-patch hashes in the Phase 36
temporary quantization record so build_eval_dir can verify the exact artifact
that is actually evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def artifact_info(path: Path) -> dict[str, object]:
    info: dict[str, object] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    data = path.with_name(path.name + ".data")
    if data.is_file():
        h = hashlib.sha256()
        with data.open("rb") as f:
            for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
                h.update(chunk)
        info["data_file"] = str(data)
        info["data_bytes"] = data.stat().st_size
        info["data_sha256"] = h.hexdigest()
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-dir", required=True)
    args = ap.parse_args()
    qd = Path(args.quant_dir)
    model_path = qd / "decoder.onnx"
    rec_path = qd / "quantization_record.json"
    if not model_path.is_file() or not rec_path.is_file():
        raise SystemExit(f"missing decoder.onnx or quantization_record.json under {qd}")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if rec.get("mode") != "int8-dynamic":
        raise SystemExit(f"unexpected mode {rec.get('mode')!r}; only int8-dynamic is patched")
    pre_patch = artifact_info(model_path)
    if rec.get("output_model_info", {}).get("sha256") != pre_patch["sha256"]:
        raise SystemExit("quantization record output_model_info does not match pre-patch decoder.onnx")
    patch_script = ROOT / "tools" / "vlm_m4" / "04_patch_int8_fp16.py"
    proc = subprocess.run(
        [sys.executable, str(patch_script), "--quant-dir", str(qd)],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    post_patch = artifact_info(model_path)
    rec["fp16_dynamic_quant_cast_patch"] = json.loads(proc.stdout)
    rec["pre_patch_output_model_info"] = pre_patch
    rec["output_model_info"] = post_patch
    rec["finalize_script"] = "tools/vlm_m36/qwen3vl4bquant/finalize_int8.py"
    rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"patch": rec["fp16_dynamic_quant_cast_patch"], "output_model_info": post_patch}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
