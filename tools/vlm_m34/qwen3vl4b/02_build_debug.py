#!/usr/bin/env python3
"""Build Qwen3-VL-4B diagnostic ONNX graphs by hardlinking delivery blobs.

Additive Phase 34 tool: mirrors the M4 debug-graph approach without touching
the frozen 2B artifact.  Debug graphs replay the deterministic external weight
layout from export_record_<precision>.json and keep the delivery .onnx.data
blobs as the single source of truth.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import spec  # noqa: E402

sys.path.insert(0, str(spec.M1_TOOLS))
import _common as C  # noqa: E402
import _onnx_builders as OB  # noqa: E402
import _onnx_graph as OG  # noqa: E402
import build_decoder_4b as BD4  # noqa: E402

spec.configure_m1_builders(C, OB, OG)


def log(msg: str) -> None:
    print(f"[m34-debug] {msg}", flush=True)


def hardlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    ap.add_argument("--artifact-root", type=Path, default=spec.ARTIFACT_ROOT)
    args = ap.parse_args()
    artifact_root = args.artifact_root.resolve()
    rec_path = artifact_root / f"export_record_{args.precision}.json"
    if not rec_path.is_file():
        raise SystemExit(f"missing export record: {rec_path}")
    with open(rec_path, encoding="utf-8") as f:
        rec = json.load(f)
    dtype = "float16" if args.precision == "fp16" else "float32"
    out_dir = artifact_root / args.precision
    debug_dir = artifact_root / f"debug_{args.precision}"
    debug_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, blob in (
        ("vision", "vision.onnx.data"),
        ("decoder", "decoder.onnx.data"),
    ):
        src = out_dir / blob
        if not src.is_file():
            raise SystemExit(f"missing delivery blob: {src}")
        hardlink(src, debug_dir / blob)
        meta = rec["graphs"][name]
        expected = f"{args.precision}/{name}.onnx"
        if meta["path"] != expected:
            raise RuntimeError(
                f"unexpected export record path for {name}: {meta['path']} (want {expected})"
            )
    results: dict[str, Any] = {}
    for name, builder, add_weights in (
        ("vision", OB.build_vision, OB.add_vision_weights),
        ("decoder", BD4.build_decoder, OB.add_decoder_weights),
    ):
        t1 = time.time()
        ws = OG.ExistingGraphWeightStore(
            out_dir / f"{name}.onnx", rec["graphs"][name], dtype=dtype
        )
        add_weights(ws, None)
        g = builder(ws, debug=True, dtype=dtype)
        model = g.build_proto()
        ws.finish()
        path = debug_dir / f"{name}_debug.onnx"
        OG.save_model(path, model, check=False)
        results[name] = {
            "path": str(path.relative_to(artifact_root)).replace(os.sep, "/"),
            "bytes": path.stat().st_size,
            "sha256": spec.sha256_file(path),
            "ops": OG.graph_operator_counts(model),
            "build_seconds": round(time.time() - t1, 2),
            "blob_hardlink": f"{args.precision}/{name}.onnx.data",
        }
        log(
            f"{name}_debug: {path.stat().st_size}B ops={len(results[name]['ops'])} "
            f"in {time.time() - t1:.1f}s"
        )
        gc.collect()
    record = {
        "schema": "m34-qwen3vl-4b-debug-graphs-v1",
        "precision": args.precision,
        "dtype": dtype,
        "graph_contract_version": spec.GRAPH_CONTRACT_VERSION,
        "exporter_version": spec.EXPORTER_VERSION,
        "source_export_record": rec_path.name,
        "source_export_record_sha256": spec.sha256_file(rec_path),
        "debug_dir": debug_dir.name,
        "blob_hardlinks": True,
        "graphs": results,
        "notes": [
            "The legacy debug output name layer27_out is retained by the frozen graph contract; "
            "for the 36-layer 4B decoder it is the final layer (layer 35) pre-norm output.",
        ],
        "created_at": spec.utc_now(),
        "build_seconds": round(time.time() - t0, 2),
    }
    out_rec = artifact_root / f"debug_record_{args.precision}.json"
    spec.dump_json(out_rec, record)
    log(f"wrote {out_rec} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
