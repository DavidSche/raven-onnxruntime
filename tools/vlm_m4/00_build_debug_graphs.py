#!/usr/bin/env python3
"""M4: build FP16 diagnostic graphs without duplicating multi-GB weight blobs.

The delivery FP16 blobs stay the single source of truth; debug graphs live in
WORK_ROOT/debug_graphs_fp16 and hardlink the delivery blobs. WeightStore reuse
mode replays the deterministic external-tensor layout recorded in
export_record_fp16.json and verifies shape/dtype/length before writing graphs.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlm_m1"))

import _common as C
from _common import OUTPUT_DIR, dump_json
from _onnx_builders import (
    add_decoder_weights,
    add_vision_weights,
    build_decoder,
    build_vision,
)
from _onnx_graph import ExistingGraphWeightStore, save_model

DEBUG_FP16 = Path(os.environ.get("RAVEN_VLM_M4_DEBUG_FP16", str(C.WORK_ROOT / "debug_graphs_fp16")))
PRECISION = os.environ.get("RAVEN_VLM_DEBUG_PRECISION", "fp16")
if PRECISION not in ("fp32", "fp16"):
    raise SystemExit(f"unsupported RAVEN_VLM_DEBUG_PRECISION: {PRECISION}")


def hardlink(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def main() -> int:
    t0 = time.time()
    rec_name = "export_record.json" if PRECISION == "fp32" else "export_record_fp16.json"
    rec = C.load_json(OUTPUT_DIR / rec_name)
    debug_dir = C.DEBUG_DIR if PRECISION == "fp32" else DEBUG_FP16
    out_dir = C.precision_dir(PRECISION)
    dtype = "float32" if PRECISION == "fp32" else "float16"
    debug_dir.mkdir(parents=True, exist_ok=True)
    for name, blob in (("vision", "vision.onnx.data"), ("decoder", "decoder.onnx.data")):
        hardlink(out_dir / blob, debug_dir / blob)
        meta = rec["graphs"][name]
        expected = f"{PRECISION}/{name}.onnx"
        if meta["path"] != expected:
            raise RuntimeError(f"unexpected export record path for {name}: {meta['path']} (want {expected})")
    # vision debug
    tv = time.time()
    vw = ExistingGraphWeightStore(out_dir / "vision.onnx", rec["graphs"]["vision"], dtype=dtype)
    add_vision_weights(vw, None)
    vdg = build_vision(vw, debug=True, dtype=dtype)
    vmodel = vdg.build_proto()
    vw.finish()
    save_model(debug_dir / "vision_debug.onnx", vmodel, check=False)
    # decoder debug
    td = time.time()
    dw = ExistingGraphWeightStore(out_dir / "decoder.onnx", rec["graphs"]["decoder"], dtype=dtype)
    add_decoder_weights(dw, None)
    ddg = build_decoder(dw, debug=True, dtype=dtype)
    dmodel = ddg.build_proto()
    dw.finish()
    save_model(debug_dir / "decoder_debug.onnx", dmodel, check=False)
    meta = {
        "precision": PRECISION,
        "debug_dir": str(debug_dir),
        "vision_debug": {
            "path": str(debug_dir / "vision_debug.onnx"),
            "sha256": C.sha256_file(debug_dir / "vision_debug.onnx"),
            "bytes": (debug_dir / "vision_debug.onnx").stat().st_size,
        },
        "decoder_debug": {
            "path": str(debug_dir / "decoder_debug.onnx"),
            "sha256": C.sha256_file(debug_dir / "decoder_debug.onnx"),
            "bytes": (debug_dir / "decoder_debug.onnx").stat().st_size,
        },
        "blob_hardlinks": True,
        "build_seconds": round(time.time() - t0, 2),
    }
    dump_json(OUTPUT_DIR / ("m4_fp16_debug_graphs.json" if PRECISION == "fp16" else "m4_fp32_debug_graphs.json"), meta)
    print(f"[debug-{PRECISION}] vision {time.time()-tv:.1f}s decoder {time.time()-td:.1f}s total {time.time()-t0:.1f}s -> {debug_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
