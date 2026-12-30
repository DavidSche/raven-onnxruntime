"""M1: export WeVisOne-VL-2B FP32 ONNX subgraphs (vision / embed_tokens / decoder).

Outputs:
  <ARTIFACT_ROOT>/fp32/vision.onnx       (+ vision.onnx.data)
  <ARTIFACT_ROOT>/fp32/embed_tokens.onnx (+ embed_tokens.onnx.data)
  <ARTIFACT_ROOT>/fp32/decoder.onnx      (+ decoder.onnx.data)
  <WORK_ROOT>/debug_graphs/{vision_debug,decoder_debug}.onnx (+ hardlinks to same blobs)

The debug graphs live outside the artifact directory, are never shipped, and
reuse the exact same weight blobs and node builders as the delivery graphs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C
from _common import (
    ARTIFACT_ROOT,
    DEBUG_DIR,
    DEBUG_FP16_DIR,
    EXPORTER_VERSION,
    FP32_DIR,
    GRAPH_CONTRACT,
    GRAPH_CONTRACT_VERSION,
    OUTPUT_DIR,
    SOURCE_DIR,
    SOURCE_FILES,
    SafeTensorsReader,
    ensure_dirs,
    dump_json,
    env_versions,
    git_head,
    sha256_file,
)
from _onnx_builders import (
    add_decoder_weights,
    add_embed_weights,
    add_vision_weights,
    build_decoder,
    build_embed_tokens,
    build_vision,
)
from _onnx_graph import ExistingGraphWeightStore, WeightStore, graph_operator_counts, save_model

ST = None


def log(msg: str) -> None:
    print(f"[export] {msg}", flush=True)


def verify_source_hashes() -> dict:
    result = {}
    for name, expected in SOURCE_FILES.items():
        p = SOURCE_DIR / name
        if not p.exists():
            raise FileNotFoundError(f"missing source file: {p}")
        h = sha256_file(p)
        if expected is not None and h != expected:
            raise RuntimeError(f"source hash mismatch for {name}: got {h}, expected {expected}")
        result[name] = {"path": str(p.relative_to(SOURCE_DIR.parent.parent)) if False else name,
                        "sha256": h, "bytes": p.stat().st_size}
        log(f"source {name}: {h} ({p.stat().st_size} bytes)")
    return result


def disk_report(tag: str) -> None:
    base = ARTIFACT_ROOT if ARTIFACT_ROOT.exists() else FP32_DIR
    u = shutil.disk_usage(base)
    log(f"disk[{tag}] free={u.free / 2**30:.2f} GiB used={u.used / 2**30:.2f} GiB")


def drop_debug_blob(dst: Path) -> None:
    """Remove a prior debug hardlink so delivery blob link count is 1 for checker."""
    if dst.exists():
        dst.unlink()


def hardlink_debug_blob(src: Path, dst: Path) -> None:
    """Give a debug graph a same-directory hardlink to its delivery weight blob.

    ORT hard-validates that external data stays inside the model directory; a
    hardlink avoids duplicating multi-GB blobs and is accepted by ORT (though
    rejected by onnx.checker, so debug graphs are execution-validated).
    """
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        log(f"debug blob hardlink {dst} -> {src}")
    except OSError as e:
        raise RuntimeError(f"cannot hardlink debug blob {src} -> {dst}: {e}") from e


def main() -> int:
    global ST
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=("fp32", "fp16"), default=os.environ.get("RAVEN_VLM_EXPORT_PRECISION", "fp32"))
    ap.add_argument(
        "--reuse-weights",
        action="store_true",
        help="Rebuild ONNX graph protos against existing external-data blobs and "
             "prior export-record offsets (weights are unchanged; avoids rewriting multi-GB blobs).",
    )
    ap.add_argument(
        "--only-graph",
        choices=("vision", "embed_tokens", "decoder", "all"),
        default="all",
        help="With --reuse-weights, rebuild only one graph and keep prior records/hashes for the others.",
    )
    ap.add_argument(
        "--reuse-graph",
        action="store_true",
        help="Rebuild graph protos from existing delivery ONNX initializers (no source safetensors needed). Implies --reuse-weights.",
    )
    args = ap.parse_args()
    if args.reuse_graph:
        args.reuse_weights = True
    precision = args.precision
    dtype = "float32" if precision == "fp32" else "float16"
    out_dir = ARTIFACT_ROOT / precision
    t0 = time.time()
    ensure_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = DEBUG_DIR if precision == "fp32" else DEBUG_FP16_DIR
    emit_debug = True
    if emit_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)
    disk_report("start")

    prior_record = None
    if args.reuse_weights:
        prior_name = "export_record.json" if precision == "fp32" else f"export_record_{precision}.json"
        prior_path = OUTPUT_DIR / prior_name
        if not prior_path.is_file():
            raise FileNotFoundError(f"--reuse-weights requires prior export record: {prior_path}")
        prior_record = C.load_json(prior_path)
    if args.reuse_graph:
        if prior_record is None:
            raise RuntimeError("--reuse-graph requires a prior export record")
        sources = prior_record.get("sources")
        if not sources:
            raise RuntimeError("--reuse-graph: prior export record has no sources metadata")
        st = None
    else:
        sources = verify_source_hashes()
        sf = SOURCE_DIR / "model.safetensors"
        st = SafeTensorsReader(sf)
    ST = st
    export_record = {
        "exporter_version": EXPORTER_VERSION,
        "precision": precision,
        "activation_dtype": dtype,
        "git_head": git_head(),
        "graph_contract_version": GRAPH_CONTRACT_VERSION,
        "source_revision": "tencent/WeVisOne-VL-2B@fcf8c8ca7fa481b514005ef591c8b72bed39618a",
        "sources": sources,
        "env": env_versions(),
        "started_at_unix": int(time.time()),
        "graphs": {},
    }
    if prior_record is not None and args.only_graph != "all":
        # Keep untouched graph records and old contract snapshot references.
        export_record["graphs"] = {
            k: v for k, v in prior_record.get("graphs", {}).items() if k != args.only_graph
        }

    def reuse_meta_for(name: str) -> dict | None:
        if not args.reuse_weights:
            return None
        if args.only_graph != "all" and args.only_graph != name:
            return "skip"
        if prior_record is None:
            raise RuntimeError("--reuse-weights without prior record")
        rec = prior_record.get("graphs", {}).get(name)
        if rec is None:
            raise RuntimeError(f"--reuse-weights: prior record missing graph {name!r}")
        return rec

    # ---------------- vision ----------------
    log("writing vision weights ...")
    t = time.time()
    st_start = time.time()
    v_meta = reuse_meta_for("vision")
    if v_meta == "skip":
        log("vision skipped (--only-graph)")
        vw = None
    elif args.reuse_graph:
        vw = ExistingGraphWeightStore(out_dir / "vision.onnx", v_meta, dtype=dtype)
    else:
        vw = WeightStore(out_dir, "vision.onnx.data", st, dtype=dtype, reuse_meta=v_meta)
    if vw is not None:
      try:
        add_vision_weights(vw, st)
        vg = build_vision(vw, debug=False, dtype=dtype)
        vision_model = vg.build_proto()
        log(f"vision delivery graph built ({time.time() - t:.1f}s weights/graph)")
        vision_debug_model = None
        if emit_debug:
            # debug graph reuses the exact same weight tensors and blob basename
            vdg = build_vision(vw, debug=True, dtype=dtype)
            vision_debug_model = vdg.build_proto()
        vw.finish()
        if emit_debug:
            drop_debug_blob(debug_dir / "vision.onnx.data")
        save_model(out_dir / "vision.onnx", vision_model)
        if emit_debug:
            hardlink_debug_blob(out_dir / "vision.onnx.data", debug_dir / "vision.onnx.data")
            save_model(debug_dir / "vision_debug.onnx", vision_debug_model, check=False)
        log(f"vision models saved/checked ({time.time() - t:.1f}s)")
        rec = {
            "path": f"{precision}/vision.onnx",
            "sha256": sha256_file(out_dir / "vision.onnx"),
            "bytes": (out_dir / "vision.onnx").stat().st_size,
            "blob": f"{precision}/vision.onnx.data",
            "blob_sha256": sha256_file(out_dir / "vision.onnx.data"),
            "blob_bytes": (out_dir / "vision.onnx.data").stat().st_size,
            "ops": graph_operator_counts(vision_model),
            "external_tensors": vw.external_meta,
            "inline_tensors": vw.inline_meta,
            "build_seconds": round(time.time() - t, 2),
        }
        if emit_debug:
            rec["debug"] = {
                "path": str((debug_dir / "vision_debug.onnx").relative_to(debug_dir.parent)),
                "sha256": sha256_file(debug_dir / "vision_debug.onnx"),
                "ops": graph_operator_counts(vision_debug_model),
            }
        export_record["graphs"]["vision"] = rec
        log(f"vision done in {time.time() - t:.1f}s; ops={graph_operator_counts(vision_model)}")
      except Exception:
        vw.abort()
        raise
    disk_report("after vision")

    # ---------------- embed_tokens ----------------
    log("writing embed_tokens weights ...")
    t = time.time()
    e_meta = reuse_meta_for("embed_tokens")
    if e_meta == "skip":
        log("embed_tokens skipped (--only-graph)")
        ew = None
    elif args.reuse_graph:
        ew = ExistingGraphWeightStore(out_dir / "embed_tokens.onnx", e_meta, dtype=dtype)
    else:
        ew = WeightStore(out_dir, "embed_tokens.onnx.data", st, dtype=dtype, reuse_meta=e_meta)
    if ew is not None:
      try:
        add_embed_weights(ew, st)
        eg = build_embed_tokens(ew, dtype=dtype)
        embed_model = eg.build_proto()
        ew.finish()
        save_model(out_dir / "embed_tokens.onnx", embed_model)
        export_record["graphs"]["embed_tokens"] = {
            "path": f"{precision}/embed_tokens.onnx",
            "sha256": sha256_file(out_dir / "embed_tokens.onnx"),
            "bytes": (out_dir / "embed_tokens.onnx").stat().st_size,
            "blob": f"{precision}/embed_tokens.onnx.data",
            "blob_sha256": sha256_file(out_dir / "embed_tokens.onnx.data"),
            "blob_bytes": (out_dir / "embed_tokens.onnx.data").stat().st_size,
            "ops": graph_operator_counts(embed_model),
            "external_tensors": ew.external_meta,
            "inline_tensors": ew.inline_meta,
            "build_seconds": round(time.time() - t, 2),
        }
        log(f"embed_tokens done in {time.time() - t:.1f}s; ops={graph_operator_counts(embed_model)}")
      except Exception:
        ew.abort()
        raise
    disk_report("after embed")

    # ---------------- decoder ----------------
    log("writing decoder weights ...")
    t = time.time()
    d_meta = reuse_meta_for("decoder")
    if d_meta == "skip":
        log("decoder skipped (--only-graph)")
        dw = None
    elif args.reuse_graph:
        dw = ExistingGraphWeightStore(out_dir / "decoder.onnx", d_meta, dtype=dtype)
    else:
        dw = WeightStore(out_dir, "decoder.onnx.data", st, dtype=dtype, reuse_meta=d_meta)
    if dw is not None:
      try:
        add_decoder_weights(dw, st)
        dg = build_decoder(dw, debug=False, dtype=dtype)
        decoder_model = dg.build_proto()
        log(f"decoder delivery graph built ({time.time() - t:.1f}s weights/graph)")
        decoder_debug_model = None
        if emit_debug:
            ddg = build_decoder(dw, debug=True, dtype=dtype)
            decoder_debug_model = ddg.build_proto()
        dw.finish()
        if emit_debug:
            drop_debug_blob(debug_dir / "decoder.onnx.data")
        save_model(out_dir / "decoder.onnx", decoder_model)
        if emit_debug:
            hardlink_debug_blob(out_dir / "decoder.onnx.data", debug_dir / "decoder.onnx.data")
            save_model(debug_dir / "decoder_debug.onnx", decoder_debug_model, check=False)
        log(f"decoder models saved/checked ({time.time() - t:.1f}s)")
        rec = {
            "path": f"{precision}/decoder.onnx",
            "sha256": sha256_file(out_dir / "decoder.onnx"),
            "bytes": (out_dir / "decoder.onnx").stat().st_size,
            "blob": f"{precision}/decoder.onnx.data",
            "blob_sha256": sha256_file(out_dir / "decoder.onnx.data"),
            "blob_bytes": (out_dir / "decoder.onnx.data").stat().st_size,
            "ops": graph_operator_counts(decoder_model),
            "external_tensors": dw.external_meta,
            "inline_tensors": dw.inline_meta,
            "build_seconds": round(time.time() - t, 2),
        }
        if emit_debug:
            rec["debug"] = {
                "path": str((debug_dir / "decoder_debug.onnx").relative_to(debug_dir.parent)),
                "sha256": sha256_file(debug_dir / "decoder_debug.onnx"),
                "ops": graph_operator_counts(decoder_debug_model),
            }
        export_record["graphs"]["decoder"] = rec
        log(f"decoder done in {time.time() - t:.1f}s; ops={graph_operator_counts(decoder_model)}")
      except Exception:
        dw.abort()
        raise
    disk_report("after decoder")

    if prior_record is not None and args.reuse_weights and args.only_graph != "all":
        # Preserve untouched graph records, but the contract snapshot must be current.
        for k, v in prior_record.get("graphs", {}).items():
            if k != args.only_graph:
                export_record["graphs"].setdefault(k, v)
    export_record["graph_contract"] = GRAPH_CONTRACT
    export_record["finished_at_unix"] = int(time.time())
    export_record["total_seconds"] = round(time.time() - t0, 2)
    rec_name = "export_record.json" if precision == "fp32" else f"export_record_{precision}.json"
    dump_json(OUTPUT_DIR / rec_name, export_record)
    log(f"export complete in {time.time() - t0:.1f}s; record={OUTPUT_DIR / rec_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
