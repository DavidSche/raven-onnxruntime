#!/usr/bin/env python3
"""Build a temporary Phase 45 static QDQ weight-only INT8 2B decoder candidate.

The published WeVisOne-VL-2B FP16 decoder artifact is never modified.  For
each MatMul whose second input is a constant 2-D FP16 initializer (except the
lm_head MatMul_02959 / d_lm_head_w), this script replaces the FP16 weight with
a per-output-channel symmetric INT8 quantized weight + FP16 scale and a
DequantizeLinear(axis=1) node.  Activations stay FP16.  This is the same
weight-only static QDQ recipe used for the 4B candidate in Phase 40-44, now
applied to the 2B FP16 decoder to honestly re-evaluate the previously blocked
CUDA-compatible quantization route (M4 rejected dynamic QOperator INT8 and
INT4; Phase 26 recorded that 2B CUDA quantization re-evaluation was blocked
by the missing source safetensors).

Output is an evaluation-only temporary directory outside the repository.  The
script writes quantization_record.json with complete provenance hashes and the
per-weight conversion list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

SOURCE_MANIFEST_SHA256 = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
SOURCE_MANIFEST_BYTES = 19618
SOURCE_DECODER_SHA256 = "bfae902a1697816119d5b47e5d264bf8f9dc9be14399159687bfe08e7561fa26"
SOURCE_DECODER_BYTES = 540302
SOURCE_DECODER_DATA_SHA256 = "8f72a72ade75fee898d4c99305aff1aebcfe886277ca72befc709ce2f1935282"
SOURCE_DECODER_DATA_BYTES = 3443949568
MODE = "int8-qdq-weight-only"
ALGORITHM = (
    "static QDQ weight-only per-output-channel symmetric int8 "
    "(MatMul weights DequantizeLinear->fp16, activations fp16)"
)
EXCLUDED_NODES = ["MatMul_02959"]
EXPECTED_CONVERTED = 196


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_info(path: Path) -> dict:
    info = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    data = Path(path.as_posix() + ".data")
    if data.is_file():
        info["data_bytes"] = data.stat().st_size
        info["data_sha256"] = sha256_file(data)
    return info


def load_with_external_data(path: Path) -> onnx.ModelProto:
    model = onnx.load(str(path), load_external_data=False)
    base = path.parent
    handles = {}

    def load_tensor(t: onnx.TensorProto) -> None:
        if t.data_location != onnx.TensorProto.EXTERNAL:
            return
        info = {x.key: x.value for x in t.external_data}
        loc = info["location"]
        fh = handles.get(loc)
        if fh is None:
            fh = (base / loc).open("rb")
            handles[loc] = fh
        fh.seek(int(info.get("offset", "0")))
        t.raw_data = fh.read(int(info["length"])) if "length" in info else fh.read()
        del t.external_data[:]
        t.data_location = TensorProto.DEFAULT

    for t in model.graph.initializer:
        load_tensor(t)
    for fh in handles.values():
        fh.close()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="published WeVisOne-VL-2B artifact dir")
    ap.add_argument("--out-dir", required=True, help="temporary QDQ candidate output dir")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    src = model_dir / "fp16" / "decoder.onnx"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = model_dir / "manifest.json"
    manifest_sha = sha256_file(manifest)
    if manifest_sha != SOURCE_MANIFEST_SHA256 or manifest.stat().st_size != SOURCE_MANIFEST_BYTES:
        raise SystemExit(
            f"source manifest sha256={manifest_sha} bytes={manifest.stat().st_size} "
            f"want frozen 2B manifest {SOURCE_MANIFEST_SHA256} / {SOURCE_MANIFEST_BYTES}"
        )
    if not src.is_file():
        raise SystemExit(f"missing source decoder {src}")
    src_info = file_info(src)
    if src_info["sha256"] != SOURCE_DECODER_SHA256 or src_info["bytes"] != SOURCE_DECODER_BYTES:
        raise SystemExit("source FP16 decoder graph identity mismatch")
    if (
        src_info.get("data_sha256") != SOURCE_DECODER_DATA_SHA256
        or src_info.get("data_bytes") != SOURCE_DECODER_DATA_BYTES
    ):
        raise SystemExit("source FP16 decoder data identity mismatch")

    t0 = time.time()
    m = load_with_external_data(src)
    print("loaded", round(time.time() - t0, 2), "init", len(m.graph.initializer), flush=True)
    inits = {i.name: i for i in m.graph.initializer}
    excluded = sorted(
        {
            n.name
            for n in m.graph.node
            if n.op_type in ("MatMul", "Gemm")
            and (
                any(o == "logits" for o in n.output)
                or any("lm_head" in x.lower() for x in n.input)
            )
        }
    )
    if excluded != EXCLUDED_NODES:
        raise SystemExit(f"excluded nodes {excluded} want {EXCLUDED_NODES}")

    new_nodes = []
    new_inits = []
    converted = []
    skipped = []
    for n in m.graph.node:
        if n.op_type != "MatMul":
            continue
        b = n.input[1]
        ib = inits.get(b)
        if ib is None or b == "":
            continue
        if (
            n.name in excluded
            or len(ib.dims) != 2
            or ib.data_type != TensorProto.FLOAT16
            or any("lm_head" in x.lower() for x in n.input)
        ):
            skipped.append(n.name)
            continue
        dims = list(ib.dims)
        w = np.frombuffer(ib.raw_data, dtype=np.float16).reshape(dims).astype(np.float32)
        maxabs = np.max(np.abs(w), axis=0)
        scale32 = np.where(maxabs > 0, maxabs / 127.0, 1.0).astype(np.float32)
        scale16 = scale32.astype(np.float16).astype(np.float32)
        scale16 = np.where(scale16 > 0, scale16, np.float32(1.0))
        q = np.rint(w / scale16[None, :])
        q = np.clip(q, -127, 127).astype(np.int8)
        qname = b + "_qdq_int8"
        sname = b + "_qdq_scale"
        dqout = b + "_qdq_out"
        qt = helper.make_tensor(qname, TensorProto.INT8, dims, q.tobytes(), raw=True)
        st = helper.make_tensor(
            sname,
            TensorProto.FLOAT16,
            [dims[1]],
            scale16.astype(np.float16).tobytes(),
            raw=True,
        )
        new_inits.extend([qt, st])
        dq = helper.make_node(
            "DequantizeLinear", [qname, sname], [dqout], name=n.name + "_dq", axis=1
        )
        new_nodes.append(dq)
        n.input[1] = dqout
        converted.append({"node": n.name, "weight": b, "dims": dims})

    if len(converted) != EXPECTED_CONVERTED or len(skipped) != 1 or skipped[0] != EXCLUDED_NODES[0]:
        raise SystemExit(
            f"unexpected conversion counts: converted={len(converted)} skipped={skipped}"
        )
    old_names = {c["weight"] for c in converted}
    kept = [i for i in m.graph.initializer if i.name not in old_names]
    m.graph.ClearField("initializer")
    m.graph.initializer.extend(kept + new_inits)
    existing = list(m.graph.node)
    m.graph.ClearField("node")
    m.graph.node.extend(new_nodes + existing)
    print(
        "converted",
        len(converted),
        "new_nodes",
        len(new_nodes),
        "kept_inits",
        len(kept),
        "elapsed",
        round(time.time() - t0, 2),
        flush=True,
    )
    out = out_dir / "decoder.onnx"
    onnx.save_model(
        m,
        str(out),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="decoder.onnx.data",
        size_threshold=1024,
    )
    print(
        "saved",
        out,
        out.stat().st_size,
        (out_dir / "decoder.onnx.data").stat().st_size,
        "elapsed",
        round(time.time() - t0, 2),
        flush=True,
    )
    out_info = file_info(out)
    conversion_record = {
        "schema": "m45-wevisone-2b-qdq-conversion-record-v1",
        "mode": MODE,
        "algorithm": ALGORITHM,
        "parameters": {
            "bits": 8,
            "symmetric": True,
            "per_channel_axis": 1,
            "activation_dtype": "float16",
            "dequant_dtype": "float16",
            "calibration": "none_weight_only",
        },
        "source_manifest_sha256": manifest_sha,
        "source_manifest_bytes": manifest.stat().st_size,
        "source_decoder_path": "fp16/decoder.onnx",
        "source_decoder_info": src_info,
        "output_model": str(out),
        "output_model_info": out_info,
        "excluded": excluded,
        "skipped": skipped,
        "converted_count": len(converted),
        "converted": converted,
    }
    (out_dir / "conversion_record.json").write_text(
        json.dumps(conversion_record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    qrec = {
        "mode": MODE,
        "algorithm": ALGORITHM,
        "bits": 8,
        "symmetric": True,
        "nodes_excluded": excluded,
        "source_decoder": "fp16/decoder.onnx",
        "source_decoder_info": src_info,
        "output_model": str(out),
        "output_model_info": out_info,
    }
    (out_dir / "quantization_record.json").write_text(
        json.dumps(qrec, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
