#!/usr/bin/env python3
"""Phase 46 blocked/group-wise symmetric INT8 QDQ weight-only prototype.

This script converts the published WeVisOne-VL-2B FP16 decoder graph into a
temporary, non-published blocked QDQ candidate outside the repository.

Recipe (compared with Phase 45 per-output-channel axis=1):
- symmetric INT8 weights, block_size=group_size along input axis 0;
- FP16 scale per (group, output column), FP16 zero point omitted (0);
- DequantizeLinear(opset21, axis=0, block_size=group_size) -> FP16 MatMul;
- activations remain FP16; no calibration (weight-only);
- all 196 MatMul weight initializers except excluded lm_head MatMul_02959.

Optional --keep-last-layers/--keep-first-layers preserve selected decoder
layer weights in FP16 for exploratory keep-up diagnostics; the frozen Phase 46
report uses the default 0/0 (all 196 weights converted).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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
    "static QDQ weight-only blocked symmetric int8 (group_size=64, axis=0, "
    "MatMul weights DequantizeLinear->fp16, activations fp16)"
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
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--keep-last-layers", type=int, default=0)
    ap.add_argument("--keep-first-layers", type=int, default=0)
    args = ap.parse_args()
    gs = args.group_size
    if gs < 1:
        raise SystemExit("group-size must be >= 1")
    model_dir = Path(args.model_dir)
    src = model_dir / "fp16" / "decoder.onnx"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = model_dir / "manifest.json"
    manifest_sha = sha256_file(manifest)
    if manifest_sha != SOURCE_MANIFEST_SHA256 or manifest.stat().st_size != SOURCE_MANIFEST_BYTES:
        raise SystemExit("source manifest identity mismatch")
    src_info = file_info(src)
    if (
        src_info["sha256"] != SOURCE_DECODER_SHA256
        or src_info["bytes"] != SOURCE_DECODER_BYTES
        or src_info.get("data_sha256") != SOURCE_DECODER_DATA_SHA256
        or src_info.get("data_bytes") != SOURCE_DECODER_DATA_BYTES
    ):
        raise SystemExit("source decoder identity mismatch")

    t0 = time.time()
    model = load_with_external_data(src)
    print("loaded", round(time.time() - t0, 2), flush=True)

    layers = sorted(
        {int(mm.group(1)) for i in model.graph.initializer if (mm := re.match(r"d_l(\d\d)_", i.name))}
    )
    num_layers = max(layers) + 1
    keep: set[int] = set()
    if args.keep_last_layers > 0:
        keep |= set(range(max(0, num_layers - args.keep_last_layers), num_layers))
    if args.keep_first_layers > 0:
        keep |= set(range(0, min(num_layers, args.keep_first_layers)))
    if args.keep_last_layers < 0 or args.keep_first_layers < 0:
        raise SystemExit("keep layer counts must be >= 0")
    print("layers", num_layers, "keep", sorted(keep), flush=True)

    inits = {i.name: i for i in model.graph.initializer}
    excluded = sorted(
        {
            n.name
            for n in model.graph.node
            if n.op_type in ("MatMul", "Gemm")
            and (any(o == "logits" for o in n.output) or any("lm_head" in x.lower() for x in n.input))
        }
    )
    if excluded != EXCLUDED_NODES:
        raise SystemExit(f"unexpected excluded nodes: {excluded}")

    new_nodes = []
    new_inits = []
    converted = []
    skipped = []
    kept_fp16 = []
    for n in model.graph.node:
        if n.op_type != "MatMul":
            continue
        b = n.input[1]
        ib = inits.get(b)
        if ib is None or b == "":
            continue
        mm = re.match(r"d_l(\d\d)_", b)
        if mm and int(mm.group(1)) in keep:
            kept_fp16.append({"node": n.name, "weight": b, "dims": list(ib.dims)})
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
        din, dout = dims
        groups = (din + gs - 1) // gs
        w = np.frombuffer(ib.raw_data, dtype=np.float16).reshape(dims).astype(np.float32)
        scale32 = np.zeros((groups, dout), dtype=np.float32)
        for g in range(groups):
            blk = w[g * gs : min((g + 1) * gs, din), :]
            scale32[g] = np.max(np.abs(blk), axis=0)
        scale32 = np.where(scale32 > 0, scale32 / 127.0, 1.0).astype(np.float32)
        scale16 = scale32.astype(np.float16)
        scale_eff = np.where(scale16.astype(np.float32) > 0, scale16.astype(np.float32), np.float32(1.0))
        q = np.empty_like(w, dtype=np.int8)
        for g in range(groups):
            a = g * gs
            e = min((g + 1) * gs, din)
            q[a:e] = np.clip(np.rint(w[a:e] / scale_eff[g][None, :]), -127, 127).astype(np.int8)
        qname = b + "_qdq_int8"
        sname = b + "_qdq_scale"
        dqout = b + "_qdq_out"
        qt = helper.make_tensor(qname, TensorProto.INT8, dims, q.tobytes(), raw=True)
        st = helper.make_tensor(
            sname, TensorProto.FLOAT16, [groups, dout], scale16.tobytes(), raw=True
        )
        new_inits.extend([qt, st])
        dq = helper.make_node(
            "DequantizeLinear",
            [qname, sname],
            [dqout],
            name=n.name + "_dq",
            axis=0,
            block_size=gs,
        )
        new_nodes.append(dq)
        n.input[1] = dqout
        converted.append(
            {
                "node": n.name,
                "weight": b,
                "dims": dims,
                "group_size": gs,
                "groups": groups,
            }
        )

    if (
        len(converted) + len(kept_fp16) != EXPECTED_CONVERTED
        or len(skipped) != 1
        or skipped[0] != EXCLUDED_NODES[0]
    ):
        raise SystemExit(
            f"unexpected conversion counts: converted={len(converted)} kept={len(kept_fp16)} skipped={skipped}"
        )
    old_names = {c["weight"] for c in converted}
    kept = [i for i in model.graph.initializer if i.name not in old_names]
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(kept + new_inits)
    existing = list(model.graph.node)
    model.graph.ClearField("node")
    model.graph.node.extend(new_nodes + existing)
    print(
        "converted",
        len(converted),
        "kept_fp16",
        len(kept_fp16),
        "elapsed",
        round(time.time() - t0, 2),
        flush=True,
    )
    out = out_dir / "decoder.onnx"
    for f in [out, Path(out.as_posix() + ".data")]:
        if f.exists():
            f.unlink()
    onnx.save_model(
        model,
        str(out),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="decoder.onnx.data",
        size_threshold=1024,
    )
    out_info = file_info(out)
    print(
        "saved",
        out,
        out_info["bytes"],
        out_info.get("data_bytes"),
        "elapsed",
        round(time.time() - t0, 2),
        flush=True,
    )
    algorithm = (
        f"static QDQ weight-only blocked symmetric int8 (group_size={gs}, axis=0, "
        f"keep_last_layers={args.keep_last_layers}, keep_first_layers={args.keep_first_layers}, "
        f"MatMul weights DequantizeLinear->fp16, activations fp16)"
    )
    conversion_record = {
        "schema": "m46-wevisone-2b-qdq-conversion-record-v1",
        "mode": MODE,
        "algorithm": algorithm,
        "parameters": {
            "bits": 8,
            "symmetric": True,
            "group_size": gs,
            "block_axis": 0,
            "activation_dtype": "float16",
            "dequant_dtype": "float16",
            "calibration": "none_weight_only",
            "keep_last_layers": args.keep_last_layers,
            "keep_first_layers": args.keep_first_layers,
            "kept_fp16_layers": sorted(keep),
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
        "kept_fp16_count": len(kept_fp16),
        "kept_fp16": kept_fp16,
        "converted": converted,
    }
    (out_dir / "conversion_record.json").write_text(
        json.dumps(conversion_record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    qrec = {
        "mode": MODE,
        "algorithm": algorithm,
        "bits": 8,
        "symmetric": True,
        "group_size": gs,
        "block_axis": 0,
        "nodes_excluded": excluded,
        "source_decoder": "fp16/decoder.onnx",
        "source_decoder_info": src_info,
        "output_model": str(out),
        "output_model_info": out_info,
        "converted_count": len(converted),
        "kept_fp16_count": len(kept_fp16),
    }
    (out_dir / "quantization_record.json").write_text(
        json.dumps(qrec, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
