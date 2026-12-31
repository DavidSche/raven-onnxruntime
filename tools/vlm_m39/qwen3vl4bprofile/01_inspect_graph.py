#!/usr/bin/env python3
"""Deterministically inspect the frozen Qwen3-VL-4B FP16 decoder ONNX graph.

Run with the project Python (onnx is required):
  _vlm_m0/venv/Scripts/python.exe tools/vlm_m39/qwen3vl4bprofile/01_inspect_graph.py \
    --model-dir models/vlm/qwen3-vl-4b-onnx \
    --out tools/vlm_m39/out/graph-audit.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

import onnx


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dims(value_info):
    return [
        d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
        for d in value_info.type.tensor_type.shape.dim
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("models/vlm/qwen3-vl-4b-onnx"))
    ap.add_argument("--out", type=Path, default=Path("tools/vlm_m39/out/graph-audit.json"))
    args = ap.parse_args()

    manifest_path = args.model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text = manifest["vlm"]["text"]
    decoder_rel = manifest["sub_models"]["decoder"]
    decoder_path = args.model_dir / decoder_rel
    data_path = Path(str(decoder_path) + ".data")
    decoder_files = manifest["vlm"]["files"]

    model = onnx.load(str(decoder_path), load_external_data=False)
    graph = model.graph
    nodes = list(graph.node)
    op_counts = collections.Counter(
        (("ai.onnx:" if n.domain == "ai.onnx" else (n.domain + ":" if n.domain else "")) + n.op_type)
        for n in nodes
    )
    producer = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            producer[o] = i

    def ancestors(name: str, depth: int = 4) -> list[int]:
        """Walk Kahn-style backward through producers up to depth nodes."""
        out: list[int] = []
        frontier = [name]
        seen = set()
        for _ in range(depth):
            nxt = []
            for nm in frontier:
                idx = producer.get(nm)
                if idx is None or idx in seen:
                    continue
                seen.add(idx)
                out.append(idx)
                nxt.extend(nodes[idx].input)
            frontier = nxt
        return sorted(out)

    scatter_nodes = []
    attention_qk_matmul = []
    attention_softmax = []
    for i, n in enumerate(nodes):
        op = n.op_type
        if op == "ScatterND" and any(
            nm.startswith("present_key_values.") for nm in n.output
        ):
            scatter_nodes.append(i)
        elif op == "MatMul" and len(n.input) == 2:
            # QK^T: second operand is built from present_key_values.*.key.
            second_anc = ancestors(n.input[1], depth=3)
            if any(
                nodes[j].op_type == "Unsqueeze"
                and any(
                    inp.startswith("present_key_values.") and inp.endswith(".key")
                    for inp in nodes[j].input
                )
                for j in second_anc
            ):
                attention_qk_matmul.append(i)
        elif op == "Softmax" and n.input:
            anc = ancestors(n.input[0], depth=5)
            if any(nodes[j].op_type == "MatMul" for j in anc):
                attention_softmax.append(i)

    layer_inputs = [i for i in graph.input if i.name.startswith("past_key_values.")]
    layer_outputs = [o for o in graph.output if o.name.startswith("present_key_values.")]
    attention_mask_input = next(i for i in graph.input if i.name == "attention_mask")
    first_past = next(i for i in graph.input if i.name == "past_key_values.0.key")
    first_present = next(o for o in graph.output if o.name == "present_key_values.0.key")
    first_scatter = nodes[scatter_nodes[0]] if scatter_nodes else None
    first_qk = nodes[attention_qk_matmul[0]] if attention_qk_matmul else None
    first_softmax = nodes[attention_softmax[0]] if attention_softmax else None
    first_softmax_cast = None
    if first_softmax is not None:
        pidx = producer.get(first_softmax.input[0])
        if pidx is not None:
            first_softmax_cast = nodes[pidx]

    kv_bytes_per_token_per_set = (
        int(text["num_layers"]) * 2 * int(text["num_key_value_heads"]) * int(text["head_dim"]) * 2
    )
    bound_kv_sets = 2
    audit = {
        "schema": "m39-qwen3vl-4b-decoder-graph-audit-v1",
        "decoder_onnx": {
            "relative_path": decoder_rel,
            "sha256": sha256_file(decoder_path),
            "bytes": decoder_path.stat().st_size,
            "data_sha256": sha256_file(data_path),
            "data_bytes": data_path.stat().st_size,
            "manifest_sha256": decoder_files[decoder_rel]["sha256"],
            "manifest_data_sha256": decoder_files[decoder_rel + ".data"]["sha256"],
        },
        "graph": {
            "nodes": len(nodes),
            "initializers": len(graph.initializer),
            "inputs": len(graph.input),
            "outputs": len(graph.output),
            "op_counts": dict(sorted(op_counts.items())),
        },
        "text_contract": {
            "hidden_size": int(text["hidden_size"]),
            "num_layers": int(text["num_layers"]),
            "num_attention_heads": int(text["num_attention_heads"]),
            "num_key_value_heads": int(text["num_key_value_heads"]),
            "head_dim": int(text["head_dim"]),
            "weight_bytes": 2,
        },
        "kv_contract": {
            "past_key_value_inputs": len(layer_inputs),
            "present_key_value_outputs": len(layer_outputs),
            "kv_bytes_per_token_per_set": kv_bytes_per_token_per_set,
            "bound_kv_buffer_sets": bound_kv_sets,
            "kv_bytes_per_token_total": kv_bytes_per_token_per_set * bound_kv_sets,
            "capacity_reserve_tokens": 1,
            "capacity_note": "decoderInitialCapacity(promptTokens, maxNew=2) = promptTokens + 1; bound IoBinding allocates two capacity-sized KV sets (active/output ping-pong)",
        },
        "full_capacity_attention_evidence": {
            "attention_mask_input_dims": dims(attention_mask_input),
            "past_key_0_dims": dims(first_past),
            "present_key_0_dims": dims(first_present),
            "scatternd_present_kv_nodes": len(scatter_nodes),
            "scatternd_first": {
                "index": scatter_nodes[0],
                "op": first_scatter.op_type,
                "inputs": list(first_scatter.input),
                "outputs": list(first_scatter.output),
            },
            "qk_matmul_nodes_reading_present_key": len(attention_qk_matmul),
            "qk_matmul_first": {
                "index": attention_qk_matmul[0],
                "op": first_qk.op_type,
                "inputs": list(first_qk.input),
                "outputs": list(first_qk.output),
            },
            "softmax_nodes_after_qk_matmul": len(attention_softmax),
            "softmax_first": {
                "index": attention_softmax[0],
                "op": first_softmax.op_type,
                "inputs": list(first_softmax.input),
                "outputs": list(first_softmax.output),
            },
            "softmax_input_cast_first": (
                {
                    "index": producer[first_softmax.input[0]],
                    "op": first_softmax_cast.op_type,
                    "inputs": list(first_softmax_cast.input),
                    "outputs": list(first_softmax_cast.output),
                }
                if first_softmax_cast is not None
                else None
            ),
            "attention_score_bytes_formula": "num_attention_heads * chunk_tokens * (prompt_tokens + capacity_reserve_tokens) * 4 (float32 Softmax input/output); plus fp16 QK MatMul output and fp16 attention output of half that size",
            "scatternd_full_capacity_copy_note": "Each ScatterND takes the full capacity-sized past_key_values.* input and produces the full capacity-sized present_key_values.* output, so every prefill chunk copies the full capacity KV tensors even when chunk_tokens is small.",
        },
    }
    raw = (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(raw)
    print(
        "OK nodes=%d scatternd=%d qk_matmul=%d softmax=%d kv_bytes_per_token=%d bytes=%d sha256=%s"
        % (
            len(nodes),
            len(scatter_nodes),
            len(attention_qk_matmul),
            len(attention_softmax),
            kv_bytes_per_token_per_set,
            len(raw),
            hashlib.sha256(raw).hexdigest(),
        )
    )


if __name__ == "__main__":
    main()
