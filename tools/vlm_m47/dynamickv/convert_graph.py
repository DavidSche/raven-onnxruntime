#!/usr/bin/env python3
"""Rewrite a contract-v3 decoder graph into contract-v4 dynamic-length KV.

Contract v3 writes the current step's KV rows into a capacity-sized buffer with
ScatterND, so every prefill chunk and decode step copies the entire capacity KV
tensor.  Contract v4 replaces each ScatterND(past, indices, updates) with
Concat(past, updates, axis=2): the past KV input has exact length past_seq_len
and the present KV output has exact length past_seq_len + seq_len.  Dead index
generation nodes are pruned.  External weight data is hardlinked from the
source artifact; no published file is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import onnx
from onnx import helper


def sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def link_or_fail(src: str, dst: str) -> None:
    if os.path.exists(dst):
        os.unlink(dst)
    try:
        os.link(src, dst)
    except OSError as e:
        raise RuntimeError(
            f"cannot hardlink {src} -> {dst} (output directory must be on the same volume): {e}"
        ) from e


def copy_tree_hardlinked(src_dir: str, dst_dir: str, skip: set[str]) -> int:
    count = 0
    for root, dirs, files in os.walk(src_dir):
        rel_root = os.path.relpath(root, src_dir)
        out_root = dst_dir if rel_root == "." else os.path.join(dst_dir, rel_root)
        os.makedirs(out_root, exist_ok=True)
        for name in files:
            src = os.path.join(root, name)
            rel = name if rel_root == "." else os.path.join(rel_root, name)
            if rel.replace(os.sep, "/") in skip:
                continue
            dst = os.path.join(out_root, name)
            link_or_fail(src, dst)
            count += 1
    return count


def set_dim_param(value_info, axis: int, dim_param: str) -> None:
    dims = value_info.type.tensor_type.shape.dim
    if axis >= len(dims):
        raise ValueError(f"{value_info.name}: missing dim {axis}")
    dims[axis].ClearField("dim_value")
    dims[axis].dim_param = dim_param


def rewrite(model_path: str, out_path: str, num_layers: int, num_kv_heads: int, head_dim: int) -> dict:
    m = onnx.load(model_path, load_external_data=False)
    g = m.graph
    src_nodes = len(g.node)
    scatter = [n for n in g.node if n.op_type == "ScatterND"]
    if len(scatter) != 2 * num_layers:
        raise RuntimeError(f"expected {2 * num_layers} ScatterND nodes, got {len(scatter)}")
    want_outputs = set()
    for layer in range(num_layers):
        for kind in ("key", "value"):
            want_outputs.add(f"present_key_values.{layer}.{kind}")
    seen = set()
    concat_names = []
    for n in scatter:
        if len(n.input) != 3 or len(n.output) != 1:
            raise RuntimeError(f"{n.name}: unexpected ScatterND arity")
        past, idx, updates = n.input
        present = n.output[0]
        if not past.startswith("past_key_values.") or not present.startswith("present_key_values."):
            raise RuntimeError(f"{n.name}: not a KV ScatterND ({past} -> {present})")
        if past.split(".", 1)[1] != present.split(".", 1)[1]:
            raise RuntimeError(f"{n.name}: past/present mismatch ({past} -> {present})")
        if present not in want_outputs:
            raise RuntimeError(f"{n.name}: unexpected present output {present}")
        if present in seen:
            raise RuntimeError(f"{n.name}: duplicate present output {present}")
        seen.add(present)
        # Rewrite ScatterND(data, indices, updates) -> Concat(data, updates, axis=2).
        n.op_type = "Concat"
        del n.input[1]
        del n.attribute[:]
        n.attribute.append(helper.make_attribute("axis", 2))
        n.name = "DynamicKVConcat_" + present.replace(".", "_")
        n.domain = ""
        concat_names.append(n.name)
    if seen != want_outputs:
        raise RuntimeError(f"missing present KV outputs: {sorted(want_outputs - seen)}")

    # Prune nodes that only fed the removed ScatterND index inputs and are not
    # reachable from any graph output (index construction otherwise remains dead
    # work in the graph even if ORT's optimizer would later delete it).
    producer = {o: i for i, n in enumerate(g.node) for o in n.output}
    needed_out = set(o.name for o in g.output)
    keep = [False] * len(g.node)
    changed = True
    # Reverse sweep repeated to reach a fixed point; node order is topological.
    while changed:
        changed = False
        for i in range(len(g.node) - 1, -1, -1):
            if keep[i]:
                continue
            n = g.node[i]
            if any(o in needed_out for o in n.output):
                keep[i] = True
                changed = True
                for inp in n.input:
                    if inp:
                        needed_out.add(inp)
    kept_nodes = [n for i, n in enumerate(g.node) if keep[i]]
    pruned = src_nodes - len(kept_nodes)
    del g.node[:]
    g.node.extend(kept_nodes)

    # Exact-length shape annotations for contract v4.
    input_names = {vi.name for vi in g.input}
    output_names = {vi.name for vi in g.output}
    for layer in range(num_layers):
        for kind in ("key", "value"):
            name = f"past_key_values.{layer}.{kind}"
            if name not in input_names:
                raise RuntimeError(f"missing graph input {name}")
            vi = next(v for v in g.input if v.name == name)
            dims = [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims != ["B", num_kv_heads, "capacity", head_dim]:
                raise RuntimeError(f"{name}: unexpected input shape {dims}")
            set_dim_param(vi, 2, "past_len")
            outn = f"present_key_values.{layer}.{kind}"
            if outn not in output_names:
                raise RuntimeError(f"missing graph output {outn}")
            ovi = next(v for v in g.output if v.name == outn)
            odims = [d.dim_param or d.dim_value for d in ovi.type.tensor_type.shape.dim]
            if odims != ["B", num_kv_heads, "capacity", head_dim]:
                raise RuntimeError(f"{outn}: unexpected output shape {odims}")
            set_dim_param(ovi, 2, "present_len")
    attn = next(v for v in g.input if v.name == "attention_mask")
    adims = [d.dim_param or d.dim_value for d in attn.type.tensor_type.shape.dim]
    if adims != ["B", "capacity"]:
        raise RuntimeError(f"attention_mask: unexpected shape {adims}")
    set_dim_param(attn, 1, "mask_len")

    onnx.save_model(m, out_path)
    onnx.checker.check_model(out_path, check_external_data_files=False)
    out_scatter = sum(1 for n in g.node if n.op_type == "ScatterND")
    if out_scatter != 0:
        raise RuntimeError(f"output graph still has {out_scatter} ScatterND nodes")
    return {
        "source_decoder_nodes": src_nodes,
        "output_decoder_nodes": len(g.node),
        "pruned_nodes": pruned,
        "replaced_scatternd_nodes": len(scatter),
        "output_scatternd_nodes": out_scatter,
        "output_dynamic_kv_concat_nodes": len(concat_names),
        "concat_axis": 2,
        "attention_mask_input_shape": ["B", "mask_len"],
        "past_kv_input_shape": ["B", num_kv_heads, "past_len", head_dim],
        "present_kv_output_shape": ["B", num_kv_heads, "present_len", head_dim],
        "replacement_node_names": concat_names,
        "source_decoder_sha256": sha256_file(model_path)[0],
        "output_decoder_sha256": sha256_file(out_path)[0],
        "output_decoder_bytes": os.path.getsize(out_path),
        "graph_inputs": len(g.input),
        "graph_outputs": len(g.output),
        "graph_initializers": len(g.initializer),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--variant", default="fp16")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--record", required=True)
    args = ap.parse_args()

    src_dir = os.path.abspath(args.model_dir)
    out_dir = os.path.abspath(args.out_dir)
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"output directory is not empty: {out_dir}")
    manifest_path = os.path.join(src_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    vlm = manifest["vlm"]
    if vlm.get("graph_contract_version") != 3:
        raise SystemExit(f"source manifest graph_contract_version={vlm.get('graph_contract_version')} (want 3)")
    if args.variant not in vlm["graphs"]["variants"]:
        raise SystemExit(f"variant {args.variant!r} missing from manifest graphs.variants")
    decoder_rel = vlm["graphs"]["variants"][args.variant]["decoder"].replace("\\", "/")
    src_decoder = os.path.join(src_dir, decoder_rel)
    decoder_data_rel = decoder_rel + ".data"
    src_data = os.path.join(src_dir, decoder_data_rel)
    if not os.path.isfile(src_data):
        raise SystemExit(f"missing external data file: {src_data}")
    data_sha_before, data_bytes_before = sha256_file(src_data)

    os.makedirs(out_dir, exist_ok=True)
    for sub in ("fp16", "fp32"):
        src_sub = os.path.join(src_dir, sub)
        if os.path.isdir(src_sub):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    skipped = {"manifest.json", decoder_rel}
    linked = copy_tree_hardlinked(src_dir, out_dir, skipped)

    # Place the new decoder ONNX and hardlink its unchanged external data file.
    out_decoder = os.path.join(out_dir, decoder_rel)
    out_data = os.path.join(out_dir, decoder_data_rel)
    os.makedirs(os.path.dirname(out_decoder), exist_ok=True)
    os.makedirs(os.path.dirname(out_data), exist_ok=True)
    if os.path.exists(out_decoder):
        os.unlink(out_decoder)
    link_or_fail(src_data, out_data)

    text = vlm["text"]
    info = rewrite(src_decoder, out_decoder, int(text["num_layers"]), int(text["num_key_value_heads"]), int(text["head_dim"]))
    data_sha_after, data_bytes_after = sha256_file(out_data)
    if (data_sha_after, data_bytes_after) != (data_sha_before, data_bytes_before):
        raise SystemExit("external data changed during rewrite")

    # Update only the required manifest fields: contract version, active
    # variant paths/precision/quantization (2B ships fp32 as active and fp16 as
    # an override), and the rewritten decoder hash/size.  All other provenance
    # fields stay byte-identical in meaning.
    manifest["params"]["precision"] = args.variant
    vlm["graph_contract_version"] = 4
    vlm["quantization"]["active_variant"] = args.variant
    if args.variant == "fp16" and "fp32" in vlm["quantization"]["variants"]:
        # The fp32 decoder graph was not rewritten; do not advertise it under
        # the v4 contract in the candidate manifest.
        vlm["quantization"]["variants"].pop("fp32")
        vlm["capabilities"]["verified_precisions"] = ["fp16"]
    variant_paths = vlm["graphs"]["variants"][args.variant]
    for key in ("vision", "embed_tokens"):
        if key in manifest.get("sub_models", {}):
            manifest["sub_models"][key] = variant_paths["vision" if key == "vision" else "embed"]
    manifest["sub_models"]["decoder"] = decoder_rel
    vlm["graphs"]["variants"] = {args.variant: variant_paths}
    vlm["files"][decoder_rel] = {
        "sha256": info["output_decoder_sha256"],
        "bytes": info["output_decoder_bytes"],
    }
    out_manifest_path = os.path.join(out_dir, "manifest.json")
    with open(out_manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    manifest_sha, manifest_bytes = sha256_file(out_manifest_path)
    source_manifest_sha, source_manifest_bytes = sha256_file(manifest_path)
    record = {
        "schema": "m47-dynamic-kv-graph-conversion-v1",
        "source_model_dir": src_dir,
        "output_model_dir": out_dir,
        "variant": args.variant,
        "graph_contract_version_in": 3,
        "graph_contract_version_out": 4,
        "source_manifest_sha256": source_manifest_sha,
        "source_manifest_bytes": source_manifest_bytes,
        "output_manifest_sha256": manifest_sha,
        "output_manifest_bytes": manifest_bytes,
        "source_decoder_rel": decoder_rel,
        "source_decoder_sha256": info["source_decoder_sha256"],
        "source_decoder_bytes": os.path.getsize(src_decoder),
        "output_decoder_sha256": info["output_decoder_sha256"],
        "output_decoder_bytes": info["output_decoder_bytes"],
        "decoder_data_rel": decoder_data_rel,
        "decoder_data_sha256": data_sha_after,
        "decoder_data_bytes": data_bytes_after,
        "hardlinked_file_count": linked,
        "source_decoder_nodes": info["source_decoder_nodes"],
        "output_decoder_nodes": info["output_decoder_nodes"],
        "pruned_nodes": info["pruned_nodes"],
        "replaced_scatternd_nodes": info["replaced_scatternd_nodes"],
        "output_scatternd_nodes": info["output_scatternd_nodes"],
        "output_dynamic_kv_concat_nodes": info["output_dynamic_kv_concat_nodes"],
        "attention_mask_input_shape": info["attention_mask_input_shape"],
        "past_kv_input_shape": info["past_kv_input_shape"],
        "present_kv_output_shape": info["present_kv_output_shape"],
        "concat_axis": info["concat_axis"],
        "replacement_node_names": info["replacement_node_names"],
        "graph_inputs": info["graph_inputs"],
        "graph_outputs": info["graph_outputs"],
        "graph_initializers": info["graph_initializers"],
        "transformation": "ScatterND(past, shared_indices, updates) -> Concat(past, updates, axis=2); prune dead index-generation nodes; annotate past_len/present_len/mask_len",
        "published_artifact_modified": False,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
    with open(args.record, "w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write("\n")
    rec_sha, rec_bytes = sha256_file(args.record)
    print(json.dumps({
        "output_decoder_sha256": info["output_decoder_sha256"],
        "output_decoder_bytes": info["output_decoder_bytes"],
        "output_manifest_sha256": manifest_sha,
        "output_manifest_bytes": manifest_bytes,
        "replaced_scatternd_nodes": info["replaced_scatternd_nodes"],
        "pruned_nodes": info["pruned_nodes"],
        "record_sha256": rec_sha,
        "record_bytes": rec_bytes,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
