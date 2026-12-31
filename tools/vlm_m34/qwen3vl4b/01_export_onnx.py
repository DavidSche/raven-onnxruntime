#!/usr/bin/env python3
"""Export Qwen3-VL-4B-Instruct weights to separate-embedding ONNX graphs.

This is a Phase 34, purely additive exporter.  It never writes to the frozen
WeVisOne-VL-2B artifact and never modifies tools/vlm_m1.  The graph builders
are imported from tools/vlm_m1 only as read-only Python code and specialized
in memory for the 4B geometry (see spec.configure_m1_builders).

Usage:
  python tools/vlm_m34/qwen3vl4b/01_export_onnx.py --precision fp16
Environment overrides:
  RAVEN_VLM_4B_SOURCE_DIR   default models/vlm/qwen3-vl-4b-source
  RAVEN_VLM_4B_ARTIFACT_ROOT default models/vlm/qwen3-vl-4b-onnx
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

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
    print(f"[m34-export] {msg}", flush=True)


class ShardedSafeTensors:
    """Streaming reader over sharded safetensors with tied lm_head mapping.

    Qwen3-VL-4B has tie_word_embeddings=true and no lm_head.weight tensor.  The
    shared M1 decoder builder asks for lm_head.weight; this adapter resolves it
    to the language-model embedding matrix, making the ONNX graph contain an
    explicit transposed copy of the tied head (the runtime graph contract has
    no tied-weight indirection).
    """

    TIE_ALIAS = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, source_dir: Path):
        self.source_dir = Path(source_dir)
        index_path = self.source_dir / "model.safetensors.index.json"
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        self.weight_map: dict[str, str] = dict(index["weight_map"])
        self.metadata = index.get("metadata", {})
        self._readers: dict[str, C.SafeTensorsReader] = {}
        self._alias_used: list[str] = []

    def _resolve(self, name: str) -> str:
        mapped = self.TIE_ALIAS.get(name, name)
        if mapped != name and name not in self._alias_used:
            self._alias_used.append(name)
        if mapped not in self.weight_map:
            raise KeyError(f"tensor {name!r} (resolved {mapped!r}) missing from shard index")
        return mapped

    def _reader(self, name: str):
        resolved = self._resolve(name)
        shard = self.weight_map[resolved]
        sr = self._readers.get(shard)
        if sr is None:
            sr = C.SafeTensorsReader(self.source_dir / shard)
            self._readers[shard] = sr
        return resolved, sr

    def info(self, name: str) -> tuple[str, tuple[int, ...], tuple[int, int]]:
        resolved, sr = self._reader(name)
        return sr.info(resolved)

    def read_f32(self, name: str) -> np.ndarray:
        resolved, sr = self._reader(name)
        return sr.read_f32(resolved)

    def iter_f32_blocks(self, name: str, block_rows: int = 2048):
        resolved, sr = self._reader(name)
        return sr.iter_f32_blocks(resolved, block_rows=block_rows)

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    def close(self) -> None:
        for sr in self._readers.values():
            sr.close()
        self._readers.clear()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo, length=8 * 1024 * 1024)
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(tmp, dst)


def prepare_metadata(source_dir: Path, artifact_root: Path) -> dict[str, Any]:
    artifact_root.mkdir(parents=True, exist_ok=True)
    # Normalized config: keep upstream fields verbatim, add top-level
    # pad/bos ids so qwen3vl.ValidateModelConfig can cross-check manifest.
    with open(source_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["pad_token_id"] = spec.PAD_TOKEN_ID
    if cfg.get("bos_token_id") is None:
        cfg["bos_token_id"] = spec.PAD_TOKEN_ID
    spec.dump_json(artifact_root / "config.json", cfg)

    _copy_file(source_dir / "tokenizer.json", artifact_root / "tokenizer.json")
    _copy_file(source_dir / "tokenizer_config.json", artifact_root / "tokenizer_config.json")
    _copy_file(
        source_dir / "preprocessor_config.json",
        artifact_root / "preprocessor_config.json",
    )
    _copy_file(
        source_dir / "preprocessor_config.json",
        artifact_root / spec.PROCESSOR_CONFIG_FILE,
    )
    _copy_file(
        source_dir / "generation_config.json",
        artifact_root / "generation_config.json",
    )
    _copy_file(source_dir / "chat_template.json", artifact_root / "chat_template.json")

    with open(source_dir / "chat_template.json", encoding="utf-8") as f:
        templ = json.load(f)["chat_template"]
    tmpl_path = artifact_root / spec.CHAT_TEMPLATE_FILE
    tmp = tmpl_path.with_name(tmpl_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(templ)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, tmpl_path)
    return {
        "config_normalized_added_fields": {
            "pad_token_id": spec.PAD_TOKEN_ID,
            "bos_token_id": cfg.get("bos_token_id"),
        },
        "chat_template_bytes": tmpl_path.stat().st_size,
        "tokenizer_bytes": (artifact_root / "tokenizer.json").stat().st_size,
    }


def export_graph(
    name: str,
    precision: str,
    artifact_root: Path,
    source_dir: Path,
    st: ShardedSafeTensors,
) -> dict[str, Any]:
    out_dir = artifact_root / precision
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{name}.onnx"
    blob_name = f"{name}.onnx.data"
    dtype = "float16" if precision == "fp16" else "float32"
    t0 = time.time()
    log(f"{name}: writing {dtype} weights -> {out_dir / blob_name}")
    ws = OG.WeightStore(out_dir, blob_name, st, dtype=dtype)
    try:
        if name == "vision":
            OB.add_vision_weights(ws, st)
            g = OB.build_vision(ws, debug=False, dtype=dtype)
        elif name == "embed_tokens":
            OB.add_embed_weights(ws, st)
            g = OB.build_embed_tokens(ws, dtype=dtype)
        elif name == "decoder":
            OB.add_decoder_weights(ws, st)
            g = BD4.build_decoder(ws, debug=False, dtype=dtype)
        else:
            raise ValueError(f"unknown graph {name}")
        model = g.build_proto()
        log(f"{name}: graph built in {time.time() - t0:.1f}s; saving weights")
        ws.finish()
        # Decoder external data is >8 GiB; onnx.checker would load it into RAM.
        # ORT session creation in 02_validate is the authoritative graph check.
        OG.save_model(model_path, model, check=(name != "decoder"))
        blob_path = out_dir / blob_name
        rec = {
            "path": f"{precision}/{model_path.name}",
            "sha256": spec.sha256_file(model_path),
            "bytes": model_path.stat().st_size,
            "blob": f"{precision}/{blob_path.name}",
            "blob_sha256": spec.sha256_file(blob_path),
            "blob_bytes": blob_path.stat().st_size,
            "ops": OG.graph_operator_counts(model),
            "external_tensors": ws.external_meta,
            "inline_tensors": ws.inline_meta,
            "build_seconds": round(time.time() - t0, 2),
        }
        log(
            f"{name}: done in {time.time() - t0:.1f}s; "
            f"onnx={rec['bytes']}B blob={rec['blob_bytes']}B ops={len(rec['ops'])}"
        )
        return rec
    except Exception:
        ws.abort()
        raise
    finally:
        gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--source-dir", type=Path, default=spec.SOURCE_DIR)
    ap.add_argument("--artifact-root", type=Path, default=spec.ARTIFACT_ROOT)
    ap.add_argument("--download", action="store_true", help="download missing source files from HF")
    ap.add_argument("--only-graph", choices=["all", "vision", "embed_tokens", "decoder"], default="all")
    args = ap.parse_args()
    source_dir = args.source_dir.resolve()
    artifact_root = args.artifact_root.resolve()
    if args.download:
        spec.download_missing_source(source_dir)
    if not source_dir.is_dir():
        raise SystemExit(f"source directory missing: {source_dir} (pass --download or set RAVEN_VLM_4B_SOURCE_DIR)")
    t0 = time.time()
    log(f"verifying pinned source hashes in {source_dir}")
    source_records = spec.verify_source_files(source_dir)
    weights_sha = spec.combined_weights_sha256(source_records)
    log(f"source verified; combined weights_sha256={weights_sha}")
    meta_info = prepare_metadata(source_dir, artifact_root)
    st = ShardedSafeTensors(source_dir)
    try:
        graphs: dict[str, Any] = {}
        names = ["vision", "embed_tokens", "decoder"]
        if args.only_graph != "all":
            names = [args.only_graph]
        for name in names:
            graphs[name] = export_graph(name, args.precision, artifact_root, source_dir, st)
        if args.only_graph != "all":
            prior_path = artifact_root / f"export_record_{args.precision}.json"
            if prior_path.is_file():
                with open(prior_path, encoding="utf-8") as f:
                    prior = json.load(f)
                for k, v in prior.get("graphs", {}).items():
                    graphs.setdefault(k, v)
        if st._alias_used:
            log(f"tied aliases resolved: {st._alias_used}")
    finally:
        st.close()
    record = {
        "schema": "m34-qwen3vl-4b-export-v1",
        "precision": args.precision,
        "weight_dtype": "float16" if args.precision == "fp16" else "float32",
        "model_id": spec.MODEL_ID,
        "model_revision": spec.MODEL_REVISION_FULL,
        "model_family": spec.MODEL_FAMILY,
        "tie_word_embeddings": spec.TIE_WORD_EMBEDDINGS,
        "tied_lm_head_source": "model.language_model.embed_tokens.weight",
        "weights_sha256": weights_sha,
        "weights_sha256_formula": "sha256(concat(sorted_shard_sha256_hex))",
        "source_files": source_records,
        "metadata": meta_info,
        "graph_contract_version": spec.GRAPH_CONTRACT_VERSION,
        "exporter_version": spec.EXPORTER_VERSION,
        "git_head": spec.git_head(),
        "git_dirty_at_export": spec.git_is_dirty(),
        "created_at": spec.utc_now(),
        "total_seconds": round(time.time() - t0, 2),
        "graphs": graphs,
        "spec": {
            "text": {
                "hidden_size": spec.T_HIDDEN,
                "num_layers": spec.T_LAYERS,
                "num_attention_heads": spec.T_HEADS,
                "num_key_value_heads": spec.T_KV_HEADS,
                "head_dim": spec.T_HEAD_DIM,
                "intermediate_size": spec.T_INTERMEDIATE,
                "vocab_size": spec.VOCAB_SIZE,
                "mrope_section": spec.T_MROPE_SECTION,
                "rope_theta": spec.T_ROPE_THETA,
                "rms_norm_eps": spec.T_RMS_EPS,
            },
            "vision": {
                "hidden_size": spec.V_HIDDEN,
                "depth": spec.V_DEPTH,
                "num_heads": spec.V_HEADS,
                "head_dim": spec.V_HEAD_DIM,
                "out_hidden_size": spec.V_OUT_HIDDEN,
                "num_position_embeddings": spec.V_NUM_POS_EMBED,
                "deepstack_visual_indexes": spec.V_DEEPSTACK_LAYERS,
            },
        },
    }
    rec_path = artifact_root / f"export_record_{args.precision}.json"
    spec.dump_json(rec_path, record)
    log(f"wrote {rec_path} ({rec_path.stat().st_size} bytes) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
