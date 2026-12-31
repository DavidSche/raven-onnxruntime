"""Qwen3-VL-4B-Instruct artifact specification for VLM Phase 34.

The generic Qwen3-VL-4B model is exported into a separate artifact directory
with its own manifest, keeping the frozen WeVisOne-VL-2B artifact (manifest SHA
671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188) untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
M1_TOOLS = REPO / "tools" / "vlm_m1"

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
MODEL_REVISION_FULL = f"{MODEL_ID}@{MODEL_REVISION}"
MODEL_FAMILY = "qwen3-vl"
MODEL_TYPE = "vlm"
FORMAT_VERSION = "1.0"
VLM_SCHEMA_VERSION = 1
GRAPH_CONTRACT_VERSION = 3
EXPORTER_VERSION = "raven-vlm-onnx-exporter/1.0.0"
THRESHOLD_VERSION = "m4-fp16-thresholds-v2"
FIXTURE_SEED = 20261234

SOURCE_DIR = Path(
    os.environ.get(
        "RAVEN_VLM_4B_SOURCE_DIR",
        str(REPO / "models" / "vlm" / "qwen3-vl-4b-source"),
    )
)
ARTIFACT_ROOT = Path(
    os.environ.get(
        "RAVEN_VLM_4B_ARTIFACT_ROOT",
        str(REPO / "models" / "vlm" / "qwen3-vl-4b-onnx"),
    )
)
WORK_ROOT = Path(
    os.environ.get(
        "RAVEN_VLM_4B_WORK_DIR",
        str(REPO / "models" / "vlm" / "qwen3-vl-4b-work"),
    )
)

# Pinned source file hashes (HF commit ebb281...; LFS oids for the two shards,
# SHA-256 of the downloaded bytes for the small JSON files).
SOURCE_FILES: dict[str, dict[str, Any]] = {
    "model-00001-of-00002.safetensors": {
        "sha256": "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
        "bytes": 4967229296,
        "hf_lfs_oid": "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9",
        "tensor_source": True,
    },
    "model-00002-of-00002.safetensors": {
        "sha256": "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
        "bytes": 3908490048,
        "hf_lfs_oid": "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6",
        "tensor_source": True,
    },
    "model.safetensors.index.json": {
        "sha256": "58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b",
        "bytes": 64742,
        "hf_lfs_oid": None,
        "tensor_source": True,
    },
    "config.json": {
        "sha256": "edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d",
        "bytes": 1505,
        "hf_lfs_oid": None,
    },
    "tokenizer.json": {
        "sha256": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
        "bytes": 7032403,
        "hf_lfs_oid": None,
    },
    "tokenizer_config.json": {
        "sha256": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
        "bytes": 10868,
        "hf_lfs_oid": None,
    },
    "preprocessor_config.json": {
        "sha256": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
        "bytes": 390,
        "hf_lfs_oid": None,
    },
    "generation_config.json": {
        "sha256": "8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44",
        "bytes": 269,
        "hf_lfs_oid": None,
    },
    "chat_template.json": {
        "sha256": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
        "bytes": 5502,
        "hf_lfs_oid": None,
    },
    "video_preprocessor_config.json": {
        "sha256": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
        "bytes": 385,
        "hf_lfs_oid": None,
    },
}

# Architecture constants for the 4B model (Qwen3VLForConditionalGeneration).
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
PAD_TOKEN_ID = 151643
EOS_TOKEN_IDS = [151645, 151643]
VOCAB_SIZE = 151936

# Vision tower (identical geometry to 2B except out_hidden_size and weight
# prefixes, which already match the 4B source names).
V_PATCH_SIZE = 16
V_TEMPORAL_PATCH_SIZE = 2
V_IN_CHANNELS = 3
V_HIDDEN = 1024
V_DEPTH = 24
V_HEADS = 16
V_HEAD_DIM = 64
V_INTERMEDIATE = 4096
V_NUM_POS_EMBED = 2304
V_GRID_SIDE = 48
V_MERGE = 2
V_OUT_HIDDEN = 2560
V_DEEPSTACK_LAYERS = [5, 11, 17]
V_LN_EPS = 1e-6
V_ROTARY_DIM = 32
V_ROTARY_THETA = 10000.0

# Text decoder: q_dim = 32 * 128 = 4096 != hidden_size 2560.
T_HIDDEN = 2560
T_LAYERS = 36
T_HEADS = 32
T_KV_HEADS = 8
T_HEAD_DIM = 128
T_INTERMEDIATE = 9728
T_RMS_EPS = 1e-6
T_ROPE_THETA = 5000000.0
T_MROPE_SECTION = [24, 20, 20]
DEEPSTACK_INJECT_LAYERS = [0, 1, 2]
TIE_WORD_EMBEDDINGS = True

# Processor defaults from official preprocessor_config.json (shortest_edge /
# longest_edge). The runtime safety envelope below caps inference pixels to the
# 12 GiB consumer-GPU boundary used by the generic VLM runtime.
MIN_PIXELS = 65536
MAX_PIXELS = 16777216
SAFETY_MAX_IMAGE_PIXELS = 1216 * 1216
SAFETY_MAX_VISUAL_TOKENS = SAFETY_MAX_IMAGE_PIXELS // ((V_PATCH_SIZE * V_MERGE) ** 2)
MAX_TEXT_LEN = 8192
MAX_NEW_TOKENS = 4096

GEN_DEFAULTS = {
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": 0.0,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
    "stop_token_ids": [151645],
    "eos_token_ids": EOS_TOKEN_IDS,
    "pad_token_id": PAD_TOKEN_ID,
    "do_sample": False,
}

CHAT_TEMPLATE_FILE = "chat_template.jinja"
PROCESSOR_CONFIG_FILE = "processor_config.json"
PREMERGE_LAYERS = [5, 11, 17, 23]


def sha256_file(path: Path, *, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def file_entry(path: Path) -> dict[str, Any]:
    return {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def verify_source_files(source_dir: Path) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for name, expected in SOURCE_FILES.items():
        p = source_dir / name
        if not p.is_file():
            raise FileNotFoundError(
                f"missing source file {p}; run 01_export_onnx.py (which downloads it) first"
            )
        actual_bytes = p.stat().st_size
        if expected.get("bytes") is not None and actual_bytes != int(expected["bytes"]):
            raise RuntimeError(
                f"source size mismatch for {name}: got {actual_bytes}, expected {expected['bytes']}"
            )
        actual_sha = sha256_file(p)
        if actual_sha != expected["sha256"]:
            raise RuntimeError(
                f"source sha256 mismatch for {name}: got {actual_sha}, expected {expected['sha256']}"
            )
        records[name] = {
            "sha256": actual_sha,
            "bytes": actual_bytes,
            "hf_blob_id": expected.get("hf_lfs_oid"),
            "present": False,
            "verified_at_export": True,
            "provenance": "pinned HuggingFace source; weights stay outside the artifact directory",
        }
    return records


def combined_weights_sha256(source_records: dict[str, Any]) -> str:
    """Deterministic digest for a sharded checkpoint: sha256(concat(sorted shard hashes))."""
    shard_names = sorted(
        name
        for name, rec in SOURCE_FILES.items()
        if rec.get("tensor_source") and name.endswith(".safetensors")
    )
    h = hashlib.sha256()
    for name in shard_names:
        h.update(source_records[name]["sha256"].encode("ascii"))
    return h.hexdigest()


def download_missing_source(source_dir: Path, *, only_metadata: bool = False) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # pragma: no cover - tooling environment
        raise RuntimeError(f"huggingface_hub is required to download source files: {exc}")
    source_dir.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        p = source_dir / name
        if p.is_file() and p.stat().st_size > 0:
            continue
        if only_metadata and name.endswith(".safetensors"):
            continue
        print(f"[source] downloading {MODEL_ID}/{name} @ {MODEL_REVISION}", flush=True)
        hf_hub_download(
            repo_id=MODEL_ID,
            filename=name,
            revision=MODEL_REVISION,
            local_dir=str(source_dir),
        )


def configure_m1_builders(common_mod: Any, builders_mod: Any, graph_mod: Any) -> None:
    """Patch the copied M1 graph builder constants for Qwen3-VL-4B geometry.

    The M1 source files remain untouched (their hashes are frozen); only
    in-memory module globals are specialized here. Source tensor prefixes
    (model.visual.* / model.language_model.*) already match the 4B checkpoint.
    """
    values = {
        "IMAGE_TOKEN_ID": IMAGE_TOKEN_ID,
        "VIDEO_TOKEN_ID": VIDEO_TOKEN_ID,
        "VISION_START_TOKEN_ID": VISION_START_TOKEN_ID,
        "VISION_END_TOKEN_ID": VISION_END_TOKEN_ID,
        "PAD_TOKEN_ID": PAD_TOKEN_ID,
        "EOS_TOKEN_IDS": EOS_TOKEN_IDS,
        "VOCAB_SIZE": VOCAB_SIZE,
        "MAX_TEXT_LEN": MAX_TEXT_LEN,
        "V_PATCH_SIZE": V_PATCH_SIZE,
        "V_TEMPORAL_PATCH_SIZE": V_TEMPORAL_PATCH_SIZE,
        "V_IN_CHANNELS": V_IN_CHANNELS,
        "V_HIDDEN": V_HIDDEN,
        "V_DEPTH": V_DEPTH,
        "V_HEADS": V_HEADS,
        "V_HEAD_DIM": V_HEAD_DIM,
        "V_INTERMEDIATE": V_INTERMEDIATE,
        "V_NUM_POS_EMBED": V_NUM_POS_EMBED,
        "V_GRID_SIDE": V_GRID_SIDE,
        "V_MERGE": V_MERGE,
        "V_OUT_HIDDEN": V_OUT_HIDDEN,
        "V_DEEPSTACK_LAYERS": V_DEEPSTACK_LAYERS,
        "V_LN_EPS": V_LN_EPS,
        "V_ROTARY_DIM": V_ROTARY_DIM,
        "V_ROTARY_THETA": V_ROTARY_THETA,
        "T_HIDDEN": T_HIDDEN,
        "T_LAYERS": T_LAYERS,
        "T_HEADS": T_HEADS,
        "T_KV_HEADS": T_KV_HEADS,
        "T_HEAD_DIM": T_HEAD_DIM,
        "T_INTERMEDIATE": T_INTERMEDIATE,
        "T_RMS_EPS": T_RMS_EPS,
        "T_ROPE_THETA": T_ROPE_THETA,
        "T_MROPE_SECTION": T_MROPE_SECTION,
        "DEEPSTACK_INJECT_LAYERS": DEEPSTACK_INJECT_LAYERS,
        "EXPORTER_VERSION": EXPORTER_VERSION,
        "THRESHOLD_VERSION": THRESHOLD_VERSION,
        "SAFETY_MAX_IMAGE_PIXELS": SAFETY_MAX_IMAGE_PIXELS,
        "SAFETY_MAX_VISUAL_TOKENS": SAFETY_MAX_VISUAL_TOKENS,
        "SAFETY_MAX_TEXT_LEN": MAX_TEXT_LEN,
        "SAFETY_MAX_NEW_TOKENS": MAX_NEW_TOKENS,
        "GEN_DEFAULTS": GEN_DEFAULTS,
        "SOURCE_DIR": SOURCE_DIR,
        "ARTIFACT_ROOT": ARTIFACT_ROOT,
        "WORK_ROOT": WORK_ROOT,
        "MODEL_ID": MODEL_ID,
        "MODEL_COMMIT": MODEL_REVISION,
        "MODEL_REVISION_FULL": MODEL_REVISION_FULL,
        "MODEL_FAMILY": MODEL_FAMILY,
    }
    for mod in (common_mod, builders_mod):
        if mod is None:
            continue
        for k, v in values.items():
            if hasattr(mod, k):
                setattr(mod, k, v)
            elif mod is builders_mod and k in {
                "T_HIDDEN", "T_LAYERS", "T_HEADS", "T_KV_HEADS", "T_HEAD_DIM",
                "T_INTERMEDIATE", "T_RMS_EPS", "T_ROPE_THETA", "T_MROPE_SECTION",
                "DEEPSTACK_INJECT_LAYERS", "V_HIDDEN", "V_DEPTH", "V_HEADS",
                "V_HEAD_DIM", "V_INTERMEDIATE", "V_NUM_POS_EMBED", "V_OUT_HIDDEN",
                "V_PATCH_SIZE", "V_MERGE", "V_LN_EPS", "V_ROTARY_DIM",
                "V_ROTARY_THETA", "V_DEEPSTACK_LAYERS", "VOCAB_SIZE",
            }:
                setattr(mod, k, v)
    if graph_mod is not None:
        graph_mod.EXPORTER_VERSION = EXPORTER_VERSION


def git_head() -> str:
    import subprocess

    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True)
        return out.strip()
    except Exception:
        return ""


def git_is_dirty() -> bool:
    import subprocess

    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True)
        return bool(out.strip())
    except Exception:
        return False


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
