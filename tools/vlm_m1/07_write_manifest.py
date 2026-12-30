#!/usr/bin/env python3
"""Assemble the M1 VLM artifact directory and write manifest.json.

Copies the immutable tokenizer/processor/chat-template/config files plus the
validation reports and FP32 export record into the artifact directory, verifies
all report/contract/hash invariants, then writes manifest.json atomically.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C
import _validate_util as U

ARTIFACT_ROOT = C.REPO / "models" / "vlm" / "wevisone-vl-2b-onnx"
ROOT_COPY_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "config.json",
]
REPORT_MAP = {
    "L1_L2_vision": (
        "validation_L1_L2_vision.json",
        "validation-report-fp32-L1-L2-vision.json",
        ["L1", "L2"],
        "fp32",
    ),
    "L3_L4_text": (
        "validation_L3_L4_text.json",
        "validation-report-fp32-L3-L4-text.json",
        ["L3", "L4"],
        "fp32",
    ),
    "L5_e2e": (
        "validation_L5_e2e.json",
        "validation-report-fp32-L5-e2e.json",
        ["L5"],
        "fp32",
    ),
    "fp16_L1_L2_vision": (
        "validation_L1_L2_vision_fp16.json",
        "validation-report-fp16-L1-L2-vision.json",
        ["L1", "L2"],
        "fp16",
    ),
    "fp16_L3_L4_text": (
        "validation_L3_L4_text_fp16.json",
        "validation-report-fp16-L3-L4-text.json",
        ["L3", "L4"],
        "fp16",
    ),
    "fp16_L5_e2e": (
        "validation_L5_e2e_fp16.json",
        "validation-report-fp16-L5-e2e.json",
        ["L5"],
        "fp16",
    ),
}
EXPORT_RECORDS = [
    ("fp32", "export_record.json", "export_record_fp32.json"),
    ("fp16", "export_record_fp16.json", "export_record_fp16.json"),
]
GRAPH_FILES = [
    f"{precision}/{graph}.onnx{ext}"
    for precision in ("fp32", "fp16")
    for graph in ("vision", "embed_tokens", "decoder")
    for ext in ("", ".data")
] + ["fp32/mask_decoder.onnx", "fp32/mask_decoder.onnx.data"]
MASK_REPORT_SRC = "validation_mask_decoder_fp32.json"
MASK_REPORT_DST = "validation-report-fp32-mask-decoder.json"
MASK_EXPORT_SRC = "export_record_mask_decoder.json"
GRAPH_RECORD_NAMES = {
    "vision": "vision",
    "embed_tokens": "embed_tokens",
    "decoder": "decoder",
}


def needed_report_keys(levels: list[str]) -> list[str]:
    keys = [
        "schema_version",
        "report_type",
        "script",
        "levels",
        "threshold_version",
        "thresholds",
        "model_id",
        "model_commit",
        "model_revision",
        "model_weights_sha256",
        "weights_sha256",
        "tokenizer_hashes",
        "processor_hashes",
        "exporter_version",
        "graph_contract_version",
        "git_head",
        "precision",
        "reference_precision",
        "reference_device",
        "execution_provider",
        "ort_version",
        "validation_seed",
        "sample_ids",
        "fixture_version",
        "env",
        "source_files",
        "pass",
    ]
    return keys


def copy_if_needed(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if dst.stat().st_size == src.stat().st_size and C.sha256_file(dst) == C.sha256_file(src):
            return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def file_meta(path: Path) -> dict[str, Any]:
    return {
        "sha256": C.sha256_file(path),
        "bytes": path.stat().st_size,
    }


def validate_mask_report(path: Path) -> dict[str, Any]:
    d = C.load_json(path)
    required = [
        "schema_version", "report_type", "script", "levels",
        "threshold_version", "thresholds", "variant", "model_id",
        "model_commit", "model_revision", "model_weights_sha256",
        "weights_sha256", "tokenizer_hashes", "processor_hashes",
        "exporter_version", "graph_contract_version", "git_head",
        "precision", "reference_precision", "reference_device",
        "execution_provider", "ort_version", "sample_ids",
        "fixture_version", "env", "source_files", "pass",
        "mask_decoder_weights_sha256", "mask_decoder_weights_bytes",
        "golden_index", "graph", "cases", "summary",
    ]
    for k in required:
        if k not in d:
            raise RuntimeError(f"{path.name}: missing required mask report field {k!r}")
    if d.get("schema_version") != 1 or d.get("report_type") != "vlm_m6_mask_decoder_validation":
        raise RuntimeError(f"{path.name}: unexpected mask report type/schema")
    if list(d.get("levels") or []) != ["M6"]:
        raise RuntimeError(f"{path.name}: levels {d.get('levels')} != ['M6']")
    if d.get("threshold_version") != C.MASK_DECODER_THRESHOLD_VERSION:
        raise RuntimeError(f"{path.name}: mask threshold_version mismatch")
    if d.get("thresholds") != C.MASK_DECODER_THRESHOLDS:
        raise RuntimeError(f"{path.name}: mask thresholds mismatch")
    if d.get("variant") != "fp32" or d.get("precision") != "fp32":
        raise RuntimeError(f"{path.name}: mask decoder must be fp32")
    if d.get("model_id") != C.MODEL_ID or d.get("model_commit") != C.MODEL_COMMIT:
        raise RuntimeError(f"{path.name}: model id/commit mismatch")
    if d.get("model_revision") != f"{C.MODEL_ID}@{C.MODEL_COMMIT}":
        raise RuntimeError(f"{path.name}: model_revision mismatch")
    if d.get("model_weights_sha256") != C.SOURCE_FILES["model.safetensors"]:
        raise RuntimeError(f"{path.name}: model weights hash mismatch")
    if d.get("mask_decoder_weights_sha256") != C.SOURCE_FILES["mask_decoder.pt"]:
        raise RuntimeError(f"{path.name}: mask decoder weights hash mismatch")
    if d.get("tokenizer_hashes", {}).get("tokenizer.json") != C.SOURCE_FILES["tokenizer.json"]:
        raise RuntimeError(f"{path.name}: tokenizer hash mismatch")
    if d.get("processor_hashes", {}).get("processor_config.json") != C.SOURCE_FILES["processor_config.json"]:
        raise RuntimeError(f"{path.name}: processor hash mismatch")
    if d.get("exporter_version") != C.EXPORTER_VERSION:
        raise RuntimeError(f"{path.name}: exporter_version mismatch")
    if int(d.get("graph_contract_version", -1)) != C.GRAPH_CONTRACT_VERSION:
        raise RuntimeError(f"{path.name}: graph_contract_version mismatch")
    if d.get("execution_provider") != "CPUExecutionProvider":
        raise RuntimeError(f"{path.name}: unexpected execution provider")
    if d.get("cpu_mem_arena_disabled") is not True or d.get("cpu_mem_pattern_disabled") is not True:
        raise RuntimeError(f"{path.name}: mask decoder session flags not recorded")
    if not d.get("sample_ids"):
        raise RuntimeError(f"{path.name}: empty sample_ids")
    cases = d.get("cases") or {}
    if not cases or not all(c.get("pass") is True for c in cases.values()):
        raise RuntimeError(f"{path.name}: one or more mask parity cases failed")
    if (d.get("summary") or {}).get("pass") is not True:
        raise RuntimeError(f"{path.name}: mask summary pass is not True")
    if d.get("pass") is not True:
        raise RuntimeError(f"{path.name}: validation pass is not True")
    return d


def validate_report(path: Path, expected_levels: list[str], precision: str = "fp32") -> dict[str, Any]:
    d = C.load_json(path)
    for k in needed_report_keys(expected_levels):
        if k not in d:
            raise RuntimeError(f"{path.name}: missing required report field {k!r}")
    if d.get("schema_version") != 1 or d.get("report_type") != "vlm_m1_validation":
        raise RuntimeError(f"{path.name}: unexpected report type/schema")
    if list(d.get("levels") or []) != expected_levels:
        raise RuntimeError(f"{path.name}: levels {d.get('levels')} != {expected_levels}")
    th = C.thresholds_for(precision)
    if d.get("threshold_version") != th["threshold_version"]:
        raise RuntimeError(f"{path.name}: threshold_version mismatch")
    if d.get("precision") != precision:
        raise RuntimeError(f"{path.name}: precision {d.get('precision')!r} != {precision!r}")
    if precision != "fp32" and d.get("variant") != precision:
        raise RuntimeError(f"{path.name}: variant {d.get('variant')!r} != {precision!r}")
    if d.get("model_id") != C.MODEL_ID or d.get("model_commit") != C.MODEL_COMMIT:
        raise RuntimeError(f"{path.name}: model id/commit mismatch")
    if d.get("model_revision") != f"{C.MODEL_ID}@{C.MODEL_COMMIT}":
        raise RuntimeError(f"{path.name}: model_revision mismatch")
    if d.get("model_weights_sha256") != C.SOURCE_FILES["model.safetensors"]:
        raise RuntimeError(f"{path.name}: weights hash mismatch")
    if d.get("tokenizer_hashes", {}).get("tokenizer.json") != C.SOURCE_FILES["tokenizer.json"]:
        raise RuntimeError(f"{path.name}: tokenizer hash mismatch")
    if d.get("processor_hashes", {}).get("processor_config.json") != C.SOURCE_FILES["processor_config.json"]:
        raise RuntimeError(f"{path.name}: processor hash mismatch")
    if d.get("exporter_version") != C.EXPORTER_VERSION:
        raise RuntimeError(f"{path.name}: exporter_version mismatch")
    if int(d.get("graph_contract_version", -1)) != C.GRAPH_CONTRACT_VERSION:
        raise RuntimeError(f"{path.name}: graph_contract_version mismatch")
    if d.get("execution_provider") != "CPUExecutionProvider":
        raise RuntimeError(f"{path.name}: unexpected execution provider")
    if not d.get("sample_ids"):
        raise RuntimeError(f"{path.name}: empty sample_ids")
    if d.get("pass") is not True:
        raise RuntimeError(f"{path.name}: validation pass is not True")
    return d


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Copy immutable front-end files + reports + export record into artifact.
    for fname in ROOT_COPY_FILES:
        copy_if_needed(C.SOURCE_DIR / fname, ARTIFACT_ROOT / fname)

    report_summaries: dict[str, Any] = {}
    for key, (src_name, dst_name, levels, precision) in REPORT_MAP.items():
        src_path = C.OUTPUT_DIR / src_name
        validate_report(src_path, levels, precision)
        dst_path = ARTIFACT_ROOT / dst_name
        copy_if_needed(src_path, dst_path)
        # validate the copied bytes too (same hash)
        validate_report(dst_path, levels, precision)
        report_summaries[key] = {
            "path": dst_name,
            **file_meta(dst_path),
            "levels": levels,
            "precision": precision,
            "pass": True,
            "threshold_version": C.thresholds_for(precision)["threshold_version"],
            "script": C.load_json(dst_path)["script"],
        }
    export_records: dict[str, Any] = {}
    export_dsts: dict[str, Path] = {}
    for precision, src_name, dst_name in EXPORT_RECORDS:
        src_path = C.OUTPUT_DIR / src_name
        if not src_path.is_file():
            raise FileNotFoundError(f"missing export record: {src_path}")
        dst_path = ARTIFACT_ROOT / dst_name
        copy_if_needed(src_path, dst_path)
        export_records[precision] = C.load_json(dst_path)
        export_dsts[precision] = dst_path
        rec_precision = export_records[precision].get("precision", "fp32")
        if rec_precision != precision:
            raise RuntimeError(f"export record {dst_name}: precision {rec_precision!r} != {precision!r}")
        want_act = "float32" if precision == "fp32" else "float16"
        if export_records[precision].get("activation_dtype", want_act) != want_act:
            raise RuntimeError(f"export record {dst_name}: activation_dtype mismatch")
        if export_records[precision].get("exporter_version") != C.EXPORTER_VERSION:
            raise RuntimeError(f"export record {dst_name}: exporter_version mismatch")
        if export_records[precision].get("graph_contract_version") != C.GRAPH_CONTRACT_VERSION:
            raise RuntimeError(f"export record {dst_name}: graph_contract_version mismatch")

    # 2. Verify graph files exist and derive manifest-safe relative entries.
    graph_entries = {}
    for rel in GRAPH_FILES:
        p = ARTIFACT_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing graph artifact file: {p}")
        graph_entries[rel] = file_meta(p)
    for precision, export_record in export_records.items():
        for graph, rec_name in GRAPH_RECORD_NAMES.items():
            rel = f"{precision}/{graph}.onnx"
            rec = export_record["graphs"].get(rec_name)
            if rec is None:
                raise RuntimeError(f"export record {precision} missing graph {rel}")
            if rec["sha256"] != graph_entries[rel]["sha256"]:
                raise RuntimeError(f"graph sha mismatch vs export record: {rel}")
            blob = rel + ".data"
            if blob in graph_entries and rec.get("blob_sha256") != graph_entries[blob]["sha256"]:
                raise RuntimeError(f"blob sha mismatch vs export record: {blob}")

    # 3. Assemble file reference manifest (path -> sha256/bytes) for startup checks.
    files: dict[str, Any] = {}
    for fname in ROOT_COPY_FILES:
        files[fname] = file_meta(ARTIFACT_ROOT / fname)
    for rel in GRAPH_FILES:
        files[rel] = graph_entries[rel]
    mask_report_src = C.M6_OUTPUT_DIR / MASK_REPORT_SRC
    mask_report = validate_mask_report(mask_report_src)
    mask_report_dst = ARTIFACT_ROOT / MASK_REPORT_DST
    copy_if_needed(mask_report_src, mask_report_dst)
    validate_mask_report(mask_report_dst)
    mgraph = mask_report["graph"]
    for rel, sha_key in (("fp32/mask_decoder.onnx", "sha256"),
                         ("fp32/mask_decoder.onnx.data", "data_sha256")):
        if mgraph.get(sha_key) != graph_entries[rel]["sha256"]:
            raise RuntimeError(f"mask report graph hash mismatch: {rel}")
    report_summaries["mask_decoder_fp32"] = {
        "path": MASK_REPORT_DST,
        **file_meta(mask_report_dst),
        "levels": ["M6"],
        "precision": "fp32",
        "pass": True,
        "threshold_version": C.MASK_DECODER_THRESHOLD_VERSION,
        "script": mask_report["script"],
        "summary": mask_report["summary"],
    }

    mask_record_src = C.M6_OUTPUT_DIR / MASK_EXPORT_SRC
    if not mask_record_src.is_file():
        raise FileNotFoundError(f"missing mask decoder export record: {mask_record_src}")
    mask_record_dst = ARTIFACT_ROOT / MASK_EXPORT_SRC
    copy_if_needed(mask_record_src, mask_record_dst)
    mask_record = C.load_json(mask_record_dst)
    if mask_record.get("precision") != "fp32" or mask_record.get("activation_dtype") != "float32":
        raise RuntimeError("mask export record must be fp32/float32")
    if mask_record.get("exporter_version") != C.EXPORTER_VERSION:
        raise RuntimeError("mask export record exporter_version mismatch")
    if mask_record.get("graph_contract_version") != C.GRAPH_CONTRACT_VERSION:
        raise RuntimeError("mask export record graph_contract_version mismatch")
    if (mask_record.get("sources") or {}).get("mask_decoder.pt", {}).get("sha256") != C.SOURCE_FILES["mask_decoder.pt"]:
        raise RuntimeError("mask export record source hash mismatch")
    mask_rec_graph = (mask_record.get("graphs") or {}).get("mask_decoder") or {}
    if mask_rec_graph.get("sha256") != graph_entries["fp32/mask_decoder.onnx"]["sha256"]:
        raise RuntimeError("mask export record onnx sha mismatch")
    if mask_rec_graph.get("blob_sha256") != graph_entries["fp32/mask_decoder.onnx.data"]["sha256"]:
        raise RuntimeError("mask export record data sha mismatch")
    if mask_rec_graph.get("bytes") != graph_entries["fp32/mask_decoder.onnx"]["bytes"]:
        raise RuntimeError("mask export record onnx size mismatch")
    if mask_rec_graph.get("blob_bytes") != graph_entries["fp32/mask_decoder.onnx.data"]["bytes"]:
        raise RuntimeError("mask export record data size mismatch")

    for precision, _, dst_name in EXPORT_RECORDS:
        files[dst_name] = file_meta(export_dsts[precision])
    files[MASK_EXPORT_SRC] = file_meta(mask_record_dst)
    for info in report_summaries.values():
        files[info["path"]] = {"sha256": info["sha256"], "bytes": info["bytes"]}

    source_files: dict[str, Any] = {}
    allow_missing_weights = os.environ.get("RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS") == "1"
    for fname in C.SOURCE_FILES:
        source_path = C.SOURCE_DIR / fname
        expected = C.SOURCE_FILES[fname]
        if not source_path.exists() and fname == "model.safetensors" and allow_missing_weights:
            source_files[fname] = {
                "sha256": expected,
                "bytes": None,
                "hf_blob_id": C.HF_BLOB_IDS.get(fname),
                "present": False,
                "provenance": "frozen constant; local source weights unavailable",
            }
            continue
        actual = C.sha256_file(source_path)
        if actual != expected:
            raise RuntimeError(f"source hash mismatch: {fname}")
        source_files[fname] = {
            "sha256": actual,
            "bytes": source_path.stat().st_size,
            "hf_blob_id": C.HF_BLOB_IDS.get(fname),
            "present": True,
        }

    # 4. Build manifest (RMP 1.0 base + vlm schema_version 1 extension).
    manifest: dict[str, Any] = {
        "format_version": "1.0",
        "model_type": "vlm",
        "model_version": "1.0.0",
        "task": "vlm",
        "runtime": "onnxruntime",
        "input_size": [],
        "sub_models": {
            "vision": "fp32/vision.onnx",
            "embed_tokens": "fp32/embed_tokens.onnx",
            "decoder": "fp32/decoder.onnx",
            "mask_decoder": "fp32/mask_decoder.onnx",
        },
        "params": {
            "precision": "fp32",
            "max_text_len": 8192,
            "max_new_tokens": 4096,
            "min_pixels": 16384,
            "max_pixels": 2073600,
            "threshold_version": C.THRESHOLD_VERSION,
        },
        "vlm": {
            "schema_version": C.VLM_SCHEMA_VERSION,
            "model_family": "wevisone-vl",
            "model_revision": f"{C.MODEL_ID}@{C.MODEL_COMMIT}",
            "weights_sha256": C.SOURCE_FILES["model.safetensors"],
            "graph_contract_version": C.GRAPH_CONTRACT_VERSION,
            "exporter_version": C.EXPORTER_VERSION,
            "git_head": C.git_head(),
            "quantization": {
                "active_variant": "fp32",
                "variants": {
                    "fp32": {
                        "profile": "fp32",
                        "weight_dtype": "float32",
                        "activation_dtype": "float32",
                        "quantized": False,
                        "verified": True,
                        "validation_report": report_summaries["L5_e2e"]["path"],
                    },
                    "fp16": {
                        "profile": "fp16",
                        "weight_dtype": "float16",
                        "activation_dtype": "float16",
                        "quantized": False,
                        "verified": True,
                        "verified_execution_providers": ["cpu", "cuda"],
                        "validation_report": report_summaries["fp16_L5_e2e"]["path"],
                    },
                },
            },
            "runtime_compat": {
                "min_ort_version": "1.32.0",
                "ort_api_version": 32,
                "platforms": ["windows-x64"],
                "eps_verified": ["cpu", "cuda"],
                "eps_m0_probe_verified": ["cuda"],
                "eps_intended": ["cuda", "cpu"],
                "strict_ep_fallback_disabled": True,
                "ep_notes": (
                    "M1 L1-L5 numerical validation ran on CPUExecutionProvider because the "
                    "Python onnxruntime==1.32.0 wheel exposes only Azure/CPU EP. M0 Go probe "
                    "verified CUDA provider-library registration, GetEpDevices, strict "
                    "SessionOptions (disable_cpu_ep_fallback=1) and CUDA execution of the "
                    "embed graph. M3 Go runtime verified the full three-graph CUDA pipeline "
                    "(vision+decoder CUDA, embed CPU, IEEE FP32 with use_tf32=0, strict EP "
                    "fail-closed) against every M1 golden generation case and the <OBJ> "
                    "pre-norm hidden parity check, so 'cuda' is now listed in eps_verified "
                    "for the separate-embedding FP32 runtime. M4 added the FP16 "
                    "container variant (same graph contract, float16 weights and "
                    "activations with FP32 accumulation in norms/softmax): Python "
                    "ORT CPU validation passed L1-L5 with greedy exact match on all "
                    "9 golden generation cases, and M4 Go tests verified the FP16 "
                    "variant on both CPU and CUDA providers. FP32 remains the "
                    "active_variant baseline for backward-compatible defaults; GPU "
                    "production deployments should set Config.Variant=\"fp16\"."
                ),
            },
            "safety": {
                "max_image_pixels": C.SAFETY_MAX_IMAGE_PIXELS,
                "max_visual_tokens": C.SAFETY_MAX_VISUAL_TOKENS,
                "max_text_len": C.SAFETY_MAX_TEXT_LEN,
                "max_new_tokens": C.SAFETY_MAX_NEW_TOKENS,
            },
            "capabilities": {
                "tasks": ["detection", "segmentation", "ocr"],
                "task_evidence": {
                    "detection": [
                        "square_1to1_1obj",
                        "wide_2obj_640x320",
                        "tall_1obj_320x640",
                        "extreme_wide_1024x96",
                        "blank_empty_320x192",
                        "multi_5obj_480x480",
                        "no_match_unicorn_384x384",
                    ],
                    "segmentation": ["seg_square_1obj"],
                    "ocr": ["ocr_chinese_512x256"],
                },
                "max_text_len": 8192,
                "single_image_only": True,
                "video": False,
                "multi_turn": False,
                "mask_decoder": True,
                "object_hidden_pre_norm": True,
                "verified_precisions": ["fp32", "fp16"],
                "graph_layouts": ["separate-embedding"],
            },
            "text": {
                "hidden_size": 2048,
                "num_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 152680,
                "tie_word_embeddings": False,
                "rms_norm_eps": 1e-06,
                "rope_theta": 5000000,
                "eos_token_ids": [151645, 151643],
                "pad_token_id": 151643,
                "image_token_id": 151655,
                "video_token_id": 151656,
                "vision_start_token_id": 151652,
                "vision_end_token_id": 151653,
                "obj_token_id": 152678,
                "box_open_token_id": 152672,
                "box_close_token_id": 152673,
                "ref_open_token_id": 152670,
                "ref_close_token_id": 152671,
                "mrope_section": [24, 20, 20],
                "mrope_interleaved": True,
            },
            "vision": {
                "patch_size": 16,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "depth": 24,
                "num_heads": 16,
                "out_hidden_size": 2048,
                "num_position_embeddings": 2304,
                "hidden_act": "gelu_pytorch_tanh",
                "deepstack_visual_indexes": [5, 11, 17],
                "deepstack_inject_decoder_layers": [0, 1, 2],
                "premerge_feature_layers": [5, 11, 17, 23],
            },
            "mask_decoder": {
                "graph": "fp32/mask_decoder.onnx",
                "blob": "fp32/mask_decoder.onnx.data",
                "precision": "fp32",
                "weights_sha256": C.SOURCE_FILES["mask_decoder.pt"],
                "seg_token_id": 152678,
                "spatial_merge_size": 2,
                "cnn_image_size": 1024,
                "vision_feature_layers": [5, 11, 17, 23],
                "hidden_dim": 192,
                "mask_feature_dim": 64,
                "num_fourier_freqs": 32,
                "cpu_mem_arena": False,
                "cpu_mem_pattern": False,
                "threshold_version": C.MASK_DECODER_THRESHOLD_VERSION,
                "validation_report": MASK_REPORT_DST,
                "export_record": MASK_EXPORT_SRC,
            },
            "image_processor": {
                "type": "Qwen2VLImageProcessor",
                "min_pixels": 16384,
                "max_pixels": 2073600,
                "rescale_factor": 0.00392156862745098,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "resample": "bicubic",
                "resample_pillow_code": 3,
                "patch_size": 16,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "smart_resize_factor": 32,
                "patch_layout": "block_y_block_x_intra_y_intra_x",
                "processor_config_min_pixels": 65536,
                "processor_config_max_pixels": 16777216,
                "min_max_pixels_note": (
                    "min_pixels/max_pixels follow official wevisone_vl engine defaults "
                    "(16384/2073600), overriding processor_config shortest/longest edge."
                ),
            },
            "generation": {
                "max_new_tokens": 4096,
                "temperature": 0.0,
                "top_p": 0.95,
                "top_k": 50,
                "repetition_penalty": 1.05,
                "stop_token_ids": [151645],
                "eos_token_ids": [151645, 151643],
                "pad_token_id": 151643,
                "do_sample": False,
                "sampling_rule": (
                    "temperature=0 greedy; transformers applies TopK/TopP/Temperature "
                    "warpers only when do_sample=True (no RNG); repetition_penalty is "
                    "applied before argmax"
                ),
                "m1_golden_settings": {
                    "do_sample": False,
                    "max_new_tokens": 96,
                    "repetition_penalty": 1.05,
                    "eos_token_ids": [151645, 151643],
                    "top_k_top_p_warpers_applied": False,
                },
            },
            "graphs": {
                "embedding_mode": "separate",
                "opset": 21,
                "ir_version": 10,
                "external_data": True,
                "variants": {
                    "fp32": {
                        "vision": "fp32/vision.onnx",
                        "embed": "fp32/embed_tokens.onnx",
                        "decoder": "fp32/decoder.onnx",
                    },
                    "fp16": {
                        "vision": "fp16/vision.onnx",
                        "embed": "fp16/embed_tokens.onnx",
                        "decoder": "fp16/decoder.onnx",
                    },
                },
                "debug_graphs_location": (
                    "<evidence_workdir>/debug_graphs (fp32) and "
                    "<evidence_workdir>/debug_graphs_fp16 (fp16, hardlinked blobs; not shipped)"
                ),
            },
            "tokenizer": {
                "tokenizer_file": "tokenizer.json",
                "tokenizer_config": "tokenizer_config.json",
                "chat_template": "chat_template.jinja",
                "normalizer": "NFC",
                "pre_tokenizer_regex": (
                    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
                    "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                ),
                "parity_report": "doc/vlm_m0_report.md (tokenizers==0.22.2, 0 mismatch)",
                "sha256": C.SOURCE_FILES["tokenizer.json"],
            },
            "processor": {
                "processor_config": "processor_config.json",
                "type": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessor",
                "sha256": C.SOURCE_FILES["processor_config.json"],
            },
            "source_files": source_files,
            "validation": {
                "threshold_version": C.THRESHOLD_VERSION,
                "threshold_adrs": list(C.THRESHOLDS["threshold_adrs"]),
                "variant_threshold_versions": {
                    "fp32": C.THRESHOLD_VERSION,
                    "fp16": C.FP16_THRESHOLD_VERSION,
                },
                "mask_decoder_threshold_version": C.MASK_DECODER_THRESHOLD_VERSION,
                "reports": report_summaries,
            },
            "files": files,
        },
    }

    out_path = ARTIFACT_ROOT / "manifest.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)

    # 5. Post-write verification: parse and re-hash every declared file.
    loaded = C.load_json(out_path)
    assert loaded["format_version"] == "1.0"
    assert loaded["vlm"]["schema_version"] == 1
    assert loaded["vlm"]["graph_contract_version"] == C.GRAPH_CONTRACT_VERSION
    assert loaded["vlm"]["capabilities"]["verified_precisions"] == ["fp32", "fp16"]
    assert loaded["vlm"]["capabilities"]["mask_decoder"] is True
    assert loaded["sub_models"]["mask_decoder"] == "fp32/mask_decoder.onnx"
    assert "fp16" in loaded["vlm"]["quantization"]["variants"]
    assert loaded["vlm"]["graphs"]["variants"]["fp16"]["vision"] == "fp16/vision.onnx"
    assert loaded["vlm"]["runtime_compat"]["eps_verified"] == ["cpu", "cuda"]
    for rel, meta in loaded["vlm"]["files"].items():
        p = ARTIFACT_ROOT / rel
        if not p.is_file():
            raise RuntimeError(f"manifest declared file missing: {rel}")
        if C.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
            raise RuntimeError(f"manifest file hash/size mismatch: {rel}")
    print(
        json.dumps(
            {
                "manifest": str(out_path),
                "manifest_sha256": C.sha256_file(out_path),
                "declared_files": len(loaded["vlm"]["files"]),
                "artifact_root": str(ARTIFACT_ROOT),
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
