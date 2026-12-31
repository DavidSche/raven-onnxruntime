#!/usr/bin/env python3
"""Assemble the standalone Qwen3-VL-4B artifact metadata and manifest.json.

Phase 34 keeps the frozen WeVisOne-VL-2B artifact untouched: this script only
writes files under the separate ``models/vlm/qwen3-vl-4b-onnx`` directory. It
re-verifies the self-exported FP16 graphs, the frozen validation report and
its tool hashes, then writes manifest.json atomically.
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

import spec

TOOLS_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = spec.REPO / "tools" / "vlm_m34" / "out"
REPORT_NAME = "validation-report-fp16-L5-e2e.json"
REPORT_SCHEMA = "m34-qwen3vl-4b-validation-report-v1"
REPORT_TYPE = "vlm_m34_qwen3vl_4b_validation"
ROOT_COPY_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "generation_config.json",
]
GRAPH_FILES = [
    f"fp16/{name}.onnx{ext}"
    for name in ("vision", "embed_tokens", "decoder")
    for ext in ("", ".data")
]


def copy_if_needed(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if dst.stat().st_size == src.stat().st_size and spec.sha256_file(dst) == spec.sha256_file(src):
            return
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def file_meta(path: Path) -> dict[str, Any]:
    return {"sha256": spec.sha256_file(path), "bytes": path.stat().st_size}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_root_files(root: Path) -> None:
    """Check copied metadata against the pinned upstream source hashes."""
    required = set(ROOT_COPY_FILES)
    missing = [name for name in ROOT_COPY_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"artifact root metadata missing: {missing}")
    for name in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                 "chat_template.json", "generation_config.json"):
        expected = spec.SOURCE_FILES[name]["sha256"]
        actual = spec.sha256_file(root / name)
        if actual != expected:
            raise RuntimeError(f"artifact {name} sha256 {actual} != pinned source {expected}")
    if spec.sha256_file(root / "processor_config.json") != spec.sha256_file(root / "preprocessor_config.json"):
        raise RuntimeError("processor_config.json must be a byte copy of preprocessor_config.json")
    cfg = load_json(root / "config.json")
    if cfg.get("pad_token_id") != spec.PAD_TOKEN_ID:
        raise RuntimeError(f"config.json pad_token_id={cfg.get('pad_token_id')} != {spec.PAD_TOKEN_ID}")
    if cfg.get("bos_token_id") != spec.PAD_TOKEN_ID:
        raise RuntimeError(f"config.json bos_token_id={cfg.get('bos_token_id')} != {spec.PAD_TOKEN_ID}")
    if cfg.get("model_type") != "qwen3_vl" or cfg.get("architectures") != ["Qwen3VLForConditionalGeneration"]:
        raise RuntimeError("config.json architecture/model_type mismatch")
    tmpl = load_json(root / "chat_template.json")["chat_template"]
    rendered = (root / "chat_template.jinja").read_text(encoding="utf-8")
    if rendered != tmpl:
        raise RuntimeError("chat_template.jinja is not the rendered chat_template.json string")
    if ROOT_COPY_FILES != list(dict.fromkeys(ROOT_COPY_FILES)):
        raise RuntimeError("duplicate ROOT_COPY_FILES entry")


def validate_export_record(root: Path, graphs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rec_path = root / "export_record_fp16.json"
    if not rec_path.is_file():
        raise FileNotFoundError(f"missing export record: {rec_path}")
    rec = load_json(rec_path)
    if rec.get("schema") != "m34-qwen3vl-4b-export-v1":
        raise RuntimeError(f"unexpected export record schema: {rec.get('schema')}")
    if rec.get("precision") != "fp16" or rec.get("weight_dtype") != "float16":
        raise RuntimeError("export record must be fp16/float16")
    if rec.get("model_id") != spec.MODEL_ID or rec.get("model_revision") != spec.MODEL_REVISION_FULL:
        raise RuntimeError("export record model id/revision mismatch")
    if rec.get("model_family") != spec.MODEL_FAMILY:
        raise RuntimeError("export record model_family mismatch")
    if int(rec.get("graph_contract_version", -1)) != spec.GRAPH_CONTRACT_VERSION:
        raise RuntimeError("export record graph_contract_version mismatch")
    if rec.get("exporter_version") != spec.EXPORTER_VERSION:
        raise RuntimeError("export record exporter_version mismatch")
    if rec.get("weights_sha256") != spec.combined_weights_sha256(rec["source_files"]):
        raise RuntimeError("export record weights_sha256 does not match shard hashes")
    for name, expected in spec.SOURCE_FILES.items():
        got = (rec.get("source_files") or {}).get(name) or {}
        if got.get("sha256") != expected["sha256"] or got.get("bytes") != expected["bytes"]:
            raise RuntimeError(f"export record source hash/size mismatch: {name}")
    for graph, rec_name in (("vision", "vision"), ("embed_tokens", "embed_tokens"), ("decoder", "decoder")):
        g = (rec.get("graphs") or {}).get(rec_name)
        if not g:
            raise RuntimeError(f"export record missing graph {rec_name}")
        rel = f"fp16/{graph}.onnx"
        if g.get("path") != rel:
            raise RuntimeError(f"export record graph path {g.get('path')} != {rel}")
        if g.get("sha256") != graphs[rel]["sha256"] or g.get("bytes") != graphs[rel]["bytes"]:
            raise RuntimeError(f"export record onnx mismatch: {rel}")
        blob = rel + ".data"
        if g.get("blob_sha256") != graphs[blob]["sha256"] or g.get("blob_bytes") != graphs[blob]["bytes"]:
            raise RuntimeError(f"export record blob mismatch: {blob}")
    return rec


def validate_report(report: dict[str, Any], root: Path, export_rec: dict[str, Any]) -> None:
    required = [
        "schema", "report_type", "levels", "level_pass", "pass", "threshold_version",
        "thresholds", "precision", "expected_dtype", "reference_precision",
        "reference_method", "reference_device", "execution_provider",
        "onnxruntime_version", "model_id", "model_revision", "model_family",
        "graph_contract_version", "exporter_version", "git_head",
        "git_worktree_dirty", "tool_hashes", "source_export_record_sha256",
        "weights_sha256", "source_files", "debug_record", "fixture_report",
        "stages", "limitations", "generated_at",
    ]
    missing = [k for k in required if k not in report]
    if missing:
        raise RuntimeError(f"validation report missing fields: {missing}")
    if report["schema"] != REPORT_SCHEMA or report["report_type"] != REPORT_TYPE:
        raise RuntimeError("validation report schema/report_type mismatch")
    if report["levels"] != ["L1", "L2", "L3", "L4", "L5"]:
        raise RuntimeError(f"validation report levels={report['levels']}")
    if report["pass"] is not True or not all(report["level_pass"].get(lv) is True for lv in report["levels"]):
        raise RuntimeError("validation report did not pass all L1-L5 levels")
    if report["threshold_version"] != spec.THRESHOLD_VERSION:
        raise RuntimeError("validation report threshold_version mismatch")
    if report["precision"] != "fp16" or report["expected_dtype"] != "float16" or report["reference_precision"] != "fp32":
        raise RuntimeError("validation report precision/dtype mismatch")
    if report["model_id"] != spec.MODEL_ID or report["model_revision"] != spec.MODEL_REVISION_FULL:
        raise RuntimeError("validation report model id/revision mismatch")
    if report["model_family"] != spec.MODEL_FAMILY:
        raise RuntimeError("validation report model_family mismatch")
    if int(report["graph_contract_version"]) != spec.GRAPH_CONTRACT_VERSION:
        raise RuntimeError("validation report graph_contract_version mismatch")
    if report["exporter_version"] != spec.EXPORTER_VERSION:
        raise RuntimeError("validation report exporter_version mismatch")
    if report["execution_provider"] != "CPUExecutionProvider" or report["onnxruntime_version"] != "1.32.0":
        raise RuntimeError("validation report EP/ORT version mismatch")
    if report["weights_sha256"] != export_rec["weights_sha256"]:
        raise RuntimeError("validation report weights_sha256 disagrees with export record")
    if report["source_export_record_sha256"] != spec.sha256_file(root / "export_record_fp16.json"):
        raise RuntimeError("validation report source_export_record_sha256 mismatch")
    for name, expected in spec.SOURCE_FILES.items():
        got = (report.get("source_files") or {}).get(name) or {}
        if got.get("sha256") != expected["sha256"] or got.get("bytes") != expected["bytes"]:
            raise RuntimeError(f"validation report source hash/size mismatch: {name}")
    tool_hashes = report.get("tool_hashes") or {}
    for name in ("spec.py", "01_export_onnx.py", "reference4b.py", "02_build_debug.py",
                 "build_decoder_4b.py", "03_validate.py"):
        path = TOOLS_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing tool file referenced by report: {path}")
        if tool_hashes.get(name) != spec.sha256_file(path):
            raise RuntimeError(f"validation report tool_hashes mismatch: {name}")
    stages = report["stages"]
    if not (stages["vision"]["L1"]["pass"] and stages["vision"]["L2"]["pass"]):
        raise RuntimeError("vision stage did not pass")
    dec = stages["decoder"]
    if not (dec["L1_decoder_debug"]["pass"] and dec["L3"]["pass"] and dec["L4"]["pass"]):
        raise RuntimeError("decoder stage did not pass")
    e2e = stages["e2e"]
    if e2e.get("pass") is not True or e2e.get("greedy_exact") != 1.0:
        raise RuntimeError("e2e stage did not pass greedy parity")
    if len(e2e.get("ort_tokens") or []) != 3 or len(e2e.get("reference_tokens") or []) != 3:
        raise RuntimeError("e2e stage must record 3 greedy tokens")
    for a, b, rec in zip(e2e["ort_tokens"], e2e["reference_tokens"], e2e["step_records"]):
        if a != b or rec.get("match") is not True:
            raise RuntimeError("e2e token mismatch in frozen report")
    if not report["limitations"]:
        raise RuntimeError("validation report limitations must be documented")


def main() -> int:
    t0 = time.time()
    root = spec.ARTIFACT_ROOT
    root.mkdir(parents=True, exist_ok=True)

    # 1. Copy/verify upstream metadata + normalized aliases in the artifact.
    validate_root_files(root)

    # 2. Verify graph files and bind them to the export record.
    graphs: dict[str, dict[str, Any]] = {}
    for rel in GRAPH_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing graph artifact: {p}")
        graphs[rel] = file_meta(p)
    export_rec = validate_export_record(root, graphs)

    # 3. Copy and validate the frozen L1-L5 report into the artifact root.
    report_src = OUTPUT_DIR / REPORT_NAME
    if not report_src.is_file():
        raise FileNotFoundError(f"missing frozen validation report: {report_src}")
    report = load_json(report_src)
    validate_report(report, root, export_rec)
    report_dst = root / REPORT_NAME
    copy_if_needed(report_src, report_dst)
    if spec.sha256_file(report_dst) != spec.sha256_file(report_src):
        raise RuntimeError("copied validation report hash mismatch")
    validate_report(load_json(report_dst), root, export_rec)

    # 4. Assemble the vlm.files table (all declared files are verified).
    files: dict[str, dict[str, Any]] = {}
    for name in ROOT_COPY_FILES:
        files[name] = file_meta(root / name)
    for rel, meta in graphs.items():
        files[rel] = meta
    for name in ("export_record_fp16.json", REPORT_NAME, "debug_record_fp16.json"):
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(f"missing artifact evidence file: {p}")
        files[name] = file_meta(p)

    source_files = {name: dict(rec) for name, rec in export_rec["source_files"].items()}
    report_summary = {
        "path": REPORT_NAME,
        **file_meta(report_dst),
        "levels": ["L1", "L2", "L3", "L4", "L5"],
        "precision": "fp16",
        "pass": True,
        "threshold_version": spec.THRESHOLD_VERSION,
        "script": "tools/vlm_m34/qwen3vl4b/03_validate.py",
        "schema": REPORT_SCHEMA,
        "report_type": REPORT_TYPE,
        "source_export_record_sha256": report["source_export_record_sha256"],
        "execution_provider": report["execution_provider"],
        "onnxruntime_version": report["onnxruntime_version"],
        "generated_at": report["generated_at"],
        "e2e_greedy_exact": report["stages"]["e2e"]["greedy_exact"],
        "e2e_steps": report["stages"]["e2e"]["steps"],
    }

    manifest: dict[str, Any] = {
        "format_version": spec.FORMAT_VERSION,
        "model_type": spec.MODEL_TYPE,
        "model_version": "1.0.0",
        "task": "vlm",
        "runtime": "onnxruntime",
        "input_size": [],
        "sub_models": {
            "vision": "fp16/vision.onnx",
            "embed_tokens": "fp16/embed_tokens.onnx",
            "decoder": "fp16/decoder.onnx",
        },
        "params": {
            "precision": "fp16",
            "max_text_len": spec.MAX_TEXT_LEN,
            "max_new_tokens": spec.MAX_NEW_TOKENS,
            "min_pixels": spec.MIN_PIXELS,
            "max_pixels": spec.MAX_PIXELS,
            "threshold_version": spec.THRESHOLD_VERSION,
        },
        "vlm": {
            "schema_version": spec.VLM_SCHEMA_VERSION,
            "model_family": spec.MODEL_FAMILY,
            "model_revision": spec.MODEL_REVISION_FULL,
            "weights_sha256": export_rec["weights_sha256"],
            "graph_contract_version": spec.GRAPH_CONTRACT_VERSION,
            "exporter_version": spec.EXPORTER_VERSION,
            "git_head": export_rec["git_head"],
            "quantization": {
                "active_variant": "fp16",
                "variants": {
                    "fp16": {
                        "profile": "fp16",
                        "weight_dtype": "float16",
                        "activation_dtype": "float16",
                        "quantized": False,
                        "verified": True,
                        "verified_execution_providers": ["cpu"],
                        "validation_report": REPORT_NAME,
                    },
                },
            },
            "runtime_compat": {
                "min_ort_version": "1.32.0",
                "ort_api_version": 32,
                "platforms": ["windows-x64"],
                "eps_verified": ["cpu"],
                "eps_m0_probe_verified": [],
                "eps_intended": ["cuda", "cpu"],
                "strict_ep_fallback_disabled": True,
                "ep_notes": (
                    "Phase 34 validation ran the self-exported Qwen3-VL-4B FP16 "
                    "graphs on CPUExecutionProvider with onnxruntime==1.32.0 "
                    "(L1-L5 pass; L5 is 3-step greedy parity on one 64x96 fixture). "
                    "CUDA execution of this artifact has not been validated; "
                    "eps_verified therefore lists only cpu."
                ),
            },
            "safety": {
                "max_image_pixels": spec.SAFETY_MAX_IMAGE_PIXELS,
                "max_visual_tokens": spec.SAFETY_MAX_VISUAL_TOKENS,
                "max_text_len": spec.MAX_TEXT_LEN,
                "max_new_tokens": spec.MAX_NEW_TOKENS,
            },
            "capabilities": {
                "tasks": ["image_qa"],
                "task_evidence": {
                    "image_qa": ["small_96x64_e2e_greedy_3_tokens"],
                },
                "max_text_len": spec.MAX_TEXT_LEN,
                "single_image_only": True,
                "video": False,
                "multi_turn": False,
                "mask_decoder": False,
                "object_hidden_pre_norm": False,
                "verified_precisions": ["fp16"],
                "graph_layouts": ["separate-embedding"],
            },
            "text": {
                "hidden_size": spec.T_HIDDEN,
                "num_layers": spec.T_LAYERS,
                "num_attention_heads": spec.T_HEADS,
                "num_key_value_heads": spec.T_KV_HEADS,
                "head_dim": spec.T_HEAD_DIM,
                "vocab_size": spec.VOCAB_SIZE,
                "tie_word_embeddings": spec.TIE_WORD_EMBEDDINGS,
                "rms_norm_eps": spec.T_RMS_EPS,
                "rope_theta": spec.T_ROPE_THETA,
                "eos_token_ids": spec.EOS_TOKEN_IDS,
                "pad_token_id": spec.PAD_TOKEN_ID,
                "image_token_id": spec.IMAGE_TOKEN_ID,
                "video_token_id": spec.VIDEO_TOKEN_ID,
                "vision_start_token_id": spec.VISION_START_TOKEN_ID,
                "vision_end_token_id": spec.VISION_END_TOKEN_ID,
                "obj_token_id": -1,
                "box_open_token_id": -1,
                "box_close_token_id": -1,
                "ref_open_token_id": -1,
                "ref_close_token_id": -1,
                "mrope_section": spec.T_MROPE_SECTION,
                "mrope_interleaved": True,
            },
            "vision": {
                "patch_size": spec.V_PATCH_SIZE,
                "merge_size": spec.V_MERGE,
                "temporal_patch_size": spec.V_TEMPORAL_PATCH_SIZE,
                "hidden_size": spec.V_HIDDEN,
                "intermediate_size": spec.V_INTERMEDIATE,
                "depth": spec.V_DEPTH,
                "num_heads": spec.V_HEADS,
                "out_hidden_size": spec.V_OUT_HIDDEN,
                "num_position_embeddings": spec.V_NUM_POS_EMBED,
                "hidden_act": "gelu_pytorch_tanh",
                "deepstack_visual_indexes": spec.V_DEEPSTACK_LAYERS,
                "deepstack_inject_decoder_layers": spec.DEEPSTACK_INJECT_LAYERS,
                "premerge_feature_layers": spec.PREMERGE_LAYERS,
            },
            "image_processor": {
                "type": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast",
                "min_pixels": spec.MIN_PIXELS,
                "max_pixels": spec.MAX_PIXELS,
                "rescale_factor": 1.0 / 255.0,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "resample": "bicubic",
                "resample_pillow_code": 3,
                "patch_size": spec.V_PATCH_SIZE,
                "merge_size": spec.V_MERGE,
                "temporal_patch_size": spec.V_TEMPORAL_PATCH_SIZE,
                "smart_resize_factor": spec.V_PATCH_SIZE * spec.V_MERGE,
                "patch_layout": "block_y_block_x_intra_y_intra_x",
                "processor_config_min_pixels": spec.MIN_PIXELS,
                "processor_config_max_pixels": spec.MAX_PIXELS,
                "min_max_pixels_note": (
                    "min_pixels/max_pixels follow upstream preprocessor_config.json "
                    "shortest_edge/longest_edge (65536/16777216)."
                ),
            },
            "generation": {
                "max_new_tokens": spec.GEN_DEFAULTS["max_new_tokens"],
                "temperature": spec.GEN_DEFAULTS["temperature"],
                "top_p": spec.GEN_DEFAULTS["top_p"],
                "top_k": spec.GEN_DEFAULTS["top_k"],
                "repetition_penalty": spec.GEN_DEFAULTS["repetition_penalty"],
                "stop_token_ids": spec.GEN_DEFAULTS["stop_token_ids"],
                "eos_token_ids": spec.GEN_DEFAULTS["eos_token_ids"],
                "pad_token_id": spec.GEN_DEFAULTS["pad_token_id"],
                "do_sample": spec.GEN_DEFAULTS["do_sample"],
                "sampling_rule": (
                    "temperature=0 greedy default; upstream generation_config.json "
                    "declares do_sample=true temperature=0.7 top_p=0.8 top_k=20, "
                    "but Phase 34 validation used deterministic greedy decoding."
                ),
            },
            "graphs": {
                "embedding_mode": "separate",
                "opset": 21,
                "ir_version": 10,
                "external_data": True,
                "variants": {
                    "fp16": {
                        "vision": "fp16/vision.onnx",
                        "embed": "fp16/embed_tokens.onnx",
                        "decoder": "fp16/decoder.onnx",
                    },
                },
                "debug_graphs_location": (
                    "<artifact_root>/debug_fp16 (hardlinked blobs; debug graphs "
                    "are not declared in vlm.files and not required at runtime)"
                ),
            },
            "tokenizer": {
                "tokenizer_file": "tokenizer.json",
                "tokenizer_config": "tokenizer_config.json",
                "chat_template": "chat_template.jinja",
                "normalizer": "NFC",
                "sha256": spec.SOURCE_FILES["tokenizer.json"]["sha256"],
            },
            "processor": {
                "processor_config": "processor_config.json",
                "type": "Qwen3VLProcessor",
                "image_processor_type": "Qwen2VLImageProcessorFast",
                "sha256": spec.SOURCE_FILES["preprocessor_config.json"]["sha256"],
            },
            "source_files": source_files,
            "validation": {
                "threshold_version": spec.THRESHOLD_VERSION,
                "variant_threshold_versions": {"fp16": spec.THRESHOLD_VERSION},
                "reports": {"fp16_L5_e2e": report_summary},
            },
            "files": files,
        },
    }

    out_path = root / "manifest.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)

    # 5. Post-write verification: re-parse and re-hash every declared file.
    loaded = load_json(out_path)
    assert loaded["format_version"] == "1.0"
    assert loaded["vlm"]["model_family"] == spec.MODEL_FAMILY
    assert loaded["vlm"]["schema_version"] == 1
    assert loaded["vlm"]["graph_contract_version"] == spec.GRAPH_CONTRACT_VERSION
    assert loaded["vlm"]["capabilities"]["verified_precisions"] == ["fp16"]
    assert loaded["vlm"]["capabilities"]["mask_decoder"] is False
    assert loaded["vlm"]["capabilities"]["object_hidden_pre_norm"] is False
    assert loaded["vlm"]["text"]["obj_token_id"] == -1
    assert loaded["vlm"]["quantization"]["active_variant"] == "fp16"
    assert loaded["vlm"]["graphs"]["variants"]["fp16"]["decoder"] == "fp16/decoder.onnx"
    assert loaded["vlm"]["runtime_compat"]["eps_verified"] == ["cpu"]
    for rel, meta in loaded["vlm"]["files"].items():
        p = root / rel
        if not p.is_file():
            raise RuntimeError(f"manifest declared file missing: {rel}")
        if spec.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
            raise RuntimeError(f"manifest declared file hash/size mismatch: {rel}")
    print(json.dumps({
        "manifest": str(out_path),
        "manifest_sha256": spec.sha256_file(out_path),
        "declared_files": len(loaded["vlm"]["files"]),
        "artifact_root": str(root),
        "report_sha256": spec.sha256_file(report_dst),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
