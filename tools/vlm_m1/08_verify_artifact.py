#!/usr/bin/env python3
"""M1 release gate: read-only verification of artifact/manifest/reports.

Usable in CI (exit 0/1) without requiring model weights loaded into ORT.
Checks RMP/VLM manifest fields, declared file hashes/sizes, report schema
fields required by design §4.5.2, source hashes, graph hashes vs export record,
capability truthfulness, and ADR references.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common as C

ARTIFACT_ROOT = C.REPO / "models" / "vlm" / "wevisone-vl-2b-onnx"
REQUIRED_REPORT_KEYS = [
    "schema_version", "report_type", "script", "levels", "threshold_version",
    "thresholds", "model_id", "model_commit", "model_revision",
    "model_weights_sha256", "weights_sha256", "tokenizer_hashes",
    "processor_hashes", "exporter_version", "graph_contract_version",
    "git_head", "precision", "reference_precision", "reference_device",
    "execution_provider", "ort_version", "validation_seed", "sample_ids",
    "fixture_version", "env", "source_files", "pass",
]
REQUIRED_REPORT_LEVELS = {
    "validation-report-fp32-L1-L2-vision.json": ["L1", "L2"],
    "validation-report-fp32-L3-L4-text.json": ["L3", "L4"],
    "validation-report-fp32-L5-e2e.json": ["L5"],
    "validation-report-fp16-L1-L2-vision.json": ["L1", "L2"],
    "validation-report-fp16-L3-L4-text.json": ["L3", "L4"],
    "validation-report-fp16-L5-e2e.json": ["L5"],
}
MASK_REPORT = "validation-report-fp32-mask-decoder.json"
MASK_EXPORT_RECORD = "export_record_mask_decoder.json"


def fail(errors: list[str], msg: str) -> None:
    errors.append(msg)


def main() -> int:
    errors: list[str] = []
    manifest_path = ARTIFACT_ROOT / "manifest.json"
    if not manifest_path.is_file():
        print(json.dumps({"pass": False, "errors": ["manifest.json missing"]}, indent=2))
        return 1
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m.get("format_version") != "1.0":
        fail(errors, "format_version != 1.0")
    if m.get("model_type") != "vlm":
        fail(errors, "model_type != vlm")
    for k in ("model_version", "task", "runtime", "sub_models", "params", "vlm"):
        if k not in m:
            fail(errors, f"manifest missing base field {k}")
    v = m.get("vlm") or {}
    for k in (
        "schema_version", "model_family", "model_revision", "weights_sha256",
        "graph_contract_version", "exporter_version", "quantization",
        "runtime_compat", "capabilities", "text", "vision", "mask_decoder",
        "image_processor", "generation", "graphs", "tokenizer", "processor",
        "files", "validation",
    ):
        if k not in v:
            fail(errors, f"vlm missing required field {k}")
    if v.get("schema_version") != 1:
        fail(errors, "vlm.schema_version != 1")
    if v.get("graph_contract_version") != C.GRAPH_CONTRACT_VERSION:
        fail(errors, "graph_contract_version mismatch")
    if v.get("model_revision") != f"{C.MODEL_ID}@{C.MODEL_COMMIT}":
        fail(errors, "model_revision mismatch")
    if v.get("weights_sha256") != C.SOURCE_FILES["model.safetensors"]:
        fail(errors, "weights_sha256 mismatch")
    if v.get("exporter_version") != C.EXPORTER_VERSION:
        fail(errors, "exporter_version mismatch")
    rc = v.get("runtime_compat") or {}
    if rc.get("min_ort_version") != "1.32.0" or rc.get("ort_api_version") != 32:
        fail(errors, "runtime_compat ORT version/API mismatch")
    if "windows-x64" not in (rc.get("platforms") or []):
        fail(errors, "runtime_compat platforms missing windows-x64")
    if not rc.get("eps_verified") or set(rc["eps_verified"]) - {"cpu", "cuda"}:
        fail(errors, "invalid eps_verified")
    # vlm.safety is optional for the frozen v2 artifact but validated whenever
    # present; new exports include it (tools/vlm_m1/07_write_manifest.py).
    if "safety" in v:
        sf = v.get("safety") or {}
        for k in ("max_image_pixels", "max_visual_tokens", "max_text_len", "max_new_tokens"):
            if not isinstance(sf.get(k), int) or sf.get(k) <= 0:
                fail(errors, f"vlm.safety.{k} must be a positive integer")
        if all(isinstance(sf.get(k), int) and sf.get(k) > 0 for k in ("max_image_pixels", "max_visual_tokens", "max_text_len", "max_new_tokens")):
            if sf["max_image_pixels"] > (m.get("params") or {}).get("max_pixels", 0):
                fail(errors, "vlm.safety.max_image_pixels exceeds params.max_pixels")
            if sf["max_text_len"] > (m.get("params") or {}).get("max_text_len", 0):
                fail(errors, "vlm.safety.max_text_len exceeds params.max_text_len")
            if sf["max_new_tokens"] > (m.get("params") or {}).get("max_new_tokens", 0):
                fail(errors, "vlm.safety.max_new_tokens exceeds params.max_new_tokens")
            vcfg = v.get("vision") or {}
            unit = int(vcfg.get("patch_size") or 16) * int(vcfg.get("merge_size") or 2)
            if sf["max_visual_tokens"] > max(1, sf["max_image_pixels"] // (unit * unit)):
                fail(errors, "vlm.safety.max_visual_tokens exceeds geometric max")
    cap = v.get("capabilities") or {}
    for k in (
        "tasks", "max_text_len", "single_image_only", "video", "multi_turn",
        "mask_decoder", "object_hidden_pre_norm", "verified_precisions",
        "graph_layouts",
    ):
        if k not in cap:
            fail(errors, f"capabilities missing {k}")
    if cap.get("verified_precisions") != ["fp32", "fp16"]:
        fail(errors, "verified_precisions must list validated fp32 and fp16")
    if cap.get("graph_layouts") != ["separate-embedding"]:
        fail(errors, "graph_layouts must list only validated separate-embedding")
    if cap.get("mask_decoder") is not True or cap.get("object_hidden_pre_norm") is not True:
        fail(errors, "mask_decoder/object_hidden_pre_norm capability mismatch")
    md = v.get("mask_decoder") or {}
    if md.get("graph") != "fp32/mask_decoder.onnx" or md.get("precision") != "fp32":
        fail(errors, "vlm.mask_decoder graph/precision mismatch")
    if md.get("weights_sha256") != C.SOURCE_FILES["mask_decoder.pt"]:
        fail(errors, "vlm.mask_decoder weights_sha256 mismatch")
    if md.get("seg_token_id") != 152678 or md.get("spatial_merge_size") != 2:
        fail(errors, "vlm.mask_decoder seg_token_id/spatial_merge_size mismatch")
    if md.get("cnn_image_size") != 1024 or md.get("vision_feature_layers") != [5, 11, 17, 23]:
        fail(errors, "vlm.mask_decoder cnn_image_size/vision_feature_layers mismatch")
    if md.get("cpu_mem_arena") is not False or md.get("cpu_mem_pattern") is not False:
        fail(errors, "vlm.mask_decoder session flags must disable CPU arena/mem pattern")
    if md.get("threshold_version") != C.MASK_DECODER_THRESHOLD_VERSION:
        fail(errors, "vlm.mask_decoder threshold_version mismatch")
    if md.get("validation_report") != MASK_REPORT or md.get("export_record") != MASK_EXPORT_RECORD:
        fail(errors, "vlm.mask_decoder report/record declaration mismatch")
    if (m.get("sub_models") or {}).get("mask_decoder") != "fp32/mask_decoder.onnx":
        fail(errors, "sub_models.mask_decoder mismatch")
    if (v.get("vision") or {}).get("premerge_feature_layers") != [5, 11, 17, 23]:
        fail(errors, "vision.premerge_feature_layers mismatch")
    if cap.get("max_text_len") != 8192:
        fail(errors, "max_text_len != 8192")
    expected_tasks = {"detection", "segmentation", "ocr"}
    if not set(cap.get("tasks") or []) <= expected_tasks or not expected_tasks <= set(cap.get("tasks") or []):
        fail(errors, f"tasks not the M1-verified set: {cap.get('tasks')}")
    gen = v.get("generation") or {}
    for k, val in (
        ("max_new_tokens", 4096), ("temperature", 0.0), ("top_p", 0.95),
        ("top_k", 50), ("repetition_penalty", 1.05),
    ):
        if gen.get(k) != val:
            fail(errors, f"generation.{k} = {gen.get(k)!r}, expected {val!r}")
    if gen.get("stop_token_ids") != [151645]:
        fail(errors, "generation.stop_token_ids mismatch")
    ip = v.get("image_processor") or {}
    if ip.get("min_pixels") != 16384 or ip.get("max_pixels") != 2073600:
        fail(errors, "image_processor min/max pixels mismatch")
    if ip.get("resample") != "bicubic" or ip.get("patch_layout") != "block_y_block_x_intra_y_intra_x":
        fail(errors, "image_processor resample/patch_layout mismatch")
    text = v.get("text") or {}
    for k, val in (
        ("hidden_size", 2048), ("num_layers", 28), ("num_attention_heads", 16),
        ("num_key_value_heads", 8), ("head_dim", 128), ("vocab_size", 152680),
        ("tie_word_embeddings", False), ("mrope_section", [24, 20, 20]),
        ("mrope_interleaved", True), ("image_token_id", 151655), ("obj_token_id", 152678),
    ):
        if text.get(k) != val:
            fail(errors, f"text.{k} mismatch")
    vision = v.get("vision") or {}
    for k, val in (
        ("patch_size", 16), ("merge_size", 2), ("temporal_patch_size", 2),
        ("hidden_size", 1024), ("out_hidden_size", 2048),
        ("deepstack_visual_indexes", [5, 11, 17]),
        ("deepstack_inject_decoder_layers", [0, 1, 2]),
        ("premerge_feature_layers", [5, 11, 17, 23]),
    ):
        if vision.get(k) != val:
            fail(errors, f"vision.{k} mismatch")
    graphs = v.get("graphs") or {}
    if graphs.get("embedding_mode") != "separate" or graphs.get("opset") != 21:
        fail(errors, "graphs embedding_mode/opset mismatch")
    files = v.get("files") or {}
    for precision, dtype in (("fp32", "float32"), ("fp16", "float16")):
        gv = (graphs.get("variants") or {}).get(precision) or {}
        for key, suffix in (("vision", "vision.onnx"), ("embed", "embed_tokens.onnx"), ("decoder", "decoder.onnx")):
            want = f"{precision}/{suffix}"
            if gv.get(key) != want:
                fail(errors, f"graphs.variants.{precision}.{key} mismatch")
        qv = ((v.get("quantization") or {}).get("variants") or {}).get(precision) or {}
        if qv.get("activation_dtype") != dtype or qv.get("weight_dtype") != dtype:
            fail(errors, f"quantization.variants.{precision} dtype mismatch")
        if qv.get("verified") is not True:
            fail(errors, f"quantization.variants.{precision} not verified")
        if not qv.get("validation_report"):
            fail(errors, f"quantization.variants.{precision} missing validation_report")
        if qv.get("validation_report") not in files:
            fail(errors, f"quantization.variants.{precision} report not in files")
    qfp16 = ((v.get("quantization") or {}).get("variants") or {}).get("fp16") or {}
    if qfp16.get("verified_execution_providers") != ["cpu", "cuda"]:
        fail(errors, "fp16 verified_execution_providers must be [cpu, cuda]")

    declared = set(files)
    for required in (
        "tokenizer.json", "tokenizer_config.json", "processor_config.json",
        "chat_template.jinja", "config.json",
        "fp32/vision.onnx", "fp32/vision.onnx.data",
        "fp32/embed_tokens.onnx", "fp32/embed_tokens.onnx.data",
        "fp32/decoder.onnx", "fp32/decoder.onnx.data",
        "fp16/vision.onnx", "fp16/vision.onnx.data",
        "fp16/embed_tokens.onnx", "fp16/embed_tokens.onnx.data",
        "fp16/decoder.onnx", "fp16/decoder.onnx.data",
        "fp32/mask_decoder.onnx", "fp32/mask_decoder.onnx.data",
        "export_record_fp32.json", "export_record_fp16.json",
        "export_record_mask_decoder.json",
        *REQUIRED_REPORT_LEVELS.keys(), MASK_REPORT,
    ):
        if required not in declared:
            fail(errors, f"vlm.files missing {required}")
    for rel, meta in files.items():
        p = ARTIFACT_ROOT / rel
        if not p.is_file():
            fail(errors, f"declared file missing: {rel}")
            continue
        if C.sha256_file(p) != meta.get("sha256") or p.stat().st_size != meta.get("bytes"):
            fail(errors, f"file hash/size mismatch: {rel}")
    for fname, expected in C.SOURCE_FILES.items():
        if fname not in files:
            continue
        if files[fname]["sha256"] != expected:
            fail(errors, f"artifact source file hash mismatch: {fname}")

    # export record consistency (both precisions)
    exports: dict[str, dict[str, Any]] = {}
    for precision in ("fp32", "fp16"):
        rec_path = ARTIFACT_ROOT / f"export_record_{precision}.json"
        if not rec_path.is_file():
            fail(errors, f"export record missing: export_record_{precision}.json")
            continue
        export = json.loads(rec_path.read_text(encoding="utf-8"))
        exports[precision] = export
        if export.get("exporter_version") != C.EXPORTER_VERSION:
            fail(errors, f"export record {precision} exporter_version mismatch")
        if export.get("precision", "fp32") != precision:
            fail(errors, f"export record {precision} precision field mismatch")
        want_act = "float32" if precision == "fp32" else "float16"
        if export.get("activation_dtype", want_act) != want_act:
            fail(errors, f"export record {precision} activation_dtype mismatch")
        for gname, fname in (("vision", "vision.onnx"), ("embed_tokens", "embed_tokens.onnx"), ("decoder", "decoder.onnx")):
            rel = f"{precision}/{fname}"
            rec = (export.get("graphs") or {}).get(gname) or {}
            if rec.get("sha256") != files[rel]["sha256"]:
                fail(errors, f"export record {precision} graph sha mismatch: {gname}")
            blob = rel + ".data"
            if blob in files and rec.get("blob_sha256") != files[blob]["sha256"]:
                fail(errors, f"export record {precision} blob sha mismatch: {gname}")

    # Mask decoder export record + M6 parity report (FP32-only delivery).
    reports_seen: dict[str, Any] = {}
    mask_export: dict[str, Any] = {}
    mrpath = ARTIFACT_ROOT / MASK_EXPORT_RECORD
    if mrpath.is_file():
        mask_export = json.loads(mrpath.read_text(encoding="utf-8"))
        if mask_export.get("precision") != "fp32" or mask_export.get("activation_dtype") != "float32":
            fail(errors, "mask export record must be fp32/float32")
        if mask_export.get("exporter_version") != C.EXPORTER_VERSION:
            fail(errors, "mask export record exporter_version mismatch")
        if mask_export.get("graph_contract_version") != C.GRAPH_CONTRACT_VERSION:
            fail(errors, "mask export record graph_contract_version mismatch")
        if (mask_export.get("sources") or {}).get("mask_decoder.pt", {}).get("sha256") != C.SOURCE_FILES["mask_decoder.pt"]:
            fail(errors, "mask export record source hash mismatch")
        mrec = (mask_export.get("graphs") or {}).get("mask_decoder") or {}
        for rel, keys in (
            ("fp32/mask_decoder.onnx", ("sha256", "bytes")),
            ("fp32/mask_decoder.onnx.data", ("blob_sha256", "blob_bytes")),
        ):
            if rel not in files:
                continue
            if mrec.get(keys[0]) != files[rel]["sha256"]:
                fail(errors, f"mask export record hash mismatch: {rel}")
            if mrec.get(keys[1]) != files[rel]["bytes"]:
                fail(errors, f"mask export record size mismatch: {rel}")
        contract = mask_export.get("mask_decoder_contract") or {}
        ins = contract.get("graph_inputs") or []
        outs = contract.get("graph_outputs") or []
        want_in = {"cnn_image", *(f"premerge_features_{i}" for i in range(4)), "t_seg", "boxes"}
        want_out = {"mask_logits", "mask_logits_aux", "mask_logits_coarse", "mask_logits_lowres"}
        if {x.get("name") for x in ins} != want_in or {x.get("name") for x in outs} != want_out:
            fail(errors, "mask export record graph input/output contract mismatch")
        for x in ins:
            if x.get("name", "").startswith("premerge_features_"):
                if x.get("shape") != [1, 1024, "H", "W"] or x.get("dtype") != "float32":
                    fail(errors, f"mask export record bad premerge input metadata: {x}")
            if x.get("name") == "cnn_image" and x.get("shape") != [1, 3, 1024, 1024]:
                fail(errors, "mask export record cnn_image shape mismatch")
        if contract.get("seg_token_id") != 152678 or (contract.get("cfg") or {}).get("cnn_image_size") != 1024:
            fail(errors, "mask export record seg token/cnn size mismatch")
    else:
        fail(errors, f"mask export record missing: {MASK_EXPORT_RECORD}")

    mask_rep_path = ARTIFACT_ROOT / MASK_REPORT
    if mask_rep_path.is_file():
        try:
            md_rep = json.loads(mask_rep_path.read_text(encoding="utf-8"))
            if md_rep.get("schema_version") != 1 or md_rep.get("report_type") != "vlm_m6_mask_decoder_validation":
                fail(errors, f"{MASK_REPORT}: report type/schema mismatch")
            if md_rep.get("levels") != ["M6"] or md_rep.get("threshold_version") != C.MASK_DECODER_THRESHOLD_VERSION:
                fail(errors, f"{MASK_REPORT}: levels/threshold mismatch")
            if md_rep.get("thresholds") != C.MASK_DECODER_THRESHOLDS:
                fail(errors, f"{MASK_REPORT}: thresholds mismatch")
            if md_rep.get("precision") != "fp32" or md_rep.get("variant") != "fp32":
                fail(errors, f"{MASK_REPORT}: precision/variant mismatch")
            if md_rep.get("pass") is not True or (md_rep.get("summary") or {}).get("pass") is not True:
                fail(errors, f"{MASK_REPORT}: pass is not True")
            if md_rep.get("model_weights_sha256") != C.SOURCE_FILES["model.safetensors"]:
                fail(errors, f"{MASK_REPORT}: model weights hash mismatch")
            if md_rep.get("mask_decoder_weights_sha256") != C.SOURCE_FILES["mask_decoder.pt"]:
                fail(errors, f"{MASK_REPORT}: mask weights hash mismatch")
            if md_rep.get("graph_contract_version") != C.GRAPH_CONTRACT_VERSION:
                fail(errors, f"{MASK_REPORT}: graph_contract_version mismatch")
            if md_rep.get("execution_provider") != "CPUExecutionProvider":
                fail(errors, f"{MASK_REPORT}: execution provider mismatch")
            if md_rep.get("ort_version") != "1.32.0":
                fail(errors, f"{MASK_REPORT}: ort_version mismatch")
            if md_rep.get("cpu_mem_arena_disabled") is not True or md_rep.get("cpu_mem_pattern_disabled") is not True:
                fail(errors, f"{MASK_REPORT}: session flags mismatch")
            if md_rep.get("exporter_version") != C.EXPORTER_VERSION:
                fail(errors, f"{MASK_REPORT}: exporter_version mismatch")
            if not isinstance(md_rep.get("env"), dict) or "onnxruntime" not in md_rep["env"]:
                fail(errors, f"{MASK_REPORT}: env missing onnxruntime")
            cases = md_rep.get("cases") or {}
            if not cases or not all(c.get("pass") is True for c in cases.values()):
                fail(errors, f"{MASK_REPORT}: one or more mask parity cases failed")
            mgraph = md_rep.get("graph") or {}
            for rel, key in (("fp32/mask_decoder.onnx", "sha256"),
                             ("fp32/mask_decoder.onnx.data", "data_sha256")):
                if rel in files and mgraph.get(key) != files[rel]["sha256"]:
                    fail(errors, f"{MASK_REPORT}: graph hash mismatch {rel}")
            reports_seen[MASK_REPORT] = {"sha256": C.sha256_file(mask_rep_path), "pass": md_rep.get("pass")}
            for key in (
                "schema_version", "report_type", "script", "levels", "threshold_version",
                "thresholds", "model_id", "model_commit", "model_revision",
                "model_weights_sha256", "weights_sha256", "tokenizer_hashes",
                "processor_hashes", "exporter_version", "graph_contract_version",
                "git_head", "precision", "reference_precision", "reference_device",
                "execution_provider", "ort_version", "sample_ids", "fixture_version",
                "env", "source_files", "pass",
            ):
                if key not in md_rep:
                    fail(errors, f"{MASK_REPORT}: missing report field {key}")
        except Exception as e:
            fail(errors, f"mask report unparsable {MASK_REPORT}: {e}")
    else:
        fail(errors, f"report missing: {MASK_REPORT}")

    # Reports schema/provenance checks
    for fname, levels in REQUIRED_REPORT_LEVELS.items():
        p = ARTIFACT_ROOT / fname
        if not p.is_file():
            fail(errors, f"report missing: {fname}")
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            fail(errors, f"report unparsable {fname}: {e}")
            continue
        for k in REQUIRED_REPORT_KEYS:
            if k not in d:
                fail(errors, f"{fname}: missing report field {k}")
        if d.get("schema_version") != 1 or d.get("report_type") != "vlm_m1_validation":
            fail(errors, f"{fname}: report type/schema mismatch")
        if d.get("levels") != levels:
            fail(errors, f"{fname}: levels mismatch")
        precision = "fp16" if "fp16" in fname else "fp32"
        th = C.thresholds_for(precision)
        if d.get("threshold_version") != th["threshold_version"]:
            fail(errors, f"{fname}: threshold_version mismatch")
        if d.get("precision") != precision:
            fail(errors, f"{fname}: precision mismatch")
        if precision != "fp32" and d.get("variant") != precision:
            fail(errors, f"{fname}: variant mismatch")
        if d.get("pass") is not True:
            fail(errors, f"{fname}: pass is not True")
        if d.get("model_revision") != f"{C.MODEL_ID}@{C.MODEL_COMMIT}":
            fail(errors, f"{fname}: model_revision mismatch")
        if d.get("model_weights_sha256") != C.SOURCE_FILES["model.safetensors"]:
            fail(errors, f"{fname}: weights hash mismatch")
        if d.get("tokenizer_hashes", {}).get("tokenizer.json") != C.SOURCE_FILES["tokenizer.json"]:
            fail(errors, f"{fname}: tokenizer hash mismatch")
        if d.get("processor_hashes", {}).get("processor_config.json") != C.SOURCE_FILES["processor_config.json"]:
            fail(errors, f"{fname}: processor hash mismatch")
        if d.get("exporter_version") != C.EXPORTER_VERSION:
            fail(errors, f"{fname}: exporter_version mismatch")
        if d.get("execution_provider") != "CPUExecutionProvider":
            fail(errors, f"{fname}: execution provider mismatch")
        if d.get("ort_version") != "1.32.0":
            fail(errors, f"{fname}: ort_version mismatch")
        if d.get("validation_seed") != C.M1_SEED:
            fail(errors, f"{fname}: seed mismatch")
        if not d.get("sample_ids"):
            fail(errors, f"{fname}: empty sample_ids")
        if not isinstance(d.get("env"), dict) or "onnxruntime" not in d["env"]:
            fail(errors, f"{fname}: env missing onnxruntime")
        if fname.endswith("-L1-L2-vision.json"):
            if not (d.get("summary", {}).get("L1_pass") and d.get("summary", {}).get("L2_pass")):
                fail(errors, f"{fname}: L1/L2 pass false")
        if fname.endswith("-L3-L4-text.json"):
            if not (d.get("summary", {}).get("L3_pass") and d.get("summary", {}).get("L4_pass")):
                fail(errors, f"{fname}: L3/L4 pass false")
        if fname.endswith("-L5-e2e.json"):
            mets = d.get("summary", {}).get("metrics", {})
            checks = d.get("summary", {}).get("checks", {})
            if not all(checks.values()):
                fail(errors, f"{fname}: L5 checks not all true")
            l5 = th["L5"]
            for k, want, th_key in (
                ("parse_success_rate", 1.0, "parse_success_min"),
                ("stop_correct_rate", 1.0, "stop_correct_min"),
                ("coord_token_match_rate", 1.0, "coord_token_match_min"),
                ("obj_count_match_rate", 1.0, "obj_count_match_min"),
                ("obj_position_match_rate", 1.0, "obj_position_match_min"),
                ("greedy_exact_rate", 1.0, "greedy_exact_min"),
                ("token_match_rate", 1.0, "token_match_min"),
                ("task_iou_mean", 1.0, None),
                ("empty_pred_rate_drop", 0.0, None),
            ):
                got = mets.get(k)
                if th_key == "greedy_exact_min" or th_key == "token_match_min":
                    ok = isinstance(got, (int, float)) and got >= l5[th_key]
                else:
                    ok = got == want
                if not ok:
                    fail(errors, f"{fname}: metric {k}={got} fails gate {want}")
        reports_seen[fname] = {"sha256": C.sha256_file(p), "pass": d.get("pass")}

    # design §4.5.2 extra report completeness checks (L2 per-token, L3 positions)
    for precision in ("fp32", "fp16"):
        r12 = ARTIFACT_ROOT / f"validation-report-{precision}-L1-L2-vision.json"
        if r12.is_file():
            d12 = json.loads(r12.read_text(encoding="utf-8"))
            for section, case_iter in (
                ("vision_debug", lambda d: [c["L2"]["tensors"] for c in d["vision_debug"]["cases"].values()]),
                ("vision_delivery", lambda d: [c["tensors"] for c in d["vision_delivery"]["cases"].values()]),
            ):
                try:
                    for tensors in case_iter(d12):
                        for tname, t in tensors.items():
                            if "per_token_max_abs" not in t:
                                fail(errors, f"{precision}:{section}.{tname}: missing per_token_max_abs (design §4.5.2 L2)")
                            elif t.get("per_token_error_available"):
                                if t.get("per_token_count") != t.get("shape", [None])[0]:
                                    fail(errors, f"{precision}:{section}.{tname}: per_token_count != tokens")
                                if len(t["per_token_max_abs"]) != t.get("per_token_count"):
                                    fail(errors, f"{precision}:{section}.{tname}: per_token list length mismatch")
                except Exception as e:
                    fail(errors, f"{precision}:L1/L2 report per-token check failed: {e}")
        r34 = ARTIFACT_ROOT / f"validation-report-{precision}-L3-L4-text.json"
        if r34.is_file():
            d34 = json.loads(r34.read_text(encoding="utf-8"))
            for lab in ("decoder_debug", "decoder_delivery"):
                try:
                    for cid, c in d34[lab]["cases"].items():
                        pc = c.get("position_checks") or {}
                        if pc.get("pass") is not True:
                            fail(errors, f"{precision}:{lab}.{cid}: L3 position_checks not pass (design §4.5.2 L3)")
                        if not (pc.get("prefill") or {}).get("matches_fixture_position_ids"):
                            fail(errors, f"{precision}:{lab}.{cid}: prefill position_ids mismatch fixture")
                        if c.get("kind") == "generate" and not (pc.get("decode") or {}).get("pass"):
                            fail(errors, f"{precision}:{lab}.{cid}: decode position_ids check not pass")
                except Exception as e:
                    fail(errors, f"{precision}:L3 report position check failed: {e}")

    # Independent ONNX standard-domain / opset / external-data audit when onnx is importable.
    try:
        import onnx  # type: ignore
        audit_graphs = [
            (precision, gname, f"{precision}/{fname}", exports.get(precision) or {})
            for precision in ("fp32", "fp16")
            for gname, fname in (("vision", "vision.onnx"), ("embed_tokens", "embed_tokens.onnx"), ("decoder", "decoder.onnx"))
        ] + [("fp32", "mask_decoder", "fp32/mask_decoder.onnx", mask_export)]
        for precision, gname, rel, export in audit_graphs:
            m = onnx.load(str(ARTIFACT_ROOT / rel), load_external_data=False)
            domains = {n.domain for n in m.graph.node}
            if not domains <= {"", "ai.onnx"}:
                fail(errors, f"{rel}: non-standard op domains {sorted(domains)}")
            opset = {o.domain: o.version for o in m.opset_import}
            if opset != {"": 21}:
                fail(errors, f"{rel}: opset_import mismatch {opset}")
            if m.ir_version != 10:
                fail(errors, f"{rel}: ir_version {m.ir_version} != 10")
            ops = sorted({n.op_type for n in m.graph.node})
            rec_ops = sorted(((export.get("graphs") or {}).get(gname) or {}).get("ops", {}).keys())
            if ops != rec_ops:
                fail(errors, f"{rel}: op types mismatch export record")
            for t in m.graph.initializer:
                if t.data_location == onnx.TensorProto.EXTERNAL:
                    for kv in t.external_data:
                        if kv.key == "location":
                            p = Path(kv.value)
                            if p.is_absolute() or ".." in p.parts:
                                fail(errors, f"{rel}: external data path escapes model dir: {kv.value}")
                        if kv.key == "offset" and int(kv.value) % 64 != 0:
                            fail(errors, f"{rel}: external tensor {t.name} offset not 64B aligned")
    except ImportError:
        # Fall back to export-record op whitelist when onnx isn't installed.
        allowed = {"Add", "And", "Cast", "Concat", "Cos", "Div", "Equal", "Expand", "Gather", "Gelu", "Identity", "LessOrEqual", "MatMul", "Min", "Mul", "Neg", "NonZero", "Not", "Range", "Reciprocal", "ReduceMean", "Reshape", "ScatterND", "Shape", "Sigmoid", "Sin", "Slice", "Softmax", "Sqrt", "Squeeze", "Sub", "Transpose", "Unsqueeze", "Where"}
        mask_allowed = allowed | {"Clip", "Conv", "ConvTranspose", "Greater", "GridSample", "If", "Log", "Max", "Or", "ReduceSum", "Resize", "Tanh"}
        for export in (*exports.values(), mask_export):
            for gname, info in (export.get("graphs") or {}).items():
                allow = mask_allowed if gname == "mask_decoder" else allowed
                extra = set((info.get("ops") or {}).keys()) - allow
                if extra:
                    fail(errors, f"export record graph {gname} has non-standard ops: {sorted(extra)}")

    # threshold ADR/threshold document files must exist
    for adr in C.THRESHOLDS.get("threshold_adrs", []):
        if not (C.REPO / adr).is_file():
            fail(errors, f"threshold ADR missing: {adr}")
    fp16_adr = C.FP16_THRESHOLDS.get("threshold_adr")
    if fp16_adr and not (C.REPO / fp16_adr).is_file():
        fail(errors, f"FP16 threshold document missing: {fp16_adr}")
    # report references declared in validation block must exist and match
    vis = v.get("validation") or {}
    if vis.get("threshold_version") != C.THRESHOLD_VERSION:
        fail(errors, "validation.threshold_version mismatch")
    vtv = vis.get("variant_threshold_versions") or {}
    if vtv.get("fp32") != C.THRESHOLD_VERSION or vtv.get("fp16") != C.FP16_THRESHOLD_VERSION:
        fail(errors, "validation.variant_threshold_versions mismatch")
    if vis.get("mask_decoder_threshold_version") != C.MASK_DECODER_THRESHOLD_VERSION:
        fail(errors, "validation.mask_decoder_threshold_version mismatch")
    for key, info in (vis.get("reports") or {}).items():
        rel = info.get("path")
        if rel not in files:
            fail(errors, f"validation report {key} not in vlm.files")
        elif files[rel]["sha256"] != info.get("sha256"):
            fail(errors, f"validation report {key} hash mismatch")
        if info.get("pass") is not True:
            fail(errors, f"validation report {key} not pass")

    summary = {
        "pass": not errors,
        "artifact_root": str(ARTIFACT_ROOT),
        "manifest_sha256": C.sha256_file(manifest_path),
        "declared_files": len(files),
        "reports": reports_seen,
        "mask_decoder_report": reports_seen.get(MASK_REPORT),
        "errors": errors,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
