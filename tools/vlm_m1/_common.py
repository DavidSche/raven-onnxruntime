"""Shared constants, paths, hashing and safe-tensors access for VLM M1 tools.

M1 scope: export the official tencent/WeVisOne-VL-2B weights (Qwen3-VL
architecture) to three FP32 ONNX graphs (vision / embed_tokens / decoder) and
produce L1-L5 parity evidence against an FP32 Hugging Face reference.

This module is tooling-only (not imported by the Go build).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK_ROOT = Path(os.environ.get("RAVEN_VLM_M1_WORK", str(REPO.parent / "_vlm_m1")))
SOURCE_DIR = Path(
    os.environ.get("RAVEN_VLM_MODEL_DIR", str(REPO / "models" / "vlm" / "wevisone-vl-2b-source"))
)
ARTIFACT_ROOT = Path(
    os.environ.get("RAVEN_VLM_ONNX_ROOT", str(REPO / "models" / "vlm" / "wevisone-vl-2b-onnx"))
)
FP32_DIR = ARTIFACT_ROOT / "fp32"
FP16_DIR = ARTIFACT_ROOT / "fp16"
DEBUG_DIR = WORK_ROOT / "debug_graphs"
DEBUG_FP16_DIR = Path(os.environ.get("RAVEN_VLM_M4_DEBUG_FP16", str(WORK_ROOT / "debug_graphs_fp16")))
PRECISION_DIRS = {"fp32": FP32_DIR, "fp16": FP16_DIR}
GOLDEN_DIR = WORK_ROOT / "golden"
OUTPUT_DIR = WORK_ROOT / "output"
# Phase 2 (M6) mask-decoder tooling/goldens live in their own work root; the
# exported graph and validation report are installed into the shared artifact.
M6_WORK_ROOT = Path(os.environ.get("RAVEN_VLM_M6_WORK", str(REPO.parent / "_vlm_m6")))
M6_OUTPUT_DIR = M6_WORK_ROOT / "output"
M6_GOLDEN_DIR = M6_WORK_ROOT / "golden"
FIXTURE_DIR = REPO / "tools" / "vlm_m1" / "fixtures"
IMAGES_DIR = FIXTURE_DIR / "images"

# ---------------------------------------------------------------------------
# Model / revision identity (pinned by M0)
# ---------------------------------------------------------------------------
MODEL_ID = "tencent/WeVisOne-VL-2B"
MODEL_COMMIT = "fcf8c8ca7fa481b514005ef591c8b72bed39618a"
MODEL_REVISION_FULL = f"{MODEL_ID}@{MODEL_COMMIT}"
MODEL_FAMILY = "wevisone-vl"
MODEL_TYPE = "vlm"
FORMAT_VERSION = "1.0"
VLM_SCHEMA_VERSION = 1
GRAPH_CONTRACT_VERSION = 3
EXPORTER_VERSION = "raven-vlm-onnx-exporter/1.0.0"
THRESHOLD_VERSION = "m1-fp32-thresholds-v3"
FP16_THRESHOLD_VERSION = "m4-fp16-thresholds-v2"
MASK_DECODER_THRESHOLD_VERSION = "m6-mask-decoder-fp32-v2"
CNN_IMAGE_SIZE = 1024
M1_SEED = 20261223

# Expected HF cache blob hashes (M0 evidence; recomputed from files in manifest).
# Frozen SHA-256 of each source file (not the Hugging Face etag/blob id, which
# for small non-LFS files is a git blob hash).  Blob ids are kept separately for
# provenance in manifest/export records.
SOURCE_FILES = {
    "model.safetensors": "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e",
    "tokenizer.json": "3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e",
    "config.json": "c50561386446ad7a1b2d61b662d25adfa399acbda713dd78eca8a9696c7e1bea",
    "processor_config.json": "bfbc24af59a3e73a9cd0653b8d4ae758dfaec4e3e6c15dfb1c6c8ee8d5683c85",
    "generation_config.json": "ddecce697daef029e7e64a792e31a20541e050978a5a12216e07ca3e8e594b58",
    "chat_template.jinja": "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    "tokenizer_config.json": "064277e04934ac9c98e66f7325c4854cf225574b32a6d7bba21af2b06ed28ea5",
    "mask_decoder.pt": "5d42d641f5c493e1d3f48869d36f9d74ac2ba2fbd5146db8de513f19084a469f",
}
HF_BLOB_IDS = {
    "model.safetensors": "5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e",
    "tokenizer.json": "3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e",
    "config.json": "e6cc5e5a53feb537abd09630affc319db5ebc23e",
    "processor_config.json": "43c4343ec493f200e452f87a7c6649ecdfcce1ac",
    "generation_config.json": "8548f60df0ba832de7a75caa724e098a7ad0eda5",
    "chat_template.jinja": "124386803f142761528f710e77ae483f5f8c4fc4",
    "tokenizer_config.json": "c60af60635cecd85ffa3adb698ecea8c16aea246",
}

# ---------------------------------------------------------------------------
# Architecture constants (WeVisOne-VL-2B / Qwen3-VL)
# ---------------------------------------------------------------------------
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
OBJ_TOKEN_ID = 152678
# Coordinate tokens <0>..<1000> are contiguous in tokenizer.json (verified in
# 01_prepare_fixtures.py): id = 151669 + n.  Used only for L5 metrics.
COORD_TOKEN_MIN_ID = 151669
COORD_TOKEN_MAX_ID = 152669
EOS_TOKEN_IDS = [151645, 151643]
PAD_TOKEN_ID = 151643
VOCAB_SIZE = 152680
MAX_TEXT_LEN = 8192

# Vision tower
V_PATCH_SIZE = 16
V_TEMPORAL_PATCH_SIZE = 2
V_IN_CHANNELS = 3
V_HIDDEN = 1024
V_DEPTH = 24
V_HEADS = 16
V_HEAD_DIM = 64
V_INTERMEDIATE = 4096
V_NUM_POS_EMBED = 2304
V_GRID_SIDE = 48  # int(sqrt(2304))
V_MERGE = 2
V_OUT_HIDDEN = 2048
V_DEEPSTACK_LAYERS = [5, 11, 17]
V_LN_EPS = 1e-6
V_ROTARY_DIM = V_HEAD_DIM // 2  # 32
V_ROTARY_THETA = 10000.0
V_PATCH_INPUT_DIM = V_IN_CHANNELS * V_TEMPORAL_PATCH_SIZE * V_PATCH_SIZE * V_PATCH_SIZE  # 1536

# Text decoder
T_HIDDEN = 2048
T_LAYERS = 28
T_HEADS = 16
T_KV_HEADS = 8
T_HEAD_DIM = 128
T_INTERMEDIATE = 6144
T_RMS_EPS = 1e-6
T_ROPE_THETA = 5000000.0
T_MROPE_SECTION = [24, 20, 20]
DEEPSTACK_INJECT_LAYERS = [0, 1, 2]

# Generation defaults (pinned from official wevisone_vl engine.py)
GEN_DEFAULTS = {
    "max_new_tokens": 4096,
    "temperature": 0.0,
    "top_p": 0.95,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "stop_token_ids": [151645],
}

# Runtime safety envelope declared in manifest vlm.safety (12 GiB consumer GPU
# measurement: 1216x1216 peak ~11.86 GiB; 1280x1280 OOM; 8190+2 prefill decode
# verified with the default 1024-token chunked prefill).
SAFETY_MAX_IMAGE_PIXELS = 1216 * 1216
SAFETY_MAX_VISUAL_TOKENS = SAFETY_MAX_IMAGE_PIXELS // ((V_PATCH_SIZE * V_MERGE) ** 2)
SAFETY_MAX_TEXT_LEN = MAX_TEXT_LEN
SAFETY_MAX_NEW_TOKENS = GEN_DEFAULTS["max_new_tokens"]

# ---------------------------------------------------------------------------
# Thresholds: M0 v1 frozen in doc/vlm_m0_report.md section 8.1, updated to v3
# by doc/adr/0001-vlm-m1-fp32-outlier-tolerance.md (v2) and
# doc/adr/0002-vlm-m1-tensor-scale-tolerance.md (v3, FP32 vs FP32).
#
# v2 added a magnitude-aware bound because Qwen3-VL activations contain
# legitimate massive channels (|hidden| ~= 1.35e4 in text layer 2; vision
# block 23 ~= 2.6e3 on a real image).  Per element: |gap| <= atol + rtol*|ref|.
# v3 adds a tensor-scale term for cancellation elements adjacent to huge
# dynamic-range outliers: |gap| <= atol + rtol*|ref| + scale_rtol*max|ref|,
# and raises the mean magnitude-proportional tolerance to mean_rtol=1e-4 for
# L1/L2.  Evidence: the same FP32 model on CPU vs CUDA has vision block_23
# max=0.311, mean=2.86e-4 at ref_absmax=2586 (1.2e-4 of scale), and image/
# deepstack max ~= 3-4e-4; the ONNX CPU run is at the same intrinsic spread.
# Raw max_abs/mean_abs are still recorded; no other v1 gate is weakened.
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "threshold_version": THRESHOLD_VERSION,
    "tolerance_model": "magnitude_scale_aware_v3",
    "threshold_adr": "doc/adr/0002-vlm-m1-tensor-scale-tolerance.md",
    "threshold_adrs": [
        "doc/adr/0001-vlm-m1-fp32-outlier-tolerance.md",
        "doc/adr/0002-vlm-m1-tensor-scale-tolerance.md",
    ],
    "L1": {
        "max_abs": 1e-4,
        "rtol": 1e-5,
        "scale_rtol": 1e-3,
        "mean_abs": 1e-5,
        "mean_rtol": 1e-4,
        "cosine": 0.99999,
    },
    "L2": {
        "max_abs": 1e-4,
        "rtol": 1e-5,
        "scale_rtol": 2e-4,
        "mean_abs": 1e-5,
        "mean_rtol": 1e-4,
        "cosine": 0.99999,
    },
    "L3": {
        "embed_tokens_max_abs": 0.0,
        "inputs_embeds_max_abs": 1e-4,
        "inputs_embeds_rtol": 1e-5,
        "inputs_embeds_scale_rtol": 0.0,
        "inputs_embeds_mean_abs": 1e-5,
        "inputs_embeds_mean_rtol": 1e-7,
        "inputs_embeds_cosine": 0.99999,
        "hidden_max_abs": 5e-4,
        "hidden_rtol": 1e-4,
        "hidden_scale_rtol": 1e-4,
        "hidden_mean_abs": 5e-5,
        "hidden_mean_rtol": 2e-5,
        "hidden_cosine": 0.99999,
    },
    "L4": {
        "max_abs": 5e-3,
        "rtol": 1e-4,
        "scale_rtol": 0.0,
        "mean_abs": 5e-4,
        "mean_rtol": 1e-7,
        "cosine": 0.99999,
        "top1_min": 1.0,
        "top5_min": 0.99,
        "top10_min": 0.99,
        "top20_min": 0.99,
        "near_tie_margin": 1e-3,
    },
    "L5": {
        "parse_success_min": 1.0,
        "stop_correct_min": 1.0,
        "coord_token_match_min": 0.995,
        "obj_count_match_min": 0.99,
        "obj_position_match_min": 0.99,
        "greedy_exact_min": 0.95,
        "token_match_min": 0.995,
        "task_iou_drop_max": 0.01,
        "empty_pred_rate_drop_max": 0.01,
    },
}

# M4 FP16 variant thresholds against the FP32 reference. FP16 has O(1e-3)
# relative rounding (~2^-11) so gates are magnitude/scale-aware budgets rather
# than FP32-level atol. See doc/vlm_m4_report.md for measured evidence.
FP16_THRESHOLDS = {
    "threshold_version": FP16_THRESHOLD_VERSION,
    "tolerance_model": "magnitude_scale_aware_fp16_v1",
    "threshold_adr": "doc/vlm_m4_report.md",
    "threshold_adrs": [
        "doc/adr/0001-vlm-m1-fp32-outlier-tolerance.md",
        "doc/adr/0002-vlm-m1-tensor-scale-tolerance.md",
    ],
    # Vision debug blocks expose one massive-activation layer (block_23,
    # ref absmax ~2586) whose FP16 CPU MatMul path shows ~6% worst-channel
    # error; cosine stays >0.9998 and delivered image_features pass L2.
    "L1": {
        "max_abs": 16.0,
        "rtol": 0.1,
        "scale_rtol": 0.01,
        "mean_abs": 0.15,
        "mean_rtol": 0.005,
        "cosine": 0.999,
    },
    "L2": {
        "max_abs": 0.25,
        "rtol": 0.01,
        "scale_rtol": 0.02,
        "mean_abs": 0.01,
        "mean_rtol": 0.001,
        "cosine": 0.9995,
    },
    "L3": {
        "embed_tokens_max_abs": 0.02,
        "embed_tokens_rtol": 0.005,
        "embed_tokens_scale_rtol": 0.005,
        "embed_tokens_mean_abs": 0.005,
        "embed_tokens_mean_rtol": 0.001,
        "embed_tokens_cosine": 0.9999,
        "inputs_embeds_max_abs": 0.02,
        "inputs_embeds_rtol": 0.005,
        "inputs_embeds_scale_rtol": 0.005,
        "inputs_embeds_mean_abs": 0.005,
        "inputs_embeds_mean_rtol": 0.001,
        "inputs_embeds_cosine": 0.9999,
        "hidden_max_abs": 0.8,
        "hidden_rtol": 0.01,
        "hidden_scale_rtol": 0.005,
        "hidden_mean_abs": 0.2,
        "hidden_mean_rtol": 0.002,
        "hidden_cosine": 0.9999,
    },
    "L4": {
        "max_abs": 0.1,
        "rtol": 0.005,
        "scale_rtol": 0.002,
        "mean_abs": 0.02,
        "mean_rtol": 0.002,
        "cosine": 0.9999,
        "top1_min": 1.0,
        "top5_min": 0.99,
        "top10_min": 0.99,
        "top20_min": 0.99,
        "near_tie_margin": 1e-3,
        # FP16 can swap adjacent logits at a top-k rank boundary when the
        # gap is within ~1-2 fp16 ULPs.  If every token in the symmetric
        # difference lies within this relative boundary tolerance, the
        # rank-order swap is numerically explained rather than a regression.
        "topk_boundary_rtol": 0.002,
    },
    "L5": {
        "parse_success_min": 1.0,
        "stop_correct_min": 1.0,
        "coord_token_match_min": 0.995,
        "obj_count_match_min": 0.99,
        "obj_position_match_min": 0.99,
        "greedy_exact_min": 0.95,
        "token_match_min": 0.995,
        "task_iou_drop_max": 0.01,
        "empty_pred_rate_drop_max": 0.01,
    },
}


# M6 Phase 2 mask decoder parity thresholds. The official checkpoint upcasts
# the mask decoder to FP32 regardless of backbone dtype, and its alpha cascade
# stacks dozens of GroupNorm/Conv layers at S/1. FP32 accumulation-order
# differences therefore grow in raw absolute logit space (logit magnitude
# ~47), while relative error stays ~2e-4. Gates are magnitude/probability/
# segmentation-aware rather than raw logit atol; raw abs metrics are still
# recorded in the report.
MASK_DECODER_THRESHOLDS = {
    "threshold_version": MASK_DECODER_THRESHOLD_VERSION,
    "tolerance_model": "magnitude_probability_iou_aware_mask_v1",
    "graph_contract_version": GRAPH_CONTRACT_VERSION,
    "precision": "fp32",
    "logits_relmax_max": 1.0e-3,
    "logits_relmean_max": 3.0e-4,
    "prob_max_abs_max": 5.0e-3,
    "prob_mean_abs_max": 3.0e-4,
    "mask_iou_min": 0.995,
    "mask_at_0_5_mismatch_fraction_max": 5.0e-3,
    "coarse_logits_relmax_max": 1.0e-4,
    # v2: real-data single-object coarse head showed 2.6e-5 relative logit
    # error but 0.99982 IoU at 512x512 (~47 boundary pixels at prob 0.5);
    # 0.9999 was calibrated only on the synthetic parity smoke. 0.9995 keeps
    # a strong coarse gate while leaving boundary headroom for FP32
    # accumulation-order differences; full-res gates are unchanged.
    "coarse_iou_min": 0.9995,
    "note": (
        "Mask logits have large magnitude (~47) and a 1024x1024 alpha cascade; "
        "gates require relative logit error, sigmoid probability error, and "
        "thresholded mask IoU. Raw max/mean abs errors are recorded for audit. "
        "v2 recalibrated coarse_iou_min on the two real-data goldens."
    ),
}


def thresholds_for(precision: str) -> dict[str, Any]:
    if precision == "fp32":
        return THRESHOLDS
    if precision == "fp16":
        return FP16_THRESHOLDS
    raise ValueError(f"unsupported precision {precision!r}")


def precision_dir(precision: str) -> Path:
    if precision not in PRECISION_DIRS:
        raise ValueError(f"unsupported precision {precision!r}")
    return PRECISION_DIRS[precision]


def precision_np_dtype(precision: str):
    if precision == "fp32":
        return np.float32
    if precision == "fp16":
        return np.float16
    raise ValueError(f"unsupported precision {precision!r}")


# Graph interface contract pinned by M1 (see fixtures/graph_contract_v1.json).
GRAPH_CONTRACT = {
    "graph_contract_version": GRAPH_CONTRACT_VERSION,
    "opset": 21,
    "ir_version": 10,
    "variants": {
        "fp32": {
            "vision": "fp32/vision.onnx",
            "embed_tokens": "fp32/embed_tokens.onnx",
            "decoder": "fp32/decoder.onnx",
            "activation_dtype": "float32",
        },
        "fp16": {
            "vision": "fp16/vision.onnx",
            "embed_tokens": "fp16/embed_tokens.onnx",
            "decoder": "fp16/decoder.onnx",
            "activation_dtype": "float16",
        },
    },
    "graphs": {
        "vision": {
            "inputs": [
                {"name": "pixel_values", "dtype": "float32", "shape": ["N_patch", V_PATCH_INPUT_DIM]},
                {"name": "image_grid_thw", "dtype": "int64", "shape": [1, 3]},
            ],
            "outputs": [
                {"name": "image_features", "dtype": "float32", "shape": ["N_merged", V_OUT_HIDDEN]},
                {"name": "deepstack_features_0", "dtype": "float32", "shape": ["N_merged", V_OUT_HIDDEN]},
                {"name": "deepstack_features_1", "dtype": "float32", "shape": ["N_merged", V_OUT_HIDDEN]},
                {"name": "deepstack_features_2", "dtype": "float32", "shape": ["N_merged", V_OUT_HIDDEN]},
                # Phase 2 mask decoder pre-merge ViT maps at layers (5,11,17,23),
                # unshuffled to NCHW [1,1024,H,W] with the official Qwen
                # patch order [block_y, block_x, intra_y, intra_x].
                {"name": "premerge_features_0", "dtype": "float32", "shape": [1, V_HIDDEN, "H", "W"]},
                {"name": "premerge_features_1", "dtype": "float32", "shape": [1, V_HIDDEN, "H", "W"]},
                {"name": "premerge_features_2", "dtype": "float32", "shape": [1, V_HIDDEN, "H", "W"]},
                {"name": "premerge_features_3", "dtype": "float32", "shape": [1, V_HIDDEN, "H", "W"]},
            ],
        },
        "embed_tokens": {
            "inputs": [
                {"name": "input_ids", "dtype": "int64", "shape": ["B", "S"]},
                {"name": "image_features", "dtype": "float32", "shape": ["N_vis", T_HIDDEN]},
            ],
            "outputs": [
                {"name": "inputs_embeds", "dtype": "float32", "shape": ["B", "S", T_HIDDEN]},
            ],
        },
        "decoder": {
            "inputs": [
                {"name": "inputs_embeds", "dtype": "float32", "shape": ["B", "S", T_HIDDEN]},
                {"name": "attention_mask", "dtype": "int64", "shape": ["B", "capacity"]},
                {"name": "position_ids", "dtype": "int64", "shape": [3, "B", "S"]},
                {"name": "past_seq_len", "dtype": "int64", "shape": [1]},
                {"name": "deepstack_0", "dtype": "float32", "shape": ["B", "S", T_HIDDEN]},
                {"name": "deepstack_1", "dtype": "float32", "shape": ["B", "S", T_HIDDEN]},
                {"name": "deepstack_2", "dtype": "float32", "shape": ["B", "S", T_HIDDEN]},
            ]
            + [
                {
                    "name": f"past_key_values.{i}.{kind}",
                    "dtype": "float32",
                    "shape": ["B", T_KV_HEADS, "capacity", T_HEAD_DIM],
                }
                for i in range(T_LAYERS)
                for kind in ("key", "value")
            ],
            "outputs": [
                {"name": "logits", "dtype": "float32", "shape": ["B", VOCAB_SIZE]},
                {"name": "hidden_last_pre_norm", "dtype": "float32", "shape": ["B", 1, T_HIDDEN]},
            ]
            + [
                {
                    "name": f"present_key_values.{i}.{kind}",
                    "dtype": "float32",
                    "shape": ["B", T_KV_HEADS, "capacity", T_HEAD_DIM],
                }
                for i in range(T_LAYERS)
                for kind in ("key", "value")
            ],
        },
    },
    # Debug graphs are emitted outside the artifact directory (never shipped) to
    # obtain intermediate tensors for L1-L3; they share the exact same weights
    # and node definitions as the delivery graphs.
    "debug_graphs": {
        "vision_debug": {
            "outputs": ["image_features", "deepstack_features_0", "deepstack_features_1",
                        "deepstack_features_2", "premerge_features_0", "premerge_features_1",
                        "premerge_features_2", "premerge_features_3", "debug_pos_embeds",
                        "debug_rotary_cos", "debug_rotary_sin"] + [f"block_{i:02d}" for i in range(V_DEPTH)],
        },
        "decoder_debug": {
            "outputs": ["logits", "hidden_last_pre_norm", "layer27_out"]
            + [f"layer{i}_{kind}" for i in range(3) for kind in ("pre", "post")],
        },
    },
}

# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Official output parsing protocol (ported line-for-line from
# wevisone_vl.engine / M0 official_contract.json).  Python validation helper;
# the Go implementation in M2 must match these exact rules.
# ---------------------------------------------------------------------------
BOX_RE = re.compile(r"<box>(.*?)(?:</box>|$)", re.DOTALL | re.IGNORECASE)
SEG_RE = re.compile(r"<OBJ>", re.IGNORECASE)
COORD_RE = re.compile(r"<(\d{1,4})>")


def parse_seg_boxes(text: str) -> list[list[float]]:
    """Official engine.py::parse_seg_boxes (0..1000, x2>x1, y2>y1)."""
    text = (text or "").split("<|im_end|>", 1)[0]
    boxes: list[list[float]] = []
    for body in BOX_RE.findall(text):
        for prefix in SEG_RE.split(body)[:-1]:
            numbers = [int(value) for value in COORD_RE.findall(prefix)]
            if len(numbers) < 4:
                continue
            x1, y1, x2, y2 = numbers[-4:]
            if all(0 <= value <= 1000 for value in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
                boxes.append([x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0])
    return boxes


def parse_task_boxes(text: str) -> list[list[float]]:
    """M1 validation parser for all WeVisOne object-level + seg responses.

    - bodies containing <OBJ>: use official parse_seg_boxes verbatim;
    - bodies without <OBJ>: comma-separated groups of coordinate tokens
      (<0>..<1000>); each group must have >=4 numbers, last 4 in range and
      x2>x1, y2>y1.  Body 'none' (or any non-numeric rejection word) -> [].
    This helper is used only to compute L5 IoU metrics; runtime response
    parsing is a separate Go/M2 protocol port locked by M0 golden cases.
    """
    text = (text or "").split("<|im_end|>", 1)[0]
    boxes: list[list[float]] = []
    for body in BOX_RE.findall(text):
        if SEG_RE.search(body):
            boxes.extend(parse_seg_boxes(f"<box>{body}</box>"))
            continue
        for group in body.split(","):
            numbers = [int(value) for value in COORD_RE.findall(group)]
            if len(numbers) < 4:
                continue
            x1, y1, x2, y2 = numbers[-4:]
            if all(0 <= value <= 1000 for value in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
                boxes.append([x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0])
    return boxes


def is_coord_token_id(token_id: int) -> bool:
    return COORD_TOKEN_MIN_ID <= int(token_id) <= COORD_TOKEN_MAX_ID


def response_syntax_ok(text: str) -> bool:
    """Check the generated response is syntactically well-formed for L5.

    Empty response is allowed.  Accepted chunks (comma/space separated):
      optional <ref>...</ref> immediately followed by <box>...</box>
    Box body accepted if:
      * contains <OBJ>: every comma-separated segment ends with <OBJ> and has
        exactly 4 valid coordinate tokens before it (official seg box rule);
      * 'none' (case-insensitive): empty prediction;
      * comma-separated groups of >=4 coordinate tokens each (last 4 valid).
    """
    body = (text or "").split("<|im_end|>", 1)[0].strip()
    if not body:
        return True
    chunk_re = re.compile(
        r"(?:<ref>.*?</ref>)?<box>(.*?)</box>", re.DOTALL | re.IGNORECASE
    )
    pos = 0
    chunks = 0
    for m in chunk_re.finditer(body):
        gap = body[pos:m.start()].strip()
        if gap.strip(", "):
            return False
        chunk_body = m.group(1)
        if SEG_RE.search(chunk_body):
            parts = chunk_body.split(",")
            for part in parts:
                p = part.strip()
                if not SEG_RE.search(p):
                    return False
                prefix = SEG_RE.split(p)[0]
                nums = [int(v) for v in COORD_RE.findall(prefix)]
                # only coordinate tokens are allowed before <OBJ>
                leftover = COORD_RE.sub("", prefix).strip()
                if leftover or len(nums) != 4:
                    return False
                x1, y1, x2, y2 = nums
                if not (all(0 <= v <= 1000 for v in nums) and x2 > x1 and y2 > y1):
                    return False
        elif chunk_body.strip().lower() == "none":
            pass
        else:
            for group in chunk_body.split(","):
                nums = [int(v) for v in COORD_RE.findall(group)]
                leftover = COORD_RE.sub("", group).strip()
                if leftover or len(nums) < 4:
                    return False
                x1, y1, x2, y2 = nums[-4:]
                if not (all(0 <= v <= 1000 for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1):
                    return False
        pos = m.end()
        chunks += 1
    tail = body[pos:].strip()
    if tail.strip(", "):
        return False
    return chunks > 0


def ensure_dirs() -> None:
    for d in (FP32_DIR, DEBUG_DIR, GOLDEN_DIR, OUTPUT_DIR, FIXTURE_DIR, IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def git_head() -> str:
    import subprocess

    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True)
        return out.strip()
    except Exception:
        return "UNKNOWN"


def env_versions() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": sys.platform}
    try:
        import onnx

        info["onnx"] = onnx.__version__
    except Exception:
        pass
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
    except Exception:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_capability"] = list(torch.cuda.get_device_capability(0))
            info["cuda_memory_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        pass
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import tokenizers

        info["tokenizers"] = tokenizers.__version__
    except Exception:
        pass
    try:
        import PIL

        info["pillow"] = PIL.__version__
    except Exception:
        pass
    try:
        import numpy

        info["numpy"] = numpy.__version__
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# Safetensors reader (streaming, BF16 -> FP32 exact bit shift)
# ---------------------------------------------------------------------------
DTYPE_ITEMSIZE = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


class SafeTensorsReader:
    """Minimal safetensors reader supporting chunked BF16->FP32 streaming."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.f = open(self.path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        header = json.loads(self.f.read(n).decode("utf-8"))
        header.pop("__metadata__", None)
        self.header = header
        self.data_start = 8 + n
        self._keys = set(header)

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass

    def __enter__(self) -> "SafeTensorsReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def keys(self) -> list[str]:
        return list(self.header.keys())

    def info(self, name: str) -> tuple[str, tuple[int, ...], tuple[int, int]]:
        if name not in self.header:
            raise KeyError(f"missing tensor in safetensors: {name}")
        meta = self.header[name]
        return meta["dtype"], tuple(meta["shape"]), tuple(meta["data_offsets"])

    def _read_raw(self, name: str, row_start: int = 0, row_end: int | None = None) -> np.ndarray:
        dtype, shape, (beg, end) = self.info(name)
        if len(shape) == 0:
            if row_start != 0:
                raise ValueError("scalar tensor chunking not supported")
            self.f.seek(self.data_start + beg)
            raw = self.f.read(end - beg)
            return raw
        rows = shape[0]
        cols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        if row_end is None:
            row_end = rows
        isz = DTYPE_ITEMSIZE[dtype]
        row_bytes = cols * isz
        self.f.seek(self.data_start + beg + row_start * row_bytes)
        return self.f.read((row_end - row_start) * row_bytes)

    def read_f32(self, name: str) -> np.ndarray:
        """Read tensor as float32 numpy array (BF16 -> exact FP32 bit shift)."""
        dtype, shape, (beg, end) = self.info(name)
        self.f.seek(self.data_start + beg)
        raw = self.f.read(end - beg)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"unsupported dtype {dtype} for tensor {name}")

    def iter_f32_blocks(self, name: str, block_rows: int = 2048):
        """Yield (row_start, float32 block [rows, cols]) chunks of a 2D tensor."""
        dtype, shape, _ = self.info(name)
        if dtype not in ("BF16", "F32"):
            raise ValueError(f"unsupported dtype {dtype} for tensor {name}")
        if len(shape) < 1:
            yield 0, self.read_f32(name).reshape(1, 1)
            return
        rows = shape[0]
        cols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        for r0 in range(0, rows, block_rows):
            r1 = min(rows, r0 + block_rows)
            raw = np.frombuffer(self._read_raw(name, r0, r1), dtype=np.uint16 if dtype == "BF16" else np.float32)
            if dtype == "BF16":
                blk = (raw.astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, cols)
            else:
                blk = raw.reshape(r1 - r0, cols).copy()
            yield r0, blk

    def verify_hashes(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for fname, expected in SOURCE_FILES.items():
            p = SOURCE_DIR / fname
            if not p.exists():
                out[fname] = {"exists": False, "expected_blob_id": expected}
                continue
            actual = sha256_file(p)
            out[fname] = {
                "exists": True,
                "size_bytes": p.stat().st_size,
                "sha256": actual,
                "expected_blob_id": expected,
                "matches_expected": (actual == expected) if expected else None,
            }
        return out
