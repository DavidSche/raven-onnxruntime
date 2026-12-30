#!/usr/bin/env python3
"""M6 Phase 2: export the official WeVisOne-VL mask decoder to FP32 ONNX.

Sources:
  <SOURCE_DIR>/mask_decoder.pt  (official checkpoint sidecar:
    keys: state_dict / cfg / seg_token_id / spatial_merge_size)

Outputs:
  <ARTIFACT_ROOT>/fp32/mask_decoder.onnx (+ mask_decoder.onnx.data)
  <WORK_ROOT>/debug_graphs/mask_decoder_debug.onnx (+ hardlinked blob, never shipped)
  <M6_OUTPUT_DIR>/export_record_mask_decoder.json

The graph is FP32-only: the official WeVisOneMaskDecoder.forward explicitly
upcasts itself to FP32 regardless of the backbone dtype.  It uses only standard
ONNX opset 21 operators (norms decomposed into reductions, no fused-norm /
contrib dependency) and shares the M1 WeightStore / GraphBuilder machinery.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
M1_DIR = HERE.parent / "vlm_m1"
for p in (str(HERE), str(M1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import _common as C
import _mask_onnx as M
from _onnx_graph import WeightStore, graph_operator_counts, save_model

PRECISION = "fp32"
ACTIVATION_DTYPE = "float32"
EXPORTER_VERSION = C.EXPORTER_VERSION


def log(msg: str) -> None:
    print(f"[mask-export] {msg}", flush=True)


def load_sidecar(path: Path):
    import hashlib

    actual = C.sha256_file(path)
    expected = C.SOURCE_FILES["mask_decoder.pt"]
    if actual != expected:
        raise RuntimeError(
            f"mask_decoder.pt hash mismatch: got {actual}, expected {expected}"
        )
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"mask_decoder.pt: expected dict, got {type(ckpt).__name__}")
    missing = [k for k in ("state_dict", "cfg", "seg_token_id", "spatial_merge_size") if k not in ckpt]
    if missing:
        raise RuntimeError(f"mask_decoder.pt missing keys: {missing}")
    sd = ckpt["state_dict"]
    cfg = dict(ckpt["cfg"])
    if not isinstance(sd, dict):
        raise RuntimeError("mask_decoder.pt state_dict is not a dict")
    return ckpt, sd, cfg, actual


def validate_contract(cfg: dict[str, Any], sd: dict[str, Any], ckpt: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "architecture_version": "wevisone_vl_v1",
        "hidden_dim": M.HIDDEN,
        "transformer_heads": M.HEADS,
        "transformer_ffn_dim": M.FFN,
        "transformer_layers": M.TRANSFORMER_LAYERS,
        "msda_encoder_layers": M.ENCODER_LAYERS,
        "msda_num_levels": M.LEVELS,
        "msda_num_points": M.POINTS,
        "num_fourier_freqs": M.NUM_FREQS,
        "mask_feature_dim": M.MASK_DIM,
        "alpha_cascade_dim": M.ALPHA_DIM,
        "alpha_cascade_blocks": 2,
        "group_norm_groups": M.GN_GROUPS,
        "stem_mid_dim": M.STEM_MID,
        "cnn_image_size": M.CNN_SIZE,
        "vision_feature_layers": list(M.VISION_FEATURE_LAYERS),
    }
    mismatches = []
    for k, want in expected.items():
        if cfg.get(k) != want:
            mismatches.append(f"{k}: cfg={cfg.get(k)!r} builder={want!r}")
    if mismatches:
        raise RuntimeError("mask_decoder cfg/builder drift: " + "; ".join(mismatches))
    if int(ckpt["spatial_merge_size"]) != M.SPATIAL_MERGE:
        raise RuntimeError(
            f"spatial_merge_size={ckpt['spatial_merge_size']} != {M.SPATIAL_MERGE}"
        )
    non_f32 = [
        k for k, v in sd.items()
        if getattr(v, "dtype", None) is not None and str(v.dtype) != "torch.float32"
    ]
    if non_f32:
        raise RuntimeError(f"mask_decoder state_dict has non-float32 tensors: {non_f32[:5]}")
    params = int(sum(int(v.numel()) for v in sd.values()))
    prefixes: dict[str, int] = {}
    for k in sd:
        head = k.split(".", 1)[0]
        prefixes[head] = prefixes.get(head, 0) + 1
    return {
        "cfg": cfg,
        "seg_token_id": int(ckpt["seg_token_id"]),
        "spatial_merge_size": int(ckpt["spatial_merge_size"]),
        "tensor_count": len(sd),
        "parameter_count": params,
        "tensor_prefixes": dict(sorted(prefixes.items())),
        "dtype": "torch.float32",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true", help="also emit debug graph (default: on)")
    ap.add_argument("--no-debug", action="store_true")
    args = ap.parse_args()
    emit_debug = not args.no_debug

    t0 = time.time()
    C.ensure_dirs()
    C.M6_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = C.precision_dir(PRECISION)
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar = C.SOURCE_DIR / "mask_decoder.pt"
    ckpt, sd, cfg, sidecar_sha = load_sidecar(sidecar)
    contract = validate_contract(cfg, sd, ckpt)
    log(
        f"loaded sidecar: {contract['tensor_count']} tensors, "
        f"{contract['parameter_count']} params, seg_token_id={contract['seg_token_id']}"
    )

    st = M.TorchStateDictReader(sd)
    ws = WeightStore(out_dir, "mask_decoder.onnx.data", st, dtype="float32")
    try:
        M.add_mask_decoder_weights(ws, st)
        g = M.build_mask_decoder(ws, debug_outputs=False)
        model = g.build_proto()
        debug_model = None
        if emit_debug:
            dg = M.build_mask_decoder(ws, debug_outputs=True)
            debug_model = dg.build_proto()
        ws.finish()
        save_model(out_dir / "mask_decoder.onnx", model, check=True)
        if emit_debug:
            C.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            debug_blob = C.DEBUG_DIR / "mask_decoder.onnx.data"
            if debug_blob.exists():
                debug_blob.unlink()
            os.link(out_dir / "mask_decoder.onnx.data", debug_blob)
            save_model(C.DEBUG_DIR / "mask_decoder_debug.onnx", debug_model, check=False)
    except Exception:
        ws.abort()
        raise

    rec: dict[str, Any] = {
        "exporter_version": EXPORTER_VERSION,
        "precision": PRECISION,
        "activation_dtype": ACTIVATION_DTYPE,
        "git_head": C.git_head(),
        "graph_contract_version": C.GRAPH_CONTRACT_VERSION,
        "source_revision": f"{C.MODEL_ID}@{C.MODEL_COMMIT}",
        "sources": {
            "mask_decoder.pt": {
                "sha256": sidecar_sha,
                "bytes": sidecar.stat().st_size,
                "provenance": "official checkpoint sidecar",
            }
        },
        "mask_decoder_contract": {
            **contract,
            "graph_inputs": [
                {"name": "cnn_image", "dtype": "float32", "shape": [1, 3, M.CNN_SIZE, M.CNN_SIZE]},
                *[
                    {"name": f"premerge_features_{k}", "dtype": "float32",
                     "shape": [1, 1024, "H", "W"]}
                    for k in range(M.LEVELS)
                ],
                {"name": "t_seg", "dtype": "float32", "shape": ["Q", M.LLM_DIM]},
                {"name": "boxes", "dtype": "float32", "shape": ["Q", 4]},
            ],
            "graph_outputs": [
                {"name": "mask_logits", "dtype": "float32", "shape": ["Q", M.CNN_SIZE, M.CNN_SIZE]},
                {"name": "mask_logits_aux", "dtype": "float32", "shape": ["Q", M.PIXEL_S2, M.PIXEL_S2]},
                {"name": "mask_logits_coarse", "dtype": "float32", "shape": ["Q", M.PIXEL_S2, M.PIXEL_S2]},
                {"name": "mask_logits_lowres", "dtype": "float32", "shape": ["Q", M.PIXEL_S2, M.PIXEL_S2]},
            ],
            "cnn_rgb_contract": {
                "decoder_image_size": M.CNN_SIZE,
                "resampling": "PIL.Image.Resampling.BICUBIC",
                "layout": "NCHW RGB float32 [0,1]",
                "resize": "anisotropic square resize of original RGB",
                "note": "imageproc.Process smart-resize output must never feed the mask decoder CNN",
            },
            "vision_premerge": {
                "layers": list(M.VISION_FEATURE_LAYERS),
                "layout": "NCHW [1,1024,H,W], Qwen patch order block_y_block_x_intra_y_intra_x",
                "capture_point": "raw ViT block output before DeepStack/final merger",
            },
            "cpu_mem_arena_required": False,
        },
        "env": C.env_versions(),
        "started_at_unix": int(time.time()),
        "graphs": {
            "mask_decoder": {
                "path": f"{PRECISION}/mask_decoder.onnx",
                "sha256": C.sha256_file(out_dir / "mask_decoder.onnx"),
                "bytes": (out_dir / "mask_decoder.onnx").stat().st_size,
                "blob": f"{PRECISION}/mask_decoder.onnx.data",
                "blob_sha256": C.sha256_file(out_dir / "mask_decoder.onnx.data"),
                "blob_bytes": (out_dir / "mask_decoder.onnx.data").stat().st_size,
                "ops": graph_operator_counts(model),
                "external_tensors": ws.external_meta,
                "inline_tensors": ws.inline_meta,
                "build_seconds": round(time.time() - t0, 2),
                **(
                    {
                        "debug": {
                            "path": str((C.DEBUG_DIR / "mask_decoder_debug.onnx").relative_to(C.DEBUG_DIR.parent)),
                            "sha256": C.sha256_file(C.DEBUG_DIR / "mask_decoder_debug.onnx"),
                            "ops": graph_operator_counts(debug_model),
                        }
                    }
                    if emit_debug and debug_model is not None
                    else {}
                ),
            }
        },
        "finished_at_unix": int(time.time()),
        "total_seconds": round(time.time() - t0, 2),
    }
    rec_path = C.M6_OUTPUT_DIR / "export_record_mask_decoder.json"
    C.dump_json(rec_path, rec)
    log(
        f"saved {out_dir / 'mask_decoder.onnx'} "
        f"({rec['graphs']['mask_decoder']['bytes']} B, "
        f"blob {rec['graphs']['mask_decoder']['blob_bytes']} B), record={rec_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
