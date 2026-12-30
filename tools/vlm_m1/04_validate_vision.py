#!/usr/bin/env python3
"""M1: L1/L2 vision validation against FP32 HF goldens.

L1: vision debug internals (pos/rotary embeddings + ViT blocks 0..23).
L2: image_features + deepstack_features_0..2 (debug graph and delivery graph).

Uses two diagnostic goldens with full blocks:
  * vision_debug_4x4.npz   random pixels, grid [[1,4,4]] (M1_SEED)
  * vision_debug_14x22.npz real fixture pixels, grid [[1,14,22]]
The delivery fp32/vision.onnx is additionally verified on every fixture case.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import _common as C
import _validate_util as U

PRECISION = "fp32"
TH = C.THRESHOLDS
DEBUG_ROOT = C.DEBUG_DIR
NP_DTYPE = np.float32
EXPECTED_DTYPE = "float32"


def attach_per_token_errors(metric: dict, ref: np.ndarray, got: np.ndarray) -> None:
    """Record design §4.5.2 L2 per-token max abs error for [N_tokens, hidden] outputs."""
    if ref.shape != got.shape or ref.ndim < 2:
        metric["per_token_max_abs"] = None
        metric["per_token_error_available"] = False
        return
    if ref.dtype != np.float32:
        return
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    reduce_axes = tuple(range(1, ref.ndim))
    per_token = diff.max(axis=reduce_axes)
    metric["per_token_error_available"] = True
    metric["per_token_count"] = int(per_token.size)
    metric["per_token_max_abs"] = [float(x) for x in per_token.reshape(-1)]
    metric["per_token_max_abs_worst"] = float(per_token.max())
    metric["per_token_max_abs_argmax"] = int(np.argmax(per_token.reshape(-1)))
    metric["per_token_max_abs_mean"] = float(per_token.mean())


def reorder_premerge(block: np.ndarray, grid_thw: np.ndarray) -> np.ndarray:
    """Convert ViT token output [H*W,1024] in Qwen order
    (block_y, block_x, intra_y, intra_x) to NCHW [1,1024,H,W]."""
    thw = np.asarray(grid_thw).reshape(-1)
    h, w = int(thw[1]), int(thw[2])
    m = C.V_MERGE
    tok = np.asarray(block).reshape(h // m, w // m, m, m, C.V_HIDDEN)
    # [bh,bw,iy,ix,c] -> [bh,iy,bw,ix,c] -> [h,w,c] -> [1,c,h,w]
    hwc = tok.transpose(0, 2, 1, 3, 4).reshape(h, w, C.V_HIDDEN)
    return np.ascontiguousarray(hwc.transpose(2, 0, 1)[None])


PREMERGE_LAYERS = (5, 11, 17, 23)


def validate_debug(doc: dict) -> dict:
    spec_l1 = TH["L1"]
    spec_l2 = TH["L2"]
    debug_path = DEBUG_ROOT / "vision_debug.onnx"
    case_reports: dict[str, dict] = {}
    sess, load_s = U.make_session(debug_path, intra_threads=8)
    try:
        in_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        U.log(f"vision_debug inputs={in_names} outputs={len(out_names)}")
        for diag_name in ("vision_debug_4x4", "vision_debug_14x22"):
            gpath = C.GOLDEN_DIR / f"{diag_name}.npz"
            g = U.load_npz(gpath)
            t0 = time.time()
            res = sess.run(None, {
                "pixel_values": np.ascontiguousarray(g["pixel_values"], dtype=NP_DTYPE),
                "image_grid_thw": np.ascontiguousarray(g["image_grid_thw"]),
            })
            run_s = time.time() - t0
            got = dict(zip(out_names, res))
            U.log(f"{diag_name}: ORT {run_s:.3f}s, grid={g['image_grid_thw'].tolist()}")

            l1_tensors = {
                "debug_pos_embeds": U.check_tensor(
                    "debug_pos_embeds", g["debug_pos_embeds"], got["debug_pos_embeds"], spec_l1,
                    expected_dtype=EXPECTED_DTYPE,
                ),
                "debug_rotary_cos": U.check_tensor(
                    "debug_rotary_cos", g["debug_rotary_cos"], got["debug_rotary_cos"], spec_l1,
                    expected_dtype=EXPECTED_DTYPE,
                ),
                "debug_rotary_sin": U.check_tensor(
                    "debug_rotary_sin", g["debug_rotary_sin"], got["debug_rotary_sin"], spec_l1,
                    expected_dtype=EXPECTED_DTYPE,
                ),
            }
            for i in range(C.V_DEPTH):
                k = f"block_{i:02d}"
                l1_tensors[k] = U.check_tensor(k, g[k], got[k], spec_l1,
                                               expected_dtype=EXPECTED_DTYPE)
            l2_tensors = {
                "image_features": U.check_tensor(
                    "image_features", g["image_features"], got["image_features"], spec_l2,
                    expected_dtype=EXPECTED_DTYPE,
                ),
            }
            attach_per_token_errors(l2_tensors["image_features"], g["image_features"], got["image_features"])
            for k in range(3):
                key = f"deepstack_features_{k}"
                l2_tensors[key] = U.check_tensor(key, g[key], got[key], spec_l2,
                                                 expected_dtype=EXPECTED_DTYPE)
                attach_per_token_errors(l2_tensors[key], g[key], got[key])
            # Phase 2 pre-merge features are unshuffled views of block_05/11/17/23
            # hidden states; validate them at L1 against the same HF golden tensors.
            premerge_tensors = {}
            for k, layer in enumerate(PREMERGE_LAYERS):
                key = f"premerge_features_{k}"
                ref = reorder_premerge(g[f"block_{layer:02d}"], g["image_grid_thw"])
                premerge_tensors[key] = U.check_tensor(key, ref, got[key], spec_l1,
                                                       expected_dtype=EXPECTED_DTYPE)
                attach_per_token_errors(premerge_tensors[key], ref, got[key])

            case_reports[diag_name] = {
                "golden_file": gpath.name,
                "golden_sha256": C.sha256_file(gpath),
                "image_grid_thw": g["image_grid_thw"].tolist(),
                "run_seconds": round(run_s, 4),
                "L1": {"tensors": l1_tensors, "summary": U.tensor_summary(l1_tensors)},
                "L2": {"tensors": l2_tensors, "summary": U.tensor_summary(l2_tensors)},
                "premerge_L1": {
                    "tensors": premerge_tensors,
                    "summary": U.tensor_summary(premerge_tensors),
                },
            }
            U.log(
                f"{diag_name}: L1 pass={case_reports[diag_name]['L1']['summary']['pass']} "
                f"(worst ratio={case_reports[diag_name]['L1']['summary']['worst_max_excess_ratio']:.3e}), "
                f"L2 pass={case_reports[diag_name]['L2']['summary']['pass']} "
                f"(img max_abs={l2_tensors['image_features']['max_abs']:.3e}), "
                f"premerge L1 pass={case_reports[diag_name]['premerge_L1']['summary']['pass']}"
            )
    finally:
        U.close_session(sess)
        gc.collect()
    return {
        "artifact": U.artifact_meta(debug_path),
        "session_load_seconds": round(load_s, 3),
        "input_names": in_names,
        "output_names": out_names,
        "cases": case_reports,
        "L1_pass": all(
            c["L1"]["summary"]["pass"] and c["premerge_L1"]["summary"]["pass"]
            for c in case_reports.values()
        ),
        "L2_pass": all(c["L2"]["summary"]["pass"] for c in case_reports.values()),
    }


def validate_delivery(doc: dict) -> dict:
    spec_l2 = TH["L2"]
    path = C.precision_dir(PRECISION) / "vision.onnx"
    sess, load_s = U.make_session(path, intra_threads=8)
    case_reports: dict[str, dict] = {}
    try:
        in_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        U.log(f"vision.onnx inputs={in_names} outputs={out_names}")
        for case in doc["cases"]:
            cid = case["id"]
            gpath = C.GOLDEN_DIR / f"case_{cid}.npz"
            g = U.load_npz(gpath)
            t0 = time.time()
            res = sess.run(None, {
                "pixel_values": np.ascontiguousarray(g["pixel_values"], dtype=NP_DTYPE),
                "image_grid_thw": np.ascontiguousarray(g["image_grid_thw"]),
            })
            run_s = time.time() - t0
            got = dict(zip(out_names, res))
            tensors = {
                "image_features": U.check_tensor(
                    "image_features", g["vision_image_features"], got["image_features"], spec_l2,
                    expected_dtype=EXPECTED_DTYPE,
                ),
            }
            attach_per_token_errors(tensors["image_features"], g["vision_image_features"], got["image_features"])
            for k in range(3):
                key = f"deepstack_features_{k}"
                tensors[key] = U.check_tensor(
                    key, g[f"vision_deepstack_{k}"], got[key], spec_l2,
                    expected_dtype=EXPECTED_DTYPE,
                )
                attach_per_token_errors(tensors[key], g[f"vision_deepstack_{k}"], got[key])
            summary = U.tensor_summary(tensors)
            case_reports[cid] = {
                "golden_file": gpath.name,
                "image_grid_thw": g["image_grid_thw"].tolist(),
                "image_size": [case["image"]["width"], case["image"]["height"]],
                "run_seconds": round(run_s, 4),
                "tensors": tensors,
                "summary": summary,
            }
            U.log(
                f"vision.onnx {cid}: pass={summary['pass']} "
                f"img max={tensors['image_features']['max_abs']:.3e} "
                f"mean={tensors['image_features']['mean_abs']:.3e} "
                f"cos={tensors['image_features']['cosine']:.9f} ratio={tensors['image_features']['max_excess_ratio']:.3e}"
            )
        # Verify the Phase 2 pre-merge outputs on the two HF-golden diagnostic
        # grids (their goldens include every block_XX output). These outputs
        # are raw ViT hidden maps (same scale as block_XX), so they are gated
        # at L1 rather than the post-merger L2 threshold.
        spec_premerge = TH["L1"]
        for diag_name in ("vision_debug_4x4", "vision_debug_14x22"):
            gpath = C.GOLDEN_DIR / f"{diag_name}.npz"
            g = U.load_npz(gpath)
            t0 = time.time()
            res = sess.run(None, {
                "pixel_values": np.ascontiguousarray(g["pixel_values"], dtype=NP_DTYPE),
                "image_grid_thw": np.ascontiguousarray(g["image_grid_thw"]),
            })
            run_s = time.time() - t0
            got = dict(zip(out_names, res))
            tensors = {}
            for k, layer in enumerate(PREMERGE_LAYERS):
                key = f"premerge_features_{k}"
                ref = reorder_premerge(g[f"block_{layer:02d}"], g["image_grid_thw"])
                tensors[key] = U.check_tensor(key, ref, got[key], spec_premerge,
                                              expected_dtype=EXPECTED_DTYPE)
                attach_per_token_errors(tensors[key], ref, got[key])
            summary = U.tensor_summary(tensors)
            case_reports[f"{diag_name}_premerge"] = {
                "golden_file": gpath.name,
                "image_grid_thw": g["image_grid_thw"].tolist(),
                "run_seconds": round(run_s, 4),
                "level": "L1",
                "tensors": tensors,
                "summary": summary,
            }
            U.log(
                f"vision.onnx {diag_name} premerge: pass={summary['pass']} "
                f"worst_ratio={summary['worst_max_excess_ratio']:.3e}"
            )
    finally:
        U.close_session(sess)
        gc.collect()
    return {
        "artifact": U.artifact_meta(path),
        "session_load_seconds": round(load_s, 3),
        "input_names": in_names,
        "output_names": out_names,
        "cases": case_reports,
        "L1_diagnostics_pass": all(
            c["summary"]["pass"] for c in case_reports.values() if c.get("level") == "L1"
        ),
        "L2_pass": all(
            c["summary"]["pass"] for c in case_reports.values() if "level" not in c
        ),
    }


def main() -> int:
    global PRECISION, TH, DEBUG_ROOT, NP_DTYPE, EXPECTED_DTYPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = ap.parse_args()
    PRECISION = args.precision
    TH = C.thresholds_for(PRECISION)
    DEBUG_ROOT = C.DEBUG_DIR if PRECISION == "fp32" else C.DEBUG_FP16_DIR
    NP_DTYPE = C.precision_np_dtype(PRECISION)
    EXPECTED_DTYPE = "float32" if PRECISION == "fp32" else "float16"
    t0 = time.time()
    C.ensure_dirs()
    doc = C.load_json(C.FIXTURE_DIR / "m1_golden.json")
    src = U.verify_sources()
    dbg = validate_debug(doc)
    delivery = validate_delivery(doc)
    sample_ids = ["vision_debug_4x4", "vision_debug_14x22"] + [c["id"] for c in doc["cases"]]
    report = U.std_header(
        "tools/vlm_m1/04_validate_vision.py", ["L1", "L2"], sample_ids=sample_ids,
        precision=PRECISION,
    )
    report["source_files"] = src
    report["vision_debug"] = dbg
    report["vision_delivery"] = delivery
    report["summary"] = {
        "L1_pass": bool(dbg["L1_pass"] and delivery["L1_diagnostics_pass"]),
        "L2_pass": bool(dbg["L2_pass"] and delivery["L2_pass"]),
        "vision_debug_L1_pass": dbg["L1_pass"],
        "vision_debug_L2_pass": dbg["L2_pass"],
        "vision_delivery_L1_diagnostics_pass": delivery["L1_diagnostics_pass"],
        "vision_delivery_L2_pass": delivery["L2_pass"],
        "duration_seconds": round(time.time() - t0, 2),
    }
    report["pass"] = bool(report["summary"]["L1_pass"] and report["summary"]["L2_pass"])
    U.write_report(
        f"validation_L1_L2_vision_{PRECISION}.json" if PRECISION != "fp32" else "validation_L1_L2_vision.json",
        report,
    )
    U.log(f"DONE L1={report['summary']['L1_pass']} L2={report['summary']['L2_pass']} "
          f"total={report['summary']['duration_seconds']}s")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
