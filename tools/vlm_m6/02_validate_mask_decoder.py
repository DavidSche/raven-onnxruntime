#!/usr/bin/env python3
"""M6 Phase 2: official parity validation for fp32/mask_decoder.onnx.

For each real-data golden under <M6_WORK_ROOT>/golden:
  * verify the golden file/array hashes and the pinned CNN input hash;
  * run the official PyTorch WeVisOneMaskDecoder in FP32 (CPU) from the
    checkpoint sidecar;
  * run the delivery FP32 mask_decoder.onnx in ORT CPU (CPU memory arena
    disabled: the 1024x1024 S/1 cascade needs one large temporary buffer);
  * compare mask_logits, mask_logits_aux, mask_logits_coarse and
    mask_logits_lowres with the magnitude/probability/IoU-aware thresholds in
    _common.MASK_DECODER_THRESHOLDS (raw absolute errors are recorded too).

The resulting report is consumed by tools/vlm_m1/07_write_manifest.py and
verified by tools/vlm_m1/08_verify_artifact.py.
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
M1_DIR = HERE.parent / "vlm_m1"
for p in (str(HERE), str(M1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

import _common as C
import _validate_util as U

REPO = HERE.parents[1]
DEFAULT_OFFICIAL_REPO = REPO.parent / "_vlm_m0" / "official_repo"
OFFICIAL_REPO = Path(os.environ.get("RAVEN_VLM_OFFICIAL_REPO", str(DEFAULT_OFFICIAL_REPO)))
if str(OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_REPO))

REPORT_PATH = C.M6_OUTPUT_DIR / "validation_mask_decoder_fp32.json"
GOLDEN_INDEX_PATH = C.M6_GOLDEN_DIR / "mask_decoder_golden.json"
EXPECTED_OUTPUTS = (
    "mask_logits",
    "mask_logits_aux",
    "mask_logits_coarse",
    "mask_logits_lowres",
)


def log(msg: str) -> None:
    print(f"[mask-validate] {msg}", flush=True)


def sha256_array(a: np.ndarray) -> str:
    return C.sha256_bytes(np.ascontiguousarray(a).tobytes())


def sigmoid64(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-a))


def compare_logits(
    ref: np.ndarray,
    got: np.ndarray,
    *,
    kind: str,
    th: dict[str, Any],
) -> dict[str, Any]:
    """Compare logits with magnitude/probability/IoU metrics and gates."""
    ref_a = np.asarray(ref, dtype=np.float32)
    got_a = np.asarray(got, dtype=np.float32)
    out: dict[str, Any] = {
        "ref_shape": list(ref_a.shape),
        "got_shape": list(got_a.shape),
        "ref_dtype": str(ref_a.dtype),
        "got_dtype": str(got_a.dtype),
    }
    shape_ok = ref_a.shape == got_a.shape
    out["checks"] = {"shape": shape_ok}
    if not shape_ok:
        out["pass"] = False
        return out
    finite = bool(np.isfinite(ref_a).all() and np.isfinite(got_a).all())
    out["checks"]["finite"] = finite
    diff = np.abs(got_a.astype(np.float64) - ref_a.astype(np.float64))
    ref_abs = np.abs(ref_a.astype(np.float64))
    ref_absmax = float(ref_abs.max()) + 1e-30
    ref_absmean = float(ref_abs.mean()) + 1e-30
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    relmax = max_abs / ref_absmax
    relmean = mean_abs / ref_absmean

    prob_ref = sigmoid64(ref_a)
    prob_got = sigmoid64(got_a)
    prob_diff = np.abs(prob_got - prob_ref)
    prob_max_abs = float(prob_diff.max())
    prob_mean_abs = float(prob_diff.mean())
    mask_ref = prob_ref > 0.5
    mask_got = prob_got > 0.5
    mismatches = int(np.count_nonzero(mask_ref != mask_got))
    total = int(mask_ref.size)
    inter = float(np.count_nonzero(mask_ref & mask_got))
    union = float(np.count_nonzero(mask_ref | mask_got))
    iou = 1.0 if union == 0.0 else inter / union
    mismatch_fraction = mismatches / float(total)

    out.update({
        "ref_absmax": ref_absmax,
        "ref_absmean": ref_absmean,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "relmax": relmax,
        "relmean": relmean,
        "prob_max_abs": prob_max_abs,
        "prob_mean_abs": prob_mean_abs,
        "mask_iou": iou,
        "mask_at_0_5_mismatch_count": mismatches,
        "mask_at_0_5_element_count": total,
        "mask_at_0_5_mismatch_fraction": mismatch_fraction,
    })

    if kind == "coarse":
        out["checks"]["logits_relmax"] = relmax <= th["coarse_logits_relmax_max"]
        out["checks"]["mask_iou"] = iou >= th["coarse_iou_min"]
    else:
        out["checks"]["logits_relmax"] = relmax <= th["logits_relmax_max"]
        out["checks"]["logits_relmean"] = relmean <= th["logits_relmean_max"]
        out["checks"]["prob_max_abs"] = prob_max_abs <= th["prob_max_abs_max"]
        out["checks"]["prob_mean_abs"] = prob_mean_abs <= th["prob_mean_abs_max"]
        out["checks"]["mask_iou"] = iou >= th["mask_iou_min"]
        out["checks"]["mask_at_0_5_mismatch_fraction"] = (
            mismatch_fraction <= th["mask_at_0_5_mismatch_fraction_max"]
        )
    out["pass"] = bool(finite and all(out["checks"].values()))
    return out


def verify_golden(case_id: str, meta: dict[str, Any]) -> dict[str, np.ndarray]:
    path = C.M6_GOLDEN_DIR / meta["file"]
    if not path.is_file():
        raise FileNotFoundError(f"missing mask decoder golden: {path}")
    if C.sha256_file(path) != meta["sha256"]:
        raise RuntimeError(f"{path.name}: golden file sha256 drift")
    if path.stat().st_size != meta["bytes"]:
        raise RuntimeError(f"{path.name}: golden byte size drift")
    arrays = U.load_npz(path)
    for name, want in meta["arrays"].items():
        if name not in arrays:
            raise RuntimeError(f"{path.name}: missing array {name}")
        got = arrays[name]
        if list(got.shape) != want["shape"] or str(got.dtype) != want["dtype"]:
            raise RuntimeError(
                f"{path.name}:{name}: shape/dtype drift {got.shape}/{got.dtype} "
                f"!= {want['shape']}/{want['dtype']}"
            )
        if sha256_array(got) != want["sha256"]:
            raise RuntimeError(f"{path.name}:{name}: array sha256 drift")
    for k in ("cnn_image", "t_seg", "boxes"):
        if k not in arrays:
            raise RuntimeError(f"{path.name}: missing array {k}")
    for k in range(4):
        if f"premerge_features_{k}" not in arrays:
            raise RuntimeError(f"{path.name}: missing premerge_features_{k}")
    if sha256_array(arrays["cnn_image"]) != meta["cnn_sha256_float32_chw"]:
        raise RuntimeError(f"{path.name}: cnn_image sha256 != pinned M2 contract")
    log(f"{case_id}: golden verified ({path.name}, sha={meta['sha256'][:16]}...)")
    return arrays


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    C.M6_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    th = C.MASK_DECODER_THRESHOLDS

    import onnxruntime as ort
    import torch
    from wevisone_vl.config import Qwen3VLSegConfig
    from wevisone_vl.mask_decoder import WeVisOneMaskDecoder

    U.log("M6 mask decoder validation start")
    src = U.verify_sources()
    golden_index_path = GOLDEN_INDEX_PATH
    index = C.load_json(golden_index_path)
    if index.get("threshold_version") != C.MASK_DECODER_THRESHOLD_VERSION:
        raise RuntimeError(
            f"golden index threshold_version {index.get('threshold_version')!r} "
            f"!= {C.MASK_DECODER_THRESHOLD_VERSION!r}"
        )
    if index.get("source_mask_decoder_sha256") != C.SOURCE_FILES["mask_decoder.pt"]:
        raise RuntimeError("golden index mask_decoder sha256 mismatch")

    # Reference model: official checkpoint sidecar, strict load, FP32 CPU.
    sidecar_path = C.SOURCE_DIR / "mask_decoder.pt"
    if C.sha256_file(sidecar_path) != C.SOURCE_FILES["mask_decoder.pt"]:
        raise RuntimeError("mask_decoder.pt sha256 drift")
    sidecar = torch.load(str(sidecar_path), map_location="cpu", weights_only=True)
    cfg = Qwen3VLSegConfig.from_dict(sidecar["cfg"])
    ref_model = WeVisOneMaskDecoder([1024] * 4, 2048, cfg)
    missing, unexpected = ref_model.load_state_dict(sidecar["state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"official reference strict load failed: {missing} {unexpected}")
    ref_model.eval()
    ref_model.float()

    graph_path = C.precision_dir("fp32") / "mask_decoder.onnx"
    U.log(f"loading mask decoder graph {graph_path}")
    ort.set_default_logger_severity(3)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Required by contract: the 1024x1024 alpha cascade allocates one ~1.6 GB
    # ReorderInput buffer; enabling the CPU arena causes allocation failures.
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    t1 = time.time()
    sess = ort.InferenceSession(str(graph_path), so, providers=["CPUExecutionProvider"])
    load_s = time.time() - t1
    U.log(f"loaded mask_decoder.onnx in {load_s:.2f}s arena=False")

    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    expected_inputs = [
        "cnn_image",
        *[f"premerge_features_{k}" for k in range(4)],
        "t_seg",
        "boxes",
    ]
    if sorted(in_names) != sorted(expected_inputs):
        raise RuntimeError(f"mask_decoder inputs drift: {in_names} != {expected_inputs}")
    if sorted(out_names) != sorted(EXPECTED_OUTPUTS):
        raise RuntimeError(f"mask_decoder outputs drift: {out_names} != {list(EXPECTED_OUTPUTS)}")

    case_reports: dict[str, dict[str, Any]] = {}
    try:
        for case_id, meta in index["cases"].items():
            arrays = verify_golden(case_id, meta)
            cnn = np.asarray(arrays["cnn_image"], dtype=np.float32)
            feats = [
                np.asarray(arrays[f"premerge_features_{k}"], dtype=np.float32)
                for k in range(4)
            ]
            t_seg = np.asarray(arrays["t_seg"], dtype=np.float32)
            boxes = np.asarray(arrays["boxes"], dtype=np.float32)
            grid_hw = (int(feats[0].shape[-2]), int(feats[0].shape[-1]))
            if grid_hw != tuple(meta["grid_hw"]):
                raise RuntimeError(f"{case_id}: grid_hw {grid_hw} != {meta['grid_hw']}")
            q = int(t_seg.shape[0])
            if q != boxes.shape[0]:
                raise RuntimeError(f"{case_id}: Q mismatch t_seg={t_seg.shape} boxes={boxes.shape}")

            t1 = time.time()
            with torch.no_grad():
                torch_out = ref_model(
                    torch.from_numpy(cnn),
                    [torch.from_numpy(f) for f in feats],
                    torch.from_numpy(t_seg),
                    torch.from_numpy(boxes),
                    grid_hw,
                )
            torch_seconds = time.time() - t1
            refs = {k: v.detach().float().cpu().numpy() for k, v in torch_out.items()}
            for name in EXPECTED_OUTPUTS:
                if name not in refs:
                    raise RuntimeError(f"official reference missing output {name}")

            feed = {
                "cnn_image": np.ascontiguousarray(cnn, dtype=np.float32),
                "t_seg": np.ascontiguousarray(t_seg, dtype=np.float32),
                "boxes": np.ascontiguousarray(boxes, dtype=np.float32),
            }
            for k in range(4):
                feed[f"premerge_features_{k}"] = np.ascontiguousarray(feats[k], dtype=np.float32)
            t1 = time.time()
            ort_res = sess.run(out_names, feed)
            ort_seconds = time.time() - t1
            gots = dict(zip(out_names, ort_res))

            outputs: dict[str, dict[str, Any]] = {}
            outputs["mask_logits"] = compare_logits(
                refs["mask_logits"], gots["mask_logits"], kind="full", th=th
            )
            outputs["mask_logits_aux"] = compare_logits(
                refs["mask_logits_aux"], gots["mask_logits_aux"], kind="full", th=th
            )
            outputs["mask_logits_coarse"] = compare_logits(
                refs["mask_logits_coarse"], gots["mask_logits_coarse"], kind="coarse", th=th
            )
            outputs["mask_logits_lowres"] = compare_logits(
                refs["mask_logits_lowres"], gots["mask_logits_lowres"], kind="coarse", th=th
            )
            # lowres is an alias of coarse in the official contract.
            outputs["mask_logits_lowres"]["checks"]["equals_coarse_ref"] = bool(
                np.array_equal(refs["mask_logits_lowres"], refs["mask_logits_coarse"])
            )
            outputs["mask_logits_lowres"]["checks"]["equals_coarse_got"] = bool(
                np.array_equal(gots["mask_logits_lowres"], gots["mask_logits_coarse"])
            )
            outputs["mask_logits_lowres"]["pass"] = bool(
                outputs["mask_logits_lowres"]["pass"]
                and outputs["mask_logits_lowres"]["checks"]["equals_coarse_ref"]
                and outputs["mask_logits_lowres"]["checks"]["equals_coarse_got"]
            )
            case_pass = all(o["pass"] for o in outputs.values())
            full = outputs["mask_logits"]
            coarse = outputs["mask_logits_coarse"]
            case_reports[case_id] = {
                "title": meta.get("title"),
                "golden_file": meta["file"],
                "golden_sha256": meta["sha256"],
                "image_grid_thw": meta["image_grid_thw"],
                "grid_hw": list(grid_hw),
                "q_objects": q,
                "obj_token_indices": meta.get("obj_token_indices"),
                "torch_seconds": round(torch_seconds, 3),
                "ort_seconds": round(ort_seconds, 3),
                "outputs": outputs,
                "pass": case_pass,
            }
            U.log(
                f"{case_id}: pass={case_pass} "
                f"full relmax={full['relmax']:.3e} relmean={full['relmean']:.3e} "
                f"prob_max={full['prob_max_abs']:.3e} iou={full['mask_iou']:.8f} "
                f"mismatch={full['mask_at_0_5_mismatch_count']}/{full['mask_at_0_5_element_count']}; "
                f"coarse relmax={coarse['relmax']:.3e} iou={coarse['mask_iou']:.8f}; "
                f"torch={torch_seconds:.2f}s ort={ort_seconds:.2f}s"
            )
    finally:
        del sess
        gc.collect()

    fulls = [c["outputs"]["mask_logits"] for c in case_reports.values()]
    coarses = [c["outputs"]["mask_logits_coarse"] for c in case_reports.values()]
    all_pass = all(c["pass"] for c in case_reports.values())

    tools_m6_hashes = {
        p.name: C.sha256_file(p) for p in sorted(HERE.glob("*.py"))
    }
    try:
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(C.REPO), text=True
        ).strip())
    except Exception:
        dirty = None
    report = U.std_header(
        "tools/vlm_m6/02_validate_mask_decoder.py",
        ["M6"],
        sample_ids=list(case_reports.keys()),
        precision="fp32",
        execution_provider="CPUExecutionProvider",
    )
    report.update({
        "report_type": "vlm_m6_mask_decoder_validation",
        "levels": ["M6"],
        "threshold_version": th["threshold_version"],
        "thresholds": dict(th),
        "variant": "fp32",
        "model_weights_sha256": C.SOURCE_FILES["model.safetensors"],
        "weights_sha256": C.SOURCE_FILES["model.safetensors"],
        "mask_decoder_weights_sha256": C.SOURCE_FILES["mask_decoder.pt"],
        "mask_decoder_weights_bytes": sidecar_path.stat().st_size,
        "reference_precision": "fp32",
        "reference_device": "cpu",
        "reference_forward": "official WeVisOneMaskDecoder.forward (forces FP32)",
        "execution_provider": "CPUExecutionProvider",
        "ort_version": "1.32.0",
        "fixture_version": index.get("fixture_version"),
        "golden_index": {
            "path": str(golden_index_path),
            "sha256": C.sha256_file(golden_index_path),
        },
        "source_files": src,
        "graph_contract_version": C.GRAPH_CONTRACT_VERSION,
        "script_sha256": tools_m6_hashes.get("02_validate_mask_decoder.py"),
        "tools_vlm_m6_sha256": tools_m6_hashes,
        "git_worktree_dirty": dirty,
        "env": C.env_versions(),
        "cpu_mem_arena_disabled": True,
        "cpu_mem_pattern_disabled": True,
        "session_load_seconds": round(load_s, 3),
        "graph": {
            **U.artifact_meta(graph_path, with_data_hash=True),
            "input_names": in_names,
            "output_names": out_names,
            "opset": C.GRAPH_CONTRACT["opset"],
            "ir_version": C.GRAPH_CONTRACT["ir_version"],
        },
        "cases": case_reports,
        "summary": {
            "pass": bool(all_pass),
            "case_count": len(case_reports),
            "failed_cases": [k for k, c in case_reports.items() if not c["pass"]],
            "worst_mask_logits_relmax": max(f["relmax"] for f in fulls),
            "worst_mask_logits_relmean": max(f["relmean"] for f in fulls),
            "worst_prob_max_abs": max(f["prob_max_abs"] for f in fulls),
            "min_mask_iou": min(f["mask_iou"] for f in fulls),
            "worst_coarse_relmax": max(c["relmax"] for c in coarses),
            "min_coarse_iou": min(c["mask_iou"] for c in coarses),
            "cpu_mem_arena_disabled": True,
            "duration_seconds": round(time.time() - t0, 2),
        },
        "pass": bool(all_pass),
    })
    tmp = REPORT_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        import json

        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, REPORT_PATH)
    U.log(f"wrote report {REPORT_PATH}")
    U.log(
        "DONE pass=%s worst_relmax=%.3e min_iou=%.8f worst_coarse_relmax=%.3e total=%.2fs"
        % (
            report["pass"],
            report["summary"]["worst_mask_logits_relmax"],
            report["summary"]["min_mask_iou"],
            report["summary"]["worst_coarse_relmax"],
            report["summary"]["duration_seconds"],
        )
    )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
