#!/usr/bin/env python3
"""Update the Phase 34 Qwen3-VL-4B manifest with Phase 35 CUDA validation evidence.

The manifest is derived metadata outside Git; this script is idempotent once the
Phase 35 report entry has been written. It preserves all Phase 34 artifact file
hash declarations and only bumps model_version, verifies the CUDA EP on the fp16
variant, records the frozen CUDA report summary, and copies the report into the
artifact directory so production manifest file-hash verification covers it.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

BASE_MANIFEST_SHA256 = "dfdd92258192bd83660586d080a5904a5bdd64b41fb481673ae359f47adb0531"
UPDATED_MODEL_VERSION = "1.1.0"
REPORT_SCHEMA = "m35-qwen3vl-4b-cuda-report-v1"
REPORT_TYPE = "vlm_m35_qwen3vl_4b_cuda_validation"
REPORT_ARTIFACT_NAME = "validation-report-fp16-cuda-L5-e2e.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="models/vlm/qwen3-vl-4b-onnx/manifest.json")
    ap.add_argument("--report", default="tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json")
    args = ap.parse_args()

    manifest_path = Path(args.manifest).resolve()
    report_path = Path(args.report).resolve()
    artifact_root = manifest_path.parent
    manifest_raw = manifest_path.read_bytes()
    report_raw = report_path.read_bytes()
    report_sha = sha256_bytes(report_raw)
    try:
        report = json.loads(report_raw.decode("utf-8"))
    except Exception as exc:
        raise SystemExit(f"invalid report JSON: {exc}")
    if report.get("schema") != REPORT_SCHEMA or report.get("report_type") != REPORT_TYPE:
        raise SystemExit("report schema/report_type mismatch")
    if report.get("pass") is not True:
        raise SystemExit("report pass is not true")
    if report.get("base_manifest_sha256") != BASE_MANIFEST_SHA256:
        raise SystemExit("report base_manifest_sha256 mismatch")
    if not (report["cuda"]["validation"]["pass"] and report["cpu_baseline"]["validation"]["pass"]):
        raise SystemExit("provider validation not pass")

    manifest_sha = sha256_bytes(manifest_raw)
    manifest = json.loads(manifest_raw.decode("utf-8"))
    existing = manifest.get("vlm", {}).get("validation", {}).get("reports", {}).get("fp16_L5_e2e_cuda")
    if manifest_sha == BASE_MANIFEST_SHA256:
        if manifest.get("model_version") != "1.0.0":
            raise SystemExit("base manifest model_version is not 1.0.0")
        updated = copy.deepcopy(manifest)
        updated["model_version"] = UPDATED_MODEL_VERSION
        vlm = updated["vlm"]
        vlm["quantization"]["variants"]["fp16"]["verified_execution_providers"] = ["cpu", "cuda"]
        rc = vlm["runtime_compat"]
        rc["eps_verified"] = ["cpu", "cuda"]
        rc["ep_notes"] = (
            "Phase 34 validation ran the self-exported Qwen3-VL-4B FP16 graphs on "
            "CPUExecutionProvider with onnxruntime==1.32.0 (L1-L5 pass; L5 is 3-step "
            "greedy parity on one 64x96 fixture). Phase 35 live Go runtime validation "
            "(tools/vlm_m35/qwen3vl4bcuda) executed the same FP16 graphs on "
            "CPUExecutionProvider and CUDAExecutionProvider with onnxruntime==1.32.0 "
            "and strict CUDA placement (vision+decoder cuda, embed cpu), matching the "
            "frozen 3-step greedy tokens [1986,2168,7952] on both providers; "
            "eps_verified therefore lists cpu and cuda. INT8/INT4 quantization variants "
            "and non-Windows platforms remain unimplemented/unverified."
        )
        vlm["validation"]["reports"]["fp16_L5_e2e_cuda"] = {
            "path": REPORT_ARTIFACT_NAME,
            "sha256": report_sha,
            "bytes": len(report_raw),
            "levels": ["L5"],
            "precision": "fp16",
            "pass": True,
            "threshold_version": "m4-fp16-thresholds-v2",
            "script": "tools/vlm_m35/qwen3vl4bcuda",
            "schema": REPORT_SCHEMA,
            "report_type": REPORT_TYPE,
            "source_export_record_sha256": report["model"]["source_export_record_sha256"],
            "execution_provider": "CUDAExecutionProvider",
            "onnxruntime_version": report["cuda"]["execution"]["ort_reported_version"],
            "generated_at": report["generated_at"],
            "cuda_greedy_exact": 1.0,
            "cuda_e2e_steps": 3,
            "cpu_greedy_exact": 1.0,
        }
        vlm["files"][REPORT_ARTIFACT_NAME] = {"sha256": report_sha, "bytes": len(report_raw)}
        if len(vlm["files"]) != 18:
            raise SystemExit(f"updated manifest files count {len(vlm['files'])} != 18")
        import shutil

        shutil.copyfile(report_path, artifact_root / REPORT_ARTIFACT_NAME)
        text = json.dumps(updated, indent=2, ensure_ascii=False) + "\n"
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, manifest_path)
        new_raw = manifest_path.read_bytes()
        new_sha = sha256_bytes(new_raw)
        print(f"UPDATED manifest={manifest_path}")
        print(f"sha256={new_sha} bytes={len(new_raw)} report_sha256={report_sha} report_bytes={len(report_raw)}")
        print(f"copied report to {artifact_root / REPORT_ARTIFACT_NAME}")
        return 0
    if existing and existing.get("sha256") == report_sha and existing.get("bytes") == len(report_raw):
        artifact_report = artifact_root / REPORT_ARTIFACT_NAME
        if not artifact_report.is_file() or sha256_bytes(artifact_report.read_bytes()) != report_sha:
            raise SystemExit("manifest already updated but artifact report copy missing/mismatched")
        print(f"ALREADY_UPDATED manifest_sha256={manifest_sha} report_sha256={report_sha}")
        return 0
    raise SystemExit(
        f"manifest sha256={manifest_sha} is neither the Phase 34 base {BASE_MANIFEST_SHA256} "
        "nor an idempotent Phase 35 updated manifest"
    )


if __name__ == "__main__":
    sys.exit(main())
