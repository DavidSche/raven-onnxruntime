"""Shared helpers for M1 ORT validation scripts (L1-L5)."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import onnxruntime as ort

import _common as C
import _reference as R


def log(msg: str) -> None:
    print(f"[validate] {msg}", flush=True)


def make_session(path: Path, *, intra_threads: int = 8, inter_threads: int = 1):
    ort.set_default_logger_severity(3)
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(intra_threads)
    so.inter_op_num_threads = int(inter_threads)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.time()
    sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    elapsed = time.time() - t0
    log(f"loaded {path.name} in {elapsed:.2f}s threads={intra_threads}")
    return sess, elapsed


def close_session(sess) -> None:
    try:
        del sess
    finally:
        gc.collect()


def artifact_meta(path: Path, *, with_data_hash: bool = False) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
    }
    if not path.is_file():
        return meta
    meta["bytes"] = path.stat().st_size
    meta["sha256"] = C.sha256_file(path)
    data = path.with_suffix(path.suffix + ".data")
    if data.is_file():
        meta["data_file"] = str(data)
        meta["data_bytes"] = data.stat().st_size
        if with_data_hash:
            meta["data_sha256"] = C.sha256_file(data)
    return meta


def check_tensor(
    name: str,
    ref: np.ndarray,
    got: np.ndarray,
    spec: dict[str, Any],
    *,
    exact: bool = False,
    expected_dtype: str = "float32",
) -> dict[str, Any]:
    """Compare one tensor with M1 v2 thresholds and record shape/dtype."""
    ref_a = np.asarray(ref)
    got_a = np.asarray(got)
    m = R.compare_with_thresholds(
        ref_a,
        got_a,
        atol=spec["max_abs"],
        rtol=spec.get("rtol", 0.0),
        mean_atol=spec["mean_abs"],
        mean_rtol=spec.get("mean_rtol", 0.0),
        cosine_min=spec["cosine"],
        exact=exact,
        scale_rtol=spec.get("scale_rtol", 0.0),
    )
    m["ref_shape"] = list(ref_a.shape)
    m["got_shape"] = list(got_a.shape)
    m["ref_dtype"] = str(ref_a.dtype)
    m["got_dtype"] = str(got_a.dtype)
    dtype_ok = str(got_a.dtype) == expected_dtype
    m["checks"]["dtype_expected"] = bool(dtype_ok)
    if expected_dtype == "float32":
        m["checks"]["dtype_float32"] = bool(dtype_ok)
    m["expected_dtype"] = expected_dtype
    m["pass"] = bool(m["pass"] and dtype_ok)
    m["pass_threshold_model"] = m["pass"]
    m["pass_v2"] = m["pass"]
    m["name"] = name
    return m


def tensor_summary(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    failed = [k for k, v in metrics.items() if not v.get("pass", False)]
    worst_max = max((v.get("max_abs", 0.0) for v in metrics.values()), default=0.0)
    worst_mean = max((v.get("mean_abs", 0.0) for v in metrics.values()), default=0.0)
    worst_cos = min((v.get("cosine", 1.0) for v in metrics.values()), default=1.0)
    worst_ratio = max((v.get("max_excess_ratio") or 0.0 for v in metrics.values()), default=0.0)
    return {
        "tensor_count": len(metrics),
        "passed_count": len(metrics) - len(failed),
        "failed_tensors": failed,
        "pass": len(failed) == 0,
        "worst_max_abs": float(worst_max),
        "worst_mean_abs": float(worst_mean),
        "worst_cosine": float(worst_cos),
        "worst_max_excess_ratio": float(worst_ratio),
    }


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def std_header(
    script: str,
    levels: list[str],
    *,
    sample_ids: list[str] | None = None,
    precision: str = "fp32",
    execution_provider: str | None = None,
) -> dict[str, Any]:
    """Common provenance/contract header required by design §4.5.2.

    Includes exporter version, git commit (plus dirty flag/tool hashes so
    uncommitted M1 scripts remain auditable), model revision and weights hash,
    tokenizer/processor hashes, ORT version/EP, precision, sample IDs, seed and
    threshold version.
    """
    import subprocess

    tools_dir = Path(__file__).resolve().parent
    tool_hashes = {}
    for tp in sorted(tools_dir.glob("*.py")):
        tool_hashes[tp.name] = C.sha256_file(tp)
    try:
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(C.REPO), text=True
        ).strip())
    except Exception:
        dirty = None
    th = C.thresholds_for(precision)
    return {
        "schema_version": 1,
        "report_type": "vlm_m1_validation",
        "script": script,
        "script_sha256": tool_hashes.get(Path(script).name),
        "levels": levels,
        "threshold_version": th["threshold_version"],
        "thresholds": th,
        "variant": precision,
        "model_id": C.MODEL_ID,
        "model_commit": C.MODEL_COMMIT,
        "model_revision": f"{C.MODEL_ID}@{C.MODEL_COMMIT}",
        "model_weights_sha256": C.SOURCE_FILES["model.safetensors"],
        "weights_sha256": C.SOURCE_FILES["model.safetensors"],
        "tokenizer_hashes": {
            name: C.SOURCE_FILES[name]
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        },
        "processor_hashes": {
            name: C.SOURCE_FILES[name]
            for name in ("processor_config.json", "config.json")
        },
        "exporter_version": C.EXPORTER_VERSION,
        "graph_contract_version": C.GRAPH_CONTRACT_VERSION,
        "git_head": C.git_head(),
        "git_worktree_dirty": dirty,
        "tools_vlm_m1_sha256": tool_hashes,
        "precision": precision,
        "reference_precision": "fp32",
        "reference_device": "cuda:0",
        "execution_provider": execution_provider or "CPUExecutionProvider",
        "ort_version": "1.32.0",
        "validation_seed": C.M1_SEED,
        "sample_ids": list(sample_ids or []),
        "fixture_version": C.load_json(C.FIXTURE_DIR / "m1_golden.json").get("fixture_version"),
        "env": C.env_versions(),
        "generated_at_unix": int(time.time()),
    }


def write_report(filename: str, report: dict[str, Any]) -> Path:
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = C.OUTPUT_DIR / filename
    C.dump_json(path, report)
    log(f"wrote report {path}")
    return path


def verify_sources() -> dict[str, Any]:
    out = {}
    allow_missing_weights = os.environ.get("RAVEN_VLM_ALLOW_MISSING_SOURCE_WEIGHTS") == "1"
    for fname, expected in C.SOURCE_FILES.items():
        path = C.SOURCE_DIR / fname
        if not path.is_file():
            if fname == "model.safetensors" and allow_missing_weights:
                # Source weights may be deleted to free multi-GB disk after
                # export; the frozen hash is still attested by export_record
                # and the model revision.  Metadata files remain mandatory.
                out[fname] = {
                    "sha256": expected,
                    "bytes": None,
                    "present": False,
                    "provenance": "frozen constant; local source weights unavailable",
                }
                continue
            raise FileNotFoundError(f"missing source file: {path}")
        actual = C.sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"source hash mismatch {fname}: {actual} != {expected}")
        out[fname] = {"sha256": actual, "bytes": path.stat().st_size}
    return out


def input_feed(session, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    names = [i.name for i in session.get_inputs()]
    missing = [k for k in names if k not in values]
    if missing:
        raise RuntimeError(f"missing model inputs: {missing[:5]}; provided {sorted(values)[:10]}")
    extra = [k for k in values if k not in names]
    if extra:
        raise RuntimeError(f"unexpected extra model inputs: {extra[:5]}")
    return {k: np.ascontiguousarray(values[k]) for k in names}
