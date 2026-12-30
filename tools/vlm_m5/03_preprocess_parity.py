#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quantify Go preprocessing vs the /e/vlm_bench OpenCV contract.

Requires Python 3.10 system interpreter with cv2 5.0.0 (the venv has no cv2).
Stages compared:
  decode:       Go image.Decode vs cv2.imdecode (source pixels)
  resize_iso:   Go AreaResize vs cv2.resize(INTER_AREA) applied to Go decode
  jpeg_iso:     Go JPEG Q85 round-trip vs cv2 JPEG Q85 round-trip on Go resize
  full:         Go production pipeline vs cv2 decode+resize+JPEG round-trip
Quantifies max_abs / mean_abs / RMSE / cosine in 0..255 RGB space.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

MAX_WIDTH = 1280
JPEG_QUALITY = 85
BENCH_ROOT = Path(r"D:\D6-45\20260704_D6_0405-yolo-split\bench200")
M1_DIR = Path("tools/vlm_m1/fixtures/images")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(go: np.ndarray, ref: np.ndarray) -> dict:
    if go.shape != ref.shape:
        raise ValueError(f"shape mismatch go={go.shape} ref={ref.shape}")
    diff = go.astype(np.float32) - ref.astype(np.float32)
    absd = np.abs(diff)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    g = go.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    denom = float(np.linalg.norm(g) * np.linalg.norm(r))
    cosine = float(np.dot(g, r) / denom) if denom > 1e-12 else 1.0
    return {
        "max_abs": float(absd.max()),
        "mean_abs": float(absd.mean()),
        "rmse": rmse,
        "cosine": cosine,
        "p95_abs": float(np.percentile(absd, 95)),
        "exact_match_rate": float(np.mean(absd == 0)),
    }


def cv_decode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cv2.imdecode failed: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def cv_resize(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def cv_jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if dec is None:
        raise RuntimeError("cv2.imdecode failed after encode")
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def select_cases() -> list[tuple[str, Path]]:
    manifest = json.loads((BENCH_ROOT / "manifest.json").read_text(encoding="utf-8"))
    ordered = sorted(manifest, key=lambda x: x["file"])
    cases: list[tuple[str, Path]] = []
    seen = set()
    for want in [(1920, 1088), (2560, 1440)]:
        for item in ordered:
            if (item["w"], item["h"]) == want:
                p = BENCH_ROOT / "images" / item["file"]
                if p.exists() and p not in seen:
                    cases.append((f"bench200/{item['file']}", p))
                    seen.add(p)
                break
    m1 = M1_DIR / "wide_2obj_640x320.png"
    if m1.exists():
        cases.append(("m1/wide_2obj_640x320.png", m1))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("tools/vlm_m5/out/m5_preprocess_parity.json"))
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    args = parser.parse_args()

    cases = select_cases()
    synthetic = None
    results = []
    with tempfile.TemporaryDirectory(prefix="m5_prep_") as td:
        tmp = Path(td)
        binary = tmp / "prepsample.exe"
        subprocess.run(
            ["go", "build", "-o", str(binary), "./tools/vlm_m5/prepsample"],
            check=True,
        )
        # Deterministic PNG with non-integer resize ratio.
        h, w = 1081, 1921
        yy, xx = np.mgrid[0:h, 0:w]
        synth = np.stack(
            [
                (xx * 255 // (w - 1)).astype(np.uint8),
                (yy * 255 // (h - 1)).astype(np.uint8),
                ((xx * 3 + yy * 5) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        synthetic = tmp / "synthetic_1921x1081.png"
        cv2.imwrite(str(synthetic), cv2.cvtColor(synth, cv2.COLOR_RGB2BGR))
        cases.append(("synthetic/1921x1081.png", synthetic))

        for label, path in cases:
            stage_dir = tmp / ("stages_" + hashlib.sha1(label.encode()).hexdigest()[:10])
            subprocess.run(
                [str(binary), "-image", str(path), "-out-dir", str(stage_dir), "-max-width", str(args.max_width)],
                check=True,
            )
            info = json.loads((stage_dir / "stages.json").read_text(encoding="utf-8"))
            ow, oh = info["original_width"], info["original_height"]
            ww, wh = info["resized_width"], info["resized_height"]

            go_orig = np.frombuffer((stage_dir / "original.rgb").read_bytes(), dtype=np.uint8).reshape(oh, ow, 3)
            go_res = np.frombuffer((stage_dir / "resized.rgb").read_bytes(), dtype=np.uint8).reshape(wh, ww, 3)
            go_final = np.frombuffer((stage_dir / "final.rgb").read_bytes(), dtype=np.uint8).reshape(wh, ww, 3)

            cv_orig = cv_decode(path)
            cv_res = cv_resize(cv_orig, ww, wh) if ow > args.max_width else cv_orig
            cv_final = cv_jpeg_roundtrip(cv_res, JPEG_QUALITY)
            # Isolated resize from the same Go-decoded pixels.
            go_res_from_go_orig = cv_resize(go_orig, ww, wh) if ow > args.max_width else go_orig
            # Isolated JPEG codec on the same Go-resized pixels.
            go_final_cv = cv_jpeg_roundtrip(go_res, JPEG_QUALITY)

            rec = {
                "label": label,
                "input_sha256": sha256_file(path),
                "input_width": ow,
                "input_height": oh,
                "output_width": ww,
                "output_height": wh,
                "resized": ow > args.max_width,
                "decode": metrics(go_orig, cv_orig),
                "resize_isolated": metrics(go_res, go_res_from_go_orig),
                "resize_full_input": metrics(go_res, cv_res),
                "jpeg_isolated": metrics(go_final, go_final_cv),
                "full_pipeline": metrics(go_final, cv_final),
            }
            results.append(rec)
            print(
                f"{label}: {ow}x{oh}->{ww}x{wh} decode(max={rec['decode']['max_abs']:.0f},mean={rec['decode']['mean_abs']:.3f}) "
                f"resize_iso(max={rec['resize_isolated']['max_abs']:.0f},mean={rec['resize_isolated']['mean_abs']:.3f}) "
                f"jpeg_iso(max={rec['jpeg_isolated']['max_abs']:.0f},mean={rec['jpeg_isolated']['mean_abs']:.3f}) "
                f"full(max={rec['full_pipeline']['max_abs']:.0f},mean={rec['full_pipeline']['mean_abs']:.3f},cos={rec['full_pipeline']['cosine']:.6f})"
            )

    summary = {}
    for key in ("decode", "resize_isolated", "resize_full_input", "jpeg_isolated", "full_pipeline"):
        summary[key] = {
            "max_abs": max(r[key]["max_abs"] for r in results),
            "mean_abs": max(r[key]["mean_abs"] for r in results),
            "rmse": max(r[key]["rmse"] for r in results),
            "min_cosine": min(r[key]["cosine"] for r in results),
        }
    report = {
        "schema_version": "m5-preprocess-parity-v1",
        "tool": "tools/vlm_m5/03_preprocess_parity.py",
        "go_helper": "tools/vlm_m5/prepsample",
        "reference": {
            "python": "3.10.11",
            "cv2": cv2.__version__,
            "pipeline": "cv2.imdecode(IMREAD_COLOR) -> cv2.resize(INTER_AREA, width=1280 if wider) -> cv2.imencode(.jpg, quality=85) -> cv2.imdecode",
        },
        "max_width": args.max_width,
        "jpeg_quality": JPEG_QUALITY,
        "units": "8-bit RGB 0..255; max_abs/mean_abs/rmse/p95_abs in code values; cosine over flattened RGB",
        "summary": summary,
        "cases": results,
        "decision": {
            "go_pipeline_changed": False,
            "tolerance_declared": True,
            "rationale": "Go stdlib JPEG encoder/decoder and separable area resize differ from OpenCV; M5 reports quantified stage-wise deltas rather than claiming byte parity. Detection metrics are produced by the Go production pipeline itself, so the residual delta affects cross-implementation comparability only.",
            "suggested_tolerance": "full_pipeline mean_abs <= 4.0 and cosine >= 0.995 on 8-bit RGB for regression comparisons; exact byte equality is not expected.",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out} sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
