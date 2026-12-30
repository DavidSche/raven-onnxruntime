#!/usr/bin/env python3
"""Generate pure-Go imageproc parity fixtures for M2.

Outputs tools/vlm_m2/fixtures/imageproc_golden.json from:
  * Pillow 12.2.0 Image.Resampling.BICUBIC RGB raw-byte SHA-256 for assorted
    up/down/one-axis target sizes (source images are the committed M1 PNGs);
  * transformers 5.12.1 Qwen2-VL smart_resize outputs for the official
    WeVisOne engine defaults (min=16384/max=2073600) and the source
    processor_config defaults (min=65536/max=16777216);
  * Phase-2 mask-decoder CNN RGB inputs: anisotropic Pillow BICUBIC resize of
    the original RGB directly to 1024x1024, then CHW float32 / 255.0 (the M0
    official contract 320x192 gradient SHA is also pinned).

Run from the repo root with the locked M0 venv Python:
  ../_vlm_m0/venv_m0/Scripts/python.exe tools/vlm_m2/01_generate_imageproc_golden.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURE_IMAGES = REPO / "tools" / "vlm_m1" / "fixtures" / "images"
OUT = Path(__file__).resolve().parent / "fixtures" / "imageproc_golden.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    import numpy as np
    import PIL
    from PIL import Image
    import transformers
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    resize_cases_spec = [
        ("blank_empty_320x192.png", 352, 224),
        ("blank_empty_320x192.png", 160, 96),
        ("square_1to1_1obj.png", 192, 192),
        ("square_1to1_1obj.png", 512, 512),
        ("square_1to1_1obj.png", 300, 277),
        ("square_1to1_1obj.png", 384, 192),
        ("square_1to1_1obj.png", 512, 384),
        ("square_1to1_1obj.png", 384, 384),
        ("wide_2obj_640x320.png", 320, 160),
        ("wide_2obj_640x320.png", 800, 400),
        ("tall_1obj_320x640.png", 160, 320),
        ("extreme_wide_1024x96.png", 512, 48),
        ("ocr_chinese_512x256.png", 400, 200),
        ("multi_5obj_480x480.png", 200, 200),
    ]
    resize_cases = []
    for fname, tw, th in resize_cases_spec:
        src = FIXTURE_IMAGES / fname
        img = Image.open(src).convert("RGB")
        out = img.resize((tw, th), Image.Resampling.BICUBIC)
        raw = out.tobytes()
        resize_cases.append({
            "id": f"{fname.replace('.png', '')}->{tw}x{th}",
            "source": f"tools/vlm_m1/fixtures/images/{fname}",
            "source_width": img.width,
            "source_height": img.height,
            "target_width": tw,
            "target_height": th,
            "rgb_bytes": len(raw),
            "rgb_sha256": sha256_bytes(raw),
        })

    smart_inputs = [
        # (height, width, min_pixels, max_pixels)
        (192, 320, 16384, 2073600),     # blank_empty under official engine default
        (192, 320, 65536, 16777216),    # blank_empty under source processor_config
        (384, 384, 16384, 2073600),
        (384, 384, 65536, 16777216),
        (320, 640, 16384, 2073600),
        (640, 320, 16384, 2073600),
        (96, 1024, 16384, 2073600),
        (256, 512, 16384, 2073600),
        (480, 480, 16384, 2073600),
        (48, 80, 16384, 2073600),       # banker's rounding: 1.5 -> 2, 2.5 -> 2
        (96, 19200, 16384, 2073600),    # ratio exactly 200 is allowed
        (100, 20000, 16384, 2073600),   # h_bar rounds to 0 before min_pixels correction
        (320, 640, 16384, 65536),       # max_pixels downscale branch
        (100, 300, 16384, 2073600),     # min_pixels upscale, non-multiple-of-32 source
    ]
    smart_cases = []
    for h, w, minp, maxp in smart_inputs:
        try:
            oh, ow = smart_resize(height=h, width=w, factor=32, min_pixels=minp, max_pixels=maxp)
            err = None
        except Exception as exc:  # noqa: BLE001 - record exact Python error
            oh, ow, err = None, None, f"{type(exc).__name__}: {exc}"
        smart_cases.append({
            "input_height": h,
            "input_width": w,
            "factor": 32,
            "min_pixels": minp,
            "max_pixels": maxp,
            "expected_height": oh,
            "expected_width": ow,
            "error": err,
        })

    def cnn_sha(img: Image.Image, size: int = 1024) -> tuple[str, int]:
        resized = img.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
        chw = np.ascontiguousarray(arr.transpose(2, 0, 1))
        return sha256_bytes(chw.tobytes()), int(chw.size * 4)

    cnn_cases = []
    # Canonical official_contract.json image: 320x192 RGB gradient.
    grad = Image.new("RGB", (320, 192), (32, 96, 160))
    gpx = grad.load()
    for y in range(192):
        for x in range(320):
            gpx[x, y] = ((x * 255) // 319, (y * 255) // 191, 96)
    cnn_sha_grad, cnn_bytes = cnn_sha(grad)
    assert cnn_sha_grad == "81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864"
    cnn_cases.append({
        "id": "official_cnn_contract_gradient_320x192",
        "source": "synthetic:official_gradient_320x192",
        "source_width": 320,
        "source_height": 192,
        "cnn_image_size": 1024,
        "shape": [1, 3, 1024, 1024],
        "float32_bytes": cnn_bytes,
        "sha256_float32_chw": cnn_sha_grad,
    })
    for fname in [
        "blank_empty_320x192.png",
        "square_1to1_1obj.png",
        "wide_2obj_640x320.png",
        "tall_1obj_320x640.png",
        "extreme_wide_1024x96.png",
        "ocr_chinese_512x256.png",
    ]:
        src = FIXTURE_IMAGES / fname
        img = Image.open(src).convert("RGB")
        sha, nbytes = cnn_sha(img)
        cnn_cases.append({
            "id": f"cnn_{fname.replace('.png', '')}",
            "source": f"tools/vlm_m1/fixtures/images/{fname}",
            "source_width": img.width,
            "source_height": img.height,
            "cnn_image_size": 1024,
            "shape": [1, 3, 1024, 1024],
            "float32_bytes": nbytes,
            "sha256_float32_chw": sha,
        })

    out = {
        "schema_version": 1,
        "fixture_version": "vlm-m2-imageproc-golden-v2",
        "pillow_version": PIL.__version__,
        "transformers_version": transformers.__version__,
        "resize_cases": resize_cases,
        "smart_resize_cases": smart_cases,
        "cnn_cases": cnn_cases,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=True, indent=1), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "resize_cases": len(resize_cases),
        "smart_cases": len(smart_cases),
        "cnn_cases": len(cnn_cases),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
