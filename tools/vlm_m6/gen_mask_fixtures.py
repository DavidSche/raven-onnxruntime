#!/usr/bin/env python3
"""Generate deterministic synthetic segmentation/matting fixtures with GT masks.

The output manifest is consumed by tools/vlm_m6/eval_masks and the gated Go
mask evaluation test. Masks are grayscale PNGs: binary 0/255 for segmentation
and soft antialiased alpha 0..255 for matting. Images are RGB and are composed
from the same alpha coverage so the ground truth is exact.

Usage (venv with Pillow):
  ../_vlm_m0/venv_m0/Scripts/python.exe tools/vlm_m6/gen_mask_fixtures.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fixtures" / "mask_eval"
IMAGES = OUT / "images"
MASKS = OUT / "masks"
SCALE = 4


def _downsample_mask(mask_hi: Image.Image, size: tuple[int, int]) -> Image.Image:
    return mask_hi.resize(size, Image.Resampling.LANCZOS)


def _composite(alpha_path: Image.Image, fg: tuple[int, int, int], bg_fn) -> Image.Image:
    w, h = alpha_path.size
    alpha = alpha_path.load()
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            a = alpha[x, y] / 255.0
            bg = bg_fn(x, y, w, h)
            px[x, y] = (
                int(round(fg[0] * a + bg[0] * (1.0 - a))),
                int(round(fg[1] * a + bg[1] * (1.0 - a))),
                int(round(fg[2] * a + bg[2] * (1.0 - a))),
            )
    return img


def _white_bg(x, y, w, h):
    return (245, 245, 245)


def _gradient_bg(x, y, w, h):
    t = x / max(1, w - 1)
    u = y / max(1, h - 1)
    return (int(205 + 35 * t), int(215 + 25 * u), int(225 + 20 * (1 - t)))


def make_segmentation_cases() -> list[dict]:
    size = (480, 320)
    cases = []

    # Single red square on a light neutral background.
    mask_hi = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
    d = ImageDraw.Draw(mask_hi)
    box = [80, 60, 240, 260]
    d.rectangle([v * SCALE for v in box], fill=255)
    soft = _downsample_mask(mask_hi, size)
    binary = soft.point(lambda v: 255 if v >= 128 else 0)
    image = _composite(soft, (205, 35, 35), _white_bg)
    image.save(IMAGES / "seg_red_square.png")
    binary.save(MASKS / "seg_red_square.png")
    cases.append({
        "id": "seg/red_square",
        "task": "segmentation",
        "query": "red square",
        "image": "images/seg_red_square.png",
        "mask": "masks/seg_red_square.png",
        "threshold": 0.5,
        "boundary_tolerance": 2,
    })

    # Attribute-targeted blue circle with a green square distractor.
    mask_hi = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
    d = ImageDraw.Draw(mask_hi)
    # distraction drawn only on the RGB image, not in the GT mask
    d.ellipse([280 * SCALE, 80 * SCALE, 420 * SCALE, 240 * SCALE], fill=255)
    soft = _downsample_mask(mask_hi, size)
    binary = soft.point(lambda v: 255 if v >= 128 else 0)
    image = _composite(soft, (35, 70, 205), _white_bg)
    d2 = ImageDraw.Draw(image)
    d2.rectangle([30, 30, 130, 130], fill=(35, 165, 65))
    image.save(IMAGES / "seg_blue_circle.png")
    binary.save(MASKS / "seg_blue_circle.png")
    cases.append({
        "id": "seg/blue_circle",
        "task": "segmentation",
        "query": "blue circle",
        "image": "images/seg_blue_circle.png",
        "mask": "masks/seg_blue_circle.png",
        "threshold": 0.5,
        "boundary_tolerance": 2,
    })
    # Two disjoint same-color squares so the model emits two <OBJ> masks and
    # instance-level matching pairs both predictions with their exact GTs.
    size = (480, 320)
    boxes = [[40, 70, 170, 260], [290, 50, 430, 250]]
    masks_soft = []
    for box in boxes:
        mask_hi = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
        d = ImageDraw.Draw(mask_hi)
        d.rectangle([v * SCALE for v in box], fill=255)
        masks_soft.append(_downsample_mask(mask_hi, size))
    image = Image.new("RGB", size, _white_bg(0, 0, *size))
    mask_paths = []
    for idx, soft in enumerate(masks_soft):
        layer = _composite(soft, (205, 35, 35), _white_bg)
        opaque = soft.point(lambda v: 255 if v >= 128 else 0)
        # Compose the layer only where this instance is opaque; elsewhere keep
        # the existing image (background or the other instance).
        image.paste(layer, (0, 0), opaque)
        rel = f"masks/seg_two_red_squares_{idx}.png"
        opaque.save(OUT / rel)
        mask_paths.append(rel)
    image.save(IMAGES / "seg_two_red_squares.png")
    cases.append({
        "id": "seg/two_red_squares",
        "task": "segmentation",
        "query": "red square",
        "image": "images/seg_two_red_squares.png",
        "masks": mask_paths,
        "threshold": 0.5,
        "boundary_tolerance": 2,
        "match_iou_threshold": 0.5,
    })
    return cases


def make_matting_cases() -> list[dict]:
    size = (480, 320)
    cases = []

    # Soft antialiased red circle over a smooth gradient background.
    mask_hi = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
    d = ImageDraw.Draw(mask_hi)
    d.ellipse([150 * SCALE, 70 * SCALE, 330 * SCALE, 250 * SCALE], fill=255)
    alpha = _downsample_mask(mask_hi, size)
    image = _composite(alpha, (200, 40, 40), _gradient_bg)
    image.save(IMAGES / "matte_red_circle.png")
    alpha.save(MASKS / "matte_red_circle.png")
    cases.append({
        "id": "matte/red_circle",
        "task": "matting",
        "query": "red circle",
        "image": "images/matte_red_circle.png",
        "mask": "masks/matte_red_circle.png",
        "threshold": 0.5,
        "boundary_tolerance": 2,
    })

    # Soft antialiased green triangle over the same background type.
    mask_hi = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
    d = ImageDraw.Draw(mask_hi)
    d.polygon([
        (240 * SCALE, 40 * SCALE),
        (360 * SCALE, 270 * SCALE),
        (120 * SCALE, 270 * SCALE),
    ], fill=255)
    alpha = _downsample_mask(mask_hi, size)
    image = _composite(alpha, (35, 165, 65), _gradient_bg)
    image.save(IMAGES / "matte_green_triangle.png")
    alpha.save(MASKS / "matte_green_triangle.png")
    cases.append({
        "id": "matte/green_triangle",
        "task": "matting",
        "query": "green triangle",
        "image": "images/matte_green_triangle.png",
        "mask": "masks/matte_green_triangle.png",
        "threshold": 0.5,
        "boundary_tolerance": 2,
    })

    # Two disjoint soft green circles over the gradient background for
    # multi-instance matting GT matching.
    boxes = [[50, 80, 190, 220], [290, 70, 430, 210]]
    alphas = []
    for box in boxes:
        mask_hi = Image.new("L", (size[0] * SCALE, size[1] * SCALE), 0)
        d = ImageDraw.Draw(mask_hi)
        d.ellipse([v * SCALE for v in box], fill=255)
        alphas.append(_downsample_mask(mask_hi, size))
    image = _composite(alphas[0], (35, 165, 65), _gradient_bg)
    for alpha in alphas[1:]:
        layer = _composite(alpha, (35, 165, 65), _gradient_bg)
        image.paste(layer, (0, 0), alpha)
    image.save(IMAGES / "matte_two_green_circles.png")
    mask_paths = []
    for idx, alpha in enumerate(alphas):
        rel = f"masks/matte_two_green_circles_{idx}.png"
        alpha.save(OUT / rel)
        mask_paths.append(rel)
    cases.append({
        "id": "matte/two_green_circles",
        "task": "matting",
        "query": "green circle",
        "image": "images/matte_two_green_circles.png",
        "masks": mask_paths,
        "threshold": 0.5,
        "boundary_tolerance": 2,
        "match_iou_threshold": 0.5,
    })
    return cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    MASKS.mkdir(parents=True, exist_ok=True)
    cases = make_segmentation_cases() + make_matting_cases()
    manifest = {
        "schema_version": "m6-mask-eval-fixtures-v1",
        "generator": "tools/vlm_m6/gen_mask_fixtures.py",
        "note": "Synthetic capability fixtures with exact GT masks; not a substitute for real annotated datasets.",
        "cases": cases,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT / 'manifest.json'} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
