#!/usr/bin/env python3
"""Generate deterministic synthetic fixtures for the M5 VLM Capability Benchmark.

Usage (venv with Pillow):
  python tools/vlm_m5/capability/gen_fixtures.py

Outputs PNG fixtures under tools/vlm_m5/capability/fixtures/ and a JSON
manifest (UTF-8) describing expected text/boxes/counts and case metadata.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FIX = ROOT / "fixtures"
FONT = Path(r"C:\Windows\Fonts\msyh.ttc")


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT), size=size)


def save(img: Image.Image, name: str) -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    img.save(FIX / name)


def text_bbox(draw: ImageDraw.ImageDraw, xy, text: str, fnt) -> list[float]:
    x, y = xy
    b = draw.textbbox((x, y), text, font=fnt)
    return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]


def make_ocr() -> dict:
    fixtures = {}
    # normal Chinese print
    img = Image.new("RGB", (512, 192), "white")
    d = ImageDraw.Draw(img)
    fnt = font(52)
    txt = "停止安全出口"
    tb = text_bbox(d, (60, 60), txt, fnt)
    d.text((60, 60), txt, font=fnt, fill=(15, 15, 15))
    save(img, "ocr_normal.png")
    fixtures["ocr_normal"] = {"file": "ocr_normal.png", "w": 512, "h": 192, "text": txt, "box": tb}

    # small print
    img = Image.new("RGB", (512, 192), "white")
    d = ImageDraw.Draw(img)
    fnt = font(20)
    txt = "安全出口"
    tb = text_bbox(d, (100, 80), txt, fnt)
    d.text((100, 80), txt, font=fnt, fill=(20, 20, 20))
    save(img, "ocr_small.png")
    fixtures["ocr_small"] = {"file": "ocr_small.png", "w": 512, "h": 192, "text": txt, "box": tb}

    # rotated print: draw on a transparent layer and rotate 15 degrees
    base = Image.new("RGB", (512, 256), "white")
    layer = Image.new("RGBA", (512, 256), (255, 255, 255, 0))
    ld = ImageDraw.Draw(layer)
    fnt = font(44)
    txt = "停止安全出口"
    ld.text((100, 100), txt, font=fnt, fill=(10, 10, 10, 255))
    layer = layer.rotate(15, resample=Image.BICUBIC, expand=False)
    alpha = layer.getchannel("A")
    bbox = alpha.getbbox() or (0, 0, 512, 256)
    base.paste(layer, (0, 0), layer)
    save(base, "ocr_rotated.png")
    fixtures["ocr_rotated"] = {"file": "ocr_rotated.png", "w": 512, "h": 256, "text": txt, "box": [float(v) for v in bbox]}

    # low contrast
    img = Image.new("RGB", (512, 192), (225, 225, 225))
    d = ImageDraw.Draw(img)
    fnt = font(46)
    txt = "停止安全出口"
    tb = text_bbox(d, (60, 65), txt, fnt)
    d.text((60, 65), txt, font=fnt, fill=(170, 170, 170))
    save(img, "ocr_lowcontrast.png")
    fixtures["ocr_lowcontrast"] = {"file": "ocr_lowcontrast.png", "w": 512, "h": 192, "text": txt, "box": tb}
    return fixtures


def make_refer() -> dict:
    fixtures = {}
    img = Image.new("RGB", (480, 320), "white")
    d = ImageDraw.Draw(img)
    red = [60, 60, 220, 220]
    blue = [300, 100, 440, 240]
    d.rectangle(red, fill=(220, 30, 30))
    d.ellipse(blue, fill=(30, 60, 220))
    save(img, "refer_two_shapes.png")
    fixtures["refer_two_shapes"] = {
        "file": "refer_two_shapes.png", "w": 480, "h": 320,
        "objects": {"red_square": red, "blue_circle": blue},
    }

    img = Image.new("RGB", (480, 320), "white")
    d = ImageDraw.Draw(img)
    g1 = [80, 160, 170, 250]
    r2 = [260, 40, 330, 110]
    r3 = [350, 180, 440, 270]
    d.rectangle(g1, fill=(30, 180, 60))
    d.rectangle(r2, fill=(220, 30, 30))
    d.rectangle(r3, fill=(220, 30, 30))
    save(img, "refer_attributes.png")
    fixtures["refer_attributes"] = {
        "file": "refer_attributes.png", "w": 480, "h": 320,
        "objects": {"small_red_square": r2, "large_green_rectangle": g1, "right_red_square": r3},
    }
    return fixtures


def make_count() -> dict:
    fixtures = {}
    for n in (0, 1, 3, 6, 12):
        img = Image.new("RGB", (480, 320), "white")
        d = ImageDraw.Draw(img)
        # deterministic grid positions for red circles
        cols = 4
        r = 22
        for i in range(n):
            row, col = divmod(i, cols)
            cx = 70 + col * 110
            cy = 60 + row * 95
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(220, 30, 30))
        save(img, f"count_{n}.png")
        fixtures[f"count_{n}"] = {"file": f"count_{n}.png", "w": 480, "h": 320, "count": n, "class": "red circles"}
    return fixtures


def make_vqa() -> dict:
    fixtures = {}
    img = Image.new("RGB", (480, 320), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 200, 200], fill=(220, 30, 30))
    d.ellipse([260, 60, 420, 220], fill=(30, 60, 220))
    fnt = font(36)
    d.text((40, 240), "HELLO", font=fnt, fill=(10, 10, 10))
    save(img, "vqa_shapes_text.png")
    fixtures["vqa_shapes_text"] = {
        "file": "vqa_shapes_text.png", "w": 480, "h": 320,
        "keywords": ["red", "blue", "square", "circle", "hello"],
    }
    blank = Image.new("RGB", (320, 192), "white")
    save(blank, "boundary_blank.png")
    fixtures["boundary_blank"] = {"file": "boundary_blank.png", "w": 320, "h": 192}
    return fixtures


def make_boundary() -> dict:
    fixtures = {}

    dark = Image.new("RGB", (480, 320), (6, 6, 8))
    d = ImageDraw.Draw(dark)
    d.rectangle([180, 90, 260, 270], fill=(25, 25, 30))
    d.ellipse([200, 50, 240, 95], fill=(30, 30, 35))
    save(dark, "boundary_dark.png")
    fixtures["boundary_dark"] = {"file": "boundary_dark.png", "w": 480, "h": 320}

    over = Image.new("RGB", (480, 320), (252, 252, 252))
    d = ImageDraw.Draw(over)
    d.rectangle([80, 80, 200, 230], fill=(238, 238, 238))
    d.ellipse([280, 90, 400, 220], fill=(245, 245, 245))
    save(over, "boundary_overexposed.png")
    fixtures["boundary_overexposed"] = {"file": "boundary_overexposed.png", "w": 480, "h": 320}

    dense = Image.new("RGB", (640, 480), (225, 225, 225))
    d = ImageDraw.Draw(dense)
    for i in range(12):
        x = 30 + (i % 4) * 150
        y = 30 + (i // 4) * 150
        col = (40 + i * 15, 70, 120 - i * 5)
        d.rectangle([x, y, x + 120, y + 230], fill=col)
        d.ellipse([x + 30, y - 20, x + 90, y + 40], fill=(190, 140, 110))
    save(dense, "boundary_dense.png")
    fixtures["boundary_dense"] = {"file": "boundary_dense.png", "w": 640, "h": 480}

    wide = Image.new("RGB", (1024, 96), (240, 240, 240))
    d = ImageDraw.Draw(wide)
    for i in range(8):
        x = 20 + i * 125
        d.rectangle([x, 20, x + 70, 78], fill=(30 + i * 20, 80, 180))
    save(wide, "boundary_wide.png")
    fixtures["boundary_wide"] = {"file": "boundary_wide.png", "w": 1024, "h": 96}

    tiny = Image.new("RGB", (32, 32), "white")
    d = ImageDraw.Draw(tiny)
    d.rectangle([8, 8, 24, 24], fill=(220, 30, 30))
    save(tiny, "boundary_tiny.png")
    fixtures["boundary_tiny"] = {"file": "boundary_tiny.png", "w": 32, "h": 32}

    large = Image.new("RGB", (1280, 960), (245, 245, 245))
    d = ImageDraw.Draw(large)
    d.rectangle([160, 160, 520, 760], fill=(40, 110, 190))
    d.ellipse([720, 220, 1080, 700], fill=(200, 60, 60))
    save(large, "boundary_large.png")
    fixtures["boundary_large"] = {"file": "boundary_large.png", "w": 1280, "h": 960}
    return fixtures


def main() -> None:
    vqa = make_vqa()
    boundary = make_boundary()
    # boundary_blank is generated with the VQA white canvas but belongs to the
    # boundary set; keep the manifest grouping aligned with the runner.
    boundary["boundary_blank"] = vqa.pop("boundary_blank")
    manifest = {
        "schema_version": "m5-capability-fixtures-v1",
        "generator": "tools/vlm_m5/capability/gen_fixtures.py",
        "font": str(FONT),
        "ocr": make_ocr(),
        "refer": make_refer(),
        "count": make_count(),
        "vqa": vqa,
        "boundary": boundary,
    }
    p = ROOT / "fixtures.json"
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {p} and {len(list(FIX.glob('*.png')))} fixtures")


if __name__ == "__main__":
    main()
