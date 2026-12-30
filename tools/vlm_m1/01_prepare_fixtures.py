#!/usr/bin/env python3
"""M1: build the deterministic VLM golden image fixtures + processor inputs.

Outputs (checked into the repository):
  tools/vlm_m1/fixtures/images/*.png
  tools/vlm_m1/fixtures/m1_golden.json   (input contract; expected outputs are
                                          added by 04_generate_golden.py)

The fixture set covers the M0-required matrix: 1:1, wide, tall, extreme aspect
ratio, 0/1/M targets, Chinese OCR, blank/empty-target and no-match query, plus
a teacher-forced <OBJ> capture case for L3 pre-final-norm hidden validation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _common import (
    FIXTURE_DIR,
    IMAGES_DIR,
    COORD_TOKEN_MIN_ID,
    IMAGE_TOKEN_ID,
    M1_SEED,
    MODEL_COMMIT,
    MODEL_ID,
    OBJ_TOKEN_ID,
    OUTPUT_DIR,
    SOURCE_DIR,
    SOURCE_FILES,
    dump_json,
    ensure_dirs,
    env_versions,
    git_head,
    sha256_bytes,
    sha256_file,
    sha256_text,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OFFICIAL_REPO = REPO.parent / "_vlm_m0" / "official_repo"
OFFICIAL_REPO = Path(os.environ.get("RAVEN_VLM_OFFICIAL_REPO", str(DEFAULT_OFFICIAL_REPO)))
if OFFICIAL_REPO.is_dir():
    sys.path.insert(0, str(OFFICIAL_REPO))
    from wevisone_vl.engine import SYSTEM_PROMPT  # type: ignore
    from wevisone_vl.prompts import build_prompt  # type: ignore
else:  # pragma: no cover - official mirror is present in the M1 environment
    SYSTEM_PROMPT = "You are a helpful assistant."

    def build_prompt(task: str, query: str = "", **kwargs) -> str:  # type: ignore
        if task == "detection":
            labels = [x.strip() for x in query.splitlines() if x.strip()]
            return "Locate all the instances that match the following description: " + ". ".join(labels) + "."
        if task == "ocr":
            return "detect all the word in the box format"
        raise ValueError(task)


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_rect(img: Image.Image, box, fill, outline=(20, 20, 20), width=3):
    ImageDraw.Draw(img).rectangle(box, fill=fill, outline=outline, width=width)


def draw_ellipse(img: Image.Image, box, fill, outline=(20, 20, 20), width=3):
    ImageDraw.Draw(img).ellipse(box, fill=fill, outline=outline, width=width)


def make_square_1obj() -> Image.Image:
    img = Image.new("RGB", (384, 384), (232, 238, 245))
    draw_rect(img, (96, 120, 286, 274), (212, 48, 42))
    # small highlight block to give the object texture
    draw_rect(img, (116, 140, 170, 168), (245, 178, 160), outline=None, width=0)
    return img


def make_wide_2obj() -> Image.Image:
    img = Image.new("RGB", (640, 320), (176, 214, 240))
    ImageDraw.Draw(img).rectangle((0, 250, 640, 320), fill=(96, 158, 92))
    draw_rect(img, (70, 120, 250, 250), (205, 54, 42))
    draw_ellipse(img, (380, 130, 560, 252), (38, 92, 196))
    return img


def make_tall_1obj() -> Image.Image:
    img = Image.new("RGB", (320, 640), (214, 230, 198))
    draw_rect(img, (100, 210, 224, 420), (224, 134, 38))
    draw_ellipse(img, (122, 238, 198, 300), (250, 230, 170))
    return img


def make_extreme_wide() -> Image.Image:
    img = Image.new("RGB", (1024, 96), (18, 30, 58))
    ImageDraw.Draw(img).rectangle((0, 0, 1024, 12), fill=(32, 54, 94))
    draw_rect(img, (610, 22, 782, 76), (250, 204, 38), outline=(255, 244, 180), width=3)
    return img


def make_ocr_chinese() -> Image.Image:
    img = Image.new("RGB", (512, 256), (250, 248, 240))
    d = ImageDraw.Draw(img)
    f1 = _font(104)
    f2 = _font(62)
    d.text((34, 44), "停止", font=f1, fill=(18, 18, 18))
    d.text((236, 86), "安全出口", font=f2, fill=(178, 28, 28))
    d.rectangle((12, 12, 500, 244), outline=(40, 40, 40), width=3)
    return img


def make_blank_empty() -> Image.Image:
    arr = np.zeros((192, 320, 3), dtype=np.uint8)
    for y in range(192):
        base = 226 - int(18 * y / 191)
        arr[y, :, :] = (base, base + 4, base + 8)
    return Image.fromarray(arr, mode="RGB")


def make_multi_5obj() -> Image.Image:
    img = Image.new("RGB", (480, 480), (238, 232, 214))
    ImageDraw.Draw(img).rectangle((0, 330, 480, 480), fill=(178, 204, 160))
    draw_rect(img, (35, 70, 150, 190), (212, 50, 44))
    draw_ellipse(img, (190, 80, 310, 196), (40, 90, 190))
    draw_rect(img, (345, 60, 448, 190), (242, 190, 36), outline=(80, 64, 20))
    draw_ellipse(img, (74, 242, 210, 392), (44, 154, 96))
    draw_rect(img, (282, 250, 420, 390), (142, 78, 196))
    return img


def make_no_match_unicorn() -> Image.Image:
    img = Image.new("RGB", (384, 384), (244, 240, 228))
    draw_rect(img, (52, 178, 180, 286), (196, 78, 44))
    draw_ellipse(img, (206, 168, 332, 292), (40, 132, 152))
    return img


CASES = [
    {
        "id": "square_1to1_1obj",
        "kind": "generate",
        "title": "1:1 square, single target (detection all objects)",
        "aspect_group": "1:1",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 1,
        "image_maker": make_square_1obj,
        "tags": ["1:1", "1_target", "detection"],
    },
    {
        "id": "seg_square_1obj",
        "kind": "generate",
        "title": "Segmentation prompt on 1:1 square (emits <OBJ> inside box)",
        "aspect_group": "1:1",
        "task": "segmentation",
        "query": "all objects",
        "target_count_hint": 1,
        "image_maker": make_square_1obj,
        "image_source": "square_1to1_1obj",
        "tags": ["1:1", "segmentation", "obj_token", "detection"],
    },
    {
        "id": "wide_2obj_640x320",
        "kind": "generate",
        "title": "Wide 2:1 image, two targets (detection all objects)",
        "aspect_group": "wide",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 2,
        "image_maker": make_wide_2obj,
        "tags": ["wide", "M_target", "detection"],
    },
    {
        "id": "tall_1obj_320x640",
        "kind": "generate",
        "title": "Tall 1:2 image, single target (detection all objects)",
        "aspect_group": "tall",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 1,
        "image_maker": make_tall_1obj,
        "tags": ["tall", "1_target", "detection"],
    },
    {
        "id": "extreme_wide_1024x96",
        "kind": "generate",
        "title": "Extreme 10.67:1 aspect ratio, single target",
        "aspect_group": "extreme_wide",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 1,
        "image_maker": make_extreme_wide,
        "tags": ["extreme_aspect", "1_target", "detection"],
    },
    {
        "id": "ocr_chinese_512x256",
        "kind": "generate",
        "title": "Chinese OCR sample (停止 / 安全出口)",
        "aspect_group": "wide",
        "task": "ocr",
        "query": "",
        "target_count_hint": 2,
        "image_maker": make_ocr_chinese,
        "tags": ["ocr", "chinese", "M_target"],
    },
    {
        "id": "blank_empty_320x192",
        "kind": "generate",
        "title": "Blank gradient image, empty target (detection all objects)",
        "aspect_group": "wide",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 0,
        "image_maker": make_blank_empty,
        "tags": ["empty_target", "0_target", "detection"],
    },
    {
        "id": "multi_5obj_480x480",
        "kind": "generate",
        "title": "1:1 scene with five targets (M targets)",
        "aspect_group": "1:1",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 5,
        "image_maker": make_multi_5obj,
        "tags": ["1:1", "M_target", "detection"],
    },
    {
        "id": "no_match_unicorn_384x384",
        "kind": "generate",
        "title": "No-match query (unicorn) on a non-empty scene -> empty target",
        "aspect_group": "1:1",
        "task": "detection",
        "query": "unicorn",
        "target_count_hint": 0,
        "image_maker": make_no_match_unicorn,
        "tags": ["empty_target", "no_match_query", "detection"],
    },
    {
        "id": "obj_capture_square",
        "kind": "teacher_obj",
        "title": "Teacher-forced <OBJ> capture case (pre-final-RMSNorm hidden)",
        "aspect_group": "1:1",
        "task": "detection",
        "query": "all objects",
        "target_count_hint": 1,
        "image_maker": make_square_1obj,
        "image_source": "square_1to1_1obj",
        "teacher_content": "<box><0><0><500><500><OBJ></box>",
        "tags": ["teacher", "obj_hidden", "1:1"],
    },
]


def main() -> int:
    ensure_dirs()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    proc = AutoProcessor.from_pretrained(str(SOURCE_DIR))
    cfg = AutoConfig.from_pretrained(str(SOURCE_DIR))
    # Compute M-RoPE exactly as Qwen3VLModel.get_rope_index without loading weights.
    dummy = type("DummyQwen3VLModel", (), {})()
    dummy.config = cfg

    def _vision_position_ids(start_position, grid_thw, temp_merge_size=1, spatial_merge_size=1,
                             time_interval=1, device=None):
        return Qwen3VLModel.get_vision_position_ids(
            dummy, start_position, grid_thw, temp_merge_size, spatial_merge_size,
            time_interval, device,
        )

    dummy.get_vision_position_ids = _vision_position_ids

    image_meta = {}
    built_cases = []
    for case in CASES:
        cid = case["id"]
        image_id = case.get("image_source", cid)
        if image_id not in image_meta:
            img = case["image_maker"]()
            img_path = IMAGES_DIR / f"{image_id}.png"
            img.save(img_path, format="PNG", optimize=False)
            image_meta[image_id] = {
                "file": f"images/{image_id}.png",
                "sha256": sha256_file(img_path),
                "bytes": img_path.stat().st_size,
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
            }
        img = Image.open(IMAGES_DIR / f"{image_id}.png").convert("RGB")
        prompt = build_prompt(case["task"], case["query"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        if case["kind"] == "teacher_obj":
            messages = messages + [{"role": "assistant", "content": case["teacher_content"]}]
            chat_text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            chat_text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ins = proc(text=[chat_text], images=[img], padding=True, return_tensors="pt")
        input_ids = ins["input_ids"].to(torch.long)
        attention_mask = ins["attention_mask"].to(torch.long)
        mm_token_type_ids = ins["mm_token_type_ids"].to(torch.long)
        pixel_values = ins["pixel_values"].to(torch.float32)
        image_grid_thw = ins["image_grid_thw"].to(torch.long)
        position_ids, rope_deltas = Qwen3VLModel.get_rope_index(
            dummy,
            input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )
        assert position_ids.shape[0] == 3 and position_ids.shape[1] == 1
        obj_indices = [int(i) for i in (input_ids[0] == OBJ_TOKEN_ID).nonzero(as_tuple=False).reshape(-1).tolist()]
        if case["kind"] == "teacher_obj":
            if len(obj_indices) != 1:
                raise RuntimeError(f"teacher fixture must have exactly one <OBJ>: {obj_indices}")
        else:
            if obj_indices:
                raise RuntimeError(f"generation fixture unexpectedly contains <OBJ>: {obj_indices}")
        built = {
            "id": cid,
            "kind": case["kind"],
            "title": case["title"],
            "aspect_group": case["aspect_group"],
            "tags": case["tags"],
            "task": case["task"],
            "query": case["query"],
            "prompt": prompt,
            "target_count_hint": case["target_count_hint"],
            "image_id": image_id,
            "image": image_meta[image_id],
            "chat_text": chat_text,
            "chat_text_sha256": sha256_text(chat_text),
            "input_ids": input_ids[0].tolist(),
            "input_ids_sha256": sha256_text(",".join(str(x) for x in input_ids[0].tolist())),
            "input_ids_shape": list(input_ids.shape),
            "attention_mask": attention_mask[0].tolist(),
            "mm_token_type_ids": mm_token_type_ids[0].tolist(),
            "mm_token_type_ids_unique": sorted(set(mm_token_type_ids[0].tolist())),
            "image_grid_thw": image_grid_thw.tolist(),
            "n_image_tokens": int((input_ids == IMAGE_TOKEN_ID).sum().item()),
            "n_visual_tokens": int(np.prod(image_grid_thw[0].numpy()) // 4),
            "pixel_values_shape": list(pixel_values.shape),
            "pixel_values_sha256": sha256_bytes(pixel_values.numpy().astype("<f4", copy=False).tobytes()),
            "position_ids": position_ids.tolist(),
            "position_ids_shape": list(position_ids.shape),
            "rope_delta": int(rope_deltas[0, 0].item()),
        }
        if case["kind"] == "teacher_obj":
            built["teacher_content"] = case["teacher_content"]
            built["obj_token_index"] = obj_indices[0]
            built["obj_input_token_id"] = int(input_ids[0, obj_indices[0]].item())
            built["obj_pre_norm_hidden_sha256_placeholder"] = None
        built_cases.append(built)
        print(f"[fixtures] {cid}: image={img.size} grid={image_grid_thw.tolist()} "
              f"n_image={built['n_image_tokens']} S={len(built['input_ids'])} "
              f"pos_shape={built['position_ids_shape']} rope_delta={built['rope_delta']}", flush=True)

    # Verify coordinate token id mapping <n> -> COORD_TOKEN_MIN_ID+n for 0..1000.
    tok = proc.tokenizer
    for n in (0, 1, 10, 500, 999, 1000):
        tid = int(tok.convert_tokens_to_ids(f"<{n}>"))
        if tid != COORD_TOKEN_MIN_ID + n:
            raise RuntimeError(f"coordinate token mapping drift: <{n}> -> {tid}")
    if int(tok.convert_tokens_to_ids("<OBJ>")) != OBJ_TOKEN_ID:
        raise RuntimeError("<OBJ> token id drift")

    doc = {
        "schema_version": 1,
        "fixture_version": "vlm-m1-golden-v1",
        "seed": M1_SEED,
        "model_id": MODEL_ID,
        "model_commit": MODEL_COMMIT,
        "source_files": {
            k: {"sha256": sha256_file(SOURCE_DIR / k), "bytes": (SOURCE_DIR / k).stat().st_size}
            for k in SOURCE_FILES
        },
        "processor": {
            "type": type(proc).__name__,
            "image_processor": type(proc.image_processor).__name__,
            "tokenizer_sha256": sha256_file(SOURCE_DIR / "tokenizer.json"),
            "processor_config_sha256": sha256_file(SOURCE_DIR / "processor_config.json"),
            "system_prompt": SYSTEM_PROMPT,
        },
        "env": env_versions(),
        "git_head": git_head(),
        "cases": built_cases,
    }
    dump_json(FIXTURE_DIR / "m1_golden.json", doc)
    print(f"[fixtures] wrote {FIXTURE_DIR / 'm1_golden.json'} ({len(built_cases)} cases)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
