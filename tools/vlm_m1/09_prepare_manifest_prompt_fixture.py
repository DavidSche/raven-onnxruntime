#!/usr/bin/env python3
"""Build the manifest-aligned prompt-side fixture for default Go preprocessing.

The historical ``m1_golden.json`` was generated with the Hugging Face
processor defaults (``shortest_edge=65536`` / ``longest_edge=16777216``), while
the Go default and artifact manifest use ``min_pixels=16384`` /
``max_pixels=2073600``.  The frozen L1-L5 validation artifacts and expected
generation tokens depend on the historical fixture, so this script does NOT
overwrite it.  Instead it materialises a small companion fixture with the
manifest limits and the exact processor/tokenizer/M-RoPE arrays for the same
images and chat texts.

Run with an environment that has transformers/Pillow (for example the M0/M1
venv) and the local source model directory:

    ../_vlm_m0/venv/Scripts/python.exe tools/vlm_m1/09_prepare_manifest_prompt_fixture.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image

from _common import (
    FIXTURE_DIR,
    IMAGE_TOKEN_ID,
    OBJ_TOKEN_ID,
    dump_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
)

REPO = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO / "models" / "vlm" / "wevisone-vl-2b-onnx" / "manifest.json"
LEGACY_PATH = FIXTURE_DIR / "m1_golden.json"
OUT_PATH = FIXTURE_DIR / "m1_manifest_prompt_fixture.json"


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    params = manifest["params"]
    min_pixels = int(params["min_pixels"])
    max_pixels = int(params["max_pixels"])
    legacy = json.loads(LEGACY_PATH.read_text(encoding="utf-8"))
    legacy_sha = sha256_file(LEGACY_PATH)

    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    source_dir = Path(
        os.environ.get(
            "RAVEN_VLM_MODEL_DIR", str(REPO / "models" / "vlm" / "wevisone-vl-2b-source")
        )
    )

    proc = AutoProcessor.from_pretrained(
        str(source_dir), min_pixels=min_pixels, max_pixels=max_pixels
    )
    cfg = AutoConfig.from_pretrained(str(source_dir))
    dummy = type("DummyQwen3VLModel", (), {})()
    dummy.config = cfg

    def _vision_position_ids(
        start_position,
        grid_thw,
        temp_merge_size=1,
        spatial_merge_size=1,
        time_interval=1,
        device=None,
    ):
        return Qwen3VLModel.get_vision_position_ids(
            dummy,
            start_position,
            grid_thw,
            temp_merge_size,
            spatial_merge_size,
            time_interval,
            device,
        )

    dummy.get_vision_position_ids = _vision_position_ids

    cases = []
    for legacy_case in legacy["cases"]:
        cid = legacy_case["id"]
        img_path = FIXTURE_DIR / legacy_case["image"]["file"]
        img = Image.open(img_path).convert("RGB")
        chat_text = legacy_case["chat_text"]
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
        if position_ids.shape[0] != 3 or position_ids.shape[1] != 1:
            raise RuntimeError(f"{cid}: unexpected position_ids shape {position_ids.shape}")
        if chat_text != legacy_case["chat_text"]:
            raise RuntimeError(f"{cid}: chat_text drift detected")
        built = {
            "id": cid,
            "task": legacy_case["task"],
            "query": legacy_case["query"],
            "prompt": legacy_case["prompt"],
            "image_id": legacy_case["image_id"],
            "image": legacy_case["image"],
            "chat_text_sha256": sha256_text(chat_text),
            "input_ids": input_ids[0].tolist(),
            "input_ids_sha256": sha256_text(
                ",".join(str(x) for x in input_ids[0].tolist())
            ),
            "input_ids_shape": list(input_ids.shape),
            "attention_mask": attention_mask[0].tolist(),
            "mm_token_type_ids": mm_token_type_ids[0].tolist(),
            "mm_token_type_ids_unique": sorted(
                set(mm_token_type_ids[0].tolist())
            ),
            "image_grid_thw": image_grid_thw.tolist(),
            "n_image_tokens": int((input_ids == IMAGE_TOKEN_ID).sum().item()),
            "n_visual_tokens": int(np.prod(image_grid_thw[0].numpy()) // 4),
            "pixel_values_shape": list(pixel_values.shape),
            "pixel_values_sha256": sha256_bytes(
                pixel_values.numpy().astype("<f4", copy=False).tobytes()
            ),
            "position_ids": position_ids.tolist(),
            "position_ids_shape": list(position_ids.shape),
            "rope_delta": int(rope_deltas[0, 0].item()),
        }
        cases.append(built)
        print(
            f"[manifest-fixture] {cid}: grid={built['image_grid_thw']} "
            f"n_image={built['n_image_tokens']} S={len(built['input_ids'])} "
            f"rope_delta={built['rope_delta']}",
            flush=True,
        )

    # Contract checks: coordinate tokens, OBJ token and image count parity.
    tok = proc.tokenizer
    if int(tok.convert_tokens_to_ids("<OBJ>")) != OBJ_TOKEN_ID:
        raise RuntimeError("<OBJ> token id drift")
    for case in cases:
        if case["n_image_tokens"] != case["n_visual_tokens"]:
            raise RuntimeError(
                f"{case['id']}: image tokens {case['n_image_tokens']} != visual {case['n_visual_tokens']}"
            )

    doc = {
        "schema_version": 1,
        "fixture_version": "vlm-m1-manifest-prompt-v1",
        "source": {
            "manifest_path": "models/vlm/wevisone-vl-2b-onnx/manifest.json",
            "manifest_sha256": sha256_file(MANIFEST_PATH),
            "legacy_fixture_path": "tools/vlm_m1/fixtures/m1_golden.json",
            "legacy_fixture_sha256": legacy_sha,
            "source_model": "models/vlm/wevisone-vl-2b-source",
        },
        "processor": {
            "type": type(proc).__name__,
            "image_processor": type(proc.image_processor).__name__,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "size": {
                "shortest_edge": int(proc.image_processor.size["shortest_edge"]),
                "longest_edge": int(proc.image_processor.size["longest_edge"]),
            },
        },
        "cases": cases,
    }
    dump_json(OUT_PATH, doc)
    print(f"[manifest-fixture] wrote {OUT_PATH} sha256={sha256_file(OUT_PATH)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
