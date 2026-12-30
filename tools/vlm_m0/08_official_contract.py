#!/usr/bin/env python3
"""M0: pin official WeVisOne-VL prompt/protocol/decoder contracts.

Uses the pinned Tencent/WeVisOne-VL core inference sources at commit
80ecbdddb9526727c312f2c837d97e0ddf04e01f (kept in _vlm_m0/official_repo) and
the official processor + mask_decoder.pt to produce:

- _vlm_m0/output/official_contract.json : audited prompt/parse/chat/CNN/decoder facts
- tools/vlm_m0/fixtures/prompt_golden.json : small golden fixture for M2 tokenizer/prompt tests

Requires the locked M0 venv (_vlm_m0/venv_m0, Python 3.11.9).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO / "models" / "vlm" / "wevisone-vl-2b-source"
DEFAULT_OFFICIAL_REPO = REPO.parent / "_vlm_m0" / "official_repo"
PINNED_COMMIT = "80ecbdddb9526727c312f2c837d97e0ddf04e01f"
OFFICIAL_DETECTION_PROMPT = (
    "Locate all the instances that match the following description: all objects."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_image() -> Image.Image:
    """Same deterministic 320x192 RGB test image as 02_official_hooks.py."""
    img = Image.new("RGB", (320, 192), (32, 96, 160))
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            px[x, y] = (
                (x * 255) // max(1, img.width - 1),
                (y * 255) // max(1, img.height - 1),
                96,
            )
    return img


def main() -> int:
    source = Path(os.environ.get("RAVEN_VLM_SOURCE_DIR", str(DEFAULT_SOURCE)))
    official_repo = Path(os.environ.get("RAVEN_VLM_OFFICIAL_REPO", str(DEFAULT_OFFICIAL_REPO)))
    out_dir = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(REPO.parent / "_vlm_m0" / "output")))
    fixture_dir = Path(os.environ.get("RAVEN_VLM_M0_FIXTURES", str(REPO / "tools" / "vlm_m0" / "fixtures")))
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir.mkdir(parents=True, exist_ok=True)

    if not official_repo.is_dir():
        raise SystemExit(f"official repo mirror not found: {official_repo}")
    sys.path.insert(0, str(official_repo))

    from transformers import AutoProcessor
    from wevisone_vl.config import Qwen3VLSegConfig
    from wevisone_vl.decoder import build_mask_decoder_from_qwen
    from wevisone_vl.engine import (
        BOX_RE,
        COORD_RE,
        SEG_RE,
        SYSTEM_PROMPT,
        _pil_to_float_rgb,
        parse_seg_boxes,
    )
    from wevisone_vl.feature_bridge import assert_cnn_rgb, premerge_tokens_to_2d
    from wevisone_vl.prompts import TASKS, build_prompt

    # 1. Hash the pinned official core sources for auditability.
    repo_files = {}
    for p in sorted(official_repo.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(official_repo).as_posix()
        if "__pycache__" in rel.split("/") or rel.endswith(".pyc"):
            continue
        repo_files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    # 2. Prompt builder golden across all 11 official tasks.
    task_inputs = {
        "detection": {"query": "person\ncar"},
        "referring": {"query": "the red car"},
        "point": {"query": "person\ncar"},
        "count_box": {"query": "cars"},
        "count_point": {"query": "cars"},
        "segmentation": {"query": "the red car"},
        "matting": {"query": "the red car"},
        "ocr": {"query": ""},
        "ocr_grounding": {"query": "STOP"},
        "visual_prompt": {
            "query": "",
            "reference_boxes": [[10, 20, 110, 220]],
            "image_size": [320, 192],
        },
        "freeform": {"query": "describe the image"},
    }
    prompts = {}
    for task in TASKS:
        kwargs = task_inputs[task]
        prompt = build_prompt(task, kwargs.get("query", ""), **{k: v for k, v in kwargs.items() if k != "query"})
        prompts[task] = {"input": kwargs, "prompt": prompt}
    unknown_task_raises = False
    try:
        build_prompt("not_a_task", "x")
    except ValueError:
        unknown_task_raises = True
    detection_matches_engine_prompt = (
        prompts["detection"]["prompt"]
        == "Locate all the instances that match the following description: person. car."
    )
    official_detection_prompt_matches_build_prompt = (
        build_prompt("detection", "all objects") == OFFICIAL_DETECTION_PROMPT
    )

    # 3. parse_seg_boxes golden (verified against official engine module).
    parse_cases_raw = [
        ("official_box_then_obj", "<box><10><20><300><400><OBJ></box>"),
        ("case_insensitive", "<BOX><10><20><300><400><obj></BOX>"),
        ("obj_outside_box_is_ignored", "<box><10><20><300><400></box><OBJ>"),
        ("truncated_box_at_eof", "<box><10><20><300><400><OBJ>"),
        ("im_end_stops_parsing", "<box><10><20><300><400><OBJ></box><|im_end|><box><1><1><999><999><OBJ></box>"),
        ("uses_last_four_numbers", "<box><0><0><100><200><300><400><OBJ></box>"),
        ("invalid_ordering_rejected", "<box><300><20><10><400><OBJ></box>"),
        ("out_of_range_rejected", "<box><10><20><1001><400><OBJ></box>"),
        ("multiple_boxes", "<box><0><0><100><100><OBJ></box><box><200><200><800><800><OBJ></box>"),
        ("empty", ""),
    ]
    parse_expected = {
        "official_box_then_obj": [[0.01, 0.02, 0.3, 0.4]],
        "case_insensitive": [[0.01, 0.02, 0.3, 0.4]],
        "obj_outside_box_is_ignored": [],
        "truncated_box_at_eof": [[0.01, 0.02, 0.3, 0.4]],
        "im_end_stops_parsing": [[0.01, 0.02, 0.3, 0.4]],
        "uses_last_four_numbers": [[0.1, 0.2, 0.3, 0.4]],
        "invalid_ordering_rejected": [],
        "out_of_range_rejected": [],
        "multiple_boxes": [[0.0, 0.0, 0.1, 0.1], [0.2, 0.2, 0.8, 0.8]],
        "empty": [],
    }
    parse_cases = []
    parse_all_match = True
    for name, text in parse_cases_raw:
        got = parse_seg_boxes(text)
        want = parse_expected[name]
        ok = len(got) == len(want) and all(
            len(a) == 4 and all(abs(a[i] - b[i]) <= 1e-9 for i in range(4))
            for a, b in zip(got, want)
        )
        parse_all_match = parse_all_match and ok
        parse_cases.append({"name": name, "text": text, "expected": want, "actual": got, "match": ok})

    # 4. Tokenizer IDs + official chat template (generation + teacher-forced).
    processor = AutoProcessor.from_pretrained(str(source))
    tokenizer = processor.tokenizer
    special_ids = {
        "<OBJ>": tokenizer.convert_tokens_to_ids("<OBJ>"),
        "<|im_start|>": tokenizer.convert_tokens_to_ids("<|im_start|>"),
        "<|im_end|>": tokenizer.convert_tokens_to_ids("<|im_end|>"),
        "<|endoftext|>": tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        "<|image_pad|>": tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        "<|vision_start|>": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        "<|vision_end|>": tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    }
    img = make_image()
    gen_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": OFFICIAL_DETECTION_PROMPT},
            ],
        },
    ]
    gen_text = processor.apply_chat_template(gen_messages, tokenize=False, add_generation_prompt=True)
    gen_inputs = processor(text=[gen_text], images=[img], padding=True, return_tensors="pt")
    gen_ids = gen_inputs["input_ids"][0].tolist()

    assistant_content = "<box><0><0><500><500><OBJ></box>"
    teacher_messages = gen_messages + [{"role": "assistant", "content": assistant_content}]
    teacher_text = processor.apply_chat_template(teacher_messages, tokenize=False, add_generation_prompt=False)
    teacher_inputs = processor(text=[teacher_text], images=[img], padding=True, return_tensors="pt")
    teacher_ids = teacher_inputs["input_ids"][0].tolist()
    seg_id = int(special_ids["<OBJ>"])
    teacher_obj_positions = [i for i, tid in enumerate(teacher_ids) if tid == seg_id]
    assistant_parse_check = parse_seg_boxes(assistant_content + "<|im_end|>")

    # 5. Decoder CNN RGB preprocessing contract (anisotropic 1024x1024 resize).
    decoder_image = img.convert("RGB").resize((1024, 1024), resample=Image.Resampling.BICUBIC)
    cnn = assert_cnn_rgb(_pil_to_float_rgb(decoder_image), cnn_image_size=1024)
    expected_cnn = torch.from_numpy(
        __import__("numpy").asarray(decoder_image, dtype="float32") / 255.0
    ).permute(2, 0, 1).contiguous()
    cnn_diff = float((cnn[0] - expected_cnn).abs().max().item()) if cnn.ndim == 4 else 0.0
    rejects_bad_shape = False
    try:
        assert_cnn_rgb(torch.zeros(1, 3, 256, 192), cnn_image_size=1024)
    except ValueError:
        rejects_bad_shape = True
    accepts_chw = bool(
        assert_cnn_rgb(torch.zeros(3, 1024, 1024), cnn_image_size=1024).shape == (1, 3, 1024, 1024)
    )

    # 6. Mask decoder sidecar + public config contract + strict load.
    sidecar_path = source / "mask_decoder.pt"
    sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=True)
    state_dict = sidecar["state_dict"]
    sidecar_params = int(sum(t.numel() for t in state_dict.values()))
    public_cfg_path = official_repo / "configs" / "wevisone_vl_v1_decoder.json"
    public_cfg = json.loads(public_cfg_path.read_text(encoding="utf-8")) if public_cfg_path.exists() else None
    contract = public_cfg.get("checkpoint_contract", {}) if public_cfg else {}
    cfg_mismatches = []
    if public_cfg:
        for key, expected in public_cfg["cfg"].items():
            actual = sidecar.get("cfg", {}).get(key)
            if isinstance(actual, tuple):
                actual = list(actual)
            if isinstance(expected, list):
                expected = list(expected)
            if actual != expected:
                cfg_mismatches.append({"key": key, "checkpoint": actual, "public": expected})
    mask_cfg = Qwen3VLSegConfig.from_dict(sidecar.get("cfg"))
    fake_qwen = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=2048),
            vision_config=SimpleNamespace(hidden_size=1024),
        )
    )
    decoder = build_mask_decoder_from_qwen(fake_qwen, cfg=mask_cfg)
    load_result = decoder.load_state_dict(state_dict, strict=True)
    decoder_params = int(sum(p.numel() for p in decoder.parameters()))

    # 7. Pre-merge patch order roundtrip check for Phase-2/M6 feature bridge.
    h, w, m, c = 4, 6, 2, 1
    # Construct canonical row-major values then encode in Qwen's [H/m,W/m,m,m] order.
    row_major = torch.arange(h * w, dtype=torch.float32).reshape(h, w)
    qwen_order = (
        row_major.reshape(h // m, m, w // m, m)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(h * w, c)
    )
    restored = premerge_tokens_to_2d(qwen_order, (h, w), m)[0, 0]
    premerge_order_roundtrip = bool(torch.equal(restored, row_major))

    env = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "transformers_version": __import__("transformers").__version__,
        "pillow_version": __import__("PIL").__version__,
    }

    evidence = {
        "pinned_commit": PINNED_COMMIT,
        "official_repo": str(official_repo),
        "official_repo_files": repo_files,
        "environment": env,
        "prompt_protocol": {
            "system_prompt": SYSTEM_PROMPT,
            "tasks": list(TASKS),
            "box_regex": BOX_RE.pattern,
            "coord_regex": COORD_RE.pattern,
            "seg_regex": SEG_RE.pattern,
            "prompts": prompts,
            "unknown_task_raises": unknown_task_raises,
            "detection_matches_engine_prompt": detection_matches_engine_prompt,
            "official_detection_prompt_matches_build_prompt": official_detection_prompt_matches_build_prompt,
            "parse_seg_boxes_cases": parse_cases,
            "parse_all_match": parse_all_match,
            "response_format": "<box><x1><y1><x2><y2><OBJ></box>; <OBJ> is inside the closed box body",
            "assistant_response_sample": assistant_content,
            "assistant_response_parse": assistant_parse_check,
        },
        "token_ids": special_ids,
        "token_id_consistency": {
            "<OBJ>_equals_sidecar_seg_token_id": seg_id == int(sidecar["seg_token_id"]),
            "image_pad_expected_151655": int(special_ids["<|image_pad|>"]) == 151655,
        },
        "chat_template": {
            "generation": {
                "text_sha256": sha256_text(gen_text),
                "text": gen_text,
                "input_ids_shape": list(gen_inputs["input_ids"].shape),
                "input_ids": gen_ids,
                "input_ids_sha256": sha256_text(json.dumps(gen_ids, separators=(",", ":"))),
                "attention_mask_shape": list(gen_inputs["attention_mask"].shape),
                "mm_token_type_ids_unique": sorted(
                    set(int(x) for x in gen_inputs["mm_token_type_ids"].flatten().tolist())
                ),
                "n_image_tokens": int((gen_inputs["input_ids"] == int(special_ids["<|image_pad|>"])).sum().item()),
                "image_grid_thw": gen_inputs["image_grid_thw"].tolist(),
                "pixel_values_shape": list(gen_inputs["pixel_values"].shape),
                "processor_keys": list(gen_inputs.keys()),
            },
            "teacher_forced": {
                "text_sha256": sha256_text(teacher_text),
                "text": teacher_text,
                "input_ids_shape": list(teacher_inputs["input_ids"].shape),
                "input_ids": teacher_ids,
                "input_ids_sha256": sha256_text(json.dumps(teacher_ids, separators=(",", ":"))),
                "obj_positions": teacher_obj_positions,
                "n_obj": len(teacher_obj_positions),
                "image_grid_thw": teacher_inputs["image_grid_thw"].tolist(),
                "n_image_tokens": int(
                    (teacher_inputs["input_ids"] == int(special_ids["<|image_pad|>"])).sum().item()
                ),
            },
        },
        "cnn_rgb_contract": {
            "decoder_image_size": 1024,
            "resample": "PIL.Image.Resampling.BICUBIC",
            "resize_mode": "anisotropic square resize of original RGB (not Qwen smart-resize)",
            "shape": list(cnn.shape),
            "dtype": str(cnn.dtype),
            "value_range": [float(cnn.min().item()), float(cnn.max().item())],
            "max_abs_vs_numpy_reference": cnn_diff,
            "rejects_non_1024_hw": rejects_bad_shape,
            "accepts_chw_and_unsqueezes_bchw": accepts_chw,
            "sha256_float32_bytes": hashlib.sha256(
                cnn[0].contiguous().numpy().tobytes()
            ).hexdigest(),
            "qwen_smart_resize_pixel_values_shape": list(gen_inputs["pixel_values"].shape),
        },
        "mask_decoder_contract": {
            "top_keys": list(sidecar.keys()),
            "sidecar_cfg": sidecar.get("cfg"),
            "seg_token_id": int(sidecar["seg_token_id"]),
            "spatial_merge_size": int(sidecar["spatial_merge_size"]),
            "state_entries": len(state_dict),
            "sidecar_params": sidecar_params,
            "decoder_params": decoder_params,
            "strict_load_ok": True,
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": list(load_result.unexpected_keys),
            "public_config_path": str(public_cfg_path),
            "public_config_contract": contract,
            "public_cfg_mismatches": cfg_mismatches,
            "params_match_public_contract": sidecar_params == contract.get("parameters"),
            "params_delta_vs_public_contract": sidecar_params - int(contract.get("parameters", sidecar_params)),
            "state_entries_match_public_contract": len(state_dict) == contract.get("state_dict_tensors"),
            "upstream_note": "Official public config declares 9,609,764 decoder params, but checkpoint state_dict and strict-loaded module both sum to 9,511,460 (296 tensors); verify_checkpoint.py therefore fails only on this count.",
            "premerge_patch_order_roundtrip_ok": premerge_order_roundtrip,
            "vision_feature_layers": list(sidecar.get("cfg", {}).get("vision_feature_layers", [])),
            "phase2_boundary": "Phase 1 uses only the main VLM; mask_decoder.pt is Phase 2/M6 scope and requires pre-merge features from ViT layers 5/11/17/23 plus 1024x1024 anisotropic RGB.",
        },
    }
    out_path = out_dir / "official_contract.json"
    out_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")

    fixture = {
        "description": f"Generated by tools/vlm_m0/08_official_contract.py from Tencent/WeVisOne-VL@{PINNED_COMMIT}",
        "system_prompt": SYSTEM_PROMPT,
        "tasks": list(TASKS),
        "prompts": prompts,
        "parse_seg_boxes_cases": parse_cases,
        "token_ids": special_ids,
        "chat_template_generation": {
            "text": gen_text,
            "text_sha256": sha256_text(gen_text),
            "input_ids": gen_ids,
            "image_grid_thw": gen_inputs["image_grid_thw"].tolist(),
        },
        "chat_template_teacher_forced": {
            "text": teacher_text,
            "text_sha256": sha256_text(teacher_text),
            "input_ids": teacher_ids,
            "obj_positions": teacher_obj_positions,
            "image_grid_thw": teacher_inputs["image_grid_thw"].tolist(),
        },
        "assistant_response_sample": assistant_content,
    }
    fixture_path = fixture_dir / "prompt_golden.json"
    fixture_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"wrote {out_path}")
    print(f"wrote {fixture_path}")
    print(
        json.dumps(
            {
                "parse_all_match": parse_all_match,
                "unknown_task_raises": unknown_task_raises,
                "detection_matches_engine_prompt": detection_matches_engine_prompt,
                "official_detection_prompt_matches_build_prompt": official_detection_prompt_matches_build_prompt,
                "special_ids": special_ids,
                "gen_input_shape": evidence["chat_template"]["generation"]["input_ids_shape"],
                "teacher_input_shape": evidence["chat_template"]["teacher_forced"]["input_ids_shape"],
                "teacher_obj_positions": teacher_obj_positions,
                "cnn_shape": evidence["cnn_rgb_contract"]["shape"],
                "cnn_diff": cnn_diff,
                "decoder_strict_load_ok": True,
                "decoder_params": decoder_params,
                "params_match_public_contract": evidence["mask_decoder_contract"]["params_match_public_contract"],
                "params_delta_vs_public_contract": evidence["mask_decoder_contract"]["params_delta_vs_public_contract"],
                "premerge_order_roundtrip_ok": premerge_order_roundtrip,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    ok = (
        parse_all_match
        and unknown_task_raises
        and detection_matches_engine_prompt
        and official_detection_prompt_matches_build_prompt
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
