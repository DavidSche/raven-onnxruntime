#!/usr/bin/env python3
"""M0: real-weight prefill / decode timing proxy for Plan A vs Plan B decision.

Loads the official bf16 model with low_cpu_mem_usage (important: this machine
has limited RAM), runs one prefill and a few single-token decode steps, and
records medians.  These timings are a proxy for the real ONNX decoder until
M1 export exists; combined with the Go toy Plan A/B delta they bound the
extra per-call overhead of a separate embed_tokens session.
"""
from __future__ import annotations

import faulthandler
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("RAVEN_VLM_SOURCE_DIR", str(REPO.parent / "models" / "vlm" / "wevisone-vl-2b-source")))
OUT = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(REPO.parent / "_vlm_m0" / "output"))) / "real_weight_timings.json"
SYSTEM_PROMPT = "You are a helpful assistant."
OFFICIAL_DETECTION_PROMPT = (
    "Locate all the instances that match the following description: all objects."
)


def log(*a):
    print(*a, flush=True)


def main() -> int:
    faulthandler.enable(file=sys.stderr)
    out_dir = OUT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log("loading processor")
    processor = AutoProcessor.from_pretrained(str(SOURCE))
    log("processor loaded")
    img = Image.new("RGB", (320, 192), (32, 96, 160))
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            px[x, y] = ((x * 255) // max(1, img.width - 1), (y * 255) // max(1, img.height - 1), 96)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": OFFICIAL_DETECTION_PROMPT}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<box><0><0><500><500><OBJ></box>"}]},
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(
        text=[prompt_text],
        images=[img],
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: (v.to("cuda:0") if torch.is_tensor(v) else v) for k, v in inputs.items()}
    input_ids = inputs["input_ids"]
    seq_len = int(input_ids.shape[1])

    log("loading model", str(SOURCE))
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(SOURCE), dtype=torch.bfloat16, low_cpu_mem_usage=True)
    log("model loaded on cpu in", time.time() - t0)
    model.to("cuda:0")
    model.eval()
    load_s = time.time() - t0
    torch.cuda.synchronize()
    log("model on cuda, load_s", load_s)

    def sync_ms(fn, warmup=2, iters=5):
        times = []
        for i in range(warmup + iters):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t) * 1000.0
            if i >= warmup:
                times.append(dt)
            del out
        times.sort()
        return {"median_ms": times[len(times) // 2], "min_ms": times[0], "max_ms": times[-1], "samples_ms": times}

    # Prefill: full model (vision tower included; vision is one-time in the real pipeline).
    def prefill():
        with torch.no_grad():
            return model(**inputs, use_cache=True)

    log("prefill timing start")
    prefill_timing = sync_ms(prefill, warmup=2, iters=5)
    log("prefill timing done", {k: v for k, v in prefill_timing.items() if k != "samples_ms"})

    # Vision tower alone (one-time per image in the real pipeline).
    def vision_only():
        with torch.no_grad():
            return model.model.get_image_features(
                inputs["pixel_values"], image_grid_thw=inputs["image_grid_thw"]
            )

    log("vision-only timing start")
    vision_timing = sync_ms(vision_only, warmup=2, iters=5)
    log("vision-only timing done", {k: v for k, v in vision_timing.items() if k != "samples_ms"})

    # Embedding lookup alone and decoder-only (language_model) prefill, using
    # inputs/visual masks captured from a full forward.  This bounds the extra
    # call overhead of Plan A (separate embed_tokens) relative to Plan B.
    captured_lm = {}

    def capture_lm_inputs(_module, _args, kwargs):
        for key in (
            "inputs_embeds",
            "position_ids",
            "attention_mask",
            "visual_pos_masks",
            "deepstack_visual_embeds",
        ):
            if key in kwargs and kwargs[key] is not None:
                captured_lm[key] = kwargs[key]
        return None

    handle = model.model.language_model.register_forward_pre_hook(capture_lm_inputs, with_kwargs=True)
    with torch.no_grad():
        _ = model(**inputs, use_cache=False)
    handle.remove()

    embed_layer = model.model.get_input_embeddings()

    def embed_only():
        with torch.no_grad():
            return embed_layer(input_ids)

    log("embed-only timing start")
    embed_timing = sync_ms(embed_only, warmup=2, iters=5)
    log("embed-only timing done", {k: v for k, v in embed_timing.items() if k != "samples_ms"})

    decoder_inputs = {
        "input_ids": None,
        "inputs_embeds": captured_lm["inputs_embeds"],
        "position_ids": captured_lm["position_ids"],
        "attention_mask": captured_lm["attention_mask"],
        "visual_pos_masks": captured_lm["visual_pos_masks"],
        "deepstack_visual_embeds": captured_lm["deepstack_visual_embeds"],
    }

    def decoder_only_prefill():
        with torch.no_grad():
            return model.model.language_model(**decoder_inputs, use_cache=True)

    log("decoder-only prefill timing start")
    decoder_only_timing = sync_ms(decoder_only_prefill, warmup=2, iters=5)
    log(
        "decoder-only prefill timing done",
        {k: v for k, v in decoder_only_timing.items() if k != "samples_ms"},
    )

    # Decode: one prefill to obtain cache, then single-token forwards with growing cache.
    with torch.no_grad():
        prefill_out = model(**inputs, use_cache=True)
    log("prefill_out done; cache type", type(prefill_out.past_key_values).__name__)
    cache_type = type(prefill_out.past_key_values).__name__
    cache = prefill_out.past_key_values
    _, delta = model.model.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=inputs.get("image_grid_thw"),
        attention_mask=inputs.get("attention_mask"),
        mm_token_type_ids=inputs.get("mm_token_type_ids"),
    )
    decode_delta = int(delta[0, 0].item())
    next_id = torch.tensor([[int(input_ids[0, -1].item())]], device="cuda:0", dtype=torch.long)
    mask = inputs["attention_mask"]

    def decode_embed_only():
        with torch.no_grad():
            return embed_layer(next_id)

    log("decode embed-only timing start")
    decode_embed_timing = sync_ms(decode_embed_only, warmup=2, iters=5)
    log("decode embed-only timing done", {k: v for k, v in decode_embed_timing.items() if k != "samples_ms"})

    decode_steps = []

    def decode_once(step: int, cache_obj, mask_obj):
        past_len = int(cache_obj.get_seq_length()) if hasattr(cache_obj, "get_seq_length") else seq_len + step
        pos = past_len + decode_delta
        pos_ids = torch.full((3, 1, 1), pos, dtype=torch.long, device="cuda:0")
        mask_new = torch.cat([mask_obj, torch.ones((1, 1), dtype=torch.long, device="cuda:0")], dim=1)
        with torch.no_grad():
            return model(input_ids=next_id, attention_mask=mask_new, position_ids=pos_ids, past_key_values=cache_obj, use_cache=True)

    # warmup decode steps (reuse cache; grows each time)
    for step in range(2):
        out = decode_once(step, cache, mask)
        del out
    for step in range(5):
        past_len = int(cache.get_seq_length())
        pos = past_len + decode_delta
        pos_ids = torch.full((3, 1, 1), pos, dtype=torch.long, device="cuda:0")
        mask_new = torch.cat([mask, torch.ones((1, 1), dtype=torch.long, device="cuda:0")], dim=1)
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=next_id, attention_mask=mask_new, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) * 1000.0
        decode_steps.append(dt)
        mask = mask_new
        del out
    decode_steps.sort()
    log("decode timing done", decode_steps)
    decode_timing = {
        "median_ms": decode_steps[len(decode_steps) // 2],
        "min_ms": decode_steps[0],
        "max_ms": decode_steps[-1],
        "samples_ms": decode_steps,
        "steps": len(decode_steps),
        "cache_seq_len_before": seq_len,
        "decode_delta": decode_delta,
    }

    report = {
        "source": str(SOURCE),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_cudnn": torch.backends.cudnn.version(),
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0),
        "dtype": str(next(model.parameters()).dtype),
        "seq_len": seq_len,
        "input_grid_thw": inputs["image_grid_thw"].tolist(),
        "prompt_text": prompt_text,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "load_seconds": load_s,
        "prefill_full_model": prefill_timing,
        "vision_only": vision_timing,
        "embed_only_prefill": embed_timing,
        "decoder_only_prefill_language_model": decoder_only_timing,
        "decode_single_token": decode_timing,
        "decode_embed_only": decode_embed_timing,
        "plan_a_overhead_proxy": {
            "embed_share_of_prefill_pct": 100.0
            * embed_timing["median_ms"]
            / (embed_timing["median_ms"] + decoder_only_timing["median_ms"]),
            "embed_share_of_decode_pct": 100.0
            * decode_embed_timing["median_ms"]
            / decode_timing["median_ms"],
            "note": "PyTorch proxy only; ONNX Runtime session-call overhead is measured on the toy graphs in go_ort_probe.json (plan_ab).",
        },
        "decode_cache_type": cache_type,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "note": "prefill includes vision tower; vision_only is model.model.get_image_features; decode is single-token language model forward with DynamicCache. ONNX decoder timings will replace these proxies in M1/M4.",
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("prefill_full_model", "vision_only", "embed_only_prefill", "decoder_only_prefill_language_model", "decode_single_token", "decode_embed_only", "prompt_text")}, indent=1))
    print("prefill_ms", {k: v for k, v in prefill_timing.items() if k != "samples_ms"})
    print("vision_ms", {k: v for k, v in vision_timing.items() if k != "samples_ms"})
    print("embed_ms", {k: v for k, v in embed_timing.items() if k != "samples_ms"})
    print("decoder_only_ms", {k: v for k, v in decoder_only_timing.items() if k != "samples_ms"})
    print("decode_ms", {k: v for k, v in decode_timing.items() if k != "samples_ms"})
    print("decode_embed_ms", {k: v for k, v in decode_embed_timing.items() if k != "samples_ms"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
