"""M0: load official WeVisOne-VL-2B weights and verify forward-hook evidence.

Validates:
- arbitrary language layer hidden, last layer pre-final-RMSNorm hidden;
- ViT layer 5/11/17/23 pre-merge features and deepstack features;
- <OBJ> token hidden capture at the last decoder layer before final norm;
- final RMSNorm + lm_head + last-token slice semantics;
- M-RoPE prefill/get_rope_index and decode formula on representative grids.

Requires the locked M0 venv (`_vlm_m0/venv_m0`, Python 3.11.9,
torch 2.11.0+cu130, transformers 5.12.1) with CUDA; run from the repo root or anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO / "models" / "vlm" / "wevisone-vl-2b-source"
SYSTEM_PROMPT = "You are a helpful assistant."
OFFICIAL_DETECTION_PROMPT = (
    "Locate all the instances that match the following description: all objects."
)


def _first_tensor(x):
    if isinstance(x, (tuple, list)):
        x = x[0]
    if hasattr(x, "last_hidden_state"):
        x = x.last_hidden_state
    return x


def _stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    orig_dtype_a, orig_dtype_b = str(a.dtype), str(b.dtype)
    a = a.detach().float()
    b = b.detach().float()
    diff = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
    return {
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "orig_dtype_a": orig_dtype_a,
        "orig_dtype_b": orig_dtype_b,
        "dtype_a": str(a.dtype),
        "dtype_b": str(b.dtype),
        "max_abs": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_abs": float(diff.mean().item()) if diff.numel() else 0.0,
        "cosine": float(cos),
        "allclose_1e-3": bool(torch.allclose(a, b, atol=1e-3, rtol=1e-3)),
        "allclose_1e-2": bool(torch.allclose(a, b, atol=1e-2, rtol=1e-2)),
    }


def mrope_manual(mm_token_type_ids, image_grid_thw, attention_mask=None, spatial_merge_size=2):
    """Independent implementation of the design's M-RoPE prefill rule."""
    dtype = torch.long
    B, S = mm_token_type_ids.shape
    pos = torch.zeros((3, B, S), dtype=dtype)
    deltas = []
    for b in range(B):
        types = mm_token_type_ids[b].tolist()
        ids_mask = attention_mask[b].bool() if attention_mask is not None else torch.ones(S, dtype=torch.bool)
        valid_types = [t for t, keep in zip(types, ids_mask.tolist()) if keep]
        # Build groups while retaining positions of valid tokens.
        groups = []
        i = 0
        while i < len(valid_types):
            t = valid_types[i]
            j = i
            while j < len(valid_types) and valid_types[j] == t:
                j += 1
            groups.append((t, i, j))
            i = j
        current_pos = 0
        llm_pos = []
        image_idx = 0
        for t, start, end in groups:
            n = end - start
            if t == 0:
                ar = torch.arange(n, dtype=dtype)
                llm_pos.append(ar.view(1, -1).expand(3, -1) + current_pos)
                current_pos += n
            elif t == 1:
                grid = image_grid_thw[image_idx]
                t_grid, h_grid, w_grid = int(grid[0]), int(grid[1]), int(grid[2])
                image_idx += 1
                lt = t_grid
                lh = h_grid // spatial_merge_size
                lw = w_grid // spatial_merge_size
                # Vision positions over the *merged* grid: shape [3, lt*lh*lw].
                # Image sequence length is lt*lh*lw (e.g. grid (1,14,22) -> 77 tokens);
                # temporal is outer, height middle, width inner, matching HF
                # Qwen3VLModel.get_vision_position_ids (repeat_interleave/repeat order).
                t_coords = torch.arange(lt, dtype=dtype) + current_pos
                h_coords = torch.arange(lh, dtype=dtype) + current_pos
                w_coords = torch.arange(lw, dtype=dtype) + current_pos
                # Mirrors Qwen3VisionModel.get_vision_position_ids exactly:
                # meshgrid over the merged grid with indexing="ij", shape [3, lt*lh*lw].
                tt, hh, ww = torch.meshgrid(t_coords, h_coords, w_coords, indexing="ij")
                llm_pos.append(torch.stack([tt, hh, ww], dim=0).reshape(3, -1))
                current_pos += max(h_grid, w_grid) // spatial_merge_size
            else:
                raise ValueError(f"unsupported modality type {t}")
        llm_positions = torch.cat(llm_pos, dim=1)
        if attention_mask is not None:
            pos[:, b, ids_mask] = llm_positions
        else:
            pos[:, b] = llm_positions
        deltas.append(llm_positions.max() + 1 - int(ids_mask.sum().item()))
    return pos, torch.tensor(deltas, dtype=dtype).unsqueeze(1)


def main() -> int:
    source = Path(os.environ.get("RAVEN_VLM_SOURCE_DIR", str(DEFAULT_SOURCE)))
    out_dir = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(REPO.parent / "_vlm_m0" / "output")))
    fixture_dir = Path(os.environ.get("RAVEN_VLM_M0_FIXTURES", str(REPO / "tools" / "vlm_m0" / "fixtures")))
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(source))
    tokenizer = processor.tokenizer
    print("processor loaded", type(processor).__name__, f"{time.time()-t0:.1f}s", flush=True)

    # Deterministic synthetic image; 256x256 meets processor min_pixels=65536.
    img = Image.new("RGB", (320, 192), (32, 96, 160))
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            px[x, y] = ((x * 255) // max(1, img.width - 1), (y * 255) // max(1, img.height - 1), 96)
    # Mirrors official wevisone_vl.engine._messages/_inputs plus the teacher-forced
    # assistant answer containing <box>...</box><OBJ> for the segmentation capture.
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": OFFICIAL_DETECTION_PROMPT}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<box><0><0><500><500><OBJ></box>"}]},
    ]
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    inputs = processor(
        text=[prompt_text],
        images=[img],
        padding=True,
        return_tensors="pt",
    )
    print("prompt sha256", hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(), flush=True)
    print("inputs keys", list(inputs.keys()), flush=True)
    input_ids = inputs["input_ids"]
    seg_id = int(tokenizer.convert_tokens_to_ids("<OBJ>"))
    obj_positions = (input_ids[0] == seg_id).nonzero(as_tuple=False).flatten().tolist()
    expanded = processor.tokenizer.decode(input_ids[0], skip_special_tokens=False)
    print("input shape", tuple(input_ids.shape), "obj_positions", obj_positions, "seg_id", seg_id, flush=True)
    print("mm_token_type_ids" in inputs, "pixel_values", tuple(inputs["pixel_values"].shape), "grid", inputs["image_grid_thw"].tolist(), flush=True)
    if not obj_positions:
        raise RuntimeError("chat template did not place <OBJ> token in input_ids")

    from transformers import Qwen3VLForConditionalGeneration

    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(source),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.to("cuda:0")
    model.eval()
    print("model loaded", f"{time.time()-t0:.1f}s", flush=True)
    model_dtype = next(model.parameters()).dtype
    print("model dtype", model_dtype, "device", next(model.parameters()).device, flush=True)

    captured: dict[str, torch.Tensor] = {}

    def make_post_hook(name):
        def hook(_m, _inp, out):
            captured[name] = _first_tensor(out).detach()
        return hook

    def make_pre_hook(name):
        def hook(_m, inp):
            captured[name] = inp[0].detach()
        return hook

    hooks = []
    lang = model.model.language_model
    vis = model.model.visual
    for idx in range(4):
        hooks.append(lang.layers[idx].register_forward_pre_hook(make_pre_hook(f"lang_layer_{idx}_input")))
        hooks.append(lang.layers[idx].register_forward_hook(make_post_hook(f"lang_layer_{idx}_output")))
    hooks.append(lang.layers[13].register_forward_hook(make_post_hook("lang_layer_13")))
    hooks.append(lang.layers[27].register_forward_hook(make_post_hook("lang_layer_27_pre_norm")))
    for idx in [5, 11, 17, 23]:
        hooks.append(vis.blocks[idx].register_forward_hook(make_post_hook(f"vit_block_{idx}")))
    for i, merger in enumerate(vis.deepstack_merger_list):
        hooks.append(merger.register_forward_pre_hook(make_pre_hook(f"deepstack_merger_{i}_input")))
    hooks.append(vis.merger.register_forward_pre_hook(make_pre_hook("final_merger_input")))

    try:
        dev_inputs = {k: (v.to("cuda:0") if torch.is_tensor(v) else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**dev_inputs, use_cache=False)
        print("forward done", flush=True)
        # Separate vision feature call to obtain official deepstack_features list.
        with torch.no_grad():
            vis_out = model.model.get_image_features(
                dev_inputs["pixel_values"], image_grid_thw=dev_inputs["image_grid_thw"]
            )
    finally:
        for h in hooks:
            h.remove()

    # Shapes/types of hook captures.
    hook_info = {}
    for name, t in captured.items():
        hook_info[name] = {
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "device": str(t.device),
            "nan": bool(torch.isnan(t).any().item()),
            "inf": bool(torch.isinf(t).any().item()),
        }

    # Verify pre-merge hook equality.
    premerge_equal = {}
    for idx, merger_key in [(5, "deepstack_merger_0_input"), (11, "deepstack_merger_1_input"), (17, "deepstack_merger_2_input")]:
        premerge_equal[f"vit_block_{idx}_vs_{merger_key}"] = bool(
            torch.equal(captured[f"vit_block_{idx}"], captured[merger_key])
        )
    premerge_equal["vit_block_23_vs_final_merger_input"] = bool(
        torch.equal(captured["vit_block_23"], captured["final_merger_input"])
    )

    # Official deepstack features list shapes and comparison.
    deepstack_features = vis_out.deepstack_features
    pooler = vis_out.pooler_output
    deepstack_info = {
        "num_deepstack": len(deepstack_features),
        "deepstack_shapes": [list(x.shape) for x in deepstack_features],
        "deepstack_dtypes": [str(x.dtype) for x in deepstack_features],
        "pooler_shape": list(pooler.shape) if torch.is_tensor(pooler) else [list(x.shape) for x in pooler],
        "pooler_dtype": str(pooler.dtype) if torch.is_tensor(pooler) else [str(x.dtype) for x in pooler],
    }
    deepstack_vs_hook_merger_output = {}
    # deepstack_features are after deepstack merger; compare to a direct merger call on blocks output.
    for i, idx in enumerate([5, 11, 17]):
        with torch.no_grad():
            direct = vis.deepstack_merger_list[i](captured[f"vit_block_{idx}"].to(next(vis.parameters()).device))
        deepstack_vs_hook_merger_output[str(i)] = _stats(
            deepstack_features[i].to("cpu"), direct.to("cpu")
        )
    with torch.no_grad():
        direct_final = vis.merger(captured["final_merger_input"].to(next(vis.parameters()).device))
        pooler_cat = torch.cat(list(pooler), dim=0) if not torch.is_tensor(pooler) else pooler
    final_merger_vs_pooler = _stats(pooler_cat.to("cpu"), direct_final.to("cpu"))

    # Visual token span: image placeholder tokens must form one contiguous span and
    # exactly match mm_token_type_ids == 1; deepstack features index these positions.
    image_token_id = int(model.config.image_token_id)
    tokenizer_image_id = int(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    visual_mask_full = dev_inputs["input_ids"][0] == image_token_id
    visual_positions = visual_mask_full.nonzero(as_tuple=False).flatten().tolist()
    mm_types_dev = dev_inputs["mm_token_type_ids"]
    mm_visual_positions = (mm_types_dev[0] == 1).nonzero(as_tuple=False).flatten().tolist()
    visual_span = {
        "image_token_id": image_token_id,
        "tokenizer_image_id": tokenizer_image_id,
        "ids_match": image_token_id == tokenizer_image_id,
        "count": len(visual_positions),
        "first": visual_positions[:3],
        "last": visual_positions[-3:],
        "contiguous": bool(
            len(visual_positions) > 0
            and visual_positions == list(range(visual_positions[0], visual_positions[-1] + 1))
        ),
        "equals_mm_token_type_1_positions": visual_positions == mm_visual_positions,
        "mm_token_type_ids_unique": sorted(set(int(x) for x in mm_types_dev.cpu().flatten().tolist())),
    }

    # DeepStack injection semantics: HF injects deepstack_visual_embeds[i] *after*
    # text decoder layer i (i=0,1,2), so the modified hidden state enters layer i+1.
    # Verify bitwise against captured layer inputs/outputs.
    ds_dev = [x.to("cuda:0", dtype=next(model.parameters()).dtype) for x in deepstack_features]
    embed = lang.embed_tokens(dev_inputs["input_ids"]).to(next(model.parameters()).dtype)
    deepstack_injection = {}
    with torch.no_grad():
        embeds_after_scatter = embed.clone()
        image_embeds = pooler_cat.to(embeds_after_scatter.device, embeds_after_scatter.dtype)
        embeds_after_scatter[0, visual_mask_full] = image_embeds
        deepstack_injection["layer0_input_equals_embedded_visual"] = bool(
            torch.equal(captured["lang_layer_0_input"], embeds_after_scatter)
        )
        deepstack_injection["layer0_input_vs_embedded_visual"] = _stats(
            captured["lang_layer_0_input"].cpu(), embeds_after_scatter.cpu()
        )
        for prev_idx in range(3):
            prev_out = captured[f"lang_layer_{prev_idx}_output"]
            expected = prev_out.clone()
            expected[0, visual_mask_full] = expected[0, visual_mask_full] + ds_dev[prev_idx]
            nxt_in = captured[f"lang_layer_{prev_idx + 1}_input"]
            deepstack_injection[f"layer{prev_idx + 1}_input_equals_layer{prev_idx}_output_plus_ds{prev_idx}"] = bool(
                torch.equal(nxt_in, expected)
            )
            deepstack_injection[f"layer{prev_idx + 1}_input_vs_no_ds{prev_idx}"] = _stats(
                nxt_in.cpu(), prev_out.cpu()
            )
            deepstack_injection[f"layer{prev_idx + 1}_input_vs_plus_ds{prev_idx}"] = _stats(
                nxt_in.cpu(), expected.cpu()
            )
    deepstack_injection["layer0_output_equals_layer1_input_without_ds0"] = bool(
        torch.equal(captured["lang_layer_0_output"], captured["lang_layer_1_input"])
    )

    last_pre = captured["lang_layer_27_pre_norm"]
    with torch.no_grad():
        normed = lang.norm(last_pre)
        lm_logits_full_bf16 = model.lm_head(normed)
        lm_logits_from_pre_bf16 = lm_logits_full_bf16[:, -1:, :]
        lm_logits_last_token_only_bf16 = model.lm_head(normed[:, -1:, :])
    official_logits_last_raw = out.logits[:, -1:, :]
    official_logits_last = official_logits_last_raw.float()
    # Full-sequence lm_head followed by last-token slice should reproduce HF bitwise.
    logits_stats = _stats(lm_logits_from_pre_bf16.float(), official_logits_last)
    logits_stats["exact_equal_bf16"] = bool(torch.equal(lm_logits_from_pre_bf16, official_logits_last_raw))
    logits_stats["official_logits_dtype"] = str(official_logits_last_raw.dtype)
    logits_stats["official_logits_shape"] = list(official_logits_last_raw.shape)
    logits_stats["pre_norm_lm_head_shape"] = list(lm_logits_from_pre_bf16.shape)
    # Slicing to last token BEFORE lm_head can pick a different bf16 GEMM kernel;
    # quantify that difference so M1 tolerances/subgraph boundary are explicit.
    last_token_only_stats = _stats(lm_logits_last_token_only_bf16.float(), official_logits_last)
    last_token_only_stats["exact_equal_bf16"] = bool(
        torch.equal(lm_logits_last_token_only_bf16, official_logits_last_raw)
    )
    logits_stats["last_token_only_before_lm_head"] = last_token_only_stats

    obj_hidden = last_pre[0, obj_positions, :]
    # Official wevisone_vl.feature_bridge.LastHiddenCapture attaches to lang.layers[-1]
    # and slices the hidden states at <OBJ>; this is exactly what was captured here.
    obj_info = {
        "positions": obj_positions,
        "count": len(obj_positions),
        "shape": list(obj_hidden.shape),
        "dtype": str(obj_hidden.dtype),
        "pre_norm": True,
        "capture_module": "language_model.layers[27] (forward hook, before final RMSNorm)",
        "first_token_norm": float(obj_hidden[0].float().norm().item()),
        "hidden_sha256_bf16": hashlib.sha256(obj_hidden.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
    }

    # M-RoPE position ids from HF vs independent design implementation.
    input_ids_cpu = input_ids.to("cpu")
    mm_types_cpu = inputs["mm_token_type_ids"].to("cpu")
    grid_cpu = inputs["image_grid_thw"].to("cpu")
    attn_cpu = inputs["attention_mask"].to("cpu")
    with torch.no_grad():
        hf_pos, hf_delta = model.model.get_rope_index(
            input_ids_cpu, mm_types_cpu, image_grid_thw=grid_cpu, attention_mask=attn_cpu
        )
    manual_pos, manual_delta = mrope_manual(mm_types_cpu, grid_cpu, attention_mask=attn_cpu)
    mrope_check = {
        "hf_shape": list(hf_pos.shape),
        "delta_shape": list(hf_delta.shape),
        "delta": hf_delta.tolist(),
        "equal_positions": bool(torch.equal(hf_pos.cpu(), manual_pos.cpu())),
        "equal_delta": bool(torch.equal(hf_delta.cpu(), manual_delta.cpu())),
        "max_diff": int((hf_pos.cpu() - manual_pos.cpu()).abs().max().item()),
    }

    # Synthetic M-RoPE cases: 1:1, wide, high, multiple image segments, text-only;
    # compare manual implementation against HF get_rope_index.
    cases = []
    for name, grid, pre_text, mid_text, post_text in [
        ("square", (1, 16, 16), 5, 0, 3),
        ("wide", (1, 8, 32), 4, 2, 4),
        ("high", (1, 32, 8), 3, 0, 2),
        ("extreme_wide", (1, 4, 64), 3, 0, 2),
        ("extreme_high", (1, 64, 4), 3, 0, 2),
        ("two_images", (1, 8, 16), 2, 1, 2),
    ]:
        merged = (grid[1] // 2) * (grid[2] // 2)
        if name == "two_images":
            grid2 = (1, 12, 20)
            merged2 = (grid2[1] // 2) * (grid2[2] // 2)
            types = [0] * pre_text + [1] * merged + [0] * mid_text + [1] * merged2 + [0] * post_text
            g = torch.tensor([grid, grid2], dtype=torch.long)
        else:
            types = [0] * pre_text + [1] * merged + [0] * post_text
            g = torch.tensor([grid], dtype=torch.long)
        ids = torch.arange(len(types), dtype=torch.long).unsqueeze(0)
        mm = torch.tensor(types, dtype=torch.int32).unsqueeze(0)
        hf_p, hf_d = model.model.get_rope_index(ids, mm, image_grid_thw=g)
        man_p, man_d = mrope_manual(mm, g)
        case_info = {
            "name": name,
            "grid_thw": g.tolist(),
            "seq_len": len(types),
            "hf_delta": hf_d.tolist(),
            "equal_positions": bool(torch.equal(hf_p, man_p)),
            "equal_delta": bool(torch.equal(hf_d, man_d)),
            "max_diff": int((hf_p - man_p).abs().max().item()),
        }
        if name in {"wide", "high", "extreme_wide", "extreme_high"}:
            # Text position immediately after the single image: proves the current_pos
            # advance uses max(H,W)//merge, not H*W//merge^2.
            post_start = pre_text + merged
            case_info["post_image_text_positions"] = hf_p[:, 0, post_start:post_start + 2].tolist()
            case_info["expected_post_image_start"] = int(pre_text + max(grid[1], grid[2]) // 2)
        cases.append(case_info)
    # text-only: get_rope_index requires image_grid_thw? pass mm type all 0 and grid none; HF returns 3-channel positions.
    ids = torch.arange(7, dtype=torch.long).unsqueeze(0)
    mm = torch.zeros((1, 7), dtype=torch.int32)
    hf_p, hf_d = model.model.get_rope_index(ids, mm)
    man_p, man_d = mrope_manual(mm, None)
    cases.append(
        {
            "name": "text_only",
            "grid_thw": None,
            "seq_len": 7,
            "hf_delta": hf_d.tolist(),
            "equal_positions": bool(torch.equal(hf_p, man_p)),
            "equal_delta": bool(torch.equal(hf_d, man_d)),
            "max_diff": int((hf_p - man_p).abs().max().item()),
        }
    )

    # Decode formula check: append consecutive text tokens to full prefill sequence and compare
    # HF get_rope_index positions at appended positions with prefill_delta + absolute index.
    decode_steps = 16
    with torch.no_grad():
        full_ids = torch.cat([input_ids_cpu, torch.tensor([[tokenizer.convert_tokens_to_ids("A")] * decode_steps], dtype=torch.long)], dim=1)
        full_mm = torch.cat([mm_types_cpu, torch.zeros((1, decode_steps), dtype=torch.int32)], dim=1)
        full_pos, full_delta = model.model.get_rope_index(full_ids, full_mm, image_grid_thw=grid_cpu, attention_mask=torch.ones_like(full_ids))
    prefill_len = input_ids_cpu.shape[1]
    delta_val = hf_delta[0, 0].item()
    decode_expected = torch.tensor(
        [[prefill_len + i + delta_val for i in range(decode_steps)] for _ in range(3)], dtype=torch.long
    )
    decode_match = bool(torch.equal(full_pos[:, 0, prefill_len:], decode_expected))
    mrope_check[f"decode_steps_{decode_steps}_match_get_rope_index"] = decode_match
    mrope_check["decode_delta"] = delta_val
    mrope_check["decode_expected_shape"] = list(decode_expected.shape)
    mrope_check["synthetic_cases"] = cases
    mrope_check["rule"] = "mrope_interleaved + mrope_section; text increments current_pos, image advances max(H,W)//spatial_merge_size; decode pos = past_len + delta on all 3 channels"

    # Record the exact loaded configuration fields needed to audit M-RoPE/DeepStack.
    tc = model.config.text_config
    vc = model.config.vision_config
    config_evidence = {
        "architectures": list(model.config.architectures or []),
        "model_type": model.config.model_type,
        "text_hidden_size": tc.hidden_size,
        "text_num_hidden_layers": tc.num_hidden_layers,
        "text_num_attention_heads": tc.num_attention_heads,
        "text_num_key_value_heads": tc.num_key_value_heads,
        "text_head_dim": tc.head_dim,
        "text_vocab_size": tc.vocab_size,
        "text_rms_norm_eps": tc.rms_norm_eps,
        "tie_word_embeddings": tc.tie_word_embeddings,
        "max_position_embeddings": tc.max_position_embeddings,
        "rope_parameters": tc.rope_parameters,
        "vision_depth": vc.depth,
        "vision_hidden_size": vc.hidden_size,
        "vision_out_hidden_size": getattr(vc, "out_hidden_size", None),
        "vision_patch_size": vc.patch_size,
        "vision_temporal_patch_size": vc.temporal_patch_size,
        "vision_spatial_merge_size": vc.spatial_merge_size,
        "vision_deepstack_visual_indexes": list(vc.deepstack_visual_indexes),
        "image_token_id": model.config.image_token_id,
        "vision_start_token_id": model.config.vision_start_token_id,
        "eos_token_id": model.config.eos_token_id,
    }
    env_evidence = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_cudnn_version": torch.backends.cudnn.version(),
        "transformers_version": transformers.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0),
        "cuda_device_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_device_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
    }

    evidence = {
        "source_dir": str(source),
        "env": env_evidence,
        "processor_class": type(processor).__name__,
        "processor_keys": list(inputs.keys()),
        "chat_template_text_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "chat_template_text": prompt_text,
        "input_ids_shape": list(input_ids.shape),
        "input_grid_thw": inputs["image_grid_thw"].tolist(),
        "n_image_tokens_actual": visual_span["count"],
        "pixel_values_shape": list(inputs["pixel_values"].shape),
        "model_dtype": str(model_dtype),
        "model_device": str(next(model.parameters()).device),
        "config": config_evidence,
        "visual_token_span": visual_span,
        "hook_tensors": hook_info,
        "premerge_hook_equality": premerge_equal,
        "deepstack_features": deepstack_info,
        "deepstack_feature_vs_direct_merger": deepstack_vs_hook_merger_output,
        "final_merger_vs_pooler": final_merger_vs_pooler,
        "deepstack_injection": deepstack_injection,
        "layer27_pre_norm_vs_official_logits": logits_stats,
        "obj_hidden": obj_info,
        "mrope": mrope_check,
        "torch_cuda_memory_peak_bytes": int(torch.cuda.max_memory_allocated()),
    }
    out = out_dir / "official_hooks.json"
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)
    print(json.dumps(evidence, ensure_ascii=False, indent=2)[:6000], flush=True)

    # Save small reusable golden fixture for M2 M-RoPE parity (not model tensors).
    mrope_fixture = {
        "description": f"Generated by tools/vlm_m0/02_official_hooks.py against transformers {transformers.__version__} official WeVisOne-VL-2B config",
        "spatial_merge_size": 2,
        "hf_case": {
            "input_types": mm_types_cpu[0].tolist(),
            "image_grid_thw": grid_cpu.tolist(),
            "attention_mask": attn_cpu[0].tolist(),
            "position_ids": hf_pos.tolist(),
            "delta": hf_delta.tolist(),
        },
        "decode_check": {
            "prefill_len": prefill_len,
            "delta": delta_val,
            "appended_positions": full_pos[:, 0, prefill_len:].tolist(),
            "match": decode_match,
        },
        "synthetic_cases": cases,
    }
    (fixture_dir / "mrope_golden.json").write_text(
        json.dumps(mrope_fixture, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote mrope_golden.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
