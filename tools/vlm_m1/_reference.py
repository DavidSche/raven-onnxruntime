"""FP32 Hugging Face reference loader and numerical helpers for VLM M1.

The reference model is built on the meta device, materialized on the selected
device, and populated strictly from the official BF16 safetensors (every value
is widened to FP32 by an exact bit shift, never via a BF16 forward pass).
Non-persistent RoPE buffers are rebuilt with the exact HF formulas.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    DEEPSTACK_INJECT_LAYERS,
    IMAGE_TOKEN_ID,
    SOURCE_DIR,
    T_HEAD_DIM,
    T_LAYERS,
    T_KV_HEADS,
    V_DEPTH,
    V_DEEPSTACK_LAYERS,
    V_HEAD_DIM,
    V_HIDDEN,
)


def _log(msg: str) -> None:
    print(f"[reference] {msg}", flush=True)


def default_reference_device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_reference_model(device: str | None = None, *, verbose: bool = True):
    """Load the official model as FP32 (weights widened from BF16 safetensors)."""
    import torch
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

    from _common import SafeTensorsReader

    if device is None:
        device = default_reference_device()
    if verbose:
        _log(f"loading FP32 reference on {device}")
    t0 = time.time()

    # Numerical fidelity: disable TF32 for FP32 reference matmuls.
    # PyTorch 2.11 uses the new fp32_precision switch; setting only allow_tf32
    # leaves cuda.matmul on TF32 in some builds (observed max_abs ~1e-3).
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except Exception:
        pass
    try:
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    except Exception:
        pass
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    cfg = AutoConfig.from_pretrained(str(SOURCE_DIR))
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration._from_config(cfg, dtype=torch.float32)
    model.to_empty(device=device)
    model.eval()

    # Ensure eager attention everywhere (avoids SDPA/flash kernel divergence).
    for c in (
        model.config,
        model.config.text_config,
        model.config.vision_config,
        model.model.visual.config,
        model.model.language_model.config,
    ):
        try:
            c._attn_implementation = "eager"
        except Exception:
            pass

    sf = SOURCE_DIR / "model.safetensors"
    st = SafeTensorsReader(sf)
    try:
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        # All persisted parameters must come from safetensors.
        src_keys = set(st.keys())
        model_param_keys = set(params.keys())
        missing_in_source = sorted(p for p in model_param_keys if p not in src_keys)
        if missing_in_source:
            raise RuntimeError(f"parameters missing from safetensors: {missing_in_source[:5]}")
        extra_source = sorted(k for k in src_keys if k not in model_param_keys)
        if extra_source:
            raise RuntimeError(f"safetensors tensors not mapped to params: {extra_source[:5]}")

        with torch.no_grad():
            for name, p in params.items():
                dtype, shape, _ = st.info(name)
                if dtype not in ("BF16", "F32"):
                    raise ValueError(f"unexpected dtype {dtype} for {name}")
                if tuple(p.shape) != tuple(shape):
                    raise ValueError(f"shape mismatch for {name}: model {tuple(p.shape)} vs source {shape}")
                numel = int(np.prod(shape)) if shape else 1
                if numel > (1 << 20) and len(shape) >= 1:
                    flat = p.view(-1)
                    rows = shape[0]
                    cols = numel // rows if rows else numel
                    block_rows = max(1, min(rows, (4 * 1024 * 1024) // max(cols, 1)))
                    pos = 0
                    for r0, blk in st.iter_f32_blocks(name, block_rows=block_rows):
                        arr = torch.from_numpy(blk.reshape(-1))
                        n = arr.numel()
                        flat[pos : pos + n].copy_(arr.to(device=p.device, dtype=p.dtype))
                        pos += n
                    if pos != numel:
                        raise RuntimeError(f"partial load for {name}: {pos}/{numel}")
                else:
                    arr = st.read_f32(name)
                    p.copy_(torch.from_numpy(arr.reshape(tuple(shape))).to(device=p.device, dtype=p.dtype))
    finally:
        st.close()

    # Rebuild non-persistent RoPE buffers (meta construction leaves them unset).
    with torch.no_grad():
        vis_rot = model.model.visual.rotary_pos_emb
        vis_inv = 1.0 / (
            vis_rot.theta ** (torch.arange(0, vis_rot.dim, 2, dtype=torch.float32, device=device) / vis_rot.dim)
        )
        vis_rot.inv_freq.copy_(vis_inv)

        text_rot = model.model.language_model.rotary_emb
        inv_freq, attention_factor = Qwen3VLTextRotaryEmbedding.compute_default_rope_parameters(
            model.config.text_config, device=device
        )
        text_rot.inv_freq.copy_(inv_freq)
        text_rot.original_inv_freq.copy_(inv_freq)
        if float(attention_factor) != 1.0:
            raise RuntimeError(f"unexpected text rope attention scaling {attention_factor}")

    if verbose:
        _log(f"FP32 reference ready in {time.time() - t0:.1f}s (device={device})")
    return model, torch.device(device)


# ---------------------------------------------------------------------------
# Reference forward helpers
# ---------------------------------------------------------------------------
def vision_reference(model, pixel_values: np.ndarray, image_grid_thw: np.ndarray,
                     *, device=None, capture_blocks: bool = True,
                     capture_pos_rot: bool = True) -> dict[str, np.ndarray]:
    """Run the HF vision tower in FP32 and capture intermediate tensors."""
    import torch
    from transformers.vision_utils import get_vision_position_ids

    if device is None:
        device = default_reference_device()
    device = torch.device(device)
    visual = model.model.visual
    pv = torch.from_numpy(np.asarray(pixel_values, dtype=np.float32)).to(device=device, dtype=torch.float32)
    grid = torch.from_numpy(np.asarray(image_grid_thw, dtype=np.int64)).to(device=device, dtype=torch.long)

    captured_blocks: dict[int, np.ndarray] = {}
    handles = []
    if capture_blocks:
        for i, blk in enumerate(visual.blocks):
            def hook(module, inputs, output, idx=i):
                captured_blocks[idx] = output.detach().float().cpu().numpy().copy()
            handles.append(blk.register_forward_hook(hook))

    out = {}
    try:
        with torch.inference_mode():
            if capture_pos_rot:
                bilinear_indices, bilinear_weights = _vision_bilinear_indices_weights(visual, grid)
                pos_embeds = (visual.pos_embed(bilinear_indices) * bilinear_weights[:, :, None]).sum(0)
                position_ids = get_vision_position_ids(grid, visual.spatial_merge_size)
                rotary = visual.rotary_pos_emb(position_ids).reshape(position_ids.shape[0], -1)
                emb = torch.cat((rotary, rotary), dim=-1)
                out["debug_pos_embeds"] = pos_embeds.detach().float().cpu().numpy().copy()
                out["debug_rotary_cos"] = emb.cos().detach().float().cpu().numpy().copy()
                out["debug_rotary_sin"] = emb.sin().detach().float().cpu().numpy().copy()
            vision_out = visual(pv, grid_thw=grid, return_dict=True)
            out["image_features"] = vision_out.pooler_output.detach().float().cpu().numpy().copy()
            for k in range(3):
                out[f"deepstack_features_{k}"] = (
                    vision_out.deepstack_features[k].detach().float().cpu().numpy().copy()
                )
    finally:
        for h in handles:
            h.remove()
    if capture_blocks:
        for i in range(V_DEPTH):
            out[f"block_{i:02d}"] = captured_blocks[i]
    return out


def _vision_bilinear_indices_weights(visual, grid):
    """Recompute HF bilinear indices/weights via the same helper used by visual."""
    import torch
    from transformers.vision_utils import get_vision_bilinear_indices_and_weights

    kwargs = {}
    # get_vision_bilinear_indices_and_weights reads device from kwargs if given.
    return get_vision_bilinear_indices_and_weights(
        grid,
        num_grid_per_side=visual.num_grid_per_side,
        spatial_merge_size=visual.config.spatial_merge_size,
        **kwargs,
    )


def embed_reference(model, input_ids: np.ndarray, image_features: np.ndarray,
                    *, device=None) -> np.ndarray:
    """HF token embedding + masked_scatter(image_features) in FP32."""
    import torch

    if device is None:
        device = default_reference_device()
    device = torch.device(device)
    ids = torch.from_numpy(np.asarray(input_ids, dtype=np.int64)).to(device=device, dtype=torch.long)
    feats = torch.from_numpy(np.asarray(image_features, dtype=np.float32)).to(device=device, dtype=torch.float32)
    emb_layer = model.model.get_input_embeddings()
    with torch.inference_mode():
        base = emb_layer(ids)
        if feats.shape[0] == 0:
            out = base
        else:
            mask = ids == IMAGE_TOKEN_ID
            out = base.masked_scatter(mask.unsqueeze(-1), feats)
    return out.detach().float().cpu().numpy().copy()


def decoder_reference(
    model,
    inputs_embeds: np.ndarray,
    attention_mask: np.ndarray,
    position_ids: np.ndarray,
    deepstack_dense: list[np.ndarray] | None = None,
    *,
    visual_pos_masks: np.ndarray | None = None,
    past_key_values=None,
    device=None,
    capture_debug: bool = True,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run the HF text decoder in FP32 (prefill or decode step).

    ``position_ids`` is [3,B,S] (M-RoPE t/h/w channels; the text channel is not
    required by rotary embeddings when only 3 channels are passed).
    ``deepstack_dense`` is a list of three [B,S,2048] dense tensors matching the
    ONNX contract; sparse visual_pos_masks + values are extracted from it for HF.
    Returns last-token logits (full-sequence final norm + lm_head, then sliced),
    hidden_pre_final_norm, debug layer outputs, and present KV (optional).
    """
    import torch

    if device is None:
        device = default_reference_device()
    device = torch.device(device)
    lm = model.model.language_model
    emb = torch.from_numpy(np.asarray(inputs_embeds, dtype=np.float32)).to(device=device, dtype=torch.float32)
    attn = torch.from_numpy(np.asarray(attention_mask, dtype=np.int64)).to(device=device, dtype=torch.long)
    pos = torch.from_numpy(np.asarray(position_ids, dtype=np.int64)).to(device=device, dtype=torch.long)

    dstack_sparse = None
    vmask = None
    if deepstack_dense is not None:
        B, S, H = emb.shape
        if visual_pos_masks is None:
            raise ValueError("visual_pos_masks required when deepstack_dense is provided")
        vmask_np = np.asarray(visual_pos_masks, dtype=bool).reshape(B, S)
        vmask = torch.from_numpy(vmask_np).to(device=device)
        dstack_sparse = []
        for k in range(3):
            dense = torch.from_numpy(np.asarray(deepstack_dense[k], dtype=np.float32)).to(device=device)
            vals = dense.reshape(B, S, H)[vmask]
            dstack_sparse.append(vals)

    captured_pre: dict[int, np.ndarray] = {}
    captured_post: dict[int, np.ndarray] = {}
    captured_pre_input: dict[int, np.ndarray] = {}
    handles = []
    if capture_debug:
        for i in (0, 1, 2):
            layer = lm.layers[i]

            def pre_hook(module, args, kwargs=None, idx=i):
                captured_pre_input[idx] = args[0].detach().float().cpu().numpy().copy()
                return None

            def post_hook(module, inputs, output, idx=i):
                captured_post[idx] = output.detach().float().cpu().numpy().copy()
                return None

            handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=False))
            handles.append(layer.register_forward_hook(post_hook))
    last_layer_out: dict[str, np.ndarray] = {}
    if capture_debug:
        def last_hook(module, inputs, output):
            last_layer_out["layer27_out"] = output.detach().float().cpu().numpy().copy()
        handles.append(lm.layers[T_LAYERS - 1].register_forward_hook(last_hook))

    out: dict[str, Any] = {}
    try:
        with torch.inference_mode():
            res = lm(
                inputs_embeds=emb,
                attention_mask=attn,
                position_ids=pos,
                past_key_values=past_key_values,
                use_cache=use_cache,
                visual_pos_masks=vmask,
                deepstack_visual_embeds=dstack_sparse,
                return_dict=True,
            )
        hidden_norm = res.last_hidden_state
        with torch.inference_mode():
            logits_full = model.lm_head(hidden_norm)
        out["logits_last"] = logits_full[:, -1, :].detach().float().cpu().numpy().copy()
        out["hidden_norm"] = hidden_norm.detach().float().cpu().numpy().copy()
        # pre-final-norm last position is layer 27 output (deepstack only 0..2)
        if capture_debug:
            out["hidden_last_pre_norm"] = last_layer_out["layer27_out"][:, -1:, :].copy()
            out["layer27_out"] = last_layer_out["layer27_out"]
            for i in (0, 1, 2):
                out[f"layer{i}_pre"] = captured_pre_input[i]
                out[f"layer{i}_post"] = captured_post[i]
        else:
            # Capture layer27 output cheaply if not otherwise captured.
            out["hidden_last_pre_norm"] = None
        out["past_key_values"] = res.past_key_values
    finally:
        for h in handles:
            h.remove()
    return out


def kv_from_cache(cache) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract per-layer K/V numpy arrays from a transformers DynamicCache."""
    keys: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    # transformers 5.x: cache.layers[i].keys/values, or key_cache/value_cache
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            k = layer.keys if hasattr(layer, "keys") else layer.key_cache
            v = layer.values if hasattr(layer, "values") else layer.value_cache
            keys.append(k.detach().float().cpu().numpy().copy())
            vals.append(v.detach().float().cpu().numpy().copy())
        return keys, vals
    for i in range(T_LAYERS):
        k = cache.key_cache[i] if hasattr(cache, "key_cache") else cache[i][0]
        v = cache.value_cache[i] if hasattr(cache, "value_cache") else cache[i][1]
        keys.append(k.detach().float().cpu().numpy().copy())
        vals.append(v.detach().float().cpu().numpy().copy())
    return keys, vals


def metrics(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    """Numerical error metrics between two float32 arrays (same shape)."""
    ref = np.asarray(ref, dtype=np.float32)
    got = np.asarray(got, dtype=np.float32)
    if ref.shape != got.shape:
        raise ValueError(f"shape mismatch: ref {ref.shape} vs got {got.shape}")
    if ref.size == 0:
        return {
            "shape": list(ref.shape),
            "dtype_ref": "float32",
            "dtype_got": "float32",
            "max_abs": 0.0,
            "mean_abs": 0.0,
            "cosine": 1.0,
            "nan_inf": False,
            "ref_nan_inf": False,
            "got_nan_inf": False,
        }
    diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    nan_inf = bool((~np.isfinite(got)).any())
    ref_nan_inf = bool((~np.isfinite(ref)).any())
    a = ref.astype(np.float64).reshape(-1)
    b = got.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        cosine = 1.0 if float(np.linalg.norm(a - b)) == 0.0 else 0.0
    else:
        cosine = float(np.dot(a, b) / denom)
    return {
        "shape": list(ref.shape),
        "dtype_ref": "float32",
        "dtype_got": "float32",
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "cosine": float(cosine),
        "nan_inf": nan_inf,
        "ref_nan_inf": ref_nan_inf,
    }


def compare_with_thresholds(
    ref: np.ndarray,
    got: np.ndarray,
    *,
    atol: float,
    rtol: float,
    mean_atol: float,
    mean_rtol: float,
    cosine_min: float,
    exact: bool = False,
    scale_rtol: float = 0.0,
) -> dict[str, Any]:
    """Compare float32 arrays with the M1 v3 magnitude+scale-aware tolerance.

    Gate:
      finite(ref/got), shape/dtype equal, cosine >= cosine_min,
      max_i |gap_i| / (atol + rtol*|ref_i| + scale_rtol*max|ref|) <= 1,
      mean_abs <= mean_atol + mean_rtol * mean(|ref|),
      and (if exact) max_abs == 0.
    Raw max_abs/mean_abs/cosine are always returned for audit.
    """
    m = metrics(ref, got)
    m["atol"] = float(atol)
    m["rtol"] = float(rtol)
    m["scale_rtol"] = float(scale_rtol)
    m["mean_atol"] = float(mean_atol)
    m["mean_rtol"] = float(mean_rtol)
    m["cosine_min"] = float(cosine_min)
    m["exact_required"] = bool(exact)
    ref_a = np.asarray(ref, dtype=np.float32)
    got_a = np.asarray(got, dtype=np.float32)
    if ref_a.shape != got_a.shape:
        m.update({
            "max_excess_ratio": None,
            "mean_limit": None,
            "ref_absmax": None,
            "checks": {
                "shape": False,
                "finite": False,
                "cosine": False,
                "max_excess_ratio": False,
                "mean_abs": False,
                "exact": False,
            },
            "pass": False,
        })
        return m
    if ref_a.size == 0:
        m.update({
            "max_excess_ratio": 0.0,
            "mean_limit": 0.0,
            "ref_absmax": 0.0,
            "checks": {
                "shape": True,
                "finite": True,
                "cosine": True,
                "max_excess_ratio": True,
                "mean_abs": True,
                "exact": True,
            },
            "pass": True,
        })
        return m
    r = ref_a.astype(np.float64)
    g = got_a.astype(np.float64)
    diff = np.abs(r - g)
    ref_absmax = float(np.max(np.abs(r)))
    m["ref_absmax"] = ref_absmax
    tol = float(atol) + float(rtol) * np.abs(r) + float(scale_rtol) * ref_absmax
    if exact and m["max_abs"] == 0.0:
        max_ratio = 0.0
    elif np.any(tol == 0.0):
        bad = bool(np.any(diff[tol == 0.0] > 0.0))
        safe_tol = np.where(tol == 0.0, 1.0, tol)
        max_ratio = float(np.max(diff / safe_tol))
        if bad:
            max_ratio = float("inf")
    else:
        max_ratio = float(np.max(diff / tol))
    mean_limit = float(mean_atol) + float(mean_rtol) * float(np.mean(np.abs(r)))
    finite = not m["nan_inf"] and not m["ref_nan_inf"]
    checks = {
        "shape": True,
        "dtype_ref_f32": True,
        "finite": finite,
        "cosine": bool(
            m["cosine"] >= cosine_min
            or (exact and m["max_abs"] == 0.0)
        ),
        "max_excess_ratio": bool(max_ratio <= 1.0),
        "mean_abs": bool(m["mean_abs"] <= mean_limit),
        "exact": bool((not exact) or m["max_abs"] == 0.0),
    }
    m["max_excess_ratio"] = max_ratio
    m["mean_limit"] = mean_limit
    m["checks"] = checks
    m["pass"] = bool(all(checks.values()))
    m["pass_threshold_model"] = m["pass"]
    # backward-compatible alias used by older probes
    m["pass_v2"] = m["pass"]
    return m


def logits_topk_metrics(
    ref: np.ndarray,
    got: np.ndarray,
    *,
    near_tie_margin: float = 1e-3,
    boundary_rtol: float = 0.0,
    ks: tuple[int, ...] = (1, 5, 10, 20),
) -> dict[str, Any]:
    """Top-K, margin, entropy and near-tie diagnostics for last-token logits."""
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    if r.shape != g.shape:
        raise ValueError(f"logits shape mismatch: {r.shape} vs {g.shape}")
    order_r = np.argsort(-r, kind="stable")
    order_g = np.argsort(-g, kind="stable")
    top_r = set(int(x) for x in order_r[:20])
    top_g = set(int(x) for x in order_g[:20])
    out: dict[str, Any] = {
        "vocab_size": int(r.size),
        "top1_ref_token": int(order_r[0]),
        "top1_got_token": int(order_g[0]),
        "top1_match": bool(int(order_r[0]) == int(order_g[0])),
        "margin_ref": float(r[order_r[0]] - r[order_r[1]]),
        "margin_got": float(g[order_g[0]] - g[order_g[1]]),
        "near_tie_margin": float(near_tie_margin),
        "near_tie": bool(float(r[order_r[0]] - r[order_r[1]]) < near_tie_margin),
    }
    for k in ks:
        sr = [int(x) for x in order_r[:k]]
        sg = [int(x) for x in order_g[:k]]
        sr_set, sg_set = set(sr), set(sg)
        overlap = len(sr_set & sg_set) / float(k)
        out[f"top{k}_overlap"] = float(overlap)
        out[f"top{k}_exact_set"] = bool(sr_set == sg_set)
        out[f"top{k}_ref_in_got"] = bool(sr_set.issubset(sg_set))
        out[f"top{k}_ordered_match"] = int(sum(1 for a, b in zip(sr, sg) if a == b)) / float(k)
        boundary_r = float(r[order_r[k - 1]])
        boundary_g = float(g[order_g[k - 1]])
        boundary_tol = max(
            float(near_tie_margin),
            float(boundary_rtol) * max(abs(boundary_r), abs(boundary_g)),
        )
        diff = sr_set ^ sg_set
        out[f"top{k}_boundary_r"] = boundary_r
        out[f"top{k}_boundary_g"] = boundary_g
        out[f"top{k}_boundary_tol"] = boundary_tol
        out[f"top{k}_boundary_near_tie"] = bool(
            diff
            and all(
                abs(float(r[t]) - boundary_r) <= boundary_tol
                and abs(float(g[t]) - boundary_g) <= boundary_tol
                for t in diff
            )
        )
    # softmax entropy/max probability (stable)
    def _softmax_stats(x: np.ndarray) -> tuple[float, float]:
        z = x - np.max(x)
        e = np.exp(z)
        p = e / np.sum(e)
        maxp = float(np.max(p))
        entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-300))))
        return maxp, entropy

    pr, er = _softmax_stats(r)
    pg, eg = _softmax_stats(g)
    out["max_prob_ref"] = pr
    out["max_prob_got"] = pg
    out["entropy_ref"] = er
    out["entropy_got"] = eg
    return out
