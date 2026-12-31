#!/usr/bin/env python3
"""FP32 reference helpers for the Phase 34 Qwen3-VL-4B ONNX artifact.

This module intentionally never mutates ``tools/vlm_m1`` or the frozen 2B
artifact.  It imports the M1 numeric thresholds/compare helpers read-only and
runs the official Transformers modules (transformers 5.5) in FP32.  Because the
4B checkpoint is BF16 with 8.9 GB of sharded weights, the decoder is evaluated
one materialized layer at a time while preserving exact HF activation order,
causal mask construction, QK-Norm, interleaved M-RoPE, DeepStack injection, and
final RMSNorm + tied lm_head.  The resulting reference is numerically the same
FP32 forward pass as widening the whole checkpoint at once, without requiring
~34 GB of host RAM.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import spec  # noqa: E402

# Load the additive exporter helpers (ShardedSafeTensors, configure_m1_builders)
# without executing its CLI main.
_exp_spec = importlib.util.spec_from_file_location(
    "m34_export4b", SCRIPT_DIR / "01_export_onnx.py"
)
export4b = importlib.util.module_from_spec(_exp_spec)
assert _exp_spec.loader is not None
_exp_spec.loader.exec_module(export4b)

sys.path.insert(0, str(spec.M1_TOOLS))
import _common as C  # noqa: E402
import _reference as R  # noqa: E402  (read-only pure compare/topk helpers)

# M1 thresholds (m4-fp16-thresholds-v2) are architecture-independent gates used
# verbatim by the 4B validation report; the report records the exact version.
TH = C.thresholds_for("fp16")
NP_DTYPE = np.float16
EXPECTED_DTYPE = "float16"


def log(msg: str) -> None:
    print(f"[m34-ref] {msg}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def configure_torch_fp32() -> None:
    """Match M1 reference: disable TF32 and force eager attention."""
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
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def default_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_meta_model(source_dir: Path) -> tuple[Any, Any]:
    """Construct the 713-parameter meta model with eager attention configs."""
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    cfg = AutoConfig.from_pretrained(str(source_dir), local_files_only=True)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration._from_config(cfg, dtype=torch.float32)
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
    return model, cfg


def _load_module_params(module, prefix: str, st, device: torch.device) -> None:
    with torch.no_grad():
        for name, p in module.named_parameters():
            src = prefix + name
            dtype, shape, _ = st.info(src)
            if tuple(p.shape) != tuple(shape):
                raise RuntimeError(
                    f"shape mismatch for {src}: module {tuple(p.shape)} vs source {shape}"
                )
            if tuple(p.shape) == ():
                arr = st.read_f32(src)
                p.copy_(torch.from_numpy(arr).to(device=p.device, dtype=torch.float32))
            elif tuple(p.shape)[0] == 151936:
                # Large embedding/lm_head matrices: copy in row blocks.
                rows = tuple(p.shape)[0]
                cols = int(np.prod(tuple(p.shape)[1:]))
                flat = p.view(rows, cols)
                block_rows = max(1, min(rows, (8 * 1024 * 1024) // max(cols, 1)))
                pos = 0
                for r0, blk in st.iter_f32_blocks(src, block_rows=block_rows):
                    t = torch.from_numpy(blk).to(device=p.device, dtype=torch.float32)
                    flat[r0 : r0 + blk.shape[0]].copy_(t)
                    pos += int(blk.shape[0])
                if pos != rows:
                    raise RuntimeError(f"partial load for {src}: {pos}/{rows}")
            else:
                arr = st.read_f32(src)
                p.copy_(
                    torch.from_numpy(arr.reshape(tuple(p.shape))).to(
                        device=p.device, dtype=torch.float32
                    )
                )


def _release_meta(module) -> None:
    try:
        module.to_empty(device=torch.device("meta"))
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reorder_premerge(block: np.ndarray, grid_thw: np.ndarray) -> np.ndarray:
    """ViT [H*W,C] Qwen patch order -> NCHW [1,C,H,W] (M1 contract)."""
    thw = np.asarray(grid_thw).reshape(-1)
    h, w = int(thw[1]), int(thw[2])
    m = spec.V_MERGE
    tok = np.asarray(block).reshape(h // m, w // m, m, m, spec.V_HIDDEN)
    hwc = tok.transpose(0, 2, 1, 3, 4).reshape(h, w, spec.V_HIDDEN)
    return np.ascontiguousarray(hwc.transpose(2, 0, 1)[None])


class VisionReference4B:
    """HF FP32 vision tower with full debug block capture."""

    def __init__(self, model, st, device: torch.device):
        self.model = model
        self.st = st
        self.device = device
        self.visual = model.model.visual
        self._materialized = False

    def _materialize(self) -> None:
        self.visual.to_empty(device=self.device)
        _load_module_params(self.visual, "model.visual.", self.st, self.device)
        with torch.no_grad():
            rot = self.visual.rotary_pos_emb
            inv = 1.0 / (
                rot.theta
                ** (
                    torch.arange(0, rot.dim, 2, dtype=torch.float32, device=self.device)
                    / rot.dim
                )
            )
            rot.inv_freq.copy_(inv)
        self._materialized = True

    def run(
        self,
        pixel_values: np.ndarray,
        image_grid_thw: np.ndarray,
        *,
        capture_blocks: bool = True,
        capture_pos_rot: bool = True,
    ) -> dict[str, np.ndarray]:
        import torch

        if not self._materialized:
            self._materialize()
        visual = self.visual
        pv = torch.from_numpy(np.asarray(pixel_values, dtype=np.float32)).to(
            device=self.device, dtype=torch.float32
        )
        grid = torch.from_numpy(np.asarray(image_grid_thw, dtype=np.int64)).to(
            device=self.device, dtype=torch.long
        )
        captured_blocks: dict[int, np.ndarray] = {}
        handles = []
        if capture_blocks:
            for i, blk in enumerate(visual.blocks):

                def hook(module, inputs, output, idx=i):
                    captured_blocks[idx] = (
                        output.detach().float().cpu().numpy().copy()
                    )

                handles.append(blk.register_forward_hook(hook))
        out: dict[str, np.ndarray] = {}
        try:
            with torch.inference_mode():
                if capture_pos_rot:
                    # transformers 5.5 moved the old transformers.vision_utils
                    # helpers inline; calling these methods keeps the debug
                    # tensors bit-identical to the version's forward pass.
                    pos_embeds = visual.fast_pos_embed_interpolate(grid)
                    rotary = visual.rot_pos_emb(grid)
                    emb = torch.cat((rotary, rotary), dim=-1)
                    out["debug_pos_embeds"] = (
                        pos_embeds.detach().float().cpu().numpy().copy()
                    )
                    out["debug_rotary_cos"] = (
                        emb.cos().detach().float().cpu().numpy().copy()
                    )
                    out["debug_rotary_sin"] = (
                        emb.sin().detach().float().cpu().numpy().copy()
                    )
                vision_out = visual(pv, grid_thw=grid, return_dict=True)
                out["image_features"] = (
                    vision_out.pooler_output.detach().float().cpu().numpy().copy()
                )
                for k in range(3):
                    out[f"deepstack_features_{k}"] = (
                        vision_out.deepstack_features[k]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                        .copy()
                    )
        finally:
            for h in handles:
                h.remove()
        if capture_blocks:
            for i in range(spec.V_DEPTH):
                out[f"block_{i:02d}"] = captured_blocks[i]
            for k, layer_idx in enumerate((5, 11, 17, 23)):
                out[f"premerge_features_{k}"] = reorder_premerge(
                    captured_blocks[layer_idx], image_grid_thw
                )
        return out

    def close(self) -> None:
        if self._materialized:
            _release_meta(self.visual)
            self._materialized = False


def embed_reference(
    embed_weight: torch.Tensor,
    input_ids: np.ndarray,
    image_features: np.ndarray,
) -> np.ndarray:
    """HF embed_tokens + masked_scatter(image_features) in FP32."""
    device = embed_weight.device
    ids = torch.from_numpy(np.asarray(input_ids, dtype=np.int64)).to(
        device=device, dtype=torch.long
    )
    feats = torch.from_numpy(np.asarray(image_features, dtype=np.float32)).to(
        device=device, dtype=torch.float32
    )
    with torch.inference_mode():
        base = F.embedding(ids, embed_weight)
        if feats.shape[0] == 0:
            out = base
        else:
            mask = ids == spec.IMAGE_TOKEN_ID
            if int(mask.sum().item()) != int(feats.shape[0]):
                raise RuntimeError(
                    f"image token count {int(mask.sum())} != image_features rows {feats.shape[0]}"
                )
            out = base.masked_scatter(mask.unsqueeze(-1), feats)
    return out.detach().float().cpu().numpy().copy()


class DecoderReference4B:
    """Layerwise FP32 HF decoder preserving exact transform behavior."""

    def __init__(self, model, cfg, st, device: torch.device):
        self.model = model
        self.cfg = cfg
        self.st = st
        self.device = device
        self.lm = model.model.language_model
        self.text_cfg = cfg.text_config
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLTextRotaryEmbedding,
        )

        self.rotary = Qwen3VLTextRotaryEmbedding(self.text_cfg).to(device)
        self.rotary.to(dtype=torch.float32)
        # Non-persistent RoPE buffers are initialized by the regular
        # constructor; verify they are finite and present.
        if not hasattr(self.rotary, "inv_freq"):
            raise RuntimeError("text rotary missing inv_freq")
        self.norm_w = torch.from_numpy(
            st.read_f32("model.language_model.norm.weight")
        ).to(device=device, dtype=torch.float32)
        self.embed_weight = self._load_embed_weight()
        self._materialized_layer: int | None = None

    def _load_embed_weight(self) -> torch.Tensor:
        rows = spec.VOCAB_SIZE
        cols = spec.T_HIDDEN
        w = torch.empty((rows, cols), dtype=torch.float32, device=self.device)
        flat = w.view(rows, cols)
        block_rows = max(1, min(rows, (8 * 1024 * 1024) // cols))
        pos = 0
        for r0, blk in self.st.iter_f32_blocks(
            "model.language_model.embed_tokens.weight", block_rows=block_rows
        ):
            flat[r0 : r0 + blk.shape[0]].copy_(
                torch.from_numpy(blk).to(device=self.device, dtype=torch.float32)
            )
            pos += int(blk.shape[0])
        if pos != rows:
            raise RuntimeError(f"embedding partial load {pos}/{rows}")
        return w

    def _materialize_layer(self, i: int):
        layer = self.lm.layers[i]
        if self._materialized_layer is not None and self._materialized_layer != i:
            prev = self.lm.layers[self._materialized_layer]
            _release_meta(prev)
        self._materialized_layer = None
        layer.to_empty(device=self.device)
        # to_empty preserves dtype float32 from meta construction.
        _load_module_params(layer, f"model.language_model.layers.{i}.", self.st, self.device)
        self._materialized_layer = i
        return layer

    def _release_current(self) -> None:
        if self._materialized_layer is not None:
            _release_meta(self.lm.layers[self._materialized_layer])
            self._materialized_layer = None

    def new_cache(self):
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=self.text_cfg)

    def run(
        self,
        inputs_embeds: np.ndarray,
        attention_mask: np.ndarray,
        position_ids: np.ndarray,
        deepstack_dense: list[np.ndarray] | None,
        *,
        visual_pos_masks: np.ndarray | None = None,
        cache=None,
        capture_debug: bool = True,
    ) -> dict[str, Any]:
        """Run one prefill/decode step, matching Qwen3VLTextModel.forward.

        attention_mask is the logical-length mask [B, total_len]; position_ids
        is [3,B,S].  cache is a DynamicCache reused across calls so decode KV
        grows exactly as in HF generation.
        """
        from transformers.models.qwen3_vl.modeling_qwen3_vl import create_causal_mask

        device = self.device
        emb = torch.from_numpy(np.asarray(inputs_embeds, dtype=np.float32)).to(
            device=device, dtype=torch.float32
        )
        attn = torch.from_numpy(np.asarray(attention_mask, dtype=np.int64)).to(
            device=device, dtype=torch.long
        )
        pos = torch.from_numpy(np.asarray(position_ids, dtype=np.int64)).to(
            device=device, dtype=torch.long
        )
        B, S, H = emb.shape
        if S != int(pos.shape[2]):
            raise RuntimeError(f"position_ids S {tuple(pos.shape)} != embeds S {S}")
        if cache is None:
            cache = self.new_cache()
        dstack_sparse = None
        vmask = None
        if deepstack_dense is not None:
            if visual_pos_masks is None:
                raise RuntimeError("visual_pos_masks required with deepstack_dense")
            vmask_np = np.asarray(visual_pos_masks, dtype=bool).reshape(B, S)
            vmask = torch.from_numpy(vmask_np).to(device=device)
            dstack_sparse = []
            for k in range(3):
                dense = torch.from_numpy(
                    np.asarray(deepstack_dense[k], dtype=np.float32)
                ).to(device=device)
                dstack_sparse.append(dense.reshape(B, S, H)[vmask])
        with torch.inference_mode():
            mask = create_causal_mask(
                config=self.text_cfg,
                inputs_embeds=emb,
                attention_mask=attn,
                past_key_values=cache,
                position_ids=None,
            )
            position_embeddings = self.rotary(emb, pos)
            hidden = emb
            pre_debug: dict[int, np.ndarray] = {}
            post_debug: dict[int, np.ndarray] = {}
            last_out: np.ndarray | None = None
            for i in range(spec.T_LAYERS):
                layer = self._materialize_layer(i)
                if capture_debug and i < 3:
                    pre_debug[i] = hidden.detach().float().cpu().numpy().copy()
                hidden = layer(
                    hidden,
                    attention_mask=mask,
                    position_ids=None,
                    past_key_values=cache,
                    position_embeddings=position_embeddings,
                    use_cache=True,
                )
                if capture_debug and i < 3:
                    post_debug[i] = hidden.detach().float().cpu().numpy().copy()
                if i in spec.DEEPSTACK_INJECT_LAYERS and dstack_sparse is not None:
                    # Same operation as Qwen3VLTextModel._deepstack_process.
                    hidden = hidden.clone()
                    local_this = hidden[vmask, :] + dstack_sparse[i]
                    hidden[vmask, :] = local_this
                if i == spec.T_LAYERS - 1:
                    last_out = hidden.detach().float().cpu().numpy().copy()
            self._release_current()
            hidden_last_pre_norm = hidden[:, -1:, :].detach().float().cpu().numpy().copy()
            # RMSNorm exactly as Qwen3VLTextRMSNorm (FP32 in/out here).
            var = hidden.pow(2).mean(-1, keepdim=True)
            normed = hidden * torch.rsqrt(var + spec.T_RMS_EPS)
            normed = normed * self.norm_w
            logits_full = F.linear(normed, self.embed_weight)
            logits_last = logits_full[:, -1, :].detach().float().cpu().numpy().copy()
        out: dict[str, Any] = {
            "logits_last": logits_last,
            "hidden_last_pre_norm": hidden_last_pre_norm,
            "cache": cache,
        }
        if capture_debug:
            out["layer_last_out"] = last_out
            for i in (0, 1, 2):
                out[f"layer{i}_pre"] = pre_debug[i]
                out[f"layer{i}_post"] = post_debug[i]
        # Extract present KV numpy for all layers from the DynamicCache.
        keys: dict[int, np.ndarray] = {}
        values: dict[int, np.ndarray] = {}
        layers = getattr(cache, "layers", None)
        if layers is not None and len(layers) >= spec.T_LAYERS:
            for i in range(spec.T_LAYERS):
                layer_cache = layers[i]
                k = getattr(layer_cache, "keys", None)
                v = getattr(layer_cache, "values", None)
                if k is not None:
                    keys[i] = k.detach().float().cpu().numpy().copy()
                    values[i] = v.detach().float().cpu().numpy().copy()
        out["present_key"] = keys
        out["present_value"] = values
        return out

    def close(self) -> None:
        self._release_current()
        self.embed_weight = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def make_fixture(
    source_dir: Path,
    *,
    seed: int = 20261234,
    height: int = 64,
    width: int = 96,
    prompt: str = "What is in this image?",
):
    """Build deterministic processor fixture plus HF get_rope_index positions."""
    from transformers import AutoProcessor
    from PIL import Image

    rng = np.random.default_rng(seed)
    image_arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    image = Image.fromarray(image_arr, mode="RGB")
    proc = AutoProcessor.from_pretrained(str(source_dir), local_files_only=True)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = proc(text=text, images=[image], return_tensors="pt")
    return {
        "seed": seed,
        "height": height,
        "width": width,
        "prompt": prompt,
        "text": text,
        "input_ids": enc["input_ids"].numpy().astype(np.int64),
        "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
        "mm_token_type_ids": enc["mm_token_type_ids"].numpy().astype(np.int64),
        "pixel_values": enc["pixel_values"].numpy().astype(np.float32),
        "image_grid_thw": enc["image_grid_thw"].numpy().astype(np.int64),
        "image_array_sha256": sha256_bytes(image_arr.tobytes()),
        "pixel_values_sha256": sha256_bytes(
            np.ascontiguousarray(enc["pixel_values"].numpy(), dtype=np.float32).tobytes()
        ),
    }


def get_rope_index(meta_model, fixture: dict[str, np.ndarray], device: torch.device):
    """Call HF Qwen3VLModel.get_rope_index on the meta model (no weights needed)."""
    with torch.inference_mode():
        ids = torch.from_numpy(fixture["input_ids"]).to(device=device, dtype=torch.long)
        mm = torch.from_numpy(fixture["mm_token_type_ids"]).to(
            device=device, dtype=torch.long
        )
        grid = torch.from_numpy(fixture["image_grid_thw"]).to(
            device=device, dtype=torch.long
        )
        attn = torch.from_numpy(fixture["attention_mask"]).to(
            device=device, dtype=torch.long
        )
        pos, rope_deltas = meta_model.model.get_rope_index(
            ids,
            mm,
            image_grid_thw=grid,
            video_grid_thw=None,
            attention_mask=attn,
        )
    pos_np = pos.detach().to("cpu", dtype=torch.int64).numpy().copy()
    deltas_np = rope_deltas.detach().float().cpu().numpy().copy()
    if pos_np.shape[0] != 3:
        raise RuntimeError(f"expected [3,B,S] position_ids, got {pos_np.shape}")
    return pos_np, deltas_np


def dense_deepstack(
    deepstack_rows: list[np.ndarray],
    input_ids: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    ids = np.asarray(input_ids)
    mask = ids == spec.IMAGE_TOKEN_ID
    n_vis = int(mask.sum())
    for k, row in enumerate(deepstack_rows):
        if int(row.shape[0]) != n_vis:
            raise RuntimeError(
                f"deepstack_{k} rows {row.shape[0]} != image token count {n_vis}"
            )
    dense = []
    for k in range(3):
        arr = np.zeros((ids.shape[0], ids.shape[1], spec.T_HIDDEN), dtype=np.float32)
        for bi in range(ids.shape[0]):
            count = int(mask[bi].sum())
            arr[bi, mask[bi], :] = deepstack_rows[k][:count]
        dense.append(arr)
    return dense, mask


def check_tensor(
    name: str,
    ref: np.ndarray,
    got: np.ndarray,
    spec_dict: dict[str, Any],
    *,
    exact: bool = False,
    expected_dtype: str = EXPECTED_DTYPE,
) -> dict[str, Any]:
    ref_a = np.asarray(ref)
    got_a = np.asarray(got)
    m = R.compare_with_thresholds(
        ref_a,
        got_a,
        atol=spec_dict["max_abs"],
        rtol=spec_dict.get("rtol", 0.0),
        mean_atol=spec_dict["mean_abs"],
        mean_rtol=spec_dict.get("mean_rtol", 0.0),
        cosine_min=spec_dict["cosine"],
        exact=exact,
        scale_rtol=spec_dict.get("scale_rtol", 0.0),
    )
    m["ref_shape"] = list(ref_a.shape)
    m["got_shape"] = list(got_a.shape)
    m["ref_dtype"] = str(ref_a.dtype)
    m["got_dtype"] = str(got_a.dtype)
    dtype_ok = str(got_a.dtype) == expected_dtype
    m["checks"]["dtype_expected"] = bool(dtype_ok)
    if expected_dtype == "float32":
        m["checks"]["dtype_float32"] = bool(dtype_ok)
    m["expected_dtype"] = expected_dtype
    m["pass"] = bool(m["pass"] and dtype_ok)
    m["pass_threshold_model"] = m["pass"]
    m["pass_v2"] = m["pass"]
    m["name"] = name
    return m


def tensor_summary(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    failed = [k for k, v in metrics.items() if not v.get("pass", False)]
    worst_max = max((v.get("max_abs", 0.0) for v in metrics.values()), default=0.0)
    worst_mean = max((v.get("mean_abs", 0.0) for v in metrics.values()), default=0.0)
    worst_cos = min((v.get("cosine", 1.0) for v in metrics.values()), default=1.0)
    worst_ratio = max((v.get("max_excess_ratio") or 0.0 for v in metrics.values()), default=0.0)
    return {
        "tensor_count": len(metrics),
        "passed_count": len(metrics) - len(failed),
        "failed_tensors": failed,
        "pass": len(failed) == 0,
        "worst_max_abs": float(worst_max),
        "worst_mean_abs": float(worst_mean),
        "worst_cosine": float(worst_cos),
        "worst_max_excess_ratio": float(worst_ratio),
    }


def topk_gate(ref: np.ndarray, got: np.ndarray) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    l4 = TH["L4"]
    tm = R.logits_topk_metrics(
        ref,
        got,
        near_tie_margin=l4["near_tie_margin"],
        boundary_rtol=l4.get("topk_boundary_rtol", 0.0),
    )
    top1_hard = bool(tm["near_tie"] or tm["top1_match"])
    checks = {
        "top1_match_or_near_tie": top1_hard,
        "top5_overlap": bool(
            tm["top5_overlap"] >= l4["top5_min"] or tm["top5_boundary_near_tie"]
        ),
        "top10_overlap": bool(
            tm["top10_overlap"] >= l4["top10_min"] or tm["top10_boundary_near_tie"]
        ),
        "top20_overlap": bool(
            tm["top20_overlap"] >= l4["top20_min"] or tm["top20_boundary_near_tie"]
        ),
    }
    info = {
        "near_tie": bool(tm["near_tie"]),
        "top1_checked": not bool(tm["near_tie"]),
        "top1_hard_match": bool((not tm["near_tie"]) and tm["top1_match"]) if not tm["near_tie"] else None,
        "checks": checks,
        "pass": bool(all(checks.values())),
    }
    return tm, bool(info["pass"]), info


def check_logits(
    name: str,
    ref: np.ndarray,
    got: np.ndarray,
    sp: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    m = check_tensor(name, ref, got, sp["logits"])
    tm, tk_pass, tk_info = topk_gate(ref, got)
    m["topk"] = tm
    m["topk_gate"] = tk_info
    m["pass"] = bool(m["pass"] and tk_pass)
    m["pass_threshold_model"] = m["pass"]
    m["pass_v2"] = m["pass"]
    return m
