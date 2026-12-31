"""Qwen3-VL-4B decoder graph builder derived read-only from tools/vlm_m1.

The frozen M1 builder hardcodes T_HIDDEN (which equals heads*head_dim for the
2B model) as the attention context reshape width.  Qwen3-VL-4B has q_dim=4096
and hidden_size=2560, so Phase 34 keeps its own copy of build_decoder with
Q_DIM = T_HEADS * T_HEAD_DIM.  Vision and embed builders are still imported
from the frozen M1 module with constants specialized by spec.py.
"""
from __future__ import annotations

import math

import numpy as np

import sys
from pathlib import Path
_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))
import spec

sys.path.insert(0, str(spec.M1_TOOLS))
import _onnx_builders as OB  # noqa: E402
from _onnx_builders import (  # noqa: E402
    BOOL,
    F32,
    I64,
    _is_fp16,
    matmul,
    rmsnorm,
    softmax,
)
from _onnx_graph import GraphBuilder, WeightStore  # noqa: E402

T_HEAD_DIM = spec.T_HEAD_DIM
T_HEADS = spec.T_HEADS
T_HIDDEN = spec.T_HIDDEN
T_KV_HEADS = spec.T_KV_HEADS
T_LAYERS = spec.T_LAYERS
T_MROPE_SECTION = spec.T_MROPE_SECTION
T_RMS_EPS = spec.T_RMS_EPS
T_ROPE_THETA = spec.T_ROPE_THETA
VOCAB_SIZE = spec.VOCAB_SIZE
DEEPSTACK_INJECT_LAYERS = spec.DEEPSTACK_INJECT_LAYERS
Q_DIM = T_HEADS * T_HEAD_DIM


def _text_inv_freq() -> np.ndarray:
    dim = T_HEAD_DIM
    arange = np.arange(0, dim, 2, dtype=np.float32)
    # Match torch: 1.0 / (5000000 ** (arange.float()/128))
    return (1.0 / (np.float32(T_ROPE_THETA) ** (arange / np.float32(dim)))).astype(np.float32)


def build_decoder(ws: WeightStore, *, debug: bool = False, dtype: str = "float32") -> GraphBuilder:
    g = GraphBuilder("decoder_debug" if debug else "decoder", dtype=dtype)
    g.attach_weights(ws)
    FT = g.float_dtype
    g.input("inputs_embeds", FT, ["B", "S", T_HIDDEN])
    g.input("attention_mask", I64, ["B", "capacity"])
    g.input("position_ids", I64, [3, "B", "S"])
    g.input("past_seq_len", I64, [1])
    for k in range(3):
        g.input(f"deepstack_{k}", FT, ["B", "S", T_HIDDEN])
    for i in range(T_LAYERS):
        for kind in ("key", "value"):
            g.input(f"past_key_values.{i}.{kind}", FT, ["B", T_KV_HEADS, "capacity", T_HEAD_DIM])

    g.output("logits", FT, ["B", VOCAB_SIZE])
    g.output("hidden_last_pre_norm", FT, ["B", 1, T_HIDDEN])
    if debug:
        g.output("layer27_out", FT, ["B", "S", T_HIDDEN])
        for i in range(3):
            g.output(f"layer{i}_pre", FT, ["B", "S", T_HIDDEN])
            g.output(f"layer{i}_post", FT, ["B", "S", T_HIDDEN])
    for i in range(T_LAYERS):
        for kind in ("key", "value"):
            g.output(f"present_key_values.{i}.{kind}", FT, ["B", T_KV_HEADS, "capacity", T_HEAD_DIM])

    # --- M-RoPE cos/sin from position_ids [3,B,S] ---
    if _is_fp16(g):
        inv = g.const_f32_stable("d_rope_inv_freq", _text_inv_freq())
    else:
        inv = g.const_f32("d_rope_inv_freq", _text_inv_freq())
    half = T_HEAD_DIM // 2

    def angle_for(axis: int) -> str:
        p = g.slice_("position_ids", [axis], [axis + 1], [0])  # [1,B,S]
        pf = g.cast(p, F32)
        p3 = g.unsqueeze(pf, 3)  # [1,B,S,1]
        ang = g.op("Mul", [p3, inv])  # [1,B,S,half]
        return g.squeeze(ang, 0)  # [B,S,half]

    ang_t = angle_for(0)
    ang_h = angle_for(1)
    ang_w = angle_for(2)
    idx = np.arange(half, dtype=np.int64)
    # Match Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope exactly:
    #   freqs_t = freqs[0]
    #   for dim, offset in ((1, 1), (2, 2)):
    #       length = mrope_section[dim] * 3
    #       freqs_t[..., offset:length:3] = freqs[dim, ..., offset:length:3]
    # With mrope_section = [24, 20, 20], H/W indices are < 60.
    mask_h_np = ((idx % 3 == 1) & (idx < T_MROPE_SECTION[1] * 3))
    mask_w_np = ((idx % 3 == 2) & (idx < T_MROPE_SECTION[2] * 3))
    mask_h_c = g.const_i64("d_rope_mask_h", mask_h_np.astype(np.int64).reshape(1, 1, half))
    mask_w_c = g.const_i64("d_rope_mask_w", mask_w_np.astype(np.int64).reshape(1, 1, half))
    mask_h_b = g.cast(mask_h_c, BOOL)
    mask_w_b = g.cast(mask_w_c, BOOL)
    freqs = g.op("Where", [mask_h_b, ang_h, ang_t])
    freqs = g.op("Where", [mask_w_b, ang_w, freqs])
    emb = g.op("Concat", [freqs, freqs], axis=-1)  # [B,S,128]
    cos = g.op("Cos", [emb])
    sin = g.op("Sin", [emb])
    if _is_fp16(g):
        cos = g.cast(cos, g.float_dtype)
        sin = g.cast(sin, g.float_dtype)
    cos_u = g.unsqueeze(cos, 1)  # [B,1,S,128]
    sin_u = g.unsqueeze(sin, 1)

    def rope_text(t: str) -> str:
        # t: [B,H,S,128]
        x1 = g.slice_(t, [0], [half], [3])
        x2 = g.slice_(t, [half], [T_HEAD_DIM], [3])
        rot = g.op("Concat", [g.op("Neg", [x2]), x1], axis=3)
        return g.op("Add", [g.op("Mul", [t, cos_u]), g.op("Mul", [rot, sin_u])])

    # --- causal + padding attention mask [B,1,1,S,capacity] float32 ---
    # Capacity-sized KV buffers hold `past_seq_len` valid prefix positions and
    # this step writes sequence positions [past_seq_len, past_seq_len + S).
    # attention_mask has length `capacity` (ones for valid positions, zeros for
    # unused capacity slots) and is combined with an absolute-position causal
    # mask built from past_seq_len.
    S_scalar = g.dim_scalar("inputs_embeds", 1)
    T_scalar = g.dim_scalar("attention_mask", 1)
    # past_seq_len is a length-1 int64 tensor; read its value (not its shape).
    past_idx = g.const_auto_i64(np.array(0, dtype=np.int64))
    P_scalar = g.op("Gather", ["past_seq_len", past_idx], axis=0)
    q_idx = g.range_(0, S_scalar, 1)  # [S]
    kv_idx = g.range_(0, T_scalar, 1)  # [capacity]
    q_abs = g.op("Add", [q_idx, P_scalar])  # [S]
    causal = g.op("LessOrEqual", [g.unsqueeze(kv_idx, 0), g.unsqueeze(q_abs, 1)])  # [S,capacity] bool
    zero_i = g.const_auto_i64(np.array(0, dtype=np.int64))
    valid = g.op("Not", [g.op("Equal", ["attention_mask", zero_i])])  # [B,capacity] bool
    valid4 = g.unsqueeze(valid, [1, 2])  # [B,1,1,capacity] bool
    causal4 = g.unsqueeze(causal, [0, 1])  # [1,1,S,capacity] bool
    allowed = g.op("And", [valid4, causal4])  # [B,1,S,capacity]
    zero_f = g.const_auto_f32(np.float32(0.0))
    if _is_fp16(g):
        # FP32 min (-3.4e38) does not fit FP16; -65504 is still effectively
        # -infimum relative to attention scores (|scores| << 65504).
        min_f = g.const_auto_f32(np.float32(-np.finfo(np.float16).max))
    else:
        min_f = g.const_auto_f32(np.float32(np.finfo(np.float32).min))
    mask = g.op("Where", [allowed, zero_f, min_f])  # [B,1,S,T]
    mask5 = g.unsqueeze(mask, 2)  # [B,1,1,S,T]

    scale_c = g.const_auto_f32(np.float32(1.0 / math.sqrt(T_HEAD_DIM)))
    B_vec = g.dim_vec("inputs_embeds", 0)
    S_vec = g.dim_vec("inputs_embeds", 1)
    # Qwen3-VL-4B has q_dim = T_HEADS*T_HEAD_DIM = 4096 != hidden_size 2560,
    # so the attention context reshape width must use Q_DIM, not T_HIDDEN.
    ctx_shape = g.op("Concat", [B_vec, S_vec, g.const_auto_i64(np.array([Q_DIM], dtype=np.int64))], axis=0)

    # --- ScatterND-based capacity-sized KV write plan, shared across layers ---
    # past_key_values.* are [B, KV_HEADS, capacity, HEAD_DIM]. New K/V
    # [B, KV_HEADS, S, HEAD_DIM] is written into slots
    # [past_seq_len, past_seq_len+S) with ScatterND; with indices
    # [B,KV_HEADS,S,3], ScatterND updates output[..., indices[...,2], :] while
    # all unused capacity slots preserve the previous buffer value. This
    # replaces the capacity-sized Concat + Gather + Where chain per KV tensor
    # (three full-capacity passes) with one scatter op and no zero-tail buffer.
    end_s = g.op("Add", [P_scalar, S_scalar])
    b_range = g.range_(0, g.dim_scalar("inputs_embeds", 0), 1)  # [B]
    p_range = g.range_(P_scalar, end_s, 1)  # [S]
    h_idx_c = g.const_auto_i64(
        np.arange(T_KV_HEADS, dtype=np.int64).reshape(1, T_KV_HEADS, 1, 1)
    )  # [1,KV_HEADS,1,1]
    idx_shape = g.op(
        "Concat",
        [
            B_vec,
            g.const_auto_i64(np.array([T_KV_HEADS], dtype=np.int64)),
            S_vec,
            g.const_auto_i64(np.array([1], dtype=np.int64)),
        ],
        axis=0,
    )  # [B,KV_HEADS,S,1]
    b_idx = g.op("Expand", [g.unsqueeze(b_range, [1, 2, 3]), idx_shape])
    h_idx = g.op("Expand", [h_idx_c, idx_shape])
    p_idx = g.op("Expand", [g.unsqueeze(p_range, [0, 1, 3]), idx_shape])
    scatter_idx = g.op("Concat", [b_idx, h_idx, p_idx], axis=3)  # [B,KV_HEADS,S,3]

    hidden = "inputs_embeds"
    for i in range(T_LAYERS):
        if debug and i < 3:
            g.op("Identity", [hidden], outputs=f"layer{i}_pre")
        qn = f"d_l{i:02d}_"
        h = rmsnorm(g, hidden, qn + "in_norm_w", T_RMS_EPS)

        q = matmul(g, h, qn + "q_proj_w")  # [B,S,2048]
        q = g.reshape(q, [g.dim_vec(q, 0), g.dim_vec(q, 1), T_HEADS, T_HEAD_DIM])
        q = rmsnorm(g, q, qn + "q_norm_w", T_RMS_EPS)
        q = g.op("Transpose", [q], perm=[0, 2, 1, 3])  # [B,16,S,128]
        k = matmul(g, h, qn + "k_proj_w")  # [B,S,1024]
        k = g.reshape(k, [g.dim_vec(k, 0), g.dim_vec(k, 1), T_KV_HEADS, T_HEAD_DIM])
        k = rmsnorm(g, k, qn + "k_norm_w", T_RMS_EPS)
        k = g.op("Transpose", [k], perm=[0, 2, 1, 3])  # [B,8,S,128]
        v = matmul(g, h, qn + "v_proj_w")  # [B,S,1024]
        v = g.reshape(v, [g.dim_vec(v, 0), g.dim_vec(v, 1), T_KV_HEADS, T_HEAD_DIM])
        v = g.op("Transpose", [v], perm=[0, 2, 1, 3])  # [B,8,S,128]

        q = rope_text(q)
        k = rope_text(k)

        pk = f"past_key_values.{i}.key"
        pv = f"past_key_values.{i}.value"
        present_k = g.op(
            "ScatterND", [pk, scatter_idx, k],
            outputs=f"present_key_values.{i}.key",
        )
        present_v = g.op(
            "ScatterND", [pv, scatter_idx, v],
            outputs=f"present_key_values.{i}.value",
        )

        # GQA attention: 5-D batched matmul with broadcast on repeat axis.
        q_grp = g.reshape(q, [g.dim_vec(q, 0), T_KV_HEADS, T_HEADS // T_KV_HEADS,
                              g.dim_vec(q, 2), T_HEAD_DIM])  # [B,8,2,S,128]
        k_att = g.unsqueeze(present_k, 2)  # [B,8,1,T,128]
        k_att_t = g.op("Transpose", [k_att], perm=[0, 1, 2, 4, 3])  # [B,8,1,128,T]
        scores = g.op("MatMul", [q_grp, k_att_t])  # [B,8,2,S,T]
        scores = g.op("Mul", [scores, scale_c])
        scores = g.op("Add", [scores, mask5])
        probs = softmax(g, scores, axis=-1)
        v_att = g.unsqueeze(present_v, 2)  # [B,8,1,T,128]
        ctx = g.op("MatMul", [probs, v_att])  # [B,8,2,S,128]
        ctx = g.op("Transpose", [ctx], perm=[0, 3, 1, 2, 4])  # [B,S,8,2,128]
        ctx = g.op("Reshape", [ctx, ctx_shape])  # [B,S,2048]
        attn_out = matmul(g, ctx, qn + "o_proj_w")
        hidden = g.op("Add", [hidden, attn_out])

        h2 = rmsnorm(g, hidden, qn + "post_norm_w", T_RMS_EPS)
        gate = matmul(g, h2, qn + "gate_w")
        up = matmul(g, h2, qn + "up_w")
        act = g.op("Mul", [gate, g.op("Sigmoid", [gate])])  # SiLU
        down = matmul(g, g.op("Mul", [act, up]), qn + "down_w")
        hidden = g.op("Add", [hidden, down])

        if debug and i < 3:
            g.op("Identity", [hidden], outputs=f"layer{i}_post")
        if i in DEEPSTACK_INJECT_LAYERS:
            hidden = g.op("Add", [hidden, f"deepstack_{i}"])

    if debug:
        g.op("Identity", [hidden], outputs="layer27_out")
    # hidden_last_pre_norm: last token of last layer output, BEFORE final RMSNorm.
    last_s = g.const_auto_i64(np.array([-1], dtype=np.int64))
    last_e = g.dim_vec(hidden, 1)
    last_ax = g.const_auto_i64(np.array([1], dtype=np.int64))
    last_hidden = g.op("Slice", [hidden, last_s, last_e, last_ax])  # [B,1,2048]
    g.op("Identity", [last_hidden], outputs="hidden_last_pre_norm")

    # Final RMSNorm and lm_head on ALL positions, then slice last token (R5).
    normed = rmsnorm(g, hidden, "d_norm_w", T_RMS_EPS)  # [B,S,2048]
    logits_full = matmul(g, normed, "d_lm_head_w")  # [B,S,V]
    last_logits = g.op("Slice", [logits_full, last_s, last_e, last_ax])  # [B,1,V]
    logits = g.squeeze(last_logits, 1)  # [B,V]
    g.op("Identity", [logits], outputs="logits")
    return g
