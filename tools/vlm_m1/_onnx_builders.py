"""ONNX graph builders for VLM M1 (vision / embed_tokens / decoder).

These builders implement the Hugging Face Qwen3-VL / WeVisOne-VL-2B forward
semantics using standard ONNX opset 21 operators and FP32 weights/activations.
No contrib/custom operators and no ai.onnx.ml operators are used.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from onnx import TensorProto, helper

from _common import (
    DEEPSTACK_INJECT_LAYERS,
    IMAGE_TOKEN_ID,
    T_HEAD_DIM,
    T_HEADS,
    T_HIDDEN,
    T_INTERMEDIATE,
    T_KV_HEADS,
    T_LAYERS,
    T_MROPE_SECTION,
    T_RMS_EPS,
    T_ROPE_THETA,
    V_DEEPSTACK_LAYERS,
    V_DEPTH,
    V_GRID_SIDE,
    V_HEAD_DIM,
    V_HEADS,
    V_HIDDEN,
    V_INTERMEDIATE,
    V_LN_EPS,
    V_MERGE,
    V_NUM_POS_EMBED,
    V_OUT_HIDDEN,
    V_PATCH_SIZE,
    V_ROTARY_DIM,
    V_ROTARY_THETA,
    VOCAB_SIZE,
)
from _onnx_graph import GraphBuilder, WeightStore

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


# ---------------------------------------------------------------------------
# Weight registration
# ---------------------------------------------------------------------------
def add_vision_weights(ws: WeightStore, st) -> None:
    src = "model.visual."
    # Conv3d patch embedding: [1024, 3, 2, 16, 16] -> [1024, 1536] and
    # pixel_values layout is [3, temporal(2), patch_h, patch_w] flattened.
    # Conv3d weight [out=1024, in=3, t=2, h=16, w=16] -> [1536, 1024] for MatMul
    ws.add("v_patch_embed_w", src + "patch_embed.proj.weight", reshape=[V_HIDDEN, 1536], transpose=True)
    ws.add("v_patch_embed_b", src + "patch_embed.proj.bias")
    ws.add("v_pos_embed_w", src + "pos_embed.weight")

    for i in range(V_DEPTH):
        p = f"{src}blocks.{i}."
        q = f"v_b{i:02d}_"
        ws.add(q + "norm1_w", p + "norm1.weight")
        ws.add(q + "norm1_b", p + "norm1.bias")
        ws.add(q + "norm2_w", p + "norm2.weight")
        ws.add(q + "norm2_b", p + "norm2.bias")
        ws.add(q + "qkv_w", p + "attn.qkv.weight", transpose=True)  # [1024,3072]
        ws.add(q + "qkv_b", p + "attn.qkv.bias")
        ws.add(q + "proj_w", p + "attn.proj.weight", transpose=True)  # [1024,1024]
        ws.add(q + "proj_b", p + "attn.proj.bias")
        ws.add(q + "fc1_w", p + "mlp.linear_fc1.weight", transpose=True)  # [1024,4096]
        ws.add(q + "fc1_b", p + "mlp.linear_fc1.bias")
        ws.add(q + "fc2_w", p + "mlp.linear_fc2.weight", transpose=True)  # [4096,1024]
        ws.add(q + "fc2_b", p + "mlp.linear_fc2.bias")

    for tag, sub in [("merge", "merger"), ("ds0", "deepstack_merger_list.0"),
                     ("ds1", "deepstack_merger_list.1"), ("ds2", "deepstack_merger_list.2")]:
        p = f"{src}{sub}."
        ws.add(f"{tag}_norm_w", p + "norm.weight")
        ws.add(f"{tag}_norm_b", p + "norm.bias")
        ws.add(f"{tag}_fc1_w", p + "linear_fc1.weight", transpose=True)
        ws.add(f"{tag}_fc1_b", p + "linear_fc1.bias")
        ws.add(f"{tag}_fc2_w", p + "linear_fc2.weight", transpose=True)
        ws.add(f"{tag}_fc2_b", p + "linear_fc2.bias")


def add_embed_weights(ws: WeightStore, st) -> None:
    ws.add("e_embed_tokens_w", "model.language_model.embed_tokens.weight")


def add_decoder_weights(ws: WeightStore, st) -> None:
    src = "model.language_model.layers."
    for i in range(T_LAYERS):
        p = f"{src}{i}."
        q = f"d_l{i:02d}_"
        ws.add(q + "in_norm_w", p + "input_layernorm.weight")
        ws.add(q + "post_norm_w", p + "post_attention_layernorm.weight")
        ws.add(q + "q_proj_w", p + "self_attn.q_proj.weight", transpose=True)  # [2048,2048]
        ws.add(q + "k_proj_w", p + "self_attn.k_proj.weight", transpose=True)  # [2048,1024]
        ws.add(q + "v_proj_w", p + "self_attn.v_proj.weight", transpose=True)  # [2048,1024]
        ws.add(q + "o_proj_w", p + "self_attn.o_proj.weight", transpose=True)  # [2048,2048]
        ws.add(q + "q_norm_w", p + "self_attn.q_norm.weight")
        ws.add(q + "k_norm_w", p + "self_attn.k_norm.weight")
        ws.add(q + "gate_w", p + "mlp.gate_proj.weight", transpose=True)  # [2048,6144]
        ws.add(q + "up_w", p + "mlp.up_proj.weight", transpose=True)  # [2048,6144]
        ws.add(q + "down_w", p + "mlp.down_proj.weight", transpose=True)  # [6144,2048]
    ws.add("d_norm_w", "model.language_model.norm.weight")
    ws.add("d_lm_head_w", "lm_head.weight", transpose=True)  # [2048,152680]


# ---------------------------------------------------------------------------
# Shared ops
# ---------------------------------------------------------------------------
def _is_fp16(g: GraphBuilder) -> bool:
    return g.dtype == "float16"


def layernorm(g: GraphBuilder, x: str, w: str, b: str, eps: float) -> str:
    if _is_fp16(g):
        # FP16 activations contain channels >65504 in magnitude; squaring them
        # in FP16 overflows.  Compute mean/variance and affine in FP32, then
        # round the normalized activation back to the graph dtype.
        xf = g.cast(x, F32)
        mean = g.reduce_mean_last(xf)
        d = g.op("Sub", [xf, mean])
        var = g.reduce_mean_last(g.op("Mul", [d, d]))
        eps_c = g.const_auto_f32_stable(np.float32(eps))
        inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [var, eps_c])])])
        norm = g.op("Mul", [d, inv])
        y = g.op("Add", [g.op("Mul", [norm, g.cast(w, F32)]), g.cast(b, F32)])
        return g.cast(y, g.float_dtype)
    mean = g.reduce_mean_last(x)
    d = g.op("Sub", [x, mean])
    var = g.reduce_mean_last(g.op("Mul", [d, d]))
    eps_c = g.const_auto_f32(np.float32(eps))
    inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [var, eps_c])])])
    norm = g.op("Mul", [d, inv])
    return g.op("Add", [g.op("Mul", [norm, w]), b])


def rmsnorm(g: GraphBuilder, x: str, w: str, eps: float) -> str:
    if _is_fp16(g):
        # RMSNorm is numerically sensitive: hidden channels reach ~1.35e4 and
        # x*x overflows FP16.  Accumulate in FP32, apply weight in FP32, then
        # cast the result back to FP16.
        xf = g.cast(x, F32)
        sq = g.op("Mul", [xf, xf])
        var = g.reduce_mean_last(sq)
        eps_c = g.const_auto_f32_stable(np.float32(eps))
        inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [var, eps_c])])])
        y = g.op("Mul", [g.op("Mul", [xf, inv]), g.cast(w, F32)])
        return g.cast(y, g.float_dtype)
    xf = g.cast(x, F32)
    sq = g.op("Mul", [xf, xf])
    var = g.reduce_mean_last(sq)
    eps_c = g.const_auto_f32(np.float32(eps))
    inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [var, eps_c])])])
    return g.op("Mul", [g.op("Mul", [xf, inv]), w])


def softmax(g: GraphBuilder, scores: str, axis: int = -1) -> str:
    if _is_fp16(g):
        # Keep softmax accumulation in FP32 (sensitive reduction), then cast
        # probabilities back to FP16 for the V matmul.
        probs = g.op("Softmax", [g.cast(scores, F32)], axis=axis)
        return g.cast(probs, g.float_dtype)
    return g.op("Softmax", [scores], axis=axis)


def matmul(g: GraphBuilder, x: str, w: str) -> str:
    return g.op("MatMul", [x, w])


def add_bias(g: GraphBuilder, x: str, b: str) -> str:
    return g.op("Add", [x, b])


def merge_tokens(
    g: GraphBuilder,
    x: str,
    norm_w: str,
    norm_b: str,
    fc1_w: str,
    fc1_b: str,
    fc2_w: str,
    fc2_b: str,
    *,
    postshuffle_norm: bool,
) -> str:
    """Qwen3VLVisionPatchMerger forward.

    main merger (use_postshuffle_norm=False): LayerNorm(1024) then view(-1,4096)
    deepstack merger (use_postshuffle_norm=True): view(-1,4096) then LayerNorm(4096)
    """
    if not postshuffle_norm:
        xn = layernorm(g, x, norm_w, norm_b, V_LN_EPS)
        xv = g.reshape(xn, [-1, V_HIDDEN * V_MERGE * V_MERGE])
    else:
        xv = g.reshape(x, [-1, V_HIDDEN * V_MERGE * V_MERGE])
        xv = layernorm(g, xv, norm_w, norm_b, V_LN_EPS)
    h = add_bias(g, matmul(g, xv, fc1_w), fc1_b)
    h = g.op("Gelu", [h], approximate="none")
    out = add_bias(g, matmul(g, h, fc2_w), fc2_b)
    return out


# ---------------------------------------------------------------------------
# Vision graph
# ---------------------------------------------------------------------------
def _vision_inv_freq() -> np.ndarray:
    # HeadDim=64; rotary dim passed to constructor is head_dim // 2 = 32.
    dim = V_ROTARY_DIM
    arange = np.arange(0, dim, 2, dtype=np.float32)
    return (1.0 / (np.float32(V_ROTARY_THETA) ** (arange / np.float32(dim)))).astype(np.float32)


def build_vision(ws: WeightStore, *, debug: bool = False, dtype: str = "float32") -> GraphBuilder:
    g = GraphBuilder("vision_debug" if debug else "vision", dtype=dtype)
    g.attach_weights(ws)

    FT = g.float_dtype
    g.input("pixel_values", FT, ["N_patch", 1536])
    g.input("image_grid_thw", I64, [1, 3])

    g.output("image_features", FT, ["N_merged", V_OUT_HIDDEN])
    for k in range(3):
        g.output(f"deepstack_features_{k}", FT, ["N_merged", V_OUT_HIDDEN])
    for k in range(4):
        g.output(f"premerge_features_{k}", FT, [1, V_HIDDEN, "H", "W"])
    if debug:
        g.output("debug_pos_embeds", FT, ["N_patch", V_HIDDEN])
        g.output("debug_rotary_cos", FT, ["N_patch", V_HEAD_DIM])
        g.output("debug_rotary_sin", FT, ["N_patch", V_HEAD_DIM])
        for i in range(V_DEPTH):
            g.output(f"block_{i:02d}", FT, ["N_patch", V_HIDDEN])

    # --- patch embedding + bilinear pos_embed ---
    x = add_bias(g, matmul(g, "pixel_values", "v_patch_embed_w"), "v_patch_embed_b")  # [N,1024]

    grid_flat = g.squeeze("image_grid_thw", 0)  # [3]
    idx1 = g.const_auto_i64(np.array(1, dtype=np.int64))
    idx2 = g.const_auto_i64(np.array(2, dtype=np.int64))
    H = g.op("Gather", [grid_flat, idx1], axis=0)  # scalar int64
    W = g.op("Gather", [grid_flat, idx2], axis=0)
    if _is_fp16(g):
        Hf = g.cast(H, F32)
        Wf = g.cast(W, F32)
        const_grid = g.const_auto_f32_stable
    else:
        Hf = g.cast(H, F32)
        Wf = g.cast(W, F32)
        const_grid = g.const_auto_f32
    c0_f = const_grid(np.float32(0.0))
    c1_f = const_grid(np.float32(1.0))
    c47_f = const_grid(np.float32(V_GRID_SIDE - 1))
    c48_i = g.const_auto_i64(np.array(V_GRID_SIDE, dtype=np.int64))
    c47_i = g.const_auto_i64(np.array(V_GRID_SIDE - 1, dtype=np.int64))
    c1_i = g.const_auto_i64(np.array(1, dtype=np.int64))
    c2_i = g.const_auto_i64(np.array(2, dtype=np.int64))
    c2_vec = g.const_auto_i64(np.array([2], dtype=np.int64))
    arange_h = g.cast(g.range_(0, H, 1), F32)  # [H]
    arange_w = g.cast(g.range_(0, W, 1), F32)  # [W]
    h_grid = g.op("Mul", [arange_h, g.op("Div", [c47_f, g.op("Sub", [Hf, c1_f])])])
    w_grid = g.op("Mul", [arange_w, g.op("Div", [c47_f, g.op("Sub", [Wf, c1_f])])])

    hf_i = g.cast(h_grid, I64)
    wf_i = g.cast(w_grid, I64)
    hc_i = g.op("Min", [g.op("Add", [hf_i, c1_i]), c47_i])
    wc_i = g.op("Min", [g.op("Add", [wf_i, c1_i]), c47_i])
    hf = g.op("Sub", [h_grid, g.cast(hf_i, F32)])
    wf = g.op("Sub", [w_grid, g.cast(wf_i, F32)])
    hw0 = g.op("Sub", [c1_f, hf])
    ww0 = g.op("Sub", [c1_f, wf])

    # Row-major flatten [m,h,2], [m,w,2] -> [m*w,4] with ordering
    # (bh, bw, ih, iw) matching Qwen3VLImageProcessor patch layout.
    m_vec = g.unsqueeze(g.op("Div", [H, c2_i]), 0)  # [1]
    n_vec = g.unsqueeze(g.op("Div", [W, c2_i]), 0)  # [1]

    def reorder_hw(mat: str) -> str:
        shp = g.op("Concat", [m_vec, c2_vec, n_vec, c2_vec], axis=0)
        r = g.op("Reshape", [mat, shp])  # [m,2,n,2]
        t = g.op("Transpose", [r], perm=[0, 2, 1, 3])  # [m,n,2,2]
        return g.reshape(t, [-1])

    def corner_index(row_off: str, col_idx: str) -> str:
        rc = g.op("Add", [g.unsqueeze(row_off, 1), g.unsqueeze(col_idx, 0)])  # [H,W]
        return reorder_hw(rc)

    hf_off = g.op("Mul", [hf_i, c48_i])
    hc_off = g.op("Mul", [hc_i, c48_i])
    idx00 = corner_index(hf_off, wf_i)
    idx01 = corner_index(hf_off, wc_i)
    idx10 = corner_index(hc_off, wf_i)
    idx11 = corner_index(hc_off, wc_i)

    # Simpler: flatten [H,W] then gather/reshape via matmul-free indexing.
    def reorder_hw_weight(w2d: str) -> str:
        # w2d: [H,W] -> [N,1]
        r = reorder_hw(w2d)  # [N]
        return g.unsqueeze(r, 1)

    hw00_2d = g.op("Mul", [g.unsqueeze(hw0, 1), g.unsqueeze(ww0, 0)])
    hw01_2d = g.op("Mul", [g.unsqueeze(hw0, 1), g.unsqueeze(wf, 0)])
    hw10_2d = g.op("Mul", [g.unsqueeze(hf, 1), g.unsqueeze(ww0, 0)])
    hw11_2d = g.op("Mul", [g.unsqueeze(hf, 1), g.unsqueeze(wf, 0)])
    w00 = reorder_hw_weight(hw00_2d)
    w01 = reorder_hw_weight(hw01_2d)
    w10 = reorder_hw_weight(hw10_2d)
    w11 = reorder_hw_weight(hw11_2d)
    if _is_fp16(g):
        w00 = g.cast(w00, g.float_dtype)
        w01 = g.cast(w01, g.float_dtype)
        w10 = g.cast(w10, g.float_dtype)
        w11 = g.cast(w11, g.float_dtype)

    pos = "v_pos_embed_w"
    acc = g.op("Mul", [g.op("Gather", [pos, idx00], axis=0), w00])
    acc = g.op("Add", [acc, g.op("Mul", [g.op("Gather", [pos, idx01], axis=0), w01])])
    acc = g.op("Add", [acc, g.op("Mul", [g.op("Gather", [pos, idx10], axis=0), w10])])
    pos_embeds = g.op("Add", [acc, g.op("Mul", [g.op("Gather", [pos, idx11], axis=0), w11])])
    if debug:
        g.op("Identity", [pos_embeds], outputs="debug_pos_embeds")
    x = g.op("Add", [x, pos_embeds])  # [N,1024]

    # --- vision rotary cos/sin (per patch token) ---
    # h_pos grid [H/2, 2], replicated across W/2 blocks -> [m,n,2,2] = [m,2,n,2] reordered
    h_mat = g.reshape(g.range_(0, H, 1), [m_vec, c2_vec])  # [m,2]
    h_r = g.unsqueeze(g.unsqueeze(h_mat, 1), 3)  # [m,1,2,1]
    exp_shape = g.op("Concat", [m_vec, n_vec, c2_vec, c2_vec], axis=0)  # [m,n,2,2]
    h_pos = g.reshape(g.op("Expand", [h_r, exp_shape]), [-1])  # [N]
    w_mat = g.reshape(g.range_(0, W, 1), [n_vec, c2_vec])  # [n,2]
    w_r = g.unsqueeze(g.unsqueeze(w_mat, 0), 2)  # [1,n,1,2]
    w_pos = g.reshape(g.op("Expand", [w_r, exp_shape]), [-1])  # [N]
    pos_ids = g.op("Concat", [g.unsqueeze(h_pos, 1), g.unsqueeze(w_pos, 1)], axis=1)  # [N,2]
    rot_f = g.cast(pos_ids, F32)
    inv_freq = _vision_inv_freq()
    if _is_fp16(g):
        inv_c = g.const_f32_stable("v_rotary_inv_freq", inv_freq)
    else:
        inv_c = g.const_f32("v_rotary_inv_freq", inv_freq)
    angles = g.op("Mul", [g.unsqueeze(rot_f, 2), inv_c])  # [N,2,16]
    angles_flat = g.reshape(angles, [-1, V_ROTARY_DIM])
    emb = g.op("Concat", [angles_flat, angles_flat], axis=1)  # [N,64]
    cos = g.op("Cos", [emb])
    sin = g.op("Sin", [emb])
    if _is_fp16(g):
        cos_out = g.cast(cos, g.float_dtype)
        sin_out = g.cast(sin, g.float_dtype)
    else:
        cos_out = cos
        sin_out = sin
    if debug:
        g.op("Identity", [cos_out], outputs="debug_rotary_cos")
        g.op("Identity", [sin_out], outputs="debug_rotary_sin")
    cos_u = g.unsqueeze(cos_out, 1)  # [N,1,64]
    sin_u = g.unsqueeze(sin_out, 1)

    def rope_vision(t: str) -> str:
        x1 = g.slice_(t, [0], [V_ROTARY_DIM], [2])
        x2 = g.slice_(t, [V_ROTARY_DIM], [V_HEAD_DIM], [2])
        rot = g.op("Concat", [g.op("Neg", [x2]), x1], axis=2)
        return g.op("Add", [g.op("Mul", [t, cos_u]), g.op("Mul", [rot, sin_u])])

    c2_f = g.const_auto_f32(np.float32(2.0))
    scale = g.const_auto_f32(np.float32(1.0 / math.sqrt(V_HEAD_DIM)))
    spatial_merge_unit = V_MERGE * V_MERGE

    deepstack_captures: dict[int, str] = {}
    for i in range(V_DEPTH):
        qn = f"v_b{i:02d}_"
        # LayerNorm1 + attention
        h = layernorm(g, x, qn + "norm1_w", qn + "norm1_b", V_LN_EPS)
        qkv = add_bias(g, matmul(g, h, qn + "qkv_w"), qn + "qkv_b")
        q = g.reshape(g.slice_(qkv, [0], [V_HIDDEN], [1]), [-1, V_HEADS, V_HEAD_DIM])
        k = g.reshape(g.slice_(qkv, [V_HIDDEN], [2 * V_HIDDEN], [1]), [-1, V_HEADS, V_HEAD_DIM])
        v = g.reshape(g.slice_(qkv, [2 * V_HIDDEN], [3 * V_HIDDEN], [1]), [-1, V_HEADS, V_HEAD_DIM])
        q = rope_vision(q)
        k = rope_vision(k)
        # Full (unmasked) self-attention across all N patches of the single image.
        # q [N,H,D], k [N,H,D], v [N,H,D] -> per-head [H,N,N].
        q_h = g.op("Transpose", [q], perm=[1, 0, 2])  # [H,N,D]
        k_h = g.op("Transpose", [k], perm=[1, 2, 0])  # [H,D,N]
        scores = g.op("MatMul", [q_h, k_h])  # [H,N,N]
        scores = g.op("Mul", [scores, scale])
        probs = softmax(g, scores, axis=-1)
        v_h = g.op("Transpose", [v], perm=[1, 0, 2])  # [H,N,D]
        attn = g.op("MatMul", [probs, v_h])  # [H,N,D]
        attn = g.op("Transpose", [attn], perm=[1, 0, 2])  # [N,H,D]
        attn = g.reshape(attn, [-1, V_HIDDEN])
        attn = add_bias(g, matmul(g, attn, qn + "proj_w"), qn + "proj_b")
        x = g.op("Add", [x, attn])
        # MLP
        h2 = layernorm(g, x, qn + "norm2_w", qn + "norm2_b", V_LN_EPS)
        fc1 = add_bias(g, matmul(g, h2, qn + "fc1_w"), qn + "fc1_b")
        # HF vision hidden_act = gelu_pytorch_tanh (nn.GELU(approximate="tanh")).
        fc1 = g.op("Gelu", [fc1], approximate="tanh")
        fc2 = add_bias(g, matmul(g, fc1, qn + "fc2_w"), qn + "fc2_b")
        x = g.op("Add", [x, fc2])
        if debug:
            g.op("Identity", [x], outputs=f"block_{i:02d}")
        if i in V_DEEPSTACK_LAYERS:
            deepstack_captures[V_DEEPSTACK_LAYERS.index(i)] = x

    # Phase 2 mask decoder pre-merge maps: unshuffle the Qwen patch order
    # [block_y, block_x, intra_y, intra_x] -> NCHW [1,1024,H,W] for the four
    # official vision_feature_layers (5, 11, 17, 23).  These are raw ViT block
    # outputs before the DeepStack/final mergers.
    def premerge_map(tok: str) -> str:
        hm = g.op("Div", [H, c2_i])  # H/2 scalar
        wm = g.op("Div", [W, c2_i])  # W/2 scalar
        shape5 = g.op("Concat", [
            g.unsqueeze(hm, 0),
            g.unsqueeze(wm, 0),
            c2_vec,
            c2_vec,
            g.const_auto_i64(np.array([V_HIDDEN], dtype=np.int64)),
        ], axis=0)
        r = g.op("Reshape", [tok, shape5])  # [H/2,W/2,2,2,1024]
        t = g.op("Transpose", [r], perm=[0, 2, 1, 3, 4])  # [H/2,2,W/2,2,1024]
        shape3 = g.op("Concat", [
            g.unsqueeze(H, 0),
            g.unsqueeze(W, 0),
            g.const_auto_i64(np.array([V_HIDDEN], dtype=np.int64)),
        ], axis=0)
        hw = g.op("Reshape", [t, shape3])  # [H,W,1024]
        chw = g.op("Transpose", [hw], perm=[2, 0, 1])  # [1024,H,W]
        return g.op("Unsqueeze", [chw, g.const_auto_i64(np.array([0], dtype=np.int64))])

    # Deepstack mergers (postshuffle norm) before final merger.
    for d_idx in range(3):
        tag = f"ds{d_idx}"
        ds_in = deepstack_captures[d_idx]
        g.op("Identity", [premerge_map(ds_in)], outputs=f"premerge_features_{d_idx}")
        ds = merge_tokens(
            g, ds_in,
            f"{tag}_norm_w", f"{tag}_norm_b",
            f"{tag}_fc1_w", f"{tag}_fc1_b",
            f"{tag}_fc2_w", f"{tag}_fc2_b",
            postshuffle_norm=True,
        )
        g.op("Identity", [ds], outputs=f"deepstack_features_{d_idx}")

    final = merge_tokens(
        g, x,
        "merge_norm_w", "merge_norm_b",
        "merge_fc1_w", "merge_fc1_b",
        "merge_fc2_w", "merge_fc2_b",
        postshuffle_norm=False,
    )
    g.op("Identity", [final], outputs="image_features")
    g.op("Identity", [premerge_map(x)], outputs="premerge_features_3")
    return g


# ---------------------------------------------------------------------------
# Embedding graph
# ---------------------------------------------------------------------------
def build_embed_tokens(ws: WeightStore, *, dtype: str = "float32") -> GraphBuilder:
    g = GraphBuilder("embed_tokens", dtype=dtype)
    g.attach_weights(ws)
    g.input("input_ids", I64, ["B", "S"])
    FT = g.float_dtype
    g.input("image_features", FT, ["N_vis", T_HIDDEN])
    g.output("inputs_embeds", FT, ["B", "S", T_HIDDEN])

    base = g.op("Gather", ["e_embed_tokens_w", "input_ids"], axis=0)  # [B,S,2048]
    img_id = g.const_auto_i64(np.array(IMAGE_TOKEN_ID, dtype=np.int64))
    is_img = g.op("Equal", ["input_ids", img_id])  # bool [B,S]
    nz = g.op("NonZero", [is_img])  # [2, M]
    idx = g.op("Transpose", [nz], perm=[1, 0])  # [M, 2]
    scattered = g.op("ScatterND", [base, idx, "image_features"])
    g.op("Identity", [scattered], outputs="inputs_embeds")
    return g


# ---------------------------------------------------------------------------
# Text decoder graph
# ---------------------------------------------------------------------------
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
    ctx_shape = g.op("Concat", [B_vec, S_vec, g.const_auto_i64(np.array([T_HIDDEN], dtype=np.int64))], axis=0)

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
