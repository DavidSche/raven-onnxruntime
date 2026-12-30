"""ONNX builder for the official WeVisOne-VL v1 mask decoder.

All computation runs in FP32 (the official checkpoint explicitly upcasts to
FP32 regardless of backbone dtype). Only standard ONNX opset 21 operators are
used; normalization is decomposed into primitive reductions so the graph does
not depend on provider-specific fused norm kernels.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from onnx import TensorProto, helper

M1_DIR = Path(__file__).resolve().parents[1] / "vlm_m1"
if str(M1_DIR) not in sys.path:
    sys.path.insert(0, str(M1_DIR))

from _onnx_graph import GraphBuilder, WeightStore  # noqa: E402

F32 = TensorProto.FLOAT
I64 = TensorProto.INT64

# Configuration pinned by the released checkpoint.
HIDDEN = 192
HEADS = 8
HEAD_DIM = HIDDEN // HEADS  # 24
FFN = 768
TRANSFORMER_LAYERS = 6
ENCODER_LAYERS = 3
LEVELS = 4
POINTS = 4
NUM_FREQS = 32
LLM_DIM = 2048
MASK_DIM = 64
ALPHA_DIM = 48
# Official FullCanvasAlphaCascadeHead calls _group_norm(48, min(32, 48))
# which lowers groups until channels % groups == 0 (48 -> 24 -> 16).
ALPHA_GROUPS = 24  # 48 channels -> official _group_norm(48, min(32,48)) reduces to 24
GN_GROUPS = 32
STEM_MID = 128
CNN_SIZE = 1024
PIXEL_S2 = 512
PIXEL_S4 = 256
SPATIAL_MERGE = 2
VISION_FEATURE_LAYERS = (5, 11, 17, 23)


class TorchStateDictReader:
    """Adapter exposing a torch state_dict through the WeightStore reader API."""

    def __init__(self, sd: dict[str, Any]):
        self.arrays: dict[str, np.ndarray] = {}
        for k, v in sd.items():
            arr = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
            self.arrays[k] = np.ascontiguousarray(arr.astype(np.float32, copy=False))

    def keys(self) -> list[str]:
        return list(self.arrays.keys())

    def info(self, name: str) -> tuple[str, tuple[int, ...], tuple[int, int]]:
        if name not in self.arrays:
            raise KeyError(f"missing tensor in mask decoder state_dict: {name}")
        a = self.arrays[name]
        return "F32", tuple(int(d) for d in a.shape), (0, int(a.nbytes))

    def read_f32(self, name: str) -> np.ndarray:
        return self.arrays[name]

    def iter_f32_blocks(self, name: str, block_rows: int = 2048):
        a = self.arrays[name]
        if a.ndim == 0:
            yield 0, a.reshape(1)
            return
        rows = a.shape[0]
        for r0 in range(0, rows, block_rows):
            yield r0, a[r0:r0 + block_rows]

    def iter_f32(self, name: str):
        yield self.read_f32(name)


def onnx_weight_name(torch_name: str) -> str:
    return "m_" + torch_name.replace(".", "_")


# ---------------------------------------------------------------------------
# Weight registration
# ---------------------------------------------------------------------------
def add_mask_decoder_weights(ws: WeightStore, st: TorchStateDictReader) -> None:
    """Register every state_dict tensor, transposing 2-D Linear weights."""
    for name in st.keys():
        onnx_name = onnx_weight_name(name)
        shape = st.info(name)[1]
        # nn.Linear stores [out, in]; nn.MultiheadAttention in_proj_weight is
        # [3*embed, embed]. Everything else (Conv2d, ConvTranspose2d, norms,
        # biases, level_embed) keeps its native torch layout.
        is_linear = (
            name.endswith("query_builder.content_proj.weight")
            or (".mlp.0.weight" in name and name.startswith("query_builder."))
            or (".mlp.2.weight" in name and name.startswith("query_builder."))
            or name.endswith("self_attn.in_proj_weight")
            or name.endswith("self_attn.out_proj.weight")
            or ".cross_attn.sampling_offsets.weight" in name
            or ".cross_attn.attention_weights.weight" in name
            or ".cross_attn.value_proj.weight" in name
            or ".cross_attn.output_proj.weight" in name
            or ".linear1.weight" in name
            or ".linear2.weight" in name
            or name.endswith("mask_predictor.kernel.0.weight")
            or name.endswith("mask_predictor.kernel.2.weight")
            or ".query_s4.weight" in name
            or ".query_s2.weight" in name
            or ".query_s1.weight" in name
        )
        if is_linear:
            if len(shape) != 2:
                raise ValueError(f"linear weight is not 2-D: {name} {shape}")
            ws.add(onnx_name, name, transpose=True)
        else:
            ws.add(onnx_name, name)


# ---------------------------------------------------------------------------
# Basic math helpers
# ---------------------------------------------------------------------------
def wname(name: str) -> str:
    return onnx_weight_name(name)


def linear(g: GraphBuilder, x: str, torch_name: str, bias: bool = True) -> str:
    y = g.op("MatMul", [x, wname(torch_name + ".weight")])
    if bias:
        y = g.op("Add", [y, wname(torch_name + ".bias")])
    return y


def conv2d(g: GraphBuilder, x: str, torch_name: str, *, stride: int = 1, padding: int = 0,
           groups: int = 1) -> str:
    attrs: dict[str, Any] = {}
    if stride != 1:
        attrs["strides"] = [stride, stride]
    if padding:
        attrs["pads"] = [padding, padding, padding, padding]
    if groups != 1:
        attrs["group"] = groups
    return g.op("Conv", [x, wname(torch_name + ".weight")], **attrs)


def conv2d_bias(g: GraphBuilder, x: str, torch_name: str, *, stride: int = 1, padding: int = 0,
                groups: int = 1) -> str:
    y = conv2d(g, x, torch_name, stride=stride, padding=padding, groups=groups)
    bias = wname(torch_name + ".bias")
    # ONNX right-aligns broadcasting, so a [C] bias must become [1,C,1,1].
    one = g.const_auto_i64(np.array([1], dtype=np.int64))
    bias = g.op("Reshape", [bias, g.make_shape_tensor([
        one, g.dim_vec(bias, 0), one, one,
    ])])
    return g.op("Add", [y, bias])


def group_norm(g: GraphBuilder, x: str, torch_name: str, channels: int, groups: int, eps: float = 1e-5) -> str:
    if channels % groups:
        raise ValueError(f"group_norm: channels={channels} not divisible by groups={groups}")
    group_size = channels // groups
    shape = g.shape_vec(x)
    n_vec = g.slice_(shape, [0], [1], [0])  # [1]
    # Reshape [N, C, H, W] -> [N, groups, C/groups, H, W]
    target = g.make_shape_tensor([
        n_vec,
        g.const_auto_i64(np.array([groups], dtype=np.int64)),
        g.const_auto_i64(np.array([group_size], dtype=np.int64)),
        g.dim_vec(x, 2),
        g.dim_vec(x, 3),
    ])
    xr = g.op("Reshape", [x, target])
    axes = g.const_auto_i64(np.array([2, 3, 4], dtype=np.int64))
    mean = g.op("ReduceMean", [xr, axes], keepdims=1)
    d = g.op("Sub", [xr, mean])
    var = g.op("ReduceMean", [g.op("Mul", [d, d]), axes], keepdims=1)
    eps_c = g.const_auto_f32_stable(np.float32(eps))
    inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [var, eps_c])])])
    norm = g.op("Mul", [d, inv])
    back = g.make_shape_tensor([
        n_vec,
        g.const_auto_i64(np.array([channels], dtype=np.int64)),
        g.dim_vec(x, 2),
        g.dim_vec(x, 3),
    ])
    norm = g.op("Reshape", [norm, back])
    alpha = g.reshape(wname(torch_name + ".weight"), [1, channels, 1, 1])
    beta = g.reshape(wname(torch_name + ".bias"), [1, channels, 1, 1])
    return g.op("Add", [g.op("Mul", [norm, alpha]), beta])


def layer_norm(g: GraphBuilder, x: str, torch_name: str, eps: float = 1e-5) -> str:
    mean = g.reduce_mean_last(x)
    d = g.op("Sub", [x, mean])
    var = g.reduce_mean_last(g.op("Mul", [d, d]))
    eps_c = g.const_auto_f32_stable(np.float32(eps))
    inv = g.op("Reciprocal", [g.op("Sqrt", [g.op("Add", [var, eps_c])])])
    norm = g.op("Mul", [d, inv])
    return g.op("Add", [g.op("Mul", [norm, wname(torch_name + ".weight")]),
                        wname(torch_name + ".bias")])


def gelu(g: GraphBuilder, x: str) -> str:
    return g.op("Gelu", [x], approximate="none")


def sigmoid(g: GraphBuilder, x: str) -> str:
    return g.op("Sigmoid", [x])


def flatten_tokens(g: GraphBuilder, x: str) -> str:
    """[N,C,H,W] -> [N, H*W, C]."""
    shape = g.shape_vec(x)
    n_vec = g.slice_(shape, [0], [1], [0])
    hw = g.op("Mul", [g.dim_vec(x, 2), g.dim_vec(x, 3)])  # [1]
    c_vec = g.dim_vec(x, 1)  # [1]
    t = g.op("Reshape", [x, g.make_shape_tensor([n_vec, c_vec, hw])])  # [N,C,HW]
    return g.op("Transpose", [t], perm=[0, 2, 1])


def tokens_to_4d(g: GraphBuilder, x: str, h_vec: str, w_vec: str) -> str:
    """[N,HW,C] -> [N,C,H,W]."""
    shape = g.shape_vec(x)
    n_vec = g.slice_(shape, [0], [1], [0])
    c_vec = g.dim_vec(x, 2)
    t = g.op("Reshape", [x, g.make_shape_tensor([n_vec, h_vec, w_vec, c_vec])])
    return g.op("Transpose", [t], perm=[0, 3, 1, 2])


def expand_first(g: GraphBuilder, x: str, first_vec: str) -> str:
    """Expand a 4-D tensor along axis 0 to first_vec (a [1] int64 tensor)."""
    shape = g.shape_vec(x)
    rest = g.slice_(shape, [1], [4], [0])
    target = g.op("Concat", [first_vec, rest], axis=0)
    return g.op("Expand", [x, target])


def resize_linear(g: GraphBuilder, x: str, h: int | str, w: int | str) -> str:
    h_vec = g.const_auto_i64(np.array([h], dtype=np.int64)) if isinstance(h, int) else h
    w_vec = g.const_auto_i64(np.array([w], dtype=np.int64)) if isinstance(w, int) else w
    sizes = g.make_shape_tensor([g.dim_vec(x, 0), g.dim_vec(x, 1), h_vec, w_vec])
    return g.op("Resize", [x, "", "", sizes], mode="linear",
                coordinate_transformation_mode="half_pixel")


def pixel_shuffle_2x(g: GraphBuilder, x: str, out_channels: int) -> str:
    """PyTorch nn.PixelShuffle(2): [N, 4*C, H, W] -> [N, C, 2H, 2W]."""
    n_vec = g.dim_vec(x, 0)
    h_vec = g.dim_vec(x, 2)
    w_vec = g.dim_vec(x, 3)
    two = g.const_auto_i64(np.array([2], dtype=np.int64))
    shape6 = g.make_shape_tensor([
        n_vec,
        g.const_auto_i64(np.array([out_channels], dtype=np.int64)),
        two, two, h_vec, w_vec,
    ])
    r = g.op("Reshape", [x, shape6])  # [N,C,ri,rj,H,W]
    t = g.op("Transpose", [r], perm=[0, 1, 4, 2, 5, 3])  # [N,C,H,ri,W,rj]
    oh = g.op("Mul", [h_vec, two])
    ow = g.op("Mul", [w_vec, two])
    shape4 = g.make_shape_tensor([
        n_vec,
        g.const_auto_i64(np.array([out_channels], dtype=np.int64)),
        oh, ow,
    ])
    return g.op("Reshape", [t, shape4])


def conv_transpose_2x(g: GraphBuilder, x: str, torch_name: str) -> str:
    return g.op("ConvTranspose", [x, wname(torch_name + ".weight")],
                strides=[2, 2], pads=[1, 1, 1, 1])


def residual_pixel_shuffle(g: GraphBuilder, x: str, torch_name: str) -> str:
    two = g.const_auto_i64(np.array([2], dtype=np.int64))
    base = resize_linear(g, x,
                         g.op("Mul", [g.dim_vec(x, 2), two]),
                         g.op("Mul", [g.dim_vec(x, 3), two]))
    residual = conv2d_bias(g, x, torch_name + ".conv", padding=1)
    residual = pixel_shuffle_2x(g, residual, out_channels=MASK_DIM)
    return g.op("Add", [base, residual])


# ---------------------------------------------------------------------------
# Positional / box encodings
# ---------------------------------------------------------------------------
def box_fourier_encoder(g: GraphBuilder, boxes: str) -> str:
    """BoxFourierEncoder: boxes [Q,4] xyxy -> [Q,192]."""
    c05 = g.const_auto_f32_stable(np.float32(0.5))
    c02 = g.const_auto_f32_stable(np.float32(0.2))
    c1e6 = g.const_auto_f32_stable(np.float32(1e-6))
    x1 = g.slice_(boxes, [0], [1], [1])
    y1 = g.slice_(boxes, [1], [2], [1])
    x2 = g.slice_(boxes, [2], [3], [1])
    y2 = g.slice_(boxes, [3], [4], [1])
    width = g.op("Max", [g.op("Sub", [x2, x1]), c1e6])
    height = g.op("Max", [g.op("Sub", [y2, y1]), c1e6])
    ew = g.op("Add", [g.op("Mul", [c02, g.op("Log", [width])]), c05])
    eh = g.op("Add", [g.op("Mul", [c02, g.op("Log", [height])]), c05])

    freqs = (2.0 ** np.arange(NUM_FREQS, dtype=np.float32)).astype(np.float32)
    freqs_c = g.const_f32("m_box_fourier_freqs", freqs)  # [32]
    two_pi = g.const_auto_f32_stable(np.float32(2.0 * math.pi))

    def pe(vals: str) -> str:
        # vals [Q,1] -> phase [Q,32]
        phase = g.op("Mul", [g.op("Mul", [vals, freqs_c]), two_pi])
        return g.op("Concat", [g.op("Sin", [phase]), g.op("Cos", [phase])], axis=1)

    encoded = g.op("Concat", [pe(x1), pe(y1), pe(ew), pe(eh)], axis=1)  # [Q,256]
    h = linear(g, encoded, "query_builder.box_position.mlp.0")
    h = gelu(g, h)
    return linear(g, h, "query_builder.box_position.mlp.2")


def sine_pos_2d(g: GraphBuilder, h_vec: str, w_vec: str) -> str:
    """PositionEmbeddingSine2D(192) for dynamic H,W -> [1,192,H,W]."""
    h_scalar = g.squeeze(h_vec, 0)
    w_scalar = g.squeeze(w_vec, 0)
    ar_h = g.cast(g.range_(0, h_scalar, 1), F32)
    ar_w = g.cast(g.range_(0, w_scalar, 1), F32)
    h_f = g.cast(h_scalar, F32)
    w_f = g.cast(w_scalar, F32)
    c05 = g.const_auto_f32_stable(np.float32(0.5))
    c2pi = g.const_auto_f32_stable(np.float32(2.0 * math.pi))
    c1 = g.const_auto_f32_stable(np.float32(1.0))
    y = g.op("Mul", [g.op("Div", [g.op("Add", [ar_h, c05]), g.op("Max", [h_f, c1])]), c2pi])
    x = g.op("Mul", [g.op("Div", [g.op("Add", [ar_w, c05]), g.op("Max", [w_f, c1])]), c2pi])
    half = HIDDEN // 2  # 96
    i = np.arange(half, dtype=np.float32)
    dim_t = (10000.0 ** ((2.0 * np.floor(i / 2.0)) / float(half))).astype(np.float32)
    dim_t_c = g.const_f32("m_sine_dim_t", dim_t)  # [96]
    # yp [H,1,96], xp [1,W,96] -> expand to [H,W,96].
    yp = g.op("Div", [g.unsqueeze(g.unsqueeze(y, 1), 2), dim_t_c])
    xp = g.op("Div", [g.unsqueeze(g.unsqueeze(x, 0), 2), dim_t_c])
    target3 = g.make_shape_tensor([h_vec, w_vec, g.const_auto_i64(np.array([half], dtype=np.int64))])
    yp_full = g.op("Expand", [yp, target3])
    xp_full = g.op("Expand", [xp, target3])
    even_idx = g.const_auto_i64(np.arange(0, half, 2, dtype=np.int64))
    odd_idx = g.const_auto_i64(np.arange(1, half, 2, dtype=np.int64))

    def trig_embed(phase: str) -> str:
        pe = g.op("Gather", [phase, even_idx], axis=2)
        po = g.op("Gather", [phase, odd_idx], axis=2)
        s = g.op("Sin", [pe])
        c = g.op("Cos", [po])
        pair = g.op("Concat", [g.unsqueeze(s, 3), g.unsqueeze(c, 3)], axis=3)  # [H,W,48,2]
        return g.op("Reshape", [pair, target3])

    pos_y = trig_embed(yp_full)
    pos_x = trig_embed(xp_full)
    pos = g.op("Concat", [pos_y, pos_x], axis=2)  # [H,W,192]
    pos = g.op("Transpose", [pos], perm=[2, 0, 1])  # [192,H,W]
    return g.unsqueeze(pos, 0)  # [1,192,H,W]


# ---------------------------------------------------------------------------
# Adaptive average pooling to <= cap preserving PyTorch exact bins
# ---------------------------------------------------------------------------
def _pool_matrix(builder: GraphBuilder, in_len_scalar: str, out_len_scalar: str) -> str:
    """[O,I] averaging matrix matching PyTorch adaptive_avg_pool1d bins."""
    i = builder.range_(0, out_len_scalar, 1)  # [O]
    j = builder.range_(0, in_len_scalar, 1)   # [I]
    ic = builder.unsqueeze(i, 1)  # [O,1]
    jr = builder.unsqueeze(j, 0)  # [1,I]
    one = builder.const_auto_i64(np.array(1, dtype=np.int64))
    start = builder.op("Div", [builder.op("Mul", [ic, in_len_scalar]), out_len_scalar])
    end = builder.op("Div", [
        builder.op("Add", [
            builder.op("Mul", [builder.op("Add", [ic, one]), in_len_scalar]),
            builder.op("Sub", [out_len_scalar, one]),
        ]),
        out_len_scalar,
    ])
    mask = builder.op("And", [
        builder.op("GreaterOrEqual", [jr, start]),
        builder.op("Less", [jr, end]),
    ])
    mask_f = builder.cast(mask, F32)
    counts = builder.op("ReduceSum", [mask_f, builder.const_auto_i64(np.array([1], dtype=np.int64))], keepdims=1)
    return builder.op("Div", [mask_f, counts])  # [O,I]


def _pool_apply(g: GraphBuilder, x: str, cap: int = PIXEL_S4) -> str:
    """Exact F.adaptive_avg_pool2d(x, (min(H,cap), min(W,cap)))."""
    n_vec = g.dim_vec(x, 0)
    c_vec = g.dim_vec(x, 1)
    h_vec = g.dim_vec(x, 2)
    w_vec = g.dim_vec(x, 3)
    n_scalar = g.squeeze(n_vec, 0)
    c_scalar = g.squeeze(c_vec, 0)
    h_scalar = g.squeeze(h_vec, 0)
    w_scalar = g.squeeze(w_vec, 0)
    cap_i = g.const_auto_i64(np.array(cap, dtype=np.int64))
    oh_scalar = g.op("Min", [h_scalar, cap_i])
    ow_scalar = g.op("Min", [w_scalar, cap_i])
    nc_scalar = g.op("Mul", [n_scalar, c_scalar])
    ah = _pool_matrix(g, h_scalar, oh_scalar)  # [OH,H]
    aw = _pool_matrix(g, w_scalar, ow_scalar)  # [OW,W]

    nc_vec = g.unsqueeze(nc_scalar, 0)
    oh_vec = g.unsqueeze(oh_scalar, 0)
    ow_vec = g.unsqueeze(ow_scalar, 0)
    h_vec1 = g.unsqueeze(h_scalar, 0)
    w_vec1 = g.unsqueeze(w_scalar, 0)
    x_flat = g.op("Reshape", [x, g.make_shape_tensor([nc_vec, h_vec1, w_vec1])])
    ah_e = g.op("Expand", [g.unsqueeze(ah, 0),
                           g.op("Concat", [nc_vec, oh_vec, h_vec1], axis=0)])
    tmp = g.op("MatMul", [ah_e, x_flat])  # [NC,OH,W]
    aw_t = g.op("Transpose", [aw], perm=[1, 0])  # [W,OW]
    aw_e = g.op("Expand", [g.unsqueeze(aw_t, 0),
                           g.op("Concat", [nc_vec, w_vec1, ow_vec], axis=0)])
    out = g.op("MatMul", [tmp, aw_e])  # [NC,OH,OW]
    return g.op("Reshape", [out, g.make_shape_tensor([n_vec, c_vec, oh_vec, ow_vec])])


def adaptive_avg_pool_cap(g: GraphBuilder, x: str, cap: int = PIXEL_S4) -> str:
    """Apply _pool_apply only when H>cap or W>cap via ONNX If.

    The common path (pre-merge grid 64x64 -> FPN 256x256) is the identity and
    avoids an expensive 256x256 pooling matrix multiply.
    """
    h_scalar = g.squeeze(g.dim_vec(x, 2), 0)
    w_scalar = g.squeeze(g.dim_vec(x, 3), 0)
    cap_i = g.const_auto_i64(np.array(cap, dtype=np.int64))
    cond = g.op("Or", [g.op("Greater", [h_scalar, cap_i]),
                       g.op("Greater", [w_scalar, cap_i])])

    tb = GraphBuilder("adaptive_pool_then", dtype="float32")
    tb_out = _pool_apply(tb, x, cap)
    # Scope subgraph-local tensors/nodes/initializers so ONNX SSA names cannot
    # collide with the parent graph (checker enforces global uniqueness).
    rename: dict[str, str] = {}
    for init in tb.initializers:
        rename[init.name] = "then_" + init.name
    for idx, node in enumerate(tb.nodes):
        for out_name in node.output:
            rename[out_name] = f"then_t{idx}_{out_name}"
    for init in tb.initializers:
        init.name = rename[init.name]
    for idx, node in enumerate(tb.nodes):
        node.name = f"then_node_{idx}_{node.name}"
        node.input[:] = [rename.get(i, i) for i in node.input]
        node.output[:] = [rename.get(o, o) for o in node.output]
    then_out = "pool_then_out"
    tb.nodes.append(helper.make_node("Identity", [rename.get(tb_out, tb_out)], [then_out], name="pool_then_identity"))
    then_graph = helper.make_graph(
        tb.nodes,
        "adaptive_pool_then_graph",
        [],
        [helper.make_tensor_value_info(then_out, F32, [None, None, None, None])],
        initializer=tb.initializers,
    )

    else_out = "pool_else_out"
    else_node = helper.make_node("Identity", [x], [else_out], name="pool_else_identity")
    else_graph = helper.make_graph(
        [else_node],
        "adaptive_pool_else_graph",
        [],
        [helper.make_tensor_value_info(else_out, F32, [None, None, None, None])],
    )

    out = "fpn_pooled"
    g.nodes.append(helper.make_node(
        "If", [cond], [out],
        name=f"If_{g._node_counter:05d}",
        then_branch=then_graph,
        else_branch=else_graph,
    ))
    g._node_counter += 1
    return out


# ---------------------------------------------------------------------------
# MSDA
# ---------------------------------------------------------------------------
def msda(g: GraphBuilder, query: str, boxes: str, memory: str,
         value_proj_w: str, value_proj_b: str,
         off_w: str, off_b: str, att_w: str, att_b: str,
         out_w: str, out_b: str,
         h_vec: str, w_vec: str,
         sink: dict[str, str] | None = None, sink_prefix: str = "") -> str:
    """MultiScaleDeformableAttention with B=1 and a shared HxW per level.

    query [Q,192], boxes [Q,4] xyxy, memory [1,4*H*W,192] -> [Q,192].
    """
    qshape = g.shape_vec(query)
    q_vec = g.slice_(qshape, [0], [1], [0])
    value = g.op("Add", [g.op("MatMul", [memory, value_proj_w]), value_proj_b])
    hw = g.op("Mul", [h_vec, w_vec])  # [1]
    four = g.const_auto_i64(np.array([LEVELS], dtype=np.int64))
    heads_c = g.const_auto_i64(np.array([HEADS], dtype=np.int64))
    hd_c = g.const_auto_i64(np.array([HEAD_DIM], dtype=np.int64))
    # [1,4,HW,8,24] -> [4,H,W,8,24] -> [4,8,24,H,W]
    v = g.op("Reshape", [value, g.make_shape_tensor([four, hw, heads_c, hd_c])])
    v = g.op("Reshape", [v, g.make_shape_tensor([four, h_vec, w_vec, heads_c, hd_c])])
    v = g.op("Transpose", [v], perm=[0, 3, 4, 1, 2])  # [4,8,24,H,W]

    # references = _boxes_xyxy_to_cxcywh(boxes) -> [Q,4]
    c0 = g.const_auto_f32_stable(np.float32(0.0))
    c1 = g.const_auto_f32_stable(np.float32(1.0))
    c05 = g.const_auto_f32_stable(np.float32(0.5))
    c1e4 = g.const_auto_f32_stable(np.float32(1e-4))
    bx = g.op("Clip", [boxes, c0, c1])
    x1 = g.slice_(bx, [0], [1], [1])
    y1 = g.slice_(bx, [1], [2], [1])
    x2 = g.slice_(bx, [2], [3], [1])
    y2 = g.slice_(bx, [3], [4], [1])
    cx = g.op("Mul", [g.op("Add", [x1, x2]), c05])
    cy = g.op("Mul", [g.op("Add", [y1, y2]), c05])
    bw = g.op("Max", [g.op("Sub", [x2, x1]), c1e4])
    bh = g.op("Max", [g.op("Sub", [y2, y1]), c1e4])
    ref_xy = g.op("Concat", [cx, cy], axis=1)  # [Q,2]
    ref_wh = g.op("Concat", [bw, bh], axis=1)  # [Q,2]
    # locations = ref_xy + offsets / POINTS * ref_wh * 0.5
    scale_wh = g.op("Div", [g.op("Mul", [ref_wh, c05]),
                            g.const_auto_f32_stable(np.float32(POINTS))])
    ref_xy = g.op("Reshape", [ref_xy, g.make_shape_tensor([q_vec,
        g.const_auto_i64(np.array([1], dtype=np.int64)),
        g.const_auto_i64(np.array([1], dtype=np.int64)),
        g.const_auto_i64(np.array([1], dtype=np.int64)),
        g.const_auto_i64(np.array([2], dtype=np.int64))])])
    scale_wh = g.op("Reshape", [scale_wh, g.make_shape_tensor([q_vec,
        g.const_auto_i64(np.array([1], dtype=np.int64)),
        g.const_auto_i64(np.array([1], dtype=np.int64)),
        g.const_auto_i64(np.array([1], dtype=np.int64)),
        g.const_auto_i64(np.array([2], dtype=np.int64))])])

    off = g.op("Add", [g.op("MatMul", [query, off_w]), off_b])  # [Q,256]
    off = g.op("Reshape", [off, g.make_shape_tensor([q_vec, heads_c,
        four, g.const_auto_i64(np.array([POINTS], dtype=np.int64)),
        g.const_auto_i64(np.array([2], dtype=np.int64))])])
    att_raw = g.op("Add", [g.op("MatMul", [query, att_w]), att_b])  # [Q,128]
    # Official softmax is per head over all (level, point) = 16 entries.
    att = g.op("Reshape", [att_raw, g.make_shape_tensor([q_vec, heads_c,
        g.const_auto_i64(np.array([LEVELS * POINTS], dtype=np.int64))])])
    att = g.op("Softmax", [att], axis=-1)
    att = g.op("Reshape", [att, g.make_shape_tensor([q_vec, heads_c, four,
        g.const_auto_i64(np.array([POINTS], dtype=np.int64))])])  # [Q,H,L,P]
    locations = g.op("Add", [ref_xy, g.op("Mul", [off, scale_wh])])  # [Q,H,L,P,2]
    grid = g.op("Add", [g.op("Mul", [locations, g.const_auto_f32_stable(np.float32(2.0))]),
                       g.const_auto_f32_stable(np.float32(-1.0))])
    if sink is not None:
        sink[sink_prefix + "value"] = value
        sink[sink_prefix + "off"] = off
        sink[sink_prefix + "att"] = att
        sink[sink_prefix + "grid"] = grid

    qh = g.op("Mul", [q_vec, heads_c])  # [1]
    acc = None
    for level in range(LEVELS):
        # v_l [8,24,H,W] -> [Q,8,24,H,W] -> [Q*8,24,H,W] (batch order q outer, h inner)
        vl = g.op("Gather", [v, g.const_auto_i64(np.array(level, dtype=np.int64))], axis=0)
        vl = g.op("Unsqueeze", [vl, g.const_auto_i64(np.array([0], dtype=np.int64))])
        vl = g.op("Expand", [vl, g.make_shape_tensor([q_vec, heads_c, hd_c, h_vec, w_vec])])
        vl = g.op("Reshape", [vl, g.make_shape_tensor([qh, hd_c, h_vec, w_vec])])
        # grid_l [Q,H,P,2] -> [Q*8,P,1,2] in the same (q,h) order.
        gl = g.op("Gather", [grid, g.const_auto_i64(np.array(level, dtype=np.int64))], axis=2)  # [Q,H,P,2]
        gl = g.op("Reshape", [gl, g.make_shape_tensor([qh,
            g.const_auto_i64(np.array([POINTS], dtype=np.int64)),
            g.const_auto_i64(np.array([1], dtype=np.int64)),
            g.const_auto_i64(np.array([2], dtype=np.int64))])])
        sampled = g.op("GridSample", [vl, gl], mode="linear",
                       padding_mode="zeros", align_corners=0)
        # [Q*H,24,P,1] -> [Q,H,24,P] -> [Q,H,P,24]
        sampled = g.op("Reshape", [sampled, g.make_shape_tensor([q_vec, heads_c, hd_c,
            g.const_auto_i64(np.array([POINTS], dtype=np.int64))])])
        sampled = g.op("Transpose", [sampled], perm=[0, 1, 3, 2])
        wl = g.op("Gather", [att, g.const_auto_i64(np.array(level, dtype=np.int64))], axis=2)  # [Q,H,P]
        wl = g.op("Unsqueeze", [wl, g.const_auto_i64(np.array([3], dtype=np.int64))])  # [Q,H,P,1]
        contrib = g.op("Mul", [sampled, wl])
        contrib = g.op("ReduceSum", [contrib,
            g.const_auto_i64(np.array([2], dtype=np.int64))], keepdims=0)  # [Q,H,24]
        acc = contrib if acc is None else g.op("Add", [acc, contrib])
    if sink is not None:
        sink[sink_prefix + "acc"] = acc
    acc = g.op("Reshape", [acc, g.make_shape_tensor([q_vec,
        g.const_auto_i64(np.array([HIDDEN], dtype=np.int64))])])
    out = g.op("Add", [g.op("MatMul", [acc, out_w]), out_b])
    if sink is not None:
        sink[sink_prefix + "out"] = out
    return out


# ---------------------------------------------------------------------------
# Full graph
# ---------------------------------------------------------------------------
def build_mask_decoder(ws: WeightStore, debug_outputs: bool = False) -> GraphBuilder:
    g = GraphBuilder("mask_decoder", dtype="float32")
    stages: dict[str, str] = {}
    g.attach_weights(ws)
    g.input("cnn_image", F32, [1, 3, CNN_SIZE, CNN_SIZE])
    for k in range(LEVELS):
        g.input(f"premerge_features_{k}", F32, [1, 1024, "H", "W"])
    g.input("t_seg", F32, ["Q", LLM_DIM])
    g.input("boxes", F32, ["Q", 4])
    g.output("mask_logits", F32, ["Q", CNN_SIZE, CNN_SIZE])
    g.output("mask_logits_aux", F32, ["Q", PIXEL_S2, PIXEL_S2])
    g.output("mask_logits_coarse", F32, ["Q", PIXEL_S2, PIXEL_S2])
    g.output("mask_logits_lowres", F32, ["Q", PIXEL_S2, PIXEL_S2])

    shape0 = g.shape_vec("premerge_features_0")
    h_vec = g.slice_(shape0, [2], [3], [0])
    w_vec = g.slice_(shape0, [3], [4], [0])
    q_vec = g.dim_vec("t_seg", 0)
    hw = g.op("Mul", [h_vec, w_vec])
    four = g.const_auto_i64(np.array([LEVELS], dtype=np.int64))
    hidden_c = g.const_auto_i64(np.array([HIDDEN], dtype=np.int64))

    # --- Visual encoder: 4 raw ViT maps -> projected maps ---
    raw_maps = [f"premerge_features_{k}" for k in range(LEVELS)]
    projected = []
    for lvl in range(LEVELS):
        m = conv2d(g, raw_maps[lvl], f"visual_encoder.input_proj.{lvl}.0")
        m = group_norm(g, m, f"visual_encoder.input_proj.{lvl}.1", HIDDEN, GN_GROUPS)
        projected.append(m)
    stages["proj0"] = projected[0]

    # Shared 2-D sine position per level plus level_embed[lvl].
    pos_base = sine_pos_2d(g, h_vec, w_vec)  # [1,192,H,W]
    pos_parts = []
    for lvl in range(LEVELS):
        lev = g.op("Gather", [wname("visual_encoder.level_embed"),
                              g.const_auto_i64(np.array(lvl, dtype=np.int64))], axis=0)
        lev = g.reshape(lev, [1, HIDDEN, 1, 1])
        pos_parts.append(flatten_tokens(g, g.op("Add", [pos_base, lev])))
    pos = g.op("Concat", pos_parts, axis=1)  # [1,4HW,192]
    stages["pos"] = pos

    src = g.op("Concat", [flatten_tokens(g, p) for p in projected], axis=1)  # [1,4HW,192]
    stages["src0"] = src
    for li in range(ENCODER_LAYERS):
        p = f"visual_encoder.encoder.layers.{li}."
        sp = g.op("Add", [src, pos])
        sp4 = g.op("Reshape", [sp, g.make_shape_tensor([four, hw, hidden_c])])  # [4,HW,192]
        mixed_maps = []
        for lvl in range(LEVELS):
            tok = g.op("Gather", [sp4, g.const_auto_i64(np.array(lvl, dtype=np.int64))], axis=0)
            tok = g.op("Unsqueeze", [tok, g.const_auto_i64(np.array([0], dtype=np.int64))])
            m = tokens_to_4d(g, tok, h_vec, w_vec)
            m = conv2d(g, m, p + "depthwise", padding=1, groups=HIDDEN)
            m = gelu(g, m)
            m = conv2d(g, m, p + "pointwise")
            mixed_maps.append(flatten_tokens(g, m))
        mixed = g.op("Concat", mixed_maps, axis=1)
        src = layer_norm(g, g.op("Add", [src, mixed]), p + "norm1")
        ffn = linear(g, src, p + "linear1")
        ffn = gelu(g, ffn)
        ffn = linear(g, ffn, p + "linear2")
        src = layer_norm(g, g.op("Add", [src, ffn]), p + "norm2")
    memory = src  # [1,4HW,192]
    stages["memory"] = memory

    # --- Query builder ---
    content = linear(g, "t_seg", "query_builder.content_proj")
    content = layer_norm(g, content, "query_builder.content_norm")
    position = box_fourier_encoder(g, "boxes")
    position = layer_norm(g, position, "query_builder.position_norm")
    stages["content"] = content
    stages["position"] = position

    # --- DINO transformer (batch=1) ---
    target = g.unsqueeze(content, 0)  # [1,Q,192]
    query_pos = g.unsqueeze(position, 0)  # [1,Q,192]
    q_vec1 = q_vec  # already a rank-1 [1] shape vector
    one_c = g.const_auto_i64(np.array([1], dtype=np.int64))
    for li in range(TRANSFORMER_LAYERS):
        p = f"transformer.layers.{li}."
        qk = g.op("Add", [target, query_pos])
        # q,k from (target+query_pos); v from target (nn.MultiheadAttention q,k,v).
        qk_proj = g.op("Add", [g.op("MatMul", [qk, wname(p + "self_attn.in_proj_weight")]),
                                wname(p + "self_attn.in_proj_bias")])
        v_proj = g.op("Add", [g.op("MatMul", [target, wname(p + "self_attn.in_proj_weight")]),
                              wname(p + "self_attn.in_proj_bias")])
        q = g.slice_(qk_proj, [0], [HIDDEN], [2])
        k = g.slice_(qk_proj, [HIDDEN], [2 * HIDDEN], [2])
        v = g.slice_(v_proj, [2 * HIDDEN], [3 * HIDDEN], [2])
        shp = g.make_shape_tensor([one_c, q_vec1,
                                   g.const_auto_i64(np.array([HEADS], dtype=np.int64)),
                                   g.const_auto_i64(np.array([HEAD_DIM], dtype=np.int64))])
        qh = g.op("Transpose", [g.op("Reshape", [q, shp])], perm=[0, 2, 1, 3])  # [1,H,Q,D]
        kh = g.op("Transpose", [g.op("Reshape", [k, shp])], perm=[0, 2, 3, 1])  # [1,H,D,Q]
        vh = g.op("Transpose", [g.op("Reshape", [v, shp])], perm=[0, 2, 1, 3])  # [1,H,Q,D]
        qh = g.op("Mul", [qh, g.const_auto_f32_stable(np.float32(1.0 / math.sqrt(HEAD_DIM)))])
        scores = g.op("MatMul", [qh, kh])
        probs = g.op("Softmax", [scores], axis=-1)
        attn = g.op("MatMul", [probs, vh])  # [1,H,Q,D]
        attn = g.op("Transpose", [attn], perm=[0, 2, 1, 3])
        attn = g.op("Reshape", [attn, g.make_shape_tensor([one_c, q_vec1,
            g.const_auto_i64(np.array([HIDDEN], dtype=np.int64))])])
        attn = g.op("Add", [g.op("MatMul", [attn, wname(p + "self_attn.out_proj.weight")]),
                            wname(p + "self_attn.out_proj.bias")])
        target = layer_norm(g, g.op("Add", [target, attn]), p + "norm1")
        stages[f"self_{li}"] = target

        cq = g.op("Squeeze", [g.op("Add", [target, query_pos]),
                              g.const_auto_i64(np.array([0], dtype=np.int64))])
        cross = msda(
            g, cq, "boxes", memory,
            wname(p + "cross_attn.value_proj.weight"), wname(p + "cross_attn.value_proj.bias"),
            wname(p + "cross_attn.sampling_offsets.weight"), wname(p + "cross_attn.sampling_offsets.bias"),
            wname(p + "cross_attn.attention_weights.weight"), wname(p + "cross_attn.attention_weights.bias"),
            wname(p + "cross_attn.output_proj.weight"), wname(p + "cross_attn.output_proj.bias"),
            h_vec, w_vec,
            sink=stages if debug_outputs and li == 0 else None,
            sink_prefix="msda_",
        )
        target = layer_norm(g, g.op("Add", [target, g.unsqueeze(cross, 0)]), p + "norm2")
        stages[f"cross_{li}"] = target
        ffn = linear(g, target, p + "linear1")
        ffn = gelu(g, ffn)
        ffn = linear(g, ffn, p + "linear2")
        target = layer_norm(g, g.op("Add", [target, ffn]), p + "norm3")
        stages[f"ffn_{li}"] = target
    queries = g.op("Squeeze", [target, g.const_auto_i64(np.array([0], dtype=np.int64))])  # [Q,192]
    stages["queries"] = queries

    # --- Encoded per-level maps from memory tokens ---
    mem4 = g.op("Reshape", [memory, g.make_shape_tensor([four, hw, hidden_c])])
    encoded = []
    for lvl in range(LEVELS):
        tok = g.op("Gather", [mem4, g.const_auto_i64(np.array(lvl, dtype=np.int64))], axis=0)
        tok = g.op("Unsqueeze", [tok, g.const_auto_i64(np.array([0], dtype=np.int64))])
        encoded.append(tokens_to_4d(g, tok, h_vec, w_vec))
    stages["map0"] = encoded[0]

    # --- SameScaleFPN ---
    fused = conv2d(g, encoded[3], "pixel_fusion.fpn.lateral.3")
    for out_idx, lvl in enumerate((2, 1, 0)):
        fused = g.op("Add", [fused, conv2d(g, encoded[lvl], f"pixel_fusion.fpn.lateral.{lvl}")])
        fused = conv2d(g, fused, f"pixel_fusion.fpn.output.{out_idx}.0", padding=1)
        fused = group_norm(g, fused, f"pixel_fusion.fpn.output.{out_idx}.1", HIDDEN, GN_GROUPS)
        fused = gelu(g, fused)

    # --- AdditivePixelFusion ---
    def pixel_shuffle_stage(x: str, name: str) -> str:
        y = conv2d_bias(g, x, name, padding=1)
        return gelu(g, y)

    # upsample.0: Conv(192->768) + shuffle to 192ch; upsample.1: Conv(192->256) + shuffle to 64ch
    fpn = conv2d_bias(g, fused, "pixel_fusion.upsample.0.conv", padding=1)
    fpn = gelu(g, pixel_shuffle_2x(g, fpn, out_channels=HIDDEN))
    fpn = conv2d_bias(g, fpn, "pixel_fusion.upsample.1.conv", padding=1)
    fpn = gelu(g, pixel_shuffle_2x(g, fpn, out_channels=MASK_DIM))

    # Pixel fusion canvas is fixed by the CNN stem: 1024 -> 512 -> 256 (target S/2).
    fpn = adaptive_avg_pool_cap(g, fpn, cap=PIXEL_S4)
    fpn = resize_linear(g, fpn, PIXEL_S4, PIXEL_S4)

    # CNN stem: conv stride2 -> 512, conv stride1 -> 512 (output_stride=2).
    cnn = conv2d(g, "cnn_image", "pixel_fusion.cnn.net.0", stride=2, padding=1)
    cnn = group_norm(g, cnn, "pixel_fusion.cnn.net.1", STEM_MID, GN_GROUPS)
    cnn = gelu(g, cnn)
    cnn = conv2d(g, cnn, "pixel_fusion.cnn.net.3", stride=1, padding=1)
    cnn = group_norm(g, cnn, "pixel_fusion.cnn.net.4", MASK_DIM, GN_GROUPS)
    cnn = gelu(g, cnn)  # [1,64,512,512]

    fpn_proj = conv2d(g, fpn, "pixel_fusion.fpn_proj")
    smooth = group_norm(g, fpn_proj, "pixel_fusion.smooth.0", MASK_DIM, GN_GROUPS)
    smooth = gelu(g, smooth)
    smooth = conv2d(g, smooth, "pixel_fusion.smooth.2", padding=1)
    fused_feature = residual_pixel_shuffle(g, smooth, "pixel_fusion.s2_upsample")
    cnn_proj = conv2d(g, cnn, "pixel_fusion.cnn_proj")
    pixel_feature = g.op("Add", [fused_feature, cnn_proj])  # [1,64,512,512]

    # --- DynamicMaskPredictor ---
    params = linear(g, queries, "mask_predictor.kernel.0")
    params = gelu(g, params)
    params = linear(g, params, "mask_predictor.kernel.2")  # [Q,65]
    kernels = g.slice_(params, [0], [MASK_DIM], [1])  # [Q,64]
    bias = g.slice_(params, [MASK_DIM], [MASK_DIM + 1], [1])  # [Q,1]
    feat0 = g.op("Squeeze", [pixel_feature, g.const_auto_i64(np.array([0], dtype=np.int64))])  # [64,512,512]
    feat_flat = g.op("Reshape", [feat0, g.const_auto_i64(np.array([MASK_DIM, PIXEL_S2 * PIXEL_S2], dtype=np.int64))])
    coarse = g.op("MatMul", [kernels, feat_flat])  # [Q,262144]
    coarse = g.op("Reshape", [coarse, g.make_shape_tensor([q_vec,
        g.const_auto_i64(np.array([PIXEL_S2], dtype=np.int64)),
        g.const_auto_i64(np.array([PIXEL_S2], dtype=np.int64))])])
    coarse = g.op("Add", [coarse, g.unsqueeze(bias, 2)])  # [Q,512,512] + [Q,1,1]
    stages["coarse"] = coarse

    # --- FullCanvasAlphaCascadeHead (checkpoint prefix highres_refine) ---
    def project(x: str, name: str) -> str:
        y = conv2d(g, x, name + ".0", padding=1)
        y = group_norm(g, y, name + ".1", ALPHA_DIM, ALPHA_GROUPS)
        return gelu(g, y)

    def alpha_block(x: str, name: str) -> str:
        y = group_norm(g, x, name + ".net.0", ALPHA_DIM, ALPHA_GROUPS)
        y = gelu(g, y)
        y = conv2d(g, y, name + ".net.2", padding=1)
        y = group_norm(g, y, name + ".net.3", ALPHA_DIM, ALPHA_GROUPS)
        y = gelu(g, y)
        y = conv2d(g, y, name + ".net.5", padding=1)
        return g.op("Add", [x, y])

    def blocks(x: str, prefix: str) -> str:
        for bi in range(2):
            x = alpha_block(x, f"{prefix}.{bi}")
        return x

    def condition(feature: str, affine_name: str) -> str:
        ab = linear(g, queries, affine_name)  # [Q,96]
        scale = g.slice_(ab, [0], [ALPHA_DIM], [1])  # [Q,48]
        delta = g.slice_(ab, [ALPHA_DIM], [2 * ALPHA_DIM], [1])
        scale = g.op("Tanh", [scale])
        c01 = g.const_auto_f32_stable(np.float32(0.1))
        scale = g.op("Add", [g.const_auto_f32_stable(np.float32(1.0)),
                             g.op("Mul", [c01, scale])])
        delta = g.op("Mul", [c01, delta])
        scale = g.unsqueeze(g.unsqueeze(scale, 2), 3)  # [Q,48,1,1]
        delta = g.unsqueeze(g.unsqueeze(delta, 2), 3)
        return g.op("Add", [g.op("Mul", [feature, scale]), delta])

    q4 = q_vec
    semantic_s2 = project(pixel_feature, "highres_refine.semantic")
    stages["sem_s2"] = semantic_s2
    semantic_s4 = resize_linear(g, semantic_s2, PIXEL_S4, PIXEL_S4)
    stages["sem_s4"] = semantic_s4
    rgb_s4 = project(resize_linear(g, "cnn_image", PIXEL_S4, PIXEL_S4), "highres_refine.rgb_s4")
    # resize [Q,1,512,512] -> [Q,1,256,256], then squeeze channel axis.
    coarse_s4_4d = resize_linear(g, g.unsqueeze(coarse, 1), PIXEL_S4, PIXEL_S4)
    coarse_s4_logits = g.op("Squeeze", [coarse_s4_4d,
                                        g.const_auto_i64(np.array([1], dtype=np.int64))])
    cs4_proj = project(g.unsqueeze(coarse_s4_logits, 1), "highres_refine.coarse_s4")
    cat_s4 = g.op("Concat", [
        expand_first(g, semantic_s4, q4),
        expand_first(g, rgb_s4, q4),
        cs4_proj,
    ], axis=1)
    feature_s4 = conv2d(g, cat_s4, "highres_refine.fuse_s4")
    feature_s4 = condition(feature_s4, "highres_refine.query_s4")
    feature_s4 = blocks(feature_s4, "highres_refine.blocks_s4")
    stages["feat_s4"] = feature_s4
    delta_s4 = g.op("Squeeze", [
        conv2d_bias(g, feature_s4, "highres_refine.output_s4"),
        g.const_auto_i64(np.array([1], dtype=np.int64))])  # [Q,256,256]
    logits_s4 = g.op("Add", [coarse_s4_logits, delta_s4])
    stages["logits_s4"] = logits_s4

    rgb_s2 = project(resize_linear(g, "cnn_image", PIXEL_S2, PIXEL_S2), "highres_refine.rgb_s2")
    stages["rgb_s2"] = rgb_s2
    prev_s2 = resize_linear(g, g.unsqueeze(logits_s4, 1), PIXEL_S2, PIXEL_S2)  # [Q,1,512,512]
    stages["prev_s2"] = prev_s2
    prev_s2_sig = sigmoid(g, prev_s2)
    stages["prev_s2_sig"] = prev_s2_sig
    prev_s2_conv = conv2d(g, prev_s2_sig, "highres_refine.previous_s2.0", padding=1)
    stages["prev_s2_conv"] = prev_s2_conv
    prev_s2_gn = group_norm(g, prev_s2_conv, "highres_refine.previous_s2.1", ALPHA_DIM, ALPHA_GROUPS)
    stages["prev_s2_gn"] = prev_s2_gn
    prev_s2_proj = gelu(g, prev_s2_gn)
    stages["prev_s2_proj"] = prev_s2_proj
    coarse_s2_proj = project(g.unsqueeze(coarse, 1), "highres_refine.coarse_s2")
    stages["coarse_s2_proj"] = coarse_s2_proj
    up_s4_to_s2 = conv_transpose_2x(g, feature_s4, "highres_refine.up_s4_to_s2")
    stages["up_s4_to_s2"] = up_s4_to_s2
    cat_s2 = g.op("Concat", [
        up_s4_to_s2,
        expand_first(g, semantic_s2, q4),
        expand_first(g, rgb_s2, q4),
        coarse_s2_proj,
        prev_s2_proj,
    ], axis=1)
    stages["cat_s2"] = cat_s2
    feature_s2 = conv2d(g, cat_s2, "highres_refine.fuse_s2")
    stages["fuse_s2"] = feature_s2
    feature_s2 = condition(feature_s2, "highres_refine.query_s2")
    stages["cond_s2"] = feature_s2
    feature_s2 = blocks(feature_s2, "highres_refine.blocks_s2")
    stages["feat_s2"] = feature_s2
    delta_s2 = g.op("Squeeze", [
        conv2d_bias(g, feature_s2, "highres_refine.output_s2"),
        g.const_auto_i64(np.array([1], dtype=np.int64))])  # [Q,512,512]
    logits_s2 = g.op("Add", [coarse, delta_s2])
    stages["logits_s2"] = logits_s2

    semantic_s1 = resize_linear(g, semantic_s2, CNN_SIZE, CNN_SIZE)
    stages["sem_s1"] = semantic_s1
    rgb_s1 = project("cnn_image", "highres_refine.rgb_s1")
    stages["rgb_s1"] = rgb_s1
    up_s2_to_s1 = conv_transpose_2x(g, feature_s2, "highres_refine.up_s2_to_s1")
    stages["up_s2_to_s1"] = up_s2_to_s1
    prev_s1 = resize_linear(g, g.unsqueeze(logits_s2, 1), CNN_SIZE, CNN_SIZE)  # [Q,1,1024,1024]
    prev_s1_proj = project(sigmoid(g, prev_s1), "highres_refine.previous_s1")
    cat_s1 = g.op("Concat", [
        up_s2_to_s1,
        expand_first(g, semantic_s1, q4),
        expand_first(g, rgb_s1, q4),
        prev_s1_proj,
    ], axis=1)
    feature_s1 = conv2d(g, cat_s1, "highres_refine.fuse_s1")
    feature_s1 = condition(feature_s1, "highres_refine.query_s1")
    feature_s1 = blocks(feature_s1, "highres_refine.blocks_s1")
    stages["feat_s1"] = feature_s1
    delta_s1 = g.op("Squeeze", [
        conv2d_bias(g, feature_s1, "highres_refine.output_s1"),
        g.const_auto_i64(np.array([1], dtype=np.int64))])  # [Q,1024,1024]
    prev_s1_logits = g.op("Squeeze", [prev_s1,
                                      g.const_auto_i64(np.array([1], dtype=np.int64))])
    logits_s1 = g.op("Add", [prev_s1_logits, delta_s1])
    stages["logits_s1"] = logits_s1

    # Wire outputs (GraphBuilder.output declares value infos; names must match).
    for name, src_name in (
        ("mask_logits", logits_s1),
        ("mask_logits_aux", logits_s2),
        ("mask_logits_coarse", coarse),
        ("mask_logits_lowres", coarse),
    ):
        if src_name != name:
            g.nodes.append(helper.make_node("Identity", [src_name], [name],
                                            name=f"out_identity_{name}"))
    if debug_outputs:
        for label, tensor_name in stages.items():
            out_name = f"dbg_{label}"
            g.output(out_name, F32, None)
            g.nodes.append(helper.make_node("Identity", [tensor_name], [out_name],
                                            name=f"dbg_identity_{label}"))
    return g
