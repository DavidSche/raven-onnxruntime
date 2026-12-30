"""M0: build deterministic toy ONNX graphs for ORT 1.32 contract checks.

Outputs (default: <repo>/../_vlm_m0/models):
  toy_embed.onnx             plan A: input_ids + image_features -> inputs_embeds
  toy_decoder.onnx           plan A: 28 layers, dynamic S, capacityized KV + past_seq_len
  toy_combined_b.onnx        plan B: embedding + decoder in one graph
  toy_fp16_cast.onnx         float32 [1] -> float16 [1] (Go FP16 read probe)
  toy_names.txt              input/output names for all graphs

The toy decoder is intentionally small (hidden=8, 1 KV head, 28 layers) but
uses real ONNX ops (Gather, ScatterND, Concat, MatMul, Softmax, Slice) and
exactly 28 KV pairs.  It is a graph-contract fixture, not a Qwen3-VL clone.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("RAVEN_VLM_M0_MODELS", str(REPO.parent / "_vlm_m0" / "models")))

H = 8
NUM_LAYERS = 28
HEADS = 1
HEAD_DIM = H
VOCAB = 32
IMAGE_TOKEN_ID = 7
B = 1


def init(name: str, arr: np.ndarray):
    return numpy_helper.from_array(arr, name=name)


def const_i64(name: str, vals):
    return numpy_helper.from_array(np.array(vals, dtype=np.int64), name=name)


def const_i64_scalar(name: str, val: int):
    return helper.make_tensor(name, TensorProto.INT64, [], [val])


def const_f32(name: str, vals):
    return numpy_helper.from_array(np.array(vals, dtype=np.float32), name=name)


def node(op, inputs, outputs, name=None, **attrs):
    return helper.make_node(op, inputs, outputs, name=name or outputs[0], **attrs)


def build_embed_nodes(prefix: str, in_ids: str, in_feat: str, out_emb: str, vocab=VOCAB):
    """Gather embedding + ScatterND image features at image_token_id positions.

    Returns (nodes, initializers, extra_inputs). The same helper is used in
    the standalone embed graph and in plan B's combined graph.
    """
    rng = np.random.default_rng(20261222)
    table = rng.standard_normal((vocab, H)).astype(np.float32) * 0.02
    nodes = [
        node("Gather", [f"{prefix}embed_table", in_ids], [f"{prefix}base_emb"], axis=0),
        node("Equal", [in_ids, f"{prefix}image_token_id"], [f"{prefix}is_image"]),
        node("NonZero", [f"{prefix}is_image"], [f"{prefix}nz"]),
        node("Transpose", [f"{prefix}nz"], [f"{prefix}indices"], perm=[1, 0]),
        node("ScatterND", [f"{prefix}base_emb", f"{prefix}indices", in_feat], [out_emb]),
    ]
    inits = [
        init(f"{prefix}embed_table", table),
        const_i64(f"{prefix}image_token_id", [IMAGE_TOKEN_ID]),
    ]
    return nodes, inits


def build_decoder_graph(
    path: Path,
    name: str,
    with_embed: bool,
):
    rng = np.random.default_rng(12345)
    nodes = []
    inits = []

    # Symbolic dims.
    dims_embeds = ["B", "S", H]
    if with_embed:
        inits_embed, init_embed = build_embed_nodes("emb_", "input_ids", "image_features", "inputs_embeds")
        nodes += inits_embed
        inits += init_embed
    inputs = [
        helper.make_tensor_value_info(
            "input_ids" if with_embed else "inputs_embeds",
            TensorProto.INT64 if with_embed else TensorProto.FLOAT,
            ["B", "S"] if with_embed else dims_embeds,
        )
    ]
    if with_embed:
        inputs.append(
            helper.make_tensor_value_info("image_features", TensorProto.FLOAT, ["N", H])
        )

    inputs.append(helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["B", "capacity"]))
    inputs.append(helper.make_tensor_value_info("position_ids", TensorProto.INT64, [3, "B", "S"]))
    inputs.append(helper.make_tensor_value_info("past_seq_len", TensorProto.INT64, [1]))
    for k in range(3):
        inputs.append(helper.make_tensor_value_info(f"deepstack_{k}", TensorProto.FLOAT, ["B", "S", H]))
    for i in range(NUM_LAYERS):
        inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{i}.key", TensorProto.FLOAT, ["B", HEADS, "capacity", HEAD_DIM]
            )
        )
        inputs.append(
            helper.make_tensor_value_info(
                f"past_key_values.{i}.value", TensorProto.FLOAT, ["B", HEADS, "capacity", HEAD_DIM]
            )
        )

    # Position input: use it (small, side-effect-free) so the graph accepts it.
    nodes += [
        node("Cast", ["position_ids"], ["pos_f"], to=TensorProto.FLOAT),
        node("ReduceMean", ["pos_f", "axes0"], ["pos_mean"], keepdims=1),
        node("Transpose", ["pos_mean"], ["pos_mean_t"], perm=[1, 2, 0]),
        node("Mul", ["pos_mean_t", "pos_scale"], ["pos_delta"]),
        node("Add", ["inputs_embeds", "pos_delta"], ["x0"]),
    ]
    inits += [
        const_f32("pos_scale", [0.001]),
        const_f32("eps", [1e-5]),
        const_f32("neg_inf", [-1e9]),
        const_i64("one", [1]),
        const_i64("axes_last", [-1]),
        const_i64_scalar("zero_s", 0),
        const_i64_scalar("one_s", 1),
        const_i64_scalar("idx1_s", 1),
        const_i64_scalar("idx2_s", 2),
        const_i64("axes_unsq_013", [0, 1, 3]),
    ]
    # Capacityized KV update shared across all layers: write the S new tokens
    # at physical indices [past_seq_len, past_seq_len+S) while preserving all
    # other previously written positions.  Unused capacity is masked by
    # attention_mask; toy B=HEADS=1 keeps the index construction simple.
    nodes += [
        node("Shape", ["past_key_values.0.key"], ["past_shape4"]),
        node("Gather", ["past_shape4", "idx2_s"], ["cap_s"], axis=0),
        node("Range", ["zero_s", "cap_s", "one_s"], ["pos_cap"]),
        node("Gather", ["past_seq_len", "zero_s"], ["past_s"], axis=0),
        node("Shape", ["inputs_embeds"], ["emb_shape"]),
        node("Gather", ["emb_shape", "idx1_s"], ["seq_s"], axis=0),
        node("Add", ["past_s", "seq_s"], ["end_s"]),
        node(
            "ConstantOfShape",
            ["past_shape4"],
            ["zeros_cap"],
            value=helper.make_tensor("zeros_value", TensorProto.FLOAT, [1], [0.0]),
        ),
        node("GreaterOrEqual", ["pos_cap", "past_s"], ["ge_write"]),
        node("Less", ["pos_cap", "end_s"], ["lt_write"]),
        node("And", ["ge_write", "lt_write"], ["write1"]),
        node("Unsqueeze", ["write1", "axes_unsq_013"], ["write4"]),
        node("Sub", ["pos_cap", "past_s"], ["idx_local"]),
        node("Add", ["pos_cap", "seq_s"], ["idx_tail"]),
        node("Where", ["write1", "idx_local", "idx_tail"], ["gather_idx"]),
    ]

    x = "x0"
    present_outputs = []
    for i in range(NUM_LAYERS):
        p = f"l{i}"
        # Per-layer projection weights (small random); K/V projections use two
        # distinct matrices to mimic real KV generation.
        wq = rng.standard_normal((H, H)).astype(np.float32) * 0.05
        wk = rng.standard_normal((H, H)).astype(np.float32) * 0.05
        wv = rng.standard_normal((H, H)).astype(np.float32) * 0.05
        inits += [init(f"{p}_wq", wq), init(f"{p}_wk", wk), init(f"{p}_wv", wv)]
        nodes += [
            node("MatMul", [x, f"{p}_wq"], [f"{p}_q2"]),
            node("Unsqueeze", [f"{p}_q2", "axis2"], [f"{p}_q3"]),
            node("Transpose", [f"{p}_q3"], [f"{p}_q"], perm=[0, 2, 1, 3]),
            node("MatMul", [x, f"{p}_wk"], [f"{p}_k2"]),
            node("Unsqueeze", [f"{p}_k2", "axis2"], [f"{p}_k3"]),
            node("Transpose", [f"{p}_k3"], [f"{p}_k_new"], perm=[0, 2, 1, 3]),
            node("MatMul", [x, f"{p}_wv"], [f"{p}_v2"]),
            node("Unsqueeze", [f"{p}_v2", "axis2"], [f"{p}_v3"]),
            node("Transpose", [f"{p}_v3"], [f"{p}_v_new"], perm=[0, 2, 1, 3]),
            node("Concat", [f"{p}_k_new", "zeros_cap"], [f"{p}_k_padded"], axis=2),
            node("Gather", [f"{p}_k_padded", "gather_idx"], [f"{p}_k_gathered"], axis=2),
            node("Where", ["write4", f"{p}_k_gathered", f"past_key_values.{i}.key"], [f"present_key_values.{i}.key"]),
            node("Concat", [f"{p}_v_new", "zeros_cap"], [f"{p}_v_padded"], axis=2),
            node("Gather", [f"{p}_v_padded", "gather_idx"], [f"{p}_v_gathered"], axis=2),
            node("Where", ["write4", f"{p}_v_gathered", f"past_key_values.{i}.value"], [f"present_key_values.{i}.value"]),
            node("Transpose", [f"present_key_values.{i}.key"], [f"{p}_kt"], perm=[0, 1, 3, 2]),
            node("MatMul", [f"{p}_q", f"{p}_kt"], [f"{p}_scores0"]),
            node("Cast", ["attention_mask"], [f"{p}_mask_f"], to=TensorProto.FLOAT),
            node("Sub", [f"{p}_mask_f", "one_f"], [f"{p}_mask_inv"]),
            node("Mul", [f"{p}_mask_inv", "neg_inf"], [f"{p}_mask_pen"]),
            node("Unsqueeze", [f"{p}_mask_pen", "axis12"], [f"{p}_mask4"]),
            node("Add", [f"{p}_scores0", f"{p}_mask4"], [f"{p}_scores"]),
            node("Softmax", [f"{p}_scores"], [f"{p}_probs"], axis=-1),
            node("MatMul", [f"{p}_probs", f"present_key_values.{i}.value"], [f"{p}_ctx"]),
            node("Transpose", [f"{p}_ctx"], [f"{p}_ctx_t"], perm=[0, 2, 1, 3]),
            node("Squeeze", [f"{p}_ctx_t", "axis2"], [f"{p}_ctx2"]),
            node("Add", [x, f"{p}_ctx2"], [f"{p}_attn"]),
        ]
        if i < 3:
            nodes += [
                node("Add", [f"{p}_attn", f"deepstack_{i}"], [f"{p}_deep"]),
            ]
            x = f"{p}_deep"
        else:
            x = f"{p}_attn"
        present_outputs += [f"present_key_values.{i}.key", f"present_key_values.{i}.value"]

    # Final layer output = pre-final-RMSNorm hidden state.
    # hidden_last_pre_norm = last position of x, shape [B, 1, H].
    nodes += [
        node("Shape", [x], ["x_shape"]),
        node("Gather", ["x_shape", "idx1"], ["x_seq"], axis=0),
        node("Sub", ["x_seq", "one"], ["x_seq_m1"]),
        node("Slice", [x, "x_seq_m1", "x_seq", "axes1"], ["hidden_last_pre_norm"]),
        # Toy final RMSNorm on the last hidden state (close to real contract).
        node("Mul", ["hidden_last_pre_norm", "hidden_last_pre_norm"], ["h_sq"]),
        node("ReduceMean", ["h_sq", "axes2"], ["h_mean"], keepdims=1),
        node("Add", ["h_mean", "eps"], ["h_var"]),
        node("Sqrt", ["h_var"], ["h_std"]),
        node("Div", ["hidden_last_pre_norm", "h_std"], ["normed"]),
        node("MatMul", ["normed", "lm_head"], ["logits3"]),
        node("Squeeze", ["logits3", "axis1"], ["logits"]),
    ]
    inits += [
        const_i64("axis2", [2]),
        const_i64("axes0", [0]),
        const_i64("axes2", [2]),
        const_i64("axes1", [1]),
        const_i64("idx1", [1]),
        const_f32("one_f", [1.0]),
        const_i64("axis12", [1, 2]),
        # axis1 constant for squeeze is [1]
        const_i64("axis1", [1]),
        init("lm_head", rng.standard_normal((H, VOCAB)).astype(np.float32) * 0.05),
    ]

    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", VOCAB]),
        helper.make_tensor_value_info("hidden_last_pre_norm", TensorProto.FLOAT, ["B", 1, H]),
    ]
    for out in present_outputs:
        outputs.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, ["B", HEADS, "capacity", HEAD_DIM]))

    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21)],
        producer_name="raven-vlm-m0-toy",
        ir_version=10,
    )
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return model


def build_embed_graph(path: Path):
    nodes, inits = build_embed_nodes("emb_", "input_ids", "image_features", "inputs_embeds")
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "S"]),
        helper.make_tensor_value_info("image_features", TensorProto.FLOAT, ["N", H]),
    ]
    outputs = [
        helper.make_tensor_value_info("inputs_embeds", TensorProto.FLOAT, ["B", "S", H])
    ]
    graph = helper.make_graph(nodes, "toy_embed", inputs, outputs, initializer=inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21)],
        producer_name="raven-vlm-m0-toy",
        ir_version=10,
    )
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def build_fp16_cast_graph(path: Path):
    nodes = [
        node("Cast", ["x"], ["y"], to=TensorProto.FLOAT16),
    ]
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1])]
    graph = helper.make_graph(nodes, "toy_fp16_cast", inputs, outputs)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21)],
        producer_name="raven-vlm-m0-toy",
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))




def build_ml_cpu_only_graph(path: Path) -> None:
    """Tiny ai.onnx.ml Scaler graph (no CUDA kernel) used to test strict-EP fallback."""
    node = helper.make_node(
        "Scaler",
        inputs=["x"],
        outputs=["y"],
        domain="ai.onnx.ml",
        offset=[0.0],
        scale=[1.0],
    )
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])]
    graph = helper.make_graph([node], "toy_ml_cpu_only", inputs, outputs)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("ai.onnx.ml", 1)],
        producer_name="raven-vlm-m0-toy",
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    embed = OUT_DIR / "toy_embed.onnx"
    decoder = OUT_DIR / "toy_decoder.onnx"
    combined = OUT_DIR / "toy_combined_b.onnx"
    fp16 = OUT_DIR / "toy_fp16_cast.onnx"
    ml_cpu_only = OUT_DIR / "toy_ml_cpu_only.onnx"
    build_embed_graph(embed)
    build_decoder_graph(decoder, "toy_decoder", with_embed=False)
    build_decoder_graph(combined, "toy_combined_b", with_embed=True)
    build_fp16_cast_graph(fp16)
    build_ml_cpu_only_graph(ml_cpu_only)

    def io_info(p: Path):
        m = onnx.load(str(p))
        g = m.graph
        return {
            "path": str(p),
            "bytes": p.stat().st_size,
            "inputs": [
                {
                    "name": i.name,
                    "elem_type": i.type.tensor_type.elem_type,
                    "shape": [
                        d.dim_param if d.dim_param else d.dim_value
                        for d in i.type.tensor_type.shape.dim
                    ],
                }
                for i in g.input
            ],
            "outputs": [
                {
                    "name": o.name,
                    "elem_type": o.type.tensor_type.elem_type,
                    "shape": [
                        d.dim_param if d.dim_param else d.dim_value
                        for d in o.type.tensor_type.shape.dim
                    ],
                }
                for o in g.output
            ],
        }

    info = {
        "hidden": H,
        "num_layers": NUM_LAYERS,
        "vocab": VOCAB,
        "image_token_id": IMAGE_TOKEN_ID,
        "models": {
            "embed": io_info(embed),
            "decoder": io_info(decoder),
            "combined_b": io_info(combined),
            "fp16_cast": io_info(fp16),
            "ml_cpu_only": io_info(ml_cpu_only),
        },
    }
    (OUT_DIR / "toy_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = []
    for key in ["embed", "decoder", "combined_b", "fp16_cast", "ml_cpu_only"]:
        m = info["models"][key]
        lines.append(f"[{key}] {m['path']}")
        for io in ["inputs", "outputs"]:
            lines.append(f"  {io} ({len(m[io])}):")
            for x in m[io]:
                lines.append(f"    {x['name']} elem={x['elem_type']} shape={x['shape']}")
    (OUT_DIR / "toy_names.txt").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"out_dir": str(OUT_DIR), "models": {k: {"bytes": v["bytes"], "n_inputs": len(v["inputs"]), "n_outputs": len(v["outputs"])} for k, v in info["models"].items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
