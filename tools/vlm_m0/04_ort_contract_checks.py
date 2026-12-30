"""M0: ORT 1.32 contract checks on toy graphs (CPU wheel in venv).

Checks:
  * dynamic sequence length S (prefill 110 -> decode 1)
  * capacity-sized past/present KV [B, H, capacity, D] with past_seq_len and
    capacity-sized attention_mask (prefill capacity=128, decode logical=111)
  * zero-row image_features [0, H] through Gather+ScatterND (plan A and plan B)
  * plan A vs plan B numerical equivalence
  * FP16 output metadata/runtimes
  * timing of session load / first run / warm run

CUDA13 GPU DLL checks are run separately via the temporary Go probe
(ort/vlm_m0_probe_test.go -> go_ort_probe.json); this script covers CPU.
Output: <RAVEN_VLM_M0_OUT or ../_vlm_m0/output>/toy_ort_contract.json
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("RAVEN_VLM_M0_MODELS", str(REPO.parent / "_vlm_m0" / "models")))
OUT_DIR = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(REPO.parent / "_vlm_m0" / "output")))

H = 8
NUM_LAYERS = 28
HEADS = 1
VOCAB = 32
IMAGE_TOKEN_ID = 7


def next_pow2(n: int) -> int:
    cap = 1
    while cap < n:
        cap *= 2
    return cap


def make_inputs_prefill(with_embed: bool, n_image_tokens: int = 77, seq_len: int = 110):
    rng = np.random.default_rng(777)
    ids = rng.integers(0, 6, size=(1, seq_len), dtype=np.int64)
    # Put image tokens at the start; in the real prompt they are contiguous.
    if n_image_tokens:
        ids[0, :n_image_tokens] = IMAGE_TOKEN_ID
    img = rng.standard_normal((n_image_tokens, H)).astype(np.float32) * 0.1
    deep = [np.zeros((1, seq_len, H), dtype=np.float32) for _ in range(3)]
    for k in range(3):
        deep[k][0, 5:10, :] = 0.001 * (k + 1)
    pos = np.zeros((3, 1, seq_len), dtype=np.int64)
    for d in range(3):
        pos[d, 0, :] = np.arange(seq_len)
    cap = next_pow2(max(1, seq_len))
    attention_mask = np.zeros((1, cap), dtype=np.int64)
    attention_mask[:, :seq_len] = 1
    past = {}
    for i in range(NUM_LAYERS):
        past[f"past_key_values.{i}.key"] = np.zeros((1, HEADS, cap, H), dtype=np.float32)
        past[f"past_key_values.{i}.value"] = np.zeros((1, HEADS, cap, H), dtype=np.float32)
    feeds = {}
    if with_embed:
        feeds["input_ids"] = ids
        feeds["image_features"] = img
    else:
        # Build inputs_embeds deterministically from the same table used by the
        # embedded graph (seed 20261222, shape [32, 8]).
        table_rng = np.random.default_rng(20261222)
        table = table_rng.standard_normal((VOCAB, H)).astype(np.float32) * 0.02
        emb = table[ids[0]].copy()
        mask = ids[0] == IMAGE_TOKEN_ID
        if n_image_tokens:
            emb[mask] = img
        feeds["inputs_embeds"] = emb[None, ...]
    feeds["attention_mask"] = attention_mask
    feeds["position_ids"] = pos
    feeds["past_seq_len"] = np.array([0], dtype=np.int64)
    for k in range(3):
        feeds[f"deepstack_{k}"] = deep[k]
    feeds.update(past)
    return feeds, ids, img, pos, deep


def make_decode_inputs(with_embed: bool, past_out: dict, next_id: int = 5, cap: int | None = None):
    seq_len = 1
    past_len = 110
    total = past_len + seq_len
    if cap is None:
        cap = int(past_out["present_key_values.0.key"].shape[2])
    if cap < total:
        raise RuntimeError(f"capacity {cap} < logical total {total}")
    ids = np.array([[next_id]], dtype=np.int64)
    img = np.zeros((0, H), dtype=np.float32)
    deep = [np.zeros((1, 1, H), dtype=np.float32) for _ in range(3)]
    pos = np.full((3, 1, 1), 110, dtype=np.int64)
    feeds = {}
    if with_embed:
        feeds["input_ids"] = ids
        feeds["image_features"] = img
    else:
        table_rng = np.random.default_rng(20261222)
        table = table_rng.standard_normal((VOCAB, H)).astype(np.float32) * 0.02
        feeds["inputs_embeds"] = table[ids[0]][None, ...]
    attn = np.zeros((1, cap), dtype=np.int64)
    attn[:, :total] = 1
    feeds["attention_mask"] = attn
    feeds["position_ids"] = pos
    feeds["past_seq_len"] = np.array([past_len], dtype=np.int64)
    for k in range(3):
        feeds[f"deepstack_{k}"] = deep[k]
    for i in range(NUM_LAYERS):
        feeds[f"past_key_values.{i}.key"] = past_out[f"present_key_values.{i}.key"]
        feeds[f"past_key_values.{i}.value"] = past_out[f"present_key_values.{i}.value"]
    return feeds, total


def timed_run(sess, feeds, warmup=2, iters=5):
    for _ in range(warmup):
        outs = sess.run(None, feeds)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        outs = sess.run(None, feeds)
        times.append((time.perf_counter() - t0) * 1000.0)
    return outs, {"median_ms": float(np.median(times)), "min_ms": float(np.min(times)), "max_ms": float(np.max(times))}


def make_session(path: Path, providers):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
    load_ms = (time.perf_counter() - t0) * 1000.0
    return sess, load_ms


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    avail = ort.get_available_providers()
    result = {
        "ort_version": ort.__version__,
        "available_providers": avail,
        "python": __import__("sys").version.split()[0],
        "checks": {},
        "errors": [],
    }

    embed_p = MODELS / "toy_embed.onnx"
    decoder_p = MODELS / "toy_decoder.onnx"
    combined_p = MODELS / "toy_combined_b.onnx"
    fp16_p = MODELS / "toy_fp16_cast.onnx"

    # --- Session creation ---
    sess_embed, load_embed = make_session(embed_p, ["CPUExecutionProvider"])
    sess_dec, load_dec = make_session(decoder_p, ["CPUExecutionProvider"])
    sess_comb, load_comb = make_session(combined_p, ["CPUExecutionProvider"])
    sess_fp16, load_fp16 = make_session(fp16_p, ["CPUExecutionProvider"])
    result["session_load_ms"] = {
        "embed": load_embed,
        "decoder": load_dec,
        "combined_b": load_comb,
        "fp16_cast": load_fp16,
    }
    result["session_io"] = {
        "embed_inputs": [i.name for i in sess_embed.get_inputs()],
        "decoder_n_inputs": len(sess_dec.get_inputs()),
        "decoder_n_outputs": len(sess_dec.get_outputs()),
        "combined_n_inputs": len(sess_comb.get_inputs()),
        "combined_n_outputs": len(sess_comb.get_outputs()),
        "combined_providers": sess_comb.get_providers(),
    }

    # --- Embed: prefill with 77 image rows ---
    feeds_embed, ids, img, pos, deep = make_inputs_prefill(True)
    out_embed = sess_embed.run(None, {"input_ids": ids, "image_features": img})[0]
    expected = None
    table_rng = np.random.default_rng(20261222)
    table = table_rng.standard_normal((VOCAB, H)).astype(np.float32) * 0.02
    expected = table[ids[0]].copy()
    expected[ids[0] == IMAGE_TOKEN_ID] = img
    result["checks"]["embed_prefill"] = {
        "output_shape": list(out_embed.shape),
        "max_abs_vs_expected": float(np.max(np.abs(out_embed[0] - expected))),
    }

    # --- Embed: decode with zero-row image_features [0, 8] ---
    ids_dec = np.array([[5]], dtype=np.int64)
    zero_img = np.zeros((0, H), dtype=np.float32)
    try:
        out_embed0 = sess_embed.run(None, {"input_ids": ids_dec, "image_features": zero_img})[0]
        exp0 = table[ids_dec[0]][None, ...]
        result["checks"]["embed_zero_image_rows"] = {
            "ok": True,
            "output_shape": list(out_embed0.shape),
            "max_abs_vs_expected": float(np.max(np.abs(out_embed0 - exp0))),
        }
    except Exception as e:  # noqa: BLE001
        result["checks"]["embed_zero_image_rows"] = {"ok": False, "error": repr(e)}
        result["errors"].append("embed_zero_image_rows: " + repr(e))

    # --- Plan A embed -> inputs_embeds ---
    out_embed_pf = sess_embed.run(None, {"input_ids": ids, "image_features": img})[0]
    feeds_dec, ids2, img2, pos2, deep2 = make_inputs_prefill(False)
    feeds_dec["inputs_embeds"] = out_embed_pf
    try:
        outs_pf = sess_dec.run(None, feeds_dec)
        names_pf = [o.name for o in sess_dec.get_outputs()]
        res_pf = dict(zip(names_pf, outs_pf))
        present_shapes = [list(res_pf[f"present_key_values.{i}.key"].shape) for i in range(NUM_LAYERS)]
        result["checks"]["decoder_prefill_zero_past"] = {
            "ok": True,
            "logits_shape": list(res_pf["logits"].shape),
            "hidden_shape": list(res_pf["hidden_last_pre_norm"].shape),
            "present_shape_layer0": present_shapes[0],
            "present_shapes_all_same": all(s == present_shapes[0] for s in present_shapes),
            "logits_finite": bool(np.isfinite(res_pf["logits"]).all()),
            "hidden_finite": bool(np.isfinite(res_pf["hidden_last_pre_norm"]).all()),
            "logits_min": float(res_pf["logits"].min()),
            "logits_max": float(res_pf["logits"].max()),
            "hidden_min": float(res_pf["hidden_last_pre_norm"].min()),
            "hidden_max": float(res_pf["hidden_last_pre_norm"].max()),
        }
        # warm timing
        _, t_pf = timed_run(sess_dec, feeds_dec)
        result["checks"]["decoder_prefill_zero_past"]["timing_ms"] = t_pf

        # --- Decode with P=110, S=1 ---
        feeds_decode, total = make_decode_inputs(False, res_pf)
        outs_d1 = sess_dec.run(None, feeds_decode)
        res_d1 = dict(zip([o.name for o in sess_dec.get_outputs()], outs_d1))
        _, t_d1 = timed_run(sess_dec, feeds_decode)
        result["checks"]["decoder_decode_past110"] = {
            "ok": True,
            "logits_shape": list(res_d1["logits"].shape),
            "present_shape_layer0": list(res_d1["present_key_values.0.key"].shape),
            "present_total_len": int(res_d1["present_key_values.0.key"].shape[2]),
            "logits_finite": bool(np.isfinite(res_d1["logits"]).all()),
            "timing_ms": t_d1,
        }
        # decode from an all-zero capacity=1 KV buffer, past_seq_len=0, S=1
        feeds_zero = {}
        for k, v in feeds_dec.items():
            if k.startswith("past_key_values"):
                feeds_zero[k] = np.zeros((1, HEADS, 1, H), dtype=np.float32)
            elif k == "attention_mask":
                feeds_zero[k] = np.ones((1, 1), dtype=np.int64)
            elif k == "past_seq_len":
                feeds_zero[k] = np.array([0], dtype=np.int64)
            elif k == "position_ids":
                feeds_zero[k] = np.zeros((3, 1, 1), dtype=np.int64)
            elif k.startswith("deepstack_"):
                feeds_zero[k] = np.zeros((1, 1, H), dtype=np.float32)
            elif k == "inputs_embeds":
                feeds_zero[k] = feeds_dec[k][:, :1, :]
        outs_zero = sess_dec.run(None, feeds_zero)
        res_zero = dict(zip([o.name for o in sess_dec.get_outputs()], outs_zero))
        result["checks"]["decoder_decode_zero_past"] = {
            "ok": True,
            "logits_shape": list(res_zero["logits"].shape),
            "present_shape_layer0": list(res_zero["present_key_values.0.key"].shape),
            "logits_finite": bool(np.isfinite(res_zero["logits"]).all()),
        }
    except Exception as e:  # noqa: BLE001
        result["checks"]["decoder_plan_a"] = {"ok": False, "error": repr(e)}
        result["errors"].append("decoder_plan_a: " + repr(e))

    # --- Plan B: embedding inside decoder ---
    try:
        feeds_comb, _, _, _, _ = make_inputs_prefill(True)
        outs_comb = sess_comb.run(None, feeds_comb)
        res_comb = dict(zip([o.name for o in sess_comb.get_outputs()], outs_comb))
        _, t_comb = timed_run(sess_comb, feeds_comb)
        result["checks"]["combined_b_prefill"] = {
            "ok": True,
            "logits_shape": list(res_comb["logits"].shape),
            "present_shape_layer0": list(res_comb["present_key_values.0.key"].shape),
            "timing_ms": t_comb,
        }
        # Compare plan A vs B
        if "res_pf" in locals():
            diff_logits = np.max(np.abs(res_comb["logits"] - res_pf["logits"]))
            diff_hidden = np.max(np.abs(res_comb["hidden_last_pre_norm"] - res_pf["hidden_last_pre_norm"]))
            diff_k = np.max(np.abs(res_comb["present_key_values.0.key"] - res_pf["present_key_values.0.key"]))
            result["checks"]["combined_vs_plan_a_prefill"] = {
                "max_abs_logits": float(diff_logits),
                "max_abs_hidden": float(diff_hidden),
                "max_abs_k0": float(diff_k),
                "allclose_1e-5": bool(np.allclose(res_comb["logits"], res_pf["logits"], atol=1e-5, rtol=1e-5)),
            }
        # Plan B decode with zero image rows
        comb_cap = int(res_comb["present_key_values.0.key"].shape[2])
        comb_attn = np.zeros((1, comb_cap), dtype=np.int64)
        comb_attn[:, :111] = 1
        feeds_comb_dec = {
            "input_ids": np.array([[5]], dtype=np.int64),
            "image_features": np.zeros((0, H), dtype=np.float32),
            "attention_mask": comb_attn,
            "position_ids": np.full((3, 1, 1), 110, dtype=np.int64),
            "past_seq_len": np.array([110], dtype=np.int64),
            "deepstack_0": np.zeros((1, 1, H), dtype=np.float32),
            "deepstack_1": np.zeros((1, 1, H), dtype=np.float32),
            "deepstack_2": np.zeros((1, 1, H), dtype=np.float32),
        }
        for i in range(NUM_LAYERS):
            feeds_comb_dec[f"past_key_values.{i}.key"] = res_comb[f"present_key_values.{i}.key"]
            feeds_comb_dec[f"past_key_values.{i}.value"] = res_comb[f"present_key_values.{i}.value"]
        try:
            outs_comb_dec = sess_comb.run(None, feeds_comb_dec)
            res_comb_dec = dict(zip([o.name for o in sess_comb.get_outputs()], outs_comb_dec))
            _, t_comb_dec = timed_run(sess_comb, feeds_comb_dec)
            result["checks"]["combined_b_decode_zero_image_rows"] = {
                "ok": True,
                "logits_shape": list(res_comb_dec["logits"].shape),
                "present_shape_layer0": list(res_comb_dec["present_key_values.0.key"].shape),
                "timing_ms": t_comb_dec,
            }
        except Exception as e:  # noqa: BLE001
            result["checks"]["combined_b_decode_zero_image_rows"] = {"ok": False, "error": repr(e)}
            result["errors"].append("combined_b_decode_zero_image_rows: " + repr(e))
    except Exception as e:  # noqa: BLE001
        result["checks"]["combined_b_prefill"] = {"ok": False, "error": repr(e)}
        result["errors"].append("combined_b_prefill: " + repr(e))

    # --- FP16 cast output ---
    try:
        y = sess_fp16.run(None, {"x": np.array([1.5], dtype=np.float32)})[0]
        result["checks"]["fp16_cast"] = {
            "dtype": str(y.dtype),
            "shape": list(y.shape),
            "value": float(y[0]),
            "output_meta": [{"name": o.name, "type": o.type, "shape": o.shape} for o in sess_fp16.get_outputs()],
        }
    except Exception as e:  # noqa: BLE001
        result["checks"]["fp16_cast"] = {"ok": False, "error": repr(e)}
        result["errors"].append("fp16_cast: " + repr(e))

    (OUT_DIR / "toy_ort_contract.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
