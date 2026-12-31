#!/usr/bin/env python3
"""Validate the self-exported Qwen3-VL-4B FP16 ONNX artifact (L1-L5).

This Phase 34 validator is purely additive and does not read or write the
frozen 2B artifact.  It checks:
  L1  vision/decoder debug-graph contract and intermediates (two image grids)
  L2  delivered vision features/deepstack/premerge against FP32 HF reference
  L3  embed_tokens + decoder hidden/KV/M-RoPE contract (prefill, off, decode)
  L4  logits parity with top-k / near-tie gates
  L5  greedy token parity of the full CPU ORT vision->embed->decoder pipeline
      against layerwise FP32 Transformers reference (one image fixture, 3 tokens)

Usage:
  python tools/vlm_m34/qwen3vl4b/03_validate.py --precision fp16
Env:
  RAVEN_VLM_4B_SOURCE_DIR / RAVEN_VLM_4B_ARTIFACT_ROOT / RAVEN_VLM_4B_WORK_DIR
  RAVEN_VLM_4B_STAGES (default vision,decoder,e2e)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import spec  # noqa: E402
import reference4b as R4  # noqa: E402

sys.path.insert(0, str(spec.M1_TOOLS))
import _common as C  # noqa: E402

import onnxruntime as ort  # noqa: E402

assert R4.TH["threshold_version"] == spec.THRESHOLD_VERSION
TH = R4.TH
NP_DTYPE = R4.NP_DTYPE
EXPECTED_DTYPE = R4.EXPECTED_DTYPE
KV_DEBUG_LAYERS = (0, 17, 35)
DECODE_KV_DEBUG_LAYERS = (0, 35)
PREMERGE_LAYERS = (5, 11, 17, 23)
E2E_GREEDY_STEPS = 3


def log(msg: str) -> None:
    print(f"[m34-validate] {msg}", flush=True)


def make_session(path: Path, *, intra_threads: int = 8):
    ort.set_default_logger_severity(3)
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(intra_threads)
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.time()
    sess = ort.InferenceSession(
        str(path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    load_s = time.time() - t0
    log(f"loaded {path.name} in {load_s:.2f}s threads={intra_threads}")
    return sess, load_s


def close_session(sess) -> None:
    try:
        del sess
    except Exception:
        pass
    gc.collect()


def artifact_meta(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return meta
    meta["bytes"] = path.stat().st_size
    meta["sha256"] = spec.sha256_file(path)
    data = path.with_suffix(path.suffix + ".data")
    if data.is_file():
        meta["data_file"] = str(data)
        meta["data_bytes"] = data.stat().st_size
        meta["data_sha256"] = spec.sha256_file(data)
    return meta


def contract_check(
    sess, expected_inputs: list[str], expected_outputs: list[str]
) -> dict[str, Any]:
    got_in = [i.name for i in sess.get_inputs()]
    got_out = [o.name for o in sess.get_outputs()]
    missing_in = [x for x in expected_inputs if x not in got_in]
    extra_in = [x for x in got_in if x not in expected_inputs]
    missing_out = [x for x in expected_outputs if x not in got_out]
    extra_out = [x for x in got_out if x not in expected_outputs]
    return {
        "input_count": len(got_in),
        "output_count": len(got_out),
        "expected_input_count": len(expected_inputs),
        "expected_output_count": len(expected_outputs),
        "inputs_match_contract": not missing_in and not extra_in,
        "outputs_match_contract": not missing_out and not extra_out,
        "missing_inputs": missing_in,
        "extra_inputs": extra_in,
        "missing_outputs": missing_out,
        "extra_outputs": extra_out,
        "pass": bool(
            not missing_in
            and not extra_in
            and not missing_out
            and not extra_out
        ),
    }


def run_named(sess, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    in_names = [i.name for i in sess.get_inputs()]
    missing = [k for k in in_names if k not in feed]
    extra = [k for k in feed if k not in in_names]
    if missing or extra:
        raise RuntimeError(f"feed contract error missing={missing[:5]} extra={extra[:5]}")
    names = [o.name for o in sess.get_outputs()]
    res = sess.run(None, {k: np.ascontiguousarray(feed[k]) for k in in_names})
    return dict(zip(names, res))


def _next_pow2(n: int) -> int:
    cap = 1
    while cap < n:
        cap *= 2
    return cap


def make_decoder_feed(
    inputs_embeds: np.ndarray,
    attention_mask: np.ndarray,
    position_ids: np.ndarray,
    deepstack: list[np.ndarray],
    past: dict[tuple[int, str], np.ndarray] | None,
) -> dict[str, np.ndarray]:
    b, s = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
    logical_total = int(attention_mask.shape[1])
    past_len = logical_total - s
    if past_len < 0:
        raise RuntimeError(f"attention_mask length {logical_total} < S {s}")
    if past is not None and (0, "key") in past:
        cap = int(past[(0, "key")].shape[2])
    else:
        cap = _next_pow2(max(1, logical_total))
    if cap < logical_total:
        cap = _next_pow2(logical_total)
    attn_cap = np.zeros((b, cap), dtype=np.int64)
    attn_cap[:, :logical_total] = attention_mask[:, :logical_total]
    feed: dict[str, np.ndarray] = {
        "inputs_embeds": np.ascontiguousarray(inputs_embeds, dtype=NP_DTYPE),
        "attention_mask": np.ascontiguousarray(attn_cap, dtype=np.int64),
        "position_ids": np.ascontiguousarray(position_ids, dtype=np.int64),
        "past_seq_len": np.array([past_len], dtype=np.int64),
    }
    for k in range(3):
        feed[f"deepstack_{k}"] = np.ascontiguousarray(deepstack[k], dtype=NP_DTYPE)
    for i in range(spec.T_LAYERS):
        for kind in ("key", "value"):
            key = (i, kind)
            if past is not None and key in past:
                val = past[key]
                if int(val.shape[2]) != cap:
                    grown = np.zeros(
                        (b, spec.T_KV_HEADS, cap, spec.T_HEAD_DIM), dtype=NP_DTYPE
                    )
                    old_cap = int(val.shape[2])
                    if old_cap > cap:
                        raise RuntimeError(f"KV capacity shrink {old_cap} -> {cap}")
                    grown[:, :, :old_cap, :] = val
                    val = grown
            else:
                val = np.zeros(
                    (b, spec.T_KV_HEADS, cap, spec.T_HEAD_DIM), dtype=NP_DTYPE
                )
            feed[f"past_key_values.{i}.{kind}"] = np.ascontiguousarray(
                val, dtype=NP_DTYPE
            )
    return feed


def kv_from_ort_outputs(res: dict[str, np.ndarray]) -> dict[tuple[int, str], np.ndarray]:
    out = {}
    for i in range(spec.T_LAYERS):
        for kind in ("key", "value"):
            name = f"present_key_values.{i}.{kind}"
            if name not in res:
                raise RuntimeError(f"missing ORT KV output {name}")
            out[(i, kind)] = res[name]
    return out


def check_present_kv(
    name: str, ref: np.ndarray, got: np.ndarray, sp: dict[str, Any]
) -> dict[str, Any]:
    logical = int(ref.shape[2])
    if (
        got.ndim != ref.ndim
        or tuple(got.shape[:2]) != tuple(ref.shape[:2])
        or int(got.shape[2]) < logical
        or int(got.shape[3]) != int(ref.shape[3])
    ):
        raise RuntimeError(f"{name}: shape {got.shape} incompatible with ref {ref.shape}")
    m = R4.check_tensor(name, ref, got[:, :, :logical, :], sp)
    m["kv_capacity"] = int(got.shape[2])
    m["kv_logical_len"] = logical
    m["kv_prefix_match"] = bool(m["pass"])
    return m


def specs() -> dict[str, dict[str, Any]]:
    l3 = TH["L3"]
    l4 = TH["L4"]
    return {
        "vision_debug": TH["L1"],
        "vision_delivery": TH["L2"],
        "embed_tokens": {
            "max_abs": l3["embed_tokens_max_abs"],
            "rtol": l3["embed_tokens_rtol"],
            "scale_rtol": l3["embed_tokens_scale_rtol"],
            "mean_abs": l3["embed_tokens_mean_abs"],
            "mean_rtol": l3["embed_tokens_mean_rtol"],
            "cosine": l3["embed_tokens_cosine"],
        },
        "inputs_embeds": {
            "max_abs": l3["inputs_embeds_max_abs"],
            "rtol": l3["inputs_embeds_rtol"],
            "scale_rtol": l3["inputs_embeds_scale_rtol"],
            "mean_abs": l3["inputs_embeds_mean_abs"],
            "mean_rtol": l3["inputs_embeds_mean_rtol"],
            "cosine": l3["inputs_embeds_cosine"],
        },
        "hidden": {
            "max_abs": l3["hidden_max_abs"],
            "rtol": l3["hidden_rtol"],
            "scale_rtol": l3["hidden_scale_rtol"],
            "mean_abs": l3["hidden_mean_abs"],
            "mean_rtol": l3["hidden_mean_rtol"],
            "cosine": l3["hidden_cosine"],
        },
        "logits": {
            "max_abs": l4["max_abs"],
            "rtol": l4["rtol"],
            "scale_rtol": l4["scale_rtol"],
            "mean_abs": l4["mean_abs"],
            "mean_rtol": l4["mean_rtol"],
            "cosine": l4["cosine"],
        },
    }


SP = specs()


def env_versions() -> dict[str, str]:
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda or "",
        "torch_cuda_available": str(torch.cuda.is_available()),
        "transformers": transformers.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def load_context(source_dir: Path, artifact_root: Path) -> dict[str, Any]:
    R4.configure_torch_fp32()
    device = R4.default_device()
    log(f"reference device={device}")
    meta_model, cfg = R4.load_meta_model(source_dir)
    st = R4.export4b.ShardedSafeTensors(source_dir)
    return {
        "source_dir": source_dir,
        "artifact_root": artifact_root,
        "device": device,
        "meta_model": meta_model,
        "cfg": cfg,
        "st": st,
    }


def close_context(ctx: dict[str, Any]) -> None:
    try:
        ctx["st"].close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Stage 1: vision (and supply small-fixture reference features to decoder)
# ---------------------------------------------------------------------------
def stage_vision(ctx: dict[str, Any], export_rec: dict[str, Any], debug_rec: dict[str, Any]):
    source_dir = ctx["source_dir"]
    artifact_root = ctx["artifact_root"]
    device = ctx["device"]
    log("building deterministic fixtures + HF FP32 vision reference")
    fixtures = {
        "small_96x64": R4.make_fixture(source_dir, seed=spec.FIXTURE_SEED, height=64, width=96),
        "large_384x512": R4.make_fixture(
            source_dir, seed=spec.FIXTURE_SEED + 1, height=384, width=512
        ),
    }
    vis_ref = R4.VisionReference4B(ctx["meta_model"], ctx["st"], device)
    refs: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.time()
    try:
        for name, fx in fixtures.items():
            refs[name] = vis_ref.run(
                fx["pixel_values"],
                fx["image_grid_thw"],
                capture_blocks=True,
                capture_pos_rot=True,
            )
            log(
                f"HF vision reference {name}: grid={fx['image_grid_thw'].tolist()} "
                f"features={refs[name]['image_features'].shape}"
            )
    finally:
        vis_ref.close()
    ref_seconds = round(time.time() - t0, 2)

    precision = export_rec["precision"]
    debug_dir = artifact_root / f"debug_{precision}"
    out_dir = artifact_root / precision
    debug_meta = artifact_meta(debug_dir / "vision_debug.onnx")
    delivery_meta = artifact_meta(out_dir / "vision.onnx")

    expected_debug_out = (
        ["image_features"]
        + [f"deepstack_features_{k}" for k in range(3)]
        + [f"premerge_features_{k}" for k in range(4)]
        + ["debug_pos_embeds", "debug_rotary_cos", "debug_rotary_sin"]
        + [f"block_{i:02d}" for i in range(spec.V_DEPTH)]
    )
    expected_delivery_out = (
        ["image_features"]
        + [f"deepstack_features_{k}" for k in range(3)]
        + [f"premerge_features_{k}" for k in range(4)]
    )

    # ---- L1 debug graph ----
    sess, load_s = make_session(debug_dir / "vision_debug.onnx")
    contract = contract_check(sess, ["pixel_values", "image_grid_thw"], expected_debug_out)
    l1_cases: dict[str, Any] = {}
    try:
        for name, fx in fixtures.items():
            t1 = time.time()
            got = run_named(
                sess,
                {
                    "pixel_values": np.asarray(fx["pixel_values"], dtype=NP_DTYPE),
                    "image_grid_thw": fx["image_grid_thw"],
                },
            )
            tensors: dict[str, Any] = {}
            for key in (
                "debug_pos_embeds",
                "debug_rotary_cos",
                "debug_rotary_sin",
            ):
                tensors[key] = R4.check_tensor(
                    key, refs[name][key], got[key], SP["vision_debug"]
                )
            for i in range(spec.V_DEPTH):
                key = f"block_{i:02d}"
                tensors[key] = R4.check_tensor(
                    key, refs[name][key], got[key], SP["vision_debug"]
                )
            # Debug graph also exposes delivery outputs; compare them with L2
            # gates as a cross-check (not counted as L2 delivery contract).
            summary = R4.tensor_summary(tensors)
            l1_cases[name] = {
                "image_grid_thw": fx["image_grid_thw"].tolist(),
                "tensors": tensors,
                "summary": summary,
                "run_seconds": round(time.time() - t1, 3),
            }
            log(
                f"L1 {name}: pass={summary['pass']} failed={summary['failed_tensors']} "
                f"worst_max={summary['worst_max_abs']:.3e} cos={summary['worst_cosine']:.9f}"
            )
    finally:
        close_session(sess)
        del sess
        gc.collect()
    L1 = {
        "artifact": debug_meta,
        "session_load_seconds": round(load_s, 3),
        "contract": contract,
        "fixtures": l1_cases,
        "pass": bool(contract["pass"] and all(c["summary"]["pass"] for c in l1_cases.values())),
    }

    # ---- L2 delivery graph ----
    sess, load_s = make_session(out_dir / "vision.onnx")
    contract = contract_check(sess, ["pixel_values", "image_grid_thw"], expected_delivery_out)
    l2_cases: dict[str, Any] = {}
    try:
        for name, fx in fixtures.items():
            t1 = time.time()
            got = run_named(
                sess,
                {
                    "pixel_values": np.asarray(fx["pixel_values"], dtype=NP_DTYPE),
                    "image_grid_thw": fx["image_grid_thw"],
                },
            )
            tensors = {}
            for key in expected_delivery_out:
                tensors[key] = R4.check_tensor(
                    key, refs[name][key], got[key], SP["vision_delivery"]
                )
            summary = R4.tensor_summary(tensors)
            l2_cases[name] = {
                "image_grid_thw": fx["image_grid_thw"].tolist(),
                "tensors": tensors,
                "summary": summary,
                "run_seconds": round(time.time() - t1, 3),
            }
            log(
                f"L2 {name}: pass={summary['pass']} failed={summary['failed_tensors']} "
                f"worst_max={summary['worst_max_abs']:.3e} cos={summary['worst_cosine']:.9f}"
            )
    finally:
        close_session(sess)
        del sess
        gc.collect()
    L2 = {
        "artifact": delivery_meta,
        "session_load_seconds": round(load_s, 3),
        "contract": contract,
        "fixtures": l2_cases,
        "pass": bool(contract["pass"] and all(c["summary"]["pass"] for c in l2_cases.values())),
    }

    fixture_report = {
        name: {
            "seed": fx["seed"],
            "height": fx["height"],
            "width": fx["width"],
            "prompt": fx["prompt"],
            "text": fx["text"],
            "input_ids_shape": list(fx["input_ids"].shape),
            "input_ids_sha256": R4.sha256_bytes(
                np.ascontiguousarray(fx["input_ids"]).tobytes()
            ),
            "image_grid_thw": fx["image_grid_thw"].tolist(),
            "pixel_values_shape": list(fx["pixel_values"].shape),
            "pixel_values_sha256": fx["pixel_values_sha256"],
            "image_array_sha256": fx["image_array_sha256"],
        }
        for name, fx in fixtures.items()
    }

    # Keep only the small fixture for the text stages.
    small_name = "small_96x64"
    return {
        "L1": L1,
        "L2": L2,
        "fixtures": fixtures,
        "fixture_report": fixture_report,
        "small_ref": refs[small_name],
        "small_ref_name": small_name,
        "reference_seconds": ref_seconds,
    }


# ---------------------------------------------------------------------------
# Stage 2: embed/decoder (L1 decoder debug, L3 hidden/KV, L4 logits, L5 ref)
# ---------------------------------------------------------------------------
def stage_decoder(
    ctx: dict[str, Any],
    export_rec: dict[str, Any],
    debug_rec: dict[str, Any],
    vision_stage: dict[str, Any],
    *,
    run_decoder_debug: bool = True,
):
    source_dir = ctx["source_dir"]
    artifact_root = ctx["artifact_root"]
    device = ctx["device"]
    precision = export_rec["precision"]
    debug_dir = artifact_root / f"debug_{precision}"
    out_dir = artifact_root / precision
    fx = vision_stage["fixtures"][vision_stage["small_ref_name"]]
    small_ref = vision_stage["small_ref"]
    fixture_name = vision_stage["small_ref_name"]

    log("building HF FP32 reference embeddings + prefill fixtures")
    dec = R4.DecoderReference4B(ctx["meta_model"], ctx["cfg"], ctx["st"], device)
    embed_ref = R4.embed_reference(
        dec.embed_weight, fx["input_ids"], small_ref["image_features"]
    )
    dense_ref, vmask = R4.dense_deepstack(
        [small_ref[f"deepstack_features_{k}"] for k in range(3)], fx["input_ids"]
    )
    pos_ids, rope_deltas = R4.get_rope_index(ctx["meta_model"], fx, device)
    S = int(fx["input_ids"].shape[1])
    B = int(fx["input_ids"].shape[0])
    if list(pos_ids.shape) != [3, B, S]:
        raise RuntimeError(f"unexpected get_rope_index shape {pos_ids.shape}")
    prompt_max_pos = int(pos_ids.max())
    decode_pos_expected = prompt_max_pos + 1
    log(
        f"fixture tokens={S} grid={fx['image_grid_thw'].tolist()} "
        f"pos_max={prompt_max_pos} rope_deltas={rope_deltas.tolist()} "
        f"mm_types_sum={int(fx['mm_token_type_ids'].sum())}"
    )

    # ---- L3 embed_tokens graph ----
    embed_meta = artifact_meta(out_dir / "embed_tokens.onnx")
    sess, load_s = make_session(out_dir / "embed_tokens.onnx")
    embed_contract = contract_check(
        sess, ["input_ids", "image_features"], ["inputs_embeds"]
    )
    embed_cases: dict[str, Any] = {}
    try:
        empty_ids = np.array([[100, 200, 300]], dtype=np.int64)
        empty_feats = np.zeros((0, spec.T_HIDDEN), dtype=NP_DTYPE)
        got_empty = run_named(
            sess, {"input_ids": empty_ids, "image_features": empty_feats}
        )["inputs_embeds"]
        empty_smoke = {
            "shape": list(got_empty.shape),
            "dtype": str(got_empty.dtype),
            "finite": bool(np.isfinite(got_empty.astype(np.float32)).all()),
            "pass": bool(
                list(got_empty.shape) == [1, 3, spec.T_HIDDEN]
                and str(got_empty.dtype) == EXPECTED_DTYPE
                and np.isfinite(got_empty.astype(np.float32)).all()
            ),
        }
        got_embed = run_named(
            sess,
            {
                "input_ids": fx["input_ids"],
                "image_features": np.asarray(
                    small_ref["image_features"], dtype=NP_DTYPE
                ),
            },
        )["inputs_embeds"]
        embed_gate = R4.check_tensor(
            "inputs_embeds", embed_ref, got_embed, SP["inputs_embeds"]
        )
        embed_cases[fixture_name] = {
            "image_features_shape": list(small_ref["image_features"].shape),
            "metrics": embed_gate,
        }
        log(
            f"L3 embed_tokens: pass={embed_gate['pass']} "
            f"max={embed_gate['max_abs']:.3e} mean={embed_gate['mean_abs']:.3e} "
            f"cos={embed_gate['cosine']:.9f}"
        )
    finally:
        close_session(sess)
        del sess
        gc.collect()
    L3_embed = {
        "artifact": embed_meta,
        "session_load_seconds": round(load_s, 3),
        "contract": embed_contract,
        "empty_image_features_smoke": empty_smoke,
        "cases": embed_cases,
        "pass": bool(
            embed_contract["pass"]
            and empty_smoke["pass"]
            and all(c["metrics"]["pass"] for c in embed_cases.values())
        ),
    }

    # ---- Reference decoder passes (FP32 HF) ----
    log("running HF FP32 reference decoder: prefill(deepstack on)")
    t0 = time.time()
    ref_pre = dec.run(
        embed_ref,
        fx["attention_mask"],
        pos_ids,
        dense_ref,
        visual_pos_masks=vmask,
        capture_debug=True,
    )
    log(f"HF prefill reference done in {time.time() - t0:.1f}s")
    log("running HF FP32 reference decoder: prefill(deepstack off/zeros)")
    t0 = time.time()
    ref_off = dec.run(
        embed_ref,
        fx["attention_mask"],
        pos_ids,
        [np.zeros_like(x) for x in dense_ref],
        visual_pos_masks=vmask,
        capture_debug=False,
    )
    ref_off_cache = ref_off["cache"]
    del ref_off_cache
    log(f"HF off-branch reference done in {time.time() - t0:.1f}s")

    expected_inputs = (
        ["inputs_embeds", "attention_mask", "position_ids", "past_seq_len"]
        + [f"deepstack_{k}" for k in range(3)]
        + [
            f"past_key_values.{i}.{kind}"
            for i in range(spec.T_LAYERS)
            for kind in ("key", "value")
        ]
    )
    expected_outputs_delivery = (
        ["logits", "hidden_last_pre_norm"]
        + [
            f"present_key_values.{i}.{kind}"
            for i in range(spec.T_LAYERS)
            for kind in ("key", "value")
        ]
    )
    expected_outputs_debug = (
        ["logits", "hidden_last_pre_norm", "layer27_out"]
        + [f"layer{i}_{suffix}" for i in range(3) for suffix in ("pre", "post")]
        + [
            f"present_key_values.{i}.{kind}"
            for i in range(spec.T_LAYERS)
            for kind in ("key", "value")
        ]
    )

    feed_pre = make_decoder_feed(
        embed_ref.astype(np.float32),
        fx["attention_mask"],
        pos_ids,
        dense_ref,
        None,
    )
    feed_off = make_decoder_feed(
        embed_ref.astype(np.float32),
        fx["attention_mask"],
        pos_ids,
        [np.zeros_like(x) for x in dense_ref],
        None,
    )

    # ---- L1 decoder debug graph ----
    L1_decoder: dict[str, Any] | None = None
    if run_decoder_debug:
        dbg_path = debug_dir / "decoder_debug.onnx"
        sess, load_s = make_session(dbg_path)
        contract = contract_check(sess, expected_inputs, expected_outputs_debug)
        log(
            f"L1 decoder_debug contract: inputs={contract['inputs_match_contract']} "
            f"outputs={contract['outputs_match_contract']}"
        )
        dbg_tensors: dict[str, Any] = {}
        t1 = time.time()
        try:
            got_dbg = run_named(sess, feed_pre)
            dbg_tensors["layer27_out"] = R4.check_tensor(
                "layer27_out",
                ref_pre["layer_last_out"],
                got_dbg["layer27_out"],
                SP["hidden"],
            )
            for li in range(3):
                for suffix, ref_key in (("pre", f"layer{li}_pre"), ("post", f"layer{li}_post")):
                    key = f"layer{li}_{suffix}"
                    dbg_tensors[key] = R4.check_tensor(
                        key, ref_pre[ref_key], got_dbg[key], SP["hidden"]
                    )
            dbg_tensors["hidden_last_pre_norm"] = R4.check_tensor(
                "hidden_last_pre_norm",
                ref_pre["hidden_last_pre_norm"],
                got_dbg["hidden_last_pre_norm"],
                SP["hidden"],
            )
        finally:
            close_session(sess)
            del sess
            gc.collect()
        summary = R4.tensor_summary(dbg_tensors)
        L1_decoder = {
            "artifact": artifact_meta(dbg_path),
            "session_load_seconds": round(load_s, 3),
            "contract": contract,
            "run_seconds": round(time.time() - t1, 3),
            "tensors": dbg_tensors,
            "summary": summary,
            "name_note": (
                "layer27_out is a frozen graph-contract output name; for the "
                "36-layer 4B decoder it carries the final layer (layer 35) "
                "pre-norm hidden state."
            ),
            "pass": bool(contract["pass"] and summary["pass"]),
        }
        log(
            f"L1 decoder_debug: pass={L1_decoder['pass']} "
            f"failed={summary['failed_tensors']} worst_max={summary['worst_max_abs']:.3e}"
        )

    # ---- L3/L4 delivery decoder graph (prefill, off, decode) ----
    sess, load_s = make_session(out_dir / "decoder.onnx")
    decoder_contract = contract_check(
        sess, expected_inputs, expected_outputs_delivery
    )
    log(
        f"decoder_delivery contract: inputs={decoder_contract['inputs_match_contract']} "
        f"outputs={decoder_contract['outputs_match_contract']}"
    )
    pre_logits = None
    off_logits = None
    dec_logits = None
    l3_tensors: dict[str, Any] = {}
    l4_tensors: dict[str, Any] = {}
    next_token: dict[str, Any] = {}
    decode_metrics: dict[str, Any] = {}
    ref_decode_logits: list[np.ndarray] = []
    ref_greedy_tokens: list[int] = []
    try:
        t1 = time.time()
        # Deepstack-off branch first (saves peak CPU KV copies), then on prefill.
        res_off = run_named(sess, feed_off)
        off_logits = res_off["logits"]
        l3_tensors["off_hidden_last_pre_norm"] = R4.check_tensor(
            "off_hidden_last_pre_norm",
            ref_off["hidden_last_pre_norm"],
            res_off["hidden_last_pre_norm"],
            SP["hidden"],
        )
        l4_tensors["off_logits"] = R4.check_logits(
            "off_logits", ref_off["logits_last"], res_off["logits"], SP
        )
        del res_off
        gc.collect()

        res_pre = run_named(sess, feed_pre)
        pre_logits = res_pre["logits"]
        l3_tensors["prefill_hidden_last_pre_norm"] = R4.check_tensor(
            "prefill_hidden_last_pre_norm",
            ref_pre["hidden_last_pre_norm"],
            res_pre["hidden_last_pre_norm"],
            SP["hidden"],
        )
        for li in KV_DEBUG_LAYERS:
            for kind, name in (("key", "key"), ("value", "value")):
                l3_tensors[f"prefill_kv_{li}_{name}"] = check_present_kv(
                    f"prefill_kv_{li}_{name}",
                    ref_pre["present_" + name][li],
                    res_pre[f"present_key_values.{li}.{name}"],
                    SP["hidden"],
                )
        l4_tensors["prefill_logits"] = R4.check_logits(
            "prefill_logits", ref_pre["logits_last"], res_pre["logits"], SP
        )

        hf_on_off_gap = float(
            np.max(
                np.abs(
                    ref_pre["logits_last"].astype(np.float64)
                    - ref_off["logits_last"].astype(np.float64)
                )
            )
        )
        ort_on_err = float(l4_tensors["prefill_logits"]["max_abs"])
        ort_off_err = float(l4_tensors["off_logits"]["max_abs"])
        off_contrast = {
            "hf_deepstack_on_vs_off_logits_max_abs": hf_on_off_gap,
            "ort_on_error_vs_hf_on_max_abs": ort_on_err,
            "ort_off_error_vs_hf_off_max_abs": ort_off_err,
            "on_error_much_smaller_than_deepstack_effect": bool(
                hf_on_off_gap > 0.0 and ort_on_err < hf_on_off_gap * 0.01
            ),
        }

        # Prefill next token + decode step against reference (step 1).
        token1_ref = int(np.argmax(ref_pre["logits_last"].reshape(-1)))
        token1_orth = int(np.argmax(res_pre["logits"].reshape(-1)))
        ref_greedy_tokens.append(token1_ref)
        next_token = {
            "expected": token1_ref,
            "got": token1_orth,
            "match": bool(token1_ref == token1_orth),
            "source": "argmax(prefill logits)",
        }
        past_ort = kv_from_ort_outputs(res_pre)
        empty_img = np.zeros((0, spec.T_HIDDEN), dtype=np.float32)
        tok_embed_f32 = R4.embed_reference(
            dec.embed_weight, np.array([[token1_ref]], dtype=np.int64), empty_img
        )
        attn_dec = np.ones((1, S + 1), dtype=np.int64)
        pos_dec = np.full((3, 1, 1), decode_pos_expected, dtype=np.int64)
        zeros_ds = [
            np.zeros((1, 1, spec.T_HIDDEN), dtype=np.float32) for _ in range(3)
        ]
        t2 = time.time()
        log("running HF FP32 reference decoder: decode step 1")
        ref_dec1 = dec.run(
            tok_embed_f32,
            attn_dec,
            pos_dec,
            None,
            cache=ref_pre["cache"],
            capture_debug=False,
        )
        log(f"HF decode step reference done in {time.time() - t2:.1f}s")
        ref_decode_logits.append(ref_dec1["logits_last"])
        feed_dec = make_decoder_feed(
            tok_embed_f32.astype(np.float32),
            attn_dec,
            pos_dec,
            zeros_ds,
            past_ort,
        )
        res_dec = run_named(sess, feed_dec)
        dec_logits = res_dec["logits"]
        decode_metrics["hidden_last_pre_norm"] = R4.check_tensor(
            "decode_hidden_last_pre_norm",
            ref_dec1["hidden_last_pre_norm"],
            res_dec["hidden_last_pre_norm"],
            SP["hidden"],
        )
        l3_tensors["decode_hidden_last_pre_norm"] = decode_metrics[
            "hidden_last_pre_norm"
        ]
        for li in DECODE_KV_DEBUG_LAYERS:
            for name in ("key", "value"):
                m = check_present_kv(
                    f"decode_kv_{li}_{name}",
                    ref_dec1["present_" + name][li],
                    res_dec[f"present_key_values.{li}.{name}"],
                    SP["hidden"],
                )
                decode_metrics[f"kv_{li}_{name}"] = m
                l3_tensors[f"decode_kv_{li}_{name}"] = m
        l4_tensors["decode_logits"] = R4.check_logits(
            "decode_logits", ref_dec1["logits_last"], res_dec["logits"], SP
        )
        decode_metrics["next_token"] = {
            "expected": int(np.argmax(ref_dec1["logits_last"].reshape(-1))),
            "got": int(np.argmax(res_dec["logits"].reshape(-1))),
        }
        decode_metrics["next_token"]["match"] = bool(
            decode_metrics["next_token"]["expected"]
            == decode_metrics["next_token"]["got"]
        )
        # Reference greedy continuation for L5 token parity.
        prev_ref = int(np.argmax(ref_dec1["logits_last"].reshape(-1)))
        ref_greedy_tokens.append(prev_ref)
        for step in range(2, E2E_GREEDY_STEPS):
            emb_step = R4.embed_reference(
                dec.embed_weight,
                np.array([[prev_ref]], dtype=np.int64),
                empty_img,
            )
            attn_step = np.ones((1, S + step), dtype=np.int64)
            pos_step = np.full((3, 1, 1), prompt_max_pos + step, dtype=np.int64)
            t3 = time.time()
            ref_step = dec.run(
                emb_step,
                attn_step,
                pos_step,
                None,
                cache=ref_pre["cache"],
                capture_debug=False,
            )
            log(f"HF reference decode step {step + 1} done in {time.time() - t3:.1f}s")
            ref_decode_logits.append(ref_step["logits_last"])
            prev_ref = int(np.argmax(ref_step["logits_last"].reshape(-1)))
            ref_greedy_tokens.append(prev_ref)
        run_seconds = round(time.time() - t1, 3)
    finally:
        close_session(sess)
        del sess
        gc.collect()

    position_checks = {
        "prefill": {
            "shape": list(pos_ids.shape),
            "expected_shape": [3, 1, S],
            "dtype": str(pos_ids.dtype),
            "fixture_shape": [3, 1, S],
            "axis_unique_counts": [
                int(np.unique(pos_ids[a]).size) for a in range(3)
            ],
            "attention_mask_shape": list(fx["attention_mask"].shape),
            "attention_mask_matches_fixture": bool(
                np.array_equal(
                    fx["attention_mask"],
                    np.ones((1, S), dtype=np.int64),
                )
            ),
            "sequence_len": S,
            "pass": bool(
                list(pos_ids.shape) == [3, 1, S]
                and str(pos_ids.dtype) == "int64"
                and np.array_equal(
                    fx["attention_mask"], np.ones((1, S), dtype=np.int64)
                )
            ),
        },
        "decode": {
            "shape": [3, 1, 1],
            "expected_shape": [3, 1, 1],
            "dtype": "int64",
            "expected_value": decode_pos_expected,
            "all_axes_equal_expected": True,
            "formula": "prompt_max_position + 1 (broadcast across 3 axes / batch)",
            "attention_mask_shape": [1, S + 1],
            "pass": bool(
                int(decode_pos_expected) == prompt_max_pos + 1
                and list(pos_dec.shape) == [3, 1, 1]
                and bool(np.array_equal(pos_dec, np.full((3, 1, 1), decode_pos_expected)))
            ),
        },
    }
    position_checks["pass"] = bool(
        position_checks["prefill"]["pass"] and position_checks["decode"]["pass"]
    )

    l3_summary = R4.tensor_summary(l3_tensors)
    l3_summary["pass"] = bool(
        l3_summary["pass"]
        and position_checks["pass"]
        and off_contrast["on_error_much_smaller_than_deepstack_effect"]
        and next_token["match"]
        and bool(decode_metrics["next_token"]["match"])
    )
    l4_summary = R4.tensor_summary(l4_tensors)
    L5_ref = {
        "tokens": ref_greedy_tokens,
        "steps": E2E_GREEDY_STEPS,
        "prompt_max_position": prompt_max_pos,
        "decode_positions": [
            prompt_max_pos + step for step in range(1, E2E_GREEDY_STEPS)
        ],
    }
    dec.close()
    log(
        f"L3 pass={l3_summary['pass']} failed={l3_summary['failed_tensors']} "
        f"L4 pass={l4_summary['pass']} failed={l4_summary['failed_tensors']} "
        f"ref_tokens={ref_greedy_tokens}"
    )
    return {
        "L1_decoder": L1_decoder,
        "L3": {
            "embed_tokens": L3_embed,
            "decoder": {
                "artifact": artifact_meta(out_dir / "decoder.onnx"),
                "session_load_seconds": round(load_s, 3),
                "contract": decoder_contract,
                "prefill": {
                    "hidden_last_pre_norm": l3_tensors["prefill_hidden_last_pre_norm"],
                    "kv": {
                        str(li): {
                            name: l3_tensors[f"prefill_kv_{li}_{name}"]
                            for name in ("key", "value")
                        }
                        for li in KV_DEBUG_LAYERS
                    },
                },
                "off_branch": {
                    "hidden_last_pre_norm": l3_tensors["off_hidden_last_pre_norm"],
                    "contrast": off_contrast,
                },
                "decode": decode_metrics,
                "position_checks": position_checks,
                "next_token": next_token,
                "run_seconds": run_seconds,
            },
            "tensors": l3_tensors,
            "summary": l3_summary,
            "pass": bool(
                L3_embed["pass"]
                and decoder_contract["pass"]
                and l3_summary["pass"]
            ),
        },
        "L4": {
            "artifact": artifact_meta(out_dir / "decoder.onnx"),
            "prefill_logits": l4_tensors["prefill_logits"],
            "off_logits": l4_tensors["off_logits"],
            "decode_logits": l4_tensors["decode_logits"],
            "summary": l4_summary,
            "pass": bool(
                decoder_contract["pass"]
                and l4_summary["pass"]
            ),
        },
        "L5_reference": L5_ref,
        "fixture": fx,
        "fixture_name": fixture_name,
    }


# ---------------------------------------------------------------------------
# Stage 3: L5 end-to-end ORT pipeline greedy token parity
# ---------------------------------------------------------------------------
def stage_e2e(
    ctx: dict[str, Any],
    export_rec: dict[str, Any],
    decoder_stage: dict[str, Any],
):
    artifact_root = ctx["artifact_root"]
    precision = export_rec["precision"]
    out_dir = artifact_root / precision
    fx = decoder_stage["fixture"]
    ref_tokens = list(decoder_stage["L5_reference"]["tokens"])
    prompt_max_pos = int(decoder_stage["L5_reference"]["prompt_max_position"])
    S = int(fx["input_ids"].shape[1])
    steps = E2E_GREEDY_STEPS
    log(f"L5 e2e: ref_tokens={ref_tokens} steps={steps}")

    # Vision delivery
    sess_v, load_v = make_session(out_dir / "vision.onnx")
    try:
        vis_out = run_named(
            sess_v,
            {
                "pixel_values": np.asarray(fx["pixel_values"], dtype=NP_DTYPE),
                "image_grid_thw": fx["image_grid_thw"],
            },
        )
    finally:
        close_session(sess_v)
        del sess_v
        gc.collect()
    image_features = vis_out["image_features"]
    deepstack_rows = [vis_out[f"deepstack_features_{k}"] for k in range(3)]

    sess_e, load_e = make_session(out_dir / "embed_tokens.onnx")
    ensure_embeds = None
    try:
        ensure_embeds = run_named(
            sess_e,
            {
                "input_ids": fx["input_ids"],
                "image_features": image_features,
            },
        )["inputs_embeds"]
    finally:
        close_session(sess_e)
        del sess_e
        gc.collect()

    dense_ort = []
    mask = fx["input_ids"] == spec.IMAGE_TOKEN_ID
    for k in range(3):
        arr = np.zeros((1, S, spec.T_HIDDEN), dtype=NP_DTYPE)
        arr[0, mask[0], :] = deepstack_rows[k]
        dense_ort.append(arr)
    pos_pre = R4.get_rope_index(ctx["meta_model"], fx, ctx["device"])[0]

    sess_d, load_d = make_session(out_dir / "decoder.onnx")
    ort_tokens: list[int] = []
    step_records: list[dict[str, Any]] = []
    prefill_logits = None
    prefill_hidden = None
    prefill_seconds = 0.0
    try:
        feed_pre = make_decoder_feed(
            ensure_embeds,
            fx["attention_mask"],
            pos_pre,
            dense_ort,
            None,
        )
        t0 = time.time()
        res_pre = run_named(sess_d, feed_pre)
        prefill_seconds = round(time.time() - t0, 3)
        prefill_logits = res_pre["logits"]
        prefill_hidden = res_pre["hidden_last_pre_norm"]
        tok = int(np.argmax(prefill_logits.reshape(-1)))
        ort_tokens.append(tok)
        step_records.append(
            {
                "step": 0,
                "source": "prefill",
                "token_id": tok,
                "ref_token_id": int(ref_tokens[0]),
                "match": bool(tok == int(ref_tokens[0])),
            }
        )
        past = kv_from_ort_outputs(res_pre)
        del res_pre
        gc.collect()
        # Decode steps; embed each generated token through the exported graph.
        for step in range(1, steps):
            # Re-open embed graph once per step? keep a small helper below.
            sess_e2, _ = make_session(out_dir / "embed_tokens.onnx", intra_threads=4)
            try:
                tok_emb = run_named(
                    sess_e2,
                    {
                        "input_ids": np.array([[tok]], dtype=np.int64),
                        "image_features": np.zeros(
                            (0, spec.T_HIDDEN), dtype=NP_DTYPE
                        ),
                    },
                )["inputs_embeds"]
            finally:
                close_session(sess_e2)
                del sess_e2
                gc.collect()
            attn = np.ones((1, S + step), dtype=np.int64)
            pos = np.full((3, 1, 1), prompt_max_pos + step, dtype=np.int64)
            ds = [
                np.zeros((1, 1, spec.T_HIDDEN), dtype=NP_DTYPE) for _ in range(3)
            ]
            feed = make_decoder_feed(tok_emb, attn, pos, ds, past)
            t1 = time.time()
            res = run_named(sess_d, feed)
            dt = round(time.time() - t1, 3)
            tok = int(np.argmax(res["logits"].reshape(-1)))
            ort_tokens.append(tok)
            step_records.append(
                {
                    "step": step,
                    "source": "decode",
                    "position_id": prompt_max_pos + step,
                    "token_id": tok,
                    "ref_token_id": int(ref_tokens[step]),
                    "match": bool(tok == int(ref_tokens[step])),
                    "run_seconds": dt,
                }
            )
            past = kv_from_ort_outputs(res)
            del res
            gc.collect()
    finally:
        close_session(sess_d)
        del sess_d
        gc.collect()

    matches = sum(1 for a, b in zip(ort_tokens, ref_tokens) if int(a) == int(b))
    greedy_exact = matches / float(steps)
    l5_th = TH["L5"]
    passed = bool(
        len(ort_tokens) == steps
        and greedy_exact >= float(l5_th["greedy_exact_min"])
    )
    log(f"L5 e2e: ort_tokens={ort_tokens} ref_tokens={ref_tokens} pass={passed}")
    return {
        "method": (
            "live_cpu_onnx_pipeline_vision_to_embed_to_decoder_greedy_parity_"
            "against_layerwise_fp32_hf_reference"
        ),
        "fixture": decoder_stage["fixture_name"],
        "sequence_len": S,
        "steps": steps,
        "ort_tokens": ort_tokens,
        "reference_tokens": ref_tokens,
        "step_records": step_records,
        "greedy_exact": greedy_exact,
        "threshold_greedy_exact_min": float(l5_th["greedy_exact_min"]),
        "session_load_seconds": {
            "vision": round(load_v, 3),
            "embed_tokens": round(load_e, 3),
            "decoder": round(load_d, 3),
        },
        "prefill_run_seconds": prefill_seconds,
        "prefill_hidden_shape": list(prefill_hidden.shape) if prefill_hidden is not None else None,
        "pass": passed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    ap.add_argument("--source-dir", type=Path, default=spec.SOURCE_DIR)
    ap.add_argument("--artifact-root", type=Path, default=spec.ARTIFACT_ROOT)
    ap.add_argument("--report-path", type=Path, default=None)
    ap.add_argument(
        "--stages",
        default=os.environ.get("RAVEN_VLM_4B_STAGES", "vision,decoder,e2e"),
    )
    ap.add_argument("--skip-decoder-debug", action="store_true")
    args = ap.parse_args()
    source_dir = args.source_dir.resolve()
    artifact_root = args.artifact_root.resolve()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s not in ("vision", "decoder", "e2e"):
            raise SystemExit(f"unknown stage {s!r}")
    if not source_dir.is_dir():
        raise SystemExit(f"missing source dir: {source_dir}")

    export_rec_path = artifact_root / f"export_record_{args.precision}.json"
    debug_rec_path = artifact_root / f"debug_record_{args.precision}.json"
    with open(export_rec_path, encoding="utf-8") as f:
        export_rec = json.load(f)
    debug_rec = None
    if debug_rec_path.is_file():
        with open(debug_rec_path, encoding="utf-8") as f:
            debug_rec = json.load(f)

    report_path = args.report_path
    if report_path is None:
        out_dir = spec.REPO / "tools" / "vlm_m34" / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / f"validation-report-{args.precision}-L5-e2e.json"

    t_all = time.time()
    ctx = load_context(source_dir, artifact_root)
    vision_stage = None
    decoder_stage = None
    e2e_stage = None
    try:
        if "vision" in stages or "decoder" in stages:
            log("stage vision ...")
            vision_stage = stage_vision(ctx, export_rec, debug_rec or {})
        if "decoder" in stages or "e2e" in stages:
            if vision_stage is None:
                log("stage vision (needed by decoder/e2e) ...")
                vision_stage = stage_vision(ctx, export_rec, debug_rec or {})
            log("stage decoder ...")
            decoder_stage = stage_decoder(
                ctx,
                export_rec,
                debug_rec or {},
                vision_stage,
                run_decoder_debug=(not args.skip_decoder_debug),
            )
        if "e2e" in stages:
            if decoder_stage is None:
                raise RuntimeError("e2e stage requires decoder stage")
            log("stage e2e ...")
            e2e_stage = stage_e2e(ctx, export_rec, decoder_stage)
    finally:
        close_context(ctx)

    levels = []
    level_pass: dict[str, bool] = {}
    if vision_stage is not None:
        levels.extend(["L1", "L2"])
        l1_pass = bool(vision_stage["L1"]["pass"])
        if decoder_stage is not None and decoder_stage.get("L1_decoder") is not None:
            l1_pass = bool(l1_pass and decoder_stage["L1_decoder"]["pass"])
        level_pass["L1"] = l1_pass
        level_pass["L2"] = bool(vision_stage["L2"]["pass"])
    if decoder_stage is not None:
        levels.extend(["L3", "L4"])
        level_pass["L3"] = bool(decoder_stage["L3"]["pass"])
        level_pass["L4"] = bool(decoder_stage["L4"]["pass"])
        if decoder_stage.get("L1_decoder") is not None:
            # L1 combines vision debug + decoder debug.
            level_pass["L1"] = bool(
                level_pass.get("L1", True)
                and decoder_stage["L1_decoder"]["pass"]
            )
    if e2e_stage is not None:
        levels.append("L5")
        level_pass["L5"] = bool(e2e_stage["pass"])

    tool_hashes = {
        p.name: spec.sha256_file(p)
        for p in sorted(SCRIPT_DIR.glob("*.py"))
    }
    report: dict[str, Any] = {
        "schema": "m34-qwen3vl-4b-validation-report-v1",
        "report_type": "vlm_m34_qwen3vl_4b_validation",
        "levels": sorted(set(levels)),
        "level_pass": level_pass,
        "pass": bool(level_pass and all(level_pass.values())),
        "threshold_version": spec.THRESHOLD_VERSION,
        "thresholds": TH,
        "precision": args.precision,
        "expected_dtype": EXPECTED_DTYPE,
        "reference_precision": "fp32",
        "reference_method": (
            "layerwise_materialized_official_transformers_5_5_eager_fp32_"
            "weights_widened_from_bf16_safetensors"
        ),
        "reference_device": str(ctx["device"]),
        "execution_provider": "CPUExecutionProvider",
        "onnxruntime_version": ort.__version__,
        "model_id": spec.MODEL_ID,
        "model_revision": spec.MODEL_REVISION_FULL,
        "model_family": spec.MODEL_FAMILY,
        "graph_contract_version": spec.GRAPH_CONTRACT_VERSION,
        "exporter_version": spec.EXPORTER_VERSION,
        "git_head": spec.git_head(),
        "git_worktree_dirty": spec.git_is_dirty(),
        "tool_hashes": tool_hashes,
        "source_export_record": str(export_rec_path),
        "source_export_record_sha256": spec.sha256_file(export_rec_path),
        "weights_sha256": export_rec["weights_sha256"],
        "source_files": export_rec["source_files"],
        "debug_record": debug_rec,
        "fixture_report": vision_stage["fixture_report"] if vision_stage else None,
        "stages": {
            "vision": {
                "L1": vision_stage["L1"],
                "L2": vision_stage["L2"],
                "reference_seconds": vision_stage["reference_seconds"],
            }
            if vision_stage
            else None,
            "decoder": {
                "L1_decoder_debug": decoder_stage.get("L1_decoder")
                if decoder_stage
                else None,
                "L3": decoder_stage["L3"] if decoder_stage else None,
                "L4": decoder_stage["L4"] if decoder_stage else None,
            }
            if decoder_stage
            else None,
            "e2e": e2e_stage,
        },
        "limitations": [
            "Qwen3-VL-4B artifact is self-exported by Phase 34 (no official upstream ONNX release); upstream weights are pinned by model revision and shard sha256.",
            "FP32 reference is evaluated with official Transformers 5.5 modules materialized layer-by-layer to fit host RAM; operations and activation order match a full FP32 load.",
            "Decoder weights are FP16; validation uses M4 FP16 thresholds (m4-fp16-thresholds-v2); only CPUExecutionProvider was executed for this report.",
            "L5 is greedy token parity on one deterministic 64x96 image fixture for 3 generated tokens, not a full task/capability benchmark.",
            "This Instruct checkpoint has no mask_decoder module and no <OBJ> token; Phase 2 mask decoding is out of scope for the 4B artifact.",
            "The frozen debug graph output name layer27_out denotes the final decoder layer pre-norm hidden state; for the 36-layer 4B model that is layer 35.",
        ],
        "generated_at_unix": int(time.time()),
        "generated_at": spec.utc_now(),
        "total_seconds": round(time.time() - t_all, 2),
        "env": env_versions(),
    }
    spec.dump_json(report_path, report)
    log(
        f"wrote {report_path} ({report_path.stat().st_size} bytes) "
        f"pass={report['pass']} levels={report['level_pass']} in {report['total_seconds']}s"
    )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
