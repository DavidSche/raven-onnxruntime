#!/usr/bin/env python3
"""Evaluate INT8/INT4 decoder candidates against the FP16 baseline.

This is an M4 evaluation harness, not part of the production Go runtime. It
uses Python ORT with settings mirroring vision/vlm (sequential execution,
mem pattern disabled, CUDA use_tf32=0, intra-op threads 1, device allocator
for initializers) to:

  1. prepare per-case decoder inputs once with FP16 vision + embed (--prepare);
  2. run prefill + a fixed golden decode step for a decoder (baseline or
     quantized) on CPU or CUDA, recording EP assignment, timing, logits,
     hidden state, and optional greedy continuation tokens;
  3. compare saved outputs to a baseline NPZ.

The purpose is to get concrete EP-support / accuracy / memory / latency
evidence for the M4 INT8/INT4 adoption decision. Production timings are
measured by the Go benchmark suite, not by this script.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

CASES = [
    "square_1to1_1obj",
    "wide_2obj_640x320",
    "tall_1obj_320x640",
    "extreme_wide_1024x96",
    "blank_empty_320x192",
    "multi_5obj_480x480",
    "no_match_unicorn_384x384",
    "ocr_chinese_512x256",
    "seg_square_1obj",
]


def make_session(path: Path, provider: str, intra_threads: int, strict_cuda: bool) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_mem_pattern = False
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
    if provider == "cuda":
        if strict_cuda:
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [
            (
                "CUDAExecutionProvider",
                {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"},
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


def ep_stats(sess: ort.InferenceSession) -> dict:
    try:
        subs = sess.get_provider_graph_assignment_info()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    by_ep = collections.defaultdict(lambda: {"subgraphs": 0, "nodes": 0, "ops": collections.Counter()})
    for sg in subs:
        d = by_ep[sg.ep_name]
        d["subgraphs"] += 1
        for n in sg.get_nodes():
            d["nodes"] += 1
            d["ops"][n.op_type] += 1
    return {
        ep: {
            "subgraphs": d["subgraphs"],
            "nodes": d["nodes"],
            "op_counts": dict(sorted(d["ops"].items())),
        }
        for ep, d in sorted(by_ep.items())
    }


def prepare(model_dir: Path, golden_dir: Path, cache: Path, provider: str, intra_threads: int) -> None:
    vision = make_session(model_dir / "fp16" / "vision.onnx", provider, intra_threads, False)
    embed = make_session(model_dir / "fp16" / "embed_tokens.onnx", "cpu", intra_threads, False)
    data = {}
    for case in CASES:
        z = np.load(golden_dir / f"case_{case}.npz")
        pixel_values = z["pixel_values"].astype(np.float16)
        grid = z["image_grid_thw"].astype(np.int64)
        vout = vision.run(["image_features", "deepstack_features_0", "deepstack_features_1", "deepstack_features_2"], {
            "pixel_values": pixel_values,
            "image_grid_thw": grid,
        })
        image_features = vout[0].astype(np.float16)
        raw_ds = [a.astype(np.float16) for a in vout[1:4]]
        visual_mask = z["visual_pos_mask"][0]
        seq_len = z["input_ids"].shape[1]
        deepstacks = []
        for a in raw_ds:
            if a.ndim == 2:
                if a.shape[0] != int(visual_mask.sum()):
                    raise RuntimeError(f"deepstack rows {a.shape[0]} != visual mask {int(visual_mask.sum())} for {case}")
                dense = np.zeros((1, seq_len, a.shape[1]), dtype=np.float16)
                dense[0, visual_mask] = a
                deepstacks.append(dense)
            else:
                deepstacks.append(a)
        input_ids = z["input_ids"].astype(np.int64)
        embeds = embed.run(None, {"input_ids": input_ids, "image_features": image_features})[0].astype(np.float16)
        data[f"{case}_inputs_embeds"] = embeds
        data[f"{case}_deepstack_0"] = deepstacks[0]
        data[f"{case}_deepstack_1"] = deepstacks[1]
        data[f"{case}_deepstack_2"] = deepstacks[2]
        data[f"{case}_attention_mask"] = z["attention_mask"].astype(np.int64)
        data[f"{case}_position_ids"] = z["position_ids"].astype(np.int64)
        data[f"{case}_decode_inputs_embeds"] = z["decode_inputs_embeds"].astype(np.float16)
        data[f"{case}_decode_attention_mask"] = z["decode_attention_mask"].astype(np.int64)
        data[f"{case}_decode_position_ids"] = z["decode_position_ids"].astype(np.int64)
        data[f"{case}_decode_next_token_id"] = z["decode_next_token_id"].astype(np.int64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    print(f"prepared {len(CASES)} cases -> {cache}")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den == 0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / den)


def diff_stats(got: np.ndarray, ref: np.ndarray) -> dict:
    g = got.astype(np.float32).ravel()
    r = ref.astype(np.float32).ravel()
    d = np.abs(g - r)
    return {
        "max_abs": float(d.max()) if d.size else 0.0,
        "mean_abs": float(d.mean()) if d.size else 0.0,
        "rmse": float(np.sqrt(np.mean((g - r) ** 2))) if d.size else 0.0,
        "cosine": cosine(g, r),
        "top1_ref": int(np.argmax(r)),
        "top1_got": int(np.argmax(g)),
        "top1_match": bool(int(np.argmax(r)) == int(np.argmax(g))),
    }


def build_decoder_feed(z, case: str, inputs_embeds: np.ndarray, past: dict | None = None) -> dict:
    seq = inputs_embeds.shape[1]
    if past is None:
        feed = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": z[f"{case}_attention_mask"],
            "position_ids": z[f"{case}_position_ids"],
        }
        for k in range(3):
            ds = z[f"{case}_deepstack_{k}"]
            feed[f"deepstack_{k}"] = ds[None, ...] if ds.ndim == 2 else ds
        for i in range(28):
            for kind in ("key", "value"):
                feed[f"past_key_values.{i}.{kind}"] = np.zeros((1, 8, 0, 128), dtype=np.float16)
    else:
        feed = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": z[f"{case}_decode_attention_mask"],
            "position_ids": z[f"{case}_decode_position_ids"],
        }
        for k in range(3):
            feed[f"deepstack_{k}"] = np.zeros((1, 1, 2048), dtype=np.float16)
        for i in range(28):
            for kind in ("key", "value"):
                feed[f"past_key_values.{i}.{kind}"] = past[f"{i}_{kind}"]
    return feed


def run_eval(args) -> dict:
    model_dir = Path(args.model_dir)
    z = np.load(args.cache)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else CASES
    out: dict = {
        "label": args.label,
        "provider": args.provider,
        "decoder_onnx": str(args.decoder_onnx),
        "intra_threads": args.intra_threads,
        "strict_cuda": args.strict_cuda,
    }
    t0 = time.time()
    sess = make_session(Path(args.decoder_onnx), args.provider, args.intra_threads, args.strict_cuda)
    out["session_create_ms"] = round((time.time() - t0) * 1000, 2)
    out["ep_assignment"] = ep_stats(sess)
    out_names = [o.name for o in sess.get_outputs()]
    logits_idx = out_names.index("logits")
    hidden_idx = out_names.index("hidden_last_pre_norm")
    kv_idx = {n: out_names.index(n) for n in out_names if n.startswith("present_key_values.")}

    saved = {}
    case_results = {}
    first_case = cases[0]
    for case in cases:
        feed = build_decoder_feed(z, case, z[f"{case}_inputs_embeds"])
        # One warm-up (also allocates CUDA arena) then one measured prefill.
        t = time.perf_counter()
        res = sess.run(None, feed)
        prefill_ms = (time.perf_counter() - t) * 1000
        logits = np.asarray(res[logits_idx], dtype=np.float32)
        hidden = np.asarray(res[hidden_idx], dtype=np.float32)
        past = {f"{i}_{kind}": res[kv_idx[f"present_key_values.{i}.{kind}"]]
                for i in range(28) for kind in ("key", "value")}
        # Golden fixed decode step (uses the FP32 golden token embedding cast to fp16).
        dfeed = build_decoder_feed(z, case, z[f"{case}_decode_inputs_embeds"], past=past)
        t = time.perf_counter()
        dres = sess.run(None, dfeed)
        decode_ms = (time.perf_counter() - t) * 1000
        dlogits = np.asarray(dres[logits_idx], dtype=np.float32)
        dhidden = np.asarray(dres[hidden_idx], dtype=np.float32)
        saved[f"{case}_prefill_logits"] = logits
        saved[f"{case}_prefill_hidden"] = hidden
        saved[f"{case}_decode_logits"] = dlogits
        saved[f"{case}_decode_hidden"] = dhidden
        cr = {
            "seq": int(z[f"{case}_inputs_embeds"].shape[1]),
            "prefill_ms": round(prefill_ms, 2),
            "decode_step_ms": round(decode_ms, 2),
            "prefill_top1_token": int(np.argmax(logits)),
            "decode_top1_token": int(np.argmax(dlogits)),
            "logits_finite": bool(np.isfinite(logits).all() and np.isfinite(dlogits).all()),
        }
        if args.baseline_npz:
            bz = np.load(args.baseline_npz)
            cr["prefill_logits_vs_baseline"] = diff_stats(logits, bz[f"{case}_prefill_logits"])
            cr["prefill_hidden_vs_baseline"] = diff_stats(hidden, bz[f"{case}_prefill_hidden"])
            cr["decode_logits_vs_baseline"] = diff_stats(dlogits, bz[f"{case}_decode_logits"])
            cr["decode_hidden_vs_baseline"] = diff_stats(dhidden, bz[f"{case}_decode_hidden"])
        case_results[case] = cr
        print(f"{args.label} {case} seq={cr['seq']} prefill={prefill_ms:.1f}ms decode={decode_ms:.1f}ms top1={cr['prefill_top1_token']}",
              flush=True)
        if args.baseline_npz:
            pl = cr["prefill_logits_vs_baseline"]
            ph = cr["prefill_hidden_vs_baseline"]
            print(f"  prefill logits max_abs={pl['max_abs']:.5g} cos={pl['cosine']:.8f} top1_match={pl['top1_match']} "
                  f"hidden max_abs={ph['max_abs']:.5g} cos={ph['cosine']:.8f}", flush=True)
    out["cases"] = case_results

    # Optional greedy continuation on the first case to exercise generation tokens.
    if args.greedy_steps > 0:
        case = first_case
        feed = build_decoder_feed(z, case, z[f"{case}_inputs_embeds"])
        res = sess.run(None, feed)
        logits = np.asarray(res[logits_idx], dtype=np.float32)
        tok = int(np.argmax(logits))
        tokens = [tok]
        past = {f"{i}_{kind}": res[kv_idx[f"present_key_values.{i}.{kind}"]]
                for i in range(28) for kind in ("key", "value")}
        seq = int(z[f"{case}_inputs_embeds"].shape[1])
        pos0 = int(z[f"{case}_decode_position_ids"][0, 0, 0])
        rope_delta = pos0 - seq
        embed = make_session(model_dir / "fp16" / "embed_tokens.onnx", "cpu", args.intra_threads, False)
        decode_times = []
        for step in range(args.greedy_steps - 1):
            emb = embed.run(None, {
                "input_ids": np.array([[tok]], dtype=np.int64),
                "image_features": np.zeros((0, 2048), dtype=np.float16),
            })[0].astype(np.float16)
            past_len = seq + step + 1
            pos_val = past_len + rope_delta
            feed = {
                "inputs_embeds": emb,
                "attention_mask": np.ones((1, past_len + 1), dtype=np.int64),
                "position_ids": np.full((3, 1, 1), pos_val, dtype=np.int64),
            }
            for k in range(3):
                feed[f"deepstack_{k}"] = np.zeros((1, 1, 2048), dtype=np.float16)
            for i in range(28):
                for kind in ("key", "value"):
                    feed[f"past_key_values.{i}.{kind}"] = past[f"{i}_{kind}"]
            t = time.perf_counter()
            dres = sess.run(None, feed)
            decode_times.append((time.perf_counter() - t) * 1000)
            logits = np.asarray(dres[logits_idx], dtype=np.float32)
            past = {f"{i}_{kind}": dres[kv_idx[f"present_key_values.{i}.{kind}"]]
                    for i in range(28) for kind in ("key", "value")}
            tok = int(np.argmax(logits))
            tokens.append(tok)
        out["greedy"] = {
            "case": case,
            "steps": args.greedy_steps,
            "tokens": tokens,
            "decode_ms": [round(x, 2) for x in decode_times],
            "decode_mean_ms": round(float(np.mean(decode_times)), 2) if decode_times else None,
        }
        print(f"{args.label} greedy tokens={tokens}", flush=True)

    if args.save_npz:
        np.savez(args.save_npz, **saved)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--golden-dir", default="E:/study-place/Davidche/2026/raven/_vlm_m1/golden")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--prepare-provider", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--decoder-onnx")
    ap.add_argument("--provider", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--label", default="decoder")
    ap.add_argument("--cases", default="")
    ap.add_argument("--intra-threads", type=int, default=1)
    ap.add_argument("--strict-cuda", action="store_true")
    ap.add_argument("--baseline-npz")
    ap.add_argument("--save-npz")
    ap.add_argument("--greedy-steps", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.prepare:
        prepare(Path(args.model_dir), Path(args.golden_dir), Path(args.cache), args.prepare_provider, args.intra_threads)
        return 0
    if not args.decoder_onnx:
        ap.error("--decoder-onnx is required unless --prepare is used")
    out = run_eval(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
