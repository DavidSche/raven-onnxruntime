#!/usr/bin/env python3
"""Phase 40 live CPU ORT decoder logits/hidden parity for the static QDQ INT8 weight-only candidate.

Compares the published FP16 Qwen3-VL-4B ONNX decoder against a temporary
candidate quantized decoder (int4/int8) on deterministic processor fixtures:

1. Run the FP16 ONNX vision + embed_tokens graphs (CPU ORT) once per fixture to
   produce the exact decoder inputs (inputs_embeds, dense DeepStack inputs,
   HF meta-model M-RoPE position_ids).
2. Run the FP16 decoder (CPU ORT) for prefill + greedy decode steps, saving the
   reference logits and hidden_last_pre_norm at every forward pass.
3. Close the FP16 session, open the candidate decoder (CPU ORT), and replay the
   exact same feeds (teacher-forced on the FP16 greedy prefix).  Compare logits
   and hidden states element-wise and top-1/top-5 token decisions.

Python ORT in the project venv has no CUDA provider; CUDA validation is done by
the Go runtime runner.  This report is an accuracy probe, not a full benchmark.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[3]
M34_DIR = REPO_ROOT / "tools" / "vlm_m34" / "qwen3vl4b"
M40_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M34_DIR))
sys.path.insert(0, str(M40_DIR))
import spec  # noqa: E402
import reference4b as R4  # noqa: E402

_spec = importlib.util.spec_from_file_location("m34_validate", M34_DIR / "03_validate.py")
assert _spec is not None and _spec.loader is not None
V34 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V34)

SOURCE_MANIFEST_SHA256 = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
SCHEMA = "m40-qwen3vl-4b-qdq-logits-report-v1"
REPORT_TYPE = "vlm_m40_qwen3vl_4b_qdq_logits_parity"
METHOD = "live_python_cpu_ort_fp16_vision_embed_decoder_vs_static_qdq_int8_candidate_decoder_on_deterministic_fixtures"
STEPS = 4
FIXTURES = [
    {
        "name": "small_96x64_seed20261234",
        "seed": 20261234,
        "height": 64,
        "width": 96,
        "prompt": "What is in this image?",
    },
    {
        "name": "noise_96x64_seed20261235",
        "seed": 20261235,
        "height": 64,
        "width": 96,
        "prompt": "Describe this image in one word.",
    },
    {
        "name": "noise_128x96_seed20261236",
        "seed": 20261236,
        "height": 128,
        "width": 96,
        "prompt": "What is shown in this image?",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def artifact_meta(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"missing model file {path}")
    meta: dict[str, Any] = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    data = Path(path.as_posix() + ".data")
    if data.is_file():
        meta["data_bytes"] = data.stat().st_size
        meta["data_sha256"] = sha256_file(data)
    return meta


def close_session(sess) -> None:
    try:
        del sess
    except Exception:
        pass
    gc.collect()


def metrics(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    r = np.asarray(ref, dtype=np.float32).reshape(-1)
    g = np.asarray(got, dtype=np.float32).reshape(-1)
    if r.shape != g.shape:
        raise RuntimeError(f"metric shape mismatch {r.shape} vs {g.shape}")
    if not np.isfinite(r).all() or not np.isfinite(g).all():
        raise RuntimeError("non-finite tensor in logits/hidden comparison")
    diff = np.abs(r - g)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    rn = float(np.linalg.norm(r))
    gn = float(np.linalg.norm(g))
    if rn == 0.0 and gn == 0.0:
        cosine = 1.0
    elif rn == 0.0 or gn == 0.0:
        cosine = 0.0
    else:
        cosine = float(np.dot(r, g) / (rn * gn))
    top1_r = int(np.argmax(r))
    top1_g = int(np.argmax(g))
    k = min(5, r.shape[0])
    top5_r = set(int(i) for i in np.argsort(r)[-k:])
    top5_g = set(int(i) for i in np.argsort(g)[-k:])
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "cosine": cosine,
        "ref_l2": rn,
        "got_l2": gn,
        "top1_ref": top1_r,
        "top1_got": top1_g,
        "top1_match": bool(top1_r == top1_g),
        "top5_overlap": len(top5_r & top5_g) / float(k),
        "length": int(r.shape[0]),
    }


def prepare_fixture(artifact_dir: Path, meta_model, device, spec_dict: dict[str, Any]) -> dict[str, Any]:
    fx = R4.make_fixture(
        artifact_dir,
        seed=spec_dict["seed"],
        height=spec_dict["height"],
        width=spec_dict["width"],
        prompt=spec_dict["prompt"],
    )
    sess_v, load_v = V34.make_session(artifact_dir / "fp16" / "vision.onnx")
    try:
        vis_out = V34.run_named(
            sess_v,
            {
                "pixel_values": np.asarray(fx["pixel_values"], dtype=R4.NP_DTYPE),
                "image_grid_thw": fx["image_grid_thw"],
            },
        )
    finally:
        close_session(sess_v)
    image_features = vis_out["image_features"]
    deepstack_rows = [vis_out[f"deepstack_features_{k}"] for k in range(3)]

    sess_e, load_e = V34.make_session(artifact_dir / "fp16" / "embed_tokens.onnx")
    try:
        embeds = V34.run_named(
            sess_e,
            {
                "input_ids": fx["input_ids"],
                "image_features": image_features,
            },
        )["inputs_embeds"]
    finally:
        close_session(sess_e)

    S = int(fx["input_ids"].shape[1])
    mask = fx["input_ids"] == spec.IMAGE_TOKEN_ID
    dense = []
    for k in range(3):
        arr = np.zeros((1, S, spec.T_HIDDEN), dtype=R4.NP_DTYPE)
        arr[0, mask[0], :] = deepstack_rows[k]
        dense.append(arr)
    pos, rope_deltas = R4.get_rope_index(meta_model, fx, device)
    if list(pos.shape) != [3, 1, S]:
        raise RuntimeError(f"unexpected position_ids shape {pos.shape}")
    prompt_max_pos = int(pos.max())
    return {
        "name": spec_dict["name"],
        "seed": spec_dict["seed"],
        "height": spec_dict["height"],
        "width": spec_dict["width"],
        "prompt": spec_dict["prompt"],
        "input_ids_shape": [int(x) for x in fx["input_ids"].shape],
        "image_grid_thw": [[int(x) for x in row] for row in fx["image_grid_thw"].tolist()],
        "pixel_values_shape": [int(x) for x in fx["pixel_values"].shape],
        "image_raw_rgb_sha256": fx["image_array_sha256"],
        "pixel_values_sha256": fx["pixel_values_sha256"],
        "rope_deltas": [float(x) for x in rope_deltas.reshape(-1).tolist()],
        "prompt_max_position": prompt_max_pos,
        "input_ids": fx["input_ids"],
        "attention_mask": fx["attention_mask"],
        "embeds": embeds,
        "dense": dense,
        "pos": pos,
        "vision_load_s": load_v,
        "embed_load_s": load_e,
    }


def run_decoder_prefix(
    sess,
    sess_e,
    fx: dict[str, Any],
    steps: int,
    *,
    forced_tokens: list[int] | None,
    forced_embeds: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run prefill + decode for ``steps`` tokens.

    When forced_tokens is None, choose greedy top-1 at each forward pass,
    embed it with ``sess_e``, and return both the generated token embeddings
    and tokens.  When forced tokens/embeddings are provided, replay the exact
    reference feeds (teacher forcing) and still report the candidate argmax.
    """
    S = int(fx["input_ids"].shape[1])
    feed = V34.make_decoder_feed(fx["embeds"], fx["attention_mask"], fx["pos"], fx["dense"], None)
    phase_records: list[dict[str, Any]] = []
    token_embeds: list[np.ndarray] = []
    past = None
    chosen: list[int] = []
    for step in range(steps):
        if step > 0:
            if forced_tokens is not None:
                if forced_embeds is None:
                    raise RuntimeError("forced_tokens requires forced_embeds")
                tok = int(forced_tokens[step - 1])
                tok_emb = forced_embeds[step - 1]
                input_tok = tok
            else:
                tok = chosen[-1]
                if sess_e is None:
                    raise RuntimeError("baseline pass requires embed_tokens session")
                tok_emb = V34.run_named(
                    sess_e,
                    {
                        "input_ids": np.array([[tok]], dtype=np.int64),
                        "image_features": np.zeros((0, spec.T_HIDDEN), dtype=R4.NP_DTYPE),
                    },
                )["inputs_embeds"]
                input_tok = tok
            token_embeds.append(np.asarray(tok_emb, dtype=R4.NP_DTYPE).copy())
            attn = np.ones((1, S + step), dtype=np.int64)
            pos = np.full((3, 1, 1), fx["prompt_max_position"] + step, dtype=np.int64)
            ds = [np.zeros((1, 1, spec.T_HIDDEN), dtype=R4.NP_DTYPE) for _ in range(3)]
            feed = V34.make_decoder_feed(tok_emb, attn, pos, ds, past)
        else:
            input_tok = None
        t0 = time.time()
        res = V34.run_named(sess, feed)
        dt = time.time() - t0
        logits = np.asarray(res["logits"], dtype=np.float32).copy()
        hidden = np.asarray(res["hidden_last_pre_norm"], dtype=np.float32).copy()
        argmax_tok = int(np.argmax(logits.reshape(-1)))
        phase_records.append(
            {
                "step": step,
                "phase": "prefill" if step == 0 else "decode",
                "input_token": input_tok,
                "argmax_token": argmax_tok,
                "run_seconds": round(dt, 6),
                "logits": logits,
                "hidden": hidden,
            }
        )
        chosen.append(argmax_tok)
        past = V34.kv_from_ort_outputs(res)
        del res
        gc.collect()
    return {"phases": phase_records, "greedy_tokens": chosen, "token_embeds": token_embeds}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--variant", choices=["int8-qdq"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.steps < 2:
        raise SystemExit("steps must be >= 2")

    artifact_dir = Path(args.artifact_dir).resolve()
    eval_dir = Path(args.eval_dir).resolve()
    manifest_path = artifact_dir / "manifest.json"
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != SOURCE_MANIFEST_SHA256:
        raise SystemExit(f"artifact manifest sha256={manifest_sha} want Phase 35 manifest {SOURCE_MANIFEST_SHA256}")
    eval_rec = json.loads((eval_dir / "eval_model_record.json").read_text(encoding="utf-8"))
    if eval_rec.get("source_manifest_sha256") != manifest_sha:
        raise SystemExit("eval_model_record source_manifest_sha256 mismatch")
    if eval_rec.get("candidate_variant") != args.variant:
        raise SystemExit("eval_model_record candidate_variant mismatch")
    cand_decoder = eval_dir / args.variant / "decoder.onnx"
    if not cand_decoder.is_file():
        raise SystemExit(f"missing candidate decoder {cand_decoder}")
    src_meta = {
        "vision": artifact_meta(artifact_dir / "fp16" / "vision.onnx"),
        "embed_tokens": artifact_meta(artifact_dir / "fp16" / "embed_tokens.onnx"),
        "fp16_decoder": artifact_meta(artifact_dir / "fp16" / "decoder.onnx"),
        "candidate_decoder": artifact_meta(cand_decoder),
    }
    qrec = eval_rec["quantization_record"]
    if src_meta["fp16_decoder"]["sha256"] != qrec["source_decoder_info"]["sha256"]:
        raise SystemExit("fp16 decoder graph hash changed since quantization")
    if src_meta["candidate_decoder"]["sha256"] != qrec["output_model_info"]["sha256"]:
        raise SystemExit("candidate decoder graph hash differs from quantization record")
    if src_meta["candidate_decoder"].get("data_sha256") != qrec["output_model_info"].get("data_sha256"):
        raise SystemExit("candidate decoder data hash differs from quantization record")

    meta_model, cfg = R4.load_meta_model(artifact_dir)
    device = R4.default_device()
    fixtures = [prepare_fixture(artifact_dir, meta_model, device, f) for f in FIXTURES]
    for fx in fixtures:
        fx["_artifact_dir"] = str(artifact_dir)

    # Pass 1: FP16 reference decoder + embed_tokens session for decode tokens.
    t_ref_load = time.time()
    sess_ref, _ = V34.make_session(artifact_dir / "fp16" / "decoder.onnx", intra_threads=args.threads)
    ref_load_s = time.time() - t_ref_load
    sess_embed, _ = V34.make_session(artifact_dir / "fp16" / "embed_tokens.onnx", intra_threads=4)
    refs = []
    try:
        for fx in fixtures:
            refs.append(
                run_decoder_prefix(
                    sess_ref, sess_embed, fx, args.steps, forced_tokens=None
                )
            )
    finally:
        close_session(sess_ref)
        close_session(sess_embed)
        del sess_ref
        del sess_embed
        gc.collect()

    # Pass 2: candidate decoder teacher-forced on the FP16 greedy prefix.
    t_cand_load = time.time()
    sess_cand, _ = V34.make_session(cand_decoder, intra_threads=args.threads)
    cand_load_s = time.time() - t_cand_load
    fixture_reports = []
    all_logits: list[dict[str, Any]] = []
    all_hidden: list[dict[str, Any]] = []
    top1_matches = 0
    total_steps = 0
    try:
        for fx, ref in zip(fixtures, refs):
            ref_tokens = [p["argmax_token"] for p in ref["phases"]]
            forced = ref_tokens[:-1]
            cand = run_decoder_prefix(
                sess_cand,
                None,
                fx,
                args.steps,
                forced_tokens=forced,
                forced_embeds=ref["token_embeds"],
            )
            step_reports = []
            for step, (rp, cp) in enumerate(zip(ref["phases"], cand["phases"])):
                lm = metrics(rp["logits"], cp["logits"])
                hm = metrics(rp["hidden"], cp["hidden"])
                step_reports.append(
                    {
                        "step": step,
                        "phase": rp["phase"],
                        "input_token": cp["input_token"],
                        "reference_argmax_token": rp["argmax_token"],
                        "candidate_argmax_token": cp["argmax_token"],
                        "reference_run_seconds": rp["run_seconds"],
                        "candidate_run_seconds": cp["run_seconds"],
                        "logits": lm,
                        "hidden": hm,
                    }
                )
                all_logits.append(lm)
                all_hidden.append(hm)
                top1_matches += 1 if lm["top1_match"] else 0
                total_steps += 1
            fixture_reports.append(
                {
                    "name": fx["name"],
                    "seed": fx["seed"],
                    "height": fx["height"],
                    "width": fx["width"],
                    "prompt": fx["prompt"],
                    "input_ids_shape": fx["input_ids_shape"],
                    "image_grid_thw": fx["image_grid_thw"],
                    "pixel_values_shape": fx["pixel_values_shape"],
                    "image_raw_rgb_sha256": fx["image_raw_rgb_sha256"],
                    "pixel_values_sha256": fx["pixel_values_sha256"],
                    "rope_deltas": fx["rope_deltas"],
                    "prompt_max_position": fx["prompt_max_position"],
                    "reference_greedy_tokens": ref_tokens,
                    "candidate_argmax_tokens_on_reference_prefix": [p["argmax_token"] for p in cand["phases"]],
                    "steps": step_reports,
                }
            )
    finally:
        close_session(sess_cand)
        del sess_cand
        gc.collect()

    summary = {
        "fixture_count": len(fixture_reports),
        "forward_passes_per_fixture": args.steps,
        "total_forward_passes": total_steps,
        "top1_match_count": top1_matches,
        "top1_agreement": top1_matches / float(total_steps) if total_steps else 0.0,
        "logits_max_abs": max(x["max_abs"] for x in all_logits),
        "logits_mean_abs": float(np.mean([x["mean_abs"] for x in all_logits])),
        "logits_min_cosine": min(x["cosine"] for x in all_logits),
        "logits_min_top5_overlap": min(x["top5_overlap"] for x in all_logits),
        "hidden_max_abs": max(x["max_abs"] for x in all_hidden),
        "hidden_mean_abs": float(np.mean([x["mean_abs"] for x in all_hidden])),
        "hidden_min_cosine": min(x["cosine"] for x in all_hidden),
    }

    report = {
        "schema": SCHEMA,
        "report_type": REPORT_TYPE,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": METHOD,
        "source_manifest_sha256": manifest_sha,
        "source_manifest_bytes": manifest_path.stat().st_size,
        "candidate_variant": args.variant,
        "candidate_manifest_sha256": eval_rec["candidate_manifest_sha256"],
        "candidate_manifest_bytes": eval_rec["candidate_manifest_bytes"],
        "quantization_mode": qrec["mode"],
        "quantization_algorithm": qrec["algorithm"],
        "candidate_nodes_excluded": qrec["nodes_excluded"],
        "artifacts": src_meta,
        "ort": {
            "python_ort_version": ort.__version__,
            "providers": [str(p) for p in ort.get_available_providers()],
            "intra_op_threads": args.threads,
        },
        "fp16_decoder_load_seconds": round(ref_load_s, 6),
        "candidate_decoder_load_seconds": round(cand_load_s, 6),
        "fixtures": fixture_reports,
        "summary": summary,
        "adoption_status": "evaluated_not_published",
        "limitations": [
            "Python ORT in the project venv exposes only CPUExecutionProvider; this report measures CPU decoder numerics only and does not validate CUDA execution of the candidate.",
            "The probe uses three deterministic synthetic noise fixtures (seed 20261234/5/6) and 4 teacher-forced greedy forward passes per fixture; it is a numerical sensitivity probe, not a task-quality or full-model accuracy benchmark.",
            "Candidate steps are teacher-forced on the FP16 greedy prefix; candidate_argmax_tokens_on_reference_prefix reports per-step top-1 decisions but does not measure long autoregressive drift beyond the 4-pass horizon.",
            "The candidate decoder is a temporary, non-published static QDQ weight-only per-output-channel symmetric INT8 evaluation artifact (lm_head MatMul_03783 excluded, activations stay FP16); it uses no calibration, QAT, or signed quantization accuracy threshold.",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_raw = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(out_raw)
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "report_sha256": hashlib.sha256(out_raw).hexdigest(),
                "summary": summary,
                "output": str(out_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
