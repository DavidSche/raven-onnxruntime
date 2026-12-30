#!/usr/bin/env python3
"""M1: L3/L4 embed_tokens + decoder validation against FP32 HF goldens.

L3: embed_tokens (exact), inputs_embeds, decoder hidden layers 0/1/2/27,
    hidden_last_pre_norm, pre-norm <OBJ> capture, KV cache on/off, and the
    deepstack-on vs deepstack-off contrast.
L4: prefill/decode last-token logits + top-k/margin diagnostics.

Both the debug decoder (internal layers) and the delivery decoder
(fp32/decoder.onnx) are validated.  Decode steps feed the ORT prefill present
KV (not golden KV) to exercise the real cache path.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import _common as C
import _reference as R
import _validate_util as U

KV_DEBUG_LAYERS = [0, 13, 27]
DECODE_KV_DEBUG_LAYERS = [0, 27]
PRECISION = "fp32"
TH = C.THRESHOLDS
DEBUG_ROOT = C.DEBUG_DIR
NP_DTYPE = np.float32
EXPECTED_DTYPE = "float32"


def check_tensor(name, ref, got, spec, *, exact: bool = False):
    return U.check_tensor(
        name, ref, got, spec, exact=exact, expected_dtype=EXPECTED_DTYPE
    )


def specs() -> dict[str, dict[str, Any]]:
    l3 = TH["L3"]
    l4 = TH["L4"]
    if PRECISION == "fp32":
        embed_spec = {
            "max_abs": l3["embed_tokens_max_abs"],
            "rtol": 0.0,
            "scale_rtol": 0.0,
            "mean_abs": l3["embed_tokens_max_abs"],
            "mean_rtol": 0.0,
            "cosine": 1.0,
        }
    else:
        embed_spec = {
            "max_abs": l3["embed_tokens_max_abs"],
            "rtol": l3["embed_tokens_rtol"],
            "scale_rtol": l3["embed_tokens_scale_rtol"],
            "mean_abs": l3["embed_tokens_mean_abs"],
            "mean_rtol": l3["embed_tokens_mean_rtol"],
            "cosine": l3["embed_tokens_cosine"],
        }
    return {
        "embed_exact": embed_spec,
        "inputs_embeds": {
            "max_abs": l3["inputs_embeds_max_abs"],
            "rtol": l3["inputs_embeds_rtol"],
            "scale_rtol": l3.get("inputs_embeds_scale_rtol", 0.0),
            "mean_abs": l3["inputs_embeds_mean_abs"],
            "mean_rtol": l3["inputs_embeds_mean_rtol"],
            "cosine": l3["inputs_embeds_cosine"],
        },
        "hidden": {
            "max_abs": l3["hidden_max_abs"],
            "rtol": l3["hidden_rtol"],
            "scale_rtol": l3.get("hidden_scale_rtol", 0.0),
            "mean_abs": l3["hidden_mean_abs"],
            "mean_rtol": l3["hidden_mean_rtol"],
            "cosine": l3["hidden_cosine"],
        },
        "logits": {
            "max_abs": l4["max_abs"],
            "rtol": l4["rtol"],
            "scale_rtol": l4.get("scale_rtol", 0.0),
            "mean_abs": l4["mean_abs"],
            "mean_rtol": l4["mean_rtol"],
            "cosine": l4["cosine"],
        },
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


def make_dense_deepstack(g: dict[str, np.ndarray]) -> list[np.ndarray]:
    ids = g["input_ids"]
    b, s = ids.shape
    mask = ids == C.IMAGE_TOKEN_ID
    if "visual_pos_mask" in g:
        golden_mask = g["visual_pos_mask"].astype(bool)
        if golden_mask.shape != mask.shape or not np.array_equal(golden_mask, mask):
            raise RuntimeError("visual_pos_mask != (input_ids == IMAGE_TOKEN_ID)")
    n_vis = int(mask.sum())
    for k in range(3):
        if g[f"vision_deepstack_{k}"].shape[0] != n_vis:
            raise RuntimeError("vision deepstack row count != image token count")
    dense = []
    for k in range(3):
        arr = np.zeros((b, s, C.T_HIDDEN), dtype=NP_DTYPE)
        rows = g[f"vision_deepstack_{k}"]
        for bi in range(b):
            count = int(mask[bi].sum())
            arr[bi, mask[bi], :] = rows[:count]
        dense.append(arr)
    return dense


def decoder_input_names_ok(sess, expected_inputs: list[str], expected_outputs: list[str]) -> dict[str, Any]:
    got_in = [i.name for i in sess.get_inputs()]
    got_out = [o.name for o in sess.get_outputs()]
    missing_in = [x for x in expected_inputs if x not in got_in]
    extra_in = [x for x in got_in if x not in expected_inputs]
    missing_out = [x for x in expected_outputs if x not in got_out]
    extra_out = [x for x in got_out if x not in expected_outputs]
    return {
        "input_count": len(got_in),
        "output_count": len(got_out),
        "inputs_match_contract": not missing_in and not extra_in,
        "outputs_match_contract": not missing_out and not extra_out,
        "missing_inputs": missing_in,
        "extra_inputs": extra_in,
        "missing_outputs": missing_out,
        "extra_outputs": extra_out,
    }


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
    """Build a capacity-contract decoder feed.

    `attention_mask` passed by validators uses logical length; the graph expects
    [B, capacity] with zeros for unused capacity slots. `past_seq_len` carries
    the logical prefix length. Past KV tensors are capacity-sized; if the next
    step needs a larger capacity, the valid prefix is copied into a new buffer.
    """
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
    for i in range(C.T_LAYERS):
        for kind in ("key", "value"):
            key = (i, kind)
            if past is not None and key in past:
                val = past[key]
                if int(val.shape[2]) != cap:
                    grown = np.zeros((b, C.T_KV_HEADS, cap, C.T_HEAD_DIM), dtype=NP_DTYPE)
                    old_cap = int(val.shape[2])
                    if old_cap > cap:
                        raise RuntimeError(f"KV capacity shrink {old_cap} -> {cap}")
                    grown[:, :, :old_cap, :] = val
                    val = grown
            else:
                val = np.zeros((b, C.T_KV_HEADS, cap, C.T_HEAD_DIM), dtype=NP_DTYPE)
            feed[f"past_key_values.{i}.{kind}"] = np.ascontiguousarray(val, dtype=NP_DTYPE)
    return feed


def check_present_kv(
    name: str,
    ref: np.ndarray,
    got: np.ndarray,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Compare logical prefix [..., :logical_len, :] of a capacity-sized output."""
    logical = int(ref.shape[2])
    if (
        got.ndim != ref.ndim
        or tuple(got.shape[:2]) != tuple(ref.shape[:2])
        or int(got.shape[2]) < logical
        or int(got.shape[3]) != int(ref.shape[3])
    ):
        raise RuntimeError(
            f"{name}: capacity output shape {got.shape} incompatible with golden {ref.shape}"
        )
    m = check_tensor(name, ref, got[:, :, :logical, :], spec)
    m["kv_capacity"] = int(got.shape[2])
    m["kv_logical_len"] = logical
    m["kv_prefix_match"] = bool(m["pass"])
    return m


def run_decoder(sess, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out_names = [o.name for o in sess.get_outputs()]
    res = sess.run(None, feed)
    return dict(zip(out_names, res))


def kv_from_ort_outputs(res: dict[str, np.ndarray]) -> dict[tuple[int, str], np.ndarray]:
    out = {}
    for i in range(C.T_LAYERS):
        for kind in ("key", "value"):
            name = f"present_key_values.{i}.{kind}"
            if name not in res:
                raise RuntimeError(f"missing ORT KV output {name}")
            out[(i, kind)] = res[name]
    return out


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


def embed_phase(doc: dict[str, Any], sp: dict[str, dict[str, Any]]) -> dict[str, Any]:
    path = C.precision_dir(PRECISION) / "embed_tokens.onnx"
    sess, load_s = U.make_session(path, intra_threads=4)
    cases: dict[str, Any] = {}
    try:
        in_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        U.log(f"embed_tokens.onnx inputs={in_names} outputs={out_names}")
        # Structural smoke: text-only / empty image_features (0 rows).
        ids_empty = np.array([[100, 200, 300]], dtype=np.int64)
        feats_empty = np.zeros((0, C.T_HIDDEN), dtype=NP_DTYPE)
        got_empty = sess.run(None, {
            "input_ids": ids_empty,
            "image_features": feats_empty,
        })[0]
        empty_smoke = {
            "shape": list(got_empty.shape),
            "dtype": str(got_empty.dtype),
            "finite": bool(np.isfinite(got_empty).all()),
            "pass": bool(
                list(got_empty.shape) == [1, 3, C.T_HIDDEN]
                and str(got_empty.dtype) == EXPECTED_DTYPE
                and np.isfinite(got_empty).all()
            ),
        }
        for case in doc["cases"]:
            cid = case["id"]
            gpath = C.GOLDEN_DIR / f"case_{cid}.npz"
            g = U.load_npz(gpath)
            res = sess.run(None, {
                "input_ids": np.ascontiguousarray(g["input_ids"]),
                "image_features": np.ascontiguousarray(g["vision_image_features"], dtype=NP_DTYPE),
            })[0]
            exact = check_tensor(
                "inputs_embeds", g["embed_ref"], res, sp["embed_exact"],
                exact=(PRECISION == "fp32"),
            )
            gate = check_tensor(
                "inputs_embeds", g["embed_ref"], res, sp["inputs_embeds"]
            )
            case_pass = bool(exact["pass"] and gate["pass"])
            cases[cid] = {
                "golden_file": gpath.name,
                "golden_sha256": C.sha256_file(gpath),
                "embed_exact": exact,
                "inputs_embeds": gate,
                "pass": case_pass,
            }
            U.log(
                f"embed {cid}: exact max={exact['max_abs']:.3e} pass={exact['pass']} "
                f"gate max={gate['max_abs']:.3e} mean={gate['mean_abs']:.3e} cos={gate['cosine']:.9f}"
            )
    finally:
        U.close_session(sess)
        gc.collect()
    return {
        "artifact": U.artifact_meta(path),
        "session_load_seconds": round(load_s, 3),
        "input_names": in_names,
        "output_names": out_names,
        "empty_image_features_smoke": empty_smoke,
        "cases": cases,
        "pass": bool(empty_smoke["pass"] and all(c["pass"] for c in cases.values())),
    }


def decoder_phase(doc: dict[str, Any], sp: dict[str, dict[str, Any]], *, debug: bool) -> dict[str, Any]:
    path = DEBUG_ROOT / "decoder_debug.onnx" if debug else C.precision_dir(PRECISION) / "decoder.onnx"
    label = "decoder_debug" if debug else "decoder_delivery"
    expected_inputs = ["inputs_embeds", "attention_mask", "position_ids", "past_seq_len"] + [
        f"deepstack_{k}" for k in range(3)
    ] + [
        f"past_key_values.{i}.{kind}"
        for i in range(C.T_LAYERS)
        for kind in ("key", "value")
    ]
    expected_outputs = ["logits", "hidden_last_pre_norm"] + [
        f"present_key_values.{i}.{kind}"
        for i in range(C.T_LAYERS)
        for kind in ("key", "value")
    ]
    if debug:
        expected_outputs += ["layer27_out"] + [
            f"layer{i}_{kind}" for i in range(3) for kind in ("pre", "post")
        ]
    sess = None
    try:
        sess, load_s = U.make_session(path, intra_threads=8)
    except Exception:
        try:
            sess, load_s = U.make_session(path, intra_threads=8)
        except Exception as e:
            U.log(f"{label} load failed: {e}")
            raise
    contract = decoder_input_names_ok(sess, expected_inputs, expected_outputs)
    U.log(f"{label}: load={load_s:.2f}s contract={contract['inputs_match_contract']}/"
          f"{contract['outputs_match_contract']} inputs={contract['input_count']} outputs={contract['output_count']}")
    if not (contract["inputs_match_contract"] and contract["outputs_match_contract"]):
        U.log(f"CONTRACT MISMATCH {label}: {contract}")
    cases: dict[str, Any] = {}
    try:
        for case in doc["cases"]:
            cid = case["id"]
            kind = case["kind"]
            gpath = C.GOLDEN_DIR / f"case_{cid}.npz"
            g = U.load_npz(gpath)
            dense = make_dense_deepstack(g)
            t_start = time.time()
            # Explicit L3 position/shape contract check (design §4.5.2).
            fixture_pos = np.ascontiguousarray(case["position_ids"], dtype=np.int64)
            fixture_mask = np.ascontiguousarray(case["attention_mask"], dtype=np.int64).reshape(1, -1)
            prefill_pos_shape = list(g["position_ids"].shape)
            prefill_pos_ok = bool(
                prefill_pos_shape == [3, 1, int(g["input_ids"].shape[1])]
                and str(g["position_ids"].dtype) == "int64"
                and fixture_pos.shape == g["position_ids"].shape
                and np.array_equal(g["position_ids"], fixture_pos)
            )
            prefill_mask_ok = bool(
                list(g["attention_mask"].shape) == [1, int(g["input_ids"].shape[1])]
                and np.array_equal(g["attention_mask"], fixture_mask)
            )
            decode_pos_checks = None
            if kind == "generate":
                decode_expected = int(g["position_ids"].max()) + 1
                decode_pos_shape = list(g["decode_position_ids"].shape)
                decode_pos_all_equal = bool(
                    np.array_equal(
                        g["decode_position_ids"],
                        np.full_like(g["decode_position_ids"], decode_expected, dtype=np.int64),
                    )
                )
                decode_pos_checks = {
                    "shape": decode_pos_shape,
                    "expected_shape": [3, 1, 1],
                    "dtype": str(g["decode_position_ids"].dtype),
                    "expected_value": decode_expected,
                    "all_axes_equal_expected": decode_pos_all_equal,
                    "formula": "prompt_max_position + 1 (broadcast across 3 axes / batch)",
                    "attention_mask_shape": list(g["decode_attention_mask"].shape),
                    "pass": bool(
                        decode_pos_shape == [3, 1, 1]
                        and str(g["decode_position_ids"].dtype) == "int64"
                        and decode_pos_all_equal
                    ),
                }
            position_checks = {
                "prefill": {
                    "shape": prefill_pos_shape,
                    "expected_shape": [3, 1, int(g["input_ids"].shape[1])],
                    "dtype": str(g["position_ids"].dtype),
                    "matches_fixture_position_ids": bool(
                        np.array_equal(g["position_ids"], fixture_pos)
                    ),
                    "fixture_position_ids_shape": list(fixture_pos.shape),
                    "axis_unique_counts": [int(np.unique(g["position_ids"][a]).size) for a in range(3)],
                    "attention_mask_shape": list(g["attention_mask"].shape),
                    "attention_mask_matches_fixture": prefill_mask_ok,
                    "sequence_len": int(g["input_ids"].shape[1]),
                    "pass": bool(prefill_pos_ok and prefill_mask_ok),
                },
                "decode": decode_pos_checks,
            }
            position_checks["pass"] = bool(
                position_checks["prefill"]["pass"]
                and (decode_pos_checks is None or decode_pos_checks["pass"])
            )
            res_pre = run_decoder(
                sess,
                make_decoder_feed(
                    g["embed_ref"], g["attention_mask"], g["position_ids"], dense, None
                ),
            )
            past_ort = kv_from_ort_outputs(res_pre)

            # ---------------- prefill comparisons ----------------
            pre: dict[str, Any] = {}
            pre["logits"] = check_logits(
                "prefill_logits", g["prefill_logits_last"], res_pre["logits"], sp
            )
            pre["hidden_last_pre_norm"] = check_tensor(
                "prefill_hidden_last_pre_norm",
                g["prefill_hidden_last_pre_norm"],
                res_pre["hidden_last_pre_norm"],
                sp["hidden"],
            )
            pre_kv = {}
            for li in KV_DEBUG_LAYERS:
                entry = {}
                for kind_kv in ("k", "v"):
                    name = "key" if kind_kv == "k" else "value"
                    ref = g[f"prefill_present_{kind_kv}_{li}"]
                    got = res_pre[f"present_key_values.{li}.{name}"]
                    entry[name] = check_present_kv(f"prefill_kv_{li}_{name}", ref, got, sp["hidden"])
                pre_kv[str(li)] = entry
            pre["kv"] = pre_kv
            if debug:
                pre["layer27_out"] = check_tensor(
                    "prefill_layer27_out",
                    g["prefill_layer27_out"],
                    res_pre["layer27_out"],
                    sp["hidden"],
                )
                layers = {}
                for li in range(3):
                    for suffix in ("pre", "post"):
                        key = f"layer{li}_{suffix}"
                        layers[key] = check_tensor(
                            f"prefill_{key}", g[f"prefill_{key}"], res_pre[key], sp["hidden"]
                        )
                pre["layers"] = layers

            # Deepstack-off branch: zero dense visual embeddings.
            zeros = [np.zeros_like(x) for x in dense]
            res_off = run_decoder(
                sess,
                make_decoder_feed(
                    g["embed_ref"], g["attention_mask"], g["position_ids"], zeros, None
                ),
            )
            off: dict[str, Any] = {}
            off["logits"] = check_logits(
                "off_logits", g["off_logits_last"], res_off["logits"], sp
            )
            off["hidden_last_pre_norm"] = check_tensor(
                "off_hidden_last_pre_norm",
                g["off_hidden_last_pre_norm"],
                res_off["hidden_last_pre_norm"],
                sp["hidden"],
            )
            if debug and cid == "square_1to1_1obj":
                off["layer27_out"] = check_tensor(
                    "off_layer27_out",
                    g["off_layer27_out"],
                    res_off["layer27_out"],
                    sp["hidden"],
                )
                for li in range(3):
                    off[f"layer{li}_post"] = check_tensor(
                        f"off_layer{li}_post",
                        g[f"off_layer{li}_post"],
                        res_off[f"layer{li}_post"],
                        sp["hidden"],
                    )
            hf_on_off_logits_gap = float(np.max(np.abs(
                g["prefill_logits_last"].astype(np.float64)
                - g["off_logits_last"].astype(np.float64)
            )))
            ort_on_err = float(pre["logits"]["max_abs"])
            ort_off_err = float(off["logits"]["max_abs"])
            off["contrast"] = {
                "hf_deepstack_on_vs_off_logits_max_abs": hf_on_off_logits_gap,
                "ort_on_error_vs_hf_on_max_abs": ort_on_err,
                "ort_off_error_vs_hf_off_max_abs": ort_off_err,
                "on_error_much_smaller_than_deepstack_effect": bool(
                    hf_on_off_logits_gap > 0.0 and ort_on_err < hf_on_off_logits_gap * 0.01
                ),
            }

            # ---------------- decode step ----------------
            dec: dict[str, Any] = {}
            if kind == "generate":
                emb2 = g["decode_inputs_embeds"]
                b2, s2 = emb2.shape[0], emb2.shape[1]
                ds2 = [np.zeros((b2, s2, C.T_HIDDEN), dtype=NP_DTYPE) for _ in range(3)]
                res_dec = run_decoder(
                    sess,
                    make_decoder_feed(
                        emb2,
                        g["decode_attention_mask"],
                        g["decode_position_ids"],
                        ds2,
                        past_ort,
                    ),
                )
                dec["logits"] = check_logits(
                    "decode_logits", g["decode_logits_last"], res_dec["logits"], sp
                )
                dec["hidden_last_pre_norm"] = check_tensor(
                    "decode_hidden_last_pre_norm",
                    g["decode_hidden_last_pre_norm"],
                    res_dec["hidden_last_pre_norm"],
                    sp["hidden"],
                )
                dec_kv = {}
                for li in DECODE_KV_DEBUG_LAYERS:
                    entry = {}
                    for kind_kv in ("k", "v"):
                        name = "key" if kind_kv == "k" else "value"
                        ref = g[f"decode_present_{kind_kv}_{li}"]
                        got = res_dec[f"present_key_values.{li}.{name}"]
                        entry[name] = check_present_kv(
                            f"decode_kv_{li}_{name}", ref, got, sp["hidden"]
                        )
                    dec_kv[str(li)] = entry
                dec["kv"] = dec_kv
                expected_next = int(g["decode_next_token_id"][0, 0])
                got_next = int(np.argmax(res_pre["logits"].reshape(-1)))
                dec["next_token"] = {
                    "expected": expected_next,
                    "got": got_next,
                    "match": bool(expected_next == got_next),
                }

            # ---------------- teacher-forced <OBJ> capture ----------------
            obj_capture = None
            if kind == "teacher_obj":
                oi = int(case["obj_token_index"])
                if int(g["input_ids"][0, oi]) != C.OBJ_TOKEN_ID:
                    raise RuntimeError(f"{cid}: golden obj token id mismatch")
                ref_obj = g["obj_pre_norm_hidden"]
                if debug:
                    got_obj = np.ascontiguousarray(res_pre["layer27_out"][0, oi, :])
                    path_note = "decoder_debug.layer27_out[0, obj_index]"
                else:
                    # Causal prefix truncated at <OBJ>: last-token output equals
                    # pre-final-norm hidden at <OBJ>.
                    sl = slice(0, oi + 1)
                    dense_trunc = [x[:, sl, :] for x in dense]
                    res_trunc = run_decoder(
                        sess,
                        make_decoder_feed(
                            g["embed_ref"][:, sl, :],
                            g["attention_mask"][:, sl],
                            g["position_ids"][:, :, sl],
                            dense_trunc,
                            None,
                        ),
                    )
                    got_obj = np.ascontiguousarray(res_trunc["hidden_last_pre_norm"][0, 0, :])
                    path_note = "decoder_delivery.hidden_last_pre_norm (prefix truncated at <OBJ>)"
                obj_m = check_tensor(
                    f"obj_pre_norm_hidden[{oi}]", ref_obj, got_obj, sp["hidden"]
                )
                obj_capture = {
                    "obj_token_index": oi,
                    "input_token_id": int(g["input_ids"][0, oi]),
                    "is_obj_token": bool(int(g["input_ids"][0, oi]) == C.OBJ_TOKEN_ID),
                    "source": path_note,
                    "hidden_pre_final_rmsnorm": True,
                    "expected_obj_hidden_sha256": case.get("expected_obj_hidden_sha256"),
                    "ort_obj_hidden_sha256": R.sha256_f32(got_obj)
                    if hasattr(R, "sha256_f32")
                    else C.sha256_bytes(np.ascontiguousarray(got_obj, dtype=np.float32).tobytes()),
                    "metrics": obj_m,
                    "pass": bool(obj_m["pass"]),
                }

            # ---------------- summary per case ----------------
            l3_tensors: dict[str, dict[str, Any]] = {
                "prefill_hidden_last_pre_norm": pre["hidden_last_pre_norm"],
            }
            for li, entry in pre["kv"].items():
                for name, m in entry.items():
                    l3_tensors[f"prefill_kv_{li}_{name}"] = m
            if debug:
                l3_tensors["prefill_layer27_out"] = pre["layer27_out"]
                for k, m in pre["layers"].items():
                    l3_tensors[f"prefill_{k}"] = m
            if kind == "generate":
                l3_tensors["decode_hidden_last_pre_norm"] = dec["hidden_last_pre_norm"]
                for li, entry in dec["kv"].items():
                    for name, m in entry.items():
                        l3_tensors[f"decode_kv_{li}_{name}"] = m
            l3_tensors["off_hidden_last_pre_norm"] = off["hidden_last_pre_norm"]
            if debug and cid == "square_1to1_1obj":
                l3_tensors["off_layer27_out"] = off["layer27_out"]
                for li in range(3):
                    l3_tensors[f"off_layer{li}_post"] = off[f"layer{li}_post"]
            if obj_capture is not None:
                l3_tensors["obj_pre_norm_hidden"] = obj_capture["metrics"]
            l3_summary = U.tensor_summary(l3_tensors)
            l3_summary["pass"] = bool(
                l3_summary["pass"]
                and position_checks["pass"]
                and off["contrast"]["on_error_much_smaller_than_deepstack_effect"]
                and (obj_capture is None or obj_capture["pass"])
                and (not kind == "generate" or dec["next_token"]["match"])
            )

            l4_tensors = {
                "prefill_logits": pre["logits"],
                "off_logits": off["logits"],
            }
            if kind == "generate":
                l4_tensors["decode_logits"] = dec["logits"]
            l4_summary = U.tensor_summary(l4_tensors)

            cases[cid] = {
                "golden_file": gpath.name,
                "golden_sha256": C.sha256_file(gpath),
                "kind": kind,
                "sequence_len": int(g["input_ids"].shape[1]),
                "position_checks": position_checks,
                "image_grid_thw": g["image_grid_thw"].tolist(),
                "prefill": pre,
                "decode": dec if kind == "generate" else None,
                "off_branch": off,
                "obj_capture": obj_capture,
                "L3": {"tensors": l3_tensors, "summary": l3_summary},
                "L4": {"tensors": l4_tensors, "summary": l4_summary},
                "run_seconds": round(time.time() - t_start, 3),
            }
            U.log(
                f"{label} {cid}: L3 pass={l3_summary['pass']} "
                f"(failed={l3_summary['failed_tensors'][:3]}) "
                f"L4 pass={l4_summary['pass']} "
                f"(logits max={pre['logits']['max_abs']:.3e} "
                f"mean={pre['logits']['mean_abs']:.3e} top1={pre['logits']['topk']['top1_match']})"
            )
            del g, dense, res_pre, past_ort, res_off
            gc.collect()
    finally:
        U.close_session(sess)
        gc.collect()
    return {
        "artifact": U.artifact_meta(path),
        "session_load_seconds": round(load_s, 3),
        "contract": contract,
        "cases": cases,
        "L3_pass": bool(all(c["L3"]["summary"]["pass"] for c in cases.values())),
        "L4_pass": bool(all(c["L4"]["summary"]["pass"] for c in cases.values())),
    }


def main() -> int:
    global PRECISION, TH, DEBUG_ROOT, NP_DTYPE, EXPECTED_DTYPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = ap.parse_args()
    PRECISION = args.precision
    TH = C.thresholds_for(PRECISION)
    DEBUG_ROOT = C.DEBUG_DIR if PRECISION == "fp32" else C.DEBUG_FP16_DIR
    NP_DTYPE = C.precision_np_dtype(PRECISION)
    EXPECTED_DTYPE = "float32" if PRECISION == "fp32" else "float16"
    t0 = time.time()
    C.ensure_dirs()
    doc = C.load_json(C.FIXTURE_DIR / "m1_golden.json")
    src = U.verify_sources()
    sp = specs()
    embed = embed_phase(doc, sp)
    dbg = decoder_phase(doc, sp, debug=True)
    delivery = decoder_phase(doc, sp, debug=False)

    sample_ids = [c["id"] for c in doc["cases"]]
    report = U.std_header(
        "tools/vlm_m1/05_validate_text.py", ["L3", "L4"], sample_ids=sample_ids,
        precision=PRECISION,
    )
    report["source_files"] = src
    report["embed_tokens"] = embed
    report["decoder_debug"] = dbg
    report["decoder_delivery"] = delivery

    l3_failed = []
    l4_failed = []
    if not embed["pass"]:
        l3_failed.append("embed_tokens")
    for lab, sec in (("decoder_debug", dbg), ("decoder_delivery", delivery)):
        if not sec["contract"]["inputs_match_contract"] or not sec["contract"]["outputs_match_contract"]:
            l3_failed.append(f"{lab}:contract")
            l4_failed.append(f"{lab}:contract")
        for cid, c in sec["cases"].items():
            for t in c["L3"]["summary"]["failed_tensors"]:
                l3_failed.append(f"{lab}.{cid}.{t}")
            for t in c["L4"]["summary"]["failed_tensors"]:
                l4_failed.append(f"{lab}.{cid}.{t}")
    summary = {
        "L3_pass": bool(embed["pass"] and dbg["L3_pass"] and delivery["L3_pass"]),
        "L4_pass": bool(dbg["L4_pass"] and delivery["L4_pass"]),
        "embed_tokens_pass": embed["pass"],
        "decoder_debug_L3_pass": dbg["L3_pass"],
        "decoder_debug_L4_pass": dbg["L4_pass"],
        "decoder_delivery_L3_pass": delivery["L3_pass"],
        "decoder_delivery_L4_pass": delivery["L4_pass"],
        "L3_failed": l3_failed,
        "L4_failed": l4_failed,
        "duration_seconds": round(time.time() - t0, 2),
    }
    report["summary"] = summary
    report["pass"] = bool(summary["L3_pass"] and summary["L4_pass"])
    U.write_report(
        f"validation_L3_L4_text_{PRECISION}.json" if PRECISION != "fp32" else "validation_L3_L4_text.json",
        report,
    )
    U.log(f"DONE L3={summary['L3_pass']} L4={summary['L4_pass']} "
          f"total={summary['duration_seconds']}s L3_failed={l3_failed[:10]} L4_failed={l4_failed[:10]}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
