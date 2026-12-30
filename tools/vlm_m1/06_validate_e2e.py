#!/usr/bin/env python3
"""M1: L5 end-to-end greedy generation with the delivery ONNX graphs.

Pipeline per case (all three delivery graphs):
  vision.onnx -> image_features/deepstack
  embed_tokens.onnx -> inputs_embeds
  decoder.onnx -> prefill logits/present KV
  decoder.onnx + embed_tokens.onnx -> incremental greedy decode

Greedy rule matches transformers FP32 golden generation settings:
  do_sample=False, max_new_tokens=96, repetition_penalty=1.05,
  eos_token_id=[151645, 151643]; top-k/top-p/temperature warpers are only
  applied by transformers when do_sample=True, so for temperature=0 greedy
  they are skipped and no RNG is consumed.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import _common as C
import _reference as R
import _validate_util as U

MAX_NEW_TOKENS = 96
PENALTY = 1.05
EOS_IDS = set(C.EOS_TOKEN_IDS)
PRECISION = "fp32"
TH = C.THRESHOLDS
NP_DTYPE = np.float32
EXPECTED_DTYPE = "float32"
EXPECTED_ORT_TYPE = "tensor(float)"


def check_tensor(name, ref, got, spec, *, exact: bool = False):
    return U.check_tensor(
        name, ref, got, spec, exact=exact, expected_dtype=EXPECTED_DTYPE
    )


def specs() -> dict[str, dict[str, Any]]:
    l4 = TH["L4"]
    l3 = TH["L3"]
    return {
        "logits": {
            "max_abs": l4["max_abs"],
            "rtol": l4["rtol"],
            "scale_rtol": l4.get("scale_rtol", 0.0),
            "mean_abs": l4["mean_abs"],
            "mean_rtol": l4["mean_rtol"],
            "cosine": l4["cosine"],
        },
        "hidden": {
            "max_abs": l3["hidden_max_abs"],
            "rtol": l3["hidden_rtol"],
            "scale_rtol": l3.get("hidden_scale_rtol", 0.0),
            "mean_abs": l3["hidden_mean_abs"],
            "mean_rtol": l3["hidden_mean_rtol"],
            "cosine": l3["hidden_cosine"],
        },
    }


def apply_repetition_penalty(logits: np.ndarray, seen_ids: set[int], penalty: float = PENALTY) -> np.ndarray:
    """Exact semantics of transformers RepetitionPenaltyLogitsProcessor (2D)."""
    scores = np.asarray(logits, dtype=np.float32).reshape(-1).copy()
    idx = np.fromiter(sorted(seen_ids), dtype=np.int64)
    vals = scores[idx]
    vals = np.where(vals < 0, vals * np.float32(penalty), vals / np.float32(penalty)).astype(np.float32)
    scores[idx] = vals
    return scores


def top2_info(logits: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(logits, dtype=np.float32).reshape(-1)
    # stable top-2 (ties resolved toward smaller token id as np.argmax)
    top1 = int(np.argmax(flat))
    masked = flat.copy()
    masked[top1] = -np.inf
    top2 = int(np.argmax(masked))
    return {
        "top1_token": top1,
        "top1_logit": float(flat[top1]),
        "top2_token": top2,
        "top2_logit": float(flat[top2]),
        "margin": float(flat[top1] - flat[top2]),
    }


def box_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 1.0 if area_a == 0.0 and area_b == 0.0 else 0.0
    return float(inter / union)


def task_iou(ref_boxes: list[list[float]], pred_boxes: list[list[float]]) -> dict[str, Any]:
    if len(ref_boxes) == 0 and len(pred_boxes) == 0:
        return {"iou": 1.0, "matched": 0, "ref_count": 0, "pred_count": 0, "pairs": []}
    if len(ref_boxes) == 0 or len(pred_boxes) == 0:
        return {
            "iou": 0.0,
            "matched": 0,
            "ref_count": len(ref_boxes),
            "pred_count": len(pred_boxes),
            "pairs": [],
        }
    # Greedy best-IoU pairing; unmatched boxes count as IoU 0.
    unused = set(range(len(pred_boxes)))
    pairs = []
    total = 0.0
    for ri, rb in enumerate(ref_boxes):
        best_pi = None
        best_v = -1.0
        for pi in sorted(unused):
            v = box_iou(rb, pred_boxes[pi])
            if v > best_v:
                best_v = v
                best_pi = pi
        if best_pi is not None:
            unused.remove(best_pi)
            total += best_v
            pairs.append({"ref_index": ri, "pred_index": best_pi, "iou": best_v})
    denom = max(len(ref_boxes), len(pred_boxes))
    return {
        "iou": float(total / denom) if denom else 1.0,
        "matched": len(pairs),
        "ref_count": len(ref_boxes),
        "pred_count": len(pred_boxes),
        "pairs": pairs,
    }


def make_dense_deepstack(ids: np.ndarray, vision_ds: list[np.ndarray]) -> list[np.ndarray]:
    mask = ids == C.IMAGE_TOKEN_ID
    b, s = ids.shape
    n_vis = int(mask.sum())
    for k in range(3):
        if vision_ds[k].shape[0] != n_vis:
            raise RuntimeError(f"deepstack_{k} rows {vision_ds[k].shape[0]} != image tokens {n_vis}")
    dense = []
    for k in range(3):
        arr = np.zeros((b, s, C.T_HIDDEN), dtype=NP_DTYPE)
        arr[0, mask[0], :] = vision_ds[k]
        dense.append(arr)
    return dense


def _next_pow2(n: int) -> int:
    cap = 1
    while cap < n:
        cap *= 2
    return cap


def make_decoder_feed(
    emb: np.ndarray,
    attn: np.ndarray,
    pos: np.ndarray,
    dense_ds: list[np.ndarray],
    past: dict[tuple[int, str], np.ndarray] | None,
) -> dict[str, np.ndarray]:
    """Capacity-contract feed: logical attention mask padded to capacity and
    past_seq_len scalar carrying the logical prefix length. Grows past KV when
    logical_total exceeds current capacity (mirrors Go ensureCapacity)."""
    b, s = int(emb.shape[0]), int(emb.shape[1])
    logical_total = int(attn.shape[1])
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
    attn_cap[:, :logical_total] = attn[:, :logical_total]
    feed: dict[str, np.ndarray] = {
        "inputs_embeds": np.ascontiguousarray(emb, dtype=NP_DTYPE),
        "attention_mask": np.ascontiguousarray(attn_cap, dtype=np.int64),
        "position_ids": np.ascontiguousarray(pos, dtype=np.int64),
        "past_seq_len": np.array([past_len], dtype=np.int64),
    }
    for k in range(3):
        feed[f"deepstack_{k}"] = np.ascontiguousarray(dense_ds[k], dtype=NP_DTYPE)
    for i in range(C.T_LAYERS):
        for kind in ("key", "value"):
            if past is not None and (i, kind) in past:
                val = past[(i, kind)]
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


def kv_from_res(res: dict[str, np.ndarray]) -> dict[tuple[int, str], np.ndarray]:
    out = {}
    for i in range(C.T_LAYERS):
        for kind in ("key", "value"):
            out[(i, kind)] = res[f"present_key_values.{i}.{kind}"]
    return out


def run_decoder(sess, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    names = [o.name for o in sess.get_outputs()]
    return dict(zip(names, sess.run(None, feed)))


def logits_diag(ref: np.ndarray, got: np.ndarray, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    l4 = TH["L4"]
    m = check_tensor("logits", ref, got, spec)
    tm = R.logits_topk_metrics(
        ref,
        got,
        near_tie_margin=l4["near_tie_margin"],
        boundary_rtol=l4.get("topk_boundary_rtol", 0.0),
    )
    checks = {
        "top1_match_or_near_tie": bool(tm["near_tie"] or tm["top1_match"]),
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
    m["topk"] = tm
    m["topk_gate"] = {"checks": checks, "pass": all(checks.values())}
    m["pass"] = bool(m["pass"] and all(checks.values()))
    m["pass_threshold_model"] = m["pass"]
    m["pass_v2"] = m["pass"]
    return m, tm


def main() -> int:
    global PRECISION, TH, NP_DTYPE, EXPECTED_DTYPE, EXPECTED_ORT_TYPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = ap.parse_args()
    PRECISION = args.precision
    TH = C.thresholds_for(PRECISION)
    NP_DTYPE = C.precision_np_dtype(PRECISION)
    EXPECTED_DTYPE = "float32" if PRECISION == "fp32" else "float16"
    EXPECTED_ORT_TYPE = "tensor(float)" if PRECISION == "fp32" else "tensor(float16)"
    t_all = time.time()
    C.ensure_dirs()
    doc = C.load_json(C.FIXTURE_DIR / "m1_golden.json")
    src = U.verify_sources()
    sp = specs()

    from tokenizers import Tokenizer

    tok_path = C.SOURCE_DIR / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    tok_hash = {"tokenizer.json": C.sha256_file(tok_path)}
    processor_path = C.SOURCE_DIR / "processor_config.json"
    proc_hash = {"processor_config.json": C.sha256_file(processor_path)}
    # fixture-supplied prompt metadata hash for provenance
    fixture_hash = C.sha256_file(C.FIXTURE_DIR / "m1_golden.json")

    vision_path = C.precision_dir(PRECISION) / "vision.onnx"
    embed_path = C.precision_dir(PRECISION) / "embed_tokens.onnx"
    decoder_path = C.precision_dir(PRECISION) / "decoder.onnx"
    load_times: dict[str, float] = {}
    sessions = {}
    for name, path, threads in (
        ("vision", vision_path, 4),
        ("embed_tokens", embed_path, 4),
        ("decoder", decoder_path, 8),
    ):
        sess, elapsed = U.make_session(path, intra_threads=threads)
        sessions[name] = sess
        load_times[name] = round(elapsed, 3)
    sv, se, sd = sessions["vision"], sessions["embed_tokens"], sessions["decoder"]
    # Contract checks
    contracts = {
        "vision_inputs": [i.name for i in sv.get_inputs()],
        "vision_outputs": [o.name for o in sv.get_outputs()],
        "embed_inputs": [i.name for i in se.get_inputs()],
        "embed_outputs": [o.name for o in se.get_outputs()],
        "decoder_inputs": [i.name for i in sd.get_inputs()],
        "decoder_outputs": [o.name for o in sd.get_outputs()],
    }
    def _io_dtypes(sess):
        return {
            "inputs": {i.name: i.type for i in sess.get_inputs()},
            "outputs": {o.name: o.type for o in sess.get_outputs()},
        }
    dtypes = {
        "vision": _io_dtypes(sv),
        "embed_tokens": _io_dtypes(se),
        "decoder": _io_dtypes(sd),
    }
    dtype_ok = True
    int_inputs = {"image_grid_thw", "input_ids", "attention_mask", "position_ids", "past_seq_len"}
    for graph, io in dtypes.items():
        for section in ("inputs", "outputs"):
            for name, typ in io[section].items():
                if section == "inputs" and name in int_inputs:
                    want = "tensor(int64)"
                else:
                    want = EXPECTED_ORT_TYPE
                if typ != want:
                    dtype_ok = False
    contract_ok = {
        "dtypes": dtype_ok,
        "vision": contracts["vision_inputs"]
        == [x["name"] for x in C.GRAPH_CONTRACT["graphs"]["vision"]["inputs"]]
        and contracts["vision_outputs"]
        == [x["name"] for x in C.GRAPH_CONTRACT["graphs"]["vision"]["outputs"]],
        "embed_tokens": contracts["embed_inputs"] == ["input_ids", "image_features"]
        and contracts["embed_outputs"] == ["inputs_embeds"],
        "decoder": len(contracts["decoder_inputs"]) == 63
        and "past_seq_len" in contracts["decoder_inputs"]
        and len(contracts["decoder_outputs"]) == 58
        and "logits" in contracts["decoder_outputs"]
        and "hidden_last_pre_norm" in contracts["decoder_outputs"],
    }
    U.log(f"loads={load_times} contract_ok={contract_ok}")
    if not all(contract_ok.values()):
        raise RuntimeError(f"delivery contract mismatch: {contract_ok} {contracts}")

    cases_out: dict[str, Any] = {}
    near_tie_samples: list[dict[str, Any]] = []
    run_one = [c for c in doc["cases"] if c["kind"] == "generate"]
    U.log(f"running L5 end-to-end greedy case count={len(run_one)}")
    try:
        for case in run_one:
            cid = case["id"]
            t0 = time.time()
            gpath = C.GOLDEN_DIR / f"case_{cid}.npz"
            g = U.load_npz(gpath)
            expected = case["expected"]
            exp_ids = [int(x) for x in expected["generated_token_ids"]]
            exp_boxes = [list(map(float, b)) for b in expected["task_boxes"]]
            exp_seg_boxes = [list(map(float, b)) for b in expected["parse_seg_boxes"]]
            ids = g["input_ids"].astype(np.int64)
            attn = g["attention_mask"].astype(np.int64)
            pos_prompt = g["position_ids"].astype(np.int64)
            b, s = ids.shape
            assert b == 1 and pos_prompt.shape == (3, 1, s)
            prompt_ids = [int(x) for x in ids[0].tolist()]
            max_prompt_pos = int(pos_prompt.max())
            rope_delta = max_prompt_pos + 1 - s
            if "rope_delta" in case and int(case["rope_delta"]) != rope_delta:
                raise RuntimeError(f"{cid}: rope_delta mismatch {rope_delta} vs {case['rope_delta']}")

            # ---------------- ONNX pipeline prefill ----------------
            vis_feat, *vis_ds = sv.run(None, U.input_feed(sv, {
                "pixel_values": np.ascontiguousarray(g["pixel_values"], dtype=NP_DTYPE),
                "image_grid_thw": g["image_grid_thw"],
            }))
            emb = se.run(None, U.input_feed(se, {
                "input_ids": ids,
                "image_features": vis_feat,
            }))[0]
            dense_ds = make_dense_deepstack(ids, vis_ds)
            res_pre = run_decoder(
                sd,
                make_decoder_feed(emb, attn, pos_prompt, dense_ds, None),
            )
            logits = np.asarray(res_pre["logits"], dtype=np.float32).reshape(-1)

            # Diagnostics against golden prefill logits (L4 + top-k).
            pre_l4, pre_tm = logits_diag(g["prefill_logits_last"], res_pre["logits"].reshape(1, -1), sp["logits"])
            raw_top = top2_info(logits)
            pen_logits = apply_repetition_penalty(logits, set(prompt_ids))
            first_token = int(np.argmax(pen_logits))
            golden_next_id = int(g["decode_next_token_id"][0, 0])
            prefill_info = {
                "logits_vs_golden": pre_l4,
                "topk_vs_golden": pre_tm,
                "raw_top": raw_top,
                "near_tie": bool(raw_top["margin"] < TH["L4"]["near_tie_margin"]),
                "raw_next_token": raw_top["top1_token"],
                "golden_decode_next_token_id": golden_next_id,
                "raw_matches_golden_next_token": bool(raw_top["top1_token"] == golden_next_id),
                "penalized_next_token": first_token,
                "expected_first_generated_token": int(exp_ids[0]) if exp_ids else None,
                "penalized_matches_expected_first_token": bool(exp_ids and first_token == exp_ids[0]),
                "golden_prefill_top5_tokens": case.get("prefill_top5_tokens"),
                "ort_raw_top5_tokens": [int(x) for x in np.argsort(-logits.astype(np.float64), kind="stable")[:5].tolist()],
            }
            if prefill_info["near_tie"]:
                near_tie_samples.append({
                    "case_id": cid,
                    "stage": "prefill",
                    "margin": raw_top["margin"],
                    "top1_token": raw_top["top1_token"],
                    "top2_token": raw_top["top2_token"],
                })

            # ---------------- greedy decode loop ----------------
            decoded: list[int] = []
            step_infos: list[dict[str, Any]] = []
            decode_step1: dict[str, Any] | None = None
            past = kv_from_res(res_pre)
            cur_logits = logits
            cur_top = raw_top
            stopped = False
            while len(decoded) < MAX_NEW_TOKENS:
                seen = set(prompt_ids + decoded)
                pen = apply_repetition_penalty(cur_logits, seen)
                tok_id = int(np.argmax(pen))
                decoded.append(tok_id)
                step_infos.append({
                    "step": len(decoded) - 1,
                    "token_id": tok_id,
                    "margin": cur_top["margin"],
                    "raw_top1": cur_top["top1_token"],
                    "raw_top2": cur_top["top2_token"],
                })
                if tok_id in EOS_IDS:
                    stopped = True
                    break
                if len(decoded) >= MAX_NEW_TOKENS:
                    break
                # Feed this token into the decoder to get next logits.
                emb_step = se.run(None, U.input_feed(se, {
                    "input_ids": np.array([[tok_id]], dtype=np.int64),
                    "image_features": np.zeros((0, C.T_HIDDEN), dtype=NP_DTYPE),
                }))[0]
                attn_step = np.concatenate(
                    [attn, np.ones((1, len(decoded)), dtype=np.int64)], axis=1
                )
                pos_val = max_prompt_pos + len(decoded)
                pos_step = np.full((3, 1, 1), pos_val, dtype=np.int64)
                ds_step = [np.zeros((1, 1, C.T_HIDDEN), dtype=NP_DTYPE) for _ in range(3)]
                res_step = run_decoder(
                    sd,
                    make_decoder_feed(emb_step, attn_step, pos_step, ds_step, past),
                )
                past = kv_from_res(res_step)
                cur_logits = np.asarray(res_step["logits"], dtype=np.float32).reshape(-1)
                cur_top = top2_info(cur_logits)

                if len(decoded) == 1:
                    # First incremental step: compare with golden decode probe.
                    m = check_tensor(
                        "decode_logits_vs_golden",
                        g["decode_logits_last"],
                        res_step["logits"],
                        sp["logits"],
                    )
                    tm = R.logits_topk_metrics(
                        g["decode_logits_last"], res_step["logits"],
                        near_tie_margin=TH["L4"]["near_tie_margin"],
                    )
                    hm = check_tensor(
                        "decode_hidden_vs_golden",
                        g["decode_hidden_last_pre_norm"],
                        res_step["hidden_last_pre_norm"],
                        sp["hidden"],
                    )
                    pen_next = apply_repetition_penalty(cur_logits, set(prompt_ids + decoded))
                    next_token = int(np.argmax(pen_next))
                    decode_step1 = {
                        "fed_token_id": tok_id,
                        "fed_matches_golden_decode_next_token_id": bool(tok_id == golden_next_id),
                        "logits_vs_golden": m,
                        "topk_vs_golden": tm,
                        "hidden_vs_golden": hm,
                        "raw_top": cur_top,
                        "raw_matches_golden_next_token": bool(cur_top["top1_token"] == golden_next_id),
                        "penalized_next_token": next_token,
                        "expected_second_generated_token": int(exp_ids[1]) if len(exp_ids) > 1 else None,
                        "penalized_matches_expected_second_token": bool(
                            len(exp_ids) > 1 and next_token == exp_ids[1]
                        ),
                    }
                    if cur_top["margin"] < TH["L4"]["near_tie_margin"]:
                        near_tie_samples.append({
                            "case_id": cid,
                            "stage": "decode_step1",
                            "margin": cur_top["margin"],
                            "top1_token": cur_top["top1_token"],
                            "top2_token": cur_top["top2_token"],
                        })

            # ---------------- parse + L5 task metrics ----------------
            pred_text = tok.decode(decoded, skip_special_tokens=False)
            pred_syntax_ok = bool(C.response_syntax_ok(pred_text))
            pred_seg_boxes = C.parse_seg_boxes(pred_text)
            pred_boxes = C.parse_task_boxes(pred_text)
            pred_obj_positions = [i for i, t in enumerate(decoded) if t == C.OBJ_TOKEN_ID]
            pred_coord_ids = [t for t in decoded if C.is_coord_token_id(t)]
            exp_obj_positions = [int(x) for x in expected["obj_token_positions"]]
            exp_coord_ids = [int(x) for x in expected["coordinate_token_ids"]]
            exp_obj_count = int(expected["obj_token_count"])
            pred_obj_count = len(pred_obj_positions)
            exp_empty = len(exp_boxes) == 0
            pred_empty = len(pred_boxes) == 0
            reached_eos = bool(decoded and decoded[-1] in EOS_IDS)
            truncated = bool(len(decoded) >= MAX_NEW_TOKENS)
            exp_reached_eos = bool(expected["reached_eos"])
            exp_truncated = bool(expected["truncated_at_max_new_tokens"])
            stop_correct = bool(reached_eos == exp_reached_eos and truncated == exp_truncated)

            token_matches = sum(1 for a, b_ in zip(decoded, exp_ids) if a == b_)
            token_denom = max(len(decoded), len(exp_ids), 1)
            token_match_rate = float(token_matches / token_denom)
            greedy_exact = decoded == exp_ids
            coord_matches = sum(1 for a, b_ in zip(pred_coord_ids, exp_coord_ids) if a == b_)
            if len(pred_coord_ids) == 0 and len(exp_coord_ids) == 0:
                coord_denom = 0
                coord_match_rate = 1.0
            else:
                coord_denom = max(len(pred_coord_ids), len(exp_coord_ids))
                coord_match_rate = float(coord_matches / coord_denom)
            obj_count_match = bool(pred_obj_count == exp_obj_count)
            obj_position_match = bool(pred_obj_positions == exp_obj_positions)
            iou_info = task_iou(exp_boxes, pred_boxes)
            seg_iou_info = task_iou(exp_seg_boxes, pred_seg_boxes)

            case_checks = {
                "parse_success": pred_syntax_ok,
                "stop_correct": stop_correct,
                "greedy_exact": bool(greedy_exact),
                "obj_count_match": obj_count_match,
                "obj_position_match": obj_position_match,
                "boxes_nonempty_consistent": bool(exp_empty == pred_empty),
            }
            cases_out[cid] = {
                "golden_file": gpath.name,
                "golden_sha256": C.sha256_file(gpath),
                "task": case.get("task"),
                "prompt_len": s,
                "rope_delta": rope_delta,
                "expected": {
                    "generated_token_ids": exp_ids,
                    "generated_token_count": len(exp_ids),
                    "generated_text": expected["generated_text"],
                    "parse_seg_boxes": exp_seg_boxes,
                    "task_boxes": exp_boxes,
                    "obj_token_positions": exp_obj_positions,
                    "obj_token_count": exp_obj_count,
                    "coordinate_token_ids": exp_coord_ids,
                    "coordinate_token_count": len(exp_coord_ids),
                    "response_syntax_ok": bool(expected["response_syntax_ok"]),
                    "reached_eos": exp_reached_eos,
                    "truncated_at_max_new_tokens": exp_truncated,
                },
                "predicted": {
                    "generated_token_ids": decoded,
                    "generated_token_count": len(decoded),
                    "generated_text": pred_text,
                    "response_syntax_ok": pred_syntax_ok,
                    "parse_seg_boxes": pred_seg_boxes,
                    "task_boxes": pred_boxes,
                    "obj_token_positions": pred_obj_positions,
                    "obj_token_count": pred_obj_count,
                    "coordinate_token_ids": pred_coord_ids,
                    "coordinate_token_count": len(pred_coord_ids),
                    "reached_eos": reached_eos,
                    "truncated_at_max_new_tokens": truncated,
                    "empty_prediction": pred_empty,
                },
                "prefill": prefill_info,
                "decode_step1": decode_step1,
                "generation": {
                    "steps": step_infos,
                    "step_count": len(decoded),
                    "min_margin": min((x["margin"] for x in step_infos), default=0.0),
                    "near_tie_steps": [
                        x for x in step_infos if x["margin"] < TH["L4"]["near_tie_margin"]
                    ],
                },
                "metrics": {
                    "parse_success": pred_syntax_ok,
                    "stop_correct": stop_correct,
                    "greedy_exact": bool(greedy_exact),
                    "token_matches": token_matches,
                    "token_denom": token_denom,
                    "token_match_rate": token_match_rate,
                    "coord_matches": coord_matches,
                    "coord_denom": coord_denom,
                    "coord_token_match_rate": coord_match_rate,
                    "coord_exact_sequence": pred_coord_ids == exp_coord_ids,
                    "obj_count_expected": exp_obj_count,
                    "obj_count_pred": pred_obj_count,
                    "obj_count_match": obj_count_match,
                    "obj_position_expected": exp_obj_positions,
                    "obj_position_pred": pred_obj_positions,
                    "obj_position_match": obj_position_match,
                    "task_iou": iou_info["iou"],
                    "task_iou_details": iou_info,
                    "seg_parse_iou": seg_iou_info["iou"],
                    "seg_parse_iou_details": seg_iou_info,
                    "empty_expected": exp_empty,
                    "empty_pred": pred_empty,
                    "boxes_nonempty_consistent": bool(exp_empty == pred_empty),
                },
                "checks": case_checks,
                "run_seconds": round(time.time() - t0, 3),
            }
            U.log(
                f"L5 {cid}: greedy_exact={greedy_exact} tokens={len(decoded)}/{len(exp_ids)} "
                f"loss_matches={token_matches}/{token_denom} boxes={len(pred_boxes)}/{len(exp_boxes)} "
                f"iou={iou_info['iou']:.4f} syntax={pred_syntax_ok} eos={reached_eos} "
                f"pre tokmatch={prefill_info['raw_matches_golden_next_token']} "
                f"dec1={decode_step1 and decode_step1['logits_vs_golden']['pass']} "
                f"t={time.time()-t0:.2f}s"
            )
            del g
            gc.collect()
    finally:
        for s in sessions.values():
            U.close_session(s)
        gc.collect()

    # ---------------- aggregate L5 metrics ----------------
    n = len(cases_out)
    parse_rate = sum(1 for c in cases_out.values() if c["metrics"]["parse_success"]) / n
    stop_rate = sum(1 for c in cases_out.values() if c["metrics"]["stop_correct"]) / n
    greedy_exact_rate = sum(1 for c in cases_out.values() if c["metrics"]["greedy_exact"]) / n
    total_tok_match = sum(c["metrics"]["token_matches"] for c in cases_out.values())
    total_tok_denom = sum(c["metrics"]["token_denom"] for c in cases_out.values())
    token_match_rate = total_tok_match / total_tok_denom if total_tok_denom else 1.0
    total_coord_match = sum(c["metrics"]["coord_matches"] for c in cases_out.values())
    total_coord_denom = sum(c["metrics"]["coord_denom"] for c in cases_out.values())
    coord_rate = total_coord_match / total_coord_denom if total_coord_denom else 1.0
    obj_count_rate = sum(1 for c in cases_out.values() if c["metrics"]["obj_count_match"]) / n
    obj_pos_rate = sum(1 for c in cases_out.values() if c["metrics"]["obj_position_match"]) / n
    task_iou_mean = sum(c["metrics"]["task_iou"] for c in cases_out.values()) / n
    task_iou_min = min(c["metrics"]["task_iou"] for c in cases_out.values())
    task_iou_drop = max(0.0, 1.0 - task_iou_mean)
    empty_pred_rate = sum(1 for c in cases_out.values() if c["metrics"]["empty_pred"]) / n
    empty_exp_rate = sum(1 for c in cases_out.values() if c["metrics"]["empty_expected"]) / n
    empty_pred_rate_drop = abs(empty_pred_rate - empty_exp_rate)
    false_empty_rate = sum(
        1 for c in cases_out.values()
        if (not c["metrics"]["empty_expected"]) and c["metrics"]["empty_pred"]
    ) / n
    missed_empty_rate = sum(
        1 for c in cases_out.values()
        if c["metrics"]["empty_expected"] and not c["metrics"]["empty_pred"]
    ) / n

    l5 = TH["L5"]
    metrics = {
        "case_count": n,
        "parse_success_rate": parse_rate,
        "stop_correct_rate": stop_rate,
        "coord_token_match_rate": coord_rate,
        "coord_matches": total_coord_match,
        "coord_denom": total_coord_denom,
        "obj_count_match_rate": obj_count_rate,
        "obj_position_match_rate": obj_pos_rate,
        "greedy_exact_rate": greedy_exact_rate,
        "token_match_rate": token_match_rate,
        "token_matches": total_tok_match,
        "token_denom": total_tok_denom,
        "task_iou_mean": task_iou_mean,
        "task_iou_min": task_iou_min,
        "task_iou_drop": task_iou_drop,
        "empty_pred_rate": empty_pred_rate,
        "golden_empty_rate": empty_exp_rate,
        "empty_pred_rate_drop": empty_pred_rate_drop,
        "false_empty_rate": false_empty_rate,
        "missed_empty_rate": missed_empty_rate,
        "prefill_next_token_match_rate": sum(
            1 for c in cases_out.values()
            if c["prefill"]["raw_matches_golden_next_token"]
        ) / n,
        "decode_step1_logits_pass_rate": sum(
            1 for c in cases_out.values()
            if c.get("decode_step1") and c["decode_step1"]["logits_vs_golden"]["pass"]
        ) / n,
    }
    checks = {
        "parse_success_rate": bool(parse_rate >= l5["parse_success_min"]),
        "stop_correct_rate": bool(stop_rate >= l5["stop_correct_min"]),
        "coord_token_match_rate": bool(coord_rate >= l5["coord_token_match_min"]),
        "obj_count_match_rate": bool(obj_count_rate >= l5["obj_count_match_min"]),
        "obj_position_match_rate": bool(obj_pos_rate >= l5["obj_position_match_min"]),
        "greedy_exact_rate": bool(greedy_exact_rate >= l5["greedy_exact_min"]),
        "token_match_rate": bool(token_match_rate >= l5["token_match_min"]),
        "task_iou_drop": bool(task_iou_drop <= l5["task_iou_drop_max"]),
        "empty_pred_rate_drop": bool(empty_pred_rate_drop <= l5["empty_pred_rate_drop_max"]),
        "no_false_empty_predictions": bool(false_empty_rate <= l5["empty_pred_rate_drop_max"]),
        "no_missed_empty_predictions": bool(missed_empty_rate <= l5["empty_pred_rate_drop_max"]),
    }

    report = U.std_header(
        "tools/vlm_m1/06_validate_e2e.py", ["L5"], sample_ids=list(cases_out.keys()),
        precision=PRECISION,
    )
    report["source_files"] = src
    report["precision"] = PRECISION
    report["reference_precision"] = "fp32"
    report["execution_provider"] = "CPUExecutionProvider"
    report["execution_providers"] = ["CPUExecutionProvider"]
    report["validation_seed"] = C.M1_SEED
    report["tokenizer_hashes"] = tok_hash
    report["processor_hashes"] = proc_hash
    report["fixture_manifest_sha256"] = fixture_hash
    report["pipeline"] = {
        "artifacts": {
            "vision": U.artifact_meta(vision_path),
            "embed_tokens": U.artifact_meta(embed_path),
            "decoder": U.artifact_meta(decoder_path),
        },
        "session_load_seconds": load_times,
        "contracts": contracts,
        "contract_ok": contract_ok,
        "graph_order": ["vision", "embed_tokens", "decoder(prefill)", "decoder(decode)+embed_tokens"],
        "prompt_position_ids_source": "fixture deterministic M-RoPE metadata (validated by M0 mrope golden + L1/L3); decode = max_prompt_pos + 1 + step broadcast to 3 axes",
    }
    report["generation_settings"] = {
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repetition_penalty": PENALTY,
        "eos_token_ids": list(C.EOS_TOKEN_IDS),
        "pad_token_id": C.PAD_TOKEN_ID,
        "temperature": 0.0,
        "greedy_rule": "argmax(repetition_penalty(logits, set(prompt+generated)))",
        "top_k_top_p_warpers_applied": False,
        "top_k_top_p_note": "transformers applies TopK/TopP/Temperature warpers only when do_sample=True; golden generation uses do_sample=False + repetition_penalty=1.05, so greedy consumes no RNG",
        "golden_generation_settings": doc.get("generation_settings"),
    }
    report["cases"] = cases_out
    report["near_tie_samples"] = near_tie_samples
    report["summary"] = {
        "thresholds": l5,
        "metrics": metrics,
        "checks": checks,
        "failed_checks": [k for k, v in checks.items() if not v],
        "duration_seconds": round(time.time() - t_all, 2),
    }
    report["pass"] = bool(all(checks.values()) and all(contract_ok.values()))
    U.write_report(
        f"validation_L5_e2e_{PRECISION}.json" if PRECISION != "fp32" else "validation_L5_e2e.json",
        report,
    )
    U.log(
        f"DONE L5 pass={report['pass']} metrics={{parse:{parse_rate}, stop:{stop_rate}, "
        f"coord:{coord_rate}, obj_count:{obj_count_rate}, obj_pos:{obj_pos_rate}, "
        f"greedy_exact:{greedy_exact_rate}, token_match:{token_match_rate}, "
        f"iou_mean:{task_iou_mean:.4f}, empty_drop:{empty_pred_rate_drop}}} "
        f"failed={report['summary']['failed_checks']}"
    )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
