#!/usr/bin/env python3
"""M1: generate FP32 Hugging Face golden references for all fixture cases.

This script is the ONLY step that runs the true FP32 HF model.  It records:
  * vision diagnostic goldens (blocks 0..23, pos/rotary, features) for
    [[1,4,4]] random pixels and the real [[1,14,22]] geometric case;
  * per-fixture image features, deepstack features, embed_ref, prefill logits,
    hidden_last_pre_norm, debug layers 0..2 pre/post + layer27_out, selected
    KV layers (0/13/27), a one-token decode step golden, deepstack-off
    reference, and expected greedy generation (tokens/text/boxes);
  * teacher-forced <OBJ> pre-final-RMSNorm hidden for obj_capture_square.

All arrays are written to ../_vlm_m1/golden/*.npz (outside the repo).  The
checked-in fixture JSON records hashes, shapes and expected generation text so
Go tests can consume the contract without the large tensors.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image

import _common as C
import _reference as R

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OFFICIAL_REPO = REPO.parent / "_vlm_m0" / "official_repo"
OFFICIAL_REPO = Path(os.environ.get("RAVEN_VLM_OFFICIAL_REPO", str(DEFAULT_OFFICIAL_REPO)))
if OFFICIAL_REPO.is_dir():
    sys.path.insert(0, str(OFFICIAL_REPO))
    from wevisone_vl.engine import parse_seg_boxes as official_parse_seg_boxes  # type: ignore

    # Ensure our frozen parser is byte-semantically identical on the golden cases.
    for _t in (
        "<box><10><20><300><400><OBJ></box>",
        "<box><10><20><300><400></box><OBJ>",
        "<box><10><20><300><400><OBJ>",
        "<box><0><0><100><200><300><400><OBJ></box>",
        "<box><0><0><1001><400><OBJ></box>",
        "<box><0><0><100><100><OBJ></box><box><200><200><800><800><OBJ></box>",
        "",
    ):
        if official_parse_seg_boxes(_t) != C.parse_seg_boxes(_t):
            raise RuntimeError(f"parse_seg_boxes parity mismatch on {_t!r}")


KV_DEBUG_LAYERS = (0, 13, 27)
DECODE_KV_DEBUG_LAYERS = (0, 27)
MAX_NEW_TOKENS = 96


def sha256_array(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    return C.sha256_bytes(arr.tobytes())


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean: dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        if v is None:
            raise RuntimeError(f"refusing to save None array {k} in {path.name}")
        a = np.ascontiguousarray(v)
        if a.dtype == object:
            raise RuntimeError(f"refusing to save object array {k} in {path.name}")
        clean[k] = a
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **clean)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    meta = {
        "file": path.name,
        "sha256": C.sha256_file(path),
        "bytes": path.stat().st_size,
        "arrays": {
            k: {"shape": list(v.shape), "dtype": str(v.dtype)}
            for k, v in clean.items()
        },
    }
    print(f"[golden] saved {path.name}: {len(clean)} arrays, {meta['bytes']} bytes, sha256={meta['sha256'][:16]}...", flush=True)
    return meta


def log(msg: str) -> None:
    print(f"[golden] {msg}", flush=True)


def main() -> int:
    t_start = time.time()
    C.ensure_dirs()
    C.GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fixture_path = C.FIXTURE_DIR / "m1_golden.json"
    doc = C.load_json(fixture_path)

    # Re-verify official source hashes before producing goldens.
    for fname, expected in C.SOURCE_FILES.items():
        actual = C.sha256_file(C.SOURCE_DIR / fname)
        if actual != expected:
            raise RuntimeError(f"source hash mismatch for {fname}: {actual} != {expected}")
    log("source hashes verified")

    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(str(C.SOURCE_DIR))
    tok = proc.tokenizer

    # Re-materialise processor tensors for every fixture and verify they are
    # bit-identical to what 01_prepare_fixtures.py recorded.
    case_inputs: dict[str, dict[str, object]] = {}
    for case in doc["cases"]:
        cid = case["id"]
        img = Image.open(C.FIXTURE_DIR / case["image"]["file"]).convert("RGB")
        ins = proc(text=[case["chat_text"]], images=[img], padding=True, return_tensors="pt")
        pv = ins["pixel_values"].numpy().astype(np.float32, copy=False)
        ids = ins["input_ids"].numpy().astype(np.int64, copy=False)
        attn = ins["attention_mask"].numpy().astype(np.int64, copy=False)
        mmt = ins["mm_token_type_ids"].numpy().astype(np.int64, copy=False)
        grid = ins["image_grid_thw"].numpy().astype(np.int64, copy=False)
        pv_sha = sha256_array(pv)
        ids_sha = C.sha256_text(",".join(str(x) for x in ids[0].tolist()))
        if pv_sha != case["pixel_values_sha256"]:
            raise RuntimeError(f"{cid}: pixel_values hash drifted from fixture JSON")
        if ids_sha != case["input_ids_sha256"]:
            raise RuntimeError(f"{cid}: input_ids hash drifted from fixture JSON")
        if grid.tolist() != case["image_grid_thw"]:
            raise RuntimeError(f"{cid}: image_grid_thw drifted")
        case_inputs[cid] = {
            "pixel_values": pv,
            "image_grid_thw": grid,
            "input_ids": ids,
            "attention_mask": attn,
            "mm_token_type_ids": mmt,
        }

    model, dev = R.load_reference_model("cuda:0")
    dev_str = str(dev)
    log(f"FP32 reference loaded on {dev_str}")

    golden_index: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 1) Vision diagnostic goldens (full blocks for [[1,4,4]] and [[1,14,22]])
    # ------------------------------------------------------------------
    rng = np.random.default_rng(C.M1_SEED)
    pv_small = rng.standard_normal((16, 1536)).astype(np.float32)
    grid_small = np.array([[1, 4, 4]], dtype=np.int64)
    v_small = R.vision_reference(model, pv_small, grid_small, device=dev,
                                 capture_blocks=True, capture_pos_rot=True)
    arrays = {
        "pixel_values": pv_small,
        "image_grid_thw": grid_small,
    }
    arrays.update(v_small)
    golden_index["vision_debug_4x4"] = save_npz(C.GOLDEN_DIR / "vision_debug_4x4.npz", arrays)

    real_diag_id = "blank_empty_320x192"
    real_diag = case_inputs[real_diag_id]
    assert real_diag["image_grid_thw"].tolist() == [[1, 14, 22]]
    v_real = R.vision_reference(model, real_diag["pixel_values"], real_diag["image_grid_thw"],
                                device=dev, capture_blocks=True, capture_pos_rot=True)
    arrays = {
        "pixel_values": real_diag["pixel_values"],
        "image_grid_thw": real_diag["image_grid_thw"],
    }
    arrays.update(v_real)
    golden_index["vision_debug_14x22"] = save_npz(C.GOLDEN_DIR / "vision_debug_14x22.npz", arrays)

    # ------------------------------------------------------------------
    # 2) Per-fixture goldens
    # ------------------------------------------------------------------
    for case in doc["cases"]:
        cid = case["id"]
        kind = case["kind"]
        inp = case_inputs[cid]
        ids = inp["input_ids"]
        attn = inp["attention_mask"]
        pos = np.asarray(case["position_ids"], dtype=np.int64)
        pv = inp["pixel_values"]
        grid = inp["image_grid_thw"]
        B, S = ids.shape

        log(f"case {cid}: kind={kind} grid={grid.tolist()} S={S}")

        # Vision reference for each fixture (features only unless diagnostic).
        is_diag = grid.tolist() == [[1, 14, 22]] and cid == real_diag_id
        vref = v_real if is_diag else R.vision_reference(
            model, pv, grid, device=dev, capture_blocks=False, capture_pos_rot=False
        )
        vision_feats = vref["image_features"].astype(np.float32, copy=False)
        vision_ds = [vref[f"deepstack_features_{k}"].astype(np.float32, copy=False) for k in range(3)]
        n_vis = case["n_visual_tokens"]
        assert vision_feats.shape == (n_vis, 2048), vision_feats.shape

        # Embedding reference + dense deepstack construction.
        emb_ref = R.embed_reference(model, ids, vision_feats, device=dev).astype(np.float32, copy=False)
        vmask = (ids == C.IMAGE_TOKEN_ID)
        assert int(vmask.sum()) == case["n_image_tokens"]
        ds_dense = []
        for k in range(3):
            dense = np.zeros((B, S, 2048), dtype=np.float32)
            if vmask.any():
                dense[0][vmask[0]] = vision_ds[k]
            ds_dense.append(dense)

        # Prefill with deepstack on.
        t0 = time.time()
        dec1 = R.decoder_reference(
            model, emb_ref, attn, pos, ds_dense,
            visual_pos_masks=vmask, past_key_values=None, device=dev,
            capture_debug=True, use_cache=True,
        )
        log(f"  prefill {time.time() - t0:.2f}s")
        out: dict[str, np.ndarray] = {
            "pixel_values": pv,
            "image_grid_thw": grid,
            "input_ids": ids,
            "attention_mask": attn,
            "mm_token_type_ids": inp["mm_token_type_ids"],
            "position_ids": pos,
            "visual_pos_mask": vmask,
            "vision_image_features": vision_feats,
            "embed_ref": emb_ref,
            "prefill_logits_last": dec1["logits_last"].astype(np.float32),
            "prefill_hidden_last_pre_norm": dec1["hidden_last_pre_norm"].astype(np.float32),
            "prefill_layer27_out": dec1["layer27_out"].astype(np.float32),
        }
        for k in range(3):
            out[f"vision_deepstack_{k}"] = vision_ds[k]
            out[f"prefill_layer{k}_pre"] = dec1[f"layer{k}_pre"].astype(np.float32)
            out[f"prefill_layer{k}_post"] = dec1[f"layer{k}_post"].astype(np.float32)

        keys1, vals1 = R.kv_from_cache(dec1["past_key_values"])
        assert len(keys1) == C.T_LAYERS
        for li in KV_DEBUG_LAYERS:
            out[f"prefill_present_k_{li}"] = keys1[li].astype(np.float32)
            out[f"prefill_present_v_{li}"] = vals1[li].astype(np.float32)

        # Deepstack-off reference (for the recorded on/off error contrast).
        dec_off = R.decoder_reference(
            model, emb_ref, attn, pos, None,
            visual_pos_masks=None, past_key_values=None, device=dev,
            capture_debug=True, use_cache=False,
        )
        out["off_logits_last"] = dec_off["logits_last"].astype(np.float32)
        out["off_hidden_last_pre_norm"] = dec_off["hidden_last_pre_norm"].astype(np.float32)
        if cid == "square_1to1_1obj":
            out["off_layer27_out"] = dec_off["layer27_out"].astype(np.float32)
            for k in range(3):
                out[f"off_layer{k}_post"] = dec_off[f"layer{k}_post"].astype(np.float32)

        # Decode step (one token after prefill) for generation cases.
        if kind == "generate":
            next_id = int(np.argmax(dec1["logits_last"].reshape(-1)))
            emb2 = R.embed_reference(
                model, np.array([[next_id]], dtype=np.int64), np.zeros((0, 2048), dtype=np.float32),
                device=dev,
            ).astype(np.float32, copy=False)
            attn2 = np.concatenate([attn, np.ones((B, 1), dtype=np.int64)], axis=1)
            pos2 = pos[:, :, -1:] + 1
            ds2 = [np.zeros((B, 1, 2048), dtype=np.float32) for _ in range(3)]
            dec2 = R.decoder_reference(
                model, emb2, attn2, pos2, ds2,
                visual_pos_masks=np.zeros((B, 1), dtype=bool),
                past_key_values=dec1["past_key_values"], device=dev,
                capture_debug=True, use_cache=True,
            )
            keys2, vals2 = R.kv_from_cache(dec2["past_key_values"])
            out["decode_next_token_id"] = np.array([[next_id]], dtype=np.int64)
            out["decode_inputs_embeds"] = emb2
            out["decode_attention_mask"] = attn2
            out["decode_position_ids"] = pos2
            out["decode_logits_last"] = dec2["logits_last"].astype(np.float32)
            out["decode_hidden_last_pre_norm"] = dec2["hidden_last_pre_norm"].astype(np.float32)
            for li in DECODE_KV_DEBUG_LAYERS:
                out[f"decode_present_k_{li}"] = keys2[li].astype(np.float32)
                out[f"decode_present_v_{li}"] = vals2[li].astype(np.float32)

        # Teacher-forced <OBJ> capture.
        if kind == "teacher_obj":
            oi = int(case["obj_token_index"])
            obj_h = np.ascontiguousarray(dec1["layer27_out"][0, oi, :].astype(np.float32))
            if int(ids[0, oi]) != C.OBJ_TOKEN_ID:
                raise RuntimeError(f"{cid}: obj token index mismatch")
            out["obj_pre_norm_hidden"] = obj_h
            case["expected_obj_hidden_sha256"] = sha256_array(obj_h)

        meta = save_npz(C.GOLDEN_DIR / f"case_{cid}.npz", out)
        golden_index[f"case_{cid}"] = meta
        case["golden_file"] = meta["file"]
        case["golden_sha256"] = meta["sha256"]
        case["golden_bytes"] = meta["bytes"]
        case["golden_arrays"] = meta["arrays"]
        case["vision_image_features_sha256"] = sha256_array(vision_feats)
        case["prefill_logits_sha256"] = sha256_array(out["prefill_logits_last"])
        case["prefill_hidden_sha256"] = sha256_array(out["prefill_hidden_last_pre_norm"])
        if kind == "generate":
            case["expected_decode_next_token_id"] = int(out["decode_next_token_id"][0, 0])
            # top-5 gold info for quick audit
            l = out["prefill_logits_last"].reshape(-1).astype(np.float64)
            top5 = np.argsort(-l, kind="stable")[:5]
            case["prefill_top5_tokens"] = [int(x) for x in top5.tolist()]
            case["prefill_top5_logits"] = [float(l[x]) for x in top5.tolist()]

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3) Expected greedy generation with the true FP32 HF model
    # ------------------------------------------------------------------
    gen_settings = {
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repetition_penalty": 1.05,
        "eos_token_id": [151645, 151643],
        "pad_token_id": 151643,
        "use_cache": True,
        "purpose": "M1 L5 greedy generation parity on the fixed fixture set",
    }
    doc["generation_settings"] = gen_settings
    log("running HF FP32 greedy generation for generate cases")
    for case in doc["cases"]:
        if case["kind"] != "generate":
            continue
        cid = case["id"]
        inp = case_inputs[cid]
        ids = torch.from_numpy(inp["input_ids"]).to(dev)
        attn = torch.from_numpy(inp["attention_mask"]).to(dev)
        mmt = torch.from_numpy(inp["mm_token_type_ids"]).to(dev)
        pv = torch.from_numpy(inp["pixel_values"]).to(dev)
        grid = torch.from_numpy(inp["image_grid_thw"]).to(dev)
        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(
                input_ids=ids,
                attention_mask=attn,
                mm_token_type_ids=mmt,
                pixel_values=pv,
                image_grid_thw=grid,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.05,
                eos_token_id=[151645, 151643],
                pad_token_id=151643,
                use_cache=True,
            )
        new_ids = gen[0, ids.shape[1]:].detach().cpu().tolist()
        text = tok.decode(new_ids, skip_special_tokens=False)
        seg_boxes = C.parse_seg_boxes(text)
        task_boxes = C.parse_task_boxes(text)
        obj_positions = [i for i, t in enumerate(new_ids) if int(t) == C.OBJ_TOKEN_ID]
        coord_ids = [int(t) for t in new_ids if C.is_coord_token_id(int(t))]
        case["expected"] = {
            "generated_token_ids": [int(x) for x in new_ids],
            "generated_token_count": len(new_ids),
            "generated_text": text,
            "parse_seg_boxes": seg_boxes,
            "parse_seg_box_count": len(seg_boxes),
            "task_boxes": task_boxes,
            "task_box_count": len(task_boxes),
            "obj_token_positions": obj_positions,
            "obj_token_count": len(obj_positions),
            "coordinate_token_ids": coord_ids,
            "coordinate_token_count": len(coord_ids),
            "response_syntax_ok": bool(C.response_syntax_ok(text)),
            "reached_eos": bool(len(new_ids) > 0 and int(new_ids[-1]) in (151645, 151643)),
            "truncated_at_max_new_tokens": bool(len(new_ids) >= MAX_NEW_TOKENS),
            "hf_generate_seconds": round(time.time() - t0, 3),
        }
        log(f"  {cid}: {len(new_ids)} tokens, seg_boxes={len(seg_boxes)}, task_boxes={len(task_boxes)}, "
            f"objs={len(obj_positions)}, syntax_ok={case['expected']['response_syntax_ok']}, "
            f"eos={case['expected']['reached_eos']} ({time.time() - t0:.2f}s)")

    doc["tokenizer_ids"] = {
        "coord_token_min_id": C.COORD_TOKEN_MIN_ID,
        "coord_token_max_id": C.COORD_TOKEN_MAX_ID,
        "obj_token_id": C.OBJ_TOKEN_ID,
        "image_token_id": C.IMAGE_TOKEN_ID,
        "eos_token_ids": C.EOS_TOKEN_IDS,
        "pad_token_id": C.PAD_TOKEN_ID,
    }
    doc["golden_generated_at_unix"] = int(time.time())
    doc["golden_env"] = {
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "device": dev_str,
        "reference_dtype": "float32",
        "reference_precision": {
            "cuda.matmul.fp32_precision": getattr(torch.backends.cuda.matmul, "fp32_precision", None),
            "cudnn.conv.fp32_precision": getattr(torch.backends.cudnn.conv, "fp32_precision", None),
            "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        },
    }
    doc["golden_index"] = {
        "kv_debug_layers": list(KV_DEBUG_LAYERS),
        "decode_kv_debug_layers": list(DECODE_KV_DEBUG_LAYERS),
        "files": golden_index,
    }
    C.dump_json(fixture_path, doc)
    # Copy to workspace for evidence trail.
    C.dump_json(C.OUTPUT_DIR / "m1_golden_resolved.json", doc)
    log(f"wrote resolved fixture JSON; total {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
