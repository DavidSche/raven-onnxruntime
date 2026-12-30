#!/usr/bin/env python3
"""M6 Phase 2: build official mask-decoder parity golden inputs.

Two real-data cases are produced under <M6_WORK_ROOT>/golden:

  1. mask_decoder_single_obj.npz
     - image: tools/vlm_m1/fixtures/images/square_1to1_1obj.png
     - premerge_features_0..3 from the delivery FP32 vision.onnx on the
       HF-golden pixel_values of case_obj_capture_square (grid [1,24,24])
     - t_seg: the HF FP32 golden obj_pre_norm_hidden (teacher-forced <OBJ>)
     - boxes: [[0, 0, 0.5, 0.5]] (from <box><0><0><500><500><OBJ></box>)

  2. mask_decoder_multi_3obj.npz
     - same image + segmentation prompt, teacher-forced response with three
       <box>...<OBJ></box> segments
     - premerge_features_0..3 from delivery vision.onnx
     - t_seg: [3,2048] extracted from decoder_debug.onnx layer27_out (pre-final
       RMSNorm) at the three <OBJ> token positions, after running the delivery
       vision -> embed_tokens -> decoder_debug path on the real prompt
     - boxes: [[0,0,0.5,0.5],[0.1,0.1,0.7,0.7],[0.2,0.3,0.9,0.95]]

The CNN input is the official anisotropic 1024x1024 BICUBIC RGB resize in
float32 [0,1] NCHW; its sha256 is verified against the pinned M2 golden
contract for square_1to1_1obj.

The script also cross-checks decoder_debug.onnx layer27_out against the HF
golden prefill_layer27_out / obj_pre_norm_hidden for case_obj_capture_square,
so the <OBJ> hidden extraction point is independently verified.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
M1_DIR = HERE.parent / "vlm_m1"
for p in (str(HERE), str(M1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image

import _common as C

REPO = HERE.parents[1]
DEFAULT_OFFICIAL_REPO = REPO.parent / "_vlm_m0" / "official_repo"
OFFICIAL_REPO = Path(os.environ.get("RAVEN_VLM_OFFICIAL_REPO", str(DEFAULT_OFFICIAL_REPO)))
if str(OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_REPO))

FIXTURE_JSON = M1_DIR / "fixtures" / "m1_golden.json"
M2_FIXTURE_JSON = REPO / "tools" / "vlm_m2" / "fixtures" / "imageproc_golden.json"
SEG_PROMPT = (
    "Locate the instances that match the following description and provide "
    "the alpha mattes: all objects."
)
MULTI_TEACHER_CONTENT = (
    "<box><0><0><500><500><OBJ></box>"
    "<box><100><100><700><700><OBJ></box>"
    "<box><200><300><900><950><OBJ></box>"
)
MULTI_BOXES = [[0.0, 0.0, 0.5, 0.5], [0.1, 0.1, 0.7, 0.7], [0.2, 0.3, 0.9, 0.95]]
SINGLE_BOXES = [[0.0, 0.0, 0.5, 0.5]]


def log(msg: str) -> None:
    print(f"[mask-golden] {msg}", flush=True)


def sha256_array(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    return C.sha256_bytes(arr.tobytes())


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for k, v in arrays.items():
        if v is None:
            raise RuntimeError(f"refusing None array {k}")
        a = np.ascontiguousarray(v)
        if a.dtype == object:
            raise RuntimeError(f"refusing object array {k}")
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
            k: {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "sha256": sha256_array(v),
            }
            for k, v in sorted(clean.items())
        },
    }
    log(f"saved {path.name}: {len(clean)} arrays, {meta['bytes']} B, sha={meta['sha256'][:16]}...")
    return meta


def cnn_image_for(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB")
    resized = rgb.resize((C.CNN_IMAGE_SIZE, C.CNN_IMAGE_SIZE), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / np.float32(255.0)  # HWC
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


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
) -> dict[str, np.ndarray]:
    b, s = int(emb.shape[0]), int(emb.shape[1])
    logical = int(attn.shape[1])
    if logical != s:
        raise RuntimeError(f"prefill attention length {logical} != S {s}")
    cap = _next_pow2(max(1, logical))
    attn_cap = np.zeros((b, cap), dtype=np.int64)
    attn_cap[:, :logical] = attn[:, :logical]
    feed: dict[str, np.ndarray] = {
        "inputs_embeds": np.ascontiguousarray(emb, dtype=np.float32),
        "attention_mask": attn_cap,
        "position_ids": np.ascontiguousarray(pos, dtype=np.int64),
        "past_seq_len": np.array([0], dtype=np.int64),
    }
    for k in range(3):
        feed[f"deepstack_{k}"] = np.ascontiguousarray(dense_ds[k], dtype=np.float32)
    for i in range(C.T_LAYERS):
        for kind in ("key", "value"):
            feed[f"past_key_values.{i}.{kind}"] = np.zeros(
                (b, C.T_KV_HEADS, cap, C.T_HEAD_DIM), dtype=np.float32
            )
    return feed


def main() -> int:
    t0 = time.time()
    C.ensure_dirs()
    C.M6_GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    C.M6_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort
    import torch
    from transformers import AutoProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    m2 = C.load_json(M2_FIXTURE_JSON)
    m2_cnn = {c["id"]: c for c in m2["cnn_cases"]}
    doc = C.load_json(FIXTURE_JSON)
    cases = {c["id"]: c for c in doc["cases"]}
    square_case = cases["obj_capture_square"]
    square_img_path = M1_DIR / "fixtures" / square_case["image"]["file"]
    square_img = Image.open(square_img_path).convert("RGB")
    if C.sha256_file(square_img_path) != square_case["image"]["sha256"]:
        raise RuntimeError("square fixture image hash drift")

    cnn = cnn_image_for(square_img)
    cnn_sha = sha256_array(cnn)
    want_cnn_sha = m2_cnn["cnn_square_1to1_1obj"]["sha256_float32_chw"]
    if cnn_sha != want_cnn_sha:
        raise RuntimeError(
            f"cnn_image sha drift: got {cnn_sha}, want {want_cnn_sha} "
            "(Pillow version must match the M2 golden contract)"
        )
    log(f"cnn_image verified against M2 golden: {cnn_sha[:16]}... shape={cnn.shape}")

    # Sessions: delivery FP32 vision/embed + debug decoder, plus M6 debug mask
    # decoder is not needed here.  Mask decoder CPU arena disabled by contract;
    # decoder debug also uses plain CPU session (no arena).
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.enable_cpu_mem_arena = False
    art = C.ARTIFACT_ROOT / "fp32"
    vision_sess = ort.InferenceSession(
        str(art / "vision.onnx"), so, providers=["CPUExecutionProvider"]
    )
    embed_sess = ort.InferenceSession(
        str(art / "embed_tokens.onnx"), so, providers=["CPUExecutionProvider"]
    )

    def run_vision(pixel_values: np.ndarray, grid: np.ndarray) -> dict[str, np.ndarray]:
        names = [o.name for o in vision_sess.get_outputs()]
        res = vision_sess.run(
            None,
            {
                "pixel_values": np.ascontiguousarray(pixel_values, dtype=np.float32),
                "image_grid_thw": np.ascontiguousarray(grid, dtype=np.int64),
            },
        )
        return dict(zip(names, res))

    def run_embed(input_ids: np.ndarray, image_features: np.ndarray) -> np.ndarray:
        names = [o.name for o in embed_sess.get_outputs()]
        res = embed_sess.run(
            None,
            {
                "input_ids": np.ascontiguousarray(input_ids, dtype=np.int64),
                "image_features": np.ascontiguousarray(image_features, dtype=np.float32),
            },
        )
        return dict(zip(names, res))["inputs_embeds"]

    def make_dense_deepstack(ids: np.ndarray, vis: dict[str, np.ndarray]) -> list[np.ndarray]:
        mask = ids == C.IMAGE_TOKEN_ID
        b, s = ids.shape
        out = []
        for k in range(3):
            ds = vis[f"deepstack_features_{k}"]
            if ds.shape[0] != int(mask.sum()):
                raise RuntimeError(f"deepstack_{k} rows {ds.shape[0]} != image tokens {int(mask.sum())}")
            arr = np.zeros((b, s, C.T_HIDDEN), dtype=np.float32)
            arr[0, mask[0], :] = ds
            out.append(arr)
        return out

    # ------------------------------------------------------------------
    # 1) single-obj golden: HF golden obj pre-norm hidden + ONNX premerge
    # ------------------------------------------------------------------
    g_obj_path = C.GOLDEN_DIR / "case_obj_capture_square.npz"
    g_obj = np.load(g_obj_path)
    ids = np.asarray(g_obj["input_ids"], dtype=np.int64)
    grid = np.asarray(g_obj["image_grid_thw"], dtype=np.int64)
    pv = np.asarray(g_obj["pixel_values"], dtype=np.float32)
    obj_positions = [int(i) for i in np.nonzero(ids[0] == C.OBJ_TOKEN_ID)[0]]
    if len(obj_positions) != 1:
        raise RuntimeError(f"unexpected <OBJ> positions in obj golden: {obj_positions}")
    obj_pos = obj_positions[0]
    obj_hidden = np.asarray(g_obj["obj_pre_norm_hidden"], dtype=np.float32).reshape(1, C.T_HIDDEN)
    prefill_l27 = np.asarray(g_obj["prefill_layer27_out"], dtype=np.float32)
    if prefill_l27.shape != (1, ids.shape[1], C.T_HIDDEN):
        raise RuntimeError(f"prefill_layer27_out shape drift: {prefill_l27.shape}")
    obj_from_l27 = prefill_l27[0, obj_pos]
    obj_capture_diff = float(np.abs(obj_from_l27 - obj_hidden[0]).max())
    log(f"HF golden obj_pre_norm_hidden vs prefill_layer27_out[{obj_pos}]: max_abs={obj_capture_diff:.3e}")
    if obj_capture_diff > 1e-4:
        raise RuntimeError("HF golden obj_pre_norm_hidden / layer27_out mismatch")

    t1 = time.time()
    vis_single = run_vision(pv, grid)
    log(f"single vision.onnx run {time.time() - t1:.2f}s grid={grid.tolist()}")
    # Cross-check backbone agreement with the HF golden arrays.
    img_diff = float(np.abs(vis_single["image_features"] - g_obj["vision_image_features"]).max())
    ds_diffs = [
        float(np.abs(vis_single[f"deepstack_features_{k}"] - g_obj[f"vision_deepstack_{k}"]).max())
        for k in range(3)
    ]
    log(f"single vision vs HF golden: image max_abs={img_diff:.3e}, deepstack={ds_diffs}")
    if img_diff > 5e-2 or max(ds_diffs) > 5e-2:
        raise RuntimeError(f"vision delivery graph drift too large: img={img_diff}, ds={ds_diffs}")
    arrays_single = {
        "cnn_image": cnn,
        "premerge_features_0": vis_single["premerge_features_0"],
        "premerge_features_1": vis_single["premerge_features_1"],
        "premerge_features_2": vis_single["premerge_features_2"],
        "premerge_features_3": vis_single["premerge_features_3"],
        "t_seg": obj_hidden,
        "boxes": np.asarray(SINGLE_BOXES, dtype=np.float32),
    }
    single_meta = save_npz(C.M6_GOLDEN_DIR / "mask_decoder_single_obj.npz", arrays_single)

    # ------------------------------------------------------------------
    # 2) cross-check decoder_debug layer27_out capture point (HF golden feed)
    # ------------------------------------------------------------------
    decoder_debug_path = C.DEBUG_DIR / "decoder_debug.onnx"
    if not decoder_debug_path.is_file():
        raise RuntimeError(f"missing decoder debug graph: {decoder_debug_path}")
    t1 = time.time()
    dec_dbg_sess = ort.InferenceSession(
        str(decoder_debug_path), so, providers=["CPUExecutionProvider"]
    )
    log(f"loaded decoder_debug.onnx in {time.time() - t1:.2f}s")
    dense_ds_obj = make_dense_deepstack(ids, {
        f"deepstack_features_{k}": np.asarray(g_obj[f"vision_deepstack_{k}"], dtype=np.float32)
        for k in range(3)
    })
    feed_obj = make_decoder_feed(
        np.asarray(g_obj["embed_ref"], dtype=np.float32),
        np.asarray(g_obj["attention_mask"], dtype=np.int64),
        np.asarray(g_obj["position_ids"], dtype=np.int64),
        dense_ds_obj,
    )
    t1 = time.time()
    out_names = [o.name for o in dec_dbg_sess.get_outputs()]
    req_names = ["layer27_out", "hidden_last_pre_norm"]
    dbg_obj = dict(zip(req_names, dec_dbg_sess.run(req_names, feed_obj)))
    log(f"decoder_debug prefill cross-check run {time.time() - t1:.2f}s")
    l27 = np.asarray(dbg_obj["layer27_out"], dtype=np.float32)
    l27_diff = float(np.abs(l27 - prefill_l27).max())
    l27_rel = l27_diff / (float(np.abs(prefill_l27).max()) + 1e-30)
    obj_dbg_diff = float(np.abs(l27[0, obj_pos] - obj_hidden[0]).max())
    last_diff = float(np.abs(
        np.asarray(dbg_obj["hidden_last_pre_norm"], dtype=np.float32)[0, 0]
        - np.asarray(g_obj["prefill_hidden_last_pre_norm"], dtype=np.float32)[0, 0]
    ).max())
    log(
        f"decoder_debug layer27 vs HF golden: max_abs={l27_diff:.3e} "
        f"relmax={l27_rel:.3e}; obj_pos max_abs={obj_dbg_diff:.3e}; "
        f"hidden_last_pre_norm max_abs={last_diff:.3e}"
    )
    if l27_rel > 1e-3 or obj_dbg_diff > 5e-2:
        raise RuntimeError(
            f"decoder_debug layer27 capture point mismatch: relmax={l27_rel}, obj={obj_dbg_diff}"
        )

    # ------------------------------------------------------------------
    # 3) multi-query (Q=3) golden with real teacher-forced <OBJ> hiddens
    # ------------------------------------------------------------------
    from wevisone_vl.engine import SYSTEM_PROMPT  # type: ignore

    proc = AutoProcessor.from_pretrained(str(C.SOURCE_DIR))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": square_img},
                {"type": "text", "text": SEG_PROMPT},
            ],
        },
        {"role": "assistant", "content": MULTI_TEACHER_CONTENT},
    ]
    chat_text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ins = proc(text=[chat_text], images=[square_img], padding=True, return_tensors="pt")
    m_ids = ins["input_ids"].to(torch.long)
    m_attn = ins["attention_mask"].to(torch.long)
    m_mmt = ins["mm_token_type_ids"].to(torch.long)
    m_pv = ins["pixel_values"].numpy().astype(np.float32, copy=False)
    m_grid = ins["image_grid_thw"].numpy().astype(np.int64, copy=False)
    if m_grid.tolist() != grid.tolist():
        raise RuntimeError(f"multi grid {m_grid.tolist()} != single grid {grid.tolist()}")
    if C.sha256_bytes(m_pv.astype("<f4", copy=False).tobytes()) != square_case["pixel_values_sha256"]:
        raise RuntimeError("multi pixel_values hash != fixture square pixel_values hash")

    from transformers import AutoConfig

    cfg_hf = AutoConfig.from_pretrained(str(C.SOURCE_DIR))
    dummy = type("DummyQwen3VLModel", (), {})()
    dummy.config = cfg_hf

    def _vision_position_ids(start_position, grid_thw, temp_merge_size=1,
                             spatial_merge_size=1, time_interval=1, device=None):
        return Qwen3VLModel.get_vision_position_ids(
            dummy, start_position, grid_thw, temp_merge_size, spatial_merge_size,
            time_interval, device,
        )

    dummy.get_vision_position_ids = _vision_position_ids
    m_pos, m_rope = Qwen3VLModel.get_rope_index(
        dummy,
        m_ids,
        mm_token_type_ids=m_mmt,
        image_grid_thw=torch.from_numpy(m_grid),
        attention_mask=m_attn,
    )
    m_ids_np = m_ids.numpy().astype(np.int64, copy=False)
    m_attn_np = m_attn.numpy().astype(np.int64, copy=False)
    m_pos_np = m_pos.numpy().astype(np.int64, copy=False)
    m_obj_positions = [int(i) for i in np.nonzero(m_ids_np[0] == C.OBJ_TOKEN_ID)[0]]
    if len(m_obj_positions) != len(MULTI_BOXES):
        raise RuntimeError(f"multi <OBJ> count drift: {m_obj_positions}")

    t1 = time.time()
    vis_multi = run_vision(m_pv, m_grid)
    log(f"multi vision run {time.time() - t1:.2f}s grid={m_grid.tolist()} S={m_ids_np.shape[1]}")
    dense_ds_multi = make_dense_deepstack(m_ids_np, vis_multi)
    emb_multi = run_embed(m_ids_np, vis_multi["image_features"])
    feed_multi = make_decoder_feed(emb_multi, m_attn_np, m_pos_np, dense_ds_multi)
    t1 = time.time()
    dbg_multi = dict(zip(["layer27_out"], dec_dbg_sess.run(["layer27_out"], feed_multi)))
    log(f"multi decoder_debug prefill {time.time() - t1:.2f}s")
    l27_multi = np.asarray(dbg_multi["layer27_out"], dtype=np.float32)
    if l27_multi.shape[:2] != (1, m_ids_np.shape[1]):
        raise RuntimeError(f"layer27_out shape drift: {l27_multi.shape}")
    t_seg_multi = np.ascontiguousarray(l27_multi[0, m_obj_positions, :], dtype=np.float32)
    log(
        f"multi t_seg shape={t_seg_multi.shape} positions={m_obj_positions} "
        f"absmax={float(np.abs(t_seg_multi).max()):.2f}"
    )
    arrays_multi = {
        "cnn_image": cnn,
        "premerge_features_0": vis_multi["premerge_features_0"],
        "premerge_features_1": vis_multi["premerge_features_1"],
        "premerge_features_2": vis_multi["premerge_features_2"],
        "premerge_features_3": vis_multi["premerge_features_3"],
        "t_seg": t_seg_multi,
        "boxes": np.asarray(MULTI_BOXES, dtype=np.float32),
    }
    multi_meta = save_npz(C.M6_GOLDEN_DIR / "mask_decoder_multi_3obj.npz", arrays_multi)

    index = {
        "schema_version": 1,
        "fixture_version": "vlm-m6-mask-decoder-golden-v1",
        "threshold_version": C.MASK_DECODER_THRESHOLD_VERSION,
        "source_mask_decoder_sha256": C.SOURCE_FILES["mask_decoder.pt"],
        "model_revision": f"{C.MODEL_ID}@{C.MODEL_COMMIT}",
        "env": C.env_versions(),
        "cases": {
            "single_obj": {
                **single_meta,
                "golden_file": single_meta["file"],
                "title": "single real <OBJ> (HF golden hidden) + official CNN RGB",
                "prompt": square_case["prompt"],
                "teacher_content": "<box><0><0><500><500><OBJ></box>",
                "image_file": f"images/{square_case['image_id']}.png",
                "image_grid_thw": grid.tolist(),
                "grid_hw": [int(grid[0][1]), int(grid[0][2])],
                "obj_token_indices": obj_positions,
                "boxes01": SINGLE_BOXES,
                "cnn_sha256_float32_chw": cnn_sha,
                "cnn_m2_golden_id": "cnn_square_1to1_1obj",
                "t_seg_source": "HF golden obj_pre_norm_hidden",
                "prefill_obj_capture_abs_diff": obj_capture_diff,
                "vision_vs_hf_golden": {
                    "image_features_max_abs": img_diff,
                    "deepstack_max_abs": ds_diffs,
                },
            },
            "multi_3obj": {
                **multi_meta,
                "golden_file": multi_meta["file"],
                "title": "three teacher-forced <OBJ> hiddens (Q=3) + official CNN RGB",
                "prompt": SEG_PROMPT,
                "teacher_content": MULTI_TEACHER_CONTENT,
                "chat_text": chat_text,
                "chat_text_sha256": C.sha256_text(chat_text),
                "input_ids": m_ids_np[0].tolist(),
                "image_file": f"images/{square_case['image_id']}.png",
                "image_grid_thw": m_grid.tolist(),
                "grid_hw": [int(m_grid[0][1]), int(m_grid[0][2])],
                "obj_token_indices": m_obj_positions,
                "mm_token_type_ids": m_mmt[0].tolist(),
                "position_ids_shape": list(m_pos_np.shape),
                "rope_delta": int(m_rope[0, 0].item()),
                "boxes01": MULTI_BOXES,
                "cnn_sha256_float32_chw": cnn_sha,
                "cnn_m2_golden_id": "cnn_square_1to1_1obj",
                "t_seg_source": "decoder_debug.onnx layer27_out at <OBJ> positions",
            },
        },
        "decoder_debug_capture_crosscheck": {
            "golden_file": g_obj_path.name,
            "layer27_vs_hf_golden_max_abs": l27_diff,
            "layer27_vs_hf_golden_relmax": l27_rel,
            "obj_pos_vs_hf_obj_pre_norm_hidden_max_abs": obj_dbg_diff,
            "hidden_last_pre_norm_max_abs": last_diff,
            "pass": bool(l27_rel <= 1e-3 and obj_dbg_diff <= 5e-2 and last_diff <= 5e-2),
        },
        "total_seconds": round(time.time() - t0, 2),
    }
    C.dump_json(C.M6_GOLDEN_DIR / "mask_decoder_golden.json", index)
    log(f"wrote mask_decoder_golden.json in {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
