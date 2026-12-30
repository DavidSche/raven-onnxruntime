#!/usr/bin/env python3
"""Scratch diagnostic: stage-by-stage torch vs ONNX parity for mask_decoder."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
sys.path.insert(0, str(REPO / "tools" / "vlm_m1"))
sys.path.insert(0, str(REPO / "tools" / "vlm_m6"))
sys.path.insert(0, str(ROOT / "_vlm_m0" / "official_repo"))

from _onnx_graph import WeightStore, save_model  # noqa: E402
from _mask_onnx import (  # noqa: E402
    TorchStateDictReader,
    add_mask_decoder_weights,
    build_mask_decoder,
    onnx_weight_name,
)
from wevisone_vl.config import Qwen3VLSegConfig  # noqa: E402
from wevisone_vl.mask_decoder import WeVisOneMaskDecoder  # noqa: E402


def main() -> int:
    torch.manual_seed(1234)
    np.random.seed(1234)
    sidecar = torch.load(ROOT / "models_vlm" / "mask_decoder.pt", weights_only=True, map_location="cpu") if False else None
    sidecar_path = REPO.parent / "_vlm_m1" / "tmp" / "mask_smoke" / "sidecar_path.txt"
    # Locate checkpoint.
    candidates = [
        REPO.parent / "models" / "vlm" / "wevisone-vl-2b-source" / "mask_decoder.pt",
        Path("E:/study-place/Davidche/2026/raven/models/vlm/wevisone-vl-2b-source/mask_decoder.pt"),
    ]
    ckpt = None
    for c in candidates:
        if c.is_file():
            ckpt = c
            break
    if ckpt is None:
        raise SystemExit("mask_decoder.pt not found")
    sidecar = torch.load(ckpt, weights_only=True, map_location="cpu")
    cfg = Qwen3VLSegConfig.from_dict(sidecar["cfg"])
    model = WeVisOneMaskDecoder([1024] * 4, 2048, cfg)
    missing, unexpected = model.load_state_dict(sidecar["state_dict"], strict=True)
    model.eval()
    model.float()

    # Inputs
    h, w = 24, 24
    image_np = (np.random.RandomState(7).rand(1, 3, 1024, 1024).astype(np.float32) * 0.8 + 0.1)
    feats_np = [np.random.RandomState(100 + k).randn(1, 1024, h, w).astype(np.float32) for k in range(4)]
    t_seg_np = np.random.RandomState(200).randn(1, 2048).astype(np.float32)
    boxes_np = np.array([[0.25, 0.312, 0.748, 0.715]], dtype=np.float32)

    image = torch.from_numpy(image_np)
    feats = [torch.from_numpy(f) for f in feats_np]
    t_seg = torch.from_numpy(t_seg_np)
    boxes = torch.from_numpy(boxes_np)

    # Torch intermediates via forward hooks.
    captured: dict[str, torch.Tensor] = {}
    def hook(name):
        def _h(_m, _inp, out):
            captured[name] = out.detach().float().cpu().numpy().copy()
        return _h
    hr = model.highres_refine
    model.mask_predictor.register_forward_hook(hook("coarse"))
    hr.semantic.register_forward_hook(hook("sem_s2"))
    hr.rgb_s2.register_forward_hook(hook("rgb_s2"))
    hr.coarse_s2.register_forward_hook(hook("coarse_s2_proj"))
    hr.previous_s2.register_forward_hook(hook("prev_s2_proj"))
    hr.up_s4_to_s2.register_forward_hook(hook("up_s4_to_s2"))
    hr.fuse_s2.register_forward_hook(hook("fuse_s2"))
    hr.blocks_s2.register_forward_hook(hook("feat_s2"))
    hr.output_s2.register_forward_hook(hook("output_s2"))
    hr.semantic.register_forward_hook(hook("sem_s2_dup"))
    hr.rgb_s1.register_forward_hook(hook("rgb_s1"))
    hr.up_s2_to_s1.register_forward_hook(hook("up_s2_to_s1"))
    hr.previous_s1.register_forward_hook(hook("prev_s1_proj"))
    hr.fuse_s1.register_forward_hook(hook("fuse_s1"))
    hr.blocks_s1.register_forward_hook(hook("feat_s1"))
    hr.output_s1.register_forward_hook(hook("output_s1"))
    hr.rgb_s4.register_forward_hook(hook("rgb_s4"))
    hr.blocks_s4.register_forward_hook(hook("feat_s4"))
    hr.output_s4.register_forward_hook(hook("output_s4"))

    t0 = time.time()
    with torch.no_grad():
        out = model(image, feats, t_seg, boxes, (h, w))
    t_torch = time.time() - t0
    torch_out = {k: v.delete if False else v.detach().float().cpu().numpy() for k, v in out.items()}
    for name in torch_out:
        print("torch", name, torch_out[name].shape, "absmax", float(np.abs(torch_out[name]).max()),
              "meanabs", float(np.abs(torch_out[name]).mean()))

    # Build debug ONNX
    outdir = REPO.parent / "_vlm_m1" / "tmp" / "mask_smoke"
    outdir.mkdir(parents=True, exist_ok=True)
    st = TorchStateDictReader(sidecar["state_dict"])
    ws = WeightStore(outdir, "mask_decoder_dbg.onnx.data", st, dtype="float32")
    add_mask_decoder_weights(ws, st)
    g = build_mask_decoder(ws, debug_outputs=True)
    model_proto = g.build_proto()
    ws.finish()
    save_model(outdir / "mask_decoder_dbg.onnx", model_proto, check=False)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    sess = ort.InferenceSession(str(outdir / "mask_decoder_dbg.onnx"), so, providers=["CPUExecutionProvider"])
    feeds = {
        "cnn_image": image_np,
        "t_seg": t_seg_np,
        "boxes": boxes_np,
    }
    for k in range(4):
        feeds[f"premerge_features_{k}"] = feats_np[k]
    t0 = time.time()
    onnx_out = {o.name: v for o, v in zip(sess.get_outputs(), sess.run(None, feeds))}
    t_ort = time.time() - t0
    print(f"timing torch={t_torch:.2f}s ort={t_ort:.2f}s")

    def compare(name: str, a: np.ndarray, b: np.ndarray) -> None:
        if a.shape != b.shape:
            print(f"{name:18s} SHAPE {a.shape} vs {b.shape}")
            return
        d = np.abs(a - b)
        amax = float(np.abs(a).max()) + 1e-30
        rel = float(d.max() / amax)
        denom = float(np.abs(a).mean()) + 1e-30
        print(f"{name:18s} max_abs={d.max():.3e} (relmax={rel:.2e}) mean_abs={d.mean():.3e} "
              f"(relmean={d.mean()/denom:.2e}) ref_absmax={float(np.abs(a).max()):.3e}")

    for name in ("mask_logits", "mask_logits_aux", "mask_logits_coarse"):
        a = torch_out[name]
        b = onnx_out[name]
        compare(name + "_vs_torch", a, b)
        pa = 1.0 / (1.0 + np.exp(-a.astype(np.float64)))
        pb = 1.0 / (1.0 + np.exp(-b.astype(np.float64)))
        print(f"  prob max_abs={np.abs(pa-pb).max():.3e} mean_abs={np.abs(pa-pb).mean():.3e}")
        ma = pa > 0.5
        mb = pb > 0.5
        inter = float((ma & mb).sum())
        union = float((ma | mb).sum())
        print(f"  mask@0.5 mismatch={int((ma != mb).sum())}/{ma.size} iou={(inter/union if union else 1.0):.8f}")
    mapping = {
        "mask_logits": "mask_logits",
        "mask_logits_aux": "mask_logits_aux",
        "mask_logits_coarse": "mask_logits_coarse",
        "dbg_coarse": "coarse",
        "dbg_sem_s2": "sem_s2",
        "dbg_rgb_s2": "rgb_s2",
        "dbg_coarse_s2_proj": "coarse_s2_proj",
        "dbg_prev_s2_proj": "prev_s2_proj",
        "dbg_up_s4_to_s2": "up_s4_to_s2",
        "dbg_fuse_s2": "fuse_s2",
        "dbg_feat_s2": "feat_s2",
        "dbg_logits_s2": "mask_logits_aux",
        "dbg_sem_s1": "sem_s2",  # approx (upsampled semantic)
        "dbg_rgb_s1": "rgb_s1",
        "dbg_up_s2_to_s1": "up_s2_to_s1",
        "dbg_fuse_s1": "fuse_s1",
        "dbg_feat_s1": "feat_s1",
    }
    for oname, tname in mapping.items():
        if oname in onnx_out and tname in captured:
            compare(oname, captured[tname], onnx_out[oname])
    # logits_s2 reconstruction: coarse + output_s2 delta
    if "output_s2" in captured and "coarse" in captured:
        logits_s2 = captured["coarse"] + captured["output_s2"][:, 0]
        compare("logits_s2_recon", logits_s2, onnx_out["dbg_logits_s2"])
    if "output_s1" in captured and "mask_logits_aux" in torch_out:
        prev = torch.nn.functional.interpolate(
            torch.from_numpy(torch_out["mask_logits_aux"])[:, None], size=(1024, 1024),
            mode="bilinear", align_corners=False).numpy()[:, 0]
        logits_s1 = prev + captured["output_s1"][:, 0]
        compare("logits_s1_recon", logits_s1, onnx_out["mask_logits"])
        compare("prev_s1_up", prev, onnx_out["dbg_logits_s2"]) if False else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
