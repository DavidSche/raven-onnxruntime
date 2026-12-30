"""M0: inspect the official WeVisOne-VL-2B source artifact and local environment.

Run with the locked isolated M0 venv (Python 3.11.9, no system .pth leakage):
  _vlm_m0/venv_m0/Scripts/python.exe tools/vlm_m0/01_inspect_source.py
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO / "models" / "vlm" / "wevisone-vl-2b-source"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import importlib.metadata
    import numpy
    import torch
    import transformers
    from safetensors import safe_open

    source = Path(os.environ.get("RAVEN_VLM_SOURCE_DIR", str(DEFAULT_SOURCE)))
    if not source.is_dir():
        raise SystemExit(f"source dir not found: {source}")

    out_dir = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(REPO.parent / "_vlm_m0" / "output")))
    out_dir.mkdir(parents=True, exist_ok=True)

    files = {}
    for name in [
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors",
        "mask_decoder.pt",
    ]:
        p = source / name
        if p.exists():
            files[name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}

    cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((source / "tokenizer.json").read_text(encoding="utf-8"))
    processor = json.loads((source / "processor_config.json").read_text(encoding="utf-8"))

    mask_meta = {}
    mask_path = source / "mask_decoder.pt"
    if mask_path.exists():
        sd = torch.load(mask_path, map_location="cpu", weights_only=True)
        state = sd.get("state_dict", {})
        mask_meta = {
            "top_keys": list(sd.keys()),
            "seg_token_id": int(sd.get("seg_token_id")),
            "spatial_merge_size": int(sd.get("spatial_merge_size")),
            "cfg": sd.get("cfg"),
            "state_entries": len(state),
            "params": int(sum(v.numel() for v in state.values())),
            "visual_feature_layers": sd.get("cfg", {}).get("vision_feature_layers"),
            "cnn_image_size": sd.get("cfg", {}).get("cnn_image_size"),
        }

    keys = []
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_slice(k)
            keys.append((k, list(t.get_shape()), str(t.get_dtype())))
    key_map = {k: {"shape": s, "dtype": d} for k, s, d in keys}
    counts = {
        "tensors": len(keys),
        "language_model_tensors": sum(1 for k, _, _ in keys if k.startswith("model.language_model.")),
        "visual_tensors": sum(1 for k, _, _ in keys if k.startswith("model.visual.")),
        "vocab_rows": key_map["lm_head.weight"]["shape"][0],
        "hidden_size": key_map["lm_head.weight"]["shape"][1],
        "layer_count": len({int(k.split(".")[3]) for k, _, _ in keys if k.startswith("model.language_model.layers.")}),
        "visual_blocks": len({int(k.split(".")[3]) for k, _, _ in keys if k.startswith("model.visual.blocks.")}),
        "deepstack_mergers": len(
            {int(k.split(".")[3]) for k, _, _ in keys if k.startswith("model.visual.deepstack_merger_list.")}
        ),
        "has_tied_embeddings": cfg.get("tie_word_embeddings", False),
        "lm_head_equals_embed": False,
    }
    # Stream-compare raw BF16 payloads instead of holding two 1.2 GB tensors at once.
    import struct

    st_path = source / "model.safetensors"
    with st_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        a0, a1 = header["lm_head.weight"]["data_offsets"]
        b0, b1 = header["model.language_model.embed_tokens.weight"]["data_offsets"]
        if (a1 - a0) != (b1 - b0):
            counts["lm_head_equals_embed"] = False
        else:
            equal = True
            pos = 0
            length = a1 - a0
            chunk = 8 * 1024 * 1024
            while pos < length:
                n = min(chunk, length - pos)
                f.seek(data_start + a0 + pos)
                ba = f.read(n)
                f.seek(data_start + b0 + pos)
                bb = f.read(n)
                if ba != bb:
                    equal = False
                    break
                pos += n
            counts["lm_head_equals_embed"] = bool(equal)

    def pkg_version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "NOT_INSTALLED"

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
        "packages": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "torch_cuda_available": torch.cuda.is_available(),
            "transformers": transformers.__version__,
            "onnx": pkg_version("onnx"),
            "onnxruntime": pkg_version("onnxruntime"),
            "onnxscript": pkg_version("onnxscript"),
            "optimum": pkg_version("optimum"),
            "numpy": numpy.__version__,
            "tokenizers": pkg_version("tokenizers"),
            "pillow": pkg_version("Pillow"),
            "safetensors": pkg_version("safetensors"),
            "accelerate": pkg_version("accelerate"),
            "huggingface_hub": pkg_version("huggingface-hub"),
            "wevisone_vl": pkg_version("wevisone-vl"),
        },
        "sys_prefix": sys.prefix,
        "sys_base_prefix": sys.base_prefix,
        "is_isolated_venv": bool(sys.prefix != sys.base_prefix),
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_cuda_runtime": torch.version.cuda,
        "gpu": {
            "device_count": torch.cuda.device_count(),
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        },
    }

    report = {
        "source_dir": str(source),
        "files": files,
        "config": {
            "architectures": cfg.get("architectures"),
            "model_type": cfg.get("model_type"),
            "dtype": cfg.get("dtype"),
            "text_config": {
                k: cfg.get("text_config", {}).get(k)
                for k in [
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "vocab_size",
                    "tie_word_embeddings",
                    "rms_norm_eps",
                    "max_position_embeddings",
                    "rope_parameters",
                ]
            },
            "vision_config": cfg.get("vision_config"),
            "image_token_id": cfg.get("image_token_id"),
            "eos_token_id": cfg.get("eos_token_id"),
            "pad_token_id": cfg.get("pad_token_id"),
        },
        "tokenizer": {
            "version": tokenizer.get("version"),
            "normalizer": tokenizer.get("normalizer"),
            "pre_tokenizer": tokenizer.get("pre_tokenizer"),
            "post_processor": tokenizer.get("post_processor"),
            "decoder": tokenizer.get("decoder"),
            "vocab_size_base": len(tokenizer.get("model", {}).get("vocab", {})),
            "merges": len(tokenizer.get("model", {}).get("merges", [])),
            "added_tokens": len(tokenizer.get("added_tokens", [])),
            "added_min_id": min(t["id"] for t in tokenizer.get("added_tokens", [])),
            "added_max_id": max(t["id"] for t in tokenizer.get("added_tokens", [])),
            "seg_token_present": any(t.get("content") == "<OBJ>" for t in tokenizer.get("added_tokens", [])),
        },
        "processor": {
            "image_processor_type": processor.get("image_processor", {}).get("image_processor_type"),
            "processor_class": processor.get("processor_class"),
            "image_processor": processor.get("image_processor"),
        },
        "safetensors": counts,
        "mask_decoder": mask_meta,
        "environment": env,
    }
    out = out_dir / "source_inspection.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps({"env": env, "safetensors": counts, "mask_decoder": mask_meta}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
