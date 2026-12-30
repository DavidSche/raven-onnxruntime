#!/usr/bin/env python3
"""Hash Phase 2 sources and artifacts reproducibly.

Outputs a manifest with per-file SHA-256 and an aggregate over the sorted
per-file hex digests (same convention as 02_hash_sources.py). The source
set covers the VLM packages/tools plus the ort Go binding and lint/CI config.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

SOURCE_ROOTS = (
    Path("vision/vlm"),
    Path("vision/wevisone"),
    Path("vision/qwen3vl"),
    Path("tools/vlm_m5"),
    Path("ort"),
)
EXTRA_SOURCES = (
    Path(".golangci.yml"),
    Path(".github/workflows/ci.yml"),
)
ARTIFACTS = (
    "tools/vlm_m5/out/m5_whole_image_audit.json",
    "tools/vlm_m5/out/m6_go_test_pure.log",
    "tools/vlm_m5/out/m6_go_test_gated.log",
    "tools/vlm_m5/out/m6_iobinding_decode.json",
    "tools/vlm_m5/out/m6_iobinding_decode.log",
    "tools/vlm_m5/out/m6_iobinding_kv.json",
    "tools/vlm_m5/out/m6_iobinding_kv.log",
    "tools/vlm_m5/out/m6_iobinding_kv5120.json",
    "tools/vlm_m5/out/m6_iobinding_kv5120.log",
    "tools/vlm_m5/out/m6_iobinding_stability.json",
    "tools/vlm_m5/out/m6_iobinding_stability.log",
    "tools/vlm_m5/out/m5_source_manifest.txt",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("tools/vlm_m5/out/m6_source_manifest.txt"))
    args = parser.parse_args()

    files: list[Path] = []
    for root in SOURCE_ROOTS:
        files.extend(p for p in root.rglob("*") if p.is_file() and p.suffix in (".go", ".py"))
    files.extend(p for p in EXTRA_SOURCES if p.is_file())
    files.extend(Path(p) for p in ARTIFACTS if Path(p).is_file() and Path(p).resolve() != args.out.resolve())
    files.sort(key=lambda p: p.as_posix())

    source_digests: list[str] = []
    lines: list[str] = []
    total_lines = 0
    for p in files:
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if not any(p.resolve() == Path(a).resolve() for a in ARTIFACTS):
            source_digests.append(digest)
            total_lines += len(raw.splitlines())
        lines.append(f"{digest}  {p.as_posix()}")
    aggregate = hashlib.sha256(("\n".join(source_digests) + "\n").encode("ascii")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        f"# aggregate_sha256 {aggregate}\n# source_files {len(source_digests)} source_lines {total_lines}\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    print(f"source_files={len(source_digests)} source_lines={total_lines} aggregate_sha256={aggregate}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
