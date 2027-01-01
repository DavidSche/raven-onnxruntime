#!/usr/bin/env python3
"""Hash Phase 48-involved Go/Python sources for the frozen M48 report.

Aggregate = SHA-256 over the newline-joined per-file SHA-256 hex strings of all
.go/.py files under vision/vlm, vision/qwen3vl and tools/vlm_m48 (sorted by
path), excluding the self-referential checker package
tools/vlm_m48/qwen3vl4blongctxcheck. Unlike the historical M5/M6 manifests,
this manifest only covers the packages touched/read by Phase 48 so the
historical aggregate SHAs can be recorded unchanged alongside the new
aggregate.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOTS = (
    Path("vision/vlm"),
    Path("vision/qwen3vl"),
    Path("tools/vlm_m48"),
)
SCHEMA = "phase48-qwen3vl4b-v4-longctx-source-manifest-v1"
SUFFIXES = (".go", ".py")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-out", type=Path, default=Path("tools/vlm_m48/out/phase48_source_manifest.txt"))
    args = parser.parse_args()
    files: list[Path] = []
    for root in ROOTS:
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix not in SUFFIXES:
                continue
            # The checker validates this manifest and therefore carries the
            # aggregate digest as a constant; exclude it to avoid a hash cycle.
            if "qwen3vl4blongctxcheck" in p.parts:
                continue
            files.append(p)
    files.sort(key=lambda p: p.as_posix())
    lines = 0
    per_file: list[str] = []
    manifest_lines: list[str] = []
    for p in files:
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        per_file.append(digest)
        lines += len(raw.splitlines())
        manifest_lines.append(f"{digest}  {p.as_posix()}")
    aggregate = hashlib.sha256(("\n".join(per_file) + "\n").encode("ascii")).hexdigest()
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# schema {SCHEMA}\n"
        f"# roots {','.join(p.as_posix() for p in ROOTS)}\n"
        f"# suffixes {','.join(SUFFIXES)}\n"
        f"# aggregate_sha256 {aggregate}\n"
        f"# files {len(files)} lines {lines}\n"
    )
    args.manifest_out.write_text(header + "\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"files={len(files)} lines={lines} aggregate_sha256={aggregate}")
    print(f"wrote {args.manifest_out}")


if __name__ == "__main__":
    main()
