#!/usr/bin/env python3
"""Hash M5-involved Go/Python source files for the M5 report.

Aggregate = SHA-256 over the newline-joined per-file SHA-256 hex strings of all
.go/.py files under vision/vlm, vision/wevisone, vision/qwen3vl and tools/vlm_m5
(sorted by path). This intentionally includes pre-existing files in those
packages; testdata/fixtures/out binary or JSON artifacts are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOTS = (
    Path("vision/vlm"),
    Path("vision/wevisone"),
    Path("vision/qwen3vl"),
    Path("tools/vlm_m5"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-out", type=Path, default=Path("tools/vlm_m5/out/m5_source_manifest.txt"))
    args = parser.parse_args()
    files: list[Path] = []
    for root in ROOTS:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".go", ".py"):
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
    args.manifest_out.write_text(
        f"# aggregate_sha256 {aggregate}\n# files {len(files)} lines {lines}\n" + "\n".join(manifest_lines) + "\n",
        encoding="utf-8",
    )
    print(f"files={len(files)} lines={lines} aggregate_sha256={aggregate}")
    print(f"wrote {args.manifest_out}")


if __name__ == "__main__":
    main()
