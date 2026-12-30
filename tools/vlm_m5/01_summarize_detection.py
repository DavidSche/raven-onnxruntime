#!/usr/bin/env python3
"""Extract compact M5 Detection Benchmark summaries from evalrunner JSON.

Keeps all aggregate metrics (overall, strata, token/latency distributions) and
per-record finish/error counts while dropping the bulky per-image records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def summarize(src: Path) -> dict:
    raw = src.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    out = {
        "schema_version": "m5-detection-summary-v1",
        "source": src.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "protocol": data["protocol"],
        "prompt_name": data["prompt_name"],
        "preprocess_width": data["preprocess_width"],
        "preprocess_jpeg_quality": data["preprocess_jpeg_quality"],
        "max_new_tokens": data["max_new_tokens"],
        "model_load_ms": data["model_load_ms"],
        "runtime": data["runtime"],
        "datasets": {},
    }
    for name, ds in data["datasets"].items():
        summary = {k: v for k, v in ds.items() if k != "records"}
        records = ds.get("records", [])
        summary["records_count"] = len(records)
        finish_counts: dict[str, int] = {}
        error_messages: dict[str, int] = {}
        truncated = 0
        for rec in records:
            finish = rec.get("finish_reason", "")
            finish_counts[finish] = finish_counts.get(finish, 0) + 1
            if rec.get("truncated_at_max_new_tokens"):
                truncated += 1
            if rec.get("error"):
                error_messages[rec["error"]] = error_messages.get(rec["error"], 0) + 1
        summary["finish_counts"] = finish_counts
        summary["error_messages"] = error_messages
        summary["truncated_count"] = truncated
        out["datasets"][name] = summary
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, ds in out["datasets"].items():
        o = ds["optimal"]
        print(
            f"{name}: n={ds['n']} gt={ds['gt_total']} pred={ds['pred_total']} "
            f"P={o['precision']*100:.2f}% R={o['recall']*100:.2f}% F1={o['f1']*100:.2f}% "
            f"wall_p50={ds['wall_ms']['p50']:.1f}ms image_tokens_p50={ds['image_tokens']['p50']:.0f}"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
