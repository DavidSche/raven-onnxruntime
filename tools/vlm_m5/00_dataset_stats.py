#!/usr/bin/env python3
"""Collect authoritative Detection Benchmark dataset statistics (M5).

Counts the local YOLO val602 split and the bench200 JSON manifest from disk so
the report can state the actual instance/empty-image counts and hash them. The
design document's earlier val602 numbers are kept only as a comparison note;
the local label files are authoritative.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

DEFAULT_VAL = Path(r"D:\D6-45\20260704_D6_0405-yolo-split\val")
DEFAULT_BENCH = Path(r"D:\D6-45\20260704_D6_0405-yolo-split\bench200")
DEFAULT_OUT = Path("tools/vlm_m5/out/m5_dataset_stats.json")


def collect_val(root: Path) -> dict:
    images_dir = root / "images"
    labels_dir = root / "labels"
    image_files = sorted(p for p in images_dir.iterdir() if p.is_file())
    label_files = sorted(p for p in labels_dir.glob("*.txt") if p.is_file())
    extensions = Counter(p.suffix.lower() for p in image_files)
    classes: Counter[str] = Counter()
    instances = 0
    empty = 0
    for label in label_files:
        lines = [ln.strip() for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty += 1
            continue
        for ln in lines:
            cls = ln.split()[0]
            classes[cls] += 1
            instances += 1
    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}
    mismatch = len(image_stems.symmetric_difference(label_stems))
    return {
        "root": str(root),
        "images": len(image_files),
        "labels": len(label_files),
        "instances": instances,
        "empty_label_files": empty,
        "classes": dict(sorted(classes.items())),
        "image_extensions": dict(sorted(extensions.items())),
        "image_label_stem_mismatch": mismatch,
    }


def collect_bench(root: Path) -> dict:
    manifest_path = root / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else []
    images_dir = root / "images"
    missing = 0
    gt_boxes = 0
    empty_gt = 0
    scenes: Counter[str] = Counter()
    for item in items:
        if not (images_dir / item["file"]).is_file():
            missing += 1
        gt = item.get("gt") or []
        gt_boxes += len(gt)
        if not gt:
            empty_gt += 1
        scenes[str(item.get("scene", ""))] += 1
    return {
        "root": str(root),
        "items": len(items),
        "gt_boxes": gt_boxes,
        "empty_gt_images": empty_gt,
        "scenes": dict(sorted(scenes.items())),
        "missing_images": missing,
        "manifest_type": "JSON array" if isinstance(data, list) else type(data).__name__,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-root", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--bench-root", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    val = collect_val(args.val_root)
    bench = collect_bench(args.bench_root)
    report = {
        "schema_version": "m5-dataset-stats-v1",
        "val602": val,
        "bench200": bench,
        "design_doc_claim_vs_actual": {
            "val602_doc": "602 images / 1264 person instances / 42 empty images",
            "val602_actual": (
                f"{val['images']} images / {val['instances']} instances / "
                f"{val['empty_label_files']} empty label files"
            ),
            "note": (
                "Design §6.2 says to follow local dataset manifest/hashes; "
                "actual filesystem labels are authoritative and differ from the "
                "earlier doc text. Report this gap honestly."
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: val602={val['images']}/{val['instances']} bench200={bench['items']}/{bench['gt_boxes']}")


if __name__ == "__main__":
    main()
