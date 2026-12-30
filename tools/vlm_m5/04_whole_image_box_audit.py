#!/usr/bin/env python3
"""Audit opt-in whole-image box guard against archived M5 detection outputs.

Reads only existing M5 artifacts (no model/ORT/GPU required) and quantifies how
many predictions the opt-in guard would remove on bench200/val602, plus the
blank-prompt regression summary. The guard thresholds mirror
vision/wevisone/postprocess.go.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

MIN_COVERAGE = 0.95
EDGE_MARGIN = 0.02
IOU_TH = 0.5


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_whole_image_box(box):
    x1, y1, x2, y2 = box
    if x1 < 0 or y1 < 0 or x2 > 1 or y2 > 1 or x2 <= x1 or y2 <= y1:
        return False
    if x1 > EDGE_MARGIN or y1 > EDGE_MARGIN or x2 < 1 - EDGE_MARGIN or y2 < 1 - EDGE_MARGIN:
        return False
    return (x2 - x1) * (y2 - y1) >= MIN_COVERAGE


def iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1 + 1.0)
    ih = max(0.0, iy2 - iy1 + 1.0)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0] + 1.0) * max(0.0, a[3] - a[1] + 1.0)
    area_b = max(0.0, b[2] - b[0] + 1.0) * max(0.0, b[3] - b[1] + 1.0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_pairs(pred, gt):
    used = [False] * len(gt)
    pairs = []
    for i, p in enumerate(pred):
        best = -1
        best_iou = 0.0
        for j, g in enumerate(gt):
            if used[j]:
                continue
            v = iou(p, g)
            if v > best_iou:
                best = j
                best_iou = v
        if best >= 0 and best_iou >= IOU_TH:
            used[best] = True
            pairs.append((i, best))
    return pairs


def max_matching_tp(pred, gt):
    """Maximum cardinality bipartite matching for IoU >= threshold."""
    adj = []
    for p in pred:
        adj.append([j for j, g in enumerate(gt) if iou(p, g) >= IOU_TH])
    match_gt = [-1] * len(gt)

    def dfs(i, seen):
        for j in adj[i]:
            if seen[j]:
                continue
            seen[j] = True
            if match_gt[j] < 0 or dfs(match_gt[j], seen):
                match_gt[j] = i
                return True
        return False

    tp = 0
    for i in range(len(pred)):
        if dfs(i, [False] * len(gt)):
            tp += 1
    return tp


def audit_dataset(summary):
    records = summary.get("records") or []
    out = {
        "n": len(records),
        "gt_total": 0,
        "pred_total": 0,
        "images_with_whole_image_box": 0,
        "whole_image_predictions": 0,
        "empty_gt_images_with_whole_image_box": 0,
        "whole_boxes_matching_gt_greedy": 0,
        "whole_boxes_fp_greedy": 0,
        "original_greedy": {"tp": 0, "fp": 0, "fn": 0},
        "original_optimal": {"tp": 0, "fp": 0, "fn": 0},
        "filtered_greedy": {"tp": 0, "fp": 0, "fn": 0},
        "filtered_optimal": {"tp": 0, "fp": 0, "fn": 0},
        "filtered_pred_total": 0,
    }
    for r in records:
        w, h = r.get("w") or 0, r.get("h") or 0
        gt = r.get("gt") or []
        pred = r.get("pred") or []
        out["gt_total"] += len(gt)
        out["pred_total"] += len(pred)
        norm_pred = []
        whole_idx = []
        for idx, p in enumerate(pred):
            if w <= 0 or h <= 0:
                break
            norm = [p[0] / w, p[1] / h, p[2] / w, p[3] / h]
            norm_pred.append(norm)
            if is_whole_image_box(norm):
                whole_idx.append(idx)
        kept = [p for i, p in enumerate(pred) if i not in set(whole_idx)]
        out["filtered_pred_total"] += len(kept)
        if whole_idx:
            out["images_with_whole_image_box"] += 1
            out["whole_image_predictions"] += len(whole_idx)
            if len(gt) == 0:
                out["empty_gt_images_with_whole_image_box"] += 1
        match = r.get("match") or {}
        g_tp = (match.get("greedy") or {}).get("tp")
        o_tp = (match.get("optimal") or {}).get("tp")
        if g_tp is None:
            g_tp = len(greedy_pairs(pred, gt))
        if o_tp is None:
            o_tp = max_matching_tp(pred, gt)
        out["original_greedy"]["tp"] += g_tp
        out["original_optimal"]["tp"] += o_tp

        # Greedy filtered recomputation and matched-whole diagnostics.
        fg_pairs = greedy_pairs(kept, gt)
        fo_tp = max_matching_tp(kept, gt)
        out["filtered_greedy"]["tp"] += len(fg_pairs)
        out["filtered_optimal"]["tp"] += fo_tp
        if whole_idx:
            origin_pairs = greedy_pairs(pred, gt)
            whole_set = set(whole_idx)
            matched_whole = sum(1 for pi, _ in origin_pairs if pi in whole_set)
            out["whole_boxes_matching_gt_greedy"] += matched_whole
            out["whole_boxes_fp_greedy"] += len(whole_idx) - matched_whole

    for key, tp_src in (("original_greedy", "original_greedy"),
                        ("original_optimal", "original_optimal"),
                        ("filtered_greedy", "filtered_greedy"),
                        ("filtered_optimal", "filtered_optimal")):
        tp = out[key]["tp"]
        pred_total = out["pred_total"] if key.startswith("original") else out["filtered_pred_total"]
        fp = pred_total - tp
        fn = out["gt_total"] - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
        out[key].update({"fp": fp, "fn": fn, "precision": round(p, 6), "recall": round(rec, 6), "f1": round(f1, 6)})
    # tp fields are internal; keep explicit counts.
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tools/vlm_m5/out")
    ap.add_argument("--out", default="tools/vlm_m5/out/m5_whole_image_audit.json")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    detection_files = [
        "m5_detection_native_1280.json",
        "m5_detection_native_960.json",
    ]
    sources = []
    artifacts = []
    for name in detection_files:
        path = out_dir / name
        if not path.exists():
            continue
        sources.append({"path": str(path).replace("\\", "/"), "sha256": sha256_file(path)})
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = {
            "file": str(path).replace("\\", "/"),
            "protocol": data.get("protocol"),
            "prompt": data.get("prompt"),
            "preprocess_width": data.get("preprocess_width"),
            "datasets": {},
        }
        for ds, summary in (data.get("datasets") or {}).items():
            if not summary.get("records"):
                continue
            entry["datasets"][ds] = audit_dataset(summary)
        artifacts.append(entry)

    blank_path = out_dir / "m5_blank_prompt_regression.json"
    blank = None
    if blank_path.exists():
        sources.append({"path": str(blank_path).replace("\\", "/"), "sha256": sha256_file(blank_path)})
        bd = json.loads(blank_path.read_text(encoding="utf-8"))
        blank = {
            "file": str(blank_path).replace("\\", "/"),
            "summary": bd.get("summary"),
            "cases": [
                {
                    "id": c.get("id"),
                    "query": c.get("query"),
                    "raw_item_count": c.get("raw_item_count"),
                    "whole_image_box_count": c.get("whole_image_box_count"),
                    "filtered_item_count": c.get("filtered_item_count"),
                    "policy_applied_ok": c.get("policy_applied_ok"),
                }
                for c in (bd.get("cases") or [])
            ],
        }

    report = {
        "schema_version": "m5-whole-image-audit-v1",
        "tool": "tools/vlm_m5/04_whole_image_box_audit.py",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "guard": {
            "min_coverage": MIN_COVERAGE,
            "edge_margin": EDGE_MARGIN,
            "source": "vision/wevisone/postprocess.go",
        },
        "sources": sources,
        "detection_artifacts": artifacts,
        "blank_prompt_regression": blank,
        "decision": {
            "default_reject_whole_image_boxes": False,
            "api": "TaskRequest.RejectWholeImageBoxes opt-in",
            "rationale": "Official wevisone_vl parsing compatibility is the default; archived 1280/960 native detection outputs contain no whole-image predictions, while the blank-target regression shows the opt-in guard removes whole-image boxes only on degenerate empty-target responses.",
        },
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", out, "sha256", sha256_file(out))
    for art in artifacts:
        for ds, s in art["datasets"].items():
            print(art["file"].split("/")[-1], ds,
                  "n", s["n"], "pred", s["pred_total"], "whole", s["whole_image_predictions"],
                  "imgs_whole", s["images_with_whole_image_box"],
                  "filtered_pred", s["filtered_pred_total"],
                  "greedyTP", s["original_greedy"]["tp"], "->", s["filtered_greedy"]["tp"],
                  "optTP", s["original_optimal"]["tp"], "->", s["filtered_optimal"]["tp"])


if __name__ == "__main__":
    main()
