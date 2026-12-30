#!/usr/bin/env python3
"""Generate tokenizer parity golden data for WeVisOne-VL / Qwen3-VL tokenizer.

Uses the tokenizers library (Rust implementation) directly against the shipped
tokenizer.json.  The golden file records every added token and a curated set of
pre-tokenizer/normalizer edge cases.  Run from the repo root with the locked
isolated M0 venv Python (`_vlm_m0/venv_m0`, tokenizers==0.22.2).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
SOURCE_DIR = Path(
    os.environ.get(
        "RAVEN_VLM_SOURCE_DIR",
        str(REPO.parent / "models" / "vlm" / "wevisone-vl-2b-source"),
    )
)
OUT_PATH = Path(
    os.environ.get(
        "RAVEN_VLM_M0_FIXTURES",
        str(Path(__file__).resolve().parent / "fixtures"),
    )
) / "tokenizer_golden.json"

TEXT_CASES = [
    "",
    "hello",
    "hello world",
    "hello  world",
    " hello",
    "hello ",
    "hello   world  ",
    "hello\nworld",
    "hello\r\nworld",
    "line1\n\nline2\r\nline3\r\rline4",
    "  \n\t  ",
    "\t\tmultiple\t\ttabs",
    "foo<OBJ>bar",
    "<OBJ>",
    "<OBJ><OBJ>",
    "<|im_start|>user\nhello<|im_end|>\n",
    "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><OBJ></OBJ><|im_end|>\n",
    "x<|image_pad|>y<|image_pad|><|image_pad|>z",
    "'s 't 're 've 'm 'll 'd",
    "'S 'T 'RE 'VE 'M 'LL 'D",
    "I'm don't we're they've it'll he'd",
    "I'M DON'T WE'RE THEY'VE IT'LL HE'D",
    "foo's bar'T baz'Re",
    "1234567890",
    "abc123def456",
    "3.14159",
    "-42",
    "a-b+c/d*e",
    "!?.,:;()[]{}<>\"'`~@#$%^&*_=+\\|/",
    "a  b   c    d",
    "a\u00a0b",  # non-breaking space
    "a\u2003b",  # em space
    "a\u3000b",  # ideographic space
    "caf\u00e9",
    "cafe\u0301",
    "\u00e9\u00e8\u00ea\u00eb",
    "na\u00efve r\u00e9sum\u00e9 co\u00f6perate",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "\u4eca\u65e5\u306f\u6674\u5929\u3067\u3059\u3002",
    "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4",
    "\u3053\u3093\u306b\u3061\u306f123\u4e16\u754c",
    "hello \U0001f44b\U0001f3fd world",
    "\U0001f44b\U0001f44b\U0001f44b",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
    "\U0001f600\U0001f601\U0001f602",
    "emoji\U0001f680intext",
    "\u2603 snowman \u2764\ufe0f",
    "e\u0301\u0327",
    "\u0301leading combining",
    "line1\rline2",
    "line1\nline2",
    "line1\r\n\r\nline2",
    "word\r\n",
    "word\n",
    "word ",
    "word   ",
    "  word",
    "<|endoftext|>",
    "<|im_end|>",
    "<|endoftext|><|im_end|><|im_start|>",
    "a<|im_end|>b",
    "<|object_ref_start|>obj<|object_ref_end|>",
    "<point>1,2</point><polygon>0,0 1,1 1,0</polygon>",
    "prefix <OBJ> suffix",
    "foo_bar_baz",
    "ABCdefGHIjkl",
    "a1b2c3",
    "  leading and trailing  ",
    "Multiple   spaces\n\nand\ttabs 123!@#",
]


def main() -> int:
    tok_path = SOURCE_DIR / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    added = raw["added_tokens"]

    added_items = []
    failures = []
    for item in added:
        content = item["content"]
        enc = tokenizer.encode(content, add_special_tokens=False)
        if enc.ids != [item["id"]]:
            failures.append({"id": item["id"], "content": content, "ids": enc.ids, "tokens": enc.tokens})
        added_items.append({
            "id": item["id"],
            "content": content,
            "special": bool(item.get("special", False)),
            "ids": enc.ids,
            "tokens": enc.tokens,
        })

    cases = []
    for text in TEXT_CASES:
        enc = tokenizer.encode(text, add_special_tokens=False)
        normalized = tokenizer.normalizer.normalize_str(text) if tokenizer.normalizer is not None else text
        decoded = tokenizer.decode(enc.ids, skip_special_tokens=False)
        cases.append({
            "text": text,
            "normalized": normalized,
            "ids": enc.ids,
            "tokens": enc.tokens,
            "decoded": decoded,
        })

    out = {
        "source_tokenizer": str(tok_path),
        "tokenizer_version": raw.get("version"),
        "normalizer": raw.get("normalizer"),
        "pre_tokenizer": raw.get("pre_tokenizer"),
        "post_processor": raw.get("post_processor"),
        "decoder": raw.get("decoder"),
        "model_type": raw["model"].get("type"),
        "vocab_size": len(raw["model"]["vocab"]),
        "base_vocab_max_id": max(raw["model"]["vocab"].values()),
        "added_token_count": len(added),
        "special_added_count": sum(1 for x in added if x.get("special")),
        "added_failures": failures,
        "added_tokens": added_items,
        "cases": cases,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=True, indent=1), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_PATH),
        "bytes": OUT_PATH.stat().st_size,
        "added_tokens": len(added_items),
        "added_failures": hypotheses(failures),
        "cases": len(cases),
        "sample": [{"text": c["text"][:30], "ids": c["ids"][:12]} for c in cases[:4]],
    }, ensure_ascii=False, indent=1))
    return 1 if failures else 0


def hypotheses(failures):
    return failures[:5]


if __name__ == "__main__":
    raise SystemExit(main())
