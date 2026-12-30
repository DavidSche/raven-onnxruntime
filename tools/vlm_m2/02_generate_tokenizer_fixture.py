#!/usr/bin/env python3
"""Generate the small pure-Go tokenizer testdata fixture + Rust tokenizers golden.

The fixture exercises every component required by the WeVisOne-VL tokenizer.json:
NFC normalizer, Split+ByteLevel pre-tokenizer, ByteLevel post-processor/decoder,
added tokens (special + non-special, prefix overlap), and BPE merges.  Golden
outputs are produced by the real HuggingFace `tokenizers` package so the Go
implementation can be checked offline without the 11.6MB real artifact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def build() -> Tokenizer:
    enc = bytes_to_unicode()
    vocab = {enc[b]: b for b in range(256)}
    merges = [
        ("h", "e"),
        ("l", "l"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        ("he", "he"),
    ]
    next_id = 256
    for pair in merges:
        merged = "".join(pair)
        if merged not in vocab:
            vocab[merged] = next_id
            next_id += 1
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\s+|[^\s]+"), behavior="isolated"),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, trim_offsets=True, use_regex=False
            ),
        ]
    )
    tok.post_processor = processors.ByteLevel(
        add_prefix_space=False, trim_offsets=True, use_regex=False
    )
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(
        [
            AddedToken("<special>", special=True, normalized=False),
            AddedToken("<boxy>", special=True, normalized=False),
        ]
    )
    tok.add_tokens(
        [
            AddedToken("<OBJ>", special=False, normalized=False),
            AddedToken("<box>", special=False, normalized=False),
        ]
    )
    return tok


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "vision" / "vlm" / "tokenizer" / "testdata"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = build()
    tokenizer_json = json.loads(tok.to_str())
    # Ensure all added-token flags stay in the strict subset supported by Go.
    for a in tokenizer_json["added_tokens"]:
        assert a["single_word"] is False and a["lstrip"] is False and a["rstrip"] is False
        assert a["normalized"] is False

    cases_text = [
        "",
        "hello world",
        "he he",
        "he<special>he",
        "<OBJ><box>",
        "e\u0301",
        "hello\u00a0world",
        "<box><boxy>",
        "<boxy><box>",
        "he\nhe",
        "hellohello",
        "HELLO",
        "aé",
        "中文",
        "he<box>he<OBJ>",
    ]
    cases = []
    for text in cases_text:
        enc = tok.encode(text)
        cases.append(
            {
                "text": text,
                "normalized": tok.normalizer.normalize_str(text),
                "ids": enc.ids,
                "tokens": enc.tokens,
                "decoded": tok.decode(enc.ids, skip_special_tokens=False),
            }
        )

    # Byte-level decoder lossy-UTF8 cases (base vocab IDs are raw byte values).
    decode_cases = [
        {"ids": [195], "skip_special_tokens": False, "decoded": "�"},
        {"ids": [169], "skip_special_tokens": False, "decoded": "�"},
        {"ids": [195, 195], "skip_special_tokens": False, "decoded": "��"},
        {"ids": [195, 169], "skip_special_tokens": False, "decoded": "é"},
        {"ids": [195, 169, 195], "skip_special_tokens": False, "decoded": "é�"},
        {"ids": [195, 195, 169], "skip_special_tokens": False, "decoded": "�é"},
        {"ids": [195, 195, 169, 195], "skip_special_tokens": False, "decoded": "�é�"},
        {
            "ids": [256, 262, 256],
            "skip_special_tokens": True,
            "decoded": tok.decode([256, 262, 256], skip_special_tokens=True),
        },
        {
            "ids": [256, 262, 256],
            "skip_special_tokens": False,
            "decoded": tok.decode([256, 262, 256], skip_special_tokens=False),
        },
        {
            "ids": [264, 265],
            "skip_special_tokens": True,
            "decoded": tok.decode([264, 265], skip_special_tokens=True),
        },
    ]
    for dc in decode_cases:
        expected = tok.decode(dc["ids"], skip_special_tokens=dc["skip_special_tokens"])
        assert expected == dc["decoded"], (dc, expected)

    base_vocab = tokenizer_json["model"]["vocab"]
    added = tokenizer_json["added_tokens"]
    golden = {
        "schema_version": 1,
        "fixture_version": "vlm-m2-tokenizer-fixture-v1",
        "generator": "tools/vlm_m2/02_generate_tokenizer_fixture.py",
        "source": "tokenizers synthetic fixture (NFC + Split/ByteLevel + BPE + added tokens)",
        "vocab_size": len(base_vocab),
        "added_token_count": len(added),
        "special_added_count": sum(1 for a in added if a["special"]),
        "added_tokens": added,
        "cases": cases,
        "decode_cases": decode_cases,
    }
    (out_dir / "tokenizer.json").write_text(
        json.dumps(tokenizer_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "golden.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {out_dir / 'tokenizer.json'} "
        f"(base={len(base_vocab)}, added={len(added)}, cases={len(cases)}, "
        f"decode_cases={len(decode_cases)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
