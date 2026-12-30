#!/usr/bin/env python3
"""Generate deterministic tokenizer fuzz cases (not committed) for M0 parity.

Writes _vlm_m0/output/tokenizer_fuzz.json with random strings built from
mixed Unicode categories, whitespace, emoji and added tokens.  The Go
prototype (tools/vlm_m0/go_tokenizer_proto) consumes the golden fixture and
the same schema subset as tokenizer_golden.json.  Run with `_vlm_m0/venv_m0`.
"""
from __future__ import annotations

import json
import os
import random
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
SOURCE_DIR = Path(os.environ.get("RAVEN_VLM_SOURCE_DIR", str(REPO.parent / "models" / "vlm" / "wevisone-vl-2b-source")))
OUT_PATH = Path(os.environ.get("RAVEN_VLM_M0_OUT", str(REPO.parent / "_vlm_m0" / "output"))) / "tokenizer_fuzz.json"
SEED = int(os.environ.get("RAVEN_VLM_FUZZ_SEED", "20261222"))
N_CASES = int(os.environ.get("RAVEN_VLM_FUZZ_CASES", "1500"))


def main() -> int:
    rng = random.Random(SEED)
    tok = Tokenizer.from_file(str(SOURCE_DIR / "tokenizer.json"))
    raw = json.loads((SOURCE_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    added = [x["content"] for x in raw["added_tokens"]]

    # Broad character pools by Unicode category, plus control/space edge cases.
    pools = {
        "L": [], "N": [], "P": [], "S": [], "M": [], "Z": [], "C": [],
    }
    for cp in list(range(0, 0x3000)) + list(range(0x3000, 0x3100)) + list(range(0x4E00, 0x4E80)) + list(range(0x1F300, 0x1FAFF)):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        cat = unicodedata.category(ch)[0]
        if cat in pools:
            pools[cat].append(ch)
    specials = [
        " ", " ", "  ", "\t", "\n", "\r", "\r\n", "\u00a0", "\u2003", "\u3000",
        "\x0b", "\x0c", "\u200b", "\u200d", "\ufe0f", "\u2028", "\u2029",
        "'s", "'S", "'t", "'re", "'ve", "'m", "'ll", "'d", "don't", "I'M",
    ]
    pools["Z"] += [" ", "\u00a0", "\u2003", "\u3000", "\u2028", "\u2029"]
    pools["C"] += ["\x00", "\x01", "\x1f", "\x7f", "\u200b", "\u200d", "\ufeff"]

    pieces = []
    for _ in range(300):
        cat = rng.choice(list(pools.keys()))
        pieces.append(rng.choice(pools[cat]))
    pieces += specials
    pieces += ["café", "cafe\u0301", "naïve", "你好", "世界", "こんにちは", "안녕하세요", "👋🏽", "👨‍👩‍👧‍👦"]
    pieces += rng.sample(added, 80)

    cases = []
    for i in range(N_CASES):
        n = rng.randint(0, 12)
        text = "".join(rng.choice(pieces) for _ in range(n))
        # Occasionally force an added token in the middle of a string.
        if i % 7 == 0:
            mid = rng.choice(added)
            pos = rng.randint(0, len(text))
            text = text[:pos] + mid + text[pos:]
        enc = tok.encode(text, add_special_tokens=False)
        cases.append({"text": text, "ids": enc.ids})
    out = {
        "seed": SEED,
        "count": len(cases),
        "added_tokens": [],
        "cases": cases,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=True), encoding="utf-8")
    print(json.dumps({"out": str(OUT_PATH), "bytes": OUT_PATH.stat().st_size, "cases": len(cases), "seed": SEED}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
