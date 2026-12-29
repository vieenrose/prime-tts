#!/usr/bin/env python3
"""Unified v3 symbol table. symbol_table.json is generated from SYMBOLS here and nowhere else.

Phone ids 0..87 are identical to PrimeTTS v2.1 (ㄭ appended last, n_symbols = 88).
tone_id: 0 = none; zh 1..5 = tones (5 = neutral); en 0/1/2 = ARPABET stress (lang_id disambiguates).
"""
import json
import pathlib

ZHUYIN = [chr(c) for c in range(0x3105, 0x312A)]
ARPABET = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH "
           "UH UW V W Y Z ZH").split()
PUNCT = [",", ".", "?", "!", "…", "-", "'"]
SPECIAL = ["_blank", "_pad", "UNK", "SP"]
SYLLABIC = ["ㄭ"]
SYMBOLS = SPECIAL + ZHUYIN + ARPABET + PUNCT + SYLLABIC
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
LANG = {"zh": 0, "en": 1, "punct": 2}
DIALECT = {"zh-TW": 0, "zh-CN": 1, "en": 2}
MAX_TONE = 5


def table():
    return {
        "version": "v3",
        "symbols": SYMBOLS,
        "sym2id": SYM2ID,
        "n_symbols": len(SYMBOLS),
        "phones": [{"phone_id": i, "symbol": s,
                    "lang": "zh" if s in ZHUYIN or s in SYLLABIC else "en" if s in ARPABET else "punct"}
                   for i, s in enumerate(SYMBOLS)],
        "tone_id": {"none": 0, "zh": [1, 2, 3, 4, 5], "en_stress": [0, 1, 2]},
        "lang_id": LANG,
        "dialect_id": DIALECT,
        "max_tone": MAX_TONE,
    }


if __name__ == "__main__":
    out = pathlib.Path(__file__).with_name("symbol_table.json")
    out.write_text(json.dumps(table(), ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(out, len(SYMBOLS))
