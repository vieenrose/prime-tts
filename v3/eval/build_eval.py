#!/usr/bin/env python3
"""Turn the frozen .src files into JSONL. Usage: build_eval.py [--check]"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
MARKS = {"ˊ": "2", "ˇ": "3", "ˋ": "4", "˙": "5"}


def reading(b):
    """'ㄌㄜˋ' -> 'ㄌㄜ4' (tone 1 is unmarked in the source)."""
    tone = "1"
    for m, t in MARKS.items():
        if m in b:
            tone, b = t, b.replace(m, "")
    return b + tone


def parse(line):
    text, targets, pos = "", [], 0
    for m in re.finditer(r"\{(.)=([^}]+)\}", line):
        text += line[pos:m.start()]
        targets.append({"i": len(text), "char": m.group(1), "bopomofo": reading(m.group(2))})
        text += m.group(1)
        pos = m.end()
    return text + line[pos:], targets


def rows():
    poly = []
    for line in (HERE / "tw_polyphones_300.src").read_text("utf-8").split("\n"):
        if line and not line.startswith("#"):
            text, t = parse(line)
            assert t and all(text[x["i"]] == x["char"] for x in t), line
            poly.append({"id": f"poly{len(poly) + 1:03d}", "text": text, "targets": t})
    v3 = []
    for line in (HERE / "eval_v3_60.src").read_text("utf-8").split("\n"):
        if line and not line.startswith("#"):
            cat, text = line.split("\t")
            v3.append({"id": f"v3_{len(v3) + 1:02d}", "category": cat, "text": text})
    assert len(poly) >= 300 and len({p["text"] for p in poly}) == len(poly)
    assert [sum(r["category"] == c for r in v3) for c in ("zh", "mix", "entity")] == [20, 20, 20]
    confirm = []
    for line in (HERE / "tw_confirm_120.src").read_text("utf-8").split("\n"):
        if line and not line.startswith("#"):
            text, t = parse(line)
            confirm.append({"id": f"conf{len(confirm) + 1:03d}", "text": text, "targets": t})
    return {"tw_confirm_120.jsonl": confirm, "tw_polyphones_300.jsonl": poly, "eval_v3_60.jsonl": v3}


if __name__ == "__main__":
    for name, data in rows().items():
        out = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        if "--check" in sys.argv:
            assert (HERE / name).read_text("utf-8") == out, name + " differs from its source"
        else:
            (HERE / name).write_text(out, "utf-8")
        print(name, len(data))
