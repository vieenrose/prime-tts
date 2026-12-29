#!/usr/bin/env python3
"""Build the runtime data files from the three upstream sources (see DATA_PROVENANCE.md).

    build_data.py <download dir>   # Unihan.zip STCharacters.txt TWVariants.txt cmudict.dict
writes data/chars.tsv, data/s2tw.tsv, data/cmudict.txt.gz
"""
import gzip
import pathlib
import re
import sys
import zipfile

from bopomofo import from_pinyin

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"


def chars(dl):
    out = {}
    with zipfile.ZipFile(dl / "Unihan.zip") as z:
        for line in z.read("Unihan_Readings.txt").decode("utf-8").split("\n"):
            p = line.split("\t")
            if len(p) == 3 and p[1] == "kMandarin":
                cp = int(p[0][2:], 16)
                if 0x3400 <= cp <= 0x9FFF:
                    # two values: zh-Hans first, zh-Hant (Taiwan) second
                    r = from_pinyin(p[2].split()[-1])
                    if r:
                        out[chr(cp)] = r
    (DATA / "chars.tsv").write_text("".join(f"{c}\t{r}\n" for c, r in sorted(out.items())), "utf-8")
    print("chars", len(out))


def s2tw(dl):
    table = {}
    for line in (dl / "STCharacters.txt").read_text("utf-8").split("\n"):
        if line and not line.startswith("#"):
            s, t = line.split("\t")
            cands = t.split()
            if s not in cands:          # a char that is also valid Traditional is never rewritten
                table[s] = cands[0]
    variants = {}
    for line in (dl / "TWVariants.txt").read_text("utf-8").split("\n"):
        if line and not line.startswith("#"):
            a, b = line.split("\t")
            variants[a] = b.split()[0]
    table = {s: variants.get(t, t) for s, t in table.items()}
    for a, b in variants.items():
        table.setdefault(a, b)
    (DATA / "s2tw.tsv").write_text("".join(f"{a}\t{b}\n" for a, b in sorted(table.items()) if a != b), "utf-8")
    print("s2tw", len(table))


def cmudict(dl):
    words = {}
    for line in (dl / "cmudict.dict").read_text("utf-8").split("\n"):
        line = line.split("#")[0].split()
        if len(line) > 1 and re.fullmatch(r"[a-z][a-z'.\-]*", line[0]):   # first pronunciation only
            words[line[0]] = " ".join(line[1:])
    with gzip.GzipFile(DATA / "cmudict.txt.gz", "wb", mtime=0) as f:
        f.write("".join(f"{w} {p}\n" for w, p in sorted(words.items())).encode())
    print("cmudict", len(words))


if __name__ == "__main__":
    dl = pathlib.Path(sys.argv[1])
    DATA.mkdir(exist_ok=True)
    chars(dl)
    s2tw(dl)
    cmudict(dl)
    for name in ("cmudict.LICENSE", "OpenCC.LICENSE"):
        (DATA / name).write_bytes((dl / name).read_bytes())
