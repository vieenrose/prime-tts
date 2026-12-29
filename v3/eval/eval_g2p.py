#!/usr/bin/env python3
"""Score prime-g2p-tw (fp32, int8, lexicon-only) against the PrimeTTS v2.1 baseline (g2pw int8 + g2p_en).

    eval_g2p.py --models DIR [--baseline DIR] [--out report.json]

--baseline DIR (evaluation only, never shipped) holds g2pw_min/ (the v2.1 torch-free g2pW runner),
G2PWModel/ (downloaded on first use) and char_overrides.tsv / word_overrides.tsv; it needs g2p_en.
"""
import argparse
import collections
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "g2p"))
sys.path.insert(0, str(HERE.parent / "src"))          # layout used on the training machine

from bopomofo import from_pinyin  # noqa: E402
from frontend import Frontend  # noqa: E402
from text_norm import is_zh  # noqa: E402


def rows(name):
    return [json.loads(x) for x in (HERE / name).read_text("utf-8").split("\n") if x.strip()]


def numbered(p):
    marks = {"1": "\u0304", "2": "\u0301", "3": "\u030c", "4": "\u0300", "5": ""}
    return from_pinyin(p[:-1] + marks[p[-1]])


class Baseline:
    def __init__(self, path):
        path = pathlib.Path(path).resolve()
        sys.path.append(str(path))
        from g2p_en import G2p
        from g2pw_min import G2PWConverter
        self.g2pw = G2PWConverter(model_dir=str(path / "G2PWModel") + "/")
        self.en = G2p()

        def tsv(n):
            return [x.split("\t") for x in (path / n).read_text("utf-8").split("\n") if x and not x.startswith("#")]
        self.char_ov = {c: (numbered(cn), numbered(tw)) for c, cn, tw, *_ in tsv("char_overrides.tsv")}
        self.word_ov = [(w, [numbered(s) for s in r.split()]) for w, r, *_ in tsv("word_overrides.tsv")]

    def readings(self, text, overrides=False):
        out = self.g2pw(text)[0]
        if overrides:
            out = [self.char_ov[c][1] if c in self.char_ov and r == self.char_ov[c][0] else r
                   for c, r in zip(text, out)]
            for word, syl in self.word_ov:
                at = text.find(word)
                while at >= 0:
                    out[at:at + len(word)] = syl
                    at = text.find(word, at + 1)
        return out


def poly_score(items, fn):
    ok = n = sent = 0
    per_char, errors, ms = collections.defaultdict(lambda: [0, 0]), [], 0.0
    for it in items:
        t0 = time.perf_counter()
        got = fn(it["text"])
        ms += (time.perf_counter() - t0) * 1000
        good = True
        for t in it["targets"]:
            hit = got[t["i"]] == t["bopomofo"]
            ok += hit
            n += 1
            per_char[t["char"]][0] += hit
            per_char[t["char"]][1] += 1
            if not hit:
                good = False
                errors.append({"id": it["id"], "char": t["char"], "want": t["bopomofo"], "got": got[t["i"]],
                               "text": it["text"]})
        sent += good
    return {"accuracy": ok / n, "correct": ok, "targets": n, "sentence_accuracy": sent / len(items),
            "ms_per_sentence": ms / len(items), "per_char": {c: v for c, v in sorted(per_char.items())},
            "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--out", default="g2p_eval.json")
    a = ap.parse_args()
    systems = {"v3_fp32": Frontend(a.models), "v3_int8": Frontend(a.models, int8=True),
               "v3_lexicon_only": Frontend(neural=False)}
    fns = {k: f.readings for k, f in systems.items()}
    base = Baseline(a.baseline) if a.baseline else None
    if base:
        fns["g2pw_int8"] = base.readings
        fns["g2pw_int8+tw_overrides"] = lambda t: base.readings(t, True)
    report = {s: {k: poly_score(rows(s + ".jsonl"), f) for k, f in fns.items()}
              for s in ("tw_polyphones_300", "tw_confirm_120")}

    for name in ("eval_v3_60.jsonl", "eval_big.jsonl"):
        res = {}
        for kind in ("v3_fp32", "v3_int8"):
            fe = systems[kind]
            unknown, han, agree, diff, en_words, en_same, ms = [], 0, 0, [], 0, 0, 0.0
            for it in rows(name):
                t0 = time.perf_counter()
                out = fe(it["text"])
                ms += (time.perf_counter() - t0) * 1000
                unknown += out["unknown"]
                if not base:
                    continue
                text = out["text"]
                mine, ref = fe.readings(text), base.readings(text, True)
                for i, c in enumerate(text):
                    if is_zh(c):
                        han += 1
                        agree += mine[i] == ref[i]
                        if mine[i] != ref[i]:
                            diff.append([it["id"], c, mine[i], ref[i], text])
                for w in __import__("re").findall(r"[A-Za-z]+(?:'[A-Za-z]+)*", text):
                    strip = lambda s: [p.rstrip("012") for p in s if p.strip() and p[0].isalpha()]
                    en_words += 1
                    en_same += strip(fe.english(w).split()) == strip(base.en(w))
            n = len(rows(name))
            res[kind] = {"sentences": n, "unknown_chars": unknown, "ms_per_sentence": ms / n}
            if base:
                res[kind].update(han_chars=han, han_agreement_with_baseline=agree / max(han, 1), han_diffs=diff,
                                 en_words=en_words, en_word_agreement_with_g2p_en=en_same / max(en_words, 1))
        report[name] = res

    info = json.loads((pathlib.Path(a.models) / "g2p_meta.json").read_text("utf-8"))
    report["model"] = {k: info[k] for k in ("poly", "oov", "total_params")}
    if base:
        from train_oov import per, split
        test = [(w, p.split()) for w, p in systems["v3_fp32"].cmu.items() if split(w) == "test"]
        hyp = {"v3_fp32": [(systems["v3_fp32"]._oov(w).split(), r) for w, r in test],
               "v3_int8": [(systems["v3_int8"]._oov(w).split(), r) for w, r in test],
               # g2p_en's neural part was trained on cmudict, very likely including these words
               "g2p_en_neural": [(base.en.predict("".join(c for c in w if c.isalpha())), r) for w, r in test]}
        report["cmudict_heldout_per"] = {k: dict(zip(("per", "per_no_stress"), per(v)), words=len(test))
                                         for k, v in hyp.items()}
    pathlib.Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    for name in ("tw_polyphones_300", "tw_confirm_120"):
        print(name)
        for k, v in report[name].items():
            print(f"  {k:24s} acc {v['accuracy']:.4f} ({v['correct']}/{v['targets']}) sent {v['sentence_accuracy']:.4f}")
    print(json.dumps(report.get("cmudict_heldout_per"), indent=1), report["model"])


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
