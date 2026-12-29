"""prime-g2p-tw runtime (Apache-2.0): Taiwan Mandarin + English text -> phone/tone/lang/dialect ids.

Only numpy and onnxruntime are needed at run time.

Priority for a Han character: inline [..] > tw_overrides.tsv > fixed words > X[conj] override >
neural polyphone model > default reading.
Inline syntax: 垃圾[ㄌㄜˋ ㄙㄜˋ] replaces the N preceding characters by N syllables; tomato[T AH0 M AA1 T OW0]
replaces the preceding word; after a space, punctuation or at the start the sound is simply inserted.
"""
import gzip
import json
import logging
import pathlib
import re

from bopomofo import from_marked, is_bopomofo
from symbols import ARPABET, DIALECT, LANG, PUNCT, SYM2ID, ZHUYIN
from text_norm import is_zh, normalize

HERE = pathlib.Path(__file__).resolve().parent
log = logging.getLogger("prime-g2p-tw")

# word-table entries that depend on segmentation: left to the model instead of being locked
SOFT_WORDS = {"人為", "為人", "分為"}
# 一 keeps tone 1 after these (ordinals, dates, 唯一 之一 ...) and before a numeral, 月 or 號
NUMERALS = "零一二三四五六七八九十百千萬億兩0123456789"
LETTER_ARP = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", [
    "EY1", "B IY1", "S IY1", "D IY1", "IY1", "EH1 F", "JH IY1", "EY1 CH", "AY1", "JH EY1", "K EY1", "EH1 L",
    "EH1 M", "EH1 N", "OW1", "P IY1", "K Y UW1", "AA1 R", "EH1 S", "T IY1", "Y UW1", "V IY1",
    "D AH1 B AH0 L Y UW0", "EH1 K S", "W AY1", "Z IY1"]))
_TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|.", re.S)
_OVERRIDE = re.compile(r"\[([^\[\]]*)\]")


def _tsv(path):
    for line in pathlib.Path(path).read_text("utf-8").split("\n"):
        if line.strip() and not line.startswith("#"):
            yield line.split("\t")


def load_polyphones(path=HERE / "data" / "polyphones.src"):
    """char -> [readings, default first], and word -> {offset: reading}."""
    cands, words = {}, {}
    for line in pathlib.Path(path).read_text("utf-8").split("\n"):
        if not line or line.startswith("#"):
            continue
        char, reading, locked, _ = line.split("|")
        reading = from_marked(reading)
        cands.setdefault(char, [])
        if reading not in cands[char]:
            cands[char].append(reading)
        for w in locked.split():
            for i, c in enumerate(w):
                if c == char:
                    words.setdefault(w, {})[i] = reading
    return cands, words


def _is_arpabet(s):
    return bool(s.split()) and all(p.rstrip("012") in ARPABET for p in s.split())


class Frontend:
    def __init__(self, model_dir=HERE / "models", overrides=(), int8=False, threads=2, neural=True):
        data = HERE / "data"
        self.chars = dict(_tsv(data / "chars.tsv"))
        self.chars.update({c: from_marked(r) for c, r in _tsv(data / "tw_chars.tsv")})
        self.s2tw = str.maketrans(dict(_tsv(data / "s2tw.tsv")))
        with gzip.open(data / "cmudict.txt.gz", "rt", encoding="utf-8") as f:
            self.cmu = dict(line.rstrip("\n").split(" ", 1) for line in f)
        self.cands, self.words = load_polyphones()
        for c, r in self.cands.items():
            self.chars[c] = r[0]
        for word, reading in _tsv(data / "lexicon_tw.tsv"):
            self.words[word] = dict(enumerate(map(from_marked, reading.split())))
        for w in SOFT_WORDS:
            self.words.pop(w, None)
        self.user_words, self.user_en, self.conj = {}, {}, {}
        for path in (data / "tw_overrides.tsv", *overrides):
            for text, reading in _tsv(path):
                self.add_override(text, reading)
        self.poly = self.oov = None
        if neural:
            self._load_models(pathlib.Path(model_dir), int8, threads)

    def add_override(self, text, reading):
        if text.endswith("[conj]"):
            self.conj[text[:-6]] = from_marked(reading)
        elif text.isascii():
            if not _is_arpabet(reading):
                raise ValueError(f"override {text!r}: not ARPABET: {reading!r}")
            self.user_en[text.lower()] = reading
        else:
            syl = [from_marked(x) for x in reading.split()]
            if len(syl) != len(text):
                raise ValueError(f"override {text!r}: need one syllable per character")
            self.user_words[text] = dict(enumerate(syl))

    def _load_models(self, model_dir, int8, threads):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        meta = json.loads((model_dir / "g2p_meta.json").read_text("utf-8"))
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        sfx = "int8" if int8 else "fp32"

        def session(name):
            return ort.InferenceSession(str(model_dir / f"{name}_{sfx}.onnx"), opt, providers=["CPUExecutionProvider"])

        self.poly, self.oov = session("poly"), session("oov")
        self.char_id = {c: i for i, c in enumerate(meta["chars"]) if i >= 2}
        self.label_id = {r: i for i, r in enumerate(meta["labels"])}
        self.labels = meta["labels"]
        self.letters = {c: i for i, c in enumerate(meta["letters"]) if i >= 1}
        self.oov_phones = meta["oov_phones"]

    # ---- Mandarin ----------------------------------------------------------------------------------
    def _lock(self, text, table):
        """position -> reading from every table word found in text; the longest word wins."""
        best = {}
        longest = max(map(len, table), default=0)
        for i in range(len(text)):
            for n in range(min(longest, len(text) - i), 0, -1):
                for off, r in table.get(text[i:i + n], {}).items():
                    old = best.get(i + off)
                    if old is None or n > old[0]:
                        best[i + off] = (n, r)
                    elif n == old[0] and r != old[1]:
                        best[i + off] = (n, None)        # two readings claim it: let the model decide
        return {i: r for i, (_, r) in best.items() if r}

    def readings(self, text, forced=None):
        """One reading ('ㄌㄜ4') or None per character of text."""
        text = text.translate(self.s2tw)
        fixed = self._lock(text, self.words)
        for i, c in enumerate(text):
            if c in self.conj and i not in fixed:
                fixed[i] = self.conj[c]
        fixed.update(self._lock(text, self.user_words))
        fixed.update(forced or {})
        out = [fixed.get(i) or self.chars.get(c) for i, c in enumerate(text)]
        todo = [i for i, c in enumerate(text) if i not in fixed and len(self.cands.get(c, ())) > 1]
        if todo and self.poly is not None:
            ids = self.np.array([[self.char_id.get(c, 1) for c in text]], self.np.int64)
            logits = self.poly.run(None, {"ids": ids})[0][0]
            for i in todo:
                cands = self.cands[text[i]]
                out[i] = max(cands, key=lambda r: logits[i, self.label_id[r]])
        return out

    def _sandhi(self, text, readings, keep):
        """Tone change of 一 and 不 as spoken in Taiwan; applied to the output, never to readings()."""
        out = list(readings)
        for i, c in enumerate(text):
            if c not in "一不" or i in keep or i + 1 >= len(text) or not readings[i + 1]:
                continue
            nxt, tone = text[i + 1], readings[i + 1][-1]
            if nxt == "個":
                tone = "4"                                   # neutral 個 is underlyingly tone 4
            if c == "不" and readings[i] == "ㄅㄨ4" and tone == "4":
                out[i] = "ㄅㄨ2"
            elif c == "一" and readings[i] == "ㄧ1" and tone in "1234":
                if (i and text[i - 1] in NUMERALS + "第唯之統期週拜初") or nxt in NUMERALS + "月號":
                    continue
                out[i] = "ㄧ2" if tone == "4" else "ㄧ4"
        return out

    # ---- English -----------------------------------------------------------------------------------
    def _oov(self, word):
        ids = [self.letters[c] for c in word if c in self.letters] if self.oov is not None else []
        if not ids:
            return " ".join(LETTER_ARP[c] for c in word.upper() if c in LETTER_ARP)
        logits = self.oov.run(None, {"ids": self.np.array([ids], self.np.int64)})[0][0]
        out, prev = [], 0
        for k in logits.argmax(-1):
            if k and k != prev:
                out.append(self.oov_phones[k])
            prev = k
        return " ".join(out)

    def english(self, word, article_a=False):
        """ARPABET string for one word."""
        low = word.lower()
        if low in self.user_en:
            return self.user_en[low]
        if len(word) == 1 and word.isupper() and not (word == "A" and article_a):
            return LETTER_ARP[word]
        if word.isupper() and 2 <= len(word) <= 6:
            return " ".join(LETTER_ARP[c] for c in word)
        if len(word) > 2 and word.endswith("s") and word[:-1].isupper():       # APIs, PDFs
            return " ".join(LETTER_ARP[c] for c in word[:-1]) + " Z"
        if low in self.cmu:
            return self.cmu[low]
        return self._oov(low)

    # ---- whole text --------------------------------------------------------------------------------
    def _parse(self, text):
        """Strip inline overrides. -> clean text, {pos: reading}, {start: (end, arpabet)}, {pos: [(lang, sound)]}"""
        clean, forced, en, insert, last = "", {}, {}, {}, 0
        for m in _OVERRIDE.finditer(text):
            clean += text[last:m.start()].translate(self.s2tw)
            last = m.end()
            body = m.group(1).strip()
            if is_bopomofo(body):
                syl = [from_marked(x) for x in body.split()]
                start = len(clean) - len(syl)
                if start >= 0 and all(is_zh(c) for c in clean[start:]) and not any(p in forced for p in range(start, len(clean))):
                    forced.update(zip(range(start, len(clean)), syl))
                else:
                    insert.setdefault(len(clean), []).extend(("zh", s) for s in syl)
            elif _is_arpabet(body):
                word = re.search(r"[A-Za-z][A-Za-z']*$", clean)
                if word:
                    en[word.start()] = (len(clean), body)
                else:
                    insert.setdefault(len(clean), []).append(("en", body))
            else:
                log.warning("inline override not understood, reading it as text: %r", m.group(0))
                clean += " " + body + " "
        clean += text[last:].translate(self.s2tw)
        return clean, forced, en, insert

    def __call__(self, text, norm=True):
        clean, forced, en_forced, insert = self._parse(normalize(text) if norm else text)
        keep = set(forced) | set(self._lock(clean, self.user_words))
        readings = self._sandhi(clean, self.readings(clean, forced), keep)
        phones, tones, langs, dialects, unknown = [], [], [], [], []

        def add(p, tone, lang):
            phones.append(p)
            tones.append(tone)
            langs.append(LANG[lang])
            dialects.append(DIALECT["en" if lang == "en" else "zh-TW"])

        def zh(syllable):
            tone = int(syllable[-1])
            units = [c for c in syllable[:-1] if c in ZHUYIN]
            if len(units) == 1 and units[0] in "ㄓㄔㄕㄖㄗㄘㄙ":
                units.append("ㄭ")
            for u in units:
                add(u, tone, "zh")

        def arpabet(s):
            for p in s.split():
                stress = int(p[-1]) if p[-1].isdigit() else 0
                add(p.rstrip("012"), stress, "en")

        def inserted(pos):
            for lang, sound in insert.get(pos, ()):
                zh(sound) if lang == "zh" else arpabet(sound)

        for m in _TOKEN.finditer(clean):
            i, tok = m.start(), m.group(0)
            inserted(i)
            if tok.isascii() and tok[0].isalpha():
                article = bool(re.match(r" [a-z]", clean[m.end():m.end() + 2]))
                arpabet(en_forced[i][1] if i in en_forced else self.english(tok, article))
            elif readings[i]:
                zh(readings[i])
            elif tok in PUNCT:
                add(tok, 0, "punct")
            elif tok.isspace():
                if phones and phones[-1] != "SP":
                    add("SP", 0, "punct")
            elif tok not in "\"()-":
                log.warning("unknown character %r (U+%04X) in %r", tok, ord(tok), clean)
                unknown.append(tok)
                add("UNK", 0, "punct")
        inserted(len(clean))
        return {"text": clean, "phones": phones, "phone_ids": [SYM2ID[p] for p in phones], "tone_ids": tones,
                "lang_ids": langs, "dialect_ids": dialects, "unknown": unknown}


def chunks(text, first=8.0, later=24.0):
    """Streaming clause chunks, same rule as Phase 0's runner (Han = 1 unit, English word = 1.5)."""
    out, start, w, inword, depth = [], 0, 0.0, False, 0
    for i, c in enumerate(text):
        depth += (c == "[") - (c == "]")
        if depth or c == "]":
            continue
        alpha = c.isascii() and c.isalpha()
        w += is_zh(c) + (1.5 if alpha and not inword else 0)
        inword = alpha
        nxt = text[i + 1:i + 2]
        punct = c in "。，！？；、" or (c in ".,?!;" and (not nxt or nxt == " " or is_zh(nxt)))
        strong = c in "。？！.?!"
        want = later if out else first
        hard = w >= want * 1.6 and not inword and (is_zh(c) or c == " ") and nxt != "["
        if (punct and (w >= want or (strong and w >= 4))) or hard:
            out.append((start, i + 1, w))
            start, w, inword = i + 1, 0.0, False
    pieces = [text[a:b] for a, b, _ in out]
    if start < len(text):
        if w < 1 and pieces:
            pieces[-1] += text[start:]
        else:
            pieces.append(text[start:])
    return pieces
