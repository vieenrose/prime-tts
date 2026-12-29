"""Pinyin <-> bopomofo helpers. Internal reading form: bopomofo + tone digit, e.g. 'ㄌㄜ4' (5 = neutral)."""
import unicodedata

MARKS = {"ˊ": "2", "ˇ": "3", "ˋ": "4", "˙": "5"}
_TONE_DIACRITIC = {"\u0304": "1", "\u0301": "2", "\u030c": "3", "\u0300": "4"}
_INITIALS = {"b": "ㄅ", "p": "ㄆ", "m": "ㄇ", "f": "ㄈ", "d": "ㄉ", "t": "ㄊ", "n": "ㄋ", "l": "ㄌ", "g": "ㄍ",
             "k": "ㄎ", "h": "ㄏ", "j": "ㄐ", "q": "ㄑ", "x": "ㄒ", "zh": "ㄓ", "ch": "ㄔ", "sh": "ㄕ", "r": "ㄖ",
             "z": "ㄗ", "c": "ㄘ", "s": "ㄙ"}
_FINALS = {"a": "ㄚ", "o": "ㄛ", "e": "ㄜ", "ê": "ㄝ", "ai": "ㄞ", "ei": "ㄟ", "ao": "ㄠ", "ou": "ㄡ", "an": "ㄢ",
           "en": "ㄣ", "ang": "ㄤ", "eng": "ㄥ", "er": "ㄦ", "i": "ㄧ", "ia": "ㄧㄚ", "io": "ㄧㄛ", "ie": "ㄧㄝ",
           "iai": "ㄧㄞ", "iao": "ㄧㄠ", "iu": "ㄧㄡ", "ian": "ㄧㄢ", "in": "ㄧㄣ", "iang": "ㄧㄤ", "ing": "ㄧㄥ",
           "iong": "ㄩㄥ", "u": "ㄨ", "ua": "ㄨㄚ", "uo": "ㄨㄛ", "uai": "ㄨㄞ", "ui": "ㄨㄟ", "uan": "ㄨㄢ",
           "un": "ㄨㄣ", "uang": "ㄨㄤ", "ong": "ㄨㄥ", "ueng": "ㄨㄥ", "ü": "ㄩ", "üe": "ㄩㄝ", "üan": "ㄩㄢ",
           "ün": "ㄩㄣ"}
_WHOLE = {"yi": "i", "ya": "ia", "yo": "io", "ye": "ie", "yai": "iai", "yao": "iao", "you": "iu", "yan": "ian",
          "yin": "in", "yang": "iang", "ying": "ing", "yong": "iong", "yu": "ü", "yue": "üe", "yuan": "üan",
          "yun": "ün", "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "ui", "wan": "uan", "wen": "un",
          "wang": "uang", "weng": "ueng"}


def from_pinyin(p):
    """'lè' -> 'ㄌㄜ4'. Returns None for syllables bopomofo has no spelling for."""
    tone, base = "5", ""
    for c in unicodedata.normalize("NFD", p.lower()):
        if c in _TONE_DIACRITIC:
            tone = _TONE_DIACRITIC[c]
        else:
            base += c
    base = unicodedata.normalize("NFC", base)
    if base in _WHOLE:
        return _FINALS[_WHOLE[base]] + tone
    ini = base[:2] if base[:2] in _INITIALS else base[:1] if base[:1] in _INITIALS else ""
    fin = base[len(ini):]
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "ü" + fin[1:]
    if ini in ("zh", "ch", "sh", "r", "z", "c", "s") and fin == "i":
        fin = ""
    if fin and fin not in _FINALS:
        return None
    return _INITIALS.get(ini, "") + _FINALS.get(fin, "") + tone


def from_marked(b):
    """'ㄌㄜˋ' -> 'ㄌㄜ4'; tone 1 is unmarked. A trailing digit is accepted as is."""
    b = b.strip()
    if b and b[-1] in "12345":
        return b
    tone = "1"
    for m, t in MARKS.items():
        if m in b:
            tone, b = t, b.replace(m, "")
    return b + tone


def is_bopomofo(s):
    return bool(s) and all("\u3105" <= c <= "\u3129" or c in "ㄭˊˇˋ˙12345 " for c in s) and any(
        "\u3105" <= c <= "\u3129" for c in s)
