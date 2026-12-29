"""Dependency-free text normalizer for zh-TW + English entities (Apache-2.0).

Entity behaviour follows the project's PrimeTTS v2 text_norm.py, without inflect/cn2an.
Inline overrides "[...]" are never touched.
"""
import re
import unicodedata

_ZH = "零一二三四五六七八九"
_EN = "zero one two three four five six seven eight nine".split()
_ONES = _EN + ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_MONTHS = ("January February March April May June July August September October November December").split()
_ADDR = "號樓段巷弄室坪"
_PUNCT_MAP = str.maketrans({"。": ".", "、": ",", "；": ",", "：": ",", "「": " ", "」": " ", "『": " ", "』": " ",
                            "（": ",", "）": ",", "《": " ", "》": " ", "〈": " ", "〉": " ", "【": ",", "】": ",",
                            "“": " ", "”": " ", "‘": "'", "’": "'", "—": "-", "–": "-", "～": "到"})


def is_zh(c):
    return "\u3400" <= c <= "\u9fff"


def zh_int(n):
    """cardinal, Taiwan style: 12580 -> 一萬兩千五百八十"""
    n = int(n)
    if n == 0:
        return "零"
    if n >= 10 ** 16:
        return "".join(_ZH[int(c)] for c in str(n))

    def four(x):
        out, zero = "", False
        for p, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            d = x // p % 10
            if d:
                out += ("零" if zero else "") + ("兩" if d == 2 and p == 1000 else _ZH[d]) + u
                zero = False
            elif out:
                zero = True
        return out

    out, gap = "", False
    for i, u in ((3, "兆"), (2, "億"), (1, "萬"), (0, "")):
        x = n // 10000 ** i % 10000
        if not x:
            gap = bool(out)
            continue
        if out and (gap or x < 1000):
            out += "零"
        out += ("兩" if x == 2 and i else four(x)) + u
        gap = False
    return out[1:] if out.startswith("一十") else out


def en_int(n):
    n = int(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + en_int(n % 100) if n % 100 else "")
    for v, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= v:
            return en_int(n // v) + " " + name + (" " + en_int(n % v) if n % v else "")


def en_ordinal(n):
    words = en_int(n).split()
    irregular = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                 "nine": "ninth", "twelve": "twelfth"}
    last = words[-1]
    words[-1] = irregular.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return " ".join(words)


def en_year(y):
    y = int(y)
    if 2000 <= y <= 2009:
        return "two thousand" + ("" if y == 2000 else " " + en_int(y % 100))
    if 1100 <= y <= 2099:
        low = y % 100
        return en_int(y // 100) + " " + ("hundred" if not low else "oh " + en_int(low) if low < 10 else en_int(low))
    return en_int(y)


def digits(d, en):
    return " ".join(_EN[int(c)] for c in d) if en else "".join(_ZH[int(c)] for c in d)


def _en_ctx(text, s, e):
    """English reading? decided by the nearest letter/Han character, left first."""
    left = next((c for c in reversed(text[:s]) if is_zh(c) or (c.isascii() and c.isalpha())), None)
    right = next((c for c in text[e:] if is_zh(c) or (c.isascii() and c.isalpha())), None)
    for c in (left, right):
        if c is not None:
            return not is_zh(c)
    return False


def _clause_en(text, s, e):
    """Like _en_ctx but looks only inside the sentence, so a Han sentence with a Latin unit stays zh."""
    a = max(text.rfind(c, 0, s) for c in "。！？!?\n") + 1
    b = next((i for i in range(e, len(text)) if text[i] in "。！？!?\n"), len(text))
    return not any(is_zh(c) for c in text[a:b])


def _sub(pattern, fn, text, flags=0):
    return re.sub(pattern, lambda m: fn(m, text), text, flags=flags)


def _email(m, t):
    s = m.group(0).replace("@", " at ").replace(".", " dot ").replace("_", " underscore ").replace("-", " dash ")
    s = re.sub(r"\d", lambda d: " " + _EN[int(d.group(0))] + " ", s)
    return " " + " ".join(s.split()) + " "


def _time(m, t):
    h, mm, ap = int(m.group(1)), m.group(2), (m.group(3) or "").lower().replace(".", "")
    mi = int(mm)
    if h > 24 or mi > 59:
        return m.group(0)
    if _clause_en(t, m.start(), m.end()):
        out = en_int(h) + ("" if mi == 0 else " oh " + en_int(mi) if mi < 10 else " " + en_int(mi))
        if ap:
            out += " a m" if ap == "am" else " p m"
        elif mi == 0:
            out += " o'clock"
        return " " + out + " "
    pre = {"am": "上午", "pm": "下午"}.get(ap, "")
    hour = "兩" if h == 2 else zh_int(h)
    tail = "" if mi == 0 else "半" if mi == 30 else ("零" if mi < 10 else "") + zh_int(mi) + "分"
    return f" {pre}{hour}點{tail} "


def _date_iso(m, t):
    y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return m.group(0)
    if _clause_en(t, m.start(), m.end()):
        return f" {_MONTHS[mo - 1]} {en_ordinal(d)} {en_year(y)} "
    return f" {digits(y, False)}年{zh_int(mo)}月{zh_int(d)}日 "


def _date_zh(m, t):
    era, y, mo, d, unit = m.groups()
    out = (era or "") + (zh_int(y) if era or len(y) < 4 else digits(y, False)) + "年"
    if mo:
        out += zh_int(mo) + "月"
    if d:
        out += zh_int(d) + unit
    return out


def _month_day(m, t):
    mon, d, y = m.groups()
    return f"{mon} {en_ordinal(d)}" + (" " + en_year(y) if y else "")


def _temperature(m, t):
    neg, n, frac = m.group(1) in ("-", "－", "零下"), m.group(2), m.group(3)
    if _clause_en(t, m.start(), m.end()):
        num = en_int(n) + (" point " + digits(frac, True) if frac else "")
        return f" {'minus ' if neg else ''}{num} degrees {'Fahrenheit' if m.group(4) in ('°F', '℉') else 'Celsius'} "
    num = zh_int(n) + ("點" + digits(frac, False) if frac else "")
    scale = "華氏" if m.group(4) in ("°F", "℉") else "攝氏"
    return f" {scale}{'零下' if neg else ''}{num}度 "


def _number_words(n, frac, en):
    n = n.replace(",", "")
    if en:
        return en_int(n) + (" point " + digits(frac, True) if frac else "")
    return zh_int(n) + ("點" + digits(frac, False) if frac else "")


def _percent(m, t):
    en = _en_ctx(t, m.start(), m.end())
    words = _number_words(m.group(1), m.group(2), en)
    return f" {words} percent " if en else f" 百分之{words} "


def _money(m, t):
    cur, n, frac = m.group(1).upper(), m.group(2).replace(",", ""), m.group(3)
    en = _clause_en(t, m.start(), m.end())
    if en:
        unit = {"NT$": "New Taiwan dollar", "NTD": "New Taiwan dollar"}.get(cur, "dollar")
        out = f"{en_int(n)} {unit}{'' if n == '1' else 's'}"
        if frac:
            cents = int(frac.ljust(2, "0")[:2])
            out += f" and {en_int(cents)} cent{'' if cents == 1 else 's'}"
    else:
        unit = {"NT$": "新台幣", "NTD": "新台幣", "US$": "美金", "USD": "美金"}.get(cur, "")
        out = unit + _number_words(n, frac, False) + ("元" if t[m.end():m.end() + 1] not in ("元", "塊") else "")
    return " " + out + " "


def _phone(m, t):
    s = m.group(0)
    if sum(c.isdigit() for c in s) < 7:
        return s
    en = _clause_en(t, m.start(), m.end())
    groups = [g for g in re.split(r"\D+", s) if g]
    return " " + (", " if en else ",").join(digits(g, en) for g in groups) + " "


def _serial(m, t):
    s = m.group(0)
    return " " + " ".join(_EN[int(c)] if c.isdigit() else c.upper() for c in s if c.isalnum()) + " "


def _plain(m, t):
    raw, frac = m.group(1), m.group(2)
    n = raw.replace(",", "")
    en = _en_ctx(t, m.start(), m.end())
    after = t[m.end():].lstrip()[:1]
    if len(n) > 1 and n[0] == "0" or (len(n) >= 5 and "," not in raw and not frac
                                        and after not in tuple("元塊人個次萬億件位名")):
        return " " + digits(n, en) + (" point " + digits(frac, True) if frac and en else "") + " "
    if en:
        return " " + _number_words(n, frac, True) + " "
    if len(n) == 4 and after == "年":
        return digits(n, False)
    if n == "2" and not frac and after in tuple("個位次天點張台本件元塊百千萬億條支杯份"):
        return "兩"
    return _number_words(n, frac, False)


def normalize_segment(text):
    """Normalize a span that contains no inline override."""
    text = unicodedata.normalize("NFKC", text.replace("℃", "°C").replace("℉", "°F"))
    text = _sub(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}", _email, text)
    text = _sub(r"(?<![\d.])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d|\.\d)", _date_iso, text)
    text = _sub(r"(?<![\d.:])(\d{1,2}):(\d{2})(?::\d{2})?(?:\s*([AaPp]\.[Mm]\.|[AaPp][Mm]\b))?(?![\d:])", _time, text)
    text = _sub(r"(民國)?\s*(?<!\d)(\d{2,4})\s*年(?!代)(?:\s*(\d{1,2})\s*月)?(?:\s*(\d{1,2})\s*([日號]))?", _date_zh, text)
    text = _sub(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s*(\d{4})\b)?", _month_day, text)
    text = _sub(r"(?:攝氏)?\s*(-|零下)?(?<![\d.])(\d+)(?:\.(\d+))?\s*(°\s*[CF]|°|度C)", _temperature, text)
    text = _sub(r"(?<![\d.])(\d[\d,]*)(?:\.(\d+))?\s*%", _percent, text)
    text = _sub(r"(NT\$|US\$|NTD|USD|\$)\s*(\d[\d,]*)(?:\.(\d+))?", _money, text)
    text = _sub(r"(?<![\dA-Za-z])\+?\(?\d{2,4}\)?(?:[-\s]\d{2,4}){1,4}(?![\dA-Za-z])", _phone, text)
    text = _sub(r"(分機|內線|ext\.|ext\b|extension)\s*#?\s*(\d{2,6})",
                lambda m, t: m.group(1) + " " + digits(m.group(2), _clause_en(t, m.start(), m.end())) + " ", text, re.I)
    text = _sub(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9\-]*[A-Z])(?=[A-Za-z0-9\-]*\d)[A-Z0-9]{2,}(?:-[A-Z0-9]+)*(?![A-Za-z0-9])",
                _serial, text)
    text = _sub(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?", _plain, text)
    text = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", text)
    text = text.replace("&", " and ").replace("+", " plus ").replace("=", " equals ")
    return text.translate(_PUNCT_MAP)


OVERRIDE_RE = re.compile(r"\[([^\[\]]*)\]")


def normalize(text):
    held = []

    def hold(m):
        held.append(m.group(0))
        return chr(0xE000 + len(held) - 1)

    s = normalize_segment(OVERRIDE_RE.sub(hold, text))
    s = re.sub(r"[\ue000-\uf8ff]", lambda m: held[ord(m.group(0)) - 0xE000], s)
    s = re.sub(r"[ \t\r\n]+", " ", s)
    # spaces carry no prosody next to Han text or before punctuation ("... [x]" keeps its space)
    s = re.sub(r"(?<=[\u3400-\u9fff,.?!]) (?=[\u3400-\u9fff,.?!])|(?<=[\u3400-\u9fff]) (?![A-Za-z\[])|"
               r"(?<![A-Za-z\]]) (?=[\u3400-\u9fff])| (?=[,.?!])", "", s)
    return s.strip()
