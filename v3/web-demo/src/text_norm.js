// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Dependency-free text normalizer for zh-TW + English entities.
 * Exact JS port of v3/g2p/text_norm.py.
 */

const _ZH = "零一二三四五六七八九";
const _EN = "zero one two three four five six seven eight nine".split(" ");
const _ONES = _EN.concat("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" "));
const _TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split(" ");
const _MONTHS = "January February March April May June July August September October November December".split(" ");

const _PUNCT_MAP = {
  "。": ".", "、": ",", "；": ",", "：": ",", "「": " ", "」": " ", "『": " ", "』": " ",
  "（": ",", "）": ",", "《": " ", "》": " ", "〈": " ", "〉": " ", "【": ",", "】": ",",
  "\u201c": " ", "\u201d": " ", "\u2018": "'", "\u2019": "'", "—": "-", "–": "-", "～": "到",
};

export function isZh(c) {
  if (!c) return false;
  const cp = c.charCodeAt(0);
  return cp >= 0x3400 && cp <= 0x9fff;
}

function isAsciiAlpha(c) {
  if (!c) return false;
  const cp = c.charCodeAt(0);
  return (cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122);
}

export function zhInt(nIn) {
  let n = BigInt(nIn);
  if (n === 0n) return "零";
  if (n >= 10000000000000000n) {
    return n.toString().split("").map((c) => _ZH[Number(c)]).join("");
  }
  const four = (x) => {
    let out = "";
    let zero = false;
    for (const [p, u] of [[1000, "千"], [100, "百"], [10, "十"], [1, ""]]) {
      const d = Math.floor(x / p) % 10;
      if (d) {
        out += (zero ? "零" : "") + (d === 2 && p === 1000 ? "兩" : _ZH[d]) + u;
        zero = false;
      } else if (out) {
        zero = true;
      }
    }
    return out;
  };
  let out = "";
  let gap = false;
  const powers = [[3n, "兆"], [2n, "億"], [1n, "萬"], [0n, ""]];
  for (const [i, u] of powers) {
    const div = 10000n ** i;
    const x = Number((n / div) % 10000n);
    if (!x) {
      gap = Boolean(out);
      continue;
    }
    if (out && (gap || x < 1000)) out += "零";
    out += (x === 2 && i > 0n ? "兩" : four(x)) + u;
    gap = false;
  }
  return out.startsWith("一十") ? out.slice(1) : out;
}

export function enInt(nIn) {
  const n = Number(nIn);
  if (n < 20) return _ONES[n];
  if (n < 100) return _TENS[Math.floor(n / 10)] + (n % 10 ? " " + _ONES[n % 10] : "");
  if (n < 1000) return _ONES[Math.floor(n / 100)] + " hundred" + (n % 100 ? " " + enInt(n % 100) : "");
  for (const [v, name] of [[1e12, "trillion"], [1e9, "billion"], [1e6, "million"], [1000, "thousand"]]) {
    if (n >= v) {
      const hi = Math.floor(n / v);
      const lo = n % v;
      return enInt(hi) + " " + name + (lo ? " " + enInt(lo) : "");
    }
  }
  return String(n);
}

export function enOrdinal(n) {
  const words = enInt(n).split(" ");
  const irregular = {
    one: "first", two: "second", three: "third", five: "fifth",
    eight: "eighth", nine: "ninth", twelve: "twelfth",
  };
  const last = words[words.length - 1];
  words[words.length - 1] = irregular[last] || (last.endsWith("y") ? last.slice(0, -1) + "ieth" : last + "th");
  return words.join(" ");
}

export function enYear(yIn) {
  const y = Number(yIn);
  if (y >= 2000 && y <= 2009) {
    return "two thousand" + (y === 2000 ? "" : " " + enInt(y % 100));
  }
  if (y >= 1100 && y <= 2099) {
    const low = y % 100;
    return enInt(Math.floor(y / 100)) + " " + (low === 0 ? "hundred" : low < 10 ? "oh " + enInt(low) : enInt(low));
  }
  return enInt(y);
}

export function digits(d, en) {
  return en
    ? d.split("").map((c) => _EN[Number(c)]).join(" ")
    : d.split("").map((c) => _ZH[Number(c)]).join("");
}

function _enCtx(text, s, e) {
  let left = null;
  for (let i = s - 1; i >= 0; i--) {
    const c = text[i];
    if (isZh(c) || isAsciiAlpha(c)) { left = c; break; }
  }
  if (left !== null) return !isZh(left);
  for (let i = e; i < text.length; i++) {
    const c = text[i];
    if (isZh(c) || isAsciiAlpha(c)) return !isZh(c);
  }
  return false;
}

function _clauseEn(text, s, e) {
  let a = 0;
  for (const ch of "。！？!?\n") {
    const idx = text.lastIndexOf(ch, s - 1);
    if (idx + 1 > a) a = idx + 1;
  }
  let b = text.length;
  for (let i = e; i < text.length; i++) {
    if ("。！？!?\n".includes(text[i])) { b = i; break; }
  }
  for (let i = a; i < b; i++) {
    if (isZh(text[i])) return false;
  }
  return true;
}

function _numberWords(n, frac, en) {
  const clean = n.replace(/,/g, "");
  if (en) {
    return enInt(clean) + (frac ? " point " + digits(frac, true) : "");
  }
  return zhInt(clean) + (frac ? "點" + digits(frac, false) : "");
}

function translatePunct(text) {
  let out = "";
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    out += _PUNCT_MAP[c] !== undefined ? _PUNCT_MAP[c] : c;
  }
  return out;
}

export function normalizeSegment(text) {
  text = text.replace(/℃/g, "°C").replace(/℉/g, "°F").normalize("NFKC");

  // Email
  text = text.replace(/[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}/g, (m) => {
    let s = m.replace(/@/g, " at ").replace(/\./g, " dot ").replace(/_/g, " underscore ").replace(/-/g, " dash ");
    s = s.replace(/\d/g, (d) => " " + _EN[Number(d)] + " ");
    return " " + s.trim().split(/\s+/).join(" ") + " ";
  });

  // ISO date
  text = text.replace(/(?<![\d.])(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d|\.\d)/g, (m, y, moStr, dStr, off, t) => {
    const mo = Number(moStr), d = Number(dStr);
    if (!(mo >= 1 && mo <= 12 && d >= 1 && d <= 31)) return m;
    if (_clauseEn(t, off, off + m.length)) {
      return ` ${_MONTHS[mo - 1]} ${enOrdinal(d)} ${enYear(y)} `;
    }
    return ` ${digits(y, false)}年${zhInt(mo)}月${zhInt(d)}日 `;
  });

  // Time
  text = text.replace(/(?<![\d.:])(\d{1,2}):(\d{2})(?::\d{2})?(?:\s*([AaPp]\.[Mm]\.|[AaPp][Mm]\b))?(?![\d:])/g, (m, hStr, mm, apRaw, off, t) => {
    const h = Number(hStr), mi = Number(mm);
    const ap = (apRaw || "").toLowerCase().replace(/\./g, "");
    if (h > 24 || mi > 59) return m;
    if (_clauseEn(t, off, off + m.length)) {
      let out = enInt(h) + (mi === 0 ? "" : mi < 10 ? " oh " + enInt(mi) : " " + enInt(mi));
      if (ap) out += ap === "am" ? " a m" : " p m";
      else if (mi === 0) out += " o'clock";
      return " " + out + " ";
    }
    const pre = ap === "am" ? "上午" : ap === "pm" ? "下午" : "";
    const hour = h === 2 ? "兩" : zhInt(h);
    const tail = mi === 0 ? "" : mi === 30 ? "半" : (mi < 10 ? "零" : "") + zhInt(mi) + "分";
    return ` ${pre}${hour}點${tail} `;
  });

  // zh date
  text = text.replace(/(民國)?\s*(?<!\d)(\d{2,4})\s*年(?!代)(?:\s*(\d{1,2})\s*月)?(?:\s*(\d{1,2})\s*([日號]))?/g, (m, era, y, mo, d, unit) => {
    let out = (era || "") + (era || y.length < 4 ? zhInt(y) : digits(y, false)) + "年";
    if (mo) out += zhInt(mo) + "月";
    if (d) out += zhInt(d) + unit;
    return out;
  });

  // English Month Day (, Year)
  const monthRe = new RegExp(`\\b(${_MONTHS.join("|")})\\s+(\\d{1,2})(?:st|nd|rd|th)?\\b(?:,?\\s*(\\d{4})\\b)?`, "g");
  text = text.replace(monthRe, (m, mon, d, y) => {
    return `${mon} ${enOrdinal(d)}` + (y ? " " + enYear(y) : "");
  });

  // Temperature
  text = text.replace(/(?:攝氏)?\s*(-|零下)?(?<![\d.])(\d+)(?:\.(\d+))?\s*(°\s*[CF]|°|度C)/g, (m, negStr, n, frac, unit, off, t) => {
    const neg = negStr === "-" || negStr === "－" || negStr === "零下";
    const isF = unit === "°F" || unit === "℉";
    if (_clauseEn(t, off, off + m.length)) {
      const num = enInt(n) + (frac ? " point " + digits(frac, true) : "");
      return ` ${neg ? "minus " : ""}${num} degrees ${isF ? "Fahrenheit" : "Celsius"} `;
    }
    const num = zhInt(n) + (frac ? "點" + digits(frac, false) : "");
    const scale = isF ? "華氏" : "攝氏";
    return ` ${scale}${neg ? "零下" : ""}${num}度 `;
  });

  // Percent
  text = text.replace(/(?<![\d.])(\d[\d,]*)(?:\.(\d+))?\s*%/g, (m, n, frac, off, t) => {
    const en = _enCtx(t, off, off + m.length);
    const words = _numberWords(n, frac, en);
    return en ? ` ${words} percent ` : ` 百分之${words} `;
  });

  // Money
  text = text.replace(/(NT\$|US\$|NTD|USD|\$)\s*(\d[\d,]*)(?:\.(\d+))?/g, (m, curRaw, nRaw, frac, off, t) => {
    const cur = curRaw.toUpperCase();
    const n = nRaw.replace(/,/g, "");
    const en = _clauseEn(t, off, off + m.length);
    let out;
    if (en) {
      const unit = (cur === "NT$" || cur === "NTD") ? "New Taiwan dollar" : "dollar";
      out = `${enInt(n)} ${unit}${n === "1" ? "" : "s"}`;
      if (frac) {
        const cents = Number((frac + "00").slice(0, 2));
        out += ` and ${enInt(cents)} cent${cents === 1 ? "" : "s"}`;
      }
    } else {
      const unit = (cur === "NT$" || cur === "NTD") ? "新台幣" : (cur === "US$" || cur === "USD") ? "美金" : "";
      const nextChar = t.slice(off + m.length, off + m.length + 1);
      out = unit + _numberWords(n, frac, false) + (nextChar === "元" || nextChar === "塊" ? "" : "元");
    }
    return " " + out + " ";
  });

  // Phone numbers
  text = text.replace(/(?<![\dA-Za-z])\+?\(?\d{2,4}\)?(?:[-\s]\d{2,4}){1,4}(?![\dA-Za-z])/g, (m, off, t) => {
    const digitCount = (m.match(/\d/g) || []).length;
    if (digitCount < 7) return m;
    const en = _clauseEn(t, off, off + m.length);
    const groups = m.split(/\D+/).filter(Boolean);
    return " " + groups.map((g) => digits(g, en)).join(en ? ", " : ",") + " ";
  });

  // Extensions
  text = text.replace(/(分機|內線|ext\.|ext\b|extension)\s*#?\s*(\d{2,6})/gi, (m, label, num, off, t) => {
    return label + " " + digits(num, _clauseEn(t, off, off + m.length)) + " ";
  });

  // Serials (e.g. A123, GPT-4o -> only uppercase + digit)
  text = text.replace(/(?<![A-Za-z0-9])(?=[A-Za-z0-9\-]*[A-Z])(?=[A-Za-z0-9\-]*\d)[A-Z0-9]{2,}(?:-[A-Z0-9]+)*(?![A-Za-z0-9])/g, (m) => {
    const parts = [];
    for (const c of m) {
      if (c >= "0" && c <= "9") parts.push(_EN[Number(c)]);
      else if ((c >= "A" && c <= "Z") || (c >= "a" && c <= "z")) parts.push(c.toUpperCase());
    }
    return " " + parts.join(" ") + " ";
  });

  // Plain numbers
  text = text.replace(/(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?/g, (m, raw, frac, off, t) => {
    const n = raw.replace(/,/g, "");
    const en = _enCtx(t, off, off + m.length);
    const after = t.slice(off + m.length).trimStart().slice(0, 1);
    if ((n.length > 1 && n[0] === "0") || (n.length >= 5 && !raw.includes(",") && !frac && !"元塊人個次萬億件位名".includes(after))) {
      return " " + digits(n, en) + (frac && en ? " point " + digits(frac, true) : "") + " ";
    }
    if (en) return " " + _numberWords(n, frac, true) + " ";
    if (n.length === 4 && after === "年") return digits(n, false);
    if (n === "2" && !frac && "個位次天點張台本件元塊百千萬億條支杯份".includes(after)) return "兩";
    return _numberWords(n, frac, false);
  });

  text = text.replace(/(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])/g, " ");
  text = text.replace(/&/g, " and ").replace(/\+/g, " plus ").replace(/=/g, " equals ");
  return translatePunct(text);
}

const OVERRIDE_RE = /\[([^\[\]]*)\]/g;

export function normalize(text) {
  const held = [];
  const masked = text.replace(OVERRIDE_RE, (m) => {
    held.push(m);
    return String.fromCharCode(0xe000 + held.length - 1);
  });
  let s = normalizeSegment(masked);
  s = s.replace(/[\ue000-\uf8ff]/g, (m) => held[m.charCodeAt(0) - 0xe000]);
  s = s.replace(/[ \t\r\n]+/g, " ");
  s = s.replace(
    /(?<=[\u3400-\u9fff,.?!]) (?=[\u3400-\u9fff,.?!])|(?<=[\u3400-\u9fff]) (?![A-Za-z\[])|(?<![A-Za-z\]]) (?=[\u3400-\u9fff])| (?=[,.?!])/g,
    ""
  );
  return s.trim();
}
