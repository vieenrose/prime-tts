// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * prime-g2p-tw JavaScript frontend (POSL v1.0).
 * Exact port of v3/g2p/{symbols.py, bopomofo.py, frontend.py}.
 */
import { isZh, normalize } from "./text_norm.js";

// ---- symbols.py ----
export const ZHUYIN = [];
for (let c = 0x3105; c <= 0x3129; c++) ZHUYIN.push(String.fromCharCode(c));
const ZHUYIN_SET = new Set(ZHUYIN);

export const ARPABET = (
  "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH " +
  "UH UW V W Y Z ZH"
).split(" ");
const ARPABET_SET = new Set(ARPABET);

export const PUNCT = [",", ".", "?", "!", "…", "-", "'"];
const PUNCT_SET = new Set(PUNCT);

export const SPECIAL = ["_blank", "_pad", "UNK", "SP"];
export const SYLLABIC = ["ㄭ"];
export const SYMBOLS = [...SPECIAL, ...ZHUYIN, ...ARPABET, ...PUNCT, ...SYLLABIC];
export const SYM2ID = Object.fromEntries(SYMBOLS.map((s, i) => [s, i]));
export const LANG = { zh: 0, en: 1, punct: 2 };

// ---- bopomofo.py ----
const MARKS = { "ˊ": "2", "ˇ": "3", "ˋ": "4", "˙": "5" };

export function fromMarked(b) {
  b = b.trim();
  if (b && "12345".includes(b[b.length - 1])) return b;
  let tone = "1";
  for (const [m, t] of Object.entries(MARKS)) {
    if (b.includes(m)) {
      tone = t;
      b = b.split(m).join("");
    }
  }
  return b + tone;
}

export function isBopomofo(s) {
  if (!s) return false;
  let hasZhuyin = false;
  for (const c of s) {
    const cp = c.charCodeAt(0);
    if (cp >= 0x3105 && cp <= 0x3129) {
      hasZhuyin = true;
    } else if (!"ㄭˊˇˋ˙12345 ".includes(c)) {
      return false;
    }
  }
  return hasZhuyin;
}

// ---- frontend.py ----
const SOFT_WORDS = new Set(["人為", "為人", "分為"]);
const NUMERALS = "零一二三四五六七八九十百千萬億兩0123456789";
const LETTER_ARP = {};
const _LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const _LETTER_VALS = [
  "EY1", "B IY1", "S IY1", "D IY1", "IY1", "EH1 F", "JH IY1", "EY1 CH", "AY1", "JH EY1", "K EY1", "EH1 L",
  "EH1 M", "EH1 N", "OW1", "P IY1", "K Y UW1", "AA1 R", "EH1 S", "T IY1", "Y UW1", "V IY1",
  "D AH1 B AH0 L Y UW0", "EH1 K S", "W AY1", "Z IY1",
];
for (let i = 0; i < _LETTERS.length; i++) LETTER_ARP[_LETTERS[i]] = _LETTER_VALS[i];

const _TOKEN = /[A-Za-z]+(?:'[A-Za-z]+)*|./gs;
const _OVERRIDE = /\[([^\[\]]*)\]/g;

function parseTsv(text) {
  const rows = [];
  for (const line of text.split("\n")) {
    const s = line.replace(/\r$/, "");
    if (s.trim() && !s.startsWith("#")) {
      rows.push(s.split("\t"));
    }
  }
  return rows;
}

function isAscii(s) {
  for (let i = 0; i < s.length; i++) {
    if (s.charCodeAt(i) > 127) return false;
  }
  return true;
}

function isAsciiAlpha(c) {
  const cp = c.charCodeAt(0);
  return (cp >= 65 && cp <= 90) || (cp >= 97 && cp <= 122);
}

function isUpperAscii(s) {
  let hasAlpha = false;
  for (let i = 0; i < s.length; i++) {
    const cp = s.charCodeAt(i);
    if (cp >= 97 && cp <= 122) return false;
    if (cp >= 65 && cp <= 90) hasAlpha = true;
  }
  return hasAlpha;
}

function isArpabet(s) {
  const parts = s.trim().split(/\s+/).filter(Boolean);
  return parts.length > 0 && parts.every((p) => ARPABET_SET.has(p.replace(/[012]+$/, "")));
}

function loadPolyphonesText(text) {
  const cands = new Map();
  const words = new Map();
  for (const rawLine of text.split("\n")) {
    const line = rawLine.replace(/\r$/, "");
    if (!line || line.startsWith("#")) continue;
    const [char, readingRaw, locked] = line.split("|");
    const reading = fromMarked(readingRaw);
    if (!cands.has(char)) cands.set(char, []);
    const arr = cands.get(char);
    if (!arr.includes(reading)) arr.push(reading);
    for (const w of locked.trim().split(/\s+/).filter(Boolean)) {
      for (let i = 0; i < w.length; i++) {
        if (w[i] === char) {
          if (!words.has(w)) words.set(w, new Map());
          words.get(w).set(i, reading);
        }
      }
    }
  }
  return { cands, words };
}

export class PrimeG2P {
  /**
   * @param {object} resources
   * @param {string} resources.charsTsv
   * @param {string} resources.twCharsTsv
   * @param {string} resources.s2twTsv
   * @param {string} resources.lexiconTwTsv
   * @param {string} resources.polyphonesSrc
   * @param {string} resources.twOverridesTsv
   * @param {string} resources.cmudictTxt
   * @param {object} resources.g2pMeta
   * @param {object} resources.polySession  ORT InferenceSession
   * @param {object} resources.oovSession   ORT InferenceSession
   * @param {object} resources.ort          onnxruntime-web module (for Tensor)
   */
  constructor(resources) {
    this.ort = resources.ort;
    this.poly = resources.polySession;
    this.oov = resources.oovSession;

    this.chars = new Map();
    for (const [c, r] of parseTsv(resources.charsTsv)) this.chars.set(c, r);
    for (const [c, r] of parseTsv(resources.twCharsTsv)) this.chars.set(c, fromMarked(r));

    this.s2tw = new Map();
    for (const [src, dst] of parseTsv(resources.s2twTsv)) this.s2tw.set(src, dst);

    this.cmu = new Map();
    for (const rawLine of resources.cmudictTxt.split("\n")) {
      const line = rawLine.replace(/\r$/, "");
      if (!line) continue;
      const sp = line.indexOf(" ");
      if (sp > 0) this.cmu.set(line.slice(0, sp), line.slice(sp + 1));
    }

    const { cands, words } = loadPolyphonesText(resources.polyphonesSrc);
    this.cands = cands;
    this.words = words;
    for (const [c, rList] of this.cands.entries()) {
      this.chars.set(c, rList[0]);
    }
    for (const [word, reading] of parseTsv(resources.lexiconTwTsv)) {
      const syls = reading.trim().split(/\s+/).map(fromMarked);
      const mp = new Map();
      syls.forEach((s, idx) => mp.set(idx, s));
      this.words.set(word, mp);
    }
    for (const w of SOFT_WORDS) this.words.delete(w);

    this.userWords = new Map();
    this.userEn = new Map();
    this.conj = new Map();
    for (const [text, reading] of parseTsv(resources.twOverridesTsv)) {
      this.addOverride(text, reading);
    }

    const meta = resources.g2pMeta;
    this.charId = new Map();
    meta.chars.forEach((c, i) => { if (i >= 2) this.charId.set(c, i); });
    this.labelId = new Map();
    meta.labels.forEach((r, i) => this.labelId.set(r, i));
    this.labels = meta.labels;
    this.letters = new Map();
    meta.letters.forEach((c, i) => { if (i >= 1) this.letters.set(c, i); });
    this.oovPhones = meta.oov_phones;

    this.wordsLongest = 0;
    for (const w of this.words.keys()) if (w.length > this.wordsLongest) this.wordsLongest = w.length;
    this.userWordsLongest = 0;
    for (const w of this.userWords.keys()) if (w.length > this.userWordsLongest) this.userWordsLongest = w.length;
  }

  addOverride(text, reading) {
    if (text.endsWith("[conj]")) {
      this.conj.set(text.slice(0, -6), fromMarked(reading));
    } else if (isAscii(text)) {
      this.userEn.set(text.toLowerCase(), reading);
    } else {
      const syl = reading.trim().split(/\s+/).map(fromMarked);
      const mp = new Map();
      syl.forEach((s, i) => mp.set(i, s));
      this.userWords.set(text, mp);
      if (text.length > this.userWordsLongest) this.userWordsLongest = text.length;
    }
  }

  translateS2tw(s) {
    let out = "";
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      out += this.s2tw.get(c) ?? c;
    }
    return out;
  }

  _lock(text, table, longest) {
    const best = new Map(); // pos -> [len, reading|null]
    for (let i = 0; i < text.length; i++) {
      const maxN = Math.min(longest, text.length - i);
      for (let n = maxN; n > 0; n--) {
        const sub = text.slice(i, i + n);
        const mp = table.get(sub);
        if (!mp) continue;
        for (const [off, r] of mp.entries()) {
          const pos = i + off;
          const old = best.get(pos);
          if (!old || n > old[0]) {
            best.set(pos, [n, r]);
          } else if (n === old[0] && r !== old[1]) {
            best.set(pos, [n, null]);
          }
        }
      }
    }
    const res = new Map();
    for (const [pos, [, r]] of best.entries()) {
      if (r) res.set(pos, r);
    }
    return res;
  }

  async readings(text, forced = null) {
    text = this.translateS2tw(text);
    const fixed = this._lock(text, this.words, this.wordsLongest);
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (this.conj.has(c) && !fixed.has(i)) fixed.set(i, this.conj.get(c));
    }
    for (const [k, v] of this._lock(text, this.userWords, this.userWordsLongest).entries()) {
      fixed.set(k, v);
    }
    if (forced) {
      for (const [k, v] of forced.entries()) fixed.set(k, v);
    }
    const out = new Array(text.length);
    const todo = [];
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      out[i] = fixed.get(i) ?? this.chars.get(c) ?? null;
      if (!fixed.has(i) && (this.cands.get(c)?.length || 0) > 1) {
        todo.push(i);
      }
    }
    if (todo.length > 0 && this.poly) {
      const ids = new BigInt64Array(text.length);
      for (let i = 0; i < text.length; i++) {
        ids[i] = BigInt(this.charId.get(text[i]) ?? 1);
      }
      const res = await this.poly.run({ ids: new this.ort.Tensor("int64", ids, [1, text.length]) });
      const logitsTensor = res[this.poly.outputNames[0]];
      const logits = logitsTensor.data;
      const numLabels = logitsTensor.dims[2];
      for (const i of todo) {
        const cands = this.cands.get(text[i]);
        const rowOff = i * numLabels;
        let bestR = cands[0];
        let bestScore = -Infinity;
        for (const r of cands) {
          const lid = this.labelId.get(r);
          const sc = logits[rowOff + lid];
          if (sc > bestScore) {
            bestScore = sc;
            bestR = r;
          }
        }
        out[i] = bestR;
      }
    }
    return out;
  }

  _sandhi(text, readings, keep) {
    const out = readings.slice();
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if ((c !== "一" && c !== "不") || keep.has(i) || i + 1 >= text.length || !readings[i + 1]) {
        continue;
      }
      const nxt = text[i + 1];
      let tone = readings[i + 1][readings[i + 1].length - 1];
      if (nxt === "個") tone = "4";
      if (c === "不" && readings[i] === "ㄅㄨ4" && tone === "4") {
        out[i] = "ㄅㄨ2";
      } else if (c === "一" && readings[i] === "ㄧ1" && "1234".includes(tone)) {
        const prev = i > 0 ? text[i - 1] : "";
        if ((i > 0 && (NUMERALS + "第唯之統期週拜初").includes(prev)) || (NUMERALS + "月號").includes(nxt)) {
          continue;
        }
        out[i] = tone === "4" ? "ㄧ2" : "ㄧ4";
      }
    }
    return out;
  }

  async _oov(word) {
    const ids = [];
    if (this.oov) {
      for (const c of word) {
        if (this.letters.has(c)) ids.push(this.letters.get(c));
      }
    }
    if (ids.length === 0) {
      return word.toUpperCase().split("").filter((c) => LETTER_ARP[c]).map((c) => LETTER_ARP[c]).join(" ");
    }
    const arr = new BigInt64Array(ids.length);
    for (let i = 0; i < ids.length; i++) arr[i] = BigInt(ids[i]);
    const res = await this.oov.run({ ids: new this.ort.Tensor("int64", arr, [1, ids.length]) });
    const logitsTensor = res[this.oov.outputNames[0]];
    const logits = logitsTensor.data;
    const T = logitsTensor.dims[1];
    const C = logitsTensor.dims[2];
    const out = [];
    let prev = 0;
    for (let t = 0; t < T; t++) {
      let bestK = 0;
      let bestV = -Infinity;
      const off = t * C;
      for (let k = 0; k < C; k++) {
        if (logits[off + k] > bestV) { bestV = logits[off + k]; bestK = k; }
      }
      if (bestK !== 0 && bestK !== prev) {
        out.push(this.oovPhones[bestK]);
      }
      prev = bestK;
    }
    return out.join(" ");
  }

  async english(word, articleA = false) {
    const low = word.toLowerCase();
    if (this.userEn.has(low)) return this.userEn.get(low);
    if (word.length === 1 && isUpperAscii(word) && !(word === "A" && articleA)) {
      return LETTER_ARP[word];
    }
    if (isUpperAscii(word) && word.length >= 2 && word.length <= 6) {
      return word.split("").map((c) => LETTER_ARP[c]).join(" ");
    }
    if (word.length > 2 && word.endsWith("s") && isUpperAscii(word.slice(0, -1))) {
      return word.slice(0, -1).split("").map((c) => LETTER_ARP[c]).join(" ") + " Z";
    }
    if (this.cmu.has(low)) return this.cmu.get(low);
    return await this._oov(low);
  }

  _parse(text) {
    let clean = "";
    const forced = new Map();
    const en = new Map();
    const insert = new Map();
    let last = 0;
    _OVERRIDE.lastIndex = 0;
    let m;
    while ((m = _OVERRIDE.exec(text)) !== null) {
      clean += this.translateS2tw(text.slice(last, m.index));
      last = m.index + m[0].length;
      const body = m[1].trim();
      if (isBopomofo(body)) {
        const syl = body.split(/\s+/).map(fromMarked);
        const start = clean.length - syl.length;
        let canForce = start >= 0;
        if (canForce) {
          for (let p = start; p < clean.length; p++) {
            if (!isZh(clean[p]) || forced.has(p)) { canForce = false; break; }
          }
        }
        if (canForce) {
          for (let j = 0; j < syl.length; j++) forced.set(start + j, syl[j]);
        } else {
          if (!insert.has(clean.length)) insert.set(clean.length, []);
          for (const s of syl) insert.get(clean.length).push(["zh", s]);
        }
      } else if (isArpabet(body)) {
        const wm = /[A-Za-z][A-Za-z']*$/.exec(clean);
        if (wm) {
          en.set(wm.index, [clean.length, body]);
        } else {
          if (!insert.has(clean.length)) insert.set(clean.length, []);
          insert.get(clean.length).push(["en", body]);
        }
      } else {
        clean += " " + body + " ";
      }
    }
    clean += this.translateS2tw(text.slice(last));
    return { clean, forced, en, insert };
  }

  async convert(text, norm = true) {
    const { clean, forced, en: enForced, insert } = this._parse(norm ? normalize(text) : text);
    const keep = new Set(forced.keys());
    for (const k of this._lock(clean, this.userWords, this.userWordsLongest).keys()) keep.add(k);
    const rawReadings = await this.readings(clean, forced);
    const readings = this._sandhi(clean, rawReadings, keep);

    const phones = [];
    const tones = [];
    const langs = [];

    const add = (p, tone, lang) => {
      phones.push(p);
      tones.push(tone);
      langs.push(LANG[lang]);
    };

    const zh = (syllable) => {
      const tone = Number(syllable[syllable.length - 1]);
      const units = [];
      for (let i = 0; i < syllable.length - 1; i++) {
        if (ZHUYIN_SET.has(syllable[i])) units.push(syllable[i]);
      }
      if (units.length === 1 && "ㄓㄔㄕㄖㄗㄘㄙ".includes(units[0])) {
        units.push("ㄭ");
      }
      for (const u of units) add(u, tone, "zh");
    };

    const arpabet = (s) => {
      for (const p of s.trim().split(/\s+/).filter(Boolean)) {
        const lastCh = p[p.length - 1];
        const stress = (lastCh >= "0" && lastCh <= "9") ? Number(lastCh) : 0;
        add(p.replace(/[012]+$/, ""), stress, "en");
      }
    };

    const inserted = (pos) => {
      const items = insert.get(pos);
      if (!items) return;
      for (const [lang, sound] of items) {
        if (lang === "zh") zh(sound);
        else arpabet(sound);
      }
    };

    _TOKEN.lastIndex = 0;
    let m;
    while ((m = _TOKEN.exec(clean)) !== null) {
      const i = m.index;
      const tok = m[0];
      inserted(i);
      if (isAscii(tok) && isAsciiAlpha(tok[0])) {
        const after = clean.slice(i + tok.length, i + tok.length + 2);
        const article = /^ [a-z]/.test(after);
        const arp = enForced.has(i) ? enForced.get(i)[1] : await this.english(tok, article);
        arpabet(arp);
      } else if (readings[i]) {
        zh(readings[i]);
      } else if (PUNCT_SET.has(tok)) {
        add(tok, 0, "punct");
      } else if (/^\s$/.test(tok)) {
        if (phones.length > 0 && phones[phones.length - 1] !== "SP") {
          add("SP", 0, "punct");
        }
      } else if (!'"()-'.includes(tok)) {
        add("UNK", 0, "punct");
      }
    }
    inserted(clean.length);

    return {
      text: clean,
      phones,
      phoneIds: phones.map((p) => SYM2ID[p]),
      toneIds: tones,
      langIds: langs,
    };
  }
}

export function chunkText(text, first = 8.0, later = 24.0) {
  const out = [];
  let start = 0;
  let w = 0.0;
  let inword = false;
  let depth = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    depth += (c === "[" ? 1 : 0) - (c === "]" ? 1 : 0);
    if (depth || c === "]") continue;
    const alpha = isAscii(c) && isAsciiAlpha(c);
    w += (isZh(c) ? 1 : 0) + (alpha && !inword ? 1.5 : 0);
    inword = alpha;
    const nxt = text.slice(i + 1, i + 2);
    const punct = "。，！？；、".includes(c) || (".,?!;".includes(c) && (!nxt || nxt === " " || isZh(nxt)));
    const strong = "。？！.?!".includes(c);
    const want = out.length ? later : first;
    const hard = w >= want * 1.6 && !inword && (isZh(c) || c === " ") && nxt !== "[";
    if ((punct && (w >= want || (strong && w >= 4))) || hard) {
      out.push([start, i + 1, w]);
      start = i + 1;
      w = 0.0;
      inword = false;
    }
  }
  const pieces = out.map(([a, b]) => text.slice(a, b));
  if (start < text.length) {
    if (w < 1 && pieces.length > 0) {
      pieces[pieces.length - 1] += text.slice(start);
    } else {
      pieces.push(text.slice(start));
    }
  }
  return pieces.map((p) => p.trim()).filter(Boolean);
}
