// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * PrimeTTS v3 (PrimeCALM-16k) WebAssembly streaming TTS + Zero-Shot Voice Cloning engine.
 */
import { PrimeG2P, chunkText } from "./g2p.js";
import { emptyPVoice, parsePVoice, serializePVoice, HEAD_DIM_DEFAULT, N_LAYERS_DEFAULT, PV_MAX } from "./pvoice.js";

export const DEFAULT_MODEL_BASE = "https://huggingface.co/Luigi/PrimeTTS-v3/resolve/main";
export const CACHE_NAME = "primetts-v3-cache-v1";

export const D_MODEL = 448;
export const N_LAYERS = N_LAYERS_DEFAULT;
export const HEAD_DIM = HEAD_DIM_DEFAULT;
export const Z_DIM = 32;
export const SAMPLE_RATE = 16000;
export const FRAME_SAMPLES = 1280;
export const MAX_STAY = 8;
export const MIMI_SR = 24000;
export const MIMI_FRAME_SAMPLES = 1920;

/**
 * Fetch a URL with Cache API persistence and streaming progress reporting.
 */
export async function fetchCached(url, onBytes = null) {
  let cache = null;
  try {
    if (typeof caches !== "undefined") {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        const buf = await hit.arrayBuffer();
        if (onBytes) onBytes(buf.byteLength, buf.byteLength);
        return buf;
      }
    }
  } catch {
    cache = null;
  }

  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
  const total = Number(resp.headers.get("content-length") || 0);

  let buf;
  if (resp.body && onBytes) {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      onBytes(loaded, total || loaded);
    }
    const merged = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.byteLength;
    }
    buf = merged.buffer;
  } else {
    buf = await resp.arrayBuffer();
    if (onBytes) onBytes(buf.byteLength, total || buf.byteLength);
  }

  if (cache) {
    try {
      await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch {
      // ignore quota errors
    }
  }
  return buf;
}

async function gunzipToString(arrayBuffer) {
  if (typeof DecompressionStream !== "undefined") {
    const ds = new DecompressionStream("gzip");
    const stream = new Response(arrayBuffer).body.pipeThrough(ds);
    return await new Response(stream).text();
  }
  throw new Error("DecompressionStream('gzip') is required to load cmudict.txt.gz");
}

/**
 * Portable xorshift32 + Box-Muller Gaussian PRNG matching Python & C runtimes bit-for-bit.
 */
export class XorshiftGauss {
  constructor(seed = 1234) {
    this.state = (seed >>> 0) || 1234;
  }

  nextU32() {
    let s = this.state;
    s = (s ^ ((s << 13) >>> 0)) >>> 0;
    s = (s ^ (s >>> 17)) >>> 0;
    s = (s ^ ((s << 5) >>> 0)) >>> 0;
    this.state = s;
    return s;
  }

  sample(n, scale = 1.0) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const u0 = (this.nextU32() >>> 8) * (1.0 / 16777216.0) + 3e-8;
      const u1 = (this.nextU32() >>> 8) * (1.0 / 16777216.0) + 3e-8;
      out[i] = scale * Math.sqrt(-2.0 * Math.log(u0)) * Math.cos(6.283185307179586 * u1);
    }
    return out;
  }
}

export function makeRope(start, n) {
  const half = HEAD_DIM / 2;
  const inv = new Float32Array(half);
  for (let i = 0; i < half; i++) {
    inv[i] = Math.pow(10000.0, -i / half);
  }
  const cos = new Float32Array(n * HEAD_DIM);
  const sin = new Float32Array(n * HEAD_DIM);
  for (let p = 0; p < n; p++) {
    const pos = start + p;
    const row = p * HEAD_DIM;
    for (let i = 0; i < half; i++) {
      const ang = pos * inv[i];
      const c = Math.cos(ang);
      const s = Math.sin(ang);
      cos[row + i] = c;
      cos[row + half + i] = c;
      sin[row + i] = s;
      sin[row + half + i] = s;
    }
  }
  return { cos, sin };
}

export function makeCausalMask(n, past) {
  const cols = past + n;
  const m = new Float32Array(n * cols);
  for (let i = 0; i < n; i++) {
    const row = i * cols;
    for (let j = past + i + 1; j < cols; j++) {
      m[row + j] = -1e9;
    }
  }
  return m;
}

function applyFade(pcm, fadeSamples, fadeIn, fadeOut) {
  if (fadeSamples <= 0 || pcm.length === 0) return pcm;
  const out = pcm.slice();
  const k = Math.min(fadeSamples, out.length);
  for (let i = 0; i < k; i++) {
    const r = 0.5 * (1.0 - Math.cos((Math.PI * i) / Math.max(1, k - 1)));
    if (fadeIn) out[i] *= r;
    if (fadeOut) out[out.length - 1 - i] *= r;
  }
  return out;
}

/**
 * Active-speech-gated smoothed loudness normalizer + soft-knee peak limiter (<= 0.98).
 * Stabilizes PrimeDec's unbounded exp() magnitude across frames, clauses, and voices
 * without pumping silence/pause frames.
 */
export class StreamLoudnessNormalizer {
  constructor({
    targetRms = 0.1,
    silenceGate = 0.015,
    minGain = 0.2,
    maxGain = 8.0,
    alpha = 0.25,
    clauseAlpha = 0.5,
    clauseWarmupFrames = 4,
    attackSamples = 128, // 8 ms @ 16 kHz smooth gain reduction on sudden jumps
    knee = 0.9,
    ceiling = 0.98,
  } = {}) {
    this.targetRms = targetRms;
    this.silenceGate = silenceGate;
    this.minGain = minGain;
    this.maxGain = maxGain;
    this.alpha = alpha;
    this.clauseAlpha = clauseAlpha;
    this.clauseWarmupFrames = clauseWarmupFrames;
    this.attackSamples = attackSamples;
    this.knee = knee;
    this.ceiling = ceiling;
    this.initialized = false;
    this.envPower = targetRms * targetRms;
    this.prevGain = 1.0;
    this.clauseActiveCount = 0;
  }

  onNewClause() {
    this.clauseActiveCount = 0;
  }

  _clampGain(g) {
    return Math.min(this.maxGain, Math.max(this.minGain, g));
  }

  processFrame(pcm) {
    const n = pcm.length;
    if (n === 0) return { pcm, rms: 0 };
    let sumSq = 0;
    for (let i = 0; i < n; i++) {
      const x = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      sumSq += x * x;
    }
    const rawPower = sumSq / n;
    const rawRms = Math.sqrt(rawPower);

    let startGain = this.prevGain;
    let endGain = this.prevGain;
    if (rawRms >= this.silenceGate) {
      if (!this.initialized) {
        this.envPower = rawPower;
        this.initialized = true;
        startGain = this._clampGain(this.targetRms / Math.max(Math.sqrt(this.envPower), 1e-6));
        endGain = startGain;
      } else {
        const a = this.clauseActiveCount < this.clauseWarmupFrames ? this.clauseAlpha : this.alpha;
        this.envPower = (1.0 - a) * this.envPower + a * rawPower;
        endGain = this._clampGain(this.targetRms / Math.max(Math.sqrt(this.envPower), 1e-6));
      }
      this.clauseActiveCount += 1;
    }

    const out = new Float32Array(n);
    const headroom = Math.max(1e-4, this.ceiling - this.knee);
    const rampLen = endGain < startGain ? Math.min(n, this.attackSamples) : n;
    const invRamp = rampLen > 1 ? 1.0 / (rampLen - 1) : 0;
    let outSq = 0;
    for (let i = 0; i < n; i++) {
      const t = i < rampLen ? i * invRamp : 1.0;
      const g = startGain + (endGain - startGain) * t;
      const raw = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      let y = raw * g;
      const ay = Math.abs(y);
      if (ay > this.knee) {
        const sign = y < 0 ? -1 : 1;
        y = sign * Math.min(this.ceiling, this.knee + headroom * Math.tanh((ay - this.knee) / headroom));
      }
      out[i] = y;
      outSq += y * y;
    }
    this.prevGain = endGain;
    return { pcm: out, rms: Math.sqrt(outSq / n) };
  }
}

export class PrimeTTSv3Engine {
  constructor(ort, modelBase = DEFAULT_MODEL_BASE) {
    this.ort = ort;
    this.modelBase = modelBase.replace(/\/+$/, "");
    this.manifest = null;
    this.voicesMeta = [];
    this.voices = new Map(); // id -> parsed PVoice
    this.voiceBytes = new Map(); // id -> Uint8Array (.pvoice)
    this.pe = null;
    this.bb = null;
    this.lsd = null;
    this.dec = null;
    this.voiceEnc = null;
    this.g2p = null;
    this.decStateShapes = [];
    this.decStateNames = [];
    this.aborted = false;
  }

  abort() {
    this.aborted = true;
  }

  async init(onProgress = () => {}) {
    const dec = new TextDecoder("utf-8");
    const base = this.modelBase;

    onProgress({ stage: "Manifest", pct: 2, detail: "Fetching bundle.json & voices.json…" });
    const [manifestBuf, voicesJsonBuf] = await Promise.all([
      fetchCached(`${base}/bundle.json`),
      fetchCached(`${base}/voices/voices.json`),
    ]);
    this.manifest = JSON.parse(dec.decode(manifestBuf));
    const vJson = JSON.parse(dec.decode(voicesJsonBuf));
    this.voicesMeta = vJson.voices || [];
    this.decStateShapes = this.manifest.architecture.dec_state_shapes;

    // Fetch all initial INT8 models + G2P tables + default voice (~53 MB)
    const files = [
      { key: "phone_enc", path: "models/phone_enc.onnx", approx: 5070000 },
      { key: "backbone", path: "models/backbone.int8.onnx", approx: 23150000 },
      { key: "lsd", path: "models/lsd.onnx", approx: 7650000 },
      { key: "decoder", path: "models/primedec_16k.onnx", approx: 13920000 },
      { key: "poly", path: "models/poly_int8.onnx", approx: 1660000 },
      { key: "oov", path: "models/oov_int8.onnx", approx: 560000 },
      { key: "g2p_meta", path: "models/g2p_meta.json", approx: 26000 },
      { key: "chars", path: "g2p/chars.tsv", approx: 342000 },
      { key: "tw_chars", path: "g2p/tw_chars.tsv", approx: 1000 },
      { key: "s2tw", path: "g2p/s2tw.tsv", approx: 33000 },
      { key: "lexicon_tw", path: "g2p/lexicon_tw.tsv", approx: 1600 },
      { key: "polyphones", path: "g2p/polyphones.src", approx: 16000 },
      { key: "tw_overrides", path: "g2p/tw_overrides.tsv", approx: 600 },
      { key: "cmudict", path: "g2p/cmudict.txt.gz", approx: 865000 },
    ];
    for (const v of this.voicesMeta) {
      files.push({ key: `voice:${v.id}`, path: v.file, approx: 100000 });
    }

    const totalApprox = files.reduce((a, f) => a + f.approx, 0);
    const progressByFile = new Map();
    const report = (label) => {
      let sum = 0;
      for (const v of progressByFile.values()) sum += v;
      const pct = Math.min(82, 4 + Math.round((sum / totalApprox) * 78));
      const mb = (sum / 1e6).toFixed(1);
      const totMb = (totalApprox / 1e6).toFixed(1);
      onProgress({ stage: "Downloading", pct, detail: `${label} (${mb} / ${totMb} MB)` });
    };

    const bufs = {};
    // Download in bounded parallel batches of 4
    for (let i = 0; i < files.length; i += 4) {
      const batch = files.slice(i, i + 4);
      await Promise.all(
        batch.map(async (f) => {
          bufs[f.key] = await fetchCached(`${base}/${f.path}`, (loaded) => {
            progressByFile.set(f.key, loaded);
            report(f.path.split("/").pop());
          });
        })
      );
    }

    onProgress({ stage: "Compiling WASM", pct: 85, detail: "Initializing ONNX Runtime sessions…" });
    const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const [pe, bb, lsd, decoder, poly, oov] = await Promise.all([
      this.ort.InferenceSession.create(new Uint8Array(bufs.phone_enc), opts),
      this.ort.InferenceSession.create(new Uint8Array(bufs.backbone), opts),
      this.ort.InferenceSession.create(new Uint8Array(bufs.lsd), opts),
      this.ort.InferenceSession.create(new Uint8Array(bufs.decoder), opts),
      this.ort.InferenceSession.create(new Uint8Array(bufs.poly), opts),
      this.ort.InferenceSession.create(new Uint8Array(bufs.oov), opts),
    ]);
    this.pe = pe;
    this.bb = bb;
    this.lsd = lsd;
    this.dec = decoder;
    this.decStateNames = this.dec.inputNames.slice(1);

    onProgress({ stage: "Loading G2P", pct: 94, detail: "Parsing Taiwan lexicons & CMUdict…" });
    const cmudictTxt = await gunzipToString(bufs.cmudict);
    this.g2p = new PrimeG2P({
      charsTsv: dec.decode(bufs.chars),
      twCharsTsv: dec.decode(bufs.tw_chars),
      s2twTsv: dec.decode(bufs.s2tw),
      lexiconTwTsv: dec.decode(bufs.lexicon_tw),
      polyphonesSrc: dec.decode(bufs.polyphones),
      twOverridesTsv: dec.decode(bufs.tw_overrides),
      cmudictTxt,
      g2pMeta: JSON.parse(dec.decode(bufs.g2p_meta)),
      polySession: poly,
      oovSession: oov,
      ort: this.ort,
    });

    for (const v of this.voicesMeta) {
      const bytes = new Uint8Array(bufs[`voice:${v.id}`]);
      this.voiceBytes.set(v.id, bytes);
      this.voices.set(v.id, parsePVoice(bytes, true));
    }

    onProgress({ stage: "Ready", pct: 100, detail: "All models ready (100% client-side WASM)" });
    return {
      defaultVoice: vJson.default || this.voicesMeta[0]?.id,
      voices: this.voicesMeta,
    };
  }

  importPVoice(id, label, bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const pv = parsePVoice(u8, true);
    this.voices.set(id, pv);
    this.voiceBytes.set(id, u8);
    return {
      id,
      label,
      frames: pv.pvFrames,
      duration_s: Number((pv.pvFrames * 0.08).toFixed(2)),
      sizeBytes: u8.byteLength,
    };
  }

  async ensureVoiceEncoder(onProgress = () => {}) {
    if (this.voiceEnc) return;
    const url = `${this.modelBase}/models/voice_enc.int8.onnx`;
    onProgress({ stage: "Downloading voice encoder", pct: 5, detail: "Fetching voice_enc.int8.onnx (~39.4 MB)…" });
    const buf = await fetchCached(url, (loaded, total) => {
      const denom = total || 39420000;
      const pct = Math.min(85, 5 + Math.round((loaded / denom) * 80));
      onProgress({
        stage: "Downloading voice encoder",
        pct,
        detail: `voice_enc.int8.onnx (${(loaded / 1e6).toFixed(1)} / ${(denom / 1e6).toFixed(1)} MB)`,
      });
    });
    onProgress({ stage: "Initializing voice encoder", pct: 90, detail: "Compiling voice_enc.int8.onnx in WASM…" });
    this.voiceEnc = await this.ort.InferenceSession.create(new Uint8Array(buf), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    onProgress({ stage: "Voice encoder ready", pct: 100, detail: "voice_enc.int8.onnx ready" });
  }

  /**
   * Clone a voice from a 24 kHz mono Float32Array (multiple of 1920 samples, <= 62*1920).
   * Returns `{ id, label, frames, duration_s, pvoiceBytes, encodeMs, prefillMs }`.
   */
  async cloneVoice({ wav24, id, label, onProgress = () => {} }) {
    await this.ensureVoiceEncoder(onProgress);
    const t0 = performance.now();
    onProgress({ stage: "Encoding voice", pct: 30, detail: "Running voice_enc.int8.onnx (Mimi + VAE)…" });

    const maxSamples = PV_MAX * MIMI_FRAME_SAMPLES;
    let clipped = wav24.length > maxSamples ? wav24.subarray(0, maxSamples) : wav24;
    const rem = clipped.length % MIMI_FRAME_SAMPLES;
    if (rem !== 0) {
      const padded = new Float32Array(clipped.length + (MIMI_FRAME_SAMPLES - rem));
      padded.set(clipped);
      clipped = padded;
    }

    const encOut = await this.voiceEnc.run({
      wav24: new this.ort.Tensor("float32", clipped, [1, 1, clipped.length]),
    });
    const zTensor = encOut[this.voiceEnc.outputNames[0]]; // [1, T, 32]
    const P = Math.min(zTensor.dims[1], PV_MAX);
    const zData = zTensor.data.subarray(0, P * Z_DIM);
    const t1 = performance.now();

    onProgress({ stage: "Prefilling KV cache", pct: 75, detail: `Building .pvoice (${P} frames = ${(P * 0.08).toFixed(2)}s)…` });
    const { cos, sin } = makeRope(0, P);
    const mask = makeCausalMask(P, 0);
    const feed = {
      x: new this.ort.Tensor("float32", new Float32Array(P * D_MODEL), [P, D_MODEL]),
      z: new this.ort.Tensor("float32", new Float32Array(zData), [P, Z_DIM]),
      cos: new this.ort.Tensor("float32", cos, [P, HEAD_DIM]),
      sin: new this.ort.Tensor("float32", sin, [P, HEAD_DIM]),
      mask: new this.ort.Tensor("float32", mask, [P, P]),
    };
    for (let l = 0; l < N_LAYERS; l++) {
      feed[`pk${l}`] = new this.ort.Tensor("float32", new Float32Array(0), [0, HEAD_DIM]);
      feed[`pv${l}`] = new this.ort.Tensor("float32", new Float32Array(0), [0, HEAD_DIM]);
    }
    const bbOut = await this.bb.run(feed);
    const outNames = this.bb.outputNames;
    const layers = [];
    for (let l = 0; l < N_LAYERS; l++) {
      layers.push({
        k: new Float32Array(bbOut[outNames[2 + 2 * l]].data),
        v: new Float32Array(bbOut[outNames[2 + 2 * l + 1]].data),
      });
    }
    const t2 = performance.now();

    const pvoiceBytes = serializePVoice({
      layers,
      pvFrames: P,
      nLayers: N_LAYERS,
      headDim: HEAD_DIM,
      sampleRate: SAMPLE_RATE,
      precisionHint: 1,
      fp16: true,
    });
    const meta = this.importPVoice(id, label, pvoiceBytes);
    onProgress({ stage: "Cloned", pct: 100, detail: `Cloned "${label}" (${(pvoiceBytes.byteLength / 1024).toFixed(1)} KB)` });
    return {
      ...meta,
      pvoiceBytes,
      encodeMs: Math.round(t1 - t0),
      prefillMs: Math.round(t2 - t1),
    };
  }

  _makeVoiceFeed(pv) {
    const feed = {};
    for (let l = 0; l < N_LAYERS; l++) {
      feed[`pk${l}`] = new this.ort.Tensor("float32", pv.layers[l].k, [pv.pvFrames, HEAD_DIM]);
      feed[`pv${l}`] = new this.ort.Tensor("float32", pv.layers[l].v, [pv.pvFrames, HEAD_DIM]);
    }
    return feed;
  }

  _newDecState() {
    const st = {};
    for (let i = 0; i < this.decStateNames.length; i++) {
      const shape = this.decStateShapes[i];
      const len = shape.reduce((a, b) => a * b, 1);
      st[this.decStateNames[i]] = new this.ort.Tensor("float32", new Float32Array(len), shape);
    }
    return st;
  }

  /**
   * Stream synthesis, invoking `onChunk(pcmFloat32, statsSnapshot)` for every 80 ms frame.
   */
  async synthesizeStream({
    text,
    voiceId,
    steps = 1,
    temp = 0.45,
    seed = 1234,
    normalize = true,
    carryDecState = false,
    onChunk,
  }) {
    this.aborted = false;
    const t0 = performance.now();
    const pv = this.voices.get(voiceId) || emptyPVoice(N_LAYERS, HEAD_DIM);
    const pvFeed = this._makeVoiceFeed(pv);
    const pvLen = pv.pvFrames;

    const clauses = chunkText(text, 8.0, 24.0);
    const rng = new XorshiftGauss(seed);
    const normalizer = normalize ? new StreamLoudnessNormalizer() : null;
    const fadeSamples = Math.floor((SAMPLE_RATE * 4.0) / 1000.0);
    const pauseSamples = Math.floor((SAMPLE_RATE * 40.0) / 1000.0);

    let ttfaMs = 0;
    let totalFrames = 0;
    let totalSamples = 0;
    let totalPhones = 0;
    const frameRms = [];
    const clauseBounds = [];
    let sharedDecState = carryDecState ? this._newDecState() : null;

    for (let cIdx = 0; cIdx < clauses.length; cIdx++) {
      if (this.aborted) break;
      const clause = clauses[cIdx];
      const g = await this.g2p.convert(clause);
      const L = g.phoneIds.length;
      if (L === 0) continue;
      totalPhones += L;
      const clauseStartSample = totalSamples;
      let clauseFrames = 0;
      if (normalizer && cIdx > 0) normalizer.onNewClause();

      const idsArr = new BigInt64Array(L);
      const toneArr = new BigInt64Array(L);
      const langArr = new BigInt64Array(L);
      for (let i = 0; i < L; i++) {
        idsArr[i] = BigInt(g.phoneIds[i]);
        toneArr[i] = BigInt(g.toneIds[i]);
        langArr[i] = BigInt(g.langIds[i] === 1 ? 1 : 0);
      }

      const peOut = await this.pe.run({
        ids: new this.ort.Tensor("int64", idsArr, [L]),
        tone: new this.ort.Tensor("int64", toneArr, [L]),
        lang: new this.ort.Tensor("int64", langArr, [L]),
      });
      const U = peOut[this.pe.outputNames[0]].data; // Float32Array [L * D_MODEL]

      let pos = pvLen;
      const { cos, sin } = makeRope(pos, L);
      const mask = makeCausalMask(L, pos);
      let bbOut = await this.bb.run({
        x: new this.ort.Tensor("float32", U, [L, D_MODEL]),
        z: new this.ort.Tensor("float32", new Float32Array(L * Z_DIM), [L, Z_DIM]),
        cos: new this.ort.Tensor("float32", cos, [L, HEAD_DIM]),
        sin: new this.ort.Tensor("float32", sin, [L, HEAD_DIM]),
        mask: new this.ort.Tensor("float32", mask, [L, pos + L]),
        ...pvFeed,
      });

      const bbNames = this.bb.outputNames;
      const hAll = bbOut[bbNames[0]].data;
      let hLast = hAll.slice((L - 1) * D_MODEL, L * D_MODEL);
      const ptrAll = bbOut[bbNames[1]].data;
      let ptrLast = ptrAll.slice((L - 1) * 3, L * 3);

      let kv = {};
      for (let l = 0; l < N_LAYERS; l++) {
        kv[`pk${l}`] = bbOut[bbNames[2 + 2 * l]];
        kv[`pv${l}`] = bbOut[bbNames[2 + 2 * l + 1]];
      }
      pos += L;

      const decState = carryDecState ? sharedDecState : this._newDecState();
      const decOutNames = this.dec.outputNames;
      const lsdOutName = this.lsd.outputNames[0];
      let p = 0;
      let stay = 0;
      const maxF = Math.max(250, Math.min(400, L * 4));

      for (let f = 0; f < maxF; f++) {
        if (this.aborted) break;

        // LSD 1-step or 2-step
        const z = rng.sample(Z_DIM, temp);
        for (let s = 0; s < steps; s++) {
          const s0 = s / steps;
          const s1 = (s + 1) / steps;
          const lsdRes = await this.lsd.run({
            h: new this.ort.Tensor("float32", hLast, [1, D_MODEL]),
            z: new this.ort.Tensor("float32", z, [1, Z_DIM]),
            st: new this.ort.Tensor("float32", new Float32Array([s0, s1]), [1, 2]),
          });
          const v = lsdRes[lsdOutName].data;
          const dt = s1 - s0;
          for (let d = 0; d < Z_DIM; d++) z[d] += dt * v[d];
        }

        // Learned 3-way monotonic pointer
        let delta = 0;
        if (ptrLast[1] > ptrLast[delta]) delta = 1;
        if (ptrLast[2] > ptrLast[delta]) delta = 2;
        if (delta === 0) {
          stay += 1;
          if (stay >= MAX_STAY) {
            delta = 1;
            stay = 0;
          }
        } else {
          stay = 0;
        }
        const pNext = p + delta;
        const isLast = pNext >= L || f + 1 >= maxF;

        // Decode 80 ms PCM frame
        const decRes = await this.dec.run({
          z: new this.ort.Tensor("float32", z, [1, Z_DIM, 1]),
          ...decState,
        });
        for (let j = 0; j < this.decStateNames.length; j++) {
          decState[this.decStateNames[j]] = decRes[decOutNames[1 + j]];
        }
        let pcm = new Float32Array(decRes[decOutNames[0]].data);

        let fRms = 0;
        if (normalizer) {
          const normed = normalizer.processFrame(pcm);
          pcm = normed.pcm;
          fRms = normed.rms;
        } else {
          let sq = 0;
          for (let i = 0; i < pcm.length; i++) sq += pcm[i] * pcm[i];
          fRms = Math.sqrt(sq / Math.max(1, pcm.length));
        }

        const needFi = f === 0 && cIdx > 0;
        const needFo = isLast && cIdx + 1 < clauses.length;
        if (needFi || needFo) {
          pcm = applyFade(pcm, fadeSamples, needFi, needFo);
        }
        frameRms.push(fRms);

        const nowMs = performance.now() - t0;
        if (totalSamples === 0) ttfaMs = nowMs;
        totalFrames += 1;
        clauseFrames += 1;
        totalSamples += pcm.length;

        const audioS = totalSamples / SAMPLE_RATE;
        onChunk(pcm, {
          ttfaMs,
          elapsedMs: nowMs,
          rtf: audioS > 0 ? (nowMs / 1000.0) / audioS : 0,
          frames: totalFrames,
          audioS,
          clauseIdx: cIdx + 1,
          clausesTotal: clauses.length,
          frameRms: fRms,
        });

        if (isLast || this.aborted) break;

        // Step backbone for next frame
        p = pNext;
        const stepRope = makeRope(pos, 1);
        const stepMask = new Float32Array(pos + 1);
        const uSlice = U.subarray(p * D_MODEL, (p + 1) * D_MODEL);
        bbOut = await this.bb.run({
          x: new this.ort.Tensor("float32", uSlice, [1, D_MODEL]),
          z: new this.ort.Tensor("float32", z, [1, Z_DIM]),
          cos: new this.ort.Tensor("float32", stepRope.cos, [1, HEAD_DIM]),
          sin: new this.ort.Tensor("float32", stepRope.sin, [1, HEAD_DIM]),
          mask: new this.ort.Tensor("float32", stepMask, [1, pos + 1]),
          ...kv,
        });
        hLast = new Float32Array(bbOut[bbNames[0]].data);
        ptrLast = new Float32Array(bbOut[bbNames[1]].data);
        kv = {};
        for (let l = 0; l < N_LAYERS; l++) {
          kv[`pk${l}`] = bbOut[bbNames[2 + 2 * l]];
          kv[`pv${l}`] = bbOut[bbNames[2 + 2 * l + 1]];
        }
        pos += 1;
      }

      clauseBounds.push({
        clauseIdx: cIdx,
        startSample: clauseStartSample,
        endSample: totalSamples,
        frames: clauseFrames,
      });

      if (!this.aborted && cIdx + 1 < clauses.length && pauseSamples > 0) {
        const sil = new Float32Array(pauseSamples);
        totalSamples += pauseSamples;
        const nowMs = performance.now() - t0;
        const audioS = totalSamples / SAMPLE_RATE;
        onChunk(sil, {
          ttfaMs,
          elapsedMs: nowMs,
          rtf: audioS > 0 ? (nowMs / 1000.0) / audioS : 0,
          frames: totalFrames,
          audioS,
          clauseIdx: cIdx + 1,
          clausesTotal: clauses.length,
          frameRms: 0,
        });
      }
    }

    const totalMs = performance.now() - t0;
    const audioS = totalSamples / SAMPLE_RATE;
    return {
      ttfaMs,
      totalMs,
      rtf: audioS > 0 ? (totalMs / 1000.0) / audioS : 0,
      frames: totalFrames,
      phones: totalPhones,
      audioS,
      aborted: this.aborted,
      frameRms,
      clauseBounds,
    };
  }
}
