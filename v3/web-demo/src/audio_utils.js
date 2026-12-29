// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Client-side audio helpers: mono mixdown, robust p95 RMS silence trim,
 * best voiced window selection, active-speech RMS normalization, 24 kHz resampling,
 * and PCM16 WAV encoding.
 */
export const MIMI_SR = 24000;
export const MIMI_FRAME_SAMPLES = 1920;
export const PV_MAX = 62;
export const TARGET_REF_RMS = 0.1; // -20 dBFS active-speech target
export const MAX_REF_PEAK = 0.95;

function percentileSorted(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)));
  return sorted[idx];
}

function computeFrameRms(wav, frame, hop) {
  const nFrames = 1 + Math.floor((wav.length - frame) / hop);
  const rms = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    let sumSq = 0;
    const off = i * hop;
    for (let j = 0; j < frame; j++) {
      const s = wav[off + j];
      sumSq += s * s;
    }
    rms[i] = Math.sqrt(sumSq / frame + 1e-12);
  }
  return rms;
}

/**
 * Robust energy-based leading/trailing silence trim using 95th-percentile frame RMS
 * (matches v3/runtime/enroll_voice.py; immune to single loud clicks/pops).
 */
export function trimSilence(wav, sr, topDb = 35.0, padMs = 80.0) {
  if (!wav || wav.length === 0) return wav;
  const frame = Math.max(1, Math.floor(sr * 0.02));
  const hop = Math.max(1, Math.floor(sr * 0.01));
  if (wav.length <= frame) return wav;

  const rms = computeFrameRms(wav, frame, hop);
  const sorted = Float32Array.from(rms).sort();
  const refLevel = percentileSorted(sorted, 0.95);
  if (refLevel < 1e-6) return wav;

  const thresh = refLevel * Math.pow(10, -topDb / 20.0);
  let first = -1;
  let last = -1;
  for (let i = 0; i < rms.length; i++) {
    if (rms[i] >= thresh) {
      if (first === -1) first = i;
      last = i;
    }
  }
  if (first === -1) return wav;

  const pad = Math.floor((sr * padMs) / 1000.0);
  const start = Math.max(0, first * hop - pad);
  const end = Math.min(wav.length, last * hop + frame + pad);
  return wav.slice(start, end);
}

/**
 * If reference audio exceeds maxSamples (4.96 s), pick the window with highest voiced
 * speech density & consistent energy rather than blindly truncating from sample 0.
 */
export function selectBestVoicedWindow(wav24, maxSamples = PV_MAX * MIMI_FRAME_SAMPLES) {
  if (wav24.length <= maxSamples) return wav24;
  const frame = MIMI_FRAME_SAMPLES; // 80 ms @ 24 kHz
  const nFrames = Math.floor(wav24.length / frame);
  const winFrames = Math.floor(maxSamples / frame);
  if (nFrames <= winFrames) return wav24.slice(0, maxSamples);

  const fRms = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    let sq = 0;
    const off = i * frame;
    for (let j = 0; j < frame; j++) {
      const s = wav24[off + j];
      sq += s * s;
    }
    fRms[i] = Math.sqrt(sq / frame + 1e-12);
  }
  const sorted = Float32Array.from(fRms).sort();
  const ref = percentileSorted(sorted, 0.95);
  const voicedThresh = Math.max(1e-4, ref * 0.12);

  let bestStart = 0;
  let bestScore = -1;
  for (let start = 0; start <= nFrames - winFrames; start++) {
    let voiced = 0;
    let energySum = 0;
    for (let k = 0; k < winFrames; k++) {
      const r = fRms[start + k];
      if (r >= voicedThresh) {
        voiced++;
        energySum += Math.min(r, ref * 1.5);
      }
    }
    const score = voiced * 10.0 + energySum;
    if (score > bestScore) {
      bestScore = score;
      bestStart = start;
    }
  }
  const sampleOff = bestStart * frame;
  return wav24.slice(sampleOff, sampleOff + maxSamples);
}

/**
 * Compute active-speech RMS on 20 ms frames (frames >= 10% of p95 RMS).
 */
export function computeActiveRms(wav, sr) {
  if (!wav || wav.length === 0) return { activeRms: 0, activeRatio: 0, peak: 0, clippedRatio: 0 };
  let peak = 0;
  let clipped = 0;
  let totalSq = 0;
  for (let i = 0; i < wav.length; i++) {
    const s = wav[i];
    const a = Math.abs(s);
    if (a > peak) peak = a;
    if (a >= 0.995) clipped++;
    totalSq += s * s;
  }
  const frame = Math.max(1, Math.floor(sr * 0.02));
  const hop = Math.max(1, Math.floor(sr * 0.01));
  if (wav.length <= frame) {
    return {
      activeRms: Math.sqrt(totalSq / wav.length),
      activeRatio: peak > 1e-4 ? 1 : 0,
      peak,
      clippedRatio: clipped / wav.length,
    };
  }
  const rms = computeFrameRms(wav, frame, hop);
  const sorted = Float32Array.from(rms).sort();
  const ref = percentileSorted(sorted, 0.95);
  const thresh = Math.max(1e-4, ref * 0.12);
  let activeSq = 0;
  let activeCount = 0;
  for (let i = 0; i < rms.length; i++) {
    if (rms[i] >= thresh) {
      activeSq += rms[i] * rms[i];
      activeCount++;
    }
  }
  const activeRms = activeCount > 0 ? Math.sqrt(activeSq / activeCount) : Math.sqrt(totalSq / wav.length);
  return {
    activeRms,
    activeRatio: activeCount / rms.length,
    peak,
    clippedRatio: clipped / wav.length,
  };
}

/**
 * Soft-knee peak limiter keeping output strictly within [-ceiling, ceiling].
 */
export function softLimitInPlace(samples, knee = 0.88, ceiling = MAX_REF_PEAK) {
  const headroom = Math.max(1e-4, ceiling - knee);
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    if (!Number.isFinite(x)) {
      samples[i] = 0;
      continue;
    }
    const ax = Math.abs(x);
    if (ax > knee) {
      const sign = x < 0 ? -1 : 1;
      const limited = knee + headroom * Math.tanh((ax - knee) / headroom);
      samples[i] = sign * Math.min(ceiling, limited);
    }
  }
  return samples;
}

/**
 * Mix AudioBuffer to mono Float32Array.
 */
export function audioBufferToMono(audioBuf) {
  const nCh = audioBuf.numberOfChannels;
  const len = audioBuf.length;
  if (nCh === 1) return audioBuf.getChannelData(0).slice();
  const mono = new Float32Array(len);
  const inv = 1.0 / nCh;
  for (let c = 0; c < nCh; c++) {
    const ch = audioBuf.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += ch[i] * inv;
  }
  return mono;
}

/**
 * Resample mono Float32Array from `srcSr` to `dstSr` using OfflineAudioContext (with linear fallback).
 */
export async function resampleMono(wav, srcSr, dstSr = MIMI_SR) {
  if (srcSr === dstSr) return wav.slice();
  const dstLen = Math.max(1, Math.round((wav.length * dstSr) / srcSr));
  if (typeof OfflineAudioContext !== "undefined") {
    try {
      const ctx = new OfflineAudioContext(1, dstLen, dstSr);
      const buf = ctx.createBuffer(1, wav.length, srcSr);
      buf.copyToChannel(wav, 0);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.start(0);
      const rendered = await ctx.startRendering();
      return rendered.getChannelData(0).slice();
    } catch {
      // fallback to linear interpolation
    }
  }
  const out = new Float32Array(dstLen);
  const ratio = srcSr / dstSr;
  for (let i = 0; i < dstLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(wav.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = wav[i0] * (1 - frac) + wav[i1] * frac;
  }
  return out;
}

/**
 * Full voice-cloning reference preprocessing:
 * mono -> robust p95 RMS silence trim -> 24 kHz resample -> best voiced <=4.96 s window
 * -> active-speech RMS normalize to -20 dBFS (0.10 linear) + soft peak limit <= 0.95.
 */
export async function preprocessReferenceAudio(mono, srcSr) {
  if (!mono || mono.length === 0) {
    throw new Error("Reference audio is empty.");
  }
  const trimmed = trimSilence(mono, srcSr, 35.0, 80.0);
  let wav24 = await resampleMono(trimmed, srcSr, MIMI_SR);
  wav24 = selectBestVoicedWindow(wav24, PV_MAX * MIMI_FRAME_SAMPLES);

  const before = computeActiveRms(wav24, MIMI_SR);
  const activeDurationS = (wav24.length / MIMI_SR) * before.activeRatio;
  if (before.activeRms < 1e-4) {
    throw new Error("Reference audio is too quiet or silent (RMS < -80 dBFS). Please record or upload clearer speech.");
  }
  if (wav24.length < MIMI_SR * 0.4 || activeDurationS < 0.25) {
    throw new Error("Reference audio has too little voiced speech (< 0.4 s). Please provide 3-5 seconds of clear speech.");
  }

  const warnings = [];
  if (before.clippedRatio > 0.01) {
    warnings.push(`clipping detected (${(before.clippedRatio * 100).toFixed(1)}%)`);
  }
  if (wav24.length / MIMI_SR < 1.5) {
    warnings.push("short clip (< 1.5 s; 3-5 s recommended)");
  }

  // RMS-normalize active speech to TARGET_REF_RMS (-20 dBFS), clamped to [-20 dB, +30 dB]
  const rawGain = TARGET_REF_RMS / Math.max(before.activeRms, 1e-6);
  const gain = Math.min(32.0, Math.max(0.1, rawGain));
  const normalized = new Float32Array(wav24.length);
  for (let i = 0; i < wav24.length; i++) {
    normalized[i] = wav24[i] * gain;
  }
  softLimitInPlace(normalized, 0.88, MAX_REF_PEAK);
  wav24 = normalized;

  const after = computeActiveRms(wav24, MIMI_SR);

  // Pad to multiple of 1920 samples (minimum 1 frame)
  const rem = wav24.length % MIMI_FRAME_SAMPLES;
  if (wav24.length === 0 || rem !== 0) {
    const target = Math.max(MIMI_FRAME_SAMPLES, wav24.length + (rem ? MIMI_FRAME_SAMPLES - rem : 0));
    const padded = new Float32Array(target);
    padded.set(wav24);
    wav24 = padded;
  }

  return {
    wav24,
    frames: wav24.length / MIMI_FRAME_SAMPLES,
    durationS: wav24.length / MIMI_SR,
    stats: {
      rmsBefore: Number(before.activeRms.toFixed(4)),
      rmsAfter: Number(after.activeRms.toFixed(4)),
      peakBefore: Number(before.peak.toFixed(4)),
      peakAfter: Number(after.peak.toFixed(4)),
      clippedRatioBefore: Number(before.clippedRatio.toFixed(5)),
      activeDurationS: Number(activeDurationS.toFixed(2)),
      gainDb: Number((20 * Math.log10(gain)).toFixed(2)),
      warnings,
    },
  };
}

/**
 * Encode Float32Array mono PCM to a 16-bit PCM WAV Blob.
 */
export function encodeWavBlob(samples, sampleRate = 16000) {
  const numSamples = samples.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const dv = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true); // PCM chunk size
  dv.setUint16(20, 1, true);  // PCM format
  dv.setUint16(22, 1, true);  // mono
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, numSamples * 2, true);
  for (let i = 0; i < numSamples; i++) {
    const x = samples[i];
    const s = Number.isFinite(x) ? Math.max(-1, Math.min(1, x)) : 0;
    dv.setInt16(44 + i * 2, Math.round(s * 32767), true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
