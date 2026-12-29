// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Unit tests for P0 audio stabilization:
 * - Robust p95 silence trim (immune to single loud click)
 * - Active-speech RMS normalization on quiet, normal, and loud references
 * - Soft-knee peak limiting (peak <= 0.98, zero NaN/Inf)
 * - StreamLoudnessNormalizer (stabilizes gain drift across frames & clauses without pumping silence)
 */
import assert from "node:assert/strict";
import { preprocessReferenceAudio, trimSilence, MIMI_SR } from "../src/audio_utils.js";
import { StreamLoudnessNormalizer } from "../src/tts_engine.js";

function makeSineSpeech(sr, durS, amp, freq = 220) {
  const n = Math.floor(sr * durS);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    // Amplitude-modulated speech-like envelope
    const env = 0.7 + 0.3 * Math.sin((2 * Math.PI * 3.0 * i) / sr);
    out[i] = amp * env * Math.sin((2 * Math.PI * freq * i) / sr);
  }
  return out;
}

// 1. Robust p95 silence trim with leading loud click
{
  const sr = 24000;
  const sig = new Float32Array(sr * 3);
  sig[100] = 0.99; // single click in silence
  const speech = makeSineSpeech(sr, 2.0, 0.03);
  sig.set(speech, sr * 0.5);
  const trimmed = trimSilence(sig, sr, 35.0, 80.0);
  // Should keep the 2.0s speech (~48k samples), not drop quiet speech because of click
  assert.ok(trimmed.length >= sr * 1.9, `Trimmed too aggressively: ${trimmed.length}`);
}

// 2. Quiet / Normal / Loud references all normalize to ~0.10 active RMS (-20 dBFS), peak <= 0.95
{
  const levels = [0.008, 0.08, 0.7];
  const afterRms = [];
  for (const amp of levels) {
    const raw = makeSineSpeech(16000, 3.2, amp);
    const prep = await preprocessReferenceAudio(raw, 16000);
    assert.ok(prep.stats.rmsAfter >= 0.08 && prep.stats.rmsAfter <= 0.125, `rmsAfter=${prep.stats.rmsAfter} for amp=${amp}`);
    assert.ok(prep.stats.peakAfter <= 0.9501, `peakAfter=${prep.stats.peakAfter} > 0.95`);
    afterRms.push(prep.stats.rmsAfter);
  }
  const spreadDb = 20 * Math.log10(Math.max(...afterRms) / Math.min(...afterRms));
  assert.ok(spreadDb <= 1.0, `Normalized reference spread ${spreadDb.toFixed(2)} dB > 1.0 dB`);
}

// 3. Reject ultra-quiet and too-short clips
{
  await assert.rejects(() => preprocessReferenceAudio(new Float32Array(24000), 24000), /too quiet|silent/i);
  await assert.rejects(() => preprocessReferenceAudio(makeSineSpeech(24000, 0.2, 0.1), 24000), /too little/i);
}

// 4. StreamLoudnessNormalizer stabilizes drifting frames without pumping silence
{
  const norm = new StreamLoudnessNormalizer();
  const frameLen = 1280;
  // Simulate severe drift: 20 frames quiet (0.025), 5 frames silence (0.0005), 20 frames loud (0.45)
  const amps = [
    ...Array(20).fill(0.025),
    ...Array(5).fill(0.0005),
    ...Array(20).fill(0.45),
  ];
  const quietRms = [];
  const silRms = [];
  const loudRms = [];
  let maxPeak = 0;

  for (let i = 0; i < amps.length; i++) {
    const raw = makeSineSpeech(16000, 0.08, amps[i], 300);
    const { pcm, rms } = norm.processFrame(raw);
    for (let j = 0; j < pcm.length; j++) {
      assert.ok(Number.isFinite(pcm[j]), "Non-finite output");
      const a = Math.abs(pcm[j]);
      if (a > maxPeak) maxPeak = a;
    }
    if (i < 20) quietRms.push(rms);
    else if (i < 25) silRms.push(rms);
    else loudRms.push(rms);
  }

  const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const qMean = mean(quietRms.slice(4));
  const sMean = mean(silRms);
  // Compare steady-state after the gentle ~0.5 s leveler settles from an extreme 18x (+25 dB) jump
  const lMean = mean(loudRms.slice(8));
  const driftDb = Math.abs(20 * Math.log10(lMean / qMean));

  assert.ok(maxPeak <= 0.9801, `Peak ${maxPeak} exceeded 0.98`);
  assert.ok(driftDb <= 1.5, `Loudness drift ${driftDb.toFixed(2)} dB > 1.5 dB (quiet=${qMean.toFixed(4)}, loud=${lMean.toFixed(4)})`);
  assert.ok(sMean < 0.01, `Silence pumped to ${sMean.toFixed(4)}`);
  console.log(
    `Audio stabilization unit tests PASS (quiet=${qMean.toFixed(4)}, loud=${lMean.toFixed(4)}, drift=${driftDb.toFixed(2)} dB, silence=${sMean.toFixed(5)}, peak=${maxPeak.toFixed(4)})`
  );
}
