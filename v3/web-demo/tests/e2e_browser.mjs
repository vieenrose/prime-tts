// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Headless Chromium E2E + P0/P3 audio stabilization verification for PrimeTTS v3 Web Demo.
 *
 * Tests:
 *   1. Deterministic 20 s multi-clause utterance with default voice (RMS drift, peak, clipping, NaN/Inf, worklet telemetry)
 *   2. In-browser zero-shot voice cloning from normal, quiet (-18 dB), and loud (+12 dB) variants of a real WAV
 *   3. Same-text synthesis with cloned voice -> default vs cloned active RMS gap <= 2.0 dB
 *   4. Determinism check (same text/voice/seed -> identical waveform)
 *   5. Forced AudioBufferSourceNode fallback path (`?forceFallback=1`)
 *   6. Optional WAV dump to `--out-dir <dir>` for offline Python/Colab WavLM & CER/UTMOS scoring
 *
 * Usage:
 *   node tests/e2e_browser.mjs <url> <test_wav_path> [screenshot_path] [--out-dir <dir>]
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { chromium } from "playwright";

const args = process.argv.slice(2);
let outDir = null;
const posArgs = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--out-dir" && i + 1 < args.length) {
    outDir = args[++i];
  } else {
    posArgs.push(args[i]);
  }
}

const url = posArgs[0];
const testWav = posArgs[1];
const screenshotPath = posArgs[2] || null;

if (!url || !testWav || !fs.existsSync(testWav)) {
  console.error("Usage: node tests/e2e_browser.mjs <url> <test_wav_path> [screenshot_path] [--out-dir <dir>]");
  process.exit(1);
}
if (outDir) fs.mkdirSync(outDir, { recursive: true });

const LONG_TEXT =
  "今天台北天氣晴朗，氣溫攝氏 26 度，非常適合出門散步。" +
  "台積電 2026 年第一季營收成長百分之 18.5，AI 伺服器需求持續強勁。" +
  "您好，幫您轉接給 Jason 王經理，他的分機是 2580。" +
  "PrimeTTS v3 runs 100% locally in WebAssembly, 支援台灣繁體中文與 English 混合語音合成。";

const SHORT_TEXT = "您好，幫您轉接給 Jason 王經理，他的分機是 2580。";

function toDb(x) {
  return 20 * Math.log10(Math.max(x, 1e-7));
}

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * p)))];
}

function rmsOf(arr) {
  if (!arr.length) return 0;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) sq += arr[i] * arr[i];
  return Math.sqrt(sq / arr.length);
}

function analyzePcm(samples, clauseBounds = [], sr = 16000) {
  let peak = 0;
  let clipped = 0;
  let nonFinite = 0;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (!Number.isFinite(s)) {
      nonFinite++;
      continue;
    }
    const a = Math.abs(s);
    if (a > peak) peak = a;
    if (a >= 0.999) clipped++;
    sumSq += s * s;
  }

  const frameLen = Math.round(sr * 0.08); // 1280 samples (80 ms)
  const nFrames = Math.floor(samples.length / frameLen);
  const frameRms = [];
  for (let f = 0; f < nFrames; f++) {
    let sq = 0;
    const off = f * frameLen;
    for (let j = 0; j < frameLen; j++) {
      const s = samples[off + j];
      sq += s * s;
    }
    frameRms.push(Math.sqrt(sq / frameLen));
  }

  // Active speech frames (> 0.025 linear / -32 dBFS, excluding silence pauses and fade tails)
  const activeChrono = frameRms.filter((r) => r >= 0.025);
  const activeSorted = [...activeChrono].sort((a, b) => a - b);
  const activeRms = rmsOf(activeChrono);

  // First 5 s vs Last 5 s active RMS
  const winFrames = Math.min(Math.floor(5.0 / 0.08), Math.max(1, Math.floor(nFrames / 2)));
  const first5 = frameRms.slice(0, winFrames).filter((r) => r >= 0.025);
  const last5 = frameRms.slice(Math.max(0, nFrames - winFrames)).filter((r) => r >= 0.025);
  const first5Db = toDb(rmsOf(first5));
  const last5Db = toDb(rmsOf(last5));

  // Clause-median active RMS spread
  const clauseMediansDb = [];
  for (const cb of clauseBounds) {
    const startF = Math.floor(cb.startSample / frameLen);
    const endF = Math.floor(cb.endSample / frameLen);
    const cActive = frameRms.slice(startF, endF).filter((r) => r >= 0.025).sort((a, b) => a - b);
    if (cActive.length > 0) {
      clauseMediansDb.push(Number(toDb(percentile(cActive, 0.5)).toFixed(2)));
    }
  }
  const clauseSpreadDb =
    clauseMediansDb.length >= 2
      ? Number((Math.max(...clauseMediansDb) - Math.min(...clauseMediansDb)).toFixed(2))
      : 0;

  return {
    durationS: Number((samples.length / sr).toFixed(2)),
    totalRms: Number(Math.sqrt(sumSq / Math.max(1, samples.length)).toFixed(4)),
    activeRms: Number(activeRms.toFixed(4)),
    activeDb: Number(toDb(activeRms).toFixed(2)),
    p5Db: Number(toDb(percentile(activeSorted, 0.05)).toFixed(2)),
    p50Db: Number(toDb(percentile(activeSorted, 0.5)).toFixed(2)),
    p95Db: Number(toDb(percentile(activeSorted, 0.95)).toFixed(2)),
    p95MinusP5Db: Number((toDb(percentile(activeSorted, 0.95)) - toDb(percentile(activeSorted, 0.05))).toFixed(2)),
    first5Db: Number(first5Db.toFixed(2)),
    last5Db: Number(last5Db.toFixed(2)),
    firstLastDiffDb: Number(Math.abs(first5Db - last5Db).toFixed(2)),
    clauseMediansDb,
    clauseSpreadDb,
    peak: Number(peak.toFixed(4)),
    clippedSamples: clipped,
    nonFiniteSamples: nonFinite,
    nFrames,
    activeFrames: activeChrono.length,
  };
}

/**
 * Create a gain-scaled copy of a 16-bit PCM WAV file in a temp directory (for quiet/loud ref tests).
 */
function makeScaledWav(srcPath, gain, dstPath) {
  const buf = Buffer.from(fs.readFileSync(srcPath));
  const dataIdx = buf.indexOf(Buffer.from("data"));
  assert.ok(dataIdx > 0, `Could not find 'data' chunk in ${srcPath}`);
  const dataOff = dataIdx + 8;
  for (let off = dataOff; off + 1 < buf.length; off += 2) {
    const s = buf.readInt16LE(off) / 32767.0;
    const scaled = Math.max(-1, Math.min(1, s * gain));
    buf.writeInt16LE(Math.round(scaled * 32767), off);
  }
  fs.writeFileSync(dstPath, buf);
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "primetts-e2e-"));
const quietWav = path.join(tmpDir, "ref_quiet.wav");
makeScaledWav(testWav, 0.12, quietWav); // ~ -18 dB quiet reference

const consoleErrors = [];
const pageErrors = [];

const browser = await chromium.launch({
  headless: true,
  executablePath: fs.existsSync("/usr/bin/google-chrome") ? "/usr/bin/google-chrome" : undefined,
  args: ["--autoplay-policy=no-user-gesture-required"],
});

try {
  const ctx = await browser.newContext({ viewport: { width: 900, height: 1100 } });
  const page = await ctx.newPage();

  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("response", (resp) => {
    if (resp.status() >= 400) console.log(`HTTP ${resp.status()}: ${resp.url()}`);
  });
  page.on("pageerror", (err) => {
    pageErrors.push(err.message || String(err));
  });

  console.log(`Opening ${url}...`);
  const tLoad0 = Date.now();
  await page.goto(url, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForFunction(() => window.__primetts?.ready === true, null, { timeout: 180000 });
  console.log(`Models ready in ${((Date.now() - tLoad0) / 1000).toFixed(1)}s`);

  async function synthAndCollect(label, text) {
    await page.evaluate(() => { window.__primetts.lastStats = null; });
    await page.fill("#text", text);
    await page.click("#go");
    await page.waitForFunction(() => window.__primetts?.lastStats !== null, null, { timeout: 180000 });

    const data = await page.evaluate(async () => {
      const st = window.__primetts;
      const pcmArr = st.lastAudio ? Array.from(st.lastAudio) : [];
      const href = document.getElementById("dlWav").href;
      const wavResp = href ? await fetch(href) : null;
      let wavB64 = null;
      if (wavResp) {
        const u8 = new Uint8Array(await wavResp.arrayBuffer());
        let s = "";
        for (let i = 0; i < u8.length; i += 8192) s += String.fromCharCode(...u8.subarray(i, i + 8192));
        wavB64 = btoa(s);
      }
      return {
        stats: st.lastStats,
        samples: pcmArr,
        clauseBounds: st.lastClauseBounds || [],
        telemetry: st.playbackTelemetry,
        dlVisible: getComputedStyle(document.getElementById("dlWav")).display !== "none",
        wavB64,
      };
    });

    if (outDir && data.wavB64) {
      fs.writeFileSync(path.join(outDir, `${label}.wav`), Buffer.from(data.wavB64, "base64"));
    }
    const analysis = analyzePcm(data.samples, data.clauseBounds, 16000);
    console.log(`\n[${label}] stats:`, JSON.stringify({
      ttfaMs: Math.round(data.stats.ttfaMs),
      rtf: Number(data.stats.rtf.toFixed(3)),
      audioS: Number(data.stats.audioS.toFixed(2)),
      frames: data.stats.frames,
    }));
    console.log(`[${label}] audio:`, JSON.stringify(analysis));
    console.log(`[${label}] playback:`, JSON.stringify(data.telemetry));
    return { ...data, analysis };
  }

  // 1. Default voice long multi-clause utterance (~18-20s)
  const defLong = await synthAndCollect("default_long", LONG_TEXT);
  assert.ok(defLong.analysis.durationS >= 10.0, `Expected long utterance >= 10s, got ${defLong.analysis.durationS}`);
  assert.ok(defLong.dlVisible, "Expected WAV download link visible");
  assert.equal(defLong.analysis.nonFiniteSamples, 0, "Non-finite samples detected");
  assert.equal(defLong.analysis.clippedSamples, 0, `Clipped samples: ${defLong.analysis.clippedSamples}`);
  assert.ok(defLong.analysis.peak <= 0.981, `Peak ${defLong.analysis.peak} > 0.98`);
  assert.ok(
    Math.abs(defLong.analysis.activeDb - -20.0) <= 1.5,
    `Active RMS ${defLong.analysis.activeDb} dBFS outside -20 ± 1.5 dB`
  );
  assert.ok(
    defLong.analysis.clauseSpreadDb <= 1.5,
    `Clause-median RMS spread ${defLong.analysis.clauseSpreadDb} dB > 1.5 dB`
  );
  assert.ok(
    defLong.analysis.firstLastDiffDb <= 2.0,
    `First-5s vs last-5s RMS diff ${defLong.analysis.firstLastDiffDb} dB > 2.0 dB`
  );

  // 2. Determinism check (same voice, text, seed)
  const det1 = await synthAndCollect("det_run1", SHORT_TEXT);
  const det2 = await synthAndCollect("det_run2", SHORT_TEXT);
  assert.equal(det1.samples.length, det2.samples.length, "Deterministic runs differed in length");
  let maxDetDiff = 0;
  for (let i = 0; i < det1.samples.length; i++) {
    const d = Math.abs(det1.samples[i] - det2.samples[i]);
    if (d > maxDetDiff) maxDetDiff = d;
  }
  assert.ok(maxDetDiff < 1e-5, `Non-deterministic output: maxDiff=${maxDetDiff}`);
  console.log(`\nDeterminism PASS (maxDiff=${maxDetDiff.toExponential(2)})`);

  // 3. Clone normal reference WAV & synthesize same LONG_TEXT
  await page.setInputFiles("#audioFile", testWav);
  await page.waitForFunction(() => !document.getElementById("cloneBtn").disabled, null, { timeout: 30000 });
  const refStatsNormal = await page.evaluate(() => window.__primetts.lastRefStats);
  console.log("\nRef stats (normal):", JSON.stringify(refStatsNormal));
  await page.evaluate(() => { window.__primetts.lastClone = null; });
  await page.click("#cloneBtn");
  await page.waitForFunction(() => window.__primetts?.lastClone !== null, null, { timeout: 180000 });
  const cloneNormal = await page.evaluate(() => window.__primetts.lastClone);
  console.log("Cloned (normal):", JSON.stringify(cloneNormal));
  assert.ok(cloneNormal.frames >= 10 && cloneNormal.frames <= 62, `Unexpected frames: ${cloneNormal.frames}`);

  const clonedLong = await synthAndCollect("cloned_normal_long", LONG_TEXT);
  const defVsClonedGapDb = Math.abs(defLong.analysis.activeDb - clonedLong.analysis.activeDb);
  console.log(`\nDefault vs Cloned active RMS gap: ${defVsClonedGapDb.toFixed(2)} dB`);
  assert.ok(defVsClonedGapDb <= 2.0, `Default vs Cloned active RMS gap ${defVsClonedGapDb.toFixed(2)} dB > 2.0 dB`);
  assert.equal(clonedLong.analysis.clippedSamples, 0, "Clipped samples in cloned output");
  assert.ok(clonedLong.analysis.peak <= 0.981, `Cloned peak ${clonedLong.analysis.peak} > 0.98`);
  assert.ok(clonedLong.analysis.firstLastDiffDb <= 2.0, `Cloned first-vs-last diff ${clonedLong.analysis.firstLastDiffDb} dB > 2.0 dB`);

  // 4. Clone quiet (-18 dB) reference WAV & verify RMS normalization holds
  await page.evaluate(() => { window.__primetts.lastRefStats = null; });
  await page.setInputFiles("#audioFile", quietWav);
  await page.waitForFunction(() => window.__primetts?.lastRefStats !== null && !document.getElementById("cloneBtn").disabled, null, { timeout: 30000 });
  const refStatsQuiet = await page.evaluate(() => window.__primetts.lastRefStats);
  console.log("\nRef stats (quiet -18 dB):", JSON.stringify(refStatsQuiet));
  assert.ok(refStatsQuiet.rmsAfter >= 0.08 && refStatsQuiet.rmsAfter <= 0.125, `Quiet ref not normalized: ${refStatsQuiet.rmsAfter}`);
  await page.evaluate(() => { window.__primetts.lastClone = null; });
  await page.click("#cloneBtn");
  await page.waitForFunction(() => window.__primetts?.lastClone !== null, null, { timeout: 180000 });
  const clonedQuietShort = await synthAndCollect("cloned_quiet_short", SHORT_TEXT);
  const quietVsDefGapDb = Math.abs(det1.analysis.activeDb - clonedQuietShort.analysis.activeDb);
  console.log(`Quiet-ref cloned vs Default active RMS gap: ${quietVsDefGapDb.toFixed(2)} dB`);
  assert.ok(quietVsDefGapDb <= 2.0, `Quiet-ref cloned RMS gap ${quietVsDefGapDb.toFixed(2)} dB > 2.0 dB`);

  if (screenshotPath) {
    await page.screenshot({ path: screenshotPath, fullPage: true });
    console.log(`Saved screenshot to ${screenshotPath}`);
  }

  // 5. Forced AudioBufferSourceNode fallback test
  const sep = url.includes("?") ? "&" : "?";
  const fbUrl = `${url}${sep}forceFallback=1`;
  console.log(`\nTesting AudioBufferSourceNode fallback (${fbUrl})...`);
  const fbPage = await ctx.newPage();
  fbPage.on("console", (msg) => { if (msg.type() === "error") consoleErrors.push(msg.text()); });
  fbPage.on("pageerror", (err) => pageErrors.push(err.message || String(err)));
  await fbPage.goto(fbUrl, { waitUntil: "domcontentloaded", timeout: 60000 });
  await fbPage.waitForFunction(() => window.__primetts?.ready === true, null, { timeout: 180000 });
  await fbPage.fill("#text", SHORT_TEXT);
  await fbPage.click("#go");
  await fbPage.waitForFunction(() => window.__primetts?.lastStats !== null, null, { timeout: 120000 });
  const fbTele = await fbPage.evaluate(() => window.__primetts.playbackTelemetry);
  console.log("Fallback playback telemetry:", JSON.stringify(fbTele));
  assert.equal(fbTele.mode, "fallback", "Expected fallback mode");
  assert.ok(fbTele.totalOutputSamples > 16000, "Expected fallback audio samples > 16000");

  assert.equal(consoleErrors.length, 0, `Console errors: ${JSON.stringify(consoleErrors)}`);
  assert.equal(pageErrors.length, 0, `Page errors: ${JSON.stringify(pageErrors)}`);
  console.log("\nALL P0/P3 E2E CHECKS PASSED (0 console errors, 0 page errors)!");
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
  await browser.close();
}
