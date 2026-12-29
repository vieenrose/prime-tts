// SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
/**
 * Main UI controller for PrimeTTS v3 Static Web Demo (Streaming TTS + Zero-Shot Voice Cloning).
 */
import { audioBufferToMono, encodeWavBlob, preprocessReferenceAudio, MIMI_SR } from "./audio_utils.js";
import { DEFAULT_MODEL_BASE, SAMPLE_RATE } from "./tts_engine.js";

const EXAMPLES = [
  { label: "雙語轉接", text: "您好，幫您轉接給 Jason 王經理，他的分機是 2580。" },
  { label: "台北天氣", text: "今天台北天氣晴朗，氣溫攝氏 26 度，非常適合出門散步。" },
  { label: "台積電新聞", text: "台積電 2026 年第一季營收成長百分之 18.5，AI 伺服器需求持續強勁。" },
  { label: "Bilingual Tech", text: "PrimeTTS v3 runs 100% locally in WebAssembly, 支援台灣繁體中文與 English 混合語音合成。" },
  { label: "English", text: "Welcome to PrimeTTS v3! Audio streams frame by frame directly inside your browser with zero server calls." },
];

const $ = (id) => document.getElementById(id);
const loadingEl = $("loading");
const loadBar = $("loadbar");
const loadLabel = $("loadlabel");
const backendEl = $("backend");

const textEl = $("text");
const chipsEl = $("chips");
const goBtn = $("go");
const stopBtn = $("stop");
const voiceSel = $("voice");
const stepsSel = $("steps");
const onEnterEl = $("onenter");
const ttfaEl = $("ttfa");
const rtfEl = $("rtf");
const framesEl = $("frames");
const audioLenEl = $("audioLen");
const dlWavEl = $("dlWav");
const barEl = $("bar");
const ttsStatusEl = $("ttsStatus");

const recBtn = $("recBtn");
const lvlBar = $("lvlBar");
const recTimerEl = $("recTimer");
const audioFileEl = $("audioFile");
const pvoiceFileEl = $("pvoiceFile");
const refPreviewEl = $("refPreview");
const voiceNameEl = $("voiceName");
const cloneBtn = $("cloneBtn");
const dlPvoiceEl = $("dlPvoice");
const cloneMeterWrap = $("cloneMeterWrap");
const cloneBar = $("cloneBar");
const cloneStatusEl = $("cloneStatus");

// Populate example chips
for (const ex of EXAMPLES) {
  const chip = document.createElement("span");
  chip.className = "chip";
  chip.textContent = ex.label;
  chip.onclick = () => {
    textEl.value = ex.text;
    if (!goBtn.disabled) startSpeak();
  };
  chipsEl.appendChild(chip);
}

// Allow ?modelBase=... and ?forceFallback=1 overrides for testing
const params = new URLSearchParams(location.search);
const modelBase = params.get("modelBase") || DEFAULT_MODEL_BASE;
const forceFallback = params.get("forceFallback") === "1";

// ---- Audio Playback (AudioWorklet FIFO + AudioBufferSourceNode fallback) ----
let audioCtx = null;
let workletNode = null;
let workletReady = false;
let fallbackNextTime = 0;

async function ensureAudioOutput() {
  if (!audioCtx) {
    try {
      audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE });
    } catch {
      audioCtx = new AudioContext();
    }
    window.__primetts.playbackTelemetry.outputSampleRate = audioCtx.sampleRate;
    if (!forceFallback && audioCtx.audioWorklet) {
      try {
        await audioCtx.audioWorklet.addModule(new URL("./player.worklet.js", location.href).href);
        workletNode = new AudioWorkletNode(audioCtx, "primetts-player", {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          processorOptions: {
            inputSampleRate: SAMPLE_RATE,
            minStartSamples: 2560, // 2 frames (160 ms) jitter cushion
          },
        });
        workletNode.port.onmessage = (ev) => {
          const d = ev.data;
          if (d && typeof d === "object" && d.type === "telemetry") {
            window.__primetts.playbackTelemetry = {
              mode: "worklet",
              inputSampleRate: d.inputSampleRate,
              outputSampleRate: d.outputSampleRate,
              underrunSamples: d.underrunSamples,
              underrunEvents: d.underrunEvents,
              totalOutputSamples: d.totalOutputSamples,
              peakOutput: d.peakOutput,
            };
          } else if (d === "drained") {
            window.__primetts.playbackDrained = true;
          }
        };
        workletNode.connect(audioCtx.destination);
        workletReady = true;
        window.__primetts.playbackTelemetry.mode = "worklet";
      } catch (e) {
        console.warn("AudioWorklet unavailable, using AudioBufferSourceNode fallback:", e);
        workletReady = false;
        window.__primetts.playbackTelemetry.mode = "fallback";
      }
    } else {
      workletReady = false;
      window.__primetts.playbackTelemetry.mode = "fallback";
    }
  }
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
}

function playPcmChunk(pcm) {
  if (!audioCtx) return;
  if (workletReady && workletNode) {
    workletNode.port.postMessage(pcm);
  } else {
    const buf = audioCtx.createBuffer(1, pcm.length, SAMPLE_RATE);
    buf.copyToChannel(pcm, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    const startAt = Math.max(now + 0.01, fallbackNextTime);
    if (fallbackNextTime > 0 && now > fallbackNextTime) {
      const gapSamples = Math.round((now - fallbackNextTime) * SAMPLE_RATE);
      window.__primetts.playbackTelemetry.underrunSamples += gapSamples;
      window.__primetts.playbackTelemetry.underrunEvents += 1;
    }
    src.start(startAt);
    fallbackNextTime = startAt + buf.duration;
    window.__primetts.playbackTelemetry.totalOutputSamples += pcm.length;
  }
}

// ---- Worker Lifecycle ----
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let speaking = false;
let pcmChunks = [];
let wavUrl = null;
let pvoiceUrl = null;
let refWav24 = null;
let refFrames = 0;
let clonedCounter = 0;

// Expose clean state for automated E2E verification & audio telemetry
window.__primetts = {
  ready: false,
  lastStats: null,
  lastAudio: null,
  lastAudioSamples: 0,
  lastAudioRms: 0,
  lastFrameRms: [],
  lastClauseBounds: [],
  lastClone: null,
  lastRefStats: null,
  playbackDrained: false,
  playbackTelemetry: {
    mode: "uninitialized",
    inputSampleRate: SAMPLE_RATE,
    outputSampleRate: SAMPLE_RATE,
    underrunSamples: 0,
    underrunEvents: 0,
    totalOutputSamples: 0,
    peakOutput: 0,
  },
};

function setStatus(el, msg, cls = "") {
  el.textContent = msg;
  el.className = "status-line" + (cls ? " " + cls : "");
}

function addVoiceOption(id, label, select = false) {
  let opt = Array.from(voiceSel.options).find((o) => o.value === id);
  if (!opt) {
    opt = document.createElement("option");
    opt.value = id;
    voiceSel.appendChild(opt);
  }
  opt.textContent = label;
  if (select) voiceSel.value = id;
}

worker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "progress") {
    loadBar.style.width = `${msg.pct}%`;
    loadLabel.textContent = `${msg.stage}: ${msg.detail}`;
  } else if (msg.type === "ready") {
    loadBar.style.width = "100%";
    loadLabel.textContent = "Ready!";
    setTimeout(() => loadingEl.classList.add("done"), 150);
    backendEl.textContent = "WASM · INT8";
    voiceSel.innerHTML = "";
    for (const v of msg.voices) {
      addVoiceOption(v.id, `${v.label} (${v.duration_s}s)`, v.id === msg.defaultVoice);
    }
    goBtn.disabled = false;
    recBtn.disabled = false;
    window.__primetts.ready = true;
    setStatus(ttsStatusEl, "Models loaded & cached. Ready to stream.", "ok");
  } else if (msg.type === "chunk") {
    const pcm = msg.pcm;
    pcmChunks.push(pcm);
    playPcmChunk(pcm);
    const s = msg.stats;
    ttfaEl.textContent = `${Math.round(s.ttfaMs)} ms`;
    rtfEl.textContent = s.rtf.toFixed(2);
    framesEl.textContent = String(s.frames);
    audioLenEl.textContent = `${s.audioS.toFixed(2)}s`;
    const pct = Math.min(98, Math.round((s.clauseIdx / Math.max(1, s.clausesTotal)) * 90));
    barEl.style.width = `${pct}%`;
  } else if (msg.type === "done") {
    speaking = false;
    goBtn.disabled = false;
    stopBtn.style.display = "none";
    if (workletReady && workletNode) workletNode.port.postMessage("end");
    barEl.style.width = "100%";

    const s = msg.stats;
    ttfaEl.textContent = `${Math.round(s.ttfaMs)} ms`;
    rtfEl.textContent = s.rtf.toFixed(2);
    framesEl.textContent = String(s.frames);
    audioLenEl.textContent = `${s.audioS.toFixed(2)}s`;

    // Concatenate PCM for WAV download + RMS telemetry
    const totalLen = pcmChunks.reduce((a, c) => a + c.length, 0);
    const merged = new Float32Array(totalLen);
    let off = 0;
    let sumSq = 0;
    for (const c of pcmChunks) {
      merged.set(c, off);
      off += c.length;
      for (let i = 0; i < c.length; i++) sumSq += c[i] * c[i];
    }
    const rms = totalLen > 0 ? Math.sqrt(sumSq / totalLen) : 0;
    window.__primetts.lastStats = s;
    window.__primetts.lastAudio = merged;
    window.__primetts.lastAudioSamples = totalLen;
    window.__primetts.lastAudioRms = rms;
    window.__primetts.lastFrameRms = s.frameRms || [];
    window.__primetts.lastClauseBounds = s.clauseBounds || [];
    if (workletReady && workletNode) workletNode.port.postMessage("telemetry");

    if (totalLen > 0) {
      if (wavUrl) URL.revokeObjectURL(wavUrl);
      const blob = encodeWavBlob(merged, SAMPLE_RATE);
      wavUrl = URL.createObjectURL(blob);
      dlWavEl.href = wavUrl;
      dlWavEl.style.display = "inline-flex";
    }
    setStatus(
      ttsStatusEl,
      s.aborted ? "Stopped." : `Done · ${s.audioS.toFixed(2)}s audio in ${(s.totalMs / 1000).toFixed(2)}s (RTF ${s.rtf.toFixed(2)})`,
      s.aborted ? "" : "ok"
    );
  } else if (msg.type === "clone_progress") {
    cloneMeterWrap.style.display = "block";
    cloneBar.style.width = `${msg.pct}%`;
    setStatus(cloneStatusEl, `${msg.stage}: ${msg.detail}`);
  } else if (msg.type === "cloned") {
    cloneBtn.disabled = false;
    cloneBar.style.width = "100%";
    addVoiceOption(msg.id, `★ ${msg.label} (${msg.duration_s}s)`, true);
    if (pvoiceUrl) URL.revokeObjectURL(pvoiceUrl);
    const blob = new Blob([msg.pvoiceBytes], { type: "application/octet-stream" });
    pvoiceUrl = URL.createObjectURL(blob);
    dlPvoiceEl.href = pvoiceUrl;
    dlPvoiceEl.download = `${msg.id}.pvoice`;
    dlPvoiceEl.style.display = "inline-flex";
    const kb = (msg.pvoiceBytes.byteLength / 1024).toFixed(1);
    window.__primetts.lastClone = {
      id: msg.id,
      frames: msg.frames,
      bytes: msg.pvoiceBytes.byteLength,
      encodeMs: msg.encodeMs,
      prefillMs: msg.prefillMs,
    };
    setStatus(
      cloneStatusEl,
      `Voice "${msg.label}" cloned & selected! (${kb} KB .pvoice, ${msg.frames} frames, encode ${msg.encodeMs} ms + prefill ${msg.prefillMs} ms)`,
      "ok"
    );
  } else if (msg.type === "imported") {
    addVoiceOption(msg.id, `★ ${msg.label} (${msg.duration_s}s)`, true);
    setStatus(cloneStatusEl, `Imported "${msg.label}" (${(msg.sizeBytes / 1024).toFixed(1)} KB, ${msg.frames} frames) and selected.`, "ok");
  } else if (msg.type === "error") {
    console.error("Worker error:", msg);
    if (msg.op === "init") {
      loadLabel.textContent = `Error: ${msg.message}`;
    } else if (msg.op === "clone" || msg.op === "import_pvoice") {
      cloneBtn.disabled = !refWav24;
      setStatus(cloneStatusEl, `Error: ${msg.message}`, "err");
    } else {
      speaking = false;
      goBtn.disabled = false;
      stopBtn.style.display = "none";
      setStatus(ttsStatusEl, `Error: ${msg.message}`, "err");
    }
  }
};

// Kick off initialization
worker.postMessage({
  type: "init",
  modelBase,
  wasmPaths: new URL("./ort/", location.href).href,
});

// ---- TTS Controls ----
async function startSpeak() {
  const text = textEl.value.trim();
  if (!text || speaking) return;
  speaking = true;
  goBtn.disabled = true;
  stopBtn.style.display = "inline-block";
  dlWavEl.style.display = "none";
  barEl.style.width = "4%";
  pcmChunks = [];
  setStatus(ttsStatusEl, "Synthesizing & streaming…");

  await ensureAudioOutput();
  window.__primetts.playbackDrained = false;
  window.__primetts.playbackTelemetry.underrunSamples = 0;
  window.__primetts.playbackTelemetry.underrunEvents = 0;
  window.__primetts.playbackTelemetry.totalOutputSamples = 0;
  window.__primetts.playbackTelemetry.peakOutput = 0;
  if (workletReady && workletNode) {
    workletNode.port.postMessage("stop");
    workletNode.port.postMessage("start");
  } else {
    fallbackNextTime = 0;
  }

  worker.postMessage({
    type: "speak",
    text,
    voiceId: voiceSel.value,
    steps: Number(stepsSel.value) || 1,
    temp: 0.45,
    seed: 1234,
    normalize: params.get("normalize") !== "0",
    carryDecState: params.get("carryDecState") === "1",
  });
}

goBtn.onclick = startSpeak;
stopBtn.onclick = () => {
  worker.postMessage({ type: "stop" });
  if (workletReady && workletNode) workletNode.port.postMessage("stop");
};
textEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && onEnterEl.checked && !goBtn.disabled) {
    e.preventDefault();
    startSpeak();
  }
});

// ---- Voice Cloning: Audio Preparation ----
async function setReferenceAudio(mono, srcSr, suggestedName = null) {
  setStatus(cloneStatusEl, "Trimming silence, normalizing RMS & resampling to 24 kHz…");
  let prep;
  try {
    prep = await preprocessReferenceAudio(mono, srcSr);
  } catch (err) {
    refWav24 = null;
    refFrames = 0;
    cloneBtn.disabled = true;
    window.__primetts.lastRefStats = { error: err.message };
    setStatus(cloneStatusEl, err.message, "err");
    return;
  }
  refWav24 = prep.wav24;
  refFrames = prep.frames;
  window.__primetts.lastRefStats = prep.stats;
  if (suggestedName) voiceNameEl.value = suggestedName;

  const previewBlob = encodeWavBlob(prep.wav24, MIMI_SR);
  refPreviewEl.src = URL.createObjectURL(previewBlob);
  refPreviewEl.style.display = "block";
  cloneBtn.disabled = false;
  dlPvoiceEl.style.display = "none";
  const warnTxt = prep.stats.warnings.length ? ` · ⚠ ${prep.stats.warnings.join("; ")}` : "";
  setStatus(
    cloneStatusEl,
    `Reference ready: ${prep.durationS.toFixed(2)}s (${prep.frames} frames @ 24 kHz, RMS ${prep.stats.rmsBefore} → ${prep.stats.rmsAfter}, gain ${prep.stats.gainDb >= 0 ? "+" : ""}${prep.stats.gainDb} dB${warnTxt}). Click "Clone Voice".`,
    "ok"
  );
}

audioFileEl.onchange = async () => {
  const file = audioFileEl.files?.[0];
  if (!file) return;
  try {
    const arr = await file.arrayBuffer();
    const tmpCtx = new AudioContext();
    const decoded = await tmpCtx.decodeAudioData(arr);
    const mono = audioBufferToMono(decoded);
    const sr = decoded.sampleRate;
    await tmpCtx.close();
    const stem = file.name.replace(/\.[^.]+$/, "").slice(0, 28) || "Cloned Voice";
    await setReferenceAudio(mono, sr, stem);
  } catch (err) {
    setStatus(cloneStatusEl, `Failed to decode audio: ${err.message}`, "err");
  }
  audioFileEl.value = "";
};

pvoiceFileEl.onchange = async () => {
  const file = pvoiceFileEl.files?.[0];
  if (!file) return;
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const stem = file.name.replace(/\.pvoice$/i, "").slice(0, 28) || "Imported Voice";
    const id = `imp_${++clonedCounter}_${stem.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
    worker.postMessage({ type: "import_pvoice", id, label: stem, bytes }, [bytes.buffer]);
  } catch (err) {
    setStatus(cloneStatusEl, `Failed to import .pvoice: ${err.message}`, "err");
  }
  pvoiceFileEl.value = "";
};

cloneBtn.onclick = () => {
  if (!refWav24) return;
  cloneBtn.disabled = true;
  const label = voiceNameEl.value.trim() || `Cloned Voice ${clonedCounter + 1}`;
  const id = `cloned_${++clonedCounter}_${label.toLowerCase().replace(/[^a-z0-9]+/g, "_").slice(0, 20) || "v"}`;
  const copy = new Float32Array(refWav24);
  worker.postMessage({ type: "clone", wav24: copy, id, label }, [copy.buffer]);
};

// ---- Microphone Recording (3–5 s with live timer & level meter) ----
let recStream = null;
let recCtx = null;
let recProc = null;
let recMute = null;
let recSamples = [];
let recStartMs = 0;
let recRaf = 0;
let isRecording = false;

async function stopRecording() {
  if (!isRecording) return;
  isRecording = false;
  cancelAnimationFrame(recRaf);
  recBtn.classList.remove("active");
  recBtn.textContent = "● Record (3–5 s)";
  lvlBar.style.width = "0%";

  const sr = recCtx ? recCtx.sampleRate : 48000;
  if (recProc) { recProc.disconnect(); recProc = null; }
  if (recMute) { recMute.disconnect(); recMute = null; }
  if (recStream) { recStream.getTracks().forEach((t) => t.stop()); recStream = null; }
  if (recCtx) { await recCtx.close(); recCtx = null; }

  const total = recSamples.reduce((a, b) => a + b.length, 0);
  if (total < sr * 0.4) {
    setStatus(cloneStatusEl, "Recording too short — please speak for 3–5 seconds.", "err");
    return;
  }
  const merged = new Float32Array(total);
  let off = 0;
  for (const chunk of recSamples) {
    merged.set(chunk, off);
    off += chunk.length;
  }
  recSamples = [];
  await setReferenceAudio(merged, sr, `Mic Voice ${clonedCounter + 1}`);
}

recBtn.onclick = async () => {
  if (isRecording) {
    await stopRecording();
    return;
  }
  try {
    // Request raw unprocessed mic audio to preserve natural speaker timbre (avoid AEC/NS distortion)
    try {
      recStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch {
      recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    }
    recCtx = new AudioContext();
    const src = recCtx.createMediaStreamSource(recStream);
    // ScriptProcessorNode routed through a zero-gain node so Chromium fires onaudioprocess
    // WITHOUT monitoring microphone audio back to the speakers (eliminates feedback/AEC artifacts).
    recProc = recCtx.createScriptProcessor(2048, 1, 1);
    recMute = recCtx.createGain();
    recMute.gain.value = 0;
    recSamples = [];
    let latestRms = 0;
    recProc.onaudioprocess = (ev) => {
      if (!isRecording) return;
      const ch = ev.inputBuffer.getChannelData(0);
      ev.outputBuffer.getChannelData(0).fill(0);
      recSamples.push(ch.slice());
      let s = 0;
      for (let i = 0; i < ch.length; i++) s += ch[i] * ch[i];
      latestRms = Math.sqrt(s / ch.length);
    };
    src.connect(recProc);
    recProc.connect(recMute);
    recMute.connect(recCtx.destination);

    isRecording = true;
    recStartMs = performance.now();
    recBtn.classList.add("active");
    recBtn.textContent = "■ Stop Recording";
    setStatus(cloneStatusEl, "Recording… speak naturally for 3–5 seconds.");

    const tick = () => {
      if (!isRecording) return;
      const sec = (performance.now() - recStartMs) / 1000.0;
      recTimerEl.textContent = `${Math.min(5.0, sec).toFixed(1)}s / 5.0s`;
      lvlBar.style.width = `${Math.min(100, Math.round(latestRms * 450))}%`;
      if (sec >= 5.0) {
        stopRecording();
        return;
      }
      recRaf = requestAnimationFrame(tick);
    };
    recRaf = requestAnimationFrame(tick);
  } catch (err) {
    setStatus(cloneStatusEl, `Microphone error: ${err.message}`, "err");
  }
};
